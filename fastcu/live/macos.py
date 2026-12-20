"""The only part of fastcu that ACTS on the Mac: presses, clicks, keys, `open`, `osascript`.

fastcu.mac reads (it never clicks or types); fastcu.live.hands decides what to do with a
candidate and calls the operations here. Every pyobjc import is lazy, so this module imports on
Linux; tests run it against the simulated Mac of tests/fake_macos.py.

pyobjc conventions used (pyobjc-framework-ApplicationServices / -Quartz / -Cocoa):

    err        = AXUIElementPerformAction(element, "AXPress")
    err, names = AXUIElementCopyActionNames(element, None)
    ev = CGEventCreateKeyboardEvent(None, keycode, True);  CGEventSetFlags(ev, flags);  CGEventPost(kCGHIDEventTap, ev)
    ev = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, (x, y), kCGMouseButtonLeft)
    NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(...)  (media keys)

NOT VERIFIED ON macOS: like fastcu/mac/ax.py, the pyobjc calls follow the documented conventions
and are only exercised against the simulation. docs/live.md lists what to check first.
"""
from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass

from ..mac import tree as T
from ..mac.ax import CANNOT_COMPLETE, MainThreadBusy, _pair

# US ANSI virtual key codes (Carbon kVK_*): only what the system actions use.
KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12,
    "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23,
    "9": 25, "7": 26, "8": 28, "0": 29, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40,
    "n": 45, "m": 46, "return": 36, "tab": 48, "space": 49, "delete": 51, "esc": 53,
    "left": 123, "right": 124, "down": 125, "up": 126, "f11": 103,
    # added for the online agent's key presses (fastcu/agent): Carbon kVK_* codes of the US ANSI layout
    "forward_delete": 117, "home": 115, "end": 119, "page_up": 116, "page_down": 121,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101, "f10": 109,
    "f12": 111, "minus": 27, "equal": 24, "left_bracket": 33, "right_bracket": 30, "quote": 39, "semicolon": 41,
    "backslash": 42, "comma": 43, "slash": 44, "period": 47, "grave": 50,
}
FLAGS = {"shift": 1 << 17, "ctrl": 1 << 18, "opt": 1 << 19, "cmd": 1 << 20}
# NX_KEYTYPE_* (IOKit hidsystem/ev_keymap.h): the media keys of the top row
MEDIA_KEYS = {"sound_up": 0, "sound_down": 1, "brightness_up": 2, "brightness_down": 3, "mute": 7,
              "play": 16, "next": 17, "previous": 18, "illumination_up": 21, "illumination_down": 22}


# Every event this module posts carries this value in its kCGEventSourceUserData field (field 42), so that
# a listener (the interface's "your input takes control back" monitor, fastcu/ui/mac.py) can tell fastcu's
# own synthetic key and mouse events from the person's. ASCII "fcu1".
SYNTHETIC_MARK = 0x66637531


def mark(Q, ev):
    """Tag a CGEvent as fastcu's own (no-op where Quartz lacks the call, e.g. the test fakes)."""
    setf = getattr(Q, "CGEventSetIntegerValueField", None)
    if setf is not None and ev is not None:
        setf(ev, getattr(Q, "kCGEventSourceUserData", 42), SYNTHETIC_MARK)
    return ev


class PostedEvents:
    """The second, independent way to tell fastcu's own input from the person's (the first is SYNTHETIC_MARK,
    which nobody has yet seen survive a post at the HID level into an NSEvent global monitor).

    Every key-down and mouse-down this module posts is recorded here, just BEFORE it is posted: kind ("key" |
    "mouse"), key code, modifier flags, the characters it carries (type_text) or None, the location (clicks,
    top-left global points), the time. A listener that sees a key-down or mouse-down calls `claim`: the event
    is fastcu's own when an unclaimed record of the last `window_s` seconds matches it (same kind; keys: same
    key code, same flags, the same characters when the record has them; clicks: within 3 points). A claimed
    record explains exactly one observed event, so fastcu's own typing cannot hide more key presses than it
    posted.

    Residual risk (stated, not hidden): a real key press within `window_s` of a posted one with the same key
    code, flags and characters (e.g. the person presses Delete while fastcu backspaces, or types the same
    single character fastcu just typed and fastcu's own event never reached the listener) is taken for
    fastcu's own and does not take control back. A press of any other key, or a click anywhere else, does.

    Thread-safe: records come from the engine thread, claims from the AppKit main thread. Nothing reads this
    unless the interface is running; recording costs a deque append per posted event."""

    def __init__(self, window_s: float = 0.35, clock=time.monotonic, maxlen: int = 512):
        self.window_s, self.clock = window_s, clock
        self.items: deque = deque(maxlen=maxlen)
        self.lock = threading.Lock()

    def record(self, kind: str, code: int | None = None, flags: int = 0, chars: str | None = None,
               loc: tuple[float, float] | None = None) -> None:
        with self.lock:
            self.items.append({"t": self.clock(), "kind": kind, "code": code, "flags": flags, "chars": chars,
                               "loc": loc})

    def last_t(self) -> float | None:
        with self.lock:
            return self.items[-1]["t"] if self.items else None

    def claim(self, kind: str, code: int | None = None, flags: int = 0, chars: str | None = None,
              loc: tuple[float, float] | None = None, now: float | None = None) -> bool:
        """Is this observed event one fastcu just posted? Removes the matching record (oldest first)."""
        now = self.clock() if now is None else now
        with self.lock:
            while self.items and now - self.items[0]["t"] > self.window_s:
                self.items.popleft()
            for i, r in enumerate(self.items):
                if r["kind"] != kind or r["t"] > now + 0.05:
                    continue
                if kind == "key":
                    if r["code"] != code or (r["flags"] or 0) != (flags or 0):
                        continue
                    if r["chars"] is not None and chars is not None and r["chars"] != chars:
                        continue
                elif kind == "mouse":
                    if r["loc"] is None or loc is None or abs(r["loc"][0] - loc[0]) > 3 or abs(r["loc"][1] - loc[1]) > 3:
                        continue
                del self.items[i]
                return True
            return False


POSTED = PostedEvents()


class ScreenLocked(RuntimeError):
    """The screen is locked or the display is asleep: nothing is posted or done (a key would go to the
    password field, or happen where nobody sees it)."""

    def __init__(self, what: str = "act", why: str = "the screen is locked"):
        self.why = why
        super().__init__(f"{why}: did not {what}")


def screen_off(Q=None) -> str:
    """Why nothing may be done now: "the screen is locked" (lock screen, or a screen saver with a password),
    "the display is asleep", or "" (go ahead). ~0.1 ms. "" when it cannot be read (a fake Quartz in tests,
    no window server)."""
    try:
        if Q is None:
            import Quartz as Q                 # noqa: N811
        fn = getattr(Q, "CGSessionCopyCurrentDictionary", None)
        d = fn() if fn is not None else None
        if d and d.get("CGSSessionScreenIsLocked"):
            return "the screen is locked"
        asleep, main = getattr(Q, "CGDisplayIsAsleep", None), getattr(Q, "CGMainDisplayID", None)
        if asleep is not None and main is not None and asleep(main()):
            return "the display is asleep"
    except Exception:
        pass
    return ""


def screen_locked(Q=None) -> bool:
    return bool(screen_off(Q))


# The hold keys (fastcu.ui.mac HoldToTalk: Control and Option held down to talk) are physically down, as the
# shell saw it. What is posted meanwhile could arrive with them: a letter as Control-Option-letter, a click as
# a context menu (not certain, so not relied on). Posting waits for the release; letting go ends the command
# anyway. Things done without keys and clicks (opening an app, pressing a button by name) do not wait.
MODS_HELD = threading.Event()
MODS_WAIT_S = 8.0                      # then it is posted anyway
HOLD_MASK = (1 << 18) | (1 << 19) | (1 << 20)      # Control, Option, Command (CGEventFlags)


def wait_mods_released(Q=None, timeout: float = MODS_WAIT_S, clock=time.monotonic, sleep=time.sleep) -> float:
    """Wait while the hold keys are down; returns the seconds waited (0.0: they were not). The system's own
    view of the keyboard, where it can be asked, ends the wait too (a release the shell did not see)."""
    if not MODS_HELD.is_set():
        return 0.0
    state = getattr(Q, "CGEventSourceFlagsState", None)
    t0 = clock()
    while MODS_HELD.is_set() and clock() - t0 < timeout:
        if state is not None and not int(state(1)) & HOLD_MASK:      # 1: kCGEventSourceStateHIDSystemState
            MODS_HELD.clear()
            break
        sleep(0.01)
    sleep(0.03)                        # the release reaches the apps first
    return clock() - t0


def post(Q, ev, kind: str | None = None, code: int | None = None, flags: int = 0, chars: str | None = None,
         loc: tuple[float, float] | None = None, tap=None) -> None:
    """Mark, record (key-downs and mouse-downs: `kind` given) and post one CGEvent at the HID level.
    Refused while the screen is locked (ScreenLocked): typed text would land in the password field.
    Waits while the hold keys are down (wait_mods_released)."""
    why = screen_off(Q)
    if why:
        raise ScreenLocked("post input", why)
    wait_mods_released(Q)
    if kind is not None:
        POSTED.record(kind, code, flags, chars, loc)
    Q.CGEventPost(Q.kCGHIDEventTap if tap is None else tap, mark(Q, ev))


def parse_combo(combo: str) -> tuple[int, int]:
    """"ctrl-cmd-space" -> (virtual key code, CGEvent flags)."""
    parts = combo.lower().split("-")
    key, mods = parts[-1], parts[:-1]
    if key not in KEYCODES or any(m not in FLAGS for m in mods):
        raise ValueError(f"cannot press {combo!r}")
    flags = 0
    for m in mods:
        flags |= FLAGS[m]
    return KEYCODES[key], flags


def utf16_chunks(text: str, units: int = 20) -> list[str]:
    """`text` cut into pieces of at most `units` UTF-16 code units, never inside a character."""
    out, cur, n = [], "", 0
    for ch in text:
        w = 2 if ord(ch) > 0xFFFF else 1
        if n + w > units and cur:
            out.append(cur)
            cur, n = "", 0
        cur, n = cur + ch, n + w
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------- screenshots (the online agent, fastcu/agent)

# The computer-use toolset's image limits for Claude Opus 4.7 and later (claude-api skill,
# shared/vision-coordinates.md; the API rejects a larger screenshot, it does not downscale it).
SHOT_MAX_EDGE, SHOT_MAX_TOKENS = 2576, 4784


class ScreenshotError(RuntimeError):
    """The screenshot could not be taken (permission, the tool failed); the message says why."""


@dataclass(frozen=True)
class Shot:
    """One screenshot of the main display as sent to the model: PNG bytes at width x height pixels, and the
    display's size in points. Model pixel (x, y) -> screen point (x / scale_x, y / scale_y); the main display's
    top-left is (0, 0) in the global top-left-origin coordinates that CGEvent clicks use."""
    png: bytes
    width: int
    height: int
    points_w: float
    points_h: float

    @property
    def scale_x(self) -> float:
        return self.width / self.points_w

    @property
    def scale_y(self) -> float:
        return self.height / self.points_h


def fit_size(width: int, height: int, max_edge: int = SHOT_MAX_EDGE, max_tokens: int = SHOT_MAX_TOKENS) -> tuple[int, int]:
    """The largest aspect-preserving size within the image limits (the claude-api skill's `resized_size`:
    ceil(w/28) * ceil(h/28) visual tokens, each side padded to a multiple of 28 within the edge limit)."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = fit_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def to_points(x: float, y: float, shot: Shot) -> tuple[float, float]:
    """A model coordinate (pixels of `shot`) -> global screen points (clamped to the screenshot)."""
    x = min(max(float(x), 0.0), shot.width - 1.0)
    y = min(max(float(y), 0.0), shot.height - 1.0)
    return round(x / shot.scale_x, 1), round(y / shot.scale_y, 1)


def png_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a PNG's IHDR chunk; None if it is not a PNG."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", data[16:24])


MOUSE_BUTTONS = ("left", "right")


class MacOps:
    """Operations on the Mac, over a fastcu.mac.ax.MacReader (its AX backend and app helpers)."""

    def __init__(self, reader):
        self.reader = reader
        self.ax = reader.ax
        self.AS = reader.ax.AS

    # -- reading (what the executors check before and after acting)
    def front(self) -> dict | None:
        return self.reader.front()

    def attr(self, el, name: str):
        return self.ax.attr(el, name)

    def action_names(self, el) -> list[str]:
        try:
            err, names = self.ax.call("AXUIElementCopyActionNames", el, None)
        except Exception:
            return []
        if err == CANNOT_COMPLETE and self.ax.own(el):     # "no AXPress" would be answered with a click at its place
            raise MainThreadBusy("OpenDive's own window did not answer")
        return [str(n) for n in (names or [])] if err == 0 else []

    def focused_element(self, pid: int):
        return self.ax.attr_raw(self.ax.app_element(pid), "AXFocusedUIElement")

    def menu_item(self, pid: int, path: list[str]):
        """Find a menu item again by its titles ("File", "New Folder"): the bar's top item, then
        each title inside its AXMenu. None when any title is not there (the menu changed)."""
        node = self.ax.attr_raw(self.ax.app_element(pid), "AXMenuBar")
        for depth, title in enumerate(path):
            if node is None:
                return None
            kids = self.ax.attr_raw(node, T.CHILDREN) or []
            if depth > 0:                       # an item's submenu is its AXMenu child
                menus = [k for k in kids if self.ax.attr(k, "AXRole") == "AXMenu"]
                kids = (self.ax.attr_raw(menus[0], T.CHILDREN) or []) if menus else []
            found = None
            for k in kids:
                t = T.clean(self.ax.attr(k, "AXTitle") or "")
                if t == title or (depth == 0 and title == "Apple" and not t):
                    found = k
                    break
            node = found
        return node

    # -- acting
    def running_apps(self) -> list[dict]:
        return self.reader.running_apps()

    def app_element(self, pid: int):
        return self.ax.app_element(pid)

    def attrs(self, el, names) -> dict:
        """Several attributes of one element in one round trip."""
        return self.ax.attrs(el, names)

    def perform(self, el, action: str = "AXPress") -> int:
        why = screen_off()
        if why:
            raise ScreenLocked("press", why)
        try:
            return int(_pair(self.ax.call("AXUIElementPerformAction", el, action))[0])
        except Exception:
            return -25200

    def set_attr(self, el, name: str, value) -> int | str:
        why = screen_off()
        if why:
            raise ScreenLocked("set a value", why)
        return self.ax.set_attr(el, name, value)

    def activate(self, name: str, timeout: float = 10.0) -> dict:
        """Bring an app to the front (launch it if needed); waits until it is frontmost."""
        why = screen_off()
        if why:
            raise ScreenLocked("open an app", why)
        return self.reader.activate(name, launch=True, timeout=timeout, settle=0.3)

    def run(self, argv: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)

    def osascript(self, script: str, js: bool = False, timeout: float = 15.0) -> subprocess.CompletedProcess:
        why = screen_off()
        if why:
            raise ScreenLocked("run a script", why)
        argv = ["/usr/bin/osascript"] + (["-l", "JavaScript"] if js else []) + ["-e", script]
        return self.run(argv, timeout=timeout)

    def _quartz(self):
        import Quartz                       # pyobjc-framework-Quartz (requirements-mac.txt)
        return Quartz

    def click(self, x: float, y: float) -> None:
        Q = self._quartz()
        for kind in (Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp):
            ev = Q.CGEventCreateMouseEvent(None, kind, (float(x), float(y)), Q.kCGMouseButtonLeft)
            Q.CGEventSetFlags(ev, 0)                 # a held Control must not make it a context-menu click
            post(Q, ev, "mouse" if kind == Q.kCGEventLeftMouseDown else None, loc=(float(x), float(y)))
            time.sleep(0.02)

    def screen_size(self) -> tuple[float, float]:
        Q = self._quartz()
        b = Q.CGDisplayBounds(Q.CGMainDisplayID())
        return float(b.size.width), float(b.size.height)

    def set_window_frame(self, win, pos=None, size=None) -> int | str:
        """Move and/or resize a window through its AXPosition / AXSize (top-left origin, points)."""
        why = screen_off()
        if why:
            raise ScreenLocked("move a window", why)
        Q, AS, err = self._quartz(), self.AS, 0
        if size is not None:
            err = self.ax.set_attr(win, "AXSize", AS.AXValueCreate(AS.kAXValueCGSizeType, Q.CGSize(*size))) or err
        if pos is not None:
            err = self.ax.set_attr(win, "AXPosition", AS.AXValueCreate(AS.kAXValueCGPointType, Q.CGPoint(*pos))) or err
        return err

    def key(self, combo: str) -> None:
        code, flags = parse_combo(combo)
        Q = self._quartz()
        for down in (True, False):
            ev = Q.CGEventCreateKeyboardEvent(None, code, down)
            Q.CGEventSetFlags(ev, flags)
            post(Q, ev, "key" if down else None, code, flags)
            time.sleep(0.02)

    # -- live text (fastcu.live.hands LiveText). NOT VERIFIED ON macOS; docs/live.md "Live text", Mac checklist.
    def type_text(self, text: str) -> None:
        """Type unicode text into whatever has the keyboard focus: key-down/up events of virtual key 0 that
        carry the text (CGEventKeyboardSetUnicodeString), at most 20 UTF-16 units per event, no modifier
        flags (a held key must not turn a letter into a shortcut)."""
        Q = self._quartz()
        for chunk in utf16_chunks(text, 20):
            n = len(chunk.encode("utf-16-le")) // 2
            for down in (True, False):
                ev = Q.CGEventCreateKeyboardEvent(None, 0, down)
                Q.CGEventSetFlags(ev, 0)
                Q.CGEventKeyboardSetUnicodeString(ev, n, chunk)
                post(Q, ev, "key" if down else None, 0, 0, chunk)
                time.sleep(0.004)

    def backspace(self, n: int) -> None:
        """`n` presses of Delete (backspace) at the caret."""
        Q = self._quartz()
        for _ in range(n):
            for down in (True, False):
                ev = Q.CGEventCreateKeyboardEvent(None, KEYCODES["delete"], down)
                Q.CGEventSetFlags(ev, 0)
                post(Q, ev, "key" if down else None, KEYCODES["delete"], 0)
                time.sleep(0.004)

    def selection(self, el) -> tuple[int, int] | None:
        """The field's AXSelectedTextRange as (location, length) in UTF-16 units; None when unreadable."""
        v = self.ax.attr_raw(el, "AXSelectedTextRange") if el is not None else None
        if v is None:
            return None
        try:
            kind = getattr(self.AS, "kAXValueTypeCFRange", getattr(self.AS, "kAXValueCFRangeType", 4))
            ok, r = self.AS.AXValueGetValue(v, kind, None)
            if not ok:
                return None
            loc, length = (r.location, r.length) if hasattr(r, "location") else r
            return int(loc), int(length)
        except Exception:
            return None

    def terminal_busy(self) -> bool | None:
        """Is a command running in the selected tab of Terminal's front window? None when it cannot be read."""
        try:
            r = self.osascript('tell application "Terminal" to get busy of selected tab of front window', timeout=5)
        except Exception:
            return None
        out = (r.stdout or "").strip().lower()
        return {"true": True, "false": False}.get(out) if r.returncode == 0 else None

    def wait(self, s: float) -> None:
        time.sleep(s)

    def media_key(self, name: str) -> None:
        """A top-row media key (volume, brightness, play ...), as the keyboard sends it."""
        key = MEDIA_KEYS[name]
        import AppKit
        Q = self._quartz()
        for flag, state in ((0xA00, 0xA), (0xB00, 0xB)):
            ev = AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                14, (0, 0), flag, 0, 0, None, 8, (key << 16) | (state << 8), -1)
            post(Q, ev.CGEvent(), tap=0)              # system-defined events: not watched by the monitors
            time.sleep(0.02)

    # -- the online agent (fastcu/agent). NOT VERIFIED ON macOS; docs/handoff.md "Mac checklist".
    def mouse_click(self, x: float, y: float, button: str = "left", count: int = 1, flags: int = 0) -> None:
        """`count` clicks of `button` ("left" | "right") at global point (x, y), with modifier `flags` held
        (FLAGS values). A double click sets kCGMouseEventClickState 1 then 2 so apps see one double click.
        Every mouse-down is marked and recorded (POSTED), like `click`."""
        if button not in MOUSE_BUTTONS:
            raise ValueError(f"no {button!r} mouse button")
        Q = self._quartz()
        down, up, btn = ((Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft) if button == "left"
                         else (Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight))
        loc = (float(x), float(y))
        for i in range(1, max(1, int(count)) + 1):
            for kind in (down, up):
                ev = Q.CGEventCreateMouseEvent(None, kind, loc, btn)
                if count > 1:
                    Q.CGEventSetIntegerValueField(ev, getattr(Q, "kCGMouseEventClickState", 1), i)
                Q.CGEventSetFlags(ev, flags)
                post(Q, ev, "mouse" if kind == down else None, loc=loc)
                time.sleep(0.02)

    def mouse_move(self, x: float, y: float) -> None:
        Q = self._quartz()
        post(Q, Q.CGEventCreateMouseEvent(None, Q.kCGEventMouseMoved, (float(x), float(y)), Q.kCGMouseButtonLeft))

    def scroll(self, x: float | None, y: float | None, direction: str, amount: int, flags: int = 0) -> None:
        """`amount` wheel clicks (lines) up / down / left / right, after moving the pointer to (x, y) if given."""
        Q = self._quartz()
        if x is not None and y is not None:
            self.mouse_move(x, y)
            time.sleep(0.02)
        n = max(1, min(int(amount), 50))
        dy = {"up": n, "down": -n}.get(direction, 0)
        dx = {"left": n, "right": -n}.get(direction, 0)
        if not (dx or dy):
            raise ValueError(f"no scroll direction {direction!r}")
        ev = Q.CGEventCreateScrollWheelEvent(None, getattr(Q, "kCGScrollEventUnitLine", 1), 2, dy, dx)
        if flags:
            Q.CGEventSetFlags(ev, flags)
        post(Q, ev)

    def scroll_by(self, x: float | None, y: float | None, direction: str, points: float, steps: int = 10) -> None:
        """Scroll about `points` up / down / left / right as `steps` small pixel-unit wheel events (a trackpad
        swipe), after moving the pointer to (x, y) if given. Line units moved Safari, Chrome and Finder lists by
        a few lines only (scroll-v1 12-17: "scroll down" left the article title on screen)."""
        Q = self._quartz()
        if x is not None and y is not None:
            self.mouse_move(x, y)
            time.sleep(0.02)
        sign = {"up": 1, "down": -1, "left": 1, "right": -1}.get(direction)
        if sign is None:
            raise ValueError(f"no scroll direction {direction!r}")
        n = max(1, int(steps))
        each = max(1, int(round(abs(points) / n)))
        unit = getattr(Q, "kCGScrollEventUnitPixel", 0)
        for _i in range(n):
            if direction in ("up", "down"):
                ev = Q.CGEventCreateScrollWheelEvent(None, unit, 1, sign * each)
            else:
                ev = Q.CGEventCreateScrollWheelEvent(None, unit, 2, 0, sign * each)
            post(Q, ev)
            time.sleep(0.012)

    def screenshot(self) -> Shot:
        """The main display as PNG at its size in points, fitted to the model's image limits (fit_size).
        Needs the Screen Recording permission (checked first with CGPreflightScreenCaptureAccess when the call
        exists: no prompt). Uses /usr/sbin/screencapture (-x: no sound, -m: main display only) and /usr/bin/sips
        to resize, in a private temporary folder that is removed at once: nothing is kept on disk."""
        Q = self._quartz()
        pre = getattr(Q, "CGPreflightScreenCaptureAccess", None)
        if pre is not None and not pre():
            raise ScreenshotError("Screen Recording permission is missing (System Settings > Privacy & Security > "
                                  "Screen & System Audio Recording: add the app that runs fastcu, then restart it)")
        b = Q.CGDisplayBounds(Q.CGMainDisplayID())
        pw, ph = float(b.size.width), float(b.size.height)
        tw, th = fit_size(int(round(pw)), int(round(ph)))
        d = tempfile.mkdtemp(prefix="fastcu-shot-")
        try:
            raw, out = os.path.join(d, "raw.png"), os.path.join(d, "shot.png")
            r = self.run(["/usr/sbin/screencapture", "-x", "-m", "-t", "png", raw], timeout=15)
            if r.returncode != 0 or not os.path.exists(raw):
                raise ScreenshotError("screencapture failed: " + ((r.stderr or "").strip()[:160] or f"exit {r.returncode}"))
            r = self.run(["/usr/bin/sips", "-z", str(th), str(tw), raw, "--out", out], timeout=15)
            if r.returncode != 0 or not os.path.exists(out):
                raise ScreenshotError("sips could not resize the screenshot: " + (r.stderr or "").strip()[:160])
            with open(out, "rb") as f:
                data = f.read()
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if png_size(data) != (tw, th):
            raise ScreenshotError(f"the screenshot is {png_size(data)}, expected {(tw, th)}")
        return Shot(data, tw, th, pw, ph)
