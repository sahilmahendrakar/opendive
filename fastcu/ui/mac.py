"""The macOS shell of the interface (PyObjC + ctypes/Carbon). `python -m fastcu.live --ui` calls `run`.

    AppKit owns the main thread; the engine (fastcu.ui.engine.Engine: the session, the models) runs on a
    worker thread. Events cross through a thread-safe queue that a 20 ms main-thread timer drains into
    `evaluateJavaScript` of both pages (one call per page per tick; held back per page until its page has
    finished loading); commands come back through a WKScriptMessageHandler named "fastcu".

What it shows (HUD v2: the computer is the stage, the overlay is a small capsule):
  * an accessory app (no Dock icon) with a menu-bar item: Start / Stop Listening (with the shortcut), Type a
    Command, Act / Show me, Online hand-off, Quit. While not listening this is all there is on screen;
  * the HUD (hud/index.html: a 340 x 40 pt capsule, a confirmation card above it when one is asked) in a
    borderless, NON-ACTIVATING floating NSPanel at the bottom centre of the main screen, on all Spaces,
    beside full-screen apps. The panel is ordered out while the page shows nothing (`show_panel`: the page
    says so in its "layout" command; a non-idle state event shows it without waiting for the page), and it
    is only as big as the capsule (plus the card). Key focus (KeyFocus): the panel can become the key
    window only while a confirmation card is up, while its text field has the focus, or during a click into
    it; otherwise `canBecomeKeyWindow` is false, so it never takes the keyboard from the front app. To give
    the keyboard back it is ordered out and in again (orderOut: + orderFrontRegardless, with
    canBecomeKeyWindow already false), never `resignKeyWindow` (AppKit: never call it directly). The app is
    never activated;
  * an NSVisualEffectView behind the transparent web view for the material, masked to the capsule's and the
    card's rounded shapes (the page reports them with the "layout" command). The transparency relies on
    the private WebKit key `drawsBackground` (guarded); without it the page draws its own solid material in
    a rounded window ("opaque" mode: hud.css .fc-opaque) and the ring is not shown (an opaque full-screen
    window would hide the screen). FASTCU_UI_OPAQUE=1 forces it;
  * the ring (hud/ring.html) in a screen-sized, click-through, transparent window above normal windows and
    below the HUD, moved to the display the target is on (accessibility frames are top-left-origin global
    coordinates; AppKit frames bottom-left; `appkit_to_ax`, `place_ring`).

Keys and the mouse:
  * the start / stop shortcut (default control-option-space, `--ui-shortcut`) is a Carbon registered hot key
    (RegisterEventHotKey through ctypes): the system CONSUMES it (it does not also reach the front app,
    where Option-Space would type a non-breaking space), it needs no Accessibility / Input Monitoring
    permission, and Python runs only when it is pressed. Why not an active CGEventTap: its Python callback
    would sit in the path of every key press of the whole system (a slow callback or the GIL held by the
    engine thread delays all typing; the system disables a slow tap, kCGEventTapDisabledByTimeout, and it
    needs re-enabling), and it needs Input Monitoring. If the hot key cannot be registered (no Carbon, the
    combination is taken or refused: macOS 15 refuses Option-only and Option-Shift-only hot keys) the
    listen-only key monitor handles the shortcut and an error event says that the key then also reaches
    the front app;
  * Escape twice within 0.5 s stops everything (listen-only monitors: global + local);
  * "your input takes control back": while fastcu is acting or typing, a key press or a mouse click that is
    NOT fastcu's own stops everything (listen-only global monitor). fastcu's own events are recognised two
    independent ways (OwnInput): the marker SYNTHETIC_MARK in kCGEventSourceUserData (field 42, set by
    fastcu/live/macos.py on every event it posts), or, if the marker did not survive, a matching record in
    fastcu.live.macos.POSTED (key code + flags + characters, or click location, within 0.35 s). Pointer
    motion alone does not stop it.

Pure logic (tested on Linux, tests/test_ui_mac.py): parse_shortcut, carbon_modifiers, menu_key, wants_panel,
DoubleEsc, ShortcutGate, OwnInput, takes_control, KeyFocus, PageQueue, js_for_events, appkit_to_ax, screen_for,
place_ring, mask_rects, normalize_command, make_transparent, CarbonHotKey (against a fake Carbon).

NOTHING HERE HAS RUN ON A MAC YET: written against the AppKit / WebKit / Carbon documentation, imported
lazily so that `import fastcu.ui` works on Linux. docs/ui.md has the checklist for the first run.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from contextlib import contextmanager

from ..live.macos import KEYCODES, MODS_HELD, POSTED, SYNTHETIC_MARK
from ..mac.ax import MainThreadBusy
from . import events as E

HUD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hud")
DEFAULT_SHORTCUT = "ctrl-opt-space"
PANEL_W, PANEL_H, BOTTOM = 484, 56, 28           # points: the 460 x 52 capsule + 12 each side, 2 above and below; the height
                                                  # follows the page ("layout": the card grows it upwards)
OPAQUE_RADIUS = 26.0                              # opaque mode: the window is the capsule (its height / 2)
GLASS_ANIM_S = 0.35                               # glass pieces follow the page's shapes (the card grows out of the capsule)
GLASS_SPACING = 0.0                               # NSGlassEffectContainerView: pieces this close merge (0: only in motion)
GLASS_STYLE_REGULAR = 0
# the glass's tint by appearance, so that it can never turn against the page's text (near-black on light, near-white
# on dark): chosen by measurement, scripts/ui_offscreen_shot.py --contrast (results/ui-mac/README.md)
GLASS_TINT = {"light": (1.0, 1.0, 1.0, 0.0), "dark": (0.0, 0.0, 0.0, 0.0)}   # alpha 0: no tint (measured: a white
# or black tintColor lowered the contrast; light glass is 12.9:1 or better untinted over every backdrop)
# a veil inside each glass piece (its content view, same rounded shape). Real regular glass adapts its lightness to
# what is behind it: on the real screen, light glass over a black window went black under black text (1.1:1) and dark
# glass over a white window went light under white text (2.5:1). The veil keeps it on the text's side whatever is
# behind: measured on the real screen (results/ui-mac/README.md) the worst case is 9:1 or better at these alphas.
GLASS_VEIL = {"light": (1.0, 1.0, 1.0, 0.70), "dark": (0.0, 0.0, 0.0, 0.72)}
EVENT_NOT_HANDLED = -9874                         # eventNotHandledErr: let the next handler see the event
PAGE_BOTTOM_PAD = 2.0                             # index.html: #fastcu-hud { padding-bottom: 2px }
STATUS_SYMBOL, STATUS_SYMBOL_ON = "waveform.circle", "waveform.circle.fill"   # the menu-bar item (SF Symbols)
DEFAULT_HOLD = "ctrl-opt"                         # held alone: listening while held (push to talk); "" is off
HOLD_DELAY_S = 0.15                               # held this long with no other key: a hold, not a shortcut
HOLD_TAIL_S = 0.15                                # the microphone stays open this long after the keys are let go
MENU_SHORTCUT = "ctrl-opt-comma"                  # the menu at the pointer: reachable when the menu-bar item is hidden
                                                  # (a full menu bar puts it behind the notch)
PRODUCT = "OpenDive"                              # the name the person sees (menu bar, Quit); the code stays "fastcu"
ESC_ESC_S = 0.5
SHORTCUT_DEBOUNCE_S = 0.3
TICK_FAST_S, TICK_SLOW_S, TICK_REST_AFTER_S = 0.02, 0.25, 2.0   # the drain timer (Shell.set_tick)
WELCOME_AFTER_S = 0.8                             # the first run: the welcome opens this long after the start
PANEL_FADE_IN_S, PANEL_FADE_OUT_S = 0.18, 0.22     # the panel's own fade (material + window shadow), with the capsule's
SHADOW_AFTER_S = 0.1                              # after the text field opens or closes: the window shadow again
KEY_CHECK_S = 0.15                                # after giving activation back: still key? order out and in
FOCUS_CHECK_S = 0.25                              # after a click into the panel: give the keyboard back?
FIELD_WAIT_S = 60.0                               # fastcu's keys wait at most this long for the pill's field
MAIN_WAIT_S = 0.5                                 # the engine waits this long for the main thread to START a call (on_main)
QUERY_WAIT_S = 1.5                                # the panel waits this long for a focus query that has begun (own_focus):
                                                  # longer than one lasts when the front app hangs (ax.py message_timeout, 1 s)

# AppKit constants (numeric, so that this module imports without AppKit)
NS_ACCESSORY = 1                                  # NSApplicationActivationPolicyAccessory
NS_REGULAR = 0                                    # ...Regular: a Dock icon (the app; owner 12-18), a click = Settings
ACTING_STATES = ("thinking", "acting", "typing", "confirming", "handed_off")
DOT_RGB = (0x0A / 255, 0x7A / 255, 0xFF / 255)    # the HUD's accent (#0a7aff), as on tryopendive.com
DOT_FAINT_ALPHA = 0.4


def status_dot(state: str | None, listening: bool) -> str | None:
    """The menu bar's status dot next to the bird (owner, 12-18): none when not listening and idle, faint while
    listening, solid while working on a command (thinking, acting, typing, asking, handed off)."""
    if state in ACTING_STATES:
        return "solid"
    if listening or state == "listening":
        return "faint"
    return None


def dock_icon(env=None) -> bool:
    """A Dock icon for the app (OPENDIVE_APP), not for the developer copy; FASTCU_DOCK=1/0 overrides."""
    env = os.environ if env is None else env
    if env.get("FASTCU_DOCK") in ("0", "1"):
        return env["FASTCU_DOCK"] == "1"
    return bool(env.get("OPENDIVE_APP"))
STYLE_BORDERLESS, STYLE_NONACTIVATING = 0, 1 << 7  # NSWindowStyleMaskBorderless / ...NonactivatingPanel
BACKING_BUFFERED = 2
LEVEL_STATUS = 25                                 # NSStatusWindowLevel (kCGStatusWindowLevel)
JOIN_ALL_SPACES, STATIONARY, IGNORES_CYCLE, FULLSCREEN_AUX = 1 << 0, 1 << 4, 1 << 6, 1 << 8
EV_LEFT_DOWN, EV_LEFT_UP, EV_RIGHT_DOWN, EV_KEYDOWN, EV_OTHER_DOWN = 1, 2, 3, 10, 25   # NSEventType
MASK_KEYDOWN = 1 << EV_KEYDOWN
EV_FLAGS_CHANGED = 12                             # NSEventTypeFlagsChanged: a modifier key went down or up
MASK_FLAGS = 1 << EV_FLAGS_CHANGED
MASK_MOUSEDOWN = (1 << EV_LEFT_DOWN) | (1 << EV_RIGHT_DOWN) | (1 << EV_OTHER_DOWN)
FLAG_SHIFT, FLAG_CTRL, FLAG_OPT, FLAG_CMD = 1 << 17, 1 << 18, 1 << 19, 1 << 20
MODS = FLAG_SHIFT | FLAG_CTRL | FLAG_OPT | FLAG_CMD
MATERIAL_HUD, MATERIAL_POPOVER, BLEND_BEHIND, STATE_ACTIVE = 13, 6, 0, 1
# HUD v4 "Frosted": the system's frosted material behind each surface (as Spotlight and popovers), the page puts
# its tone (--veil) over it and draws the edge and rims; macOS draws the drop shadow from the surfaces' outline.
# FASTCU_UI_MATERIAL=hud picks the HUD material instead; FASTCU_UI_GLASS=1 the v3 Liquid Glass path.
MATERIAL_V4 = {"popover": MATERIAL_POPOVER, "hud": MATERIAL_HUD}
SOURCE_USER_DATA = 42                             # kCGEventSourceUserData
ACTIVITY_USER_INITIATED_ALLOW_IDLE_SLEEP = 0x00EFFFFF   # NSActivityUserInitiatedAllowingIdleSystemSleep
INJECT_AT_DOCUMENT_START = 0                      # WKUserScriptInjectionTimeAtDocumentStart


def log(msg: str) -> None:
    print(f"[fastcu ui] {msg}", file=sys.stderr, flush=True)


DEBUG = os.environ.get("FASTCU_UI_DEBUG") == "1"
OFFSCREEN_DX = -20000.0 if os.environ.get("FASTCU_UI_OFFSCREEN") == "1" else 0.0   # debugging: windows off every screen


def dlog(msg: str) -> None:
    """Key focus and activation traces for the first Mac runs (FASTCU_UI_DEBUG=1)."""
    if DEBUG:
        log(f"debug {time.monotonic():.3f} {msg}")


# ---------------------------------------------------------------- the shortcut

_MOD_FLAGS = {"ctrl": FLAG_CTRL, "control": FLAG_CTRL, "opt": FLAG_OPT, "option": FLAG_OPT, "alt": FLAG_OPT,
              "cmd": FLAG_CMD, "command": FLAG_CMD, "shift": FLAG_SHIFT}


def parse_shortcut(s: str) -> tuple[int, int]:
    """"ctrl-opt-space" -> (key code, NSEvent modifier flags)."""
    parts = s.lower().replace("+", "-").split("-")
    key, mods = parts[-1], parts[:-1]
    if key not in KEYCODES or any(m not in _MOD_FLAGS for m in mods) or not mods:
        raise ValueError(f"cannot use {s!r} as the shortcut (modifiers + one key, e.g. ctrl-opt-space)")
    f = 0
    for m in mods:
        f |= _MOD_FLAGS[m]
    return KEYCODES[key], f


# Carbon (Events.h): cmdKey, shiftKey, optionKey, controlKey
CARBON_CMD, CARBON_SHIFT, CARBON_OPT, CARBON_CTRL = 1 << 8, 1 << 9, 1 << 11, 1 << 12


def carbon_modifiers(ns_flags: int) -> int:
    """NSEvent modifier flags -> the Carbon modifiers RegisterEventHotKey takes."""
    out = 0
    for ns, carbon in ((FLAG_CMD, CARBON_CMD), (FLAG_SHIFT, CARBON_SHIFT), (FLAG_OPT, CARBON_OPT),
                       (FLAG_CTRL, CARBON_CTRL)):
        if ns_flags & ns:
            out |= carbon
    return out


def shortcut_label(s: str) -> str:
    """"ctrl-opt-space" -> "⌃⌥Space" (shown in the HUD)."""
    sym = {"ctrl": "⌃", "control": "⌃", "opt": "⌥", "option": "⌥", "alt": "⌥",
           "cmd": "⌘", "command": "⌘", "shift": "⇧"}
    parts = s.lower().replace("+", "-").split("-")
    return "".join(sym.get(p, "") for p in parts[:-1]) + parts[-1].capitalize()


def shortcut_command(state: str, listening: bool) -> str:
    """What the shortcut does now: "listen" when nothing is going on, else "stop"."""
    return "listen" if state in ("idle", "stopped") and not listening else "stop"


def menu_key(s: str):
    """A shortcut as an NSMenuItem shows it: (key equivalent, modifier mask), or None when the key has no
    one-character equivalent (then the menu item has no shortcut next to it). Display only: the hot key acts."""
    if not s:
        return None
    try:
        _, flags = parse_shortcut(s)
    except ValueError:
        return None
    key = s.lower().replace("+", "-").split("-")[-1]
    key = {"space": " ", "return": "\r", "tab": "\t"}.get(key, key)
    return (key, flags) if len(key) == 1 else None


def page_hide_is_stale(state: str, listening: bool) -> bool:
    """The page reports its layout asynchronously: a "nothing to show" written before it saw the newest state
    must not hide the panel the shell just showed for that state (on the Mac: the capsule flashed and went
    while listening). Hiding is the page's call only while the engine is idle and not listening."""
    return listening or state not in ("idle", "stopped")


def wants_panel(e: dict) -> bool:
    """An event after which the HUD has something on screen whatever the page has said so far: the shell
    shows its panel at once (a page in a hidden window may be slow to say it). Hiding is the page's call."""
    t = e.get("type")
    return (t == "state" and e.get("state") != "idle") or (t == "confirm" and bool(e.get("asked")))


def parse_hold(s: str) -> int:
    """"ctrl-opt" -> the NSEvent modifier flags that are held to talk: two modifiers or more, no key."""
    parts = [p for p in s.lower().replace("+", "-").split("-") if p]
    if any(p not in _MOD_FLAGS for p in parts) or len({_MOD_FLAGS[p] for p in parts if p in _MOD_FLAGS}) < 2:
        raise ValueError(f"cannot use {s!r} as the hold keys (two modifiers or more, no other key, e.g. ctrl-opt)")
    f = 0
    for p in parts:
        f |= _MOD_FLAGS[p]
    return f


def hold_label(s: str) -> str:
    sym = {"ctrl": "⌃", "control": "⌃", "opt": "⌥", "option": "⌥", "alt": "⌥", "cmd": "⌘", "command": "⌘", "shift": "⇧"}
    return "".join(sym.get(p, "") for p in s.lower().replace("+", "-").split("-"))


class HoldToTalk:
    """Push to talk on modifier keys alone (owner, 2026-12-15: "a hotkey that only listens while i hold the
    button ... like if just do control option"). The shell feeds it what it sees:

      flags(mods, t)  the modifiers changed. Exactly the hold keys down: a hold may begin. Anything else (one
                      let go, another modifier added): over; "stop" when this hold had started the listening.
      key()           a key went down or a hot key fired while they were held: a shortcut (Control-Option-Space),
                      not a hold. "cancel" when this hold had already started the listening.
                      "restore" when it had only taken over listening that was already on.
      due(t, free, takeover)  asked on every tick: True once, `delay_s` after the keys went down with no other
                      key: start listening now (`free`: nothing is listening yet), or take over the listening
                      that is already on (`takeover`; owner's tries, 2026-12-15: a held line was cut in pieces
                      at its pauses because listening had been left on by the shortcut). Either way the command
                      then ends when the keys are let go, not at a pause, and listening goes off."""

    def __init__(self, flags: int, delay_s: float = HOLD_DELAY_S):
        self.mods, self.delay_s = flags, delay_s
        self.down_at: float | None = None
        self.on = self.spoilt = self.took = False

    @property
    def waiting(self) -> bool:
        return self.down_at is not None and not self.on and not self.spoilt

    def flags(self, mods: int, t: float) -> str | None:
        if mods & MODS == self.mods:
            if self.down_at is None:
                self.down_at, self.on, self.spoilt, self.took = t, False, False, False
            return None
        was_on = self.on
        self.down_at, self.on, self.spoilt, self.took = None, False, False, False
        return "stop" if was_on else None

    def key(self) -> str | None:
        if self.down_at is None:
            return None
        was_on, took = self.on, self.took
        self.on, self.spoilt, self.took = False, True, False
        return ("restore" if took else "cancel") if was_on else None

    def due(self, t: float, free: bool, takeover: bool = False) -> bool:
        if not self.waiting or t - self.down_at < self.delay_s:
            return False
        if not free and not takeover:
            self.spoilt = True
            return False
        self.on, self.took = True, not free
        return True


class ShortcutGate:
    """The shortcut can arrive twice (the hot key and, should the system ever pass it on, the key monitor):
    one press within SHORTCUT_DEBOUNCE_S counts once."""

    def __init__(self, debounce_s: float = SHORTCUT_DEBOUNCE_S):
        self.debounce_s, self.last = debounce_s, None

    def accept(self, t: float) -> bool:
        if self.last is not None and t - self.last < self.debounce_s:
            return False
        self.last = t
        return True


# ctypes declarations for Carbon's hot keys (HIToolbox, CarbonEvents.h)
class EventHotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


class EventTypeSpec(ctypes.Structure):
    _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]


EVENT_HANDLER = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
K_EVENT_CLASS_KEYBOARD = 0x6B657962               # 'keyb'
K_EVENT_HOTKEY_PRESSED = 5
K_EVENT_PARAM_DIRECT_OBJECT = 0x2D2D2D2D          # '----'
TYPE_EVENT_HOTKEY_ID = 0x686B6964                 # 'hkid'
HOTKEY_SIGNATURE = SYNTHETIC_MARK                 # 'fcu1'
CARBON_PATH = "/System/Library/Frameworks/Carbon.framework/Carbon"


def _declare_carbon(lib) -> None:
    """argtypes / restype for a real ctypes CDLL (a test's fake has plain functions)."""
    if not isinstance(lib, ctypes.CDLL):
        return
    P, U32, VP = ctypes.POINTER, ctypes.c_uint32, ctypes.c_void_p
    sigs = {
        "GetApplicationEventTarget": ([], VP),
        "InstallEventHandler": ([VP, EVENT_HANDLER, ctypes.c_ulong, P(EventTypeSpec), VP, P(VP)], ctypes.c_int32),
        "RemoveEventHandler": ([VP], ctypes.c_int32),
        "RegisterEventHotKey": ([U32, U32, EventHotKeyID, VP, U32, P(VP)], ctypes.c_int32),
        "UnregisterEventHotKey": ([VP], ctypes.c_int32),
        "GetEventParameter": ([VP, U32, U32, VP, ctypes.c_ulong, VP, P(EventHotKeyID)], ctypes.c_int32),
    }
    for name, (args, res) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res


class CarbonHotKey:
    """One system-wide hot key: RegisterEventHotKey + an event handler on the application event target.

    The system consumes the key combination (the front app never sees it); the handler runs on the main
    thread (from the AppKit run loop) and only for this key. `register()` returns 0 or the OSStatus / an
    error string; `close()` unregisters (idempotent). `lib` is ctypes.CDLL(CARBON_PATH), or a fake."""

    def __init__(self, key_code: int, ns_flags: int, callback, lib=None, hotkey_id: int = 1):
        self.key_code, self.mods = key_code, carbon_modifiers(ns_flags)
        self.callback, self.lib, self.hotkey_id = callback, lib, hotkey_id
        self.hotkey_ref = ctypes.c_void_p()
        self.handler_ref = ctypes.c_void_p()
        self._cfunc = EVENT_HANDLER(self._on_event)   # kept alive here: Carbon holds only the pointer
        self.registered = False

    def register(self):
        try:
            if self.lib is None:
                self.lib = ctypes.CDLL(CARBON_PATH)
            _declare_carbon(self.lib)
            target = self.lib.GetApplicationEventTarget()
            spec = EventTypeSpec(K_EVENT_CLASS_KEYBOARD, K_EVENT_HOTKEY_PRESSED)
            st = self.lib.InstallEventHandler(target, self._cfunc, 1, ctypes.pointer(spec), None,
                                              ctypes.pointer(self.handler_ref))
            if st != 0:
                return st
            st = self.lib.RegisterEventHotKey(self.key_code, self.mods, EventHotKeyID(HOTKEY_SIGNATURE, self.hotkey_id),
                                              target, 0, ctypes.pointer(self.hotkey_ref))
            if st != 0:
                self.lib.RemoveEventHandler(self.handler_ref)
                self.handler_ref = ctypes.c_void_p()
                return st
        except (OSError, AttributeError, TypeError, ctypes.ArgumentError) as e:
            return f"{type(e).__name__}: {e}"
        self.registered = True
        return 0

    def _on_event(self, call_ref, event, user_data) -> int:
        try:
            hk = EventHotKeyID()
            st = self.lib.GetEventParameter(event, K_EVENT_PARAM_DIRECT_OBJECT, TYPE_EVENT_HOTKEY_ID, None,
                                            ctypes.sizeof(hk), None, ctypes.pointer(hk))
            if st == 0 and hk.signature == HOTKEY_SIGNATURE and hk.id == self.hotkey_id:
                self.callback()
                return 0
        except Exception as e:                         # never into Carbon
            log(f"hot key handler: {type(e).__name__}: {e}")
            return 0
        return EVENT_NOT_HANDLED                       # another hot key of this process: its own handler takes it

    def close(self) -> None:
        if not self.registered:
            return
        self.registered = False
        try:
            self.lib.UnregisterEventHotKey(self.hotkey_ref)
            self.lib.RemoveEventHandler(self.handler_ref)
        except Exception as e:
            log(f"hot key close: {type(e).__name__}: {e}")


# ---------------------------------------------------------------- Escape twice, your own input

class DoubleEsc:
    """Escape twice within `window_s` (key repeats do not count)."""

    def __init__(self, window_s: float = ESC_ESC_S):
        self.window_s, self.last = window_s, None

    def press(self, t: float, repeat: bool = False) -> bool:
        if repeat:
            return False
        if self.last is not None and t - self.last < self.window_s:
            self.last = None
            return True
        self.last = t
        return False


class OwnInput:
    """Is an observed key-down / mouse-down fastcu's own? Two independent tests: the marker (field 42 of the
    CGEvent behind the NSEvent equals SYNTHETIC_MARK), or a matching record of what fastcu just posted
    (fastcu.live.macos.PostedEvents.claim). A marked event also claims its record, so that the records stay
    in step with what is seen."""

    def __init__(self, posted=POSTED):
        self.posted = posted
        self.by_marker = self.by_record = 0

    def is_ours(self, obs: dict, now: float | None = None) -> bool:
        claimed = self.posted.claim(obs["kind"], obs.get("code"), obs.get("flags") or 0, obs.get("chars"),
                                    obs.get("loc"), now=now)
        if obs.get("marker") == SYNTHETIC_MARK:
            self.by_marker += 1
            return True
        if claimed:
            self.by_record += 1
        return claimed


def takes_control(state: str, ours: bool, panel_is_key: bool) -> bool:
    """The person's own key or click while fastcu acts or types (not into fastcu's own panel)."""
    return not ours and not panel_is_key and state in ("acting", "typing")


def observe(ev, Quartz) -> dict:
    """An NSEvent (key-down or mouse-down) as plain values for OwnInput."""
    t = int(ev.type())
    kind = "key" if t == EV_KEYDOWN else "mouse"
    cg = ev.CGEvent()
    obs = {"kind": kind, "marker": None, "code": None, "flags": 0, "chars": None, "loc": None}
    if cg is not None:
        obs["marker"] = int(Quartz.CGEventGetIntegerValueField(cg, SOURCE_USER_DATA))
        p = Quartz.CGEventGetLocation(cg)                # top-left global points, as posted
        obs["loc"] = (float(p.x), float(p.y))
    if kind == "key":
        obs["code"] = int(ev.keyCode())
        obs["flags"] = int(ev.modifierFlags()) & MODS
        try:
            obs["chars"] = str(ev.characters())
        except Exception:
            obs["chars"] = None
    return obs


# ---------------------------------------------------------------- key focus of the panel

class KeyFocus:
    """When may the HUD panel be the key window? Only while it needs the keyboard: a confirmation card is up
    (Return / Escape answer it), its text field has the focus, or a click into the panel is in progress.
    Everything else leaves the keyboard with the front app. Methods return "make_key", "relinquish" or None
    for the shell to carry out.

    Before fastcu posts a key (live typing, a key combination), `leave()`: the keyboard goes back to the front
    app first, also when the person was typing in the field or a card is up (fastcu's keys would otherwise
    land in the pill, or answer the card)."""

    def __init__(self):
        self.card = self.field = self.clicking = False

    def wants_key(self) -> bool:
        return self.card or self.field or self.clicking

    def _drop(self, what: str):
        was = self.wants_key()
        setattr(self, what, False)
        return "relinquish" if was and not self.wants_key() else None

    def on_event(self, e: dict):
        t = e.get("type")
        if t == "confirm" and e.get("asked"):
            self.card = True
            return "make_key"
        if t == "confirm_result" or t == "hello" or (t == "command" and e.get("phase") == "end") or \
                (t == "state" and e.get("state") in ("stopped", "idle")):
            return self._drop("card") if self.card else None
        return None

    def leave(self):
        self.card = self.field = self.clicking = False
        return "relinquish"

    def on_focus(self, on: bool):
        if on:
            self.field = True
            return None
        return self._drop("field")

    def mouse_down(self) -> None:
        self.clicking = True

    def mouse_up(self) -> None:
        self.clicking = False

    def check(self):
        """After a click: nothing in the panel needs the keyboard any more -> give it back."""
        return None if self.wants_key() else "relinquish"

    def resigned(self) -> None:
        """The panel lost key status (the person clicked another window): the field is no longer focused."""
        self.field = self.clicking = False


class MainJob:
    """One call handed to the main thread. Whoever takes `claim` first decides: the main thread runs it, or the
    engine gives up and it never runs (a press must not fire late). Nothing ever waits for `claim`."""

    def __init__(self, fn):
        self.fn, self.claim, self.done = fn, threading.Lock(), threading.Event()
        self.result = self.error = None

    def run(self) -> None:
        if not self.claim.acquire(blocking=False):
            return
        try:
            self.result = self.fn()
        except Exception as e:                     # raised again on the engine thread
            self.error = e
        finally:
            self.done.set()

    def cancel(self) -> bool:
        return self.claim.acquire(blocking=False)


# ---------------------------------------------------------------- the pages

class PageQueue:
    """Events for one web view: held back until its page has finished loading (evaluateJavaScript before
    that is lost), then sent in order. A `hello` resets the page, so what was held before it is dropped."""

    def __init__(self, cap: int = 2000):
        self.loaded, self.pending, self.cap = False, [], cap

    def push(self, e: dict) -> list:
        if self.loaded:
            return [e]
        if e.get("type") == "hello":
            self.pending = []
        self.pending.append(e)
        if len(self.pending) > self.cap:
            self.pending = self.pending[-self.cap:]
        return []

    def page_loaded(self) -> list:
        self.loaded = True
        out, self.pending = self.pending, []
        return out

    def page_gone(self) -> None:
        """The web content process ended (it is reloaded): hold events again."""
        self.loaded = False


def js_for_events(events: list) -> str:
    """One evaluateJavaScript call for a batch of events; one failing event does not stop the others."""
    return ("(function (E) { var f = window.fastcu; if (!f || !f.onEvent) return;"
            " for (var i = 0; i < E.length; i++) { try { f.onEvent(E[i]); } catch (x) {} } })(" +
            json.dumps(events) + ");")


TYPE_INPUT_JS = "(function () { var f = window.fastcu; if (f && f.typeInput) f.typeInput(); })();"


def to_python(obj):
    """A WKScriptMessage body (NSDictionary / NSArray / NSNumber / NSString / NSNull) as plain Python."""
    if obj is None or type(obj).__name__ in ("NSNull", "_NSNull"):
        return None
    if isinstance(obj, (str, bool, int, float)):
        return obj
    if hasattr(obj, "keys"):
        return {str(k): to_python(obj[k]) for k in obj.keys()}
    if hasattr(obj, "__iter__"):
        return [to_python(x) for x in obj]
    return obj


def normalize_command(c):
    """JavaScript numbers arrive as NSNumber doubles (3 -> 3.0) and booleans may arrive as 0 / 1: make them
    the types the schema wants (fields that must be int / bool), so that e.g. a confirmation id validates."""
    if not isinstance(c, dict):
        return c
    spec = {**E.COMMANDS.get(c.get("cmd"), {}), **E.CMD_OPTIONAL.get(c.get("cmd"), {}), "v": (int,)}
    out = dict(c)
    for f, types in spec.items():
        x = out.get(f)
        if x is None or isinstance(x, bool):
            continue
        if bool in types and isinstance(x, (int, float)) and x in (0, 1):
            out[f] = bool(x)
        elif int in types and float not in types and isinstance(x, float) and x.is_integer():
            out[f] = int(x)
    return out


def make_transparent(wv, clear_color) -> bool:
    """Make a WKWebView draw no background of its own. The only switch that does it on macOS is the private
    KVC key `drawsBackground` (guarded: an NSUnknownKeyException becomes False here); the public
    `underPageBackgroundColor` (macOS 12+) is cleared too but only covers what shows past the page's edges.
    True only when the key was accepted and reads back as off."""
    ok = False
    try:
        wv.setValue_forKey_(False, "drawsBackground")
        ok = not bool(wv.valueForKey_("drawsBackground"))
    except Exception:
        ok = False
    try:
        wv.setUnderPageBackgroundColor_(clear_color)
    except Exception:
        pass
    return ok


def boot_script(shortcut: str, opaque: bool) -> str:
    """The user script injected at document start: what the page needs from the shell before it builds."""
    cfg = json.dumps({"shortcut": shortcut_label(shortcut), "opaque": bool(opaque)})
    return f"window.fastcu = Object.assign(window.fastcu || {{}}, {cfg});"


# ---------------------------------------------------------------- coordinates

def appkit_to_ax(frame, primary_h: float):
    """A rectangle between AppKit global coordinates (origin bottom-left of the primary display, y up) and
    accessibility / CG global coordinates (origin top-left of the primary display, y down). Its own inverse."""
    x, y, w, h = (float(v) for v in frame)
    return (x, primary_h - y - h, w, h)


ax_to_appkit = appkit_to_ax


def screen_for(rect_ax, screens_appkit: list, primary_h: float) -> int:
    """The display a rectangle (AX coordinates) is on: the one containing its centre, else the one it
    overlaps most, else 0 (the primary display). `screens_appkit`: NSScreen frames, primary first."""
    x, y, w, h = rect_ax
    cx, cy = x + w / 2, y + h / 2
    best, area = 0, 0.0
    for i, f in enumerate(screens_appkit):
        sx, sy, sw, sh = appkit_to_ax(f, primary_h)
        if sx <= cx < sx + sw and sy <= cy < sy + sh:
            return i
        ow = max(0.0, min(x + w, sx + sw) - max(x, sx))
        oh = max(0.0, min(y + h, sy + sh) - max(y, sy))
        if ow * oh > area:
            best, area = i, ow * oh
    return best


def place_ring(rect_ax, screens_appkit: list, primary_h: float):
    """(display index, the rectangle in the ring page's coordinates on that display: points from the
    display's top-left corner)."""
    i = screen_for(rect_ax, screens_appkit, primary_h)
    sx, sy, _, _ = appkit_to_ax(screens_appkit[i], primary_h)
    x, y, w, h = rect_ax
    return i, [float(x - sx), float(y - sy), float(w), float(h)]


def panel_origin(visible_frame, panel_w: float, bottom: float = BOTTOM):
    """Bottom centre of a screen's visible frame (AppKit coordinates)."""
    x, y, w, h = visible_frame
    return x + (w - panel_w) / 2, y + bottom


def mask_rects(width: float, height: float, surfaces: list, panel_w: float, bottom_pad: float = PAGE_BOTTOM_PAD):
    """The page's rounded shapes ([x, y, w, h, r] from the HUD root's top-left; the root is centred
    horizontally and sits `bottom_pad` above the web view's bottom edge) as rectangles of the material's
    mask image (bottom-left origin, not flipped): [(x, y, w, h, r)]."""
    off_x = (panel_w - float(width)) / 2
    out = []
    for x, y, w, h, r in surfaces:
        out.append((off_x + float(x), bottom_pad + float(height) - (float(y) + float(h)), float(w), float(h), float(r)))
    return out


def glass_classes():
    """(NSGlassEffectView, NSGlassEffectContainerView) on macOS 26, else (None, None)."""
    try:
        import objc
        gv = objc.lookUpClass("NSGlassEffectView")
    except Exception:
        return None, None
    try:
        gc = objc.lookUpClass("NSGlassEffectContainerView")
    except Exception:
        gc = None
    return gv, gc


def panel_height(page_height: float) -> float:
    return max(float(PANEL_H), float(page_height) + 2 * PAGE_BOTTOM_PAD)


# ---------------------------------------------------------------- Objective-C classes (defined once)

_CLASSES: dict = {}


def _guard(fn, *a):
    """Run a Python callback from Objective-C; an exception is logged, never raised into AppKit."""
    try:
        return fn(*a)
    except Exception as e:
        log(f"{getattr(fn, '__name__', fn)}: {type(e).__name__}: {e}")
        return None


def objc_classes() -> dict:
    """The Objective-C classes, defined once per process (a second Shell or build reuses them; defining
    them again would fail with "overriding existing Objective-C class"). Each instance finds its Shell in
    its Python attribute `shell`."""
    if _CLASSES:
        return _CLASSES
    import objc
    import AppKit
    import WebKit
    from Foundation import NSObject

    names = ("FastcuPanel", "FastcuHandler", "FastcuWebView")
    try:                                       # defined by an earlier copy of this module (importlib.reload)
        found = {n: objc.lookUpClass(n) for n in names}
        _CLASSES.update(Panel=found["FastcuPanel"], Handler=found["FastcuHandler"], WebView=found["FastcuWebView"])
        return _CLASSES
    except objc.nosuchclass_error:
        pass

    protocols = []
    for p in ("WKScriptMessageHandler", "WKNavigationDelegate", "NSMenuDelegate", "NSApplicationDelegate"):
        try:
            protocols.append(objc.protocolNamed(p))
        except Exception:
            pass

    class FastcuPanel(AppKit.NSPanel):
        def canBecomeKeyWindow(self):
            sh = getattr(self, "shell", None)
            return bool(sh is not None and sh.focus.wants_key())

        def canBecomeMainWindow(self):
            return False

        def sendEvent_(self, event):
            sh = getattr(self, "shell", None)
            t = int(event.type())
            if sh is not None and t == EV_LEFT_DOWN:
                sh.focus.mouse_down()              # before AppKit decides whether a click makes it key
            objc.super(FastcuPanel, self).sendEvent_(event)
            if sh is not None and t == EV_LEFT_UP:
                _guard(sh.after_click)

        def becomeKeyWindow(self):             # overridden (AppKit calls it), never called by fastcu
            sh = getattr(self, "shell", None)
            if sh is not None:                 # the app that had the keyboard (still frontmost at this point)
                sh.front_before_key = _guard(lambda: AppKit.NSWorkspace.sharedWorkspace().frontmostApplication())
                sh.panel_takes_key()
            objc.super(FastcuPanel, self).becomeKeyWindow()
            dlog("panel became key")

        def resignKeyWindow(self):             # overridden (AppKit calls it), never called by fastcu
            objc.super(FastcuPanel, self).resignKeyWindow()
            dlog("panel resigned key")
            sh = getattr(self, "shell", None)
            if sh is not None:
                sh.panel_key.clear()
                sh.focus.resigned()

    class FastcuHandler(NSObject, protocols=protocols):
        def userContentController_didReceiveScriptMessage_(self, ucc, message):
            _guard(self.shell.on_command, to_python(message.body()))

        def webView_didFinishNavigation_(self, wv, nav):
            _guard(self.shell.page_loaded, wv)

        def webView_didFailNavigation_withError_(self, wv, nav, err):
            log(f"page failed: {err}")

        def webView_didFailProvisionalNavigation_withError_(self, wv, nav, err):
            log(f"page failed to load: {err}")

        def webViewWebContentProcessDidTerminate_(self, wv):
            _guard(self.shell.page_crashed, wv)

        def toggleListen_(self, sender):
            _guard(self.shell.toggle_listen)

        def typeCommand_(self, sender):
            _guard(self.shell.type_input)

        def setShow_(self, sender):
            _guard(self.shell.engine.command, E.command("mode", mode="show"))

        def setAct_(self, sender):
            _guard(self.shell.engine.command, E.command("mode", mode="act"))

        def toggleHandoff_(self, sender):        # hand-off mode switch (fastcu.agent, docs/handoff.md)
            st = getattr(self.shell.engine.tr, "handoff_status", None) or {}
            _guard(self.shell.engine.command,
                   E.command("handoff_mode", mode="local" if st.get("mode") == "online" else "online"))

        def quit_(self, sender):
            _guard(self.shell.quit)

        def openSettings_(self, sender):         # the menu's Settings… (and Cmd-comma while a window is key)
            _guard(self.shell.open_settings)

        def openAbout_(self, sender):
            _guard(self.shell.open_settings, "about")

        def applicationDidBecomeActive_(self, note):
            """A Dock app can come forward with nothing to show (the app in front was hidden or quit, Cmd-Tab):
            it steps back a moment later unless a window of its own opened (Settings from the Dock)."""
            self.performSelector_withObject_afterDelay_("stepBack:", None, 0.4)

        def stepBack_(self, obj):
            _guard(self.shell.step_back)

        def applicationShouldHandleReopen_hasVisibleWindows_(self, app, visible):
            """Opening OpenDive again (Finder, Spotlight, the Dock) while it runs: its Settings window."""
            _guard(self.shell.open_settings)
            return False

        def openWelcome_(self, obj):             # the first run: the onboarding, once (fastcu/ui/prefs.py first_run)
            _guard(self.shell.open_onboarding)

        def drain_(self, timer):
            _guard(self.shell.drain)

        def keyCheck_(self, obj):
            _guard(self.shell.reorder_unkey)

        def focusCheck_(self, obj):
            _guard(self.shell.focus_check)

        def leavePanel_(self, obj):
            _guard(self.shell.leave_panel)

        def runJob_(self, job):
            _guard(job.run)

        def menuNeedsUpdate_(self, menu):
            _guard(self.shell.update_menu)

    class FastcuWebView(WebKit.WKWebView):
        # The panel is never key at rest, and WKWebView does not take the first mouse: without this, a click
        # into the HUD only made the panel key, the page never saw it (the text field did not get the focus,
        # so KeyFocus gave the keyboard back 0.25 s later) and a pill button needed a second click.
        def acceptsFirstMouse_(self, event):
            return True

    _CLASSES.update(Panel=FastcuPanel, Handler=FastcuHandler, WebView=FastcuWebView)
    return _CLASSES


# ---------------------------------------------------------------- the shell

class Shell:
    """Everything on the main thread. `run()` blocks until Quit."""

    def __init__(self, engine, outbox: "queue.Queue", shortcut: str = DEFAULT_SHORTCUT, hud_dir: str = HUD_DIR,
                 type_shortcut: str = "", hold: str = "", prefs=None):
        self.engine, self.outbox = engine, outbox
        self.prefs = prefs                         # fastcu.ui.prefs.Prefs: the Settings window's state (or None)
        self.settings_win = None                   # fastcu.ui.mac_settings.SettingsWindow, built on first open
        self.onboarding = None                     # fastcu.ui.mac_onboarding.OnboardingWindow (the first run)
        self._keys_down = False                    # the hold keys, as the onboarding's keycaps last showed them
        self.shortcuts_paused = False              # the Settings window is recording a new shortcut
        self.hold_keys = hold or ""                # modifiers held alone to talk ("ctrl-opt"); "": no such thing
        self.hold = HoldToTalk(parse_hold(hold)) if hold else None
        self.primed = False                        # the microphone was opened ahead for a hold that may come
        self.shortcut = shortcut
        self.key_code, self.key_flags = parse_shortcut(shortcut)
        self.type_shortcut = type_shortcut or ""   # optional second hot key: the capsule's text field
        self.type_key = parse_shortcut(type_shortcut) if type_shortcut else None
        self.type_hotkey: CarbonHotKey | None = None
        self.visible = False                   # the HUD panel is on screen (nothing is, while not listening)
        self.hud_dir = hud_dir
        self.esc = DoubleEsc()
        self.shortcut_gate = ShortcutGate()
        self.own = OwnInput()
        self.focus = KeyFocus()
        self.monitors: list = []
        self.queues: dict = {}                 # "hud" / "ring" -> PageQueue
        self.views: dict = {}                  # "hud" / "ring" -> WKWebView
        self.hotkey: CarbonHotKey | None = None
        self.opaque = os.environ.get("FASTCU_UI_OPAQUE") == "1"
        self.ring = None
        self.ring_screen = 0
        self.timer, self.tick_fast, self.last_event_t = None, None, time.monotonic()
        self.activity = None
        self.notices: list = []                # the shell's own error events, shown again after every hello
        self.panel_key = threading.Event()     # mirrors "the panel is the key window" for the engine thread
        self._left = threading.Event()
        self.focus_query = threading.Lock()    # held while the engine asks macOS which app has the keyboard
        self._down = False
        self.front_before_key = None           # NSRunningApplication frontmost when the panel last became key

    # -- building
    def build(self):
        import AppKit
        import Quartz
        import WebKit
        C = objc_classes()
        self.AppKit, self.WebKit, self.Quartz = AppKit, WebKit, Quartz
        app = AppKit.NSApplication.sharedApplication()
        # the Dock icon (the app): it never activates itself while listening or acting (the capsule is a
        # non-activating panel); only a window the person opens (Settings, the onboarding) brings it forward,
        # and then OpenDive may act on its own Settings like any front app
        app.setActivationPolicy_(NS_REGULAR if dock_icon() else NS_ACCESSORY)
        self.app = app
        self.handler = C["Handler"].alloc().init()
        self.handler.shell = self
        if app.delegate() is None:             # opening the app again while it runs shows Settings (the reopen event)
            app.setDelegate_(self.handler)
        # an accessory app that is never active is a candidate for App Nap: its timer would be coalesced
        # to seconds. The token is kept for the life of the shell.
        self.activity = AppKit.NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            ACTIVITY_USER_INITIATED_ALLOW_IDLE_SLEEP, "OpenDive interface")

        # the HUD panel (created first: its web view decides whether this Mac gets the transparent look)
        vf = AppKit.NSScreen.mainScreen().visibleFrame()
        x, y = panel_origin((vf.origin.x, vf.origin.y, vf.size.width, vf.size.height), PANEL_W)
        x += OFFSCREEN_DX
        panel = C["Panel"].alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(x, y, PANEL_W, PANEL_H), STYLE_BORDERLESS | STYLE_NONACTIVATING, BACKING_BUFFERED, False)
        panel.shell = self
        panel.setFloatingPanel_(True)
        panel.setBecomesKeyOnlyIfNeeded_(False)   # key only when canBecomeKeyWindow (KeyFocus) says so
        panel.setWorksWhenModal_(True)
        panel.setHidesOnDeactivate_(False)        # the app is never active: never hide for that
        _guard(panel.setCanHide_, False)          # a Dock app stepping back (NSApp.hide_) keeps the capsule
        panel.setLevel_(LEVEL_STATUS)
        panel.setCollectionBehavior_(JOIN_ALL_SPACES | STATIONARY | IGNORES_CYCLE | FULLSCREEN_AUX)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setMovableByWindowBackground_(False)
        content = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, PANEL_W, PANEL_H))
        effect = AppKit.NSVisualEffectView.alloc().initWithFrame_(content.bounds())
        effect.setMaterial_(MATERIAL_V4.get(os.environ.get("FASTCU_UI_MATERIAL", "popover"), MATERIAL_POPOVER))
        effect.setBlendingMode_(BLEND_BEHIND)
        effect.setState_(STATE_ACTIVE)
        effect.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        content.addSubview_(effect)
        self.glass = None                          # macOS 26: Liquid Glass, one piece per page shape (the fallback: effect)
        GV, GC = glass_classes()
        if GV is not None and not self.opaque and os.environ.get("FASTCU_UI_GLASS", "0") == "1":
            container = (GC.alloc().initWithFrame_(content.bounds())
                         if GC is not None and os.environ.get("FASTCU_UI_GLASS_MERGE", "1") != "0" else None)
            inner = AppKit.NSView.alloc().initWithFrame_(content.bounds())
            inner.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
            if container is not None:
                container.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
                container.setSpacing_(GLASS_SPACING)
                container.setContentView_(inner)
                content.addSubview_(container)
            else:
                content.addSubview_(inner)
            effect.setHidden_(True)
            panel.setHasShadow_(False)             # the glass draws its own shadow; the window's (from the alpha of the
                                                   # glass's soft edge) was a ragged outline around the pieces
            self.glass = {"cls": GV, "inner": inner, "container": container, "pieces": [], "tint": None}
        hud, transparent = self._webview(content.bounds(), "hud", "index.html")
        if self.opaque:                            # the page draws its own material; the window is rounded
            effect.setHidden_(True)
            content.setWantsLayer_(True)
            content.layer().setCornerRadius_(OPAQUE_RADIUS)
            content.layer().setMasksToBounds_(True)
            self.notice("ui:transparency", "FASTCU_UI_OPAQUE=1: solid HUD, no ring." if transparent else
                        "No transparent web view on this Mac (WebKit's drawsBackground key): the HUD draws a "
                        "solid background and the ring is not shown.")
        content.addSubview_(hud)
        panel.setContentView_(content)
        # not ordered in here: nothing is on screen until there is something to show (show_panel)
        self.panel, self.effect, self.hud = panel, effect, hud

        # the ring: the size of a screen, click-through, under the HUD; not in opaque mode
        if not self.opaque:
            full = AppKit.NSScreen.screens()[0].frame()
            if OFFSCREEN_DX:
                full = AppKit.NSMakeRect(full.origin.x + OFFSCREEN_DX, full.origin.y, full.size.width, full.size.height)
            ring = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                full, STYLE_BORDERLESS, BACKING_BUFFERED, False)
            ring.setReleasedWhenClosed_(False)
            ring.setOpaque_(False)
            ring.setBackgroundColor_(AppKit.NSColor.clearColor())
            ring.setIgnoresMouseEvents_(True)
            ring.setHasShadow_(False)
            _guard(ring.setCanHide_, False)
            ring.setLevel_(LEVEL_STATUS - 1)
            ring.setCollectionBehavior_(JOIN_ALL_SPACES | STATIONARY | IGNORES_CYCLE | FULLSCREEN_AUX)
            ringview, ok = self._webview(ring.contentView().bounds(), "ring", "ring.html")
            ring.setContentView_(ringview)
            if ok:
                ring.orderFrontRegardless()
                self.ring = ring
            else:                                  # never an opaque window over the whole screen
                del self.views["ring"], self.queues["ring"]

        self._main_menu()
        self._menu()
        self._shortcut()
        self._type_shortcut()
        self._menu_shortcut()
        self._monitors()
        if self.prefs is not None:
            from .mac_settings import SettingsWindow
            self.settings_win = SettingsWindow(self, self.prefs)
            from .mac_onboarding import OnboardingWindow
            self.onboarding = OnboardingWindow(self, self.prefs, keys=self.onboarding_keys())
        self.timer, self.tick_fast, self.last_event_t = None, None, time.monotonic()
        self.set_tick(True)
        return app

    def set_tick(self, fast: bool) -> None:
        """The drain timer: every 20 ms while anything is on screen or happened in the last 2 s; every 250 ms
        at rest (a 50 Hz Python timer alone costs ~0.5 % CPU). The shortcut, the menu and a shown panel switch
        to fast at once, so nothing the person starts waits for the slow tick."""
        if fast == self.tick_fast or not hasattr(self.AppKit, "NSTimer"):
            return
        AppKit = self.AppKit
        if self.timer is not None:
            self.timer.invalidate()
        self.timer = AppKit.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            TICK_FAST_S if fast else TICK_SLOW_S, self.handler, "drain:", None, True)
        self.timer.setTolerance_(0.005 if fast else 0.05)
        # common modes: the queue keeps draining while the status menu is open (event-tracking mode)
        AppKit.NSRunLoop.currentRunLoop().addTimer_forMode_(self.timer, AppKit.NSRunLoopCommonModes)
        self.tick_fast = fast

    def _webview(self, frame, name: str, page: str):
        AppKit, WebKit = self.AppKit, self.WebKit
        from Foundation import NSURL
        cfg = WebKit.WKWebViewConfiguration.alloc().init()
        ucc = WebKit.WKUserContentController.alloc().init()
        ucc.addScriptMessageHandler_name_(self.handler, "fastcu")
        cfg.setUserContentController_(ucc)
        wv = objc_classes()["WebView"].alloc().initWithFrame_configuration_(frame, cfg)
        transparent = make_transparent(wv, AppKit.NSColor.clearColor())
        if not transparent and not self.opaque:
            log("WebKit's drawsBackground key is not available: opaque HUD, no ring")
            self.opaque = True
        script = WebKit.WKUserScript.alloc().initWithSource_injectionTime_forMainFrameOnly_(
            boot_script(self.shortcut, self.opaque), INJECT_AT_DOCUMENT_START, True)
        ucc.addUserScript_(script)                 # added before the page loads: it applies to that load
        wv.setNavigationDelegate_(self.handler)
        wv.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        url = NSURL.fileURLWithPath_(os.path.join(self.hud_dir, page))
        wv.loadFileURL_allowingReadAccessToURL_(url, NSURL.fileURLWithPath_isDirectory_(self.hud_dir, True))
        self.views[name], self.queues[name] = wv, PageQueue()
        return wv, transparent

    def notice(self, where: str, message: str) -> None:
        """An error event from the shell itself (not the engine): logged, shown in the HUD, shown again after
        every hello (the page resets on hello, and its first hello comes after the shell is built)."""
        log(message)
        e = E.event("error", 0.0, where=where, message=message)
        self.notices.append(e)
        self.outbox.put(e)

    def _name_of(self, wv):
        for name, v in self.views.items():
            if v == wv:
                return name
        return None

    def page_loaded(self, wv) -> None:
        name = self._name_of(wv)
        if name is not None:
            self._send(name, self.queues[name].page_loaded())

    def page_crashed(self, wv) -> None:
        name = self._name_of(wv)
        log(f"the {name} page's web content process ended: reloading")
        if name is not None:
            self.queues[name].page_gone()
            wv.reload()

    def _menu(self):
        AppKit = self.AppKit
        item = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(-1)   # NSVariableStatusItemLength
        try:
            item.setAutosaveName_(PRODUCT)         # a Cmd-drag to another place in the menu bar is kept
        except Exception:
            pass
        self.status_item = item
        self._status_icon(False)
        menu = AppKit.NSMenu.alloc().init()
        menu.setDelegate_(self.handler)
        self.m_listen = menu.addItemWithTitle_action_keyEquivalent_("Start Listening", "toggleListen:", "")
        self.m_type = menu.addItemWithTitle_action_keyEquivalent_("Type a Command…", "typeCommand:", "")
        # a line of help, not a command (no action: shown greyed); hidden when there are no hold keys
        self.m_hold = menu.addItemWithTitle_action_keyEquivalent_("", None, "")
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        self.m_act = self.m_show = None        # OpenDive always acts; --show-me stays for development
        self.m_handoff = None                  # reasoning / hand-off is chosen in Settings, not here
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        items = [self.m_listen, self.m_type]
        if self.prefs is not None:
            m_set = menu.addItemWithTitle_action_keyEquivalent_("Settings…", "openSettings:", ",")
            m_about = menu.addItemWithTitle_action_keyEquivalent_("About " + PRODUCT, "openAbout:", "")
            items += [m_set, m_about]
            menu.addItem_(AppKit.NSMenuItem.separatorItem())
        quit_ = menu.addItemWithTitle_action_keyEquivalent_("Quit " + PRODUCT, "quit:", "q")
        for m in items + [quit_]:
            m.setTarget_(self.handler)
        self._menu_keys()
        item.setMenu_(menu)
        self.status_item, self.menu = item, menu  # kept: a status item without a reference disappears
        self.update_menu()

    def _menu_keys(self) -> None:
        """The shortcuts shown next to the menu's items and the hold line (again after a change in Settings)."""
        for m, sc in ((self.m_listen, self.shortcut), (self.m_type, self.type_shortcut)):
            mk = menu_key(sc)                      # the shortcut next to the item (display: the hot key acts)
            m.setKeyEquivalent_(mk[0] if mk else "")
            m.setKeyEquivalentModifierMask_(mk[1] if mk else 0)
        if getattr(self, "m_hold", None) is not None:
            self.m_hold.setTitle_(f"Hold {hold_label(self.hold_keys)} to Talk" if self.hold is not None else "")
            self.m_hold.setHidden_(self.hold is None)

    def _main_menu(self) -> None:
        """An accessory app has no menu bar of its own, but its main menu's key equivalents still work while one
        of its windows is key: Cmd-C / Cmd-V / Cmd-A / Cmd-Z in a text field (the Settings window's API key, the
        capsule's text field), Cmd-W, Cmd-comma, Cmd-Q."""
        AppKit = self.AppKit
        app = AppKit.NSApplication.sharedApplication()
        if app.mainMenu() is not None and app.mainMenu().numberOfItems() > 1:
            return                                 # someone (a test host) made one already
        main = AppKit.NSMenu.alloc().initWithTitle_("Main")

        def sub(title):
            item = main.addItemWithTitle_action_keyEquivalent_(title, None, "")
            m = AppKit.NSMenu.alloc().initWithTitle_(title)
            item.setSubmenu_(m)
            return m

        def add(m, title, action, key, mods=None, target=None):
            it = m.addItemWithTitle_action_keyEquivalent_(title, action, key)
            if mods is not None:
                it.setKeyEquivalentModifierMask_(mods)
            if target is not None:
                it.setTarget_(target)
            return it

        appm = sub(PRODUCT)
        if self.prefs is not None:
            add(appm, "About " + PRODUCT, "openAbout:", "", target=self.handler)
            appm.addItem_(AppKit.NSMenuItem.separatorItem())
            add(appm, "Settings…", "openSettings:", ",", target=self.handler)
            appm.addItem_(AppKit.NSMenuItem.separatorItem())
        add(appm, "Quit " + PRODUCT, "quit:", "q", target=self.handler)
        edit = sub("Edit")
        add(edit, "Undo", "undo:", "z")
        add(edit, "Redo", "redo:", "z", FLAG_CMD | FLAG_SHIFT)
        edit.addItem_(AppKit.NSMenuItem.separatorItem())
        add(edit, "Cut", "cut:", "x")
        add(edit, "Copy", "copy:", "c")
        add(edit, "Paste", "paste:", "v")
        add(edit, "Select All", "selectAll:", "a")
        win = sub("Window")
        add(win, "Close", "performClose:", "w")
        add(win, "Minimize", "performMiniaturize:", "m")
        app.setMainMenu_(main)
        self.main_menu = main

    # -- the Settings window (fastcu/ui/mac_settings.py, fastcu/ui/prefs.py)
    def step_back(self) -> None:
        """Active with no window of its own: hidden, so the app the person was using is in front again."""
        AppKit = self.AppKit
        app = AppKit.NSApp
        if not app.isActive() or not dock_icon():
            return
        if any(w.isVisible() and w.canBecomeMainWindow() for w in app.windows()):
            return
        if self.panel is not None and self.panel.isKeyWindow():
            return                                 # the capsule's text field or a card has the keyboard
        dlog("active with no window: stepping back")
        app.hide_(None)

    def open_settings(self, pane: str | None = None) -> None:
        if self.settings_win is None:
            return
        self._hold_spoilt()
        self.set_tick(True)
        self.settings_win.show(pane)

    def onboarding_keys(self) -> dict:
        """What the onboarding draws: the hold keys as keycaps, the listen and type shortcuts as labels."""
        from .mac_onboarding import key_names, shortcut_caps
        caps, names = key_names(self.hold_keys if self.hold is not None else "")
        lcaps, lnames = shortcut_caps(self.shortcut)
        return {"hold": caps or ["⌃", "⌥"], "holdNames": names or ["control", "option"],
                "listenCaps": lcaps, "listenNames": lnames,
                "listen": shortcut_label(self.shortcut),
                "type": shortcut_label(self.type_shortcut) if self.type_shortcut else ""}

    def open_onboarding(self) -> None:
        if self.onboarding is None:
            return
        self._hold_spoilt()
        self.set_tick(True)
        self.onboarding.keys = self.onboarding_keys()
        self.onboarding.show()

    def close_settings(self) -> None:
        if self.settings_win is not None:
            self.settings_win.close()

    def drag_settings(self) -> None:
        """The page's own drag areas below the strip (the brand): a window drag from the current mouse-down."""
        ev = self.AppKit.NSApp.currentEvent()
        w = getattr(self.settings_win, "window", None)
        if ev is not None and w is not None and int(ev.type()) == EV_LEFT_DOWN:
            _guard(w.performWindowDragWithEvent_, ev)

    def permissions(self) -> dict:
        """True / False / None (unknown) for what the Privacy pane lists."""
        out = {"microphone": None, "accessibility": None, "screen": None}
        try:
            import ApplicationServices as AS
            out["accessibility"] = bool(AS.AXIsProcessTrusted())
        except Exception:
            pass
        pre = getattr(self.Quartz, "CGPreflightScreenCaptureAccess", None)
        if pre is not None:
            out["screen"] = bool(_guard(pre))
        try:
            import AVFoundation as AV
            st = int(AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeAudio))
            out["microphone"] = {3: True, 1: False, 2: False}.get(st)     # 0: not asked yet
        except Exception:
            pass
        return out

    def open_url(self, url: str, reveal: bool = False) -> None:
        from Foundation import NSURL
        ws = self.AppKit.NSWorkspace.sharedWorkspace()
        if reveal:                                 # a file: shown in Finder (made first if it does not exist)
            path = os.path.expanduser(url[len("file://"):] if url.startswith("file://") else url)
            if not os.path.exists(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "a").close()
            ws.activateFileViewerSelectingURLs_([NSURL.fileURLWithPath_(path)])
            return
        ws.openURL_(NSURL.URLWithString_(url))

    def copy_text(self, text: str) -> None:
        pb = self.AppKit.NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(text, self.AppKit.NSPasteboardTypeString)

    def _close_hotkeys(self) -> None:
        for name in ("hotkey", "type_hotkey", "menu_hotkey"):
            hk = getattr(self, name, None)
            if hk is not None:
                hk.close()
            setattr(self, name, None)

    def pause_shortcuts(self, on: bool) -> None:
        """While Settings records a new shortcut, OpenDive's own shortcuts and hold keys do nothing (a hot key
        would swallow the very keys being recorded)."""
        on = bool(on)
        if on == self.shortcuts_paused:
            return
        self.shortcuts_paused = on
        if on:
            self._hold_spoilt()
            self._close_hotkeys()
        else:
            self._shortcut()
            self._type_shortcut()
            self._menu_shortcut()
        log("shortcuts " + ("paused (Settings is recording one)" if on else "back on"))

    def rebind(self, key: str, value: str) -> str:
        """A shortcut changed in Settings: registered at once. Returns "" or why it did not take (the old one
        stays then)."""
        value = "" if str(value or "").lower() in ("", "none") else str(value).lower()
        self.pause_shortcuts(False)
        if key == "ui.shortcut":
            if not value or value == self.shortcut:
                return ""
            code, flags = parse_shortcut(value)
            hk = CarbonHotKey(code, flags, lambda: self.on_shortcut("hot key"))
            st = hk.register()
            if st != 0:
                return f"macOS would not take {shortcut_label(value)} ({st}). Try another."
            if self.hotkey is not None:
                self.hotkey.close()
            self.hotkey, self.shortcut, self.key_code, self.key_flags = hk, value, code, flags
            log(f"shortcut now {shortcut_label(value)}")
        elif key == "ui.type_shortcut":
            if value == self.type_shortcut:
                return ""
            if self.type_hotkey is not None:
                self.type_hotkey.close()
                self.type_hotkey = None
            self.type_shortcut, self.type_key = value, (parse_shortcut(value) if value else None)
            if value:
                hk = CarbonHotKey(self.type_key[0], self.type_key[1], self.type_input, hotkey_id=2)
                st = hk.register()
                if st != 0:
                    self.type_shortcut, self.type_key = "", None
                    return f"macOS would not take {shortcut_label(value)} ({st}). Try another."
                self.type_hotkey = hk
            log(f"type shortcut now {shortcut_label(value) if value else 'off'}")
        elif key == "ui.hold":
            if value == self.hold_keys:
                return ""
            flags = parse_hold(value) if value else 0
            self._hold_spoilt()
            for m in getattr(self, "hold_monitors", []):
                _guard(self.AppKit.NSEvent.removeMonitor_, m)
            self.hold_monitors = []
            MODS_HELD.clear()
            self.hold_keys, self.hold = value, (HoldToTalk(flags) if value else None)
            self._hold_monitors()
        else:
            return ""
        _guard(self._menu_keys)
        return ""

    def _bird_icon(self):
        """OpenDive's bird as a menu-bar template image (assets/icon/MenuBarIconTemplate.png and @2x; in the app
        they sit in Contents/Resources), or None when the files aren't there."""
        if getattr(self, "_bird", None) is not None:
            return self._bird or None
        AppKit = self.AppKit
        self._bird = False
        here = Path(__file__).resolve()
        for folder in (here.parents[3], here.parents[2] / "assets" / "icon"):   # app Resources, then a checkout
            one, two = folder / "MenuBarIconTemplate.png", folder / "MenuBarIconTemplate@2x.png"
            if not one.is_file():
                continue
            try:
                img = AppKit.NSImage.alloc().initWithSize_((18, 18))
                for f in (one, two):
                    rep = AppKit.NSImageRep.imageRepWithContentsOfFile_(str(f)) if f.is_file() else None
                    if rep is not None:
                        rep.setSize_((18, 18))
                        img.addRepresentation_(rep)
                img.setTemplate_(True)
                img.setAccessibilityDescription_(PRODUCT)
                self._bird = img
            except Exception:
                self._bird = False
            break
        return self._bird or None

    def _status_icon(self, listening: bool) -> None:
        """OpenDive's bird (a template image macOS tints for light and dark menu bars), the same while listening
        (the owner, 12-17: "Dont change menu icon when speaking"; the capsule shows that). The name stays as
        tooltip and accessibility label; with no image at all, the name itself."""
        AppKit = self.AppKit
        b = self.status_item.button()
        img = self._bird_icon()
        try:
            img = img or AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(STATUS_SYMBOL, PRODUCT)
        except Exception:
            img = None
        if img is None:
            b.setTitle_(PRODUCT)
            return
        img.setTemplate_(True)
        b.setImage_(img)
        b.setTitle_("")
        b.setToolTip_(PRODUCT)

    def _status_dot(self, kind: str | None) -> None:
        """A 6 pt dot at the bird's lower right: its own layer-backed view, so the bird stays a template image."""
        if getattr(self, "dot_kind", "unset") == kind:
            return
        self.dot_kind = kind
        AppKit = self.AppKit
        b = self.status_item.button()
        v = getattr(self, "dot_view", None)
        if v is None:
            if kind is None:
                return
            bw, bh = b.bounds().size.width, b.bounds().size.height
            d = 6.0
            v = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(max(0.0, bw - d - 1.0), 2.0, d, d))
            v.setWantsLayer_(True)
            v.layer().setCornerRadius_(d / 2)
            v.layer().setBackgroundColor_(AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*DOT_RGB, 1.0).CGColor())
            v.setAutoresizingMask_(AppKit.NSViewMinXMargin | AppKit.NSViewMaxYMargin)
            b.addSubview_(v)
            self.dot_view = v
        v.setHidden_(kind is None)
        v.setAlphaValue_(1.0 if kind == "solid" else DOT_FAINT_ALPHA)

    def update_menu(self):
        tr = self.engine.tr
        if getattr(self, "status_item", None) is not None and hasattr(self.AppKit, "NSImage"):
            self._status_icon(bool(tr.listening))
            _guard(self._status_dot, status_dot(getattr(tr, "state", None), bool(tr.listening)))
        self.m_listen.setTitle_("Stop Listening" if tr.listening else "Start Listening")
        for item, mode in ((getattr(self, "m_show", None), "show"), (getattr(self, "m_act", None), "act")):
            if item is not None:
                item.setState_(1 if tr.mode == mode else 0)
        if getattr(self, "m_handoff", None) is not None:   # checked: online hand-off on (else local only)
            st = getattr(tr, "handoff_status", None) or {}
            self.m_handoff.setState_(1 if st.get("mode") == "online" else 0)

    def _shortcut(self):
        hk = CarbonHotKey(self.key_code, self.key_flags, lambda: self.on_shortcut("hot key"))
        st = hk.register()
        if st == 0:
            self.hotkey = hk
            log(f"shortcut {shortcut_label(self.shortcut)}: registered hot key (consumed: the front app does not get it)")
            return
        msg = (f"The shortcut {shortcut_label(self.shortcut)} could not be registered as a hot key ({st}). It still "
               f"works, but the key press also reaches the app in front. Try another --ui-shortcut.")
        self.notice("ui:shortcut", msg)

    def _type_shortcut(self):
        """The optional second hot key (--ui-type-shortcut): the capsule's text field. No fallback monitor."""
        if self.type_key is None:
            return
        hk = CarbonHotKey(self.type_key[0], self.type_key[1], self.type_input, hotkey_id=2)
        st = hk.register()
        if st == 0:
            self.type_hotkey = hk
            log(f"type shortcut {shortcut_label(self.type_shortcut)}: registered hot key")
        else:
            log(f"type shortcut {shortcut_label(self.type_shortcut)}: could not be registered ({st}); "
                "use the menu's Type a Command, or click the capsule")

    def _menu_shortcut(self):
        """Control-Option-comma: the menu-bar item's menu, at the pointer (Show me / Act / Quit when the item is
        hidden behind the notch). Best effort: no hot key, no shortcut."""
        self.menu_hotkey = None
        code, flags = parse_shortcut(MENU_SHORTCUT)
        hk = CarbonHotKey(code, flags, self.show_menu, hotkey_id=3)
        st = hk.register()
        if st == 0:
            self.menu_hotkey = hk
            log(f"menu shortcut {shortcut_label(MENU_SHORTCUT)}: the menu at the pointer")
        else:
            log(f"menu shortcut {shortcut_label(MENU_SHORTCUT)}: could not be registered ({st})")

    def show_menu(self) -> None:
        """The status item's menu as a pop-up at the pointer."""
        if getattr(self, "menu", None) is None:
            return
        self._hold_spoilt()
        AppKit = self.AppKit
        self.update_menu()
        prev = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        AppKit.NSApp.activateIgnoringOtherApps_(True)       # an accessory app's pop-up menu tracks only when active
        self.menu.popUpMenuPositioningItem_atLocation_inView_(None, AppKit.NSEvent.mouseLocation(), None)
        try:                                                # the menu is closed: the app in front before gets the
            win = AppKit.NSApp.keyWindow()                  # keyboard back, unless an item opened a window here
            if (prev is not None and int(prev.processIdentifier()) != os.getpid() and not bool(prev.isTerminated())
                    and (win is None or not win.canBecomeMainWindow())):
                prev.activateWithOptions_(0)
        except Exception:
            pass

    def _monitors(self):
        M = self.AppKit.NSEvent

        def local_key(ev):
            _guard(self.on_key, ev, True)
            return ev                              # listen-only: never swallowed

        self.monitors = [m for m in (
            M.addGlobalMonitorForEventsMatchingMask_handler_(MASK_KEYDOWN, lambda ev: _guard(self.on_key, ev, False)),
            M.addLocalMonitorForEventsMatchingMask_handler_(MASK_KEYDOWN, local_key),
            M.addGlobalMonitorForEventsMatchingMask_handler_(MASK_MOUSEDOWN, lambda ev: _guard(self.on_click, ev)),
        ) if m is not None]
        self._hold_monitors()
        if len(self.monitors) < 3:
            log("a global event monitor could not be installed (Accessibility / Input Monitoring?): Esc Esc and "
                "'your input takes control back' may not work")

    def _hold_monitors(self) -> None:
        """The hold keys: modifiers alone, seen as flags-changed events (none when there are no hold keys)."""
        self.hold_monitors = []
        if self.hold is None:
            return
        M = self.AppKit.NSEvent

        def local_flags(ev):
            _guard(self.on_flags, ev)
            return ev

        hm = [m for m in (
            M.addGlobalMonitorForEventsMatchingMask_handler_(MASK_FLAGS, lambda ev: _guard(self.on_flags, ev)),
            M.addLocalMonitorForEventsMatchingMask_handler_(MASK_FLAGS, local_flags)) if m is not None]
        self.hold_monitors = hm
        log(f"hold {hold_label(self.hold_keys)} to talk: " + ("on" if len(hm) == 2 else
            "the key monitor could not be installed (Accessibility / Input Monitoring?)"))

    # -- input
    def panel_shown(self) -> bool:
        try:
            return bool(self.panel is not None and self.panel.isVisible())
        except Exception:
            return True

    def toggle_listen(self):
        self.set_tick(True)
        self.engine.command(E.command("listen", on=not self.engine.tr.listening))

    def on_shortcut(self, source: str) -> None:
        if not self.shortcut_gate.accept(time.monotonic()):
            return
        self.set_tick(True)
        res = self.hold.key() if self.hold is not None else None
        if res == "cancel":
            log("shortcut while the hold keys listen: listening stays on as the shortcut's")
            self.engine.listen(True)               # the hold keys had started listening: the shortcut keeps it
            return                                 # on, from now on as its own (a pause ends a command)
        if res == "restore":                       # the hold had only taken over listening that was on: it is
            self.engine.listen(True)               # its own again, and the shortcut stops it as always
        self._prime_sync()
        if getattr(self.engine, "voice", True) is None and self.engine.tr.state in ("idle", "stopped", "listening"):
            self.type_input()                      # no microphone in this run: the shortcut opens the text field
            return
        if shortcut_command(self.engine.tr.state, self.engine.tr.listening) == "listen":
            log("shortcut: listening on (a pause ends a command)")
            self.engine.command(E.command("listen", on=True))
        else:
            log("shortcut: stop")
            self.engine.stop("shortcut")

    def type_input(self) -> None:
        self.set_tick(True)
        """The type shortcut / the menu's Type a Command: the capsule comes up (listening on), its panel takes
        the keyboard and the page turns its caption into the text field (Return sends, Escape leaves)."""
        if self.hold is not None and self.hold.key() in ("cancel", "restore"):
            self.engine.listen(True)               # a shortcut, not a hold: letting the keys go stops nothing
        self._prime_sync()
        if not self.engine.tr.listening:
            self.engine.command(E.command("listen", on=True))
        self.show_panel(True)
        self.focus.field = True
        self._do_focus("make_key")
        if "hud" in self.views:
            self.views["hud"].evaluateJavaScript_completionHandler_(TYPE_INPUT_JS, None)

    def show_panel(self, on: bool) -> None:
        """The HUD panel on / off the screen (never key by this: canBecomeKeyWindow decides that)."""
        if on and self.onboarding is not None and self.onboarding.is_open():
            on = False                             # the onboarding shows the words itself: no capsule over it
        if on == self.visible:
            return
        dlog(f"panel {'shown' if on else 'hidden'}")
        self.visible = on
        if on:
            self._set_alpha(0.0)                   # the material and shadow come in with the capsule, not before it
            self.panel.orderFrontRegardless()
            self.fade_panel(1.0)
        else:
            self.panel.orderOut_(None)

    def _set_alpha(self, alpha: float) -> None:
        self.panel_alpha = alpha
        if hasattr(self.panel, "setAlphaValue_"):
            _guard(lambda: self.panel.setAlphaValue_(alpha))

    def fade_panel(self, alpha: float) -> None:
        """The whole panel (the material behind the page and the window's shadow) to alpha, over the capsule's own
        fade. Before, only the page faded: the frosted material and the shadow stayed until the panel went off the
        screen, a grey ghost of the capsule for a moment (owner, 2026-12-18: "leaves behind almost a shadow")."""
        if getattr(self, "panel_alpha", 1.0) == alpha:
            return
        self.panel_alpha = alpha
        p = self.panel
        if not hasattr(p, "setAlphaValue_"):
            return

        def group(ctx):
            ctx.setDuration_(PANEL_FADE_IN_S if alpha > 0 else PANEL_FADE_OUT_S)
            p.animator().setAlphaValue_(alpha)
        try:
            self.AppKit.NSAnimationContext.runAnimationGroup_completionHandler_(group, None)
        except Exception:
            _guard(lambda: p.setAlphaValue_(alpha))

    # -- the hold keys (push to talk)
    def on_flags(self, ev) -> None:
        """A modifier key went down or up (ours never do: fastcu posts keys with their flags, no modifier keys)."""
        if self.hold is None or self.shortcuts_paused:
            return
        cg = ev.CGEvent()
        if cg is not None and int(self.Quartz.CGEventGetIntegerValueField(cg, SOURCE_USER_DATA)) == SYNTHETIC_MARK:
            return
        now = time.monotonic()
        res = self.hold.flags(int(ev.modifierFlags()) & MODS, now)
        down = self.hold.down_at is not None
        if down != self._keys_down:
            self._keys_down = down
            if self.onboarding is not None:        # the onboarding's keycaps light up while the keys are down
                _guard(self.onboarding.event, {"type": "keys", "down": down})
        if self.hold.down_at is not None:          # what OpenDive types and clicks waits for the release
            MODS_HELD.set()
        else:
            MODS_HELD.clear()
        if self.hold.waiting:
            self.last_event_t = now                # the fast tick decides after HOLD_DELAY_S (hold_tick)
            self.set_tick(True)
        if res == "stop":
            log("hold keys let go: the command ends")
            self.set_tick(True)
            self.engine.listen(False, flush=True, tail_s=HOLD_TAIL_S)
        self._prime_sync()

    def _prime_sync(self) -> None:
        """The microphone is opened the moment the hold keys are down (it takes about 0.2 s to open; whether
        this is a hold is known HOLD_DELAY_S later), and closed again if it turns out to be a shortcut."""
        want = self.hold is not None and self.hold.waiting
        if want and not self.primed:
            prime = getattr(self.engine, "prime", None)
            if prime is not None and not self.engine.tr.listening:
                self.primed = True
                prime()
        elif not want and self.primed:
            self.primed = False
            if not self.hold.on:                   # not a hold after all (a hold's listen(True) took it over)
                unprime = getattr(self.engine, "unprime", None)
                if unprime is not None:
                    unprime()

    def hold_tick(self, now: float) -> None:
        if self.hold is None or not self.hold.waiting:
            return
        voice, on = getattr(self.engine, "voice", True) is not None, bool(self.engine.tr.listening)
        if self.hold.due(now, voice and not on, takeover=voice and on):
            log("hold keys held: listening" + (" (took over the listening that was on)" if self.hold.took else ""))
            self.engine.listen(True, held=True)
        self._prime_sync()

    def _hold_spoilt(self) -> None:
        """Another key or shortcut came while the hold keys were down: not a hold. What it had started stops."""
        res = self.hold.key() if self.hold is not None else None
        if res == "cancel":
            self.engine.command(E.command("listen", on=False))
        elif res == "restore":                     # listening was on before the keys went down: as it was
            self.engine.listen(True)
        self._prime_sync()

    def on_key(self, ev, local: bool):
        obs = observe(ev, self.Quartz)
        if self.own.is_ours(obs) or self.shortcuts_paused:
            return
        if not (obs["code"] == self.key_code and obs["flags"] == self.key_flags):
            self._hold_spoilt()
        if obs["code"] == self.key_code and obs["flags"] == self.key_flags:
            self.on_shortcut("key monitor")        # only reached when the hot key is not registered
            return
        if obs["code"] == KEYCODES["esc"] and self.esc.press(time.monotonic(), bool(ev.isARepeat())):
            self.engine.stop("esc esc")
            return
        if not local and takes_control(self.engine.tr.state, False, bool(self.panel.isKeyWindow())):
            self._took_over(obs)

    def on_click(self, ev):
        obs = observe(ev, self.Quartz)
        ours = self.own.is_ours(obs)
        if takes_control(self.engine.tr.state, ours, False):    # global monitor: never a click on fastcu
            self._took_over(obs)

    def _took_over(self, obs: dict) -> None:
        log(f"your input takes control back: {obs['kind']} code={obs['code']} marker={obs['marker']!r} "
            f"(fastcu's own so far: {self.own.by_marker} by marker, {self.own.by_record} by record)")
        self.engine.stop("you took over")

    # -- key focus
    def _do_focus(self, what) -> None:
        if DEBUG:
            dlog(f"focus: {what} (wants key: {self.focus.wants_key()}, panel key: {bool(self.panel.isKeyWindow())}, "
                 f"app active: {bool(self.AppKit.NSApp.isActive())})")
        if what == "make_key":
            self.panel.makeKeyWindow()             # a non-activating panel: key without activating fastcu
            self.panel.makeFirstResponder_(self.hud)   # Return / Escape reach the page
        elif what == "relinquish":
            self.relinquish_key()

    def relinquish_key(self) -> None:
        """Give the keyboard back to the front app without activating fastcu: the app the person was in is
        activated again, and since a non-activating panel stays key while another app is active, the panel is
        ordered out and in (canBecomeKeyWindow is already false, KeyFocus), with screen updates held so that
        the capsule does not blink."""
        if self.panel.isKeyWindow() and not self.focus.wants_key():
            self.give_back_activation()
            self.reorder_unkey()

    def reorder_unkey(self) -> None:
        if self.panel.isKeyWindow() and not self.focus.wants_key():
            # a non-activating panel stays key while another app is active (seen on the owner's Mac 12-18 after
            # every confirm), so it is ordered out and in; screen updates held meanwhile, so that it does not blink
            dlog("panel still key: ordered out and in")
            off = getattr(self.AppKit, "NSDisableScreenUpdates", None)
            on = getattr(self.AppKit, "NSEnableScreenUpdates", None)
            held = False
            if off is not None and on is not None:
                try:
                    off()
                    held = True
                except Exception as e:                 # noqa: BLE001 - only the blink is at stake
                    dlog(f"screen updates not held: {e}")
            try:
                self.panel.orderOut_(None)
                if self.visible:
                    self.panel.orderFrontRegardless()
            finally:
                if held:
                    _guard(on)

    def give_back_activation(self) -> bool:
        """While the panel is key, AppKit counts fastcu as the active app; ordering the panel out then hands
        the keyboard to whatever window the window server picks (on the Mac: Finder's desktop window, not the
        Finder window the person was in). Re-activating the app that was frontmost when the panel became key
        gives the keyboard back to that app's own key window."""
        prev, self.front_before_key = self.front_before_key, None
        if prev is None or bool(prev.isTerminated()) or int(prev.processIdentifier()) == os.getpid():
            return False
        try:                                       # a command brought another app forward meanwhile ("open my
            now = self.AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()   # browser"): it keeps the front
            if now is not None and int(now.processIdentifier()) not in (os.getpid(), int(prev.processIdentifier())):
                dlog(f"activation not given back to {prev.localizedName()}: {now.localizedName()} came forward")
                return False
        except Exception:
            pass
        app = self.AppKit.NSApplication.sharedApplication()
        if hasattr(app, "yieldActivationToApplication_"):          # macOS 14+: cooperative activation
            _guard(app.yieldActivationToApplication_, prev)
        _guard(prev.activateWithOptions_, 0)
        dlog(f"activation given back to {prev.localizedName()}")
        return True

    def keys_leave_panel(self) -> None:
        """GatedOps.before_keys, on the ENGINE thread, before fastcu posts a key: if the panel has the
        keyboard, give it back on the main thread and wait for that (at most 0.5 s), so that fastcu's keys
        go to the front app and never into the pill or a card."""
        if self.focus.field:
            # The person is typing a command in the pill: taking the keyboard now would send the rest of what
            # they type into the front app (seen on the Mac: their Return landed in TextEdit and stopped
            # everything as "you took over"). Wait until the field gives the keyboard up (Return blurs it, a
            # click elsewhere does too), a stop, or quit.
            gate = getattr(self.engine, "gate", None)
            t0 = time.monotonic()
            while self.focus.field and not self._down and not (gate is not None and gate.closed) \
                    and time.monotonic() - t0 < FIELD_WAIT_S:
                time.sleep(0.03)
            dlog(f"keys waited {time.monotonic() - t0:.2f} s for the pill's field")
        if not self.panel_key.is_set() or self._down:
            return
        self._left.clear()
        self.handler.performSelectorOnMainThread_withObject_waitUntilDone_("leavePanel:", None, False)
        if self._left.wait(0.5):
            time.sleep(0.05)                       # the window server hands the keyboard to the front app

    def leave_panel(self) -> None:
        self._do_focus(self.focus.leave())
        self._left.set()

    # -- Accessibility calls that land in OpenDive itself (AXBackend.on_main, AXBackend.own_focus)
    def connect_ops(self) -> None:
        """Give the engine's operations what they need from the main thread."""
        ops = getattr(self.engine, "ops", None)
        if ops is not None and hasattr(ops, "before_keys"):
            ops.before_keys = self.keys_leave_panel
        ax = getattr(ops, "ax", None)              # the screen reader's too: both share one MacReader
        if ax is not None:
            ax.on_main, ax.own_focus = self.on_main, self.own_focus

    def on_main(self, fn, acts: bool = False):
        """fn() on the main thread, its result here. MainThreadBusy: not started within MAIN_WAIT_S (it never runs
        then), or OpenDive is quitting (shutdown holds the main thread until the engine is done). A call that has
        started is waited for: given up on, a press could be done twice. `acts`: it changes something, so it does
        not run either when a stop (StopGate) came while it was waiting."""
        if threading.current_thread() is threading.main_thread():
            return fn()
        if self._down:
            raise MainThreadBusy("quitting")
        gate = getattr(self.engine, "gate", None)

        def run():
            if acts and gate is not None and gate.closed:
                raise MainThreadBusy("stopped")
            return fn()
        job, t0 = MainJob(run), time.monotonic()
        self.handler.performSelectorOnMainThread_withObject_waitUntilDone_("runJob:", job, False)
        while not job.done.wait(0.05):
            if self._down or (time.monotonic() - t0 > MAIN_WAIT_S and job.cancel()):
                job.cancel()
                raise MainThreadBusy("quitting" if self._down else "the main thread is busy")
        if job.error is not None:
            raise job.error
        return job.result

    @contextmanager
    def own_focus(self):
        """On the ENGINE thread, around the question which app has the keyboard: True when it is this panel."""
        with self.focus_query:
            yield self.panel_key.is_set()

    def panel_takes_key(self) -> None:
        """The panel is about to be key: from here on no focus query starts, and one that has begun ends first."""
        self.panel_key.set()
        if self.focus_query.acquire(timeout=QUERY_WAIT_S):
            self.focus_query.release()

    def after_click(self) -> None:
        self.focus.mouse_up()
        self.handler.performSelector_withObject_afterDelay_("focusCheck:", None, FOCUS_CHECK_S)

    def focus_check(self) -> None:
        self._do_focus(self.focus.check())

    # -- events out, commands in
    def drain(self):
        batch = []
        while len(batch) < 500:
            try:
                batch.append(self.outbox.get_nowait())
            except queue.Empty:
                break
        now = time.monotonic()
        self.hold_tick(now)
        if getattr(self, "shadow_due", None) is not None and now >= self.shadow_due:
            self.shadow_due = None
            _guard(self.panel.invalidateShadow)
        if not batch:
            if self.tick_fast and not self.panel_shown() and now - self.last_event_t > TICK_REST_AFTER_S:
                self.set_tick(False)
            return
        self.last_event_t = now
        self.set_tick(True)
        hud, ring = [], []
        menu = False
        for e in batch:
            if DEBUG and e.get("type") != "level":
                dlog(f"event {e.get('type')} {e.get('state', '')}")
            hud += self.queues["hud"].push(e)
            if self.onboarding is not None:
                self.onboarding.event(e)           # (only while it is open; it keeps what its Try it step needs)
            if e["type"] == "hello":
                for n in self.notices:
                    hud += self.queues["hud"].push(n)
            if "ring" in self.queues:
                ring += self.queues["ring"].push(self._for_ring(e))
            if wants_panel(e):
                self.show_panel(True)              # before the focus: a card's panel must be on screen to be key
            self._do_focus(self.focus.on_event(e))
            menu = menu or e["type"] in ("mode", "state", "hello", "handoff_mode")
        self._send("hud", hud)
        self._send("ring", ring)
        if menu:
            self.update_menu()

    def _for_ring(self, e: dict) -> dict:
        """An action's rectangle in the ring page's coordinates; the ring window moves to the target's display."""
        if e.get("type") != "action" or not e.get("rect") or self.ring is None:
            return e
        screens = [s.frame() for s in self.AppKit.NSScreen.screens()]
        frames = [(f.origin.x, f.origin.y, f.size.width, f.size.height) for f in screens]
        i, rect = place_ring(e["rect"], frames, frames[0][3])
        if i != self.ring_screen:
            self.ring.setFrame_display_(screens[i], True)
            self.ring_screen = i
        return {**e, "rect": rect}

    def _send(self, name: str, events: list) -> None:
        if events and name in self.views:
            self.views[name].evaluateJavaScript_completionHandler_(js_for_events(events), None)

    def on_command(self, c) -> None:
        c = normalize_command(c)
        try:
            E.validate_command(c)
        except ValueError as e:
            log(f"command dropped: {e}")
            return
        if c["cmd"] == "layout":
            self.fit(c)
            return
        if c["cmd"] == "focus":
            dlog(f"page focus on={c['on']}")
            self._do_focus(self.focus.on_focus(c["on"]))
            # the text field opens / closes without a size change (no "layout"): the capsule's edge changes, so
            # the window shadow is drawn again once the page has painted (owner, 2026-12-15: "weird border")
            self.shadow_due = time.monotonic() + SHADOW_AFTER_S
            self.set_tick(True)
            return
        self.engine.command(c)

    def fit(self, c: dict):
        """Resize the panel to the page (bottom edge fixed) and mask the material to the page's shapes."""
        AppKit = self.AppKit
        dlog(f"page layout visible={c.get('visible')} {c.get('width')}x{c.get('height')}")
        if c.get("visible") is False:              # the page shows nothing (not listening): nothing on screen
            if page_hide_is_stale(self.engine.tr.state, getattr(self.engine.tr, "listening", False)):
                dlog("page layout visible=False ignored: the engine is not idle (the page has not seen it yet)")
                return
            self.show_panel(False)
            return
        if self.visible:                           # fading out with the page, or back in if it came back first
            self.fade_panel(0.0 if c.get("fading") else 1.0)
        h = panel_height(c["height"])
        f = self.panel.frame()
        if abs(f.size.height - h) > 0.5:
            self.panel.setFrame_display_(AppKit.NSMakeRect(f.origin.x, f.origin.y, f.size.width, h), True)
        if self.opaque:
            self.panel.invalidateShadow()
            if c.get("visible"):
                self.show_panel(True)
            return
        W = self.panel.frame().size.width
        rects = mask_rects(c["width"], c["height"], c.get("surfaces") or [], W)
        if self.glass is not None:
            self.fit_glass(rects)
            self.panel.invalidateShadow()
            if c.get("visible"):
                self.show_panel(True)
            return

        def draw(rect):
            AppKit.NSColor.blackColor().set()
            for x, y, w, hh, r in rects:
                AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    AppKit.NSMakeRect(x, y, w, hh), r, r).fill()
            return True
        img = AppKit.NSImage.imageWithSize_flipped_drawingHandler_(AppKit.NSMakeSize(W, h), False, draw)
        self.effect.setMaskImage_(img)
        self.panel.invalidateShadow()
        if c.get("visible"):
            self.show_panel(True)

    def appearance(self) -> str:
        """"light" or "dark": the panel's effective appearance (the system's: the page sees the same one)."""
        AppKit = self.AppKit
        try:
            best = self.panel.effectiveAppearance().bestMatchFromAppearancesWithNames_(
                [AppKit.NSAppearanceNameAqua, AppKit.NSAppearanceNameDarkAqua])
            return "dark" if best == AppKit.NSAppearanceNameDarkAqua else "light"
        except Exception:
            return "light"

    def _veil(self, piece, radius: float) -> None:
        AppKit = self.AppKit
        veil = GLASS_VEIL[self.appearance()]
        v = piece.contentView()
        if v is None:
            v = AppKit.NSView.alloc().initWithFrame_(piece.bounds())
            v.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
            v.setWantsLayer_(True)
            piece.setContentView_(v)
        v.layer().setBackgroundColor_(AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*veil).CGColor())
        v.layer().setCornerRadius_(radius)

    def fit_glass(self, rects: list) -> None:
        """One glass piece per page shape, in order (the capsule, then the card). A new piece grows out of the
        first one (the card out of the capsule); a piece that goes shrinks back into it and is removed."""
        AppKit, g = self.AppKit, self.glass
        pieces, inner = g["pieces"], g["inner"]
        tint = GLASS_TINT[self.appearance()]
        tint_color = AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*tint)
        frames = [AppKit.NSMakeRect(x, y, w, h) for x, y, w, h, r in rects]
        visible = self.visible

        def animate(changes, done=None):
            if not visible:                        # nothing on screen yet: no animation from a stale place
                changes(None)
                if done:
                    done()
                return

            def group(ctx):
                ctx.setDuration_(GLASS_ANIM_S)
                try:
                    ctx.setTimingFunction_(self.Quartz.CAMediaTimingFunction.functionWithControlPoints____(
                        0.2, 0.9, 0.25, 1.0))
                except Exception:
                    pass
                ctx.setAllowsImplicitAnimation_(True)
                changes(ctx)
            AppKit.NSAnimationContext.runAnimationGroup_completionHandler_(group, done)

        new = []
        for i, (fr, (x, y, w, h, r)) in enumerate(zip(frames, rects)):
            if i < len(pieces):
                p = pieces[i]
            else:
                p = g["cls"].alloc().initWithFrame_(pieces[0].frame() if pieces and visible else fr)
                p.setStyle_(GLASS_STYLE_REGULAR)
                inner.addSubview_(p)
                pieces.append(p)
                new.append(p)
            p.setCornerRadius_(float(r))
            if g["tint"] != tint or p in new:
                p.setTintColor_(tint_color if tint[3] > 0 else None)
                self._veil(p, float(r))
        g["tint"] = tint
        gone = pieces[len(frames):]
        del pieces[len(frames):]
        home = frames[0] if frames else None

        def changes(ctx):
            for p, fr in zip(pieces, frames):
                (p.animator() if ctx is not None else p).setFrame_(fr)
            for p in gone:
                if home is not None:
                    (p.animator() if ctx is not None else p).setFrame_(home)
                (p.animator() if ctx is not None else p).setAlphaValue_(0.0)

        def done():
            for p in gone:
                p.removeFromSuperview()
        animate(changes, done if gone else None)

    # -- running, stopping
    def shutdown(self) -> None:
        """Monitors removed, hot key unregistered, timer stopped, the engine closed and its thread joined."""
        if self._down:
            return
        self._down = True
        log(f"own input recognised: {self.own.by_marker} by marker, {self.own.by_record} by record only")
        for m in self.monitors + getattr(self, "hold_monitors", []):
            _guard(self.AppKit.NSEvent.removeMonitor_, m)
        self.monitors = []
        if self.hotkey is not None:
            self.hotkey.close()
        if self.type_hotkey is not None:
            self.type_hotkey.close()
        if getattr(self, "menu_hotkey", None) is not None:
            self.menu_hotkey.close()
        if self.timer is not None:
            self.timer.invalidate()
        if self.settings_win is not None:
            _guard(self.settings_win.shutdown)
        if self.onboarding is not None:
            _guard(self.onboarding.shutdown)
        _guard(self.engine.close)
        t = getattr(self.engine, "thread", None)
        if t is not None:
            t.join(timeout=3.0)                    # a 2B call in flight can take a moment; daemon thread
            if t.is_alive():
                log("the engine is still busy (a model call); quitting anyway")
        for wv in self.views.values():
            _guard(wv.configuration().userContentController().removeScriptMessageHandlerForName_, "fastcu")
        if self.activity is not None:
            _guard(self.AppKit.NSProcessInfo.processInfo().endActivity_, self.activity)

    def quit(self) -> None:
        self.shutdown()
        self.AppKit.NSApplication.sharedApplication().terminate_(None)

    def run(self):
        app = self.build()
        self.connect_ops()
        # Ctrl-C in the terminal: Python runs this at the next timer tick (main thread), then quits cleanly
        signal.signal(signal.SIGINT, lambda *a: self.quit())
        signal.signal(signal.SIGTERM, lambda *a: self.quit())     # kill / scripts/fastcu-app --stop
        if DEBUG:                                  # kill -USR1 <pid>: as if the shortcut was pressed
            signal.signal(signal.SIGUSR1, lambda *a: _guard(self.on_shortcut, "debug signal"))
        self.engine.start()
        if self.settings_win is not None and getattr(self.prefs, "first_run", False):
            self.handler.performSelector_withObject_afterDelay_("openWelcome:", None, WELCOME_AFTER_S)
        try:
            app.run()
        finally:
            self.shutdown()


def run(engine, outbox: "queue.Queue", shortcut: str = DEFAULT_SHORTCUT, type_shortcut: str = "",
        hold: str = "", prefs=None) -> int:
    """Start the shell (main thread) and the engine (worker thread); returns when the person quits."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("the Mac interface must run on the main thread")
    Shell(engine, outbox, shortcut=shortcut, type_shortcut=type_shortcut, hold=hold, prefs=prefs).run()
    return 0
