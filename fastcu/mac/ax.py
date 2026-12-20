"""The macOS-only layer: reads the accessibility (AX) tree through pyobjc.

Everything here returns plain Python values. Nothing in this module clicks, types,
presses keys or posts events; the only things it can change are which app is in
front (`MacReader.activate`, for --app / --tour) and, when asked for explicitly,
an app's accessibility switch (`MacReader.set_app_flag`).

pyobjc conventions used here (pyobjc-framework-ApplicationServices):

    err, value  = AXUIElementCopyAttributeValue(element, "AXTitle", None)
    err, values = AXUIElementCopyMultipleAttributeValues(element, names, 0, None)
    err, pid    = AXUIElementGetPid(element, None)
    err         = AXUIElementSetMessagingTimeout(element, seconds)
    err         = AXUIElementSetAttributeValue(element, name, value)

err is 0 on success. Common failures: -25204 cannot complete (app busy or not
answering), -25205 attribute unsupported, -25211 API disabled (no Accessibility
permission), -25212 no value.

NOT TESTED ON LINUX: this file cannot be exercised without macOS. The pure parts
it relies on (value parsing, walking, conversion) are tested separately.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import nullcontext

from . import tree as T
from .walk import Limits, walk_menu, walk_window

AX_ERRORS = {
    -25200: "failure", -25201: "illegal argument", -25202: "invalid element",
    -25203: "invalid observer", -25204: "cannot complete", -25205: "attribute unsupported",
    -25206: "action unsupported", -25207: "notification unsupported", -25208: "not implemented",
    -25209: "notification already registered", -25210: "notification not registered",
    -25211: "API disabled", -25212: "no value", -25213: "parameterized attribute unsupported",
    -25214: "not enough precision",
}
CANNOT_COMPLETE = -25204
# With these the element itself is unusable: asking attribute by attribute would only
# repeat the same failure (and, for a hung app, the same timeout) many times over.
_ELEMENT_DEAD = {-25202, CANNOT_COMPLETE, -25211}


PANEL_SUBROLES = {"AXFloatingWindow", "AXSystemFloatingWindow"}


class MacUnavailable(RuntimeError):
    """Not on macOS, or pyobjc is not installed."""


class ActivationError(RuntimeError):
    """An app could not be brought to the front."""


class MainThreadBusy(RuntimeError):
    """The main thread did not get to a call in time; the call was not made."""


def _frameworks():
    if sys.platform != "darwin":
        raise MacUnavailable(f"this needs macOS; this machine is {sys.platform}")
    try:
        import ApplicationServices as AS      # pyobjc-framework-ApplicationServices
        import AppKit                         # pyobjc-framework-Cocoa
        import Foundation
    except ImportError as e:
        raise MacUnavailable("pyobjc is not installed in this Python environment "
                             f"({e}); run: pip install -r requirements-mac.txt") from e
    for name in ("AXIsProcessTrusted", "AXUIElementCreateApplication", "AXUIElementCreateSystemWide",
                 "AXUIElementCopyAttributeValue"):
        if not hasattr(AS, name):
            raise MacUnavailable(f"this pyobjc has no {name}; upgrade with: "
                                 "pip install -U -r requirements-mac.txt")
    return AS, AppKit, Foundation


def _pair(res):
    """pyobjc gives (err, value) for a call with one out-parameter; be tolerant anyway."""
    if isinstance(res, tuple):
        if len(res) >= 2:
            return res[0], res[1]
        if len(res) == 1:
            return res[0], None
    return res, None


def _describe(v) -> str:
    try:
        s = str(v)
    except Exception:
        s = ""
    if "{" not in s:
        try:
            import CoreFoundation
            s = str(CoreFoundation.CFCopyDescription(v)) or s
        except Exception:
            pass
    return s


def _axvalue_numbers(v):
    """Numbers of an AXValue: from its description, else through AXValueGetValue if wrapped."""
    got = T.parse_axvalue(_describe(v))
    if got is not None:
        return got
    try:
        import ApplicationServices as AS
        kind = int(AS.AXValueGetType(v))            # 1 point, 2 size, 3 rect, 4 range, 5 error
        if kind not in (1, 2, 3):
            return None
        ok, s = _pair(AS.AXValueGetValue(v, kind, None))
        if not ok or s is None:
            return None
        if kind == 1:
            return [float(s.x), float(s.y)]
        if kind == 2:
            return [float(s.width), float(s.height)]
        return [float(s.origin.x), float(s.origin.y), float(s.size.width), float(s.size.height)]
    except Exception:
        return None


def plain(v, max_text: int = T.MAX_TEXT):
    """A pyobjc value as plain Python.

    str / bool / number stay; arrays become lists; NSURL becomes its string; an
    AXValue (point, size, rect) becomes a list of numbers, read from its description
    because AXValueGetValue is not reliably wrapped by pyobjc; an AXValue that holds
    an error (how a missing attribute comes back from the batch call) becomes None.
    AXUIElement handles are returned untouched.
    """
    if v is None:
        return None
    if isinstance(v, str):
        s = str(v)
        return s if len(s) <= max_text else s[:max_text]
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [plain(x, max_text) for x in v]
    name = type(v).__name__
    try:
        if "AXUIElement" in name:
            return v
        if name == "NSNull":
            return None
        if "AXValue" in name:
            return _axvalue_numbers(v)
        if hasattr(v, "objectAtIndex_") and hasattr(v, "count"):
            return [plain(x, max_text) for x in v]
        if hasattr(v, "absoluteString"):
            return str(v.absoluteString() or "")
        if "AttributedString" in name and hasattr(v, "string"):
            return str(v.string())[:max_text]
        if hasattr(v, "boolValue") and hasattr(v, "doubleValue"):       # an unbridged NSNumber
            d = float(v.doubleValue())
            return int(d) if d.is_integer() else d
        if "AXValue" in _describe(v):
            return _axvalue_numbers(v)
    except Exception:
        return None
    return v


class AXBackend:
    """Thin, failure-tolerant wrapper over the AX C functions."""

    # macOS answers an AX call about THIS process inside it, on the calling thread. For OpenDive's own windows that
    # is AppKit and WebKit code, which ends the process when it is not on the main thread (macOS 27). The interface
    # reads the screen on a worker thread, so it sets both of these (fastcu.ui.mac.Shell); the tools need neither.
    on_main = None    # on_main(fn, acts=False) -> fn() on the main thread, or MainThreadBusy; acts: not after a stop
    own_focus = staticmethod(lambda: nullcontext(False))    # with own_focus() as own: OpenDive's panel has the keyboard
    ACTING = ("AXUIElementPerformAction", "AXUIElementSetAttributeValue")

    def __init__(self, message_timeout: float = 1.0, batch: bool = True):
        self.AS, self.AppKit, self.Foundation = _frameworks()
        self.message_timeout = float(message_timeout)
        self.batch = batch and hasattr(self.AS, "AXUIElementCopyMultipleAttributeValues")
        self.batch_failures = 0
        self.errors: Counter = Counter()
        self.calls = 0
        self.last_error: int | str | None = None
        self.systemwide = self.AS.AXUIElementCreateSystemWide()
        # On the system-wide element the timeout applies to every AX call of this process.
        self.set_timeout(self.systemwide, self.message_timeout)

    def main(self, fn):
        """fn() on the main thread while the interface runs, else right here."""
        return fn() if self.on_main is None else self.on_main(fn)

    def own(self, el) -> bool:
        """The element is OpenDive's and the interface runs: its calls go to the main thread."""
        return self.on_main is not None and self.pid_of(el) == os.getpid()

    def call(self, name: str, el, *args):
        """An AX function that asks the element's app something: on the main thread when that app is OpenDive. If
        the main thread is busy the call is never made, and the answer is the one a busy app gives."""
        fn = getattr(self.AS, name)
        if not self.own(el):
            return fn(el, *args)
        try:
            return self.on_main(lambda: fn(el, *args), acts=name in self.ACTING)
        except MainThreadBusy:
            return CANNOT_COMPLETE, None

    # -- permissions
    def trusted(self) -> bool:
        try:
            return bool(self.AS.AXIsProcessTrusted())
        except Exception:
            return False

    def prompt_trust(self) -> bool:
        """Ask macOS to show its Accessibility dialog (also adds the app to the list)."""
        try:
            return bool(self.AS.AXIsProcessTrustedWithOptions(
                {self.AS.kAXTrustedCheckOptionPrompt: True}))
        except Exception:
            return False

    # -- elements
    def app_element(self, pid: int):
        el = self.AS.AXUIElementCreateApplication(int(pid))
        self.set_timeout(el, self.message_timeout)
        return el

    def set_timeout(self, el, seconds: float) -> None:
        try:
            self.AS.AXUIElementSetMessagingTimeout(el, float(seconds))
        except Exception:
            pass

    def _note(self, err) -> None:
        self.last_error = err
        self.errors[str(err)] += 1

    def attr_raw(self, el, name: str):
        """One attribute as pyobjc returns it, None on any failure."""
        self.calls += 1
        try:
            err, value = _pair(self.call("AXUIElementCopyAttributeValue", el, name, None))
        except Exception as e:
            self._note("exception:" + type(e).__name__)
            return None
        if err != 0:
            self._note(int(err))
            return None
        return value

    def attr(self, el, name: str):
        return plain(self.attr_raw(el, name))

    def attrs(self, el, names) -> dict:
        """Several attributes in one round trip, falling back to one call each."""
        names = list(names)
        if self.batch and self.batch_failures < 3:
            self.calls += 1
            try:
                err, values = _pair(self.call("AXUIElementCopyMultipleAttributeValues",
                                              el, names, 0, None))
            except Exception as e:
                self.batch_failures += 1
                self._note("batch-exception:" + type(e).__name__)
            else:
                if err == 0 and values is not None and len(values) == len(names):
                    self.batch_failures = 0
                    return {n: plain(v) for n, v in zip(names, values)}
                if err != 0:
                    self._note(int(err))
                    if int(err) in _ELEMENT_DEAD:
                        return {}
                else:
                    self.batch_failures += 1
        return {n: self.attr(el, n) for n in names}

    def set_attr(self, el, name: str, value) -> int | str:
        try:
            err = self.call("AXUIElementSetAttributeValue", el, name, value)
            return int(_pair(err)[0])
        except Exception as e:
            return "exception:" + type(e).__name__

    def pid_of(self, el) -> int | None:
        try:
            err, pid = _pair(self.AS.AXUIElementGetPid(el, None))
            return int(pid) if err == 0 and pid else None
        except Exception:
            return None

    def error_summary(self) -> dict:
        """{"-25212 no value": 310, ...}"""
        out = {}
        for k, n in self.errors.items():
            try:
                label = f"{k} {AX_ERRORS[int(k)]}"
            except (ValueError, KeyError):
                label = str(k)
            out[label] = n
        return out


def app_matches(info: dict | None, wanted: str) -> bool:
    """Does a running-app record match a name the user typed? (name, bundle id or path)"""
    if not info or not wanted:
        return False
    w = wanted.strip().rstrip("/").rsplit("/", 1)[-1].casefold()     # a path counts by its last part
    if w.endswith(".app"):
        w = w[:-4]
    base = (info.get("path") or "").rstrip("/").rsplit("/", 1)[-1]
    if base.casefold().endswith(".app"):
        base = base[:-4]
    return w in {(info.get("name") or "").casefold(), (info.get("bundle_id") or "").casefold(),
                 base.casefold()} - {""}


class MacReader:
    """What capture.py needs from the Mac, as plain dicts and neutral trees."""

    def __init__(self, message_timeout: float = 1.0, batch: bool = True):
        self.ax = AXBackend(message_timeout=message_timeout, batch=batch)
        self.AppKit, self.Foundation = self.ax.AppKit, self.ax.Foundation

    def trusted(self) -> bool:
        return self.ax.trusted()

    def prompt_trust(self) -> bool:
        return self.ax.prompt_trust()

    def pump(self, seconds: float = 0.05) -> None:
        """Let AppKit deliver pending notifications (NSWorkspace is stale without this)."""
        end = time.monotonic() + seconds
        try:
            self.Foundation.NSRunLoop.currentRunLoop().runUntilDate_(
                self.Foundation.NSDate.dateWithTimeIntervalSinceNow_(seconds))
        except Exception:
            pass
        rest = end - time.monotonic()       # the run loop returns at once when it has no sources
        if rest > 0:
            time.sleep(rest)

    # -- apps
    def _app_record(self, a) -> dict:
        rec = {"name": "", "bundle_id": "", "pid": 0, "regular": True, "path": ""}
        try:
            rec["name"] = str(a.localizedName() or "")
            rec["bundle_id"] = str(a.bundleIdentifier() or "")
            rec["pid"] = int(a.processIdentifier())
            rec["regular"] = int(a.activationPolicy()) == 0     # NSApplicationActivationPolicyRegular
            u = a.bundleURL()
            rec["path"] = str(u.path() or "") if u is not None else ""
        except Exception:
            pass
        return rec

    def running_apps(self) -> list[dict]:
        try:
            apps = self.AppKit.NSWorkspace.sharedWorkspace().runningApplications()
        except Exception:
            return []
        return [r for r in (self._app_record(a) for a in apps) if r["pid"]]

    def app_by_pid(self, pid: int) -> dict | None:
        try:
            a = self.AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
        except Exception:
            a = None
        return self._app_record(a) if a is not None else None

    def _own_window_shown(self) -> bool:
        try:
            return self.ax.main(lambda: any(w.isVisible() and w.canBecomeMainWindow()
                                            for w in self.AppKit.NSApp.windows()))
        except Exception:
            return True                                    # unknown: keep OpenDive (the old behaviour)

    def _top_window_pid(self) -> int | None:
        """The pid of the frontmost normal window (layer 0, on screen) that is not this process's."""
        try:
            import Quartz
            infos = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
                Quartz.kCGNullWindowID) or []
        except Exception:
            return None
        me = os.getpid()
        for d in infos:                                    # front to back
            try:
                if int(d.get("kCGWindowLayer", 1)) != 0 or int(d.get("kCGWindowOwnerPID", 0)) == me:
                    continue
                b = d.get("kCGWindowBounds") or {}
                if float(b.get("Width", 0)) < 50 or float(b.get("Height", 0)) < 50:
                    continue
                return int(d["kCGWindowOwnerPID"])
            except Exception:
                continue
        return None

    def front(self) -> dict | None:
        """The app that has keyboard focus: {"name", "bundle_id", "pid", "path", "via"}."""
        pid, via = None, ""
        with self.ax.own_focus() as own:                   # the answer is OpenDive: not asked (AXBackend.on_main)
            el = None if own else self.ax.attr_raw(self.ax.systemwide, "AXFocusedApplication")
        if own:
            pid, via = os.getpid(), "own"
        elif el is not None:
            pid, via = self.ax.pid_of(el), "ax"
        if not pid:
            self.pump(0.05)
            try:
                a = self.AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
                pid, via = (int(a.processIdentifier()), "nsworkspace") if a is not None else (None, "")
            except Exception:
                pid = None
        if pid and int(pid) == os.getpid():
            # fastcu's own HUD panel has the keyboard (the interface's text field or confirmation card: a
            # non-activating panel). The person's app is still the one in front: it keeps the menu bar.
            try:
                self.pump(0.05)
                a = self.AppKit.NSWorkspace.sharedWorkspace().menuBarOwningApplication()
                if a is not None and int(a.processIdentifier()) != os.getpid():
                    pid, via = int(a.processIdentifier()), "menubar"
            except Exception:
                pass
        if pid and int(pid) == os.getpid() and not self._own_window_shown():
            # the Dock app came forward with no window of its own (another app was hidden or quit; owner,
            # 12-18: after "close notes" every command was read on OpenDive's own menus): the app whose window
            # is frontmost on screen is the one the person sees. With Settings open, OpenDive itself is it.
            other = self._top_window_pid()
            if other:
                pid, via = other, "windows"
        if not pid:
            return None
        rec = self.app_by_pid(pid) or {"name": "", "bundle_id": "", "pid": pid, "regular": True,
                                       "path": ""}
        rec["via"] = via
        return rec

    def activate(self, name: str, launch: bool = True, timeout: float = 15.0,
                 settle: float = 1.0) -> dict:
        """Bring an app to the front with `open -a`; returns its record once it is frontmost."""
        # Only regular (Dock) apps can come to the front. Helpers can share the app's name:
        # Messages runs "Messages Assistant Extension.appex" under the name "Messages", and
        # `open -a` on that path fails.
        running = [r for r in self.running_apps() if r.get("regular") and app_matches(r, name)]
        if not running and not launch:
            raise ActivationError(f"{name} is not running (and --no-launch was given)")
        target = (running[0].get("path") if running else "") or name
        try:
            r = subprocess.run(["/usr/bin/open", "-a", target], capture_output=True, text=True,
                               timeout=30)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ActivationError(f"could not run `open -a {name}`: {e}") from e
        if r.returncode != 0:
            raise ActivationError((r.stderr or "").strip() or f"`open -a {name}` failed")
        deadline = time.monotonic() + timeout
        nudged = False
        while time.monotonic() < deadline:
            f = self.front()
            if app_matches(f, name) or (f and running and f.get("pid") == running[0].get("pid")):
                if settle > 0:
                    self.pump(settle)
                return self.front() or f
            if not nudged and time.monotonic() > deadline - timeout / 2:
                nudged = True                     # second try, through AppKit
                for rec in self.running_apps():
                    if rec.get("regular") and app_matches(rec, name):
                        try:
                            a = self.AppKit.NSRunningApplication \
                                .runningApplicationWithProcessIdentifier_(rec["pid"])
                            a.activateWithOptions_(1 << 1)      # ignoring other apps
                        except Exception:
                            pass
            self.pump(0.15)
        raise ActivationError(f"{name} did not come to the front within {timeout:.0f} s")

    # -- trees
    # Set by fastcu.live: the walks also keep each node's element handle (tree.HANDLE).
    keep_handles = False

    def menu_tree(self, pid: int, limits: Limits | None = None):
        """(neutral menu-bar tree or None, stats)."""
        app = self.ax.app_element(pid)
        bar = self.ax.attr_raw(app, "AXMenuBar")
        if bar is None:
            return None, {"nodes": 0, "error": self._last_error_text(), "ms": 0.0}
        return walk_menu(self.ax, bar, limits, keep_handles=self.keep_handles)

    def window(self, pid: int, limits: Limits | None = None):
        """({"title", "tree", "focused"}, stats) for the app's focused window."""
        app = self.ax.app_element(pid)
        info: dict = {"title": "", "tree": None, "focused": None}
        fel = self.ax.attr_raw(app, "AXFocusedUIElement")
        if fel is not None:
            raw = self.ax.attrs(fel, [a for a, _ in T.ELEMENT_ATTRS])
            node = {}
            for attr, key in T.ELEMENT_ATTRS:
                v = T.scalar(raw.get(attr))
                if v is not None and v != "":
                    node[key] = v
            info["focused"] = node or None
        win = self.ax.attr_raw(app, "AXFocusedWindow")
        if win is None:
            win = self.ax.attr_raw(app, "AXMainWindow")
        if win is None:
            wins = self.ax.attr_raw(app, "AXWindows")
            try:
                win = wins[0] if wins is not None and len(wins) else None
            except Exception:
                win = None
        if win is None:
            return info, {"nodes": 0, "error": "no window: " + self._last_error_text(), "ms": 0.0}
        info["title"] = T.clean(self.ax.attr(win, "AXTitle") or "")
        info["tree"], stats = walk_window(self.ax, win, limits, keep_handles=self.keep_handles)
        # The app's floating panels (Colors, Fonts, an inspector) are windows of their own: read them too, as
        # children of the window's tree (pilot 12-16: "the Colors panel is open, but no color controls are listed").
        from . import walk as W
        if W.GOAL_READ and info["tree"] is not None:
            try:
                wins = list(self.ax.attr_raw(app, "AXWindows") or [])
            except Exception:
                wins = []
            for w in wins[:8]:
                if w == win or self.ax.attr(w, "AXSubrole") not in PANEL_SUBROLES:
                    continue
                tree, st = walk_window(self.ax, w, limits, keep_handles=self.keep_handles)
                if tree is not None:
                    info["tree"].setdefault("children", []).append(tree)
                    stats["nodes"] = stats.get("nodes", 0) + st.get("nodes", 0)
        return info, stats

    def _last_error_text(self) -> str:
        e = self.ax.last_error
        try:
            return f"{e} {AX_ERRORS[int(e)]}"
        except (TypeError, ValueError, KeyError):
            return str(e)

    # -- opt-in accessibility switches (Electron: AXManualAccessibility, Chrome: AXEnhancedUserInterface)
    def get_app_flag(self, pid: int, name: str):
        return self.ax.attr(self.ax.app_element(pid), name)

    def set_app_flag(self, pid: int, name: str, value: bool):
        """Returns the error code (0 = accepted)."""
        return self.ax.set_attr(self.ax.app_element(pid), name, bool(value))
