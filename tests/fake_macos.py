"""A pretend macOS for tests: fake ApplicationServices / AppKit / Foundation modules.

This lets the macOS-only code (fastcu/mac/ax.py, the capture and doctor command lines)
run on Linux against a simulated accessibility tree. It follows the pyobjc conventions
as we understand them (out-parameters come back as (err, value) tuples). It proves the
code is internally consistent; it cannot prove that the real pyobjc behaves this way.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import types

from fastcu.mac import tree as T

NO_VALUE, UNSUPPORTED, API_DISABLED = -25212, -25205, -25211


class AXUIElementRef:
    def __init__(self, attrs=None, pid=0):
        self.attrs = attrs or {}
        self.pid = pid

    def __str__(self):
        return f"<AXUIElement 0x600000001 {{pid={self.pid}}}>"


class AXValueRef:
    def __init__(self, text):
        self.text = text

    def __str__(self):
        return f"<AXValue 0x600000002> {{value = {self.text}}}"


class NSArray:
    def __init__(self, items):
        self.items = list(items)

    def count(self):
        return len(self.items)

    def objectAtIndex_(self, i):
        return self.items[i]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def __iter__(self):
        return iter(self.items)


class NSURL:
    def __init__(self, s):
        self.s = s

    def absoluteString(self):
        return self.s

    def path(self):
        return self.s


def rect(f):
    return AXValueRef(f"x:{f[0]:.6f} y:{f[1]:.6f} w:{f[2]:.6f} h:{f[3]:.6f} type = kAXValueCGRectType")


def element(node: dict, pairs, pid: int, frame_attr: bool = True) -> AXUIElementRef:
    """A neutral fixture node as a fake AX element. A node's "actions" key (tests of
    fastcu.live) lists its AX actions; the default is ("AXPress",)."""
    if node.get("unread"):
        return AXUIElementRef({"_dead": True}, pid)
    attrs = {attr: node[key] for attr, key in pairs if key in node}
    if "actions" in node:
        attrs["_actions"] = tuple(node["actions"])
    if isinstance(attrs.get("AXURL"), str):
        attrs["AXURL"] = NSURL(attrs["AXURL"])
    if "frame" in node:
        f = node["frame"]
        if frame_attr:
            attrs["AXFrame"] = rect(f)
        attrs["AXPosition"] = AXValueRef(f"x:{f[0]:.6f} y:{f[1]:.6f} type = kAXValueCGPointType")
        attrs["AXSize"] = AXValueRef(f"w:{f[2]:.6f} h:{f[3]:.6f} type = kAXValueCGSizeType")
    if "children" in node:
        attrs["AXChildren"] = NSArray(element(c, pairs, pid, frame_attr) for c in node["children"])
    return AXUIElementRef(attrs, pid)


class RunningApp:
    def __init__(self, name, bundle_id, pid, path, regular=True):
        self.name, self.bundle_id, self.pid, self.path, self.regular = name, bundle_id, pid, path, regular
        self.activated = 0

    def localizedName(self):
        return self.name

    def bundleIdentifier(self):
        return self.bundle_id

    def processIdentifier(self):
        return self.pid

    def activationPolicy(self):
        return 0 if self.regular else 1

    def bundleURL(self):
        return NSURL(self.path) if self.path else None

    def activateWithOptions_(self, options):
        self.activated += 1
        return True


class World:
    """The simulated machine: running apps, which one is in front, and their AX trees."""

    def __init__(self):
        self.trusted = True
        self.apps: dict[int, RunningApp] = {}
        self.app_elements: dict[int, AXUIElementRef] = {}
        self.front_pid = 0
        self.batch_supported = True
        self.systemwide = AXUIElementRef({}, 0)
        self.opened: list[str] = []
        self.set_calls: list[tuple[int, str, object]] = []
        self.launchable: dict[str, tuple] = {}      # name -> (bundle id, pid, menubar, window)
        self.open_does_nothing = False
        self._real_run = subprocess.run
        self.calls = 0
        # acting (fastcu.live.macos): what was pressed, posted and run
        self.performed: list[tuple[str, str]] = []      # (AXTitle or AXDescription, action)
        self.events: list[tuple] = []                   # posted CGEvents
        self.ran: list[list[str]] = []                  # tools run (osascript, screencapture ...)
        self.tool_result: dict[str, tuple[int, str, str]] = {}   # argv[0] basename -> (rc, out, err)
        self.press_error = 0
        # OpenDive's own process (add_app(..., pid=os.getpid())): AppKit code that must run on the main thread
        self.menubar_pid = 0                            # the app that owns the menu bar (0: the one in front)
        self.own_windows: list = []                     # NSApp.windows()
        self.off_main: list[str] = []                   # calls that reached this process off the main thread

    def add_app(self, name, bundle_id, pid, menubar=None, window=None, focused=None, regular=True,
                frame_attr=True, front=False, path=None):
        self.apps[pid] = RunningApp(name, bundle_id, pid, path or f"/Applications/{name}.app", regular)
        attrs = {"AXRole": "AXApplication", "AXTitle": name}
        if menubar is not None:
            attrs["AXMenuBar"] = element(menubar, T.MENU_ATTRS, pid)
        if window is not None:
            w = element(window, T.ELEMENT_ATTRS, pid, frame_attr)
            attrs["AXFocusedWindow"] = w
            attrs["AXWindows"] = NSArray([w])
        if focused is not None:
            attrs["AXFocusedUIElement"] = element(focused, T.ELEMENT_ATTRS, pid)
        self.app_elements[pid] = AXUIElementRef(attrs, pid)
        if front or not self.front_pid:
            self.front_pid = pid

    def field(self) -> str:
        """What the posted key events typed into the focused field: text events add, Delete (51) removes
        the last character, Return (36) adds a newline; key combos with modifiers type nothing."""
        s = ""
        for e in self.events:
            if not isinstance(e, dict) or not e.get("down") or e.get("flags"):
                continue
            if "text" in e:
                s += e["text"]
            elif e.get("key") == 51:
                s = s[:-1]
            elif e.get("key") == 36:
                s += "\n"
        return s

    def _in_process(self, el, what: str) -> None:
        """The real macOS answers a call about the calling process inside it, on the calling thread."""
        pid = self.front_pid if el is self.systemwide else el.pid
        if pid == os.getpid() and threading.current_thread() is not threading.main_thread():
            self.off_main.append(what)

    # -- the fake C functions
    def _get(self, el, name):
        self.calls += 1
        self._in_process(el, name)
        if not self.trusted:
            return API_DISABLED, None
        if el is self.systemwide:
            if name == "AXFocusedApplication" and self.front_pid in self.app_elements:
                return 0, self.app_elements[self.front_pid]
            return NO_VALUE, None
        if el.attrs.get("_dead"):
            return -25202, None
        if name not in el.attrs:
            return (UNSUPPORTED if name.startswith("AXNoSuch") else NO_VALUE), None
        return 0, el.attrs[name]

    def copy_attribute(self, el, name, out):
        assert out is None
        return self._get(el, name)

    def copy_multiple(self, el, names, options, out):
        assert out is None and options == 0
        if not self.batch_supported:
            raise TypeError("AXUIElementCopyMultipleAttributeValues: not supported")
        self.calls += 1
        if not self.trusted:
            return API_DISABLED, None
        if el.attrs.get("_dead"):
            return -25202, None
        values = []
        for n in names:
            err, v = self._get(el, n)
            values.append(v if err == 0 else AXValueRef(f"error:{err} type = kAXValueAXErrorType"))
        return 0, NSArray(values)

    def perform_action(self, el, action):
        self._in_process(el, action)
        if not self.trusted:
            return API_DISABLED
        if el.attrs.get("_dead"):
            return -25202
        if action not in el.attrs.get("_actions", ("AXPress",)):
            return -25206
        self.performed.append((el.attrs.get("AXTitle") or el.attrs.get("AXDescription") or "", action))
        return self.press_error

    def action_names(self, el, out):
        self._in_process(el, "action names")
        if el.attrs.get("_dead"):
            return -25202, None
        return 0, NSArray(el.attrs.get("_actions", ("AXPress",)))

    def set_attribute(self, el, name, value):
        self._in_process(el, "set " + name)
        self.set_calls.append((el.pid, name, value))
        el.attrs[name] = value
        if name == "AXFocused" and value and not el.attrs.get("_no_focus") and el.pid in self.app_elements:
            self.app_elements[el.pid].attrs["AXFocusedUIElement"] = el      # the keyboard focus moves to it
        return 0

    # -- /usr/bin/open
    def run(self, cmd, **kw):
        if cmd[0].endswith("open") and cmd[1] == "-a":
            if cmd[2].rstrip("/").endswith((".appex", ".xpc")):      # what the real `open -a` does
                return subprocess.CompletedProcess(cmd, 1, "", f"The application {cmd[2]} cannot be "
                                                   "opened because its executable is missing.")
            target = cmd[2].rstrip("/").rsplit("/", 1)[-1].removesuffix(".app")
            self.opened.append(target)
            if self.open_does_nothing:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            for pid, a in self.apps.items():
                if a.regular and a.name.casefold() == target.casefold():
                    self.front_pid = pid
                    return subprocess.CompletedProcess(cmd, 0, "", "")
            if target in self.launchable:
                bundle_id, pid, menubar, window = self.launchable[target]
                self.add_app(target, bundle_id, pid, menubar, window, front=True)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 1, "", f"Unable to find application named '{target}'")
        name = cmd[0].rsplit("/", 1)[-1]
        if name in ("osascript", "screencapture", "pmset", "networksetup", "open"):
            self.ran.append(list(cmd))
            rc, out, err = self.tool_result.get(name, (0, "", ""))
            return subprocess.CompletedProcess(cmd, rc, out, err)
        return self._real_run(cmd, **kw)       # anything else (uname ...) is not ours to fake

    def modules(self) -> dict[str, types.ModuleType]:
        w = self
        AS = types.ModuleType("ApplicationServices")
        AS.kAXTrustedCheckOptionPrompt = "AXTrustedCheckOptionPrompt"
        AS.AXIsProcessTrusted = lambda: w.trusted
        AS.AXIsProcessTrustedWithOptions = lambda opts: w.trusted
        AS.AXUIElementCreateSystemWide = lambda: w.systemwide
        AS.AXUIElementCreateApplication = lambda pid: w.app_elements.get(pid, AXUIElementRef({"_dead": True}, pid))
        AS.AXUIElementCopyAttributeValue = w.copy_attribute
        AS.AXUIElementCopyMultipleAttributeValues = w.copy_multiple
        AS.AXUIElementSetAttributeValue = w.set_attribute
        AS.AXUIElementSetMessagingTimeout = lambda el, seconds: 0
        AS.AXUIElementGetPid = lambda el, out: (0, el.pid) if el.pid else (-25202, 0)
        AS.AXUIElementPerformAction = w.perform_action
        AS.AXUIElementCopyActionNames = w.action_names
        AS.kAXValueTypeCFRange = 4
        AS.AXValueGetValue = lambda v, kind, out: (True, tuple(v)) if isinstance(v, (tuple, list)) else (False, None)

        class _Workspace:
            def runningApplications(self):
                return NSArray(w.apps.values())

            def frontmostApplication(self):
                return w.apps.get(w.front_pid)

            def menuBarOwningApplication(self):
                return w.apps.get(w.menubar_pid or w.front_pid)

        class _App:
            def windows(self):
                if threading.current_thread() is not threading.main_thread():
                    w.off_main.append("NSApp.windows")
                return NSArray(w.own_windows)

        AppKit = types.ModuleType("AppKit")
        AppKit.NSApp = _App()
        AppKit.NSWorkspace = types.SimpleNamespace(sharedWorkspace=lambda: _Workspace())
        AppKit.NSRunningApplication = types.SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: w.apps.get(pid))
        Foundation = types.ModuleType("Foundation")
        Foundation.NSRunLoop = types.SimpleNamespace(
            currentRunLoop=lambda: types.SimpleNamespace(runUntilDate_=lambda d: None))
        Foundation.NSDate = types.SimpleNamespace(dateWithTimeIntervalSinceNow_=lambda s: s)
        Quartz = types.ModuleType("Quartz")
        Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft = 1, 2, 0
        Quartz.kCGHIDEventTap = 0
        Quartz.kCGEventMouseMoved = 5
        Quartz.CGEventCreateMouseEvent = lambda src, kind, pos, button: {"mouse": kind, "pos": tuple(pos)}
        Quartz.CGEventCreateKeyboardEvent = lambda src, code, down: {"key": code, "down": down}
        Quartz.CGEventCreateScrollWheelEvent = lambda src, unit, count, dy, dx=0: {"scroll": (dy, dx)}
        Quartz.CGEventSetFlags = lambda ev, flags: ev.update(flags=flags)
        Quartz.CGEventPost = lambda tap, ev: w.events.append(ev)
        Quartz.CGEventKeyboardSetUnicodeString = lambda ev, n, text: ev.update(text=text, n=n)

        class _NSEvent:
            @staticmethod
            def otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                    t, loc, flags, ts, win, ctx, subtype, data1, data2):
                return types.SimpleNamespace(CGEvent=lambda: {"media": data1 >> 16, "flags": flags})
        AppKit.NSEvent = _NSEvent
        return {"ApplicationServices": AS, "AppKit": AppKit, "Foundation": Foundation, "Quartz": Quartz}

    def install(self, monkeypatch):
        """Make this process look like a Mac running this world."""
        from fastcu.mac import ax
        monkeypatch.setattr(sys, "platform", "darwin")
        for name, mod in self.modules().items():
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr(ax.subprocess, "run", self.run)
        monkeypatch.setattr(ax.time, "sleep", lambda s: None)
        from fastcu.live import macos
        monkeypatch.setattr(macos.subprocess, "run", self.run)
        monkeypatch.setattr(macos.time, "sleep", lambda s: None)
        return self
