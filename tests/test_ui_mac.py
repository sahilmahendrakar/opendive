"""fastcu/ui/mac.py without a Mac: the pure logic of the shell (shortcut, Carbon hot key against a fake Carbon,
Escape twice, own input with the marker and with the posted-events record, key focus of the panel, the page
queue, coordinates for several displays, the material mask, command normalisation, the transparency switch)
and the honest stop (fastcu/ui/engine.py StopGate: nothing is done after a stop, typing stops between batches,
a 2B answer that comes back after the stop is not acted on)."""
import json
import queue
import sys
import threading
import time

import pytest

import fastcu.live.macos as MO
import fastcu.ui.mac as M
from fastcu.live import hands as H
from fastcu.live.macos import SYNTHETIC_MARK, MacOps, PostedEvents
from fastcu.mac.ax import MainThreadBusy
from fastcu.ui import events as E
from fastcu.ui.engine import STOPPED_PREFIX, GatedHands, GatedOps, Stopped, StopGate


# ---------------------------------------------------------------- the shortcut

def test_shortcut_parsing_and_carbon_modifiers():
    code, flags = M.parse_shortcut("ctrl-opt-space")
    assert (code, flags) == (49, M.FLAG_CTRL | M.FLAG_OPT)
    assert M.carbon_modifiers(flags) == M.CARBON_CTRL | M.CARBON_OPT == 4096 | 2048
    assert M.carbon_modifiers(M.parse_shortcut("cmd+shift+k")[1]) == 256 | 512
    assert M.shortcut_label("cmd-shift-space") == "⌘⇧Space"
    for bad in ("space", "ctrl-hyper-space", "ctrl-opt-nokey"):
        with pytest.raises(ValueError):
            M.parse_shortcut(bad)
    assert M.shortcut_command("idle", False) == "listen"
    assert M.shortcut_command("stopped", False) == "listen"
    assert M.shortcut_command("idle", True) == "stop"
    assert M.shortcut_command("typing", False) == "stop"
    g = M.ShortcutGate(0.3)
    assert g.accept(10.0) and not g.accept(10.1) and g.accept(10.5)
    # the shortcut as the menu shows it next to its item (display only)
    assert M.menu_key("ctrl-opt-space") == (" ", M.FLAG_CTRL | M.FLAG_OPT)
    assert M.menu_key("cmd+shift+k") == ("k", M.FLAG_CMD | M.FLAG_SHIFT)
    assert M.menu_key("") is None and M.menu_key("cmd-f5") is None and M.menu_key("ctrl-nokey") is None


class FakeCarbon:
    """The six HIToolbox calls, recording what they get; `fail` = {function name: OSStatus}."""

    def __init__(self, fail=None):
        self.calls, self.fail = [], fail or {}
        self.handler = None
        self.event_id = (M.HOTKEY_SIGNATURE, 1)

    def GetApplicationEventTarget(self):
        self.calls.append("target")
        return 1234

    def InstallEventHandler(self, target, handler, n, spec, user, out):
        self.calls.append(("install", target, n, spec.contents.eventClass, spec.contents.eventKind))
        self.handler = handler
        out.contents.value = 77
        return self.fail.get("InstallEventHandler", 0)

    def RemoveEventHandler(self, ref):
        self.calls.append(("remove", ref.value))
        return 0

    def RegisterEventHotKey(self, code, mods, hkid, target, options, out):
        self.calls.append(("register", code, mods, hkid.signature, hkid.id, target, options))
        out.contents.value = 88
        return self.fail.get("RegisterEventHotKey", 0)

    def UnregisterEventHotKey(self, ref):
        self.calls.append(("unregister", ref.value))
        return 0

    def GetEventParameter(self, event, name, typ, actual, size, actual_size, out):
        assert (name, typ, size) == (M.K_EVENT_PARAM_DIRECT_OBJECT, M.TYPE_EVENT_HOTKEY_ID, 8)
        out.contents.signature, out.contents.id = self.event_id
        return 0


def test_carbon_hot_key_registers_dispatches_and_unregisters():
    lib, fired = FakeCarbon(), []
    code, flags = M.parse_shortcut("ctrl-opt-space")
    hk = M.CarbonHotKey(code, flags, lambda: fired.append(1), lib=lib)
    assert hk.register() == 0 and hk.registered
    assert lib.calls[:3] == ["target", ("install", 1234, 1, M.K_EVENT_CLASS_KEYBOARD, M.K_EVENT_HOTKEY_PRESSED),
                             ("register", 49, 4096 | 2048, 0x66637531, 1, 1234, 0)]
    # the system calls the C function pointer: through ctypes, as Carbon would
    assert lib.handler(None, None, None) == 0 and fired == [1]
    lib.event_id = (M.HOTKEY_SIGNATURE, 2)                 # another hot key of this process (the type shortcut):
    assert lib.handler(None, None, None) == M.EVENT_NOT_HANDLED   # not ours, and left for its own handler
    lib.event_id = (0x41424344, 1)
    assert lib.handler(None, None, None) == M.EVENT_NOT_HANDLED
    assert fired == [1]
    typed = []                                             # the second hot key: its own id
    hk2 = M.CarbonHotKey(*M.parse_shortcut("ctrl-opt-t"), lambda: typed.append(1), lib=lib, hotkey_id=2)
    assert hk2.register() == 0 and lib.calls[-1][:5] == ("register", 17, 4096 | 2048, 0x66637531, 2)
    lib.event_id = (M.HOTKEY_SIGNATURE, 2)
    assert lib.handler(None, None, None) == 0 and typed == [1] and fired == [1]
    hk2.close()
    hk.close()
    hk.close()                                             # idempotent
    assert lib.calls[-2:] == [("unregister", 88), ("remove", 77)]


def test_carbon_hot_key_failure_is_reported_and_cleans_up():
    lib = FakeCarbon(fail={"RegisterEventHotKey": -9878})   # eventHotKeyExistsErr
    hk = M.CarbonHotKey(49, M.FLAG_OPT, lambda: None, lib=lib)
    assert hk.register() == -9878 and not hk.registered
    assert lib.calls[-1] == ("remove", 77)                  # the handler does not stay installed
    hk.close()
    assert lib.calls[-1] == ("remove", 77)
    # no Carbon at all (Linux): an error string, never an exception. Not on a Mac: there the real
    # Carbon would register a system-wide hot key for the length of the test
    if sys.platform != "darwin":
        st = M.CarbonHotKey(49, M.FLAG_CTRL, lambda: None).register()
        assert isinstance(st, str) and "OSError" in st


def test_a_callback_exception_never_reaches_carbon(capsys):
    lib = FakeCarbon()
    hk = M.CarbonHotKey(49, M.FLAG_CTRL, lambda: 1 / 0, lib=lib)
    hk.register()
    assert lib.handler(None, None, None) == 0
    assert "ZeroDivisionError" in capsys.readouterr().err


# ---------------------------------------------------------------- Escape twice, own input

def test_double_escape():
    d = M.DoubleEsc(0.5)
    assert not d.press(1.0) and d.press(1.4)
    assert not d.press(1.5)                                 # a third press starts again
    assert not d.press(2.2) and not d.press(2.3, repeat=True) and d.press(2.6)
    assert not d.press(5.0) and not d.press(5.6)            # too slow


def _key(code, chars=None, flags=0, marker=0):
    return {"kind": "key", "code": code, "flags": flags, "chars": chars, "marker": marker, "loc": (0.0, 0.0)}


def test_own_input_by_marker_and_by_record():
    clock = [100.0]
    posted = PostedEvents(window_s=0.35, clock=lambda: clock[0])
    own = M.OwnInput(posted)
    # the marker alone is enough (and claims the record)
    posted.record("key", 0, 0, "hello")
    assert own.is_ours(_key(0, "hello", marker=SYNTHETIC_MARK)) and not posted.items
    # the marker is lost: the record recognises fastcu's typed chunk, once
    posted.record("key", 0, 0, "hello")
    assert own.is_ours(_key(0, "hello"))
    assert not own.is_ours(_key(0, "hello"))                # one record explains one event
    # the person types while fastcu types: other characters are theirs
    posted.record("key", 0, 0, "world")
    assert not own.is_ours(_key(0, "x"))
    assert own.is_ours(_key(0, "world"))
    # Delete presses: by key code; the person's Return is not one of them
    posted.record("key", 51, 0)
    posted.record("key", 51, 0)
    assert own.is_ours(_key(51, "\x7f")) and own.is_ours(_key(51, "\x7f"))
    assert not own.is_ours(_key(51, "\x7f"))                # a third Delete: the person's
    posted.record("key", 36, M.FLAG_CMD)
    assert not own.is_ours(_key(36, "\r"))                  # flags differ
    # the window: a record older than 0.35 s explains nothing
    posted.record("key", 0, 0, "late")
    clock[0] += 0.5
    assert not own.is_ours(_key(0, "late"))
    # clicks: by location (top-left global points)
    posted.record("mouse", loc=(300.0, 200.0))
    assert not own.is_ours({"kind": "mouse", "marker": 0, "loc": (600.0, 200.0)})
    assert own.is_ours({"kind": "mouse", "marker": 0, "loc": (301.0, 199.0)})
    assert own.by_marker == 1 and own.by_record == 5


def test_mac_ops_record_what_they_post(monkeypatch):
    """fastcu/live/macos.py records every key-down / mouse-down it posts, before posting it."""
    posted = PostedEvents(window_s=10)
    monkeypatch.setattr(MO, "POSTED", posted)
    sent = []

    class Q:
        kCGHIDEventTap, kCGEventLeftMouseDown, kCGEventLeftMouseUp, kCGMouseButtonLeft = 0, 1, 2, 0
        kCGEventSourceUserData = 42
        CGEventCreateKeyboardEvent = staticmethod(lambda src, code, down: {"code": code, "down": down})
        CGEventCreateMouseEvent = staticmethod(lambda src, kind, loc, b: {"mouse": kind, "loc": loc})
        CGEventSetFlags = staticmethod(lambda ev, f: ev.update(flags=f))
        CGEventKeyboardSetUnicodeString = staticmethod(lambda ev, n, s: ev.update(chars=s))
        CGEventSetIntegerValueField = staticmethod(lambda ev, f, v: ev.update(mark=v))

        @staticmethod
        def CGEventPost(tap, ev):
            sent.append((len(posted.items), ev))

    ops = MacOps.__new__(MacOps)
    ops._quartz = lambda: Q
    monkeypatch.setattr(MO.time, "sleep", lambda s: None)
    ops.type_text("a" * 25)
    ops.backspace(2)
    ops.key("cmd-v")
    ops.click(10, 20)
    kinds = [(r["kind"], r["code"], r["flags"], r["chars"], r["loc"]) for r in posted.items]
    assert kinds == [("key", 0, 0, "a" * 20, None), ("key", 0, 0, "aaaaa", None), ("key", 51, 0, None, None),
                     ("key", 51, 0, None, None), ("key", 9, M.FLAG_CMD, None, None), ("mouse", None, 0, None, (10.0, 20.0))]
    assert all(ev["mark"] == SYNTHETIC_MARK for _, ev in sent)
    # each down was recorded before it was posted
    downs = [(n, ev) for n, ev in sent if ev.get("down") or ev.get("mouse") == 1]
    assert [n for n, _ in downs] == [1, 2, 3, 4, 5, 6]


def test_takes_control():
    assert M.takes_control("typing", ours=False, panel_is_key=False)
    assert M.takes_control("acting", ours=False, panel_is_key=False)
    assert not M.takes_control("typing", ours=True, panel_is_key=False)
    assert not M.takes_control("typing", ours=False, panel_is_key=True)
    assert not M.takes_control("thinking", ours=False, panel_is_key=False)
    assert not M.takes_control("listening", ours=False, panel_is_key=False)


class FakeNSEvent:
    def __init__(self, t, code=0, flags=0, chars="", cg=True):
        self.t, self.code, self.f, self.c, self.cg = t, code, flags, chars, cg

    def type(self):
        return self.t

    def keyCode(self):
        return self.code

    def modifierFlags(self):
        return self.f | (1 << 8) | (1 << 16)            # device-dependent bits and Caps Lock are ignored

    def characters(self):
        return self.c

    def CGEvent(self):
        return {"mark": SYNTHETIC_MARK} if self.cg else None


class FakeQuartz:
    class P:
        x, y = 5.0, 6.0

    @staticmethod
    def CGEventGetIntegerValueField(cg, f):
        assert f == 42
        return cg["mark"]

    @staticmethod
    def CGEventGetLocation(cg):
        return FakeQuartz.P()


def test_observe_an_nsevent():
    o = M.observe(FakeNSEvent(M.EV_KEYDOWN, 49, M.FLAG_CTRL | M.FLAG_OPT, " "), FakeQuartz)
    assert o == {"kind": "key", "marker": SYNTHETIC_MARK, "code": 49, "flags": M.FLAG_CTRL | M.FLAG_OPT,
                 "chars": " ", "loc": (5.0, 6.0)}
    o = M.observe(FakeNSEvent(M.EV_LEFT_DOWN, cg=False), FakeQuartz)
    assert o["kind"] == "mouse" and o["marker"] is None and o["loc"] is None


# ---------------------------------------------------------------- key focus of the panel

def test_key_focus_policy():
    f = M.KeyFocus()
    assert not f.wants_key()                                # idle: never key
    assert f.on_event({"type": "state", "state": "listening"}) is None and not f.wants_key()
    assert f.on_event({"type": "confirm", "asked": False}) is None and not f.wants_key()   # Show me
    assert f.on_event({"type": "confirm", "asked": True}) == "make_key" and f.wants_key()
    assert f.on_event({"type": "confirm_result", "answer": "no"}) == "relinquish" and not f.wants_key()
    # the card closes because of a stop
    f.on_event({"type": "confirm", "asked": True})
    assert f.on_event({"type": "state", "state": "stopped"}) == "relinquish"
    # the text field: key while it has the focus; the card's end does not take it away
    assert f.on_focus(True) is None and f.wants_key()
    f.on_event({"type": "confirm", "asked": True})
    assert f.on_event({"type": "confirm_result", "answer": "yes"}) is None and f.wants_key()
    assert f.on_focus(False) == "relinquish"
    # a click into the panel (a button): key during the click only, then given back
    f.mouse_down()
    assert f.wants_key()
    f.mouse_up()
    assert f.check() == "relinquish"
    f.mouse_down()
    f.on_focus(True)
    f.mouse_up()
    assert f.check() is None                                # the click focused the field: keep it
    f.resigned()                                            # the person clicked another app
    assert not f.wants_key()
    # before fastcu posts keys: always given back, card or field
    f.on_focus(True)
    f.on_event({"type": "confirm", "asked": True})
    assert f.leave() == "relinquish" and not f.wants_key()


# ---------------------------------------------------------------- the pages

def test_page_queue_holds_events_until_the_page_has_loaded():
    q = M.PageQueue(cap=3)
    ev = lambda t, **f: {"v": 1, "type": t, "t": 0, **f}   # noqa: E731
    assert q.push(ev("error", where="x", message="m")) == []
    assert q.push(ev("hello", mode="show")) == []           # hello resets the page: what came before goes
    assert q.push(ev("state", state="idle")) == []
    assert [e["type"] for e in q.page_loaded()] == ["hello", "state"]
    assert q.push(ev("word", i=0)) == [ev("word", i=0)]
    q.page_gone()                                           # the web content process ended: reloading
    for i in range(5):
        q.push(ev("word", i=i))
    assert [e["i"] for e in q.page_loaded()] == [2, 3, 4]   # bounded


def test_js_for_events():
    evs = [{"v": 1, "type": "word", "t": 0, "i": 0, "text": "café   </script>", "revised": False}]
    js = M.js_for_events(evs)
    assert js.startswith("(function (E) {") and js.endswith(");")
    inner = js[js.index("})(") + 3:-2]
    assert json.loads(inner) == evs and " " not in js  # ASCII only: safe in any JS string


def test_boot_script_and_commands_from_the_page():
    s = M.boot_script("ctrl-opt-space", opaque=True)
    assert json.loads(s[s.index("{}, ") + 4:-2]) == {"shortcut": "⌃⌥Space", "opaque": True}
    # WebKit hands JS numbers over as doubles and booleans possibly as 0 / 1
    c = M.normalize_command({"v": 1.0, "cmd": "confirm", "id": 3.0, "answer": "yes"})
    assert c == {"v": 1, "cmd": "confirm", "id": 3, "answer": "yes"} and type(c["id"]) is int
    E.validate_command(c)
    for raw in ({"v": 1, "cmd": "listen", "on": 1}, {"v": 1, "cmd": "focus", "on": 0.0}):
        c = M.normalize_command(raw)
        assert isinstance(c["on"], bool)
        E.validate_command(c)
    c = M.normalize_command({"v": 1, "cmd": "layout", "width": 560.0, "height": 101.5, "surfaces": []})
    assert c["width"] == 560.0 and c["height"] == 101.5
    c = M.normalize_command({"v": 1, "cmd": "confirm", "id": 2.5, "answer": "yes"})
    with pytest.raises(ValueError):
        E.validate_command(c)                               # not made valid by force

    class NSNull:
        pass
    assert M.to_python({"a": [1, NSNull(), "x"]}) == {"a": [1, None, "x"]}


class FakeWebView:
    def __init__(self, accept=True, reads_back=False, under=True):
        self.accept, self.reads_back, self.under = accept, reads_back, under
        self.kv, self.under_color = {}, None

    def setValue_forKey_(self, v, k):
        if not self.accept:
            raise KeyError("NSUnknownKeyException: drawsBackground")
        self.kv[k] = v

    def valueForKey_(self, k):
        return True if self.reads_back else self.kv[k]

    def setUnderPageBackgroundColor_(self, c):
        if not self.under:
            raise AttributeError("macOS 11")
        self.under_color = c


def test_transparency_switch_is_guarded():
    wv = FakeWebView()
    assert M.make_transparent(wv, "clear") and wv.kv == {"drawsBackground": False} and wv.under_color == "clear"
    assert not M.make_transparent(FakeWebView(accept=False), "clear")       # the private key is gone
    assert not M.make_transparent(FakeWebView(reads_back=True), "clear")    # accepted but ignored
    assert M.make_transparent(FakeWebView(under=False), "clear")            # macOS 11: no underPage color


# ---------------------------------------------------------------- coordinates

# AppKit frames: the primary 1440 x 900 at the origin; a 1920 x 1080 display above it; one to its left
PRIMARY = (0, 0, 1440, 900)
ABOVE = (0, 900, 1920, 1080)
LEFT = (-1280, 100, 1280, 800)
SCREENS = [PRIMARY, ABOVE, LEFT]


def test_appkit_and_accessibility_coordinates():
    assert M.appkit_to_ax(PRIMARY, 900) == (0, 0, 1440, 900)
    assert M.appkit_to_ax(ABOVE, 900) == (0, -1080, 1920, 1080)
    assert M.appkit_to_ax(LEFT, 900) == (-1280, 0, 1280, 800)
    r = (100.0, 50.0, 30.0, 20.0)
    assert M.ax_to_appkit(r, 900) == (100.0, 830.0, 30.0, 20.0)
    assert M.appkit_to_ax(M.ax_to_appkit(r, 900), 900) == r


def test_the_ring_goes_to_the_display_of_the_target():
    assert M.place_ring([10, 40, 30, 30], SCREENS, 900) == (0, [10.0, 40.0, 30.0, 30.0])
    assert M.place_ring([100, -1000, 50, 20], SCREENS, 900) == (1, [100.0, 80.0, 50.0, 20.0])
    assert M.place_ring([-1200, 700, 40, 40], SCREENS, 900) == (2, [80.0, 700.0, 40.0, 40.0])
    # centre off every display: the one it overlaps most
    assert M.screen_for([1430, 880, 100, 10], [PRIMARY], 900) == 0
    assert M.screen_for([5000, 5000, 10, 10], SCREENS, 900) == 0


def test_panel_placement_and_material_mask():
    # HUD v3: a 460 x 52 pt capsule in a panel just big enough for it (12 pt each side, 2 above and below)
    assert (M.PANEL_W, M.PANEL_H) == (484, 56)
    assert M.panel_origin((0, 25, 1440, 850), M.PANEL_W) == (478, 25 + M.BOTTOM)
    assert M.panel_height(52) == 56 and M.panel_height(10) == 56 and M.panel_height(150) == 154
    # the capsule only: centred, 2 pt above the web view's bottom edge
    assert M.mask_rects(460, 52, [[0, 0, 460, 52, 26]], M.PANEL_W) == [(12.0, 2.0, 460.0, 52.0, 26.0)]
    # card above the capsule: the card's rectangle is measured from the top, the mask from the bottom
    rects = M.mask_rects(460, 172, [[0, 120, 460, 52, 26], [0, 0, 460, 110, 24]], M.PANEL_W)
    assert rects == [(12.0, 2.0, 460.0, 52.0, 26.0), (12.0, 64.0, 460.0, 110.0, 24.0)]
    # hidden (not listening): no shapes at all
    assert M.mask_rects(340, 40, [], M.PANEL_W) == []


def test_which_events_put_the_panel_on_screen():
    assert not M.wants_panel({"type": "hello", "mode": "act"})
    assert not M.wants_panel({"type": "state", "state": "idle"})          # not listening: nothing on screen
    for st in ("listening", "thinking", "acting", "typing", "confirming", "handed_off", "stopped"):
        assert M.wants_panel({"type": "state", "state": st})
    assert M.wants_panel({"type": "confirm", "asked": True}) and not M.wants_panel({"type": "confirm", "asked": False})
    assert not M.wants_panel({"type": "word", "text": "open"}) and not M.wants_panel({"type": "level", "level": 0.4})


def test_mac_module_imports_on_linux_and_classes_are_built_lazily():
    assert M._CLASSES == {}                                 # nothing Objective-C at import time
    if sys.platform == "darwin":
        return                                              # PyObjC is installed: building them is the Mac run's job
    with pytest.raises(ImportError):
        M.objc_classes()                                    # no PyObjC here: it is only needed on the Mac


# ---------------------------------------------------------------- stop is honest

class FakeOps:
    def __init__(self, gate=None, close_after=None):
        self.log, self.gate, self.close_after = [], gate, close_after

    def type_text(self, s):
        self.log.append(("type", s))
        if self.close_after and len(self.log) >= self.close_after:
            self.gate.close("esc esc")

    def backspace(self, n):
        self.log.append(("del", n))

    def key(self, combo):
        self.log.append(("key", combo))

    def front(self):
        return {"name": "Finder"}


def test_typing_stops_before_the_next_batch():
    gate = StopGate()
    inner = FakeOps(gate, close_after=2)
    ops = GatedOps(inner, gate)
    with pytest.raises(Stopped):
        ops.type_text("x" * 95)                             # five batches of at most 20
    assert inner.log == [("type", "x" * 20), ("type", "x" * 20)]
    with pytest.raises(Stopped):
        ops.backspace(3)
    with pytest.raises(Stopped):
        ops.key("return")
    assert ops.front() == {"name": "Finder"}                # reading is never blocked
    gate.open()
    inner.close_after = None
    ops.backspace(23)
    assert inner.log[-3:] == [("del", 10), ("del", 10), ("del", 3)]
    leave = []
    ops.before_keys = lambda: leave.append(1)               # the shell gives the keyboard back first
    ops.type_text("abc")
    ops.key("return")
    assert leave == [1, 1]


def test_gated_hands_do_nothing_after_a_stop():
    gate = StopGate()

    class Hands:
        ops = FakeOps()

        def execute(self, plan, dry_run=True):
            raise AssertionError("must not run after a stop")

        def live_update(self, lt, text, dry_run=True):
            raise AssertionError("must not run after a stop")
    gh = GatedHands(Hands(), gate)
    assert isinstance(gh.ops, GatedOps)
    gate.close("you took over")
    plan = H.Plan("app:Spotify", "app", "open Spotify", "Spotify")
    r = gh.execute(plan, dry_run=False)
    assert r.status == H.FAILED and r.reason == STOPPED_PREFIX + "you took over"
    lt = H.LiveText("route:type", "type", H.LIVE_FORMS[next(iter(H.LIVE_FORMS))], H.TYPE, "Finder: search", "Finder")
    assert gh.live_update(lt, "hello", dry_run=False).reason.startswith(STOPPED_PREFIX)


from test_live_session import NF, Model, world  # noqa: E402,F401


class SlowBig(Model):
    """The 2B, busy on its first call until released."""

    def __init__(self, table):
        super().__init__(table)
        self.entered, self.release = threading.Event(), threading.Event()

    def score(self, context, pending, shortlist=None):
        if not self.release.is_set():
            self.entered.set()
            assert self.release.wait(10)
        return super().score(context, pending, shortlist)


def _act_engine(world, small, big):
    from fastcu.live import trace as TR
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    from fastcu.live.screen import Capturer
    from fastcu.live.session import Session
    from fastcu.mac import ax
    from fastcu.ui.engine import Engine, ObservedBig, Translator
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model(small), ObservedBig(big, tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=False, settle_s=0, observer=tr)
    eng = Engine(sess, tr)
    eng.start()
    return eng, seen


def test_stop_while_a_2b_call_is_in_flight_drops_its_answer(world):
    """Act mode: the 2B is busy when the person stops; its answer comes back afterwards and is NOT acted on;
    the HUD says "stopped" at once; the next command acts again."""
    from test_ui import _until
    small = {"new folder": {NF: 9.0}}
    big = SlowBig({"new folder": {NF: 0.9, "@not_yet": 0.01}, "new": {NF: 0.9, "@not_yet": 0.01}})
    eng, seen = _act_engine(world, small, big)
    assert isinstance(eng.session.hands, GatedHands) and eng.ops is eng.session.hands.ops
    for w in ("new", "folder"):
        eng.command(E.command("word", text=w))
    eng.command(E.command("end"))
    assert big.entered.wait(10), "the 2B was never asked"
    eng.command(E.command("stop"))
    st = _until(seen, lambda e: e["type"] == "state" and e["state"] == "stopped", timeout=2)
    assert st and big.release.is_set() is False            # shown while the 2B is still busy
    big.release.set()
    got = _until(seen, lambda e: e["type"] == "command" and e["phase"] == "end" and e.get("stopped"))
    assert world.performed == []                           # the late answer did nothing
    res = [e for e in got if e["type"] == "result"]
    assert [(e["status"], e["label"], e["why"]) for e in res] == \
        [("failed", "Stopped, not done: Choose File › New Folder", "you stopped it")]
    assert res[0]["reason"] == STOPPED_PREFIX + "stop"
    assert "action" in [e["type"] for e in got]            # decided after "stopped" was shown, not done
    assert not eng.gate.closed                             # the session dropped the command: open again
    for w in ("new", "folder"):
        eng.command(E.command("word", text=w))
    eng.command(E.command("end"))
    _until(seen, lambda e: e["type"] == "result" and e["status"] == "done")
    assert world.performed
    eng.close()


def test_a_question_asked_after_a_stop_is_a_no():
    """A confirmation asked after the stop (before the session saw it) is a no without waiting."""
    from fastcu.ui.engine import Engine, Translator

    class S:
        dry_run, asynchronous, ask = False, False, None
        hands = type("Hd", (), {"ops": FakeOps()})()
    eng = Engine(S(), Translator(lambda e: None), gate=True)
    eng.answers.put(True)                                  # a stale yes from an earlier card
    eng.gate.close("esc esc")
    t = time.monotonic()
    assert eng._ask("empty the trash?") is False and time.monotonic() - t < 0.5
    assert eng.answers.empty()


# ---------------------------------------------------------------- the shell's glue, against fake AppKit objects

class _Rect:
    def __init__(self, x, y, w, h):
        self.origin = type("O", (), {"x": x, "y": y})()
        self.size = type("S", (), {"width": w, "height": h})()


class FakeScreen:
    def __init__(self, f):
        self.f = f

    def frame(self):
        return _Rect(*self.f)


class FakeAppKit:
    screens_ = [FakeScreen(PRIMARY), FakeScreen(ABOVE)]

    class NSScreen:
        @staticmethod
        def screens():
            return FakeAppKit.screens_


class FakeView:
    def __init__(self):
        self.js = []

    def evaluateJavaScript_completionHandler_(self, js, done):
        if js == M.TYPE_INPUT_JS:                         # the shell asks the page for its text field
            self.js.append("typeInput")
        else:
            self.js.append(json.loads(js[js.index("})(") + 3:-2]))


class FakePanel:
    def __init__(self, shell):
        self.shell, self.key, self.calls, self.alpha = shell, False, [], 1.0

    def setAlphaValue_(self, a):
        self.alpha = a

    def animator(self):
        return self

    def frame(self):
        from types import SimpleNamespace as NS               # already the page's height: no resize
        return NS(origin=NS(x=0, y=28), size=NS(width=484, height=M.panel_height(40.0)))

    def setFrame_display_(self, f, d):
        pass

    def invalidateShadow(self):
        pass

    def isKeyWindow(self):
        return self.key

    def makeKeyWindow(self):
        self.calls.append("makeKey")
        if self.shell.focus.wants_key():                  # AppKit asks canBecomeKeyWindow
            self.key = True

    def makeFirstResponder_(self, v):
        self.calls.append("firstResponder")

    def orderOut_(self, s):
        self.calls.append("orderOut")
        self.key = False

    def orderFrontRegardless(self):
        self.calls.append("orderFront")
        if self.shell.focus.wants_key():
            raise AssertionError("ordered in while it may still become key")


class FakeRing:
    def __init__(self):
        self.frames = []

    def setFrame_display_(self, f, d):
        self.frames.append((f.origin.x, f.origin.y))


class FakeTr:
    state, listening, mode = "idle", False, "act"


class FakeEngine:
    def __init__(self):
        self.tr, self.cmds, self.stops = FakeTr(), [], []

    def command(self, c):
        self.cmds.append(c)

    def stop(self, why):
        self.stops.append(why)


def _shell():
    eng, out = FakeEngine(), queue.Queue()
    sh = M.Shell(eng, out)
    sh.AppKit, sh.Quartz = FakeAppKit, FakeQuartz
    sh.views = {"hud": FakeView(), "ring": FakeView()}
    sh.queues = {"hud": M.PageQueue(), "ring": M.PageQueue()}
    sh.panel, sh.hud, sh.ring = FakePanel(sh), sh.views["hud"], FakeRing()
    sh.update_menu = lambda: None
    sh.own = M.OwnInput(PostedEvents(window_s=0.35))
    return sh, eng, out


def _ev(t, **f):
    return E.event(t, 0, **f)


ACTION = dict(id=1, candidate="el:back", kind="element", tier="change", label="Press Back", past="Pressed Back",
              would="Would press Back", app="Finder", rect=[100.0, -1000.0, 50.0, 20.0], words=[0], trigger=0,
              own=False, end_signal=None, who="2b", mode="show")


def test_shell_drain_holds_events_until_each_page_loaded_and_places_the_ring():
    sh, eng, out = _shell()
    out.put(_ev("hello", mode="show", engine="fastcu", source="live"))
    out.put(_ev("action", **ACTION))
    sh.drain()
    assert sh.views["hud"].js == [] and sh.views["ring"].js == []      # not loaded yet: nothing evaluated
    assert sh.ring.frames == [(0, 900)]                                # the target is on the display above
    sh.page_loaded(sh.views["hud"])
    assert [e["type"] for e in sh.views["hud"].js[0]] == ["hello", "action"]
    assert sh.views["hud"].js[0][1]["rect"] == ACTION["rect"]          # the HUD gets the event as it is
    sh.page_loaded(sh.views["ring"])
    assert sh.views["ring"].js[0][1]["rect"] == [100.0, 80.0, 50.0, 20.0]   # the ring: its display's points
    out.put(_ev("word", i=0, text="back", revised=False))
    out.put(_ev("state", state="listening", prev="idle"))
    sh.drain()
    assert len(sh.views["hud"].js) == 2 and len(sh.views["hud"].js[1]) == 2   # one call per page per tick


def test_shell_notices_come_back_after_every_hello():
    sh, eng, out = _shell()
    sh.notice("ui:shortcut", "could not be registered")
    sh.drain()
    out.put(_ev("hello", mode="show", engine="fastcu", source="live"))
    sh.drain()
    sh.page_loaded(sh.views["hud"])
    assert [e["type"] for e in sh.views["hud"].js[0]] == ["hello", "error"]


def test_shell_key_focus_for_the_card_and_the_field():
    sh, eng, out = _shell()
    out.put(_ev("confirm", id=1, action=None, what="Empty the Trash", text=None, reason="x", asked=True))
    sh.drain()
    assert sh.visible and sh.panel.key and sh.panel.calls == ["orderFront", "makeKey", "firstResponder"]
    out.put(_ev("confirm_result", id=1, answer="no"))
    sh.drain()
    assert not sh.panel.key and sh.panel.calls[-2:] == ["orderOut", "orderFront"]
    # the text field: the page says it has the focus; numbers / booleans as WebKit hands them over
    sh.on_command({"v": 1.0, "cmd": "focus", "on": 1})
    assert sh.focus.field and eng.cmds == []
    sh.panel.key = True
    sh.on_command({"v": 1, "cmd": "focus", "on": False})
    assert not sh.panel.key
    sh.on_command({"v": 1, "cmd": "confirm", "id": 2.0, "answer": "yes"})
    assert eng.cmds == [{"v": 1, "cmd": "confirm", "id": 2, "answer": "yes"}]
    sh.on_command({"v": 1, "cmd": "launch"})                          # dropped, not passed on
    assert len(eng.cmds) == 1
    # before fastcu posts keys: the keyboard leaves the panel even with the field focused
    sh.focus.on_focus(True)
    sh.panel.key = True
    sh.leave_panel()
    assert not sh.panel.key and not sh.focus.wants_key() and sh._left.is_set()


def test_shell_keys_shortcut_esc_esc_and_your_input():
    sh, eng, out = _shell()
    K = lambda code, chars="", flags=0, mark=0: FakeKey(code, chars, flags, mark)   # noqa: E731
    sh.on_key(K(49, " ", M.FLAG_CTRL | M.FLAG_OPT), local=False)    # no hot key: the monitor's shortcut
    assert eng.cmds == [E.command("listen", on=True)]
    sh.on_key(K(49, " ", M.FLAG_CTRL | M.FLAG_OPT), local=False)    # the same press seen twice: once
    assert len(eng.cmds) == 1
    eng.tr.state = "typing"
    sh.own.posted.record("key", 0, 0, "hello wor")
    sh.on_key(K(0, "hello wor"), local=False)                       # fastcu's own chunk, marker lost
    assert eng.stops == []
    sh.on_key(K(0, "q", mark=SYNTHETIC_MARK), local=False)          # marked: fastcu's own
    assert eng.stops == []
    sh.on_key(K(4, "h"), local=True)                                # typed into the pill: not a take-over
    assert eng.stops == []
    sh.on_key(K(4, "h"), local=False)                               # the person's key in the front app
    assert eng.stops == ["you took over"]
    eng.tr.state = "listening"
    sh.on_key(K(53, "\x1b"), local=False)
    sh.on_key(K(53, "\x1b"), local=False)
    assert eng.stops == ["you took over", "esc esc"]
    eng.tr.state = "acting"
    sh.own.posted.record("mouse", loc=(5.0, 6.0))                   # FakeQuartz puts every event at (5, 6)
    sh.on_click(FakeClick())
    assert eng.stops[-1] == "esc esc"
    sh.on_click(FakeClick())
    assert eng.stops[-1] == "you took over"


class FakeKey(FakeNSEvent):
    def __init__(self, code, chars, flags, mark):
        super().__init__(M.EV_KEYDOWN, code, flags, chars)
        self.mark = mark

    def CGEvent(self):
        return {"mark": self.mark}

    def isARepeat(self):
        return False


class FakeClick(FakeNSEvent):
    def __init__(self):
        super().__init__(M.EV_LEFT_DOWN)

    def CGEvent(self):
        return {"mark": 0}


def test_the_panel_is_on_screen_only_while_there_is_something_to_show():
    sh, eng, out = _shell()
    assert not sh.visible and sh.panel.calls == []                    # not listening: nothing on screen
    out.put(_ev("hello", mode="act", engine="fastcu", source="live", voice=True))
    out.put(_ev("state", state="idle", prev=None))
    sh.drain()
    assert not sh.visible and sh.panel.calls == []
    out.put(_ev("state", state="listening", prev="idle"))             # the shell shows it without the page
    out.put(_ev("level", level=0.4))
    sh.drain()
    assert sh.visible and sh.panel.calls == ["orderFront"]
    sh.on_command({"v": 1, "cmd": "layout", "width": 340.0, "height": 40.0, "surfaces": [], "visible": 0})
    assert not sh.visible and sh.panel.calls == ["orderFront", "orderOut"]   # the page: nothing to show any more
    sh.on_command({"v": 1, "cmd": "layout", "width": 340, "height": 40, "surfaces": [], "visible": False})
    assert sh.panel.calls == ["orderFront", "orderOut"]               # once
    # giving the keyboard back while hidden does not bring the panel back
    sh.panel.key = True
    sh.relinquish_key()
    assert not sh.panel.key and sh.panel.calls[-1] == "orderOut" and not sh.visible


def test_the_panel_fades_with_the_capsule_and_leaves_no_shadow_behind():
    sh, eng, out = _shell()
    sh.opaque = True                                                  # the path without the material mask
    eng.tr.state, eng.tr.listening = "listening", True
    lay = {"v": 1, "cmd": "layout", "width": 340.0, "height": 40.0, "surfaces": []}
    sh.on_command(dict(lay, visible=True))
    assert sh.visible and sh.panel.alpha == 1.0                       # in with the capsule
    sh.on_command(dict(lay, visible=True, fading=True))
    assert sh.visible and sh.panel.alpha == 0.0                       # the material and shadow fade with the page
    sh.on_command(dict(lay, visible=True, fading=False))
    assert sh.panel.alpha == 1.0                                      # back before it was gone
    sh.on_command(dict(lay, visible=True, fading=True))
    eng.tr.state, eng.tr.listening = "idle", False
    sh.on_command(dict(lay, visible=False))
    assert not sh.visible and sh.panel.calls[-1] == "orderOut"
    sh.on_command(dict(lay, visible=True))
    assert sh.visible and sh.panel.alpha == 1.0 and sh.panel.calls[-1] == "orderFront"


def test_type_input_from_the_shortcut_or_the_menu():
    sh, eng, out = _shell()
    sh.type_input()                                                   # the menu's Type a Command / the type hot key
    assert eng.cmds == [E.command("listen", on=True)] and sh.visible and sh.focus.field
    assert sh.panel.key and sh.panel.calls == ["orderFront", "makeKey", "firstResponder"]
    assert sh.views["hud"].js == ["typeInput"]
    eng.tr.listening = True
    sh.type_input()
    assert len(eng.cmds) == 1                                         # already listening: only the field
    # a run without a microphone: the start shortcut opens the text field (there is nothing to listen with)
    sh2, eng2, out2 = _shell()
    eng2.voice = None
    sh2.on_shortcut("hot key")
    assert sh2.views["hud"].js == ["typeInput"] and eng2.cmds == [E.command("listen", on=True)] and eng2.stops == []
    eng2.tr.state = "acting"                                          # while something runs it still stops
    sh2.shortcut_gate = M.ShortcutGate(0.0)
    sh2.on_shortcut("hot key")
    assert eng2.stops == ["shortcut"]
    # an optional second shortcut is parsed up front; a bad one is refused like the first
    assert M.Shell(FakeEngine(), queue.Queue(), type_shortcut="ctrl-opt-t").type_key == (17, M.FLAG_CTRL | M.FLAG_OPT)
    assert M.Shell(FakeEngine(), queue.Queue()).type_key is None
    with pytest.raises(ValueError):
        M.Shell(FakeEngine(), queue.Queue(), type_shortcut="t")


def test_menu_online_handoff_item_follows_the_mode_and_drain_refreshes_it():
    class Item:
        def __init__(self):
            self.state, self.title = None, None

        def setState_(self, s):
            self.state = s

        def setTitle_(self, t):
            self.title = t
    eng, out = FakeEngine(), queue.Queue()
    sh = M.Shell(eng, out)
    sh.m_listen, sh.m_show, sh.m_act, sh.m_handoff = Item(), Item(), Item(), Item()
    eng.tr.listening, eng.tr.mode = False, "act"        # the interface's default: Act
    eng.tr.handoff_status = None
    M.Shell.update_menu(sh)
    assert sh.m_handoff.state == 0                      # no controller: unchecked (local)
    assert (sh.m_listen.title, sh.m_act.state, sh.m_show.state) == ("Start Listening", 1, 0)
    eng.tr.listening, eng.tr.mode = True, "show"
    M.Shell.update_menu(sh)
    assert (sh.m_listen.title, sh.m_act.state, sh.m_show.state) == ("Stop Listening", 0, 1)
    eng.tr.handoff_status = {"mode": "online", "available": True, "label": "m", "why": ""}
    M.Shell.update_menu(sh)
    assert sh.m_handoff.state == 1
    sh3 = M.Shell(eng, out)                             # the real menu has no Act / Show me / hand-off items
    sh3.m_listen = Item()
    M.Shell.update_menu(sh3)
    assert sh3.m_listen.title == "Stop Listening"
    src = open(M.__file__).read()
    assert '"Show me (dry run)"' not in src and '"Online hand-off"' not in src and '("Act", "setAct:"' not in src
    sh2, eng2, out2 = _shell()
    calls = []
    sh2.update_menu = lambda: calls.append(1)
    out2.put(_ev("handoff_mode", mode="local", available=False, label="m", why="ANTHROPIC_API_KEY is not set"))
    sh2.drain()
    assert calls == [1]


def test_the_drain_timer_slows_down_at_rest_and_speeds_up_for_events():
    sh, eng, out = _shell()
    ticks = []

    def set_tick(fast):
        ticks.append(fast)
        sh.tick_fast = fast
    sh.set_tick, sh.tick_fast, sh.panel_shown = set_tick, True, lambda: False
    sh.drain()
    assert ticks == []                                   # events a moment ago: still fast
    sh.last_event_t -= 3
    sh.drain()
    assert ticks == [False]                              # 2 s quiet, nothing on screen: the slow tick
    out.put(_ev("hello", mode="show", engine="fastcu", source="live"))
    sh.drain()
    assert ticks == [False, True]
    sh.last_event_t -= 3
    sh.panel_shown = lambda: True
    sh.drain()
    assert ticks == [False, True]                        # something on screen: stays fast


def test_a_stale_nothing_to_show_from_the_page_does_not_hide_the_capsule_while_listening():
    assert M.page_hide_is_stale("listening", True) and M.page_hide_is_stale("acting", False)
    assert M.page_hide_is_stale("idle", True)                       # listening, the state not yet sent
    assert not M.page_hide_is_stale("idle", False) and not M.page_hide_is_stale("stopped", False)


def test_the_menu_shortcut_pops_the_menu_up_where_the_menu_bar_item_cannot_be_reached():
    # a full menu bar hides the item behind the notch: Control-Option-comma is the menu at the pointer (its own id)
    assert M.parse_shortcut(M.MENU_SHORTCUT) == (43, M.FLAG_CTRL | M.FLAG_OPT)
    lib, shown = FakeCarbon(), []
    hk = M.CarbonHotKey(*M.parse_shortcut(M.MENU_SHORTCUT), lambda: shown.append(1), lib=lib, hotkey_id=3)
    assert hk.register() == 0 and lib.calls[-1][:5] == ("register", 43, 4096 | 2048, 0x66637531, 3)
    lib.event_id = (M.HOTKEY_SIGNATURE, 3)
    assert lib.handler(None, None, None) == 0 and shown == [1]
    lib.event_id = (M.HOTKEY_SIGNATURE, 2)                 # the type shortcut's press is not the menu's
    assert lib.handler(None, None, None) == M.EVENT_NOT_HANDLED and shown == [1]
    hk.close()


def test_v4_uses_the_system_frosted_material_and_glass_only_on_request():
    # HUD v4 "Frosted": NSVisualEffectView popover material by default (the page puts its --veil tone over it);
    # the v3 Liquid Glass adapted to the backdrop and lost contrast, so it is behind FASTCU_UI_GLASS=1
    import inspect
    assert M.MATERIAL_V4 == {"popover": 6, "hud": 13} and M.MATERIAL_POPOVER == 6
    src = inspect.getsource(M.Shell.build)
    assert 'os.environ.get("FASTCU_UI_GLASS", "0") == "1"' in src
    assert 'os.environ.get("FASTCU_UI_MATERIAL", "popover")' in src


# ---------------------------------------------------------------- the hold keys (push to talk)

def test_hold_keys_parse_and_the_hold_itself():
    """Owner, 2026-12-15: "a hotkey that only listens while i hold the button ... like if just do control option"."""
    CO = M.FLAG_CTRL | M.FLAG_OPT
    assert M.parse_hold("ctrl-opt") == CO == M.parse_hold("Control+Option") and M.hold_label("ctrl-opt") == "⌃⌥"
    for bad in ("ctrl", "ctrl-space", "ctrl-ctrl", ""):
        with pytest.raises(ValueError):
            M.parse_hold(bad)
    h = M.HoldToTalk(CO, delay_s=0.15)
    assert h.flags(M.FLAG_CTRL, 0.0) is None and not h.waiting          # one of the two: nothing yet
    assert h.flags(CO, 0.1) is None and h.waiting
    assert not h.due(0.2, True) and h.due(0.25, True) and not h.due(0.3, True)   # once, after the delay
    assert h.flags(CO, 0.5) is None                                     # (the other modifier's event: still held)
    assert h.flags(M.FLAG_OPT, 1.0) == "stop" and h.flags(0, 1.1) is None        # one let go: the command ends
    # a shortcut is not a hold: the key comes before the delay is over
    h.flags(CO, 2.0)
    assert h.key() is None and not h.due(2.5, True)
    assert h.flags(0, 2.6) is None
    # ... or after it: the listening this hold started is given back
    h.flags(CO, 3.0)
    assert h.due(3.2, True) and h.key() == "cancel" and h.flags(0, 3.5) is None
    # nothing to listen with (no microphone in this run): the hold does nothing, its release stops nothing
    h.flags(CO, 4.0)
    assert not h.due(4.2, False) and not h.due(4.4, True) and h.flags(0, 4.5) is None
    # listening is already on (the shortcut left it on): the hold takes it over, the release ends the command
    h.flags(CO, 4.6)
    assert h.due(4.8, False, takeover=True) and h.took and h.flags(0, 4.9) == "stop" and not h.took
    # ... and a key while it has taken over gives the listening back as it was
    h.flags(CO, 4.91)
    assert h.due(4.95 + 0.15, False, takeover=True) and h.key() == "restore" and h.flags(0, 4.99 + 0.2) is None
    # a third modifier is not the hold
    assert h.flags(CO | M.FLAG_SHIFT, 5.0) is None and not h.waiting
    assert h.key() is None                                              # keys while nothing is held: nothing


class FakeFlags(FakeNSEvent):
    def __init__(self, flags, mark=0):
        super().__init__(M.EV_FLAGS_CHANGED, 0, flags)
        self.mark = mark

    def CGEvent(self):
        return {"mark": self.mark}


def _hold_shell(monkeypatch):
    eng, out = FakeEngine(), queue.Queue()
    eng.voice, eng.listens = object(), []

    def listen(on, flush=False, tail_s=0.0, held=False):
        if on and held:                                    # a hold starts on the first block of audio
            eng.cmds.append(E.command("listen", on=True))
        elif on:
            eng.unheld = getattr(eng, "unheld", 0) + 1     # the shortcut took the hold's listening over
        else:
            eng.listens.append((on, flush, tail_s))
        eng.tr.listening = on
    eng.listen = listen
    eng.primes = []
    eng.prime = lambda: eng.primes.append("open")
    eng.unprime = lambda: eng.primes.append("close")
    command = eng.command

    def cmd(c):
        command(c)
        if c.get("cmd") == "listen":
            eng.tr.listening = c["on"]
    eng.command = cmd
    sh = M.Shell(eng, out, type_shortcut="ctrl-opt-t", hold="ctrl-opt")
    sh.AppKit, sh.Quartz = FakeAppKit, FakeQuartz
    sh.views = {"hud": FakeView(), "ring": FakeView()}
    sh.queues = {"hud": M.PageQueue(), "ring": M.PageQueue()}
    sh.panel, sh.hud, sh.ring = FakePanel(sh), sh.views["hud"], FakeRing()
    sh.update_menu = lambda: None
    sh.set_tick = lambda fast: None
    now = [100.0]
    monkeypatch.setattr(M.time, "monotonic", lambda: now[0])
    return sh, eng, now


def test_shell_listens_while_control_option_is_held_and_ends_the_command_on_release(monkeypatch):
    sh, eng, now = _hold_shell(monkeypatch)
    CO = M.FLAG_CTRL | M.FLAG_OPT
    sh.on_flags(FakeFlags(M.FLAG_CTRL))
    sh.on_flags(FakeFlags(CO))
    assert eng.primes == ["open"]                          # the microphone opens at once (it takes a moment)
    sh.drain()
    assert eng.cmds == []                                  # not yet: it may be Control-Option-Space
    now[0] += 0.2
    sh.drain()
    assert eng.cmds == [E.command("listen", on=True)]      # held alone: listening
    sh.drain()
    assert len(eng.cmds) == 1
    now[0] += 2.0
    assert MO.MODS_HELD.is_set()                           # typing and clicks wait for the release
    sh.on_flags(FakeFlags(M.FLAG_CTRL))                    # Option let go
    assert eng.listens == [(False, True, M.HOLD_TAIL_S)]   # the command ends: last words through, then off
    assert not MO.MODS_HELD.is_set()
    sh.on_flags(FakeFlags(0))
    assert len(eng.listens) == 1 and eng.primes == ["open"]   # the hold took the open microphone over
    # a quick tap of the two keys: opened, and closed again
    sh.on_flags(FakeFlags(CO))
    now[0] += 0.05
    sh.on_flags(FakeFlags(0))
    assert eng.primes == ["open", "open", "close"] and len(eng.cmds) == 1
    now[0] += 1.0
    # fastcu's own events never count
    sh.on_flags(FakeFlags(CO, mark=SYNTHETIC_MARK))
    now[0] += 1.0
    sh.drain()
    assert len(eng.cmds) == 1


def test_a_shortcut_with_the_hold_keys_is_not_a_hold(monkeypatch):
    sh, eng, now = _hold_shell(monkeypatch)
    CO = M.FLAG_CTRL | M.FLAG_OPT
    # Control-Option-Space, pressed quickly: the toggle as before, and letting go stops nothing
    sh.on_flags(FakeFlags(CO))
    now[0] += 0.05
    sh.on_shortcut("hot key")
    assert eng.cmds == [E.command("listen", on=True)]
    assert eng.primes == ["open", "close"]                 # opened for a hold that was a shortcut: closed
    now[0] += 1.0
    sh.drain()
    sh.on_flags(FakeFlags(0))
    assert eng.listens == [] and eng.tr.listening
    # ... pressed again, slowly, to stop: the hold takes the listening over for a moment, the shortcut gives it
    # back and stops it as always; letting the keys go then ends nothing
    now[0] += 1.0
    sh.on_flags(FakeFlags(CO))
    now[0] += 0.3
    sh.drain()
    assert eng.cmds[-1] == E.command("listen", on=True) and len(eng.cmds) == 2 and sh.hold.took
    sh.on_shortcut("hot key")
    assert eng.stops == ["shortcut"] and eng.unheld == 1
    sh.on_flags(FakeFlags(0))
    assert eng.listens == []
    eng.tr.listening = False
    eng.cmds.pop()
    eng.unheld = 0
    # Control-Option-Space, pressed slowly: the hold had started listening; the shortcut keeps it on
    now[0] += 1.0
    sh.on_flags(FakeFlags(CO))
    now[0] += 0.3
    sh.drain()
    assert eng.cmds[-1] == E.command("listen", on=True) and len(eng.cmds) == 2
    sh.on_shortcut("hot key")
    sh.on_flags(FakeFlags(0))
    assert len(eng.cmds) == 2 and eng.listens == [] and eng.stops == ["shortcut"] and eng.tr.listening
    assert eng.unheld == 1                                 # ... as its own: a pause ends a command again
    eng.tr.listening = False
    # another app's Control-Option key while the hold listens: given back
    now[0] += 1.0
    sh.on_flags(FakeFlags(CO))
    now[0] += 0.3
    sh.drain()
    assert eng.tr.listening
    sh.on_key(FakeKey(123, "", CO, 0), local=False)
    assert eng.cmds[-1] == E.command("listen", on=False)
    sh.on_flags(FakeFlags(0))
    assert eng.listens == []
    # no hold keys asked for: no such thing
    assert M.Shell(FakeEngine(), queue.Queue()).hold is None


def test_a_hold_takes_over_listening_that_is_already_on(monkeypatch):
    """Owner's tries, 2026-12-15: lines said while holding Control-Option came out in pieces, cut at every
    pause, because listening had been left on (the shortcut) when the keys went down. The hold now takes the
    listening over: no pause ends the command, the release does, and listening goes off."""
    sh, eng, now = _hold_shell(monkeypatch)
    CO = M.FLAG_CTRL | M.FLAG_OPT
    eng.tr.listening = True                                # left on by Control-Option-Space
    sh.on_flags(FakeFlags(CO))
    now[0] += 0.3
    sh.drain()
    assert eng.cmds == [E.command("listen", on=True)] and sh.hold.took       # (the fake's mark of listen(held=True))
    assert eng.primes == []                                # the microphone is open already: nothing to prime
    sh.on_flags(FakeFlags(0))
    assert eng.listens == [(False, True, M.HOLD_TAIL_S)] and not eng.tr.listening
    # another app's Control-Option key while it has taken over: listening is as it was (on, a pause ends a command)
    eng.tr.listening = True
    now[0] += 1.0
    sh.on_flags(FakeFlags(CO))
    now[0] += 0.3
    sh.drain()
    sh.on_key(FakeKey(123, "", CO, 0), local=False)
    assert eng.unheld == 1 and eng.tr.listening
    sh.on_flags(FakeFlags(0))
    assert len(eng.listens) == 1


def test_posting_waits_while_the_hold_keys_are_down():
    """What is typed or clicked while Control and Option are physically down could arrive with them."""
    assert MO.wait_mods_released() == 0.0                  # not held: no wait at all
    t, slept = [0.0], []

    def sleep(s):
        slept.append(s)
        t[0] += s
        if t[0] >= 0.5:
            MO.MODS_HELD.clear()                           # the shell saw the release
    MO.MODS_HELD.set()
    assert 0.5 <= MO.wait_mods_released(clock=lambda: t[0], sleep=sleep) < 0.6

    class Q:                                               # the system says: nothing is held (a release not seen)
        @staticmethod
        def CGEventSourceFlagsState(which):
            assert which == 1
            return 1 << 17                                 # Shift alone is not the hold
    MO.MODS_HELD.set()
    t[0] = 0.0
    assert MO.wait_mods_released(Q, clock=lambda: t[0], sleep=lambda s: None) == 0.0 and not MO.MODS_HELD.is_set()
    MO.MODS_HELD.set()                                     # never let go: posted anyway after the limit
    t[0] = 0.0

    def tick(s):
        t[0] += s
    assert MO.wait_mods_released(clock=lambda: t[0], sleep=tick) >= MO.MODS_WAIT_S
    MO.MODS_HELD.clear()


def test_the_window_shadow_is_drawn_again_after_the_text_field_opens_or_closes():
    # "weird border" (owner, 2026-12-15): the text field changes the capsule's edge without a size change, so no
    # layout comes; the shell redraws the window shadow a moment after the page reports the focus change
    import inspect
    src = inspect.getsource(M.Shell)
    assert "self.shadow_due = time.monotonic() + SHADOW_AFTER_S" in src
    assert "_guard(self.panel.invalidateShadow)" in src and M.SHADOW_AFTER_S <= 0.25


def test_the_menu_bar_status_dot_and_the_dock_icon():
    """Owner, 12-18: no dot when not listening, a faint blue dot while listening, solid while acting; a Dock
    icon for the app (not the developer copy)."""
    assert M.status_dot("idle", False) is None and M.status_dot("stopped", False) is None
    assert M.status_dot("idle", True) == "faint" and M.status_dot("listening", True) == "faint"
    for st in ("thinking", "acting", "typing", "confirming", "handed_off"):
        assert M.status_dot(st, True) == "solid" and M.status_dot(st, False) == "solid"
    assert M.dock_icon({"OPENDIVE_APP": "1"}) and not M.dock_icon({})
    assert not M.dock_icon({"OPENDIVE_APP": "1", "FASTCU_DOCK": "0"}) and M.dock_icon({"FASTCU_DOCK": "1"})


def test_giving_the_keyboard_back_after_a_confirm_holds_screen_updates():
    """Owner 12-18 ("screen glitches a little when i confirm handoff"): the panel must be ordered out and in
    (a non-activating panel stays key while another app is active); screen updates are held around it."""
    sh, eng, out = _shell()
    sh.visible, sh.panel.key = True, True
    seq = []
    sh.give_back_activation = lambda: seq.append("activate") or True
    sh.AppKit.NSDisableScreenUpdates = staticmethod(lambda: seq.append("hold"))
    sh.AppKit.NSEnableScreenUpdates = staticmethod(lambda: seq.append("release"))
    try:
        sh.relinquish_key()
    finally:
        del sh.AppKit.NSDisableScreenUpdates, sh.AppKit.NSEnableScreenUpdates
    assert seq == ["activate", "hold", "release"] and sh.panel.calls == ["orderOut", "orderFront"]
    sh.panel.calls.clear()
    sh.reorder_unkey()                               # no longer key: nothing to do
    assert sh.panel.calls == []


def test_a_flag_set_on_the_gated_hands_reaches_the_hands_that_act():
    """Owner's Mac 12-18: goal mode set hands.goal_steps on the app's GatedHands wrapper, so Hands._route never
    saw it and every goal-only typing fallback was off in the app (the practice Mac has no wrapper)."""
    inner = H.Hands(FakeOps())
    gh = GatedHands(inner, StopGate())
    gh.goal_steps = True
    assert inner.goal_steps is True and gh.goal_steps is True
    gh.goal_steps = False
    assert inner.goal_steps is False


# ------------------------------------------------- the engine's calls on the main thread (issue #3)

class FakeHandler:
    """performSelectorOnMainThread: the job waits until the test (the main thread) runs it."""

    def __init__(self):
        self.jobs = queue.Queue()

    def performSelectorOnMainThread_withObject_waitUntilDone_(self, sel, job, wait):
        assert (sel, wait) == ("runJob:", False)
        self.jobs.put(job)


def _engine_call(sh, fn, **kw):
    """sh.on_main(fn) on a worker thread: (thread, its one result or exception)."""
    out = []

    def run():
        try:
            out.append(sh.on_main(fn, **kw))
        except Exception as e:
            out.append(e)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out


def test_on_main_runs_on_the_main_thread_and_gives_the_result_back():
    sh, eng, _ = _shell()
    sh.handler = FakeHandler()
    t, out = _engine_call(sh, threading.current_thread)
    sh.handler.jobs.get(timeout=5).run()
    t.join(5)
    assert out == [threading.main_thread()]
    t, out = _engine_call(sh, lambda: 1 / 0)
    sh.handler.jobs.get(timeout=5).run()
    t.join(5)
    assert isinstance(out[0], ZeroDivisionError)
    assert sh.on_main(lambda: 7) == 7 and sh.handler.jobs.empty()          # already there: no round trip


def test_a_call_the_main_thread_did_not_start_in_time_never_runs(monkeypatch):
    monkeypatch.setattr(M, "MAIN_WAIT_S", 0.1)
    sh, eng, _ = _shell()
    sh.handler, pressed = FakeHandler(), []
    t, out = _engine_call(sh, lambda: pressed.append(1))
    t.join(5)
    assert isinstance(out[0], MainThreadBusy)
    sh.handler.jobs.get(timeout=5).run()                                   # the main thread gets to it too late
    assert pressed == []
    monkeypatch.setattr(M, "MAIN_WAIT_S", 60)

    def slow():                                                            # started in time: waited for
        M.MAIN_WAIT_S = 0
        time.sleep(0.2)
        return "done"
    t, out = _engine_call(sh, slow)
    sh.handler.jobs.get(timeout=5).run()
    t.join(5)
    assert out == ["done"]


def test_a_press_that_waited_for_the_main_thread_does_not_run_after_a_stop():
    """Esc Esc reaches the main thread before the press the engine has just asked it for."""
    sh, eng, _ = _shell()
    sh.handler, eng.gate, pressed = FakeHandler(), StopGate(), []
    for acts, want in ((True, []), (False, [1])):                          # reading goes on
        t, out = _engine_call(sh, lambda: pressed.append(1), acts=acts)
        job = sh.handler.jobs.get(timeout=5)
        eng.gate.close("esc esc")
        job.run()
        t.join(5)
        assert pressed == want and isinstance(out[0], MainThreadBusy) == acts
        eng.gate.open()


def test_quitting_frees_an_engine_that_waits_for_the_main_thread(monkeypatch):
    monkeypatch.setattr(M, "MAIN_WAIT_S", 60)
    sh, eng, _ = _shell()
    sh.handler = FakeHandler()
    t, out = _engine_call(sh, lambda: None)                                # not started yet
    sh.handler.jobs.get(timeout=5)
    sh._down = True
    t.join(5)
    assert not t.is_alive() and isinstance(out[0], MainThreadBusy)
    sh._down = False
    joined = []

    def quit_():                                                           # "Quit OpenDive" pressed by the engine:
        sh._down = True                                                    # shutdown runs inside the call, and joins
        t.join(5)                                                          # the engine thread that waits for it
        joined.append(not t.is_alive())
    t, out = _engine_call(sh, quit_)
    sh.handler.jobs.get(timeout=5).run()
    assert joined == [True] and isinstance(out[0], MainThreadBusy)
    t, out = _engine_call(sh, lambda: None)                                # and nothing new is asked
    t.join(5)
    assert isinstance(out[0], MainThreadBusy) and sh.handler.jobs.empty()


def test_the_panel_takes_the_keyboard_between_two_focus_queries(monkeypatch):
    sh, eng, _ = _shell()
    asking, log = threading.Event(), []

    def engine():
        with sh.own_focus() as own:
            asking.set()
            sh.panel_key.wait(5)                                           # the panel wants the keyboard, and this
            time.sleep(0.15)                                               # thread is held up before it asks macOS
            log.append(("asked", own))
        with sh.own_focus() as own:
            log.append(("asked", own))
    t = threading.Thread(target=engine, daemon=True)
    t.start()
    assert asking.wait(5)
    sh.panel_takes_key()
    log.append("key")
    t.join(5)
    assert log[0] == ("asked", False) and sorted(map(str, log[1:])) == ["('asked', True)", "key"]
    monkeypatch.setattr(M, "QUERY_WAIT_S", 0.05)
    with sh.focus_query:                                                   # one that never ends does not stop the interface
        sh.panel_takes_key()
    assert sh.panel_key.is_set()


def test_the_shell_gives_the_engines_operations_its_main_thread():
    sh, eng, _ = _shell()
    sh.connect_ops()                                                       # an engine without operations: nothing to do
    reader = type("R", (), {"ax": type("Ax", (), {"AS": None, "on_main": None, "own_focus": None})()})()
    eng.ops = GatedOps(MacOps(reader), StopGate())
    sh.connect_ops()
    assert eng.ops.before_keys == sh.keys_leave_panel
    assert reader.ax.on_main == sh.on_main and reader.ax.own_focus == sh.own_focus
