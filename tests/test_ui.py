"""fastcu.ui: the event schema, the session observer (exact event sequences from the real session on the
simulated Mac, no behaviour change without it), the engine's commands, the recorded demo scripts (up to
date with what the session emits) and, when node + Playwright are installed, the HUD page in a headless
browser (tests/ui_dom_check.js)."""
import ast
import importlib.util
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time

import pytest

from fastcu.live import hands as H
from fastcu.live import trace as TR
from fastcu.live.macos import MacOps
from fastcu.live.screen import Capturer
from fastcu.live.session import Session
from fastcu.live.speech import END, STOP, WORD, LineSource, WordEvent
from fastcu.mac import ax
from fastcu.ui import events as E
from fastcu.ui import labels as L
from fastcu.ui.engine import Engine, ObservedBig, Translator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUD = os.path.join(ROOT, "fastcu", "ui", "hud")


def _recorder():
    spec = importlib.util.spec_from_file_location("ui_record_demo", os.path.join(ROOT, "scripts", "ui_record_demo.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["ui_record_demo"] = m       # dataclasses look the module up while the class is built
    spec.loader.exec_module(m)
    return m


R = _recorder()


# ---------------------------------------------------------------- the schema

def test_events_and_commands_validate():
    e = E.event("word", 1.234567, i=0, text="open", revised=False)
    assert e == {"v": 1, "type": "word", "t": 1.235, "i": 0, "text": "open", "revised": False}
    assert json.loads(json.dumps(e)) == e
    E.event("action", 0, id=1, candidate="app:Spotify", kind="app", tier="look", label="Open Spotify",
            past="Opened Spotify", would="Would open Spotify", app="Spotify", rect=None, words=[0, 1], trigger=1,
            own=True, end_signal=None, who="rule:app", mode="show")
    for bad in [{"v": 2, "type": "word", "t": 0, "i": 0, "text": "x", "revised": False},
                {"v": 1, "type": "nope", "t": 0},
                {"v": 1, "type": "word", "t": 0, "i": 0, "text": "x"},                      # missing field
                {"v": 1, "type": "word", "t": 0, "i": "0", "text": "x", "revised": False},   # wrong type
                {"v": 1, "type": "state", "t": 0, "state": "dancing", "prev": None},          # not an enum value
                {"v": 1, "type": "mode", "t": 0, "mode": "act", "pending": 1}]:               # 1 is not a bool
        with pytest.raises(ValueError):
            E.validate_event(bad)
    with pytest.raises(ValueError):
        E.event("action", 0, id=1, candidate="x", kind="element", tier=None, label="", past="", would="", app=None,
                rect=[1, 2, 3], words=[], trigger=None, own=False, end_signal=None, who=None, mode="show")
    assert E.command("confirm", id=3, answer="no") == {"v": 1, "cmd": "confirm", "id": 3, "answer": "no"}
    E.command("layout", width=460, height=52.5, surfaces=[[0, 0, 460, 52, 26]], visible=True)
    # HUD v2: the optional voice level (0..1), hello's optional voice flag
    assert E.event("level", 2.0, level=0.5)["level"] == 0.5
    E.event("hello", 0, mode="act", engine="fastcu", source="live", voice=False)
    for bad in [dict(level=1.5), dict(level=-0.1), dict(level="loud"), dict(level=True)]:
        with pytest.raises(ValueError):
            E.event("level", 0, **bad)
    with pytest.raises(ValueError):
        E.event("hello", 0, mode="act", engine="fastcu", source="live", voice="yes")
    with pytest.raises(ValueError):
        E.command("layout", width=460, height=52, visible="no")
    for bad in [{"v": 1, "cmd": "confirm", "id": 1, "answer": "maybe"}, {"v": 1, "cmd": "mode", "mode": "auto"},
                {"v": 1, "cmd": "launch"}, {"cmd": "stop"}]:
        with pytest.raises(ValueError):
            E.validate_command(bad)




def test_labels():
    assert L.labels("app", "app:Spotify", "Spotify") == ("Open Spotify", "Opened Spotify", "Would open Spotify")
    assert L.labels("menu", "m", "File > New Folder")[0] == "Choose File › New Folder"
    assert L.labels("element", "el", "Back", "button")[2] == "Would press Back"
    assert L.labels("system", "sys:play_pause", "Play or pause media")[1] == "Play or pause media"
    assert L.labels("system", "sys:volume_up", "Volume up")[2] == "Would do: Volume up"
    assert L.labels("route", "route:web.search", "Search the web", slots={"query": "cats"})[1] == \
        "Searched the web for “cats”"
    assert L.labels("route", "route:type", "Type text")[0] == "Type text"
    assert L.short_reason("unsupported", "no public API; a Shortcuts shortcut could do it") == "no public API"
    assert L.short_reason("failed", "front app is {'name': 'Finder'}") == "the app did not come to the front"
    assert L.confirm_reason("irreversible (final tier)") == "This cannot be undone."


# ---------------------------------------------------------------- the observer: exact sequences

def sig(e):
    t = e["type"]
    if t == "action":
        return (f"action:{e['id']}:{e['candidate']}:own={e['own']}:trigger={e['trigger']}:rect={e['rect'] is not None}:"
                f"{e['mode']}")
    if t == "typing":
        return f"typing:{e['phase']}:{e['text']!r}" + (f":removed={e['removed']}" if e["phase"] == "cancel" else "")
    if t == "result":
        return f"result:{e['action']}:{e['status']}"
    if t == "confirm":
        return f"confirm:{e['action']}:asked={e['asked']}:text={e['text']!r}"
    return {"command": lambda: f"command:{e['phase']}", "step": lambda: f"step:{e['app']}",
            "confirm_result": lambda: f"confirm_result:{e['answer']}",
            "handoff": lambda: f"handoff:{e['text']!r}:{e.get('route')}",
            "handoff_mode": lambda: f"handoff_mode:{e['mode']}:available={e['available']}",
            "agent": lambda: f"agent:{e['phase']}:{e['mode']}" + (f":{e['status']}" if e["phase"] == "end" else "")
            }.get(t, lambda: t)()


EXPECTED = {}
for _line in open(os.path.join(os.path.dirname(__file__), "ui_expected_sequences.txt")):
    if _line.strip():
        _name, _rest = _line.split(" ", 1)
        EXPECTED[_name] = ast.literal_eval(_rest)


@pytest.fixture(scope="module")
def recorded():
    return {sc.name: R.record(sc) for sc in R.SCENARIOS}


@pytest.mark.parametrize("name", [sc.name for sc in R.SCENARIOS])
def test_exact_event_sequence_of_each_scenario(recorded, name):
    evs = recorded[name]["events"]
    for e in evs:
        E.validate_event(e)
    got = [sig(e) for e in evs if e["type"] not in ("state", "word", "hello", "timing")]
    assert got == EXPECTED[name]
    ts = [e["t"] for e in evs]
    assert ts == sorted(ts)                                # in time order
    words = [e["text"] for e in evs if e["type"] == "word"]
    assert words == " ".join(recorded[name]["lines"]).split()   # every heard word once, carried words not again
    states = [e["state"] for e in evs if e["type"] == "state"]
    assert states[0] == "idle" and states[-1] == "idle" and set(states) <= set(E.STATES)


def test_scenario_semantics(recorded):
    ev = recorded["spotify"]["events"]
    act = next(e for e in ev if e["type"] == "action")
    i_and = next(k for k, e in enumerate(ev) if e["type"] == "word" and e["text"] == "and")
    i_done = next(k for k, e in enumerate(ev) if e["type"] == "result" and e["action"] == act["id"])
    assert act["label"] == "Open Spotify" and act["own"] and act["words"] == [0, 1] and i_done < i_and
    assert ev[i_done]["label"] == "Opened Spotify"          # done before "and" is heard: mid-sentence
    assert [e["app"] for e in ev if e["type"] == "step"] == ["Finder", "Spotify"]   # the desktop follows these
    timing = next(e for e in ev if e["type"] == "timing" and e["action"] == act["id"])
    assert timing["own"] and timing["word_to_action_ms"] is not None
    ty = [e for e in recorded["typing"]["events"] if e["type"] == "typing"]
    assert not ty[0]["enter"] and ty[-1]["phase"] == "commit" and "TextEdit" in ty[0]["target"]
    conf = [e for e in recorded["confirm"]["events"] if e["type"] == "confirm"]
    assert all(c["asked"] for c in conf) and conf[1]["text"] == "git push origin main"
    # never confirmed by anything but the (scripted) person: the yes comes ANSWER_S after the question
    cr = [e for e in recorded["confirm"]["events"] if e["type"] == "confirm_result"]
    assert [round(r["t"] - c["t"], 3) for c, r in zip(conf, cr)] == [R.ANSWER_S, R.ANSWER_S]
    # the ring lands on the drawing: the action's rectangle is the simulated Back button's frame
    back = R.DESK["Finder"]["elements"][0][2]
    ring = next(e for e in recorded["ring"]["events"] if e["type"] == "action")
    assert ring["rect"] == [float(x) for x in back] and ring["mode"] == "act"
    assert recorded["ring"]["screen"]["apps"]["Finder"]["elements"][0] == {"label": "Back", "frame": back}
    show = recorded["show-me"]["events"]
    assert all(e["mode"] == "show" for e in show if e["type"] == "action")
    assert next(e for e in show if e["type"] == "action")["rect"] == [float(x) for x in back]
    assert not [e for e in show if e["type"] == "confirm" and e["asked"]]
    assert {e["status"] for e in show if e["type"] == "result"} == {"dry_run"}
    fail = {e["status"]: (e["label"], e["why"]) for e in recorded["failure"]["events"] if e["type"] == "result"}
    assert fail["unsupported"] == ("Can’t turn Do Not Disturb on or off yet", "no public API")
    assert fail["failed"] == ("Couldn’t go to taxes folder", "no folder named 'taxes folder' in the home folder")
    # the online agent's click is inside the simulated Search field (the desktop focuses what is under it)
    sx, sy, sw, sh = R.DESK["Finder"]["elements"][2][2]
    click = next(e for e in recorded["handoff-act"]["events"] if e["type"] == "action")["rect"]
    assert sx <= click[0] + click[2] / 2 <= sx + sw and sy <= click[1] + click[3] / 2 <= sy + sh
    # the replay's level is made up in the page: no recorded script carries a level event
    assert not [e for sc in recorded.values() for e in sc["events"] if e["type"] == "level"]


def test_the_text_field_draws_no_page_shadow_in_the_mac_shell():
    """Owner, 2026-12-15 ("weird border"): with the text field open the page drew its own drop shadow inside the
    Mac panel, which cut it off at the window's edge: a grey frame around the capsule."""
    css = open(os.path.join(HUD, "hud.css"), encoding="utf-8").read()
    rule = re.search(r"""^\.fc-native \.fc-cap\[data-line="input"\]\.fc-surface \{([^}]*)\}""", css, re.M)
    assert rule and "var(--shadow)" not in rule.group(1) and "var(--accent-line)" in rule.group(1)
    native = [m for m in re.finditer(r"^(\.fc-native[^{,]*)\{([^}]*)\}", css, re.M) if "var(--shadow)" in m.group(2)]
    assert native and all(".fc-pageshadow" in m.group(1) for m in native)   # only where the shell leaves room


def test_the_preview_is_one_file_with_no_outside_resources():
    page = open(os.path.join(HUD, "preview.html"), encoding="utf-8").read()
    assert "<link" not in page and " src=" not in page                 # every stylesheet and script inlined
    assert not re.findall(r"""(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}/""", re.sub(r"http://www\.w3\.org/\S*", "", page))
    assert "Simulated desktop" in page and "simulated Finder" in page  # the page says what it is
    # v1's bubble is gone, not kept as an option
    for gone in ("fc-chip", "fc-typing", "fc-foot", "fc-mode", "fc-handoff", "fc-pill"):
        assert gone not in page, gone
    # the Mac pages carry no inline style (their CSP would drop it: the v1 pages lost their layout that way)
    for name in ("index.html", "ring.html"):
        html = open(os.path.join(HUD, name), encoding="utf-8").read()
        assert "style-src 'self'" in html and "<style" not in html and " style=" not in html


def test_demo_scripts_are_up_to_date():
    stale = [os.path.relpath(p, ROOT) for p, content in R.outputs().items()
             if not os.path.exists(p) or open(p, encoding="utf-8").read() != content]
    assert stale == [], "run: python scripts/ui_record_demo.py"


# ---------------------------------------------------------------- no observer: no change

from test_live_session import Model, NF, TRASH, world  # noqa: E402,F401


def _run(world, tmp_path, observer, lines, small, big, dry_run=True, ask=None, sub="a"):
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    out = []
    tr = TR.Trace(None)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    b = Model(big)
    pol = WhenbigPolicy(Model(small), b if observer is None else ObservedBig(b, observer), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=tr, out=out.append, ask=ask, dry_run=dry_run, settle_s=0, observer=observer)
    sess.run(LineSource(lines))
    ev = [{k: v for k, v in e.items() if k not in ("t", "word_to_action_ms", "word_to_typing_ms", "ms", "timings_ms")} for e in tr.events]
    # a capture id carries a process-wide counter and the wall-clock second it was taken
    ev = json.loads(re.sub(r"live\d+-(.*?)-\d{8}-\d{6}", r"liveN-\1-T", json.dumps(ev)))
    out = [re.sub(r"\d+ ms", "N ms", x) for x in out]           # wall-clock timings in the printed lines
    return out, ev, sess


def test_observer_changes_nothing(world, tmp_path):
    small = {"new folder": {NF: 9.0}, "empty the trash": {TRASH: 9.0}}
    big = {"new folder": {NF: 0.9, "@not_yet": 0.01}, "empty the trash": {TRASH: 0.9, "@not_yet": 0.5}}
    lines = ["open spotify and new folder", "empty the trash", "new stop"]
    seen = []
    a = _run(world, tmp_path, None, lines, small, big)
    b = _run(world, tmp_path, Translator(seen.append), lines, small, big)
    assert a[0] == b[0] and a[1] == b[1] and seen
    assert isinstance(b[2].trace, object) and b[2].trace.events is not None and a[2].observer is None
    # executing, a declined confirmation: the same, and the observer saw the question before the answer
    seen.clear()
    a = _run(world, tmp_path, None, ["empty the trash"], small, big, dry_run=False, ask=lambda q: False)
    b = _run(world, tmp_path, Translator(seen.append), ["empty the trash"], small, big, dry_run=False,
             ask=lambda q: False)
    assert a[0] == b[0] and a[1] == b[1]
    kinds = [e["type"] for e in seen]
    assert kinds.index("confirm") < kinds.index("confirm_result")


def test_a_broken_observer_reports_and_the_session_goes_on(world, tmp_path):
    seen = []
    tr = Translator(seen.append)
    tr._on_plan = lambda rec, s: 1 / 0
    out, _, sess = _run(world, tmp_path, tr, ["new folder"], {"new folder": {NF: 9.0}},
                        {"new folder": {NF: 0.9, "@not_yet": 0.01}})
    assert any("[dry_run]" in o for o in out)
    assert any(e["type"] == "error" and "ZeroDivisionError" in e["message"] for e in seen)


# ---------------------------------------------------------------- the engine: commands in

def _engine(world, small, big, dry_run=True):
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model(small), ObservedBig(Model(big), tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=dry_run, settle_s=0, observer=tr)
    eng = Engine(sess, tr)
    eng.start()
    return eng, seen


def _until(seen, pred, timeout=10.0):
    got, t = [], time.monotonic()
    while time.monotonic() - t < timeout:
        try:
            e = seen.get(timeout=0.1)
        except queue.Empty:
            continue
        got.append(e)
        if pred(e):
            return got
    raise AssertionError(f"timed out; got {[x['type'] for x in got]}")


def test_engine_typed_words_mode_switch_and_confirmation(world, tmp_path):
    small = {"empty the trash": {TRASH: 9.0}}
    big = {"empty the trash": {TRASH: 0.9, "@not_yet": 0.5}}
    eng, seen = _engine(world, small, big)
    eng.command(E.command("ready"))
    hello = _until(seen, lambda e: e["type"] == "hello")[-1]
    assert hello["mode"] == "show" and hello["voice"] is False            # this engine has no microphone
    eng.command(E.command("mode", mode="act"))                 # idle: applied at once
    m = _until(seen, lambda e: e["type"] == "mode")[-1]
    assert m["mode"] == "act" and not m["pending"]
    assert eng.session.dry_run is False
    for w in ("empty", "the", "trash"):
        eng.command(E.command("word", text=w))
    eng.command(E.command("end"))
    ask = _until(seen, lambda e: e["type"] == "confirm")[-1]
    assert ask["asked"] and world.performed == []
    time.sleep(0.3)
    assert world.performed == []                               # nothing confirms on its own
    eng.command(E.command("confirm", id=ask["id"] + 7, answer="yes"))   # a stale id is ignored
    time.sleep(0.2)
    assert world.performed == []
    eng.command(E.command("confirm", id=ask["id"], answer="no"))
    res = _until(seen, lambda e: e["type"] == "result")[-1]
    assert res["status"] == "declined" and world.performed == []
    _until(seen, lambda e: e["type"] == "command" and e["phase"] == "end")
    eng.command(E.command("stop"))
    _until(seen, lambda e: e["type"] == "state" and e["state"] == "stopped")
    eng.close()


def test_engine_mode_switch_waits_for_the_command_to_end(world):
    eng, seen = _engine(world, {}, {})
    eng.inbox.put(WordEvent(WORD, "hello"))
    _until(seen, lambda e: e["type"] == "word")
    eng.command(E.command("mode", mode="act"))                  # mid-command: pending
    m = _until(seen, lambda e: e["type"] == "mode")[-1]
    assert m["pending"] and eng.session.dry_run is True
    eng.command(E.command("end"))
    eng.command(E.command("word", text="next"))                 # the next command applies it first
    m = _until(seen, lambda e: e["type"] == "mode")[-1]
    assert not m["pending"] and m["mode"] == "act" and eng.session.dry_run is False
    eng.close()


class FakeVoice:
    """A voice source that reports a level per audio block and hears two words (fastcu.live.voice.VoiceSource's
    surface: events() and the optional on_level)."""

    def __init__(self):
        self.on_level = None
        self.go = threading.Event()

    def events(self):
        self.go.wait(5)
        for lv in (0.0, 0.4, 1.7):                              # one per block; out of range is clipped
            self.on_level(lv)
        yield WordEvent(WORD, "hello")
        yield WordEvent(END)


def test_engine_voice_level_events_only_while_listening(world):
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model({}), ObservedBig(Model({}), tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=True, settle_s=0, observer=tr)
    voice = FakeVoice()
    eng = Engine(sess, tr, voice=voice)
    assert voice.on_level == tr.level
    eng.start()
    tr.level(0.9)                                               # not listening: nothing is emitted
    eng.command(E.command("ready"))
    assert _until(seen, lambda e: e["type"] == "hello")[-1]["voice"] is True
    eng.command(E.command("listen", on=True))
    voice.go.set()
    got = _until(seen, lambda e: e["type"] == "word")
    assert [e["level"] for e in got if e["type"] == "level"] == [0.0, 0.4, 1.0]
    for e in got:
        E.validate_event(e)
    eng.close()


def test_engine_does_not_listen_while_the_screen_is_locked(world):
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model({}), ObservedBig(Model({}), tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=True, settle_s=0, observer=tr)
    off = ["the screen is locked"]
    eng = Engine(sess, tr, voice=FakeVoice(), screen_off=lambda: off[0])
    eng.listen(True)
    e = seen.get(timeout=1)
    assert (e["type"], e["where"], e["message"]) == ("error", "ui:screen", "Not listening: the screen is locked")
    assert not tr.listening and eng._voice_thread is None             # no microphone, no words, no actions
    off[0] = ""
    eng.listen(True)
    assert tr.listening and eng._voice_thread is not None
    eng.close()


def test_a_2b_left_quiet_is_warmed_up_again_when_listening_starts():
    from fastcu.ui.engine import ObservedBig

    class Big:
        def __init__(self):
            self.warm, self.calls = 0, 0

        def warm_up(self):
            self.warm += 1

        def score(self, *a):
            self.calls += 1
            return {}
    big = Big()
    ob = ObservedBig(big, Translator(lambda e: None))
    assert not ob.rewarm()                                    # just loaded (and warmed up): nothing
    ob.last_t -= 60
    assert ob.rewarm()
    for _ in range(100):
        if ob.rewarms:
            break
        time.sleep(0.01)
    assert big.warm == 1 and len(ob.rewarms) == 1 and not ob.rewarm()
    ob.score(None, "x")
    assert big.calls == 1 and not ob.rewarm()
    assert ob.keep_warm(0) is None                            # off
    done = []
    ob.last_t -= 100
    t = ob.keep_warm(0.05, stopped=lambda: len(ob.rewarms) >= 2 or done)
    t.join(2)
    assert not t.is_alive() and big.warm >= 2                 # quiet: warmed up again, and again


def test_the_microphone_is_open_only_while_listening(world):
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model({}), ObservedBig(Model({}), tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=True, settle_s=0, observer=tr)

    pause = threading.Event()                      # (the fake Mac's time.sleep returns at once)

    class Audio:                                   # a microphone: blocks until closed
        def __init__(self):
            self.closed, self.opened = False, 0

        def close(self):
            self.closed = True

    class Voice:
        def __init__(self):
            self.audio, self.open_now = Audio(), False

        def events(self):
            self.audio.opened += 1
            self.open_now = True
            try:
                while not self.audio.closed:
                    pause.wait(0.01)
                    yield from ()
            finally:
                self.open_now = False
            return
            yield
    v = Voice()
    eng = Engine(sess, tr, voice=v)

    def until(f):
        for _ in range(200):
            if f():
                return True
            pause.wait(0.01)
        return False
    eng.listen(True)
    assert until(lambda: v.open_now)
    eng.listen(False)
    assert until(lambda: not v.open_now) and until(lambda: not eng._voice_thread.is_alive())   # closed
    eng.listen(True)
    assert until(lambda: v.open_now) and v.audio.opened == 2                          # and opened again
    eng.listen(False)
    assert until(lambda: not v.open_now)
    eng.close()


def test_a_microphone_that_does_not_open_turns_listening_off_and_says_why(capsys):
    """Issue #5: the voice thread died without a word, and OpenDive went on showing that it listened."""
    from types import SimpleNamespace as NS
    from fastcu.live.voice import VoiceUnavailable
    got, broken = [], [VoiceUnavailable("No microphone")]

    class Voice:
        def __init__(self):
            self.audio, self.opened = NS(closed=False), 0
            self.audio.close = lambda: setattr(self.audio, "closed", True)

        def events(self):
            self.opened += 1
            if broken[0] is not None:
                raise broken[0]
            while not self.audio.closed:
                time.sleep(0.005)
            return iter(())
    sess = NS(dry_run=True, asynchronous=False, ask=None, policy=NS(big=None, context=None), hands=NS(ops=NS()))
    tr, v = Translator(got.append), Voice()
    eng = Engine(sess, tr, voice=v, gate=False)

    def until(cond, s=3.0):
        t = time.monotonic()
        while not cond() and time.monotonic() - t < s:
            time.sleep(0.005)
        return cond()
    errors = lambda: [e["message"] for e in got if e["type"] == "error"]           # noqa: E731
    ended = lambda: until(lambda: not eng._voice_thread.is_alive())                # noqa: E731

    eng.prime()                                             # the hold keys went down, perhaps for another shortcut
    assert ended() and v.opened == 1 and errors() == [] and not eng._voice_running
    eng.listen(True)
    assert ended() and v.opened == 2 and not tr.listening and tr.state == "idle"
    assert errors() == ["No microphone"] and capsys.readouterr().err == ""
    eng._utterance_open = True                              # lost in the middle of a command: dropped, not acted on
    broken[0] = OSError("device gone")
    eng.listen(True)
    assert ended() and errors()[1:] == ["Not listening: OSError: device gone"] and not tr.listening
    assert eng.inbox.get_nowait().kind == STOP and "device gone" in capsys.readouterr().err       # and in the log
    eng.command(E.command("word", text="mute"))             # typing a command does not need the microphone
    assert eng.inbox.get_nowait().text == "mute"
    broken[0] = None
    eng.listen(True)                                        # it works again: nothing is left over from the failures
    assert until(lambda: v.opened == 4) and tr.listening and len(errors()) == 2
    eng.listen(False)
    assert ended() and not eng._voice_running


def test_voice_source_reports_a_level_per_block():
    np = pytest.importorskip("numpy")
    from fastcu.live import voice as V
    assert V.level01(np.zeros(1280, np.float32)) == 0.0
    assert V.level01(np.full(1280, 0.5, np.float32)) == 1.0     # -6 dBFS: above the top of the meter
    mid = V.level01(np.full(1280, 0.0178, np.float32))          # -35 dBFS: the middle of [-55, -15]
    assert 0.49 < mid < 0.51

    class Audio:
        def chunks(self):
            yield np.zeros(1280, np.float32)
            yield np.full(1280, 0.0178, np.float32)

        def close(self):
            pass

    class Rec:
        def start(self):
            pass

        def feed(self, chunk):
            return []

        def finish(self):
            return []
    levels = []
    src = V.VoiceSource(Audio(), Rec())
    assert src.on_level is None and list(V.VoiceSource(Audio(), Rec()).events()) == []   # optional: off by default
    src.on_level = levels.append
    list(src.events())
    assert len(levels) == 2 and levels[0] == 0.0 and 0.49 < levels[1] < 0.51


def test_ui_starts_in_act_unless_told_otherwise():
    from fastcu.live import __main__ as cli
    ap = cli.build_parser()
    assert cli.ui_mode(ap.parse_args(["--ui"]), {"ui.mode": "act"}) == "act"            # the app acts by default
    assert cli.ui_mode(ap.parse_args(["--ui"]), {}) == "act"
    assert cli.ui_mode(ap.parse_args(["--ui"]), {"ui.mode": "show"}) == "act"           # no longer a setting: it always acts
    assert cli.ui_mode(ap.parse_args(["--ui", "--execute"]), {"ui.mode": "show"}) == "act"
    assert cli.ui_mode(ap.parse_args(["--ui", "--show-me"]), {"ui.mode": "act"}) == "show"
    assert cli.ui_mode(ap.parse_args(["--ui", "--show-me", "--execute"]), {"ui.mode": "act"}) == "show"   # the safer one
    # without --ui nothing changed: the REPL is a dry run unless --execute (ui.mode is not read there)
    src = open(cli.__file__).read()
    assert 'dry_run = (ui_mode(a, handoff.values) != "act") if a.ui else not a.execute' in src
    assert ap.parse_args([]).execute is False and ap.parse_args(["--ui"]).ui_type_shortcut is None
    # the shortcuts: the flags, else the settings (Settings > Shortcuts), with the settings' defaults
    from fastcu import settings as S
    d = S.load(None, env={"FASTCU_SETTINGS": "/nonexistent/s.toml"}).values
    assert cli.ui_keys(ap.parse_args(["--ui"]), d) == {"shortcut": "ctrl-opt-space", "type_shortcut": "ctrl-opt-t",
                                                       "hold": "ctrl-opt"}
    assert cli.ui_keys(ap.parse_args(["--ui", "--ui-hold", "none"]), {**d, "ui.type_shortcut": "none"}) == {
        "shortcut": "ctrl-opt-space", "type_shortcut": "", "hold": ""}
    assert cli.ui_keys(ap.parse_args(["--ui", "--ui-shortcut", "cmd-shift-l"]), d)["shortcut"] == "cmd-shift-l"


def test_import_fastcu_ui_on_linux_does_not_need_appkit():
    import fastcu.ui.mac as M
    assert M.parse_shortcut("ctrl-opt-space") == (49, (1 << 18) | (1 << 19))
    import inspect
    assert "type_shortcut" in inspect.signature(M.run).parameters      # python -m fastcu.live --ui passes it
    assert M.shortcut_label("ctrl-opt-space") == "⌃⌥Space"
    with pytest.raises(ValueError):
        M.parse_shortcut("space")
    from fastcu.live.macos import SYNTHETIC_MARK, mark

    class Q:
        kCGEventSourceUserData = 42
        fields = {}

        @classmethod
        def CGEventSetIntegerValueField(cls, ev, f, v):
            cls.fields[(id(ev), f)] = v
    ev = object()
    mark(Q, ev)
    assert Q.fields[(id(ev), 42)] == SYNTHETIC_MARK


# ---------------------------------------------------------------- the page in a headless browser (optional)

def _playwright():
    node = shutil.which("node")
    if node is None:
        return None
    r = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, cwd="/")
    return node if r.returncode == 0 else None


@pytest.mark.skipif(_playwright() is None, reason="node with the playwright package is not installed")
def test_hud_pages_in_a_headless_browser():
    r = subprocess.run([_playwright(), os.path.join(os.path.dirname(__file__), "ui_dom_check.js"), HUD],
                       capture_output=True, text=True, timeout=240, cwd="/")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL OK" in r.stdout


def test_a_flushing_stop_lets_the_last_words_through_before_listening_goes_off(world):
    """The hold keys let go (fastcu.ui.mac.HoldToTalk): the command ends there. The words the recogniser still
    held come through, then the end, then listening goes off; a plain listen(False) drops them."""
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model({}), ObservedBig(Model({}), tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=True, settle_s=0, observer=tr)
    pause = threading.Event()

    class Audio:
        closed = False

        def close(self):
            self.closed = True

    class Voice:                                   # holds its last word until the microphone closes
        def __init__(self):
            self.audio, self.said = Audio(), False

        def events(self):
            if not self.said:
                self.said = True
                yield WordEvent(WORD, "open")
            while not self.audio.closed:
                pause.wait(0.01)
            yield WordEvent(WORD, "notes")
            yield WordEvent(END)
    v = Voice()
    eng = Engine(sess, tr, voice=v)
    got = []
    put = eng.inbox.put
    eng.inbox.put = lambda e: (got.append(e), put(e))

    def until(f):
        for _ in range(300):
            if f():
                return True
            pause.wait(0.01)
        return False
    eng.listen(True)
    assert until(lambda: [e.text for e in got if e.kind == WORD] == ["open"])
    eng.listen(False, flush=True, tail_s=0.05)
    assert tr.listening and not v.audio.closed                         # the tail: still open
    assert until(lambda: not tr.listening)
    assert [(e.kind, e.text) for e in got] == [(WORD, "open"), (WORD, "notes"), (END, "")] or \
        [(e.kind, e.text or "") for e in got] == [(WORD, "open"), (WORD, "notes"), (END, "")]
    # pressed again inside the tail: listening simply goes on
    v.said, v.audio.closed = True, False
    got.clear()
    eng.listen(True)
    assert until(lambda: eng._voice_thread.is_alive())
    eng.listen(False, flush=True, tail_s=0.2)
    eng.listen(True)
    pause.wait(0.4)
    assert tr.listening and not v.audio.closed and got == []
    # a plain stop drops what was held
    eng.listen(False)
    assert until(lambda: not eng._voice_thread.is_alive())
    assert not tr.listening and [e for e in got if e.kind == WORD] == []
    eng.close()


def test_the_microphone_opens_when_the_hold_keys_go_down_and_nothing_is_heard_until_the_hold(world):
    """The microphone takes about 0.2 s to open: it opens while the hold waits to see whether a shortcut
    follows (prime), nothing it hears is passed on, and a shortcut closes it again (unprime) with nothing kept."""
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model({}), ObservedBig(Model({}), tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=True, settle_s=0, observer=tr)
    pause = threading.Event()

    class Audio:
        closed = True

        def close(self):
            self.closed = True

    class Listener:
        begun = 0

        def begin(self):
            self.begun += 1

    class Recordings:
        dropped = 0

        def drop(self):
            self.dropped += 1

    class Voice:
        def __init__(self):
            self.audio, self.listener, self.recordings, self.opened, self.said = Audio(), Listener(), Recordings(), 0, []

        def events(self):
            self.opened += 1
            k = 0
            while not self.audio.closed:
                if k < len(self.said):
                    yield WordEvent(WORD, self.said[k])
                    k += 1
                pause.wait(0.005)
            yield WordEvent(END)
    v = Voice()
    eng = Engine(sess, tr, voice=v)
    got = []
    put = eng.inbox.put
    eng.inbox.put = lambda e: (got.append(e), put(e))

    def until(f):
        for _ in range(400):
            if f():
                return True
            pause.wait(0.005)
        return False
    # the keys go down: the microphone opens, listening is still off, the listener was not told to start
    eng.prime()
    assert until(lambda: v.opened == 1) and not tr.listening and v.listener.begun == 0 and not v.audio.closed
    eng.prime()                                    # again: nothing more
    v.said.append("early")                         # heard before the hold began: dropped
    pause.wait(0.03)
    assert got == []
    # it is a hold: the same opening goes on, and what is heard from now on comes through
    eng.listen(True, held=True)
    assert tr.listening and v.listener.begun == 1 and v.opened == 1
    v.said.append("open")
    assert until(lambda: [e.text for e in got if e.kind == WORD] == ["open"])
    eng.unprime()                                  # too late to matter: the hold has it
    assert tr.listening and not v.audio.closed
    eng.listen(False, flush=True)
    assert until(lambda: not tr.listening) and until(lambda: not eng._voice_thread.is_alive())
    assert v.recordings.dropped == 0
    # the keys go down and a shortcut follows: the microphone closes again, nothing was heard or kept
    n = len(got)
    v.said = []
    eng.prime()
    assert until(lambda: v.opened == 2)
    v.said.append("noise")
    pause.wait(0.03)
    eng.unprime()
    assert v.audio.closed and v.recordings.dropped == 1 and not tr.listening
    assert until(lambda: not eng._voice_thread.is_alive()) and len(got) == n
    eng.close()


def test_a_hold_right_after_a_release_is_not_lost_and_a_hold_starts_on_the_first_block(world):
    """Owner, 2026-12-15: "if i let go of control option after im done speaking, sometimes it doesnt take the
    action". The microphone was still closing when the next hold began: the voice thread opens it again itself."""
    from fastcu.live.policy_whenbig import WhenbigPolicy, load_settings
    seen = queue.Queue()
    tr = Translator(seen.put)
    st = load_settings("balanced", "95", fast_path=True, pair="v2", live_text=True, text_start="hold")
    pol = WhenbigPolicy(Model({}), ObservedBig(Model({}), tr), st)
    sess = Session(pol, Capturer(ax.MacReader(), app_scanner=lambda: world.installed), H.Hands(MacOps(ax.MacReader())),
                   trace=TR.Trace(None), out=lambda s: None, dry_run=True, settle_s=0, observer=tr)
    pause = threading.Event()
    slow = threading.Event()                       # closing the microphone takes a while

    class Audio:
        closed = False

        def close(self):
            self.closed = True

    class Listener:
        begun = 0

        def begin(self):
            self.begun += 1

    class Voice:
        def __init__(self):
            self.audio, self.listener, self.opened = Audio(), Listener(), 0

        def events(self):
            self.opened += 1
            n = self.opened
            yield WordEvent(WORD, f"word{n}")
            while not self.audio.closed:
                pause.wait(0.005)
            slow.wait(0.3)                         # ... longer than the next hold waits
            yield WordEvent(END)
    v = Voice()
    eng = Engine(sess, tr, voice=v)
    got = []
    put = eng.inbox.put
    eng.inbox.put = lambda e: (got.append(e), put(e))

    def until(f):
        for _ in range(400):
            if f():
                return True
            pause.wait(0.005)
        return False
    eng.listen(True, held=True)
    assert v.listener.begun == 1
    assert until(lambda: len(got) == 1)
    eng.listen(False, flush=True)                  # let go ...
    eng.listen(True, held=True)                    # ... and held again at once: returns without waiting
    assert tr.listening and v.listener.begun == 2
    assert until(lambda: v.opened == 2) and until(lambda: [e.text for e in got if e.kind == WORD] == ["word1", "word2"])
    # the close of the first opening clears the listener's hold (Listener.close): the reopening sets it again,
    # or a pause would end the second command (owner's Mac, 2026-12-15: lines split at pauses inside a hold)
    assert v.listener.begun == 3
    assert tr.listening
    eng.listen(False, flush=True)
    assert until(lambda: not tr.listening) and until(lambda: not eng._voice_thread.is_alive())
    assert [e.kind for e in got].count(END) == 2   # each command got its end
    eng.close()
