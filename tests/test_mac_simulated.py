"""The macOS-only layer (ax.py, capture / doctor command lines) against a simulated Mac.

See tests/fake_macos.py: this checks our code against our understanding of pyobjc, not
against the real thing.
"""
import contextlib
import json
import os
import queue
import threading
import types

import pytest

from fastcu.schema import load_contexts, validate
from fastcu.mac import ax, bench, capture, doctor, tabs as tabs_mod
from fastcu.mac.walk import Limits
from fastcu.live.macos import MacOps

from fake_macos import World
from mac_fixtures import FOCUSED, TABS, WINDOW_TITLE, mi, top, el, safari_menubar, safari_window


def notes_menubar():
    return {"role": "AXMenuBar", "children": [
        top("Apple", [mi("About This Mac")]),
        top("Notes", [mi("Quit Notes", "Q")]),
        top("File", [mi("New Note", "N"), mi("New Folder", "N", 1)])]}


def notes_window():
    return el("AXWindow", [100, 100, 800, 600], title="Notes", children=[
        el("AXButton", [110, 110, 30, 30], description="New Note"),
        el("AXTextArea", [300, 150, 500, 400], description="Note Body", value="private diary text")])


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World()
    w.add_app("Terminal", "com.apple.Terminal", 400, notes_menubar(), notes_window())
    w.add_app("Safari", "com.apple.Safari", 501, safari_menubar(), safari_window(), FOCUSED, front=True)
    w.add_app("Dock", "com.apple.dock", 300, regular=False)
    w.install(monkeypatch)
    monkeypatch.setattr(tabs_mod, "fetch_all_tabs", lambda running, timeout=20.0, runner=None: (list(TABS), []))
    monkeypatch.setattr(tabs_mod, "fetch_tabs", lambda b, timeout=20.0, runner=None: ([t for t in TABS if t["browser"] == b], None))
    monkeypatch.setattr(tabs_mod, "OSASCRIPT", __import__("sys").executable)   # "exists" on this box
    monkeypatch.chdir(tmp_path)
    return w


def test_reader_front_running_and_trees(world):
    r = ax.MacReader()
    assert r.trusted()
    front = r.front()
    assert (front["name"], front["bundle_id"], front["pid"], front["via"]) == ("Safari", "com.apple.Safari", 501, "ax")
    assert [a["name"] for a in r.running_apps()] == ["Terminal", "Safari", "Dock"]
    assert [a["regular"] for a in r.running_apps()] == [True, True, False]
    tree, stats = r.menu_tree(501)
    menu_nodes = stats["nodes"]
    assert tree["role"] == "AXMenuBar" and stats["truncated"] is None and menu_nodes > 90
    file_menu = tree["children"][2]["children"][0]["children"]
    assert file_menu[1]["title"] == "New Private Window" and file_menu[1]["cmd_modifiers"] == 1
    info, stats = r.window(501)
    assert info["title"] == WINDOW_TITLE and info["tree"]["frame"] == [0, 25, 1440, 875]
    assert info["focused"]["placeholder"] == "Search mail"
    # one round trip per node thanks to the batch call (plus a handful of single calls)
    assert r.ax.calls <= menu_nodes + stats["nodes"] + 10
    assert stats["failed"] == 0 and r.ax.batch_failures == 0


def test_reader_without_batch_and_without_axframe(world, monkeypatch):
    world.batch_supported = False
    world.add_app("Notes", "com.apple.Notes", 600, notes_menubar(), notes_window(), frame_attr=False, front=True)
    r = ax.MacReader()
    info, stats = r.window(600, Limits(max_nodes=50))
    assert info["tree"]["frame"] == [100, 100, 800, 600]            # from AXPosition + AXSize
    assert r.ax.batch_failures >= 3                                 # gave up on the batch call
    assert [c["description"] for c in info["tree"]["children"]] == ["New Note", "Note Body"]
    r2 = ax.MacReader(batch=False)
    assert r2.menu_tree(600)[0]["children"][2]["title"] == "File"
    none, stats = r2.menu_tree(300)                                 # Dock has no menu bar here
    assert none is None and "no value" in stats["error"]
    info, stats = r2.window(300)
    assert info["tree"] is None and "no window" in stats["error"]


def test_capture_cli_writes_a_capture(world, capsys):
    code = capture.main(["--out", "captures"])
    out = capsys.readouterr()
    assert code == 0, out.err
    assert "front='Safari'" in out.out and "tab=4" in out.out and "1 capture(s) written" in out.out
    ctxs = load_contexts("captures/contexts.jsonl")
    (ctx,) = ctxs.values()
    assert validate([], ctxs) == [] and ctx.front_app == "Safari" and ctx.window_title == WINDOW_TITLE
    texts = {c.text for c in ctx.candidates}
    assert {"File > New Private Window", "Compose", "Reload this page", "Terminal", "Volume up"} <= texts
    by = {c.text: c for c in ctx.candidates}
    assert by["File > New Private Window"].detail == "cmd-shift-N" and by["Terminal"].kind == "app"
    side = json.load(open(f"captures/{ctx.id}.extra.json"))
    assert side["counts"]["menu"] > 40 and side["counts"]["element"] > 20 and side["front"]["via"] == "ax"
    assert side["candidates"][by["Compose"].id]["frame"] == [20, 170, 140, 50]
    assert side["candidates"][by["Compose"].id]["in_web"] is True
    assert side["stats"]["ax_calls"] > 100 and world.opened == [] and world.set_calls == []
    assert os.path.exists("captures/.gitignore")


def test_capture_cli_app_and_tour_activate_and_return(world, capsys, tmp_path):
    world.launchable["Notes"] = ("com.apple.Notes", 600, notes_menubar(), notes_window())
    (tmp_path / "apps.txt").write_text("Terminal\nNo Such App\nNotes\n")
    code = capture.main(["--out", "captures", "--tour", "apps.txt", "--settle", "0", "--no-tabs"])
    out = capsys.readouterr()
    assert code == 1                                               # one app of the tour failed
    assert "skipped 'No Such App'" in out.err and "2 capture(s) written" in out.out
    ctxs = load_contexts("captures/contexts.jsonl")
    assert [c.front_app for c in ctxs.values()] == ["Terminal", "Notes"]
    assert world.opened == ["Terminal", "No Such App", "Notes", "Safari"]   # ... and back to the start
    assert world.front_pid == 501
    code = capture.main(["--out", "captures", "--app", "notes", "--settle", "0", "--no-tabs"])
    assert code == 0 and len(load_contexts("captures/contexts.jsonl")) == 3
    world.opened.clear()
    code = capture.main(["--out", "captures", "--app", "Spotify", "--no-launch", "--no-tabs"])
    assert code == 1 and world.opened == [] and "not running" in capsys.readouterr().err


def test_capture_cli_stops_without_accessibility_permission(world, capsys):
    world.trusted = False
    code = capture.main(["--out", "captures"])
    err = capsys.readouterr().err
    assert code == 2 and "Accessibility permission is missing" in err and "Privacy & Security" in err
    assert not os.path.exists("captures")                          # no empty capture left behind


def test_capture_cli_stops_without_automation_permission(world, capsys, monkeypatch):
    denied = lambda running, timeout=20.0, runner=None: ([], [{"browser": "Safari", "kind": "automation_denied", "message": "(-1743)"}])
    monkeypatch.setattr(tabs_mod, "fetch_all_tabs", denied)
    code = capture.main(["--out", "captures"])
    err = capsys.readouterr().err
    assert code == 3 and "Automation" in err and "Safari" in err and not os.path.exists("captures")
    assert capture.main(["--out", "captures", "--no-tabs"]) == 0   # the documented way around it


def test_capture_cli_accessibility_switches(world, capsys):
    code = capture.main(["--out", "captures", "--ax-manual", "--ax-enhanced", "--ax-wait", "0", "--no-tabs"])
    assert code == 0
    assert world.set_calls == [(501, "AXManualAccessibility", True), (501, "AXEnhancedUserInterface", True),
                               (501, "AXManualAccessibility", False), (501, "AXEnhancedUserInterface", False)]


def test_activate_errors(world):
    r = ax.MacReader()
    with pytest.raises(ax.ActivationError, match="Unable to find"):
        r.activate("Nope", settle=0)
    world.open_does_nothing = True                                 # `open` succeeds, nothing comes forward
    with pytest.raises(ax.ActivationError, match="did not come to the front"):
        r.activate("Terminal", timeout=0.3, settle=0)
    assert world.apps[400].activated >= 1                          # the AppKit nudge was tried


def test_activate_skips_a_helper_that_shares_the_app_name(world):
    # Real macOS: Messages runs a background extension also named "Messages".
    world.add_app("Messages", "com.apple.messages.AssistantExtension", 610, regular=False,
                  path="/System/Applications/Messages.app/Contents/PlugIns/Messages Assistant Extension.appex")
    world.add_app("Messages", "com.apple.MobileSMS", 611, notes_menubar(), notes_window(),
                  path="/System/Applications/Messages.app")
    r = ax.MacReader()
    front = r.activate("Messages", launch=False, settle=0)
    assert front["pid"] == 611 and world.opened[-1] == "Messages"
    world.add_app("Helper", "com.example.helper", 620, regular=False)
    with pytest.raises(ax.ActivationError, match="not running"):
        r.activate("Helper", launch=False, settle=0)


def test_doctor_passes_on_the_simulated_mac(world, capsys):
    code = doctor.main([])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "All checks passed." in out and "Safari [com.apple.Safari]" in out
    assert "->  [0.0, 25.0, 1440.0, 875.0]" in out and "cmd-" in out
    assert WINDOW_TITLE not in out and "jane@example.com" not in out   # no private text printed
    world.trusted = False
    assert doctor.main([]) == 2


def test_doctor_reports_a_broken_batch_call(world, capsys):
    world.batch_supported = False
    assert doctor.main([]) == 1
    assert "use --no-batch" in capsys.readouterr().out


def test_bench_capture_parts_on_the_simulated_mac(world):
    res, labels = bench.bench_capture_parts(repeats=2)
    assert res["front_app"] == "Safari" and res["repeats"] == 2
    for part in ("apps_scan", "menu_walk", "element_walk", "tabs"):
        assert res["parts"][part]["n"] == 2 and "samples_ms" not in res["parts"][part]
    assert res["parts"]["menu_walk"]["candidates"] > 40 and res["live_capture_counts"]["menu"] > 40
    assert "Compose" in labels and WINDOW_TITLE not in json.dumps(res)   # labels stay in memory only
    world.trusted = False
    res, labels = bench.bench_capture_parts(repeats=1)
    assert "Accessibility" in res["error"] and labels == []


# ------------------------------------------------- OpenDive's own windows, read from the engine thread (issue #3)

class Main:
    """The interface's two threads: `engine(fn)` runs fn on a worker while this (the main) thread serves on_main."""

    def __init__(self):
        self.jobs, self.served = queue.Queue(), 0

    def on_main(self, fn, acts=False):
        if threading.current_thread() is threading.main_thread():
            return fn()
        answer = queue.Queue()
        self.jobs.put((fn, answer))
        return answer.get(timeout=5)

    def engine(self, fn):
        out = []
        t = threading.Thread(target=lambda: (out.append(fn()), self.jobs.put(None)), daemon=True)
        t.start()
        while (job := self.jobs.get(timeout=5)) is not None:
            self.served += 1
            job[1].put(job[0]())
        return out[0]


def own_window(main=True, visible=True):
    return types.SimpleNamespace(isVisible=lambda: visible, canBecomeMainWindow=lambda: main)


def test_calls_on_our_own_elements_run_on_the_main_thread(world):
    me = os.getpid()
    world.add_app("OpenDive", "com.opendive.app", me, notes_menubar(), notes_window())
    r, m = ax.MacReader(), Main()
    ops = MacOps(r)

    def everything(pid):
        info, stats = r.window(pid)
        win = ops.attrs(ops.app_element(pid), ["AXFocusedWindow"])["AXFocusedWindow"]
        return (r.menu_tree(pid)[1]["nodes"], stats["nodes"], info["title"], ops.action_names(win),
                ops.perform(win), ops.set_attr(win, "AXMinimized", False))

    want = everything(me)
    assert want[2:] == ("Notes", ["AXPress"], 0, 0) and world.off_main == []
    assert m.engine(lambda: everything(me)) == want
    assert {"AXMenuBar", "AXChildren", "action names", "AXPress", "set AXMinimized"} <= set(world.off_main)   # the crash
    world.off_main.clear()
    r.ax.on_main = m.on_main
    assert m.engine(lambda: everything(me)) == want and world.off_main == [] and m.served > 10
    m.served = 0
    assert m.engine(lambda: everything(400)) == want and m.served == 0          # another app: never on the main thread


def test_front_does_not_ask_macos_while_our_panel_has_the_keyboard(world):
    """Return in the text field: the panel still has the keyboard when the engine reads the screen."""
    me = os.getpid()
    world.add_app("OpenDive", "com.opendive.app", me, notes_menubar(), notes_window(), front=True)
    world.menubar_pid = 501
    r, m = ax.MacReader(), Main()
    r.ax.on_main, own = m.on_main, [True]
    r.ax.own_focus = lambda: contextlib.nullcontext(own[0])
    front = m.engine(r.front)
    assert (front["name"], front["via"]) == ("Safari", "menubar") and world.off_main == []
    world.menubar_pid, world.own_windows = me, [own_window(main=False), own_window()]       # Settings is in front
    front = m.engine(r.front)
    assert (front["pid"], front["via"]) == (me, "own") and world.off_main == []
    own[0], world.front_pid = False, 501
    assert m.engine(r.front)["via"] == "ax"


def test_a_busy_main_thread_answers_like_a_busy_app_and_nothing_is_pressed(world):
    me = os.getpid()
    world.add_app("OpenDive", "com.opendive.app", me, notes_menubar(), notes_window())
    r = ax.MacReader()
    ops, el = MacOps(r), world.app_elements[me]

    def busy(fn, acts=False):
        raise ax.MainThreadBusy("busy")
    r.ax.on_main = busy
    assert r.ax.attr_raw(el, "AXTitle") is None and r.ax.last_error == -25204
    assert r.ax.attrs(el, ["AXTitle", "AXRole"]) == {} and r.ax.batch_failures == 0
    assert ops.perform(el) == -25204 and ops.set_attr(el, "AXTitle", "x") == -25204
    with pytest.raises(ax.MainThreadBusy):                                      # not "it has no actions"
        ops.action_names(el)
    assert world.performed == [] and world.set_calls == [] and r._own_window_shown() is True
    assert r.window(501)[0]["title"] == WINDOW_TITLE
