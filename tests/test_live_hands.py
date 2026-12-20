"""fastcu.live.hands / screen / macos against the simulated Mac (tests/fake_macos.py): every candidate
kind, dry-run and execute paths, failures, the allow-list and the stale-screen check."""
import os

import pytest

from fastcu.live import hands as H
from fastcu.live.macos import MacOps, parse_combo
from fastcu.live.screen import Capturer
from fastcu.mac import ax, tabs as tabs_mod
from fastcu.mac import tree as T
from fastcu.schema import Candidate

from fake_macos import World
from mac_fixtures import el, mi, top


def finder_menubar():
    return {"role": "AXMenuBar", "children": [
        top("Apple", [mi("About This Mac")]),
        top("Finder", [mi("Empty Trash…", "\x7f", 1)]),
        top("File", [mi("New Folder", "N", 1), mi("Move to Trash", "\x7f"), mi("Get Info", "I", enabled=False)])]}


def finder_window():
    return el("AXWindow", [0, 25, 1200, 800], title="Downloads", children=[
        el("AXButton", [10, 40, 30, 30], description="Back"),
        el("AXButton", [50, 40, 30, 30], description="Share", actions=()),       # no AXPress: coordinates
        el("AXTextField", [900, 40, 200, 24], subrole="AXSearchField", placeholder="Search", actions=())])


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World()
    w.add_app("Finder", "com.apple.finder", 400, finder_menubar(), finder_window(), front=True,
              focused={"role": "AXTextField", "description": "Search", "value": ""})
    w.launchable["Spotify"] = ("com.spotify.client", 700, None, None)
    w.install(monkeypatch)
    apps = []
    for name, bid in (("Spotify", "com.spotify.client"), ("Notes", "com.apple.Notes")):
        d = tmp_path / f"{name}.app"
        d.mkdir()
        apps.append({"name": name, "path": str(d), "root": str(tmp_path), "bundle_id": bid})
    w.installed = apps
    monkeypatch.setattr(tabs_mod, "fetch_all_tabs", lambda running, timeout=20.0, runner=None: ([
        {"browser": "Safari", "window": 1, "index": 2, "title": "Docs", "url": "https://docs.python.org", "active": False}], []))
    return w


@pytest.fixture
def screen(world):
    reader = ax.MacReader()
    return Capturer(reader, tabs=True, app_scanner=lambda: world.installed).capture()


@pytest.fixture
def hands(world):
    return H.Hands(MacOps(ax.MacReader()))


def cand(screen, cid):
    c = screen.candidate(cid)
    assert c is not None, [x.id for x in screen.context.candidates]
    return c


def test_capture_keeps_what_is_needed_to_act(screen):
    ctx = screen.context
    kinds = {c.kind for c in ctx.candidates}
    assert {"app", "menu", "element", "system", "route", "tab"} <= kinds
    assert ctx.id.startswith("live") and ctx.source == "live+routes"
    assert screen.extras["menu:finder.file.new_folder"]["path"] == ["File", "New Folder"]
    assert screen.handle("menu:finder.file.new_folder") is not None
    assert screen.handle("el:back-1") is not None and screen.extras["el:back-1"]["frame"] == [10, 40, 30, 30]
    assert screen.extras["app:Spotify"]["bundle_id"] == "com.spotify.client"
    assert [c.id for c in ctx.candidates if c.kind == "route"][:3] == ["route:web.search", "route:web.open", "route:type"]
    assert screen.front["name"] == "Finder" and "capture_total" in screen.timings_ms


def test_capture_command_still_writes_no_handles(world, tmp_path):
    from fastcu.mac import capture
    r = ax.MacReader()
    cap = capture.capture_once(r, capture.Options(tabs=False), app_scanner=lambda: world.installed)
    assert all(T.HANDLE not in x for x in cap.sidecar["candidates"].values())


def test_dry_run_reports_and_does_nothing(world, screen, hands):
    for cid in ("menu:finder.file.new_folder", "el:back-1", "app:Spotify", "sys:volume_up", "route:web.search"):
        r = hands.execute(hands.plan(cand(screen, cid), screen, "search the web for cheap flights"), dry_run=True)
        assert r.status == H.DRY_RUN and r.what, (cid, r)
    assert world.performed == [] and world.ran == [] and world.opened == [] and world.events == []


def test_menu_press_and_refind_by_path(world, screen, hands):
    c = cand(screen, "menu:finder.file.new_folder")
    r = hands.execute(hands.plan(c, screen), dry_run=False)
    assert r.status == H.DONE and world.performed == [("New Folder", "AXPress")]
    screen.extras[c.id][T.HANDLE] = None                    # stale handle: found again by its path
    r = hands.execute(hands.plan(c, screen), dry_run=False)
    assert r.status == H.DONE and r.post_check == "found again by its path"
    screen.extras[c.id]["path"] = ["File", "Gone"]
    r = hands.execute(hands.plan(c, screen), dry_run=False)
    assert r.status == H.FAILED and "no longer there" in r.reason


def test_menu_disabled_item_fails_before_acting(world, screen, hands):
    c = Candidate("menu:finder.file.get_info", "menu", "File > Get Info")
    screen.extras[c.id] = {"path": ["File", "Get Info"], "enabled": False}
    r = hands.execute(hands.plan(c, screen), dry_run=True)
    assert r.status == H.FAILED and "disabled" in r.reason


def test_our_own_window_that_does_not_answer_is_not_clicked_instead(world, hands):
    """Settings is in front and the main thread is busy: the press fails, no click lands on what covers it."""
    world.add_app("OpenDive", "com.opendive.app", os.getpid(), finder_menubar(), finder_window(), front=True)
    screen = Capturer(ax.MacReader(), app_scanner=lambda: world.installed).capture()
    assert screen.front["name"] == "OpenDive"

    def busy(fn, acts=False):
        raise ax.MainThreadBusy("busy")
    hands.ops.ax.on_main = busy
    for cid in ("el:back-1", "menu:opendive.file.new_folder"):
        r = hands.execute(hands.plan(cand(screen, cid), screen), dry_run=False)
        assert r.status == H.FAILED, (cid, r)
    assert world.performed == [] and world.events == []


def test_element_press_focus_and_coordinate_fallback(world, screen, hands):
    r = hands.execute(hands.plan(cand(screen, "el:back-1"), screen), dry_run=False)
    assert r.status == H.DONE and r.fallback is None and world.performed == [("Back", "AXPress")]
    r = hands.execute(hands.plan(cand(screen, "el:share-1"), screen), dry_run=False)
    assert r.status == H.DONE and r.fallback == "coordinates"
    assert [e["pos"] for e in world.events if "mouse" in e] == [(65.0, 55.0), (65.0, 55.0)]
    r = hands.execute(hands.plan(cand(screen, "el:search-1"), screen), dry_run=False)
    assert r.status == H.DONE and "focused" in r.post_check
    assert world.set_calls[-1][1:] == ("AXFocused", True)


def test_element_without_handle_fails(screen, hands):
    c = cand(screen, "el:back-1")
    screen.extras[c.id].pop(T.HANDLE)
    r = hands.execute(hands.plan(c, screen), dry_run=False)
    assert r.status == H.FAILED and "handle" in r.reason


def test_app_opens_and_checks_the_front_app(world, screen, hands):
    r = hands.execute(hands.plan(cand(screen, "app:Spotify"), screen), dry_run=False)
    assert r.status == H.DONE and world.opened == ["Spotify"] and "Spotify" in r.post_check


def test_tab_switch_runs_jxa(world, screen, hands):
    c = next(x for x in screen.context.candidates if x.kind == "tab")
    r = hands.execute(hands.plan(c, screen), dry_run=False)
    assert r.status == H.DONE
    argv = world.ran[-1]
    assert argv[:3] == ["/usr/bin/osascript", "-l", "JavaScript"] and "w.currentTab = w.tabs[1]" in argv[-1]


def test_system_actions(world, screen, hands):
    r = hands.execute(hands.plan(cand(screen, "sys:volume_up"), screen), dry_run=False)
    assert r.status == H.DONE and "output volume" in world.ran[0][-1] and world.ran[1][-1] == "get volume settings"
    r = hands.execute(hands.plan(cand(screen, "sys:play_pause"), screen), dry_run=False)
    assert r.status == H.DONE and [e for e in world.events if "media" in e][0]["media"] == 16
    r = hands.execute(hands.plan(cand(screen, "sys:spotlight"), screen), dry_run=False)
    keys = [e for e in world.events if "key" in e]
    assert r.status == H.DONE and keys[0] == {"key": 49, "down": True, "flags": 1 << 20}
    r = hands.execute(hands.plan(cand(screen, "sys:screenshot"), screen), dry_run=False)
    assert r.status == H.DONE and world.ran[-1][:2] == ["/usr/sbin/screencapture", "-x"]
    world.tool_result["networksetup"] = (0, "Wi-Fi Power (en0): On\n", "")
    r = hands.execute(hands.plan(cand(screen, "sys:wifi"), screen), dry_run=False)
    assert r.status == H.DONE and world.ran[-1][-1] == "off"
    world.tool_result["osascript"] = (1, "", "execution error: not allowed (-1743)")
    r = hands.execute(hands.plan(cand(screen, "sys:dark_mode"), screen), dry_run=False)
    assert r.status == H.FAILED and "-1743" in r.reason


def test_unsupported_system_and_routes_say_so(screen, hands):
    for cid in ("sys:do_not_disturb", "sys:shut_down"):
        r = hands.execute(hands.plan(cand(screen, cid), screen), dry_run=False)
        assert r.status == H.UNSUPPORTED and r.reason
    r = hands.execute(hands.plan(Candidate("key:x", "key", "Press x"), screen), dry_run=False)
    assert r.status == H.UNSUPPORTED and "not supported yet" in r.reason


def test_routes_with_slots(world, screen, hands):
    r = hands.execute(hands.plan(cand(screen, "route:web.search"), screen, "search the web for cheap flights"), dry_run=False)
    assert r.status == H.DONE and world.ran[-1] == ["/usr/bin/open", "https://www.google.com/search?q=cheap+flights"]
    r = hands.execute(hands.plan(cand(screen, "route:web.open"), screen, "open my site dot com"), dry_run=False)
    assert world.ran[-1] == ["/usr/bin/open", "https://mysite.com"]
    r = hands.execute(hands.plan(cand(screen, "route:type"), screen, "type hello world"), dry_run=False)
    assert r.status == H.DONE and world.set_calls[-1][1:] == ("AXSelectedText", "hello world")
    p = hands.plan(cand(screen, "route:finder.go_to_folder"), screen, "go to folder nowhere at all")
    assert hands.execute(p, dry_run=True).status == H.FAILED
    c = Candidate("route:notes.new_note", "route", "New note with text", app="Notes", slots=["text"])
    r = hands.execute(hands.plan(c, screen, "new note saying buy milk"), dry_run=False)
    assert r.status == H.DONE and 'body:"<div>buy milk</div>"' in world.ran[-1][-1]


def test_terminal_typing_and_running_ask_first(screen, hands):
    run = Candidate("route:terminal.run", "route", "Run shell command", app="Terminal", slots=["command"], tier="final")
    assert hands.plan(run, screen, "run git pull").confirm_reason == "types into a terminal"
    screen.front["name"] = "Terminal"
    assert hands.plan(cand(screen, "route:type"), screen, "type ls").confirm_reason == "types into a terminal"


def test_allow_list_and_stale_screen(world, screen):
    h = H.Hands(MacOps(ax.MacReader()), allow_apps={"Finder"})
    assert h.execute(h.plan(cand(screen, "menu:finder.file.new_folder"), screen), dry_run=False).status == H.DONE
    r = h.execute(h.plan(cand(screen, "app:Spotify"), screen), dry_run=False)
    assert r.status == H.BLOCKED and world.opened == []
    assert h.execute(h.plan(cand(screen, "sys:volume_up"), screen), dry_run=True).status == H.BLOCKED
    assert not h.front_changed(screen)
    world.launchable["Notes"] = ("com.apple.Notes", 800, None, None)
    ax.MacReader().activate("Notes")
    assert h.front_changed(screen)


def test_spoken_url_and_combo_parsing(tmp_path):
    assert H.spoken_url("my site dot com") == "https://mysite.com"
    assert H.spoken_url("github") == "https://github.com"
    assert H.spoken_url("http://x.org/a") == "http://x.org/a"
    assert parse_combo("ctrl-cmd-space") == (49, (1 << 18) | (1 << 20))
    with pytest.raises(ValueError):
        parse_combo("hyper-x")
    (tmp_path / "Downloads").mkdir()
    (tmp_path / "Downloads" / "Tax Docs").mkdir()
    assert H.find_folder("tax docs", home=str(tmp_path)) == str(tmp_path / "Downloads" / "Tax Docs")
    assert H.find_folder("nothing", home=str(tmp_path)) is None
    assert H.find_folder("downloads folder", home=str(tmp_path)) == str(tmp_path / "Downloads")
    assert H.find_folder("the tax docs folder", home=str(tmp_path)) == str(tmp_path / "Downloads" / "Tax Docs")


def test_an_executor_exception_is_a_failed_result(screen, hands, monkeypatch):
    monkeypatch.setattr(hands.ops, "perform", lambda *a: (_ for _ in ()).throw(OSError("boom")))
    r = hands.execute(hands.plan(cand(screen, "menu:finder.file.new_folder"), screen), dry_run=False)
    assert r.status == H.FAILED and "boom" in r.reason


# ---------------------------------------------------------------- Spotify: play the top result of a search
@pytest.fixture(autouse=True)
def _no_front_wait(monkeypatch):
    monkeypatch.setattr(H, "SPOTIFY_FRONT_S", 0.0)       # the wait for Spotify to come forward has its own test


def spotify_window(field="miles davis", top=True, playing=False, card="Miles Davis", extra=()):
    results = [el("AXGroup", children=[el("AXHeading", title="Top result"), el("AXStaticText", value=card),
                                       el("AXStaticText", value="Artist"), el("AXButton", description="Play")])] \
        if top else []
    results = results + list(extra)
    return el("AXWindow", [0, 25, 1200, 800], title="Spotify Premium", children=[
        el("AXGroup", children=[el("AXTextField", value=field, description="What do you want to play?")]),
        el("AXGroup", children=[el("AXButton", description="Previous"),
                                el("AXButton", description="Pause" if playing else "Play"),
                                el("AXButton", description="Next")]),
        el("AXGroup", children=results + [el("AXButton", description="Play Kind Of Blue")])])


def add_spotify(world, monkeypatch, **kw):
    world.add_app("Spotify", "com.spotify.client", 700, None, spotify_window(**kw))
    monkeypatch.setattr(H, "SPOTIFY_WAIT_S", 0.3)
    monkeypatch.setattr(H, "SPOTIFY_PLAYING_WAIT_S", 0.2)
    monkeypatch.setattr(H, "SPOTIFY_POLL_S", 0.01)
    monkeypatch.setattr(H, "SPOTIFY_STABLE_S", 0.03)
    monkeypatch.setattr(H, "SPOTIFY_TREE_S", 0.1)
    player = world.app_elements[700].attrs["AXWindows"][0].attrs["AXChildren"][1].attrs["AXChildren"][1]

    class PlayerAttrs(dict):                     # once something was pressed, the player says Pause
        def __getitem__(self, k):
            v = dict.__getitem__(self, k)
            return "Pause" if k == "AXDescription" and world.performed else v
    player.attrs = PlayerAttrs(player.attrs)


def test_spotify_play_searches_presses_the_top_result_and_checks_it_plays(world, screen, hands, monkeypatch):
    add_spotify(world, monkeypatch)
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    p = hands.plan(c, screen, "play miles davis")
    assert p.what == "Spotify: play the top result for 'miles davis'" and p.target_app == "Spotify"
    assert hands.execute(p, dry_run=True).status == H.DRY_RUN and world.ran == [] and world.performed == []
    r = hands.execute(p, dry_run=False)
    assert r.status == H.DONE and r.post_check == "playing", r
    assert world.ran[-1] == ["/usr/bin/open", "spotify:search:miles%20davis"]
    assert (700, "AXManualAccessibility", True) in world.set_calls
    assert world.performed == [("Play", "AXPress")]               # the top result, not the player's button
    assert (700, "AXEnhancedUserInterface", True) in world.set_calls


def test_spotify_play_takes_the_search_as_spotify_shows_it_and_waits_for_the_tree(world, screen, hands, monkeypatch):
    add_spotify(world, monkeypatch, field="miles+davis")             # Spotify shows a search as miles+davis
    monkeypatch.setattr(H, "SPOTIFY_TREE_NODES", 10**6)              # "the tree is not built yet": more time
    monkeypatch.setattr(H, "SPOTIFY_TREE_S", 0.2)
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    r = hands.execute(hands.plan(c, screen, "play miles davis"), dry_run=False)
    assert r.status == H.DONE and world.performed == [("Play", "AXPress")], r


def test_spotify_play_fails_honestly_without_results_or_the_right_search(world, screen, hands, monkeypatch):
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    add_spotify(world, monkeypatch, top=False)
    r = hands.execute(hands.plan(c, screen, "play miles davis"), dry_run=False)
    assert r.status == H.FAILED and "no Play button for 'miles davis'" in r.reason and world.performed == []
    add_spotify(world, monkeypatch, field="tame impala")          # still showing another search: not pressed
    r = hands.execute(hands.plan(c, screen, "play miles davis"), dry_run=False)
    assert r.status == H.FAILED and world.performed == []
    world.tool_result["open"] = (1, "", "no handler for spotify:")
    r = hands.execute(hands.plan(c, screen, "play miles davis"), dry_run=False)
    assert r.status == H.FAILED and "no handler" in r.reason


def test_spotify_play_never_takes_a_play_button_of_a_page_that_is_not_this_search(world, screen, hands, monkeypatch):
    """Owner's Mac, 2026-12-15 23:32Z: "open spotify and play kind of blue" clicked the first Play of Spotify's
    Home page 1.5 s in, while the search was still loading (no field read yet, a Play with no text): a
    Ninajirachi track played. A page whose field does not read the query is never pressed, however long."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    for kw in ({"field": ""}, {"field": "miles davis", "card": ""}):
        add_spotify(world, monkeypatch, **kw)
        r = hands.execute(hands.plan(c, screen, "play miles davis"), dry_run=False)
        assert r.status == H.FAILED and world.performed == [], (kw, r)
    add_spotify(world, monkeypatch)                                    # ... nor a tree with no search field in it
    win = world.app_elements[700].attrs["AXWindows"][0]
    win.attrs["AXChildren"] = win.attrs["AXChildren"][1:]
    r = hands.execute(hands.plan(c, screen, "play miles davis"), dry_run=False)
    assert r.status == H.FAILED and world.performed == [], r


def test_spotify_play_takes_a_result_card_when_the_top_result_is_a_genre(world, screen, hands, monkeypatch):
    """Owner, 2026-12-15: "when I told it to play jazz, it was able to open spotify and search jazz. The first
    result was a genre and it couldnt figure out how to play that"."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    genre = [el("AXGroup", children=[el("AXHeading", title="Top result"), el("AXStaticText", value="Jazz"),
                                     el("AXStaticText", value="Genre")]),
             el("AXButton", description="Play So What by Miles Davis"),
             el("AXButton", description="Play Jazz Classics")]
    add_spotify(world, monkeypatch, field="jazz", top=False, extra=genre)
    monkeypatch.setattr(H, "SPOTIFY_CARD_S", 0.05)
    r = hands.execute(hands.plan(c, screen, "play jazz"), dry_run=False)
    assert r.status == H.DONE and "jazz classics" in r.post_check, r
    assert world.performed == [("Play Jazz Classics", "AXPress")]
    # no card belongs to the query: nothing is pressed (the cards may be the last search's)
    add_spotify(world, monkeypatch, field="bossa nova", top=False)
    r = hands.execute(hands.plan(c, screen, "play bossa nova"), dry_run=False)
    assert r.status == H.FAILED and len(world.performed) == 1


def _spotify_list(world, monkeypatch, starts, transport="Play"):
    """Spotify's list layout with a now-playing bar: the first row has a plain Play, later rows named ones.
    `starts`: the labels of the buttons whose press loads their result; any other press only resumes."""
    bar_text = el("AXStaticText", value="Blinding Lights")
    bar = el("AXGroup", description="Now playing bar", children=[
        bar_text, el("AXLink", title="The Weeknd"), el("AXStaticText", value="1:07"),
        el("AXGroup", description="Player controls", children=[
            el("AXButton", description="Previous"), el("AXButton", description=transport),
            el("AXButton", description="Next")])])
    rows = el("AXTable", description="Search results", children=[
        el("AXRow", children=[el("AXStaticText", value="Kind Of Blue"), el("AXStaticText", value="Album"),
                              el("AXStaticText", value="Miles Davis"), el("AXButton", description="Play")]),
        el("AXRow", children=[el("AXButton", description="Play Time Out")]),
        el("AXRow", children=[el("AXButton", description="Play Kind of Blue - Miles Davis")])])
    win = el("AXWindow", [0, 25, 1200, 800], title="Spotify Premium", children=[
        bar, el("AXGroup", children=[el("AXTextField", value="kind+of+blue", description="What do you want to play?")]),
        rows])
    world.add_app("Spotify", "com.spotify.client", 700, None, win)
    for k, v in (("SPOTIFY_WAIT_S", 0.3), ("SPOTIFY_PLAYING_WAIT_S", 0.08), ("SPOTIFY_POLL_S", 0.01),
                 ("SPOTIFY_STABLE_S", 0.03), ("SPOTIFY_TREE_S", 0.1)):
        monkeypatch.setattr(H, k, v)
    win = world.app_elements[700].attrs["AXWindows"][0]
    bar = win.attrs["AXChildren"][0]
    bar_text, player = bar.attrs["AXChildren"][0], bar.attrs["AXChildren"][3].attrs["AXChildren"][1]

    def plays():                                 # an odd number of presses on the player's own button pauses again
        n = len([1 for lab, _ in world.performed if lab in ("Play", "Pause") or lab.startswith("Play ")])
        own = len([1 for lab, _ in world.performed if lab == "Pause"])
        return (transport == "Pause" or n > 0) and own % 2 == 0

    class PlayerAttrs(dict):
        def __getitem__(self, k):
            return ("Pause" if plays() else "Play") if k == "AXDescription" else dict.__getitem__(self, k)

    class TitleAttrs(dict):
        def __getitem__(self, k):
            if k == "AXValue" and any(lab in starts for lab, _ in world.performed):
                return "So What"
            return dict.__getitem__(self, k)
    player.attrs, bar_text.attrs = PlayerAttrs(player.attrs), TitleAttrs(bar_text.attrs)
    return win


def test_spotify_play_checks_what_the_player_loaded_and_tries_the_next_result(world, screen, hands, monkeypatch):
    """Owner, 2026-12-15: "Playing in spotify didnt work i think it just played the currently selected song
    instead of what i told it to do". The first row's Play only resumed what was loaded."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    # the first row's Play starts the album: the player loads it
    _spotify_list(world, monkeypatch, starts=("Play",))
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.DONE and r.post_check == "playing" and world.performed == [("Play", "AXPress")], r
    # it only resumes the song that was loaded: the next result that belongs to the query is pressed
    world.performed.clear()
    _spotify_list(world, monkeypatch, starts=("Play Kind of Blue - Miles Davis",))
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.DONE and "kind of blue - miles davis" in r.post_check and "did not start" in r.post_check, r
    assert [lab for lab, _ in world.performed] == ["Play", "Play Kind of Blue - Miles Davis"]   # not "Time Out"
    # nothing starts it: it says so, and pauses again what it had resumed
    world.performed.clear()
    _spotify_list(world, monkeypatch, starts=())
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.FAILED and "did not start 'kind of blue'" in r.reason and "Blinding Lights" in r.reason, r
    # (the last press is the player's own button: the fake records its first label, "Play")
    assert "paused again" in r.reason
    assert [lab for lab, _ in world.performed] == ["Play", "Play Kind of Blue - Miles Davis", "Play"]
    # the window is on another Space: AXWindows is empty, the main window is read
    world.performed.clear()
    win = _spotify_list(world, monkeypatch, starts=("Play",))
    app = world.app_elements[700]
    app.attrs["AXWindows"], app.attrs["AXMainWindow"] = [], win
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.DONE and r.post_check == "playing", r


def test_spotify_play_clicks_the_result_itself_when_spotify_is_in_front(world, screen, hands, monkeypatch):
    """Owner, 2026-12-15: "it should click the actual song in the search results". With Spotify in front the
    pointer goes to the result and its Play control is clicked; behind another app nothing is clicked."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    win = _spotify_list(world, monkeypatch, starts=())
    monkeypatch.setattr(H, "SPOTIFY_HOVER_S", 0.0)
    rows = win.attrs["AXChildren"][2].attrs["AXChildren"]
    first, third = rows[0], rows[2]
    from fake_macos import AXValueRef

    def place(e, f):
        e.attrs["AXPosition"] = AXValueRef(f"x:{f[0]:.6f} y:{f[1]:.6f} type = kAXValueCGPointType")
        e.attrs["AXSize"] = AXValueRef(f"w:{f[2]:.6f} h:{f[3]:.6f} type = kAXValueCGSizeType")
    place(win, [0, 25, 1200, 800])
    place(first, [300, 200, 800, 56])
    place(first.attrs["AXChildren"][3], [310, 208, 40, 40])
    place(third, [300, 312, 800, 56])                       # its button has no frame: never clicked, only pressed
    title = win.attrs["AXChildren"][0].attrs["AXChildren"][0]
    player = win.attrs["AXChildren"][0].attrs["AXChildren"][3].attrs["AXChildren"][1]

    def downs():
        return [e["pos"] for e in world.events if e.get("mouse") == 1]

    class Title(dict):                                       # a click on the first result's Play loads the album
        def __getitem__(self, k):
            return "So What" if k == "AXValue" and (330.0, 228.0) in downs() else dict.__getitem__(self, k)

    class Player(dict):
        def __getitem__(self, k):
            return ("Pause" if downs() else "Play") if k == "AXDescription" else dict.__getitem__(self, k)
    title.attrs, player.attrs = Title(title.attrs), Player(player.attrs)
    # another app is in front: no click (it would land there); the accessibility press, which does not start it
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert downs() == [] and r.status == H.FAILED, r
    # Spotify is in front but its window is on another Space (no AXWindows): no click either
    world.performed.clear()
    world.front_pid = 700
    app = world.app_elements[700]
    app.attrs["AXWindows"], app.attrs["AXMainWindow"] = [], win
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert downs() == [] and r.status == H.FAILED, r
    app.attrs["AXWindows"] = [win]
    # Spotify in front: the pointer moves to the result, then one click on its Play control
    world.performed.clear()
    world.front_pid = 700
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.DONE and r.post_check == "playing (clicked the result)", r
    assert downs() == [(330.0, 228.0)] and world.performed == []
    assert [e["pos"] for e in world.events if e.get("mouse") == 5] == [(330.0, 228.0)]


def test_spotify_start_waits_for_spotify_to_come_forward_and_asks_for_it_once(world, screen, hands, monkeypatch):
    """Right after "open spotify and play ...", Spotify is still coming forward: the click waits for it."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    win = _spotify_list(world, monkeypatch, starts=())
    monkeypatch.setattr(H, "SPOTIFY_HOVER_S", 0.0)
    monkeypatch.setattr(H, "SPOTIFY_FRONT_S", 0.2)
    from fake_macos import AXValueRef
    first = win.attrs["AXChildren"][2].attrs["AXChildren"][0]
    for e, f in ((win, [0, 25, 1200, 800]), (first, [300, 200, 800, 56]),
                 (first.attrs["AXChildren"][3], [310, 208, 40, 40])):
        e.attrs["AXPosition"] = AXValueRef(f"x:{f[0]:.6f} y:{f[1]:.6f} type = kAXValueCGPointType")
        e.attrs["AXSize"] = AXValueRef(f"w:{f[2]:.6f} h:{f[3]:.6f} type = kAXValueCGSizeType")
    real = hands.ops.run

    def bring(cmd, *a, **k):                         # `open -b` brings it forward
        if cmd[1:] == ["-b", "com.spotify.client"]:
            world.front_pid = 700
        return real(cmd, *a, **k)
    monkeypatch.setattr(hands.ops, "run", bring)
    world.ran.clear()
    hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert world.ran.count(["/usr/bin/open", "-b", "com.spotify.client"]) == 1
    assert [e["pos"] for e in world.events if e.get("mouse") == 1][:1] == [(330.0, 228.0)]


def test_spotify_play_asks_for_a_collapsed_tree_again_and_searches_once_more(world, screen, hands, monkeypatch):
    """Owner's Mac, 2026-12-15: "If I say open spotify and play kind of blue it wont click it". Right after
    Spotify came forward its page tree was gone (17 nodes) and the page stayed on Home: no Play button, 7 s."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    win = _spotify_list(world, monkeypatch, starts=("Play",))
    for k, v in (("SPOTIFY_REASK_S", 0.02), ("SPOTIFY_RESEARCH_S", 0.05), ("SPOTIFY_TREE_NODES", 8)):
        monkeypatch.setattr(H, k, v)
    app, field = world.app_elements[700], win.attrs["AXChildren"][1].attrs["AXChildren"][0]
    bare = type(win)({"AXRole": "AXWindow", "AXTitle": "Spotify", "AXChildren": []}, 700)

    def asked_again():
        return (700, "AXEnhancedUserInterface", False) in world.set_calls

    class Windows(dict):                             # the page's tree is back only after it was asked for again
        def __getitem__(self, k):
            return [win if asked_again() else bare] if k == "AXWindows" else dict.__getitem__(self, k)

        def get(self, k, d=None):
            return self[k] if k in self else d

    class Field(dict):                               # ... and the page is on Home until the search is sent again
        def __getitem__(self, k):
            if k == "AXValue":
                n = len([r for r in world.ran if r[-1].startswith("spotify:search:")])
                return "kind+of+blue" if n >= 2 else ""
            return dict.__getitem__(self, k)
    app.attrs, field.attrs = Windows(app.attrs), Field(field.attrs)
    world.ran.clear()
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.DONE and r.post_check == "playing", r
    assert asked_again() and world.ran == [["/usr/bin/open", "spotify:search:kind%20of%20blue"]] * 2
    assert world.performed == [("Play", "AXPress")]


def test_spotify_play_takes_a_matching_result_when_the_top_one_is_something_else(world, screen, hands, monkeypatch):
    """Owner's Mac, 2026-12-15: "play jazz on spotify": the top result was a music video, nothing played."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    win = _spotify_list(world, monkeypatch, starts=("Play Kind of Blue - Miles Davis",))
    monkeypatch.setattr(H, "SPOTIFY_CARD_S", 0.02)
    first = win.attrs["AXChildren"][2].attrs["AXChildren"][0]
    first.attrs["AXChildren"][0].attrs["AXValue"] = "More Explicit"           # the first row: a music video
    first.attrs["AXChildren"][2].attrs["AXValue"] = "Music video"
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.DONE and "kind of blue - miles davis" in r.post_check, r
    assert world.performed == [("Play Kind of Blue - Miles Davis", "AXPress")]  # the video's Play is never pressed


def test_spotify_query_drops_only_a_spotify_tail():
    assert H.spotify_query("some jazz on on spotify") == "some jazz"
    assert H.spotify_query("jazz in spotify") == "jazz"
    for same in ("some jazz", "hold on", "some nights", "kind of blue", "spotify", "jazz on"):
        assert H.spotify_query(same) == same


def test_spotify_scan_tells_the_players_button_from_the_top_result(world, monkeypatch):
    add_spotify(world, monkeypatch, playing=True)
    ops = MacOps(ax.MacReader())
    s = H.spotify_scan(ops, ops.app_element(700))
    assert s["field"] == "miles davis" and s["transport"] == "pause" and s["top"] is not None
    assert s["top"].attrs["AXDescription"] == "Play"


def test_spotify_play_does_not_press_play_on_the_previous_searchs_results(world, screen, hands, monkeypatch):
    """Seen on the Mac: the field already showed the new search while the list below still showed the last
    one's results, and Play was pressed on them (the wrong album played)."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    add_spotify(world, monkeypatch, field="love supreme", card="Kind Of Blue")       # stale results, new field
    r = hands.execute(hands.plan(c, screen, "play love supreme"), dry_run=False)
    assert r.status == H.FAILED and world.performed == [], r
    assert "Kind Of Blue" in r.reason and "nothing played" in r.reason
    # the list re-renders a moment later: then the top result is pressed
    add_spotify(world, monkeypatch, field="love supreme", card="Kind Of Blue")
    card = world.app_elements[700].attrs["AXWindows"][0].attrs["AXChildren"][2].attrs["AXChildren"][0] \
        .attrs["AXChildren"][1]
    reads = []

    class CardAttrs(dict):
        def __getitem__(self, k):
            v = dict.__getitem__(self, k)
            if k == "AXValue":
                reads.append(1)
                return "A Love Supreme" if len(reads) > 3 else v
            return v
    card.attrs = CardAttrs(card.attrs)
    r = hands.execute(hands.plan(c, screen, "play love supreme"), dry_run=False)
    assert r.status == H.DONE and world.performed == [("Play", "AXPress")], r


def test_result_matches_needs_a_content_word():
    assert H.result_matches("a love supreme", "A Love Supreme Album • John Coltrane")
    assert not H.result_matches("love supreme", "Kind Of Blue Album • Miles Davis")
    assert H.result_matches("some music", "Anything at all")                       # no content words
    assert H.result_matches("miles davis", "Miles Davis Artist")


def test_a_spotify_result_button_belongs_to_its_row_not_to_the_cell_around_it():
    # Spotify's list layout (2026-12-15): Row > Group > Cell > Group > Button "Play <name>"; the cell is only
    # as big as the button, so the row is what a click must stay inside
    ups = (("g2", "AXGroup"), ("cell", "AXCell"), ("g1", "AXGroup"), ("row", "AXRow"), ("table", "AXTable"))
    assert H._row_of(ups) == "row"
    assert H._row_of((("g", "AXGroup"), ("cell", "AXCell"))) == "cell"
    assert H._row_of((("g", "AXGroup"),)) == "g"
    assert H._row_of(()) is None


# ---- Spotify by looking at its window (fastcu.live.see): a made-up seer, the picture as the Mac measured it
from fastcu.live import see as SEE                                   # noqa: E402
from test_live_see import search_look, L, WIN                        # noqa: E402


class FakeSeer:
    """look(pid) -> what `show(world)` says the window shows now."""
    def __init__(self, world, show):
        self.world, self.show, self.looks = world, show, 0

    def look(self, pid):
        self.looks += 1
        return self.show(self.world)


def _bare_spotify(world, monkeypatch, front=True):
    """Spotify with its page's tree gone (as right after it comes forward): only the window is there."""
    from fake_macos import AXValueRef
    world.add_app("Spotify", "com.spotify.client", 700, None, el("AXWindow", [143, 77, 1234, 843], title="Spotify"))
    win = world.app_elements[700].attrs["AXWindows"][0]
    win.attrs["AXPosition"] = AXValueRef("x:143.000000 y:77.000000 type = kAXValueCGPointType")
    win.attrs["AXSize"] = AXValueRef("w:1234.000000 h:843.000000 type = kAXValueCGSizeType")
    for k, v in (("SPOTIFY_WAIT_S", 0.3), ("SPOTIFY_PLAYING_WAIT_S", 0.1), ("SPOTIFY_POLL_S", 0.01),
                 ("SPOTIFY_STABLE_S", 0.03), ("SPOTIFY_TREE_S", 0.1), ("SPOTIFY_HOVER_S", 0.0),
                 ("SPOTIFY_REASK_S", 0.05), ("SPOTIFY_SEE_RESEARCH_S", 0.05), ("SPOTIFY_CARD_S", 0.02)):
        monkeypatch.setattr(H, k, v)
    if front:
        world.front_pid = 700
    return win


def _downs(world):
    return [e["pos"] for e in world.events if e.get("mouse") == 1]


def test_spotify_play_looks_at_the_screen_and_clicks_the_results_play(world, screen, hands, monkeypatch):
    """Owner, 2026-12-15: "It needs to be speedier than that cant wait 7 seconds, can we have it just look at
    the screen and click". The tree is gone; the window's picture shows the results: the first row's Play is
    clicked where it is (the list's right edge less 40 pt), and the player's own button then shows Pause."""
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    _bare_spotify(world, monkeypatch)

    def show(w):
        look = search_look()
        if _downs(w):                                        # after the click: it plays, the album is loaded
            look.player = "pause"
            look.lines = [l for l in look.lines if l.text not in ("London Song", "Ninajirachi")] + \
                [L("So What", 232, 857), L("Miles Davis", 232, 876)]
        else:
            look.player = "play"
        return look
    hands.see = FakeSeer(world, show)
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.DONE and r.post_check == "playing (clicked the result on the screen)", r
    assert _downs(world) == [(883.0, 257.0)] and world.performed == []
    assert [e["pos"] for e in world.events if e.get("mouse") == 5] == [(883.0, 257.0)]     # the pointer went there first


def test_spotify_screen_click_needs_spotify_in_front_and_this_search(world, screen, hands, monkeypatch):
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    _bare_spotify(world, monkeypatch, front=False)           # another app is in front: a click would land there
    hands.see = FakeSeer(world, lambda w: search_look())
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.FAILED and "could not click" in r.reason and _downs(world) == []
    # the window still shows the last search: nothing is clicked, and the search is sent once more
    world.front_pid = 700
    world.ran.clear()
    hands.see = FakeSeer(world, lambda w: search_look(field="Q tame+impala"))
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.FAILED and _downs(world) == []
    assert world.ran == [["/usr/bin/open", "spotify:search:kind%20of%20blue"]] * 2
    # the player does not take it up: said so
    hands.see = FakeSeer(world, lambda w: setattr(l := search_look(), "player", "play") or l)
    r = hands.execute(hands.plan(c, screen, "play kind of blue"), dry_run=False)
    assert r.status == H.FAILED and "did not take it up" in r.reason and len(_downs(world)) == 1


def test_spotify_screen_click_takes_the_first_matching_row_when_the_top_one_is_something_else(world, screen, hands, monkeypatch):
    c = Candidate("route:spotify.play", "route", "Play", app="Spotify", slots=["query"])
    _bare_spotify(world, monkeypatch)

    def show(w):
        look = search_look(field="Q time+out", top="More Explicit")
        look.player = "pause" if _downs(w) else "play"
        if _downs(w):
            look.lines.append(L("Time Out", 232, 840))
        return look
    hands.see = FakeSeer(world, show)
    r = hands.execute(hands.plan(c, screen, "play time out"), dry_run=False)
    assert r.status == H.DONE and "'Time Out' (the top result is something else)" in r.post_check, r
    (x, y), = _downs(world)                                  # the row's cover, left of its title: never the title
    assert abs(x - 284.5) < 1 and abs(y - 547.5) < 1.5


def test_play_on_a_spotify_tile_opens_its_page_and_clicks_the_pages_play(world, monkeypatch):
    """Owner, 2026-12-15: "theres this acquired podcast on the home screen, when I ask it to play it it
    correctly selects it once, but then doesnt hit the play button on the next screen"."""
    from fake_macos import AXValueRef
    home = el("AXWindow", [143, 77, 1234, 843], title="Spotify", children=[
        el("AXGroup", children=[el("AXTextField", value="", description="What do you want to play?")]),
        el("AXGroup", children=[el("AXLink", [300, 300, 200, 60], title="LEGO Episode • Acquired The LEGO Group")])])
    world.add_app("Spotify", "com.spotify.client", 700, None, home, front=True)
    win = world.app_elements[700].attrs["AXWindows"][0]
    win.attrs["AXPosition"] = AXValueRef("x:143.000000 y:77.000000 type = kAXValueCGPointType")
    win.attrs["AXSize"] = AXValueRef("w:1234.000000 h:843.000000 type = kAXValueCGSizeType")
    for k, v in (("SPOTIFY_PLAYING_WAIT_S", 0.1), ("SPOTIFY_POLL_S", 0.01), ("SPOTIFY_STABLE_S", 0.03),
                 ("SPOTIFY_HOVER_S", 0.0), ("SPOTIFY_PAGE_S", 0.4), ("SPOTIFY_REASK_S", 0.05)):
        monkeypatch.setattr(H, k, v)
    screen = Capturer(ax.MacReader(), tabs=False, app_scanner=lambda: world.installed).capture()
    link = next(c for c in screen.context.candidates if c.kind == "element" and "Acquired" in c.text)
    hands = H.Hands(MacOps(ax.MacReader()))

    def show(w):                                             # the episode's page: a big green Play; then it plays
        opened = any("Acquired" in lab for lab, _ in w.performed)
        disc = SEE.Disc(420, 430, 56, 56, glyph="pause" if _downs(w) else "play")
        look = SEE.Look(WIN, [L("LEGO", 232, 857)] if _downs(w) else [], [disc] if opened else [])
        look.player = "pause" if _downs(w) else "play"
        return look
    hands.see = FakeSeer(world, show)
    # "open" it: only the press, as before
    p = hands.plan(link, screen, "open the acquired episode")
    assert "then its page's Play" not in p.what
    # "play" it: the press, then the page's own Play
    p = hands.plan(link, screen, "play the acquired podcast")
    assert p.what.endswith("then its page's Play")
    r = hands.execute(p, dry_run=False)
    assert r.status == H.DONE and r.post_check == "opened its page and started it", r
    assert len(world.performed) == 1 and _downs(world) == [(420, 430)]
    # the page never shows a Play: said so, nothing clicked
    world.events.clear()
    hands.see = FakeSeer(world, lambda w: SEE.Look(WIN, [], []))
    r = hands.execute(hands.plan(link, screen, "and play the acquired podcast"), dry_run=False)
    assert r.status == H.FAILED and "showed no Play button" in r.reason and _downs(world) == []


def test_says_play():
    for yes in ("play the acquired podcast", "and play lego", "can you play that", "Listen to acquired", "okay play it"):
        assert H.says_play(yes), yes
    for no in ("open the acquired podcast", "display settings", "", "go to playlists", "playback"):
        assert not H.says_play(no), no


def test_scroll_and_window_actions_work_on_the_front_window(world, screen, hands):
    n = len(world.events)
    r = hands.execute(hands.plan(cand(screen, "sys:scroll_down"), screen, "scroll down"), dry_run=False)
    assert r.status == H.DONE and len(world.events) > n
    n = len(world.events)
    r = hands.execute(hands.plan(cand(screen, "sys:scroll_to_top"), screen, "scroll to the top"), dry_run=False)
    assert r.status == H.DONE and len(world.events) - n >= H.SCROLL_END[0]
    for cid, said in (("sys:minimize_window", "minimize this"), ("sys:hide_app", "hide finder"),
                      ("sys:hide_others", "hide everything else"), ("sys:full_screen", "full screen")):
        r = hands.execute(hands.plan(cand(screen, cid), screen, said), dry_run=False)
        assert r.status == H.DONE, (cid, r.reason)


def test_hide_names_a_running_app_that_is_not_in_front(world, screen, hands):
    c = cand(screen, "sys:hide_app")
    apps = [x for x in screen.context.candidates if x.kind == "app" and x.text == "Spotify"]
    screen.extras[apps[0].id] = {**screen.extras.get(apps[0].id, {}), "running": True}
    r = hands.execute(hands.plan(c, screen, "hide spotify"), dry_run=False)
    assert r.status == H.DONE and 'set visible of process "Spotify" to false' in world.ran[-1][-1]


def test_full_screen_brings_the_named_app_forward_first(world, screen, hands, monkeypatch):
    """Owner, 12-18: "make messages full screen" missed (Messages not the front app)."""
    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    c = cand(screen, "sys:full_screen")
    p = hands.plan(c, screen, "make spotify full screen")         # not running: opened, then full screen
    assert p.what.endswith(": Spotify")
    r = hands.execute(p, dry_run=False)
    assert r.status == H.DONE and r.post_check == "Spotify"


def test_plain_words_pin_their_system_action_into_the_shortlist():
    """Owner, 12-18: "make messages full screen" / "maximize my terminal" missed (not in the 2B's shortlist);
    "clear my desktop" hides every app."""
    from types import SimpleNamespace as NS
    from fastcu.live import brain as B
    ctx = NS(candidates=[NS(kind="system", id=f"sys:{s}") for s in
                         ("full_screen", "show_desktop", "minimize_window", "scroll_down", "scroll_up")]
             + [NS(kind="element", id="el:x-1")])
    assert B.pin_system(["el:x-1"], ctx, "make messages full screen") == ["el:x-1", "sys:full_screen"]
    assert "sys:full_screen" in B.pin_system([], ctx, "maximize my terminal")
    for said in ("can you clear my desktop", "show me the desktop", "hide everything", "clean up my desktop"):
        assert B.pin_system([], ctx, said) == ["sys:show_desktop"], said
    assert B.pin_system([], ctx, "scroll down") == ["sys:scroll_down", "sys:scroll_up"]
    assert B.pin_system(["el:x-1"], ctx, "open the desktop folder") == ["el:x-1"]
    assert H.SYSTEM["show_desktop"][0] == "osa" and "set visible" in H.SYSTEM["show_desktop"][1]


def test_a_search_names_its_site():
    """Owner, 12-18: "search X on google" / "google X" = Google, "search X on youtube" = YouTube's own search."""
    assert H.site_said("search lofi beats on youtube", "lofi beats") == ("youtube", "lofi beats")
    assert H.site_said("search lofi beats on youtube", "lofi beats on youtube") == ("youtube", "lofi beats")
    assert H.site_said("youtube dwarkesh podcast", "dwarkesh podcast") == ("youtube", "dwarkesh podcast")
    assert H.site_said("look up usb cables on amazon", "usb cables") == ("amazon", "usb cables")
    assert H.site_said("search for youtube downloader", "youtube downloader") == (None, "youtube downloader")
    assert H.site_said("search dwarkesh", "dwarkesh") == (None, "dwarkesh")
    assert H.web_said("search cats on google", "cats") and H.web_said("google cats", "cats")


def test_dark_mode_sets_what_was_asked_and_toggles_only_when_nothing_was():
    """Owner's Mac 12-18: "turn on dark mode" on a dark Mac turned it light (the action was a toggle)."""
    assert H.dark_target("turn on dark mode") is True and H.dark_target("turn dark mode on") is True
    assert H.dark_target("switch to dark mode") is True and H.dark_target("enable dark mode") is True
    assert H.dark_target("turn off dark mode") is False and H.dark_target("switch to light mode") is False
    assert H.dark_target("toggle dark mode") is None and H.dark_target("") is None


def test_a_new_note_keeps_its_lines():
    """Owner's Mac 12-18: a three-line note from the reasoning model became one paragraph (the body is HTML)."""
    assert H.notes_html("OpenDive test\nBriscola\nPiccola <Cucina>") == \
        "<div>OpenDive test</div><div>Briscola</div><div>Piccola &lt;Cucina&gt;</div>"
    assert H.notes_html("a\\nb") == "<div>a</div><div>b</div>" and H.notes_html("x\n\ny").count("<br>") == 1


def test_a_field_that_cannot_be_read_gets_keys_not_an_ax_insert(world, screen, hands, monkeypatch):
    """Owner's Mac 12-18: Gmail's Subject in Aside reported focus, took AXSelectedText without an error, and
    nothing landed (7 tries). A goal step whose field value cannot be read types keys instead."""
    typed, real = [], hands.ops.attr
    monkeypatch.setattr(hands.ops, "attr", lambda el, name: None if name == "AXValue" else real(el, name))
    monkeypatch.setattr(hands.ops, "type_text", lambda t: typed.append(t))
    hands.goal_steps = True
    n = len(world.set_calls)
    r = hands.execute(hands.plan(cand(screen, "route:type"), screen, "type hello"), dry_run=False)
    assert r.status == H.DONE and r.fallback == "keys" and typed == ["hello"] and len(world.set_calls) == n


def test_a_deep_web_field_counts_as_web():
    """Gmail's compose fields sit more than 30 levels under the web area (owner's Mac 12-18)."""
    class Ops:
        def attr(self, el, name):
            if name == "AXParent":
                return el + 1 if el < 60 else None
            if name == "AXRole":
                return "AXWebArea" if el == 60 else "AXGroup"
    assert H._in_web(Ops(), 0) and not H._in_web(Ops(), 61)


def _note_area(world, value, caret):
    f = world.app_elements[400].attrs["AXFocusedUIElement"]
    f.attrs.update({"AXRole": "AXTextArea", "AXValue": value, "AXSelectedTextRange": (caret, 0)})
    return f


def test_goal_typing_into_a_note_that_changes_the_text_is_not_typed_twice(world, screen, hands, monkeypatch):
    """Practice Mac 12-18: Notes took the AX insert but read back its own quotes, so keys typed the summary a
    second time (and again after select all). A value that changed took the insert."""
    f = _note_area(world, "", 0)
    typed, real = [], hands.ops.set_attr
    monkeypatch.setattr(hands.ops, "type_text", lambda t: typed.append(t))

    def set_attr(el, name, value):
        if name == "AXSelectedText":
            el.attrs["AXValue"] = el.attrs["AXValue"] + value.replace("'", "\u2019")
        return real(el, name, value)
    monkeypatch.setattr(hands.ops, "set_attr", set_attr)
    hands.goal_steps = True
    r = hands.execute(hands.plan(cand(screen, "route:type"), screen, "type it's tiny"), dry_run=False)
    assert r.status == H.DONE and typed == [] and f.attrs["AXValue"] == "it\u2019s tiny"
    assert r.post_check.startswith("text inserted")


def test_goal_text_added_to_the_end_of_a_note_starts_on_a_new_line(world, screen, hands):
    """Owner's Mac 12-18: an added line glued onto the last one ('...62/55Apple Fifth Avenue')."""
    _note_area(world, "Lisbon 62/55", 12)
    hands.goal_steps = True
    hands.execute(hands.plan(cand(screen, "route:type"), screen, "type Apple Fifth Avenue"), dry_run=False)
    assert world.set_calls[-1][1:] == ("AXSelectedText", "\napple fifth avenue")
    _note_area(world, "Lisbon 62/55\n", 13)
    hands.execute(hands.plan(cand(screen, "route:type"), screen, "type Apple Fifth Avenue"), dry_run=False)
    assert world.set_calls[-1][1:] == ("AXSelectedText", "apple fifth avenue")
    hands.goal_steps = False                              # one-step dictation: a space, as before
    _note_area(world, "Lisbon 62/55", 12)
    hands.execute(hands.plan(cand(screen, "route:type"), screen, "type Apple"), dry_run=False)
    assert world.set_calls[-1][1:] == ("AXSelectedText", " apple")


def test_goal_focus_into_a_note_puts_the_caret_at_the_end(world, hands, monkeypatch):
    """Owner's Mac 12-18: a click into a note left the caret at its start; the added text went in front."""
    keys = []
    monkeypatch.setattr(hands.ops, "key", lambda combo: keys.append(combo))
    area = type("E", (), {})()
    vals = {"AXRole": "AXTextArea", "AXValue": "Lisbon 62/55"}
    monkeypatch.setattr(hands.ops, "attr", lambda el, name: vals.get(name))
    monkeypatch.setattr(hands.ops, "selection", lambda el: (0, 0))
    hands.goal_steps = True
    assert "caret moved to the end" in hands._caret_to_end(area) and keys == ["cmd-down"]
    monkeypatch.setattr(hands.ops, "selection", lambda el: (0, 12))       # selected: a replace, leave it
    assert hands._caret_to_end(area) == "" and keys == ["cmd-down"]
    monkeypatch.setattr(hands.ops, "selection", lambda el: (12, 0))
    assert "at the end" in hands._caret_to_end(area) and keys == ["cmd-down"]
    vals["AXValue"] = ""
    assert hands._caret_to_end(area) == ""


def test_goal_keys_typing_presses_return_for_a_line_break():
    """Owner's Mac 12-18: a key event carrying a line break made Notes type the rest of the text twice."""
    class O:
        def __init__(self):
            self.out = []

        def key(self, combo):
            self.out.append(("key", combo))

        def type_text(self, t):
            self.out.append(("text", t))
    o = O()
    H._type_lines(o, "\nApple Fifth Avenue: 767 Fifth Avenue\nNY")
    assert o.out == [("key", "return"), ("text", "Apple Fifth Avenue: 767 Fifth Avenue"), ("key", "return"),
                     ("text", "NY")]


def test_goal_candidates_leave_out_opendive_itself():
    from fastcu.goal import prompt as GP
    assert not GP.runnable(Candidate("app:OpenDive", "app", "OpenDive"))
    assert not GP.runnable(Candidate("menu:opendive.settings", "menu", "OpenDive > Settings", app="OpenDive"))
    assert GP.runnable(Candidate("app:Notes", "app", "Notes"))
