"""OpenDive Settings: the state and commands (fastcu/ui/prefs.py), secrets (fastcu/keychain.py), the OpenAI
Responses adapter and ChatGPT sign-in (fastcu/agent/openai_responses.py, chatgpt_auth.py), Parakeet's words and
the model switch (fastcu/live/parakeet.py), and the pure parts of the Mac window (fastcu/ui/mac_settings.py).
All offline: every network call goes to a fake opener."""
import base64
import io
import json
import os
import time
import urllib.parse

import pytest

from fastcu import keychain as K
from fastcu import settings as ST
from fastcu.agent import chatgpt_auth as CA
from fastcu.agent import openai_responses as OR
from fastcu.live import parakeet as PK
from fastcu.ui import mac_settings as MS
from fastcu.ui import prefs as P

ANT = "sk-ant-api03-" + "a" * 40 + "WXYZ"
OAI = "sk-proj-" + "b" * 40 + "1234"


# ---------------------------------------------------------------- the secrets

def test_keys_come_from_the_environment_first_and_are_only_ever_shown_masked(tmp_path):
    st = K.MemoryStore()
    assert K.key(K.ANTHROPIC_KEY, {}, st) == (None, "")
    st.set(K.ANTHROPIC_KEY, ANT)
    assert K.key(K.ANTHROPIC_KEY, {}, st) == (ANT, "memory")
    assert K.key(K.ANTHROPIC_KEY, {"ANTHROPIC_API_KEY": "sk-ant-env"}, st) == ("sk-ant-env", "env")
    assert K.mask(ANT) == "sk-ant-…WXYZ" and K.mask(OAI) == "sk-proj-…1234" and K.mask("short") == "••••"
    assert K.looks_like(K.ANTHROPIC_KEY, OAI) == "Anthropic keys start with sk-ant-."
    assert K.looks_like(K.OPENAI_KEY, ANT).startswith("That is an Anthropic key")
    assert K.looks_like(K.OPENAI_KEY, "sk-has space" + "x" * 20) == "A key has no spaces in it."
    assert K.looks_like(K.OPENAI_KEY, OAI) == "" and K.looks_like(K.ANTHROPIC_KEY, ANT) == ""
    fs = K.FileStore(str(tmp_path / "secrets.json"))
    fs.set(K.OPENAI_KEY, OAI)
    assert K.FileStore(str(tmp_path / "secrets.json")).get(K.OPENAI_KEY) == OAI
    assert oct(os.stat(tmp_path / "secrets.json").st_mode & 0o777) == "0o600"
    fs.delete(K.OPENAI_KEY)
    assert fs.get(K.OPENAI_KEY) is None


def test_the_keychain_value_goes_on_stdin_never_on_the_command_line():
    calls = []

    def run(args, stdin=None):
        calls.append((args, stdin))
        if args[0] == "find-generic-password":
            return (K.NOT_FOUND, "") if len(calls) == 1 else (0, stored[0] + "\n")
        return 0, ""
    stored = []
    kc = K.KeychainStore(run=run)
    assert kc.get(K.ANTHROPIC_KEY) is None
    kc.set(K.ANTHROPIC_KEY, ANT)
    args, stdin = calls[-1]
    assert args == ["-i"] and ANT not in " ".join(args)
    enc = stdin.split(" -w ")[1].strip()
    assert enc.startswith("b64:") and base64.b64decode(enc[4:]).decode() == ANT
    assert kc.get(K.ANTHROPIC_KEY) == ANT                  # cached: no second read
    assert len(calls) == 2
    stored.append(enc)
    kc2 = K.KeychainStore(run=run)
    calls.clear()
    calls.append(None)                                      # not the first call: found
    assert kc2.get(K.ANTHROPIC_KEY) == ANT


# ---------------------------------------------------------------- the OpenAI Responses adapter

def _sse(events):
    out = []
    for e in events:
        out += [f"data: {json.dumps(e)}\n".encode(), b"\n"]
    return out


class _Resp(io.BytesIO):
    def __init__(self, data=b"", lines=None):
        super().__init__(data)
        self.lines = lines

    def __iter__(self):
        return iter(self.lines if self.lines is not None else super().__iter__())

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_plan_requests_follow_the_chatgpt_rules_and_api_key_requests_do_not():
    sent = []
    done = {"type": "response.completed", "response": {"status": "completed", "output": [
        {"type": "function_call", "name": "mac.click", "call_id": "c1", "arguments": json.dumps({"x": 10, "y": 20})}],
        "usage": {"input_tokens": 100, "output_tokens": 7, "input_tokens_details": {"cached_tokens": 40}}}}

    def opener(req, timeout=None):
        sent.append((req.full_url, dict(req.header_items()), json.loads(req.data)))
        return _Resp(lines=_sse([{"type": "response.created"}, done]))

    plan = OR.ResponsesClient(lambda: "tok-1", plan=True, opener=opener)
    msgs = [{"role": "user", "content": [{"type": "text", "text": "open the acquired podcast"}]}]
    r = plan.messages.create(model="gpt-6.1-sol", max_tokens=1000, system="You act on a Mac.", messages=msgs)
    url, headers, body = sent[-1]
    assert url.endswith("/v1/responses") and headers["Authorization"] == "Bearer tok-1"
    assert body["store"] is False and body["stream"] is True and "max_output_tokens" not in body
    assert body["instructions"].startswith("You act on a Mac.")
    assert not any(it.get("role") == "system" for it in body["input"])
    assert body["tools"][0]["type"] == "namespace" and body["tools"][0]["name"] == "mac"
    assert {t["name"] for t in body["tools"][0]["tools"]} >= {"click", "type", "done"}
    uses = [b for b in r["content"] if b["type"] == "tool_use"]
    assert r["stop_reason"] == "tool_use" and uses[0]["id"] == "c1"
    assert r["usage"] == {"input_tokens": 60, "output_tokens": 7, "cache_read_input_tokens": 40,
                          "cache_creation_input_tokens": 0}
    key = OR.ResponsesClient(lambda: OAI, opener=opener)
    key.messages.create(model="gpt-6.1-sol", max_tokens=1000, system="s", messages=msgs)
    body = sent[-1][2]
    assert body["max_output_tokens"] == 1000 and body["tools"][0]["type"] == "function"


def test_the_replay_answers_every_call_and_done_ends_the_turn():
    raw = [{"type": "reasoning", "id": "r1"},
           {"type": "function_call", "id": "f1", "status": "completed", "name": "click", "call_id": "c1",
            "arguments": "{}"},
           {"type": "function_call", "id": "f2", "name": "key", "call_id": "c2", "arguments": "{}"}]
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "responses_raw", "items": raw}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [
                {"type": "text", "text": "clicked"},
                {"type": "image", "source": {"media_type": "image/png", "data": "AAAA"}}]}]}]
    items = OR.to_responses(msgs)
    kinds = [it["type"] for it in items]
    assert kinds == ["message", "function_call", "function_call", "function_call_output", "function_call_output",
                     "message"]
    assert "id" not in items[1] and "status" not in items[1]           # replayed without ids (store: false)
    assert {it["call_id"] for it in items if it["type"] == "function_call_output"} == {"c1", "c2"}
    assert items[-1]["content"][0] == {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
    r = OR.from_responses({"status": "completed", "output": [
        {"type": "function_call", "name": "done", "call_id": "d", "arguments": json.dumps({"summary": "Played it."})}]})
    assert r["stop_reason"] == "end_turn" and r["content"][-1] == {"type": "text", "text": "Played it."}
    r = OR.from_responses({"status": "completed", "output": [{"type": "message", "content": [
        {"type": "refusal", "refusal": "no"}]}]})
    assert r["stop_reason"] == "refusal"
    assert OR.from_responses({"status": "incomplete", "output": []})["stop_reason"] == "max_tokens"


def test_a_stream_without_the_last_blank_line_and_errors_are_read():
    ev = {"type": "response.completed", "response": {"status": "completed", "output": []}}
    assert OR.read_events([f"data: {json.dumps(ev)}".encode()])["status"] == "completed"
    with pytest.raises(OR.ProviderError) as e:
        OR.read_events(_sse([{"type": "error", "status": 429, "code": "subscription_sharing_usage_limit_exceeded",
                              "message": "limit"}]))
    assert "limit for apps is used up" in OR.describe(e.value)
    assert OR.describe(OR.ProviderError(401, "bad")) == "the key or sign-in was refused (authentication failed)"


# ---------------------------------------------------------------- the ChatGPT sign-in

def _jwt(claims):
    enc = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"h.{enc}.s"


def test_sign_in_checks_the_answer_saves_the_session_and_refreshes_it():
    st = K.MemoryStore()
    posts, results = [], []
    tok = {"access_token": "at-1", "refresh_token": "rt-1", "expires_in": 3600,
           "scope": CA.SCOPES, "id_token": None}

    def opener(req, timeout=None):
        form = dict(urllib.parse.parse_qsl(req.data.decode()))
        posts.append((req.full_url, form))
        return _Resp(json.dumps(tok).encode())

    si = CA.SignIn(lambda ok, msg: results.append((ok, msg)), st=st, opener=opener)
    si.redirect = "http://127.0.0.1:1455/auth/callback"
    tok["id_token"] = _jwt({"email": "person@example.com", "nonce": si.nonce})
    url = CA.authorize_url(si.client_id, si.host_id, si.redirect, si.state, si.nonce, si.challenge)
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
    assert q["client_id"] == "dynamic_agent_client" and q["code_challenge_method"] == "S256"
    assert q["redirect_uri"].startswith("http://127.0.0.1:") and "chatgpt.tokens.use.direct" in q["scope"]
    assert q["ext_agent_host_id"] == si.host_id and q["agent_name_hint"] == "OpenDive"
    assert si.callback({"state": "wrong", "code": "x"})[0] is False            # another attempt's answer
    assert results[-1][1] == "The sign-in answer did not match this attempt."
    si2 = CA.SignIn(lambda ok, msg: results.append((ok, msg)), st=st, opener=opener)
    si2.redirect = si.redirect
    tok["id_token"] = _jwt({"email": "person@example.com", "nonce": si2.nonce})
    ok, msg = si2.callback({"state": si2.state, "code": "code-1", "client_id": "oaiapp_123"})
    assert ok and msg == "Signed in as person@example.com."
    assert posts[-1][1]["client_id"] == "oaiapp_123" and posts[-1][1]["code_verifier"] == si2.verifier
    assert CA.status(st) == {"signed_in": True, "email": "person@example.com", "plan": True}
    assert "rt-1" not in json.dumps(CA.status(st))
    assert CA.access_token(st) == "at-1"                                       # still fresh: no request
    n = len(posts)
    tok.update(access_token="at-2")
    assert CA.access_token(st, opener=opener, now=time.time() + 3600) == "at-2"
    assert posts[n][1]["grant_type"] == "refresh_token" and posts[n][1]["client_id"] == "oaiapp_123"
    tok["scope"] = "openid profile email offline_access"                       # no plan usage for this account
    si3 = CA.SignIn(lambda ok, msg: None, st=st, opener=opener)
    si3.redirect = si.redirect
    tok["id_token"] = _jwt({"nonce": si3.nonce})
    ok, msg = si3.callback({"state": si3.state, "code": "c"})
    assert not ok and "Plus or Pro" in msg


# ---------------------------------------------------------------- Parakeet and the switch

class _Tok:
    def __init__(self, text, confidence=1.0):
        self.text, self.confidence = text, confidence


def test_parakeet_tokens_become_words_and_draft_words_wait():
    toks = [_Tok(" play"), _Tok(" ac", 0.95), _Tok("quired", 0.8), _Tok(" on", 0.99)]
    assert PK.tokens_to_words(toks, draft_from=4) == [("play", 1.0), ("acquired", 0.8), ("on", 0.99)]
    assert PK.tokens_to_words(toks, draft_from=3)[-1] == ("on", PK.DRAFT_CONF)


class _Rec:
    def __init__(self, name):
        self.name, self.started, self.names = name, 0, None

    def start(self):
        self.started += 1

    def feed(self, chunk):
        return [self.name]

    def finish(self):
        return []

    def set_names(self, names):
        self.names = names
        return len(names)

    def warm_up(self):
        return 1.0


def test_the_speech_model_switches_only_between_utterances():
    eb, pk = _Rec("earlybird"), _Rec("parakeet")
    sw = PK.SwitchRecognizer(eb, "earlybird")
    sw.start()
    sw.switch(pk, "parakeet")
    assert sw.feed(None) == ["earlybird"]          # the utterance under way keeps its model
    sw.start()
    assert sw.feed(None) == ["parakeet"] and sw.name == "parakeet"
    sw.set_names(["Tuhaas"])
    assert eb.names == pk.names == ["Tuhaas"]
    ctl = P.SpeechControl(sw, lambda name, values: _Rec(name))
    ctl.select("earlybird", {}, run_async=lambda fn: fn())        # loaded already: no factory call
    assert ctl.current() == "earlybird" and ctl.loading is None
    bad = P.SpeechControl(PK.SwitchRecognizer(eb, "earlybird"), lambda n, v: (_ for _ in ()).throw(RuntimeError("no mlx")))
    bad.select("parakeet", {}, run_async=lambda fn: fn())
    assert bad.error == "no mlx" and bad.current() == "earlybird"


# ---------------------------------------------------------------- the window's state and commands

class _Shell:
    def __init__(self):
        self.opened, self.rebinds, self.paused = [], [], []

    def permissions(self):
        return {"microphone": True, "accessibility": False, "screen": None}

    def open_url(self, url, reveal=False):
        self.opened.append((url, reveal))

    def rebind(self, key, value):
        self.rebinds.append((key, value))
        return ""

    def pause_shortcuts(self, on):
        self.paused.append(on)


class _Handoff:
    def __init__(self):
        self.values = None

    def reconfigure(self, values):
        self.values = dict(values)
        return {"mode": values["handoff.mode"], "available": False, "label": "x", "why": "test"}

    def status(self):
        return {"mode": "local"}


class _TR:
    def __init__(self):
        self.handoff = None

    def set_handoff(self, st, quiet=False):
        self.handoff = st


class _Engine:
    def __init__(self):
        self.tr, self.commands = _TR(), []

    def command(self, c):
        self.commands.append(c)


@pytest.fixture
def prefs(tmp_path):
    st = K.MemoryStore()
    pushed = []
    p = P.Prefs(push=pushed.append, path=str(tmp_path / "settings.toml"),
                env={"FASTCU_MEMORY": str(tmp_path / "memory.toml")}, handoff=_Handoff(), engine=_Engine(),
                shell=_Shell(), store=st, run_async=lambda fn: fn(), info={"version": "test"})
    p.pushed = pushed
    return p


def test_the_state_never_holds_a_secret_and_a_saved_key_applies_at_once(prefs, monkeypatch):
    monkeypatch.setattr(P, "test_connection", lambda provider, v, env, st: (True, "Connected.", ["claude-new-1"]))
    s = prefs.state()
    assert s["pane"] == "models" and set(P.PANES) >= {s["pane"]}
    assert s["permissions"] == {"microphone": True, "accessibility": False, "screen": None}
    assert s["speech"]["current"] == "earlybird" and s["speech"]["voice"] is False
    prefs.command({"cmd": "provider", "provider": "anthropic"})
    prefs.command({"cmd": "save_key", "provider": "anthropic", "value": "  " + ANT + "  "})
    s = prefs.pushed[-1]
    assert ANT not in json.dumps(s)
    assert s["handoff"]["keys"][K.ANTHROPIC_KEY] == {"saved": True, "masked": "sk-ant-…WXYZ", "where": "memory"}
    assert s["handoff"]["connected"]["anthropic"] and s["handoff"]["tests"]["anthropic"]["ok"]
    assert "claude-new-1" in [m["id"] for m in s["handoff"]["models"]["anthropic"]]
    assert prefs.handoff.values["handoff.provider"] == "anthropic"
    assert prefs.engine.tr.handoff["why"] == "test"
    assert "sk-ant" not in open(prefs.path).read()                   # never in the settings file
    prefs.command({"cmd": "save_key", "provider": "openai", "value": ANT})
    assert prefs.pushed[-1]["flash"]["kind"] == "error" and "Anthropic key" in prefs.pushed[-1]["flash"]["text"]
    prefs.command({"cmd": "remove_key", "provider": "anthropic"})
    assert not prefs.pushed[-1]["handoff"]["keys"][K.ANTHROPIC_KEY]["saved"]


def test_tiles_models_and_switches_write_the_file_and_reach_the_app(prefs):
    prefs.command({"cmd": "provider", "provider": "chatgpt"})
    v = ST.load(prefs.path, env={}).values
    assert (v["handoff.provider"], v["handoff.model"]) == ("chatgpt", "gpt-6-luna")
    prefs.command({"cmd": "provider", "provider": "aws"})          # Amazon Bedrock is not offered (owner 12-18)
    assert ST.load(prefs.path, env={}).values["handoff.provider"] == "chatgpt"
    assert "aws" not in [p["id"] for p in prefs.pushed[-1]["handoff"]["providers"]]
    prefs.command({"cmd": "provider", "provider": "anthropic"})
    prefs.command({"cmd": "model", "model": "claude-opus-5-5"})
    v = ST.load(prefs.path, env={}).values
    assert (v["handoff.provider"], v["handoff.model"]) == ("anthropic", "claude-opus-5-5")
    assert prefs.pushed[-1]["handoff"]["provider"] == "anthropic"
    prefs.command({"cmd": "online", "on": True})
    assert ST.load(prefs.path, env={}).values["handoff.mode"] == "online"
    prefs.command({"cmd": "set", "key": "handoff.ask_first", "value": True})
    assert ST.load(prefs.path, env={}).values["handoff.ask_first"] is True
    prefs.command({"cmd": "set", "key": "ui.mode", "value": "show"})
    assert prefs.engine.commands[-1]["cmd"] == "mode" and prefs.engine.commands[-1]["mode"] == "show"
    prefs.command({"cmd": "reset", "keys": ["ui.mode", "handoff.mode"]})
    v = ST.load(prefs.path, env={}).values
    assert v["ui.mode"] == "act" and v["handoff.mode"] == "local"
    prefs.command({"cmd": "set", "key": "nope", "value": 1})
    assert prefs.pushed[-1]["flash"]["kind"] == "error"


def test_shortcuts_are_checked_rebound_and_paused_while_recording(prefs):
    prefs.command({"cmd": "set", "key": "ui.type_shortcut", "value": "ctrl-opt-space"})
    assert prefs.pushed[-1]["flash"]["text"] == "That shortcut is already used for listening."
    prefs.command({"cmd": "set", "key": "ui.shortcut", "value": "ctrl-opt-qq"})
    assert prefs.pushed[-1]["flash"]["kind"] == "error"
    prefs.command({"cmd": "set", "key": "ui.shortcut", "value": "none"})
    assert prefs.pushed[-1]["flash"]["text"] == "Listening needs a shortcut."
    prefs.command({"cmd": "recording", "on": True})
    prefs.command({"cmd": "set", "key": "ui.shortcut", "value": "cmd-shift-l"})
    prefs.command({"cmd": "set", "key": "ui.hold", "value": "none"})
    assert prefs.shell.paused == [True]
    assert prefs.shell.rebinds == [("ui.shortcut", "cmd-shift-l"), ("ui.hold", "none")]
    s = prefs.pushed[-1]["shortcuts"]
    assert (s["listen"], s["hold"]) == ("cmd-shift-l", "none")


def test_parakeet_needs_its_package_and_a_failed_load_puts_the_file_back(prefs, monkeypatch):
    monkeypatch.setattr(P, "_have", lambda m: False)
    prefs.command({"cmd": "set", "key": "speech.model", "value": "parakeet"})
    assert "parakeet-mlx" in prefs.pushed[-1]["flash"]["text"]
    assert ST.load(prefs.path, env={}).values["speech.model"] == "earlybird"
    monkeypatch.setattr(P, "_have", lambda m: True)
    sw = PK.SwitchRecognizer(_Rec("earlybird"), "earlybird")
    prefs.speech = P.SpeechControl(sw, lambda n, v: (_ for _ in ()).throw(RuntimeError("download failed")))
    prefs.command({"cmd": "set", "key": "speech.model", "value": "parakeet"})
    assert ST.load(prefs.path, env={}).values["speech.model"] == "earlybird"
    assert prefs.pushed[-1]["flash"]["text"] == "Could not load that model: download failed"
    prefs.speech = P.SpeechControl(sw, lambda n, v: _Rec(n))
    prefs.command({"cmd": "set", "key": "speech.model", "value": "parakeet"})
    assert ST.load(prefs.path, env={}).values["speech.model"] == "parakeet"
    assert prefs.pushed[-1]["speech"]["current"] == "parakeet" and prefs.pushed[-1]["speech"]["voice"]


def test_the_welcome_shows_once_and_get_started_closes_the_window(prefs, tmp_path):
    closed = []
    prefs.shell.close_settings = lambda: closed.append(True)
    assert prefs.first_run is True and "welcome" in P.PANES
    prefs.command({"cmd": "pane", "pane": "welcome"})
    assert prefs.pushed[-1]["pane"] == "welcome"
    prefs.command({"cmd": "welcomed"})
    assert closed == [True] and prefs.pushed[-1]["pane"] == "general"
    assert ST.load(prefs.path, env={}).values["ui.welcomed"] is True
    again = P.Prefs(path=prefs.path, env=prefs.env, store=K.MemoryStore())
    assert again.first_run is False


def test_only_known_links_open(prefs):
    prefs.command({"cmd": "open", "target": "anthropic-keys"})
    prefs.command({"cmd": "open", "target": "https://evil.example"})
    prefs.command({"cmd": "open", "target": "memory"})
    assert prefs.shell.opened[0] == ("https://console.anthropic.com/settings/keys", False)
    assert len(prefs.shell.opened) == 2 and prefs.shell.opened[1][1] is True
    assert prefs.shell.opened[1][0].startswith("file://") and prefs.shell.opened[1][0].endswith("memory.toml")


# ---------------------------------------------------------------- the Mac window's pure parts

def test_the_window_hands_the_page_ascii_json_and_follows_the_double_click_setting():
    js = MS.update_js({"a": "line sep", "b": "</script>"})
    assert js.startswith("window.opendive && window.opendive.update(") and js.isascii()
    assert json.loads(js[len("window.opendive && window.opendive.update("):-2]) == {"a": "line sep",
                                                                                     "b": "</script>"}
    assert [MS.double_click_action(p) for p in (None, "Maximize", "Fill", "Minimize", "None")] == [
        "zoom", "zoom", "zoom", "minimize", "none"]
    assert MS.MIN_SIZE[0] >= MS.SIDEBAR_W + 400
    css = open(os.path.join(MS.SETTINGS_DIR, "settings.css")).read()
    assert f"--sidebar-w: {MS.SIDEBAR_W}px" in css and f"height: {MS.DRAG_H}px" in css


def test_settings_page_mtime(tmp_path):
    import os
    from fastcu.ui.mac_settings import page_mtime
    assert page_mtime(str(tmp_path / "missing")) == 0.0
    f = tmp_path / "settings.css"
    f.write_text("a")
    os.utime(f, (100, 100))
    assert page_mtime(str(tmp_path)) == 100
    os.utime(f, (200, 200))
    assert page_mtime(str(tmp_path)) == 200


def test_settings_icons_ship_with_page():
    import os
    from fastcu.ui.mac_settings import SETTINGS_DIR
    for px in (64, 256):
        with open(os.path.join(SETTINGS_DIR, f"icon-{px}.png"), "rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------- People (owner 12-17: list + Import from Contacts)

def test_people_are_added_edited_and_removed_in_the_memory_file(prefs):
    from fastcu import memory as MEM
    from fastcu import skills as SK
    live = MEM.Memory.load(prefs.env["FASTCU_MEMORY"])
    SK.use(live)
    heard = []
    SK.on_change(lambda: heard.append(1))
    try:
        prefs.command({"cmd": "person_save", "name": "Tuhaas", "phone": "(555) 123-4567", "email": ""})
        s = prefs.state()
        assert s["people"] == [{"key": "tuhaas", "name": "Tuhaas", "phone": "+15551234567",
                                "phone_shown": "(555) 123-4567", "email": ""}]
        assert live.phones == {"tuhaas": "+15551234567"} and heard            # the running app took it at once
        prefs.command({"cmd": "person_save", "old": "tuhaas", "name": "Tuhaas B", "phone": "", "email": "s@example.com"})
        m = MEM.Memory.load(prefs.env["FASTCU_MEMORY"])
        assert (m.phones, m.people) == ({}, {"tuhaas b": "s@example.com"})
        prefs.command({"cmd": "person_save", "name": "Jo", "phone": "banana"})
        assert prefs.state()["flash"]["text"] == "That doesn't look like a phone number."
        prefs.command({"cmd": "person_save", "name": "Jo"})
        assert prefs.state()["flash"]["text"] == "Add a phone number or an email."
        prefs.command({"cmd": "person_remove", "name": "tuhaas b"})
        assert prefs.state()["people"] == [] and live.everyone() == []
    finally:
        SK.use(None)


def test_contacts_are_read_only_on_import_and_only_ticked_people_are_kept(prefs, monkeypatch):
    from fastcu import contacts as CT
    from fastcu import memory as MEM
    reads = []
    rows = [{"id": "1", "name": "Tuhaas Bhat", "phones": ["(555) 123-4567"], "emails": ["s@example.com"]},
            {"id": "2", "name": "Jo", "phones": [], "emails": ["jo@example.com"]},
            {"id": "3", "name": "Nobody", "phones": [], "emails": []}]
    prefs.shell.read_contacts = lambda: (reads.append(1), CT.parse(__import__("json").dumps(rows)))[1]
    assert prefs.state()["contacts"] is None and reads == []            # nothing is read until Import
    prefs.command({"cmd": "contacts_load"})
    got = prefs.state()["contacts"]
    assert got["busy"] is False and [r["name"] for r in got["list"]] == ["Jo", "Tuhaas Bhat"]   # no one without a way
    prefs.command({"cmd": "contacts_add", "people": [{"id": "1"}]})
    m = MEM.Memory.load(prefs.env["FASTCU_MEMORY"])
    assert m.phones == {"tuhaas bhat": "+15551234567"} and m.people == {"tuhaas bhat": "s@example.com"}
    assert prefs.state()["contacts"] is None                             # the list read is dropped
    prefs.command({"cmd": "contacts_load"})
    prefs.command({"cmd": "contacts_close"})
    assert prefs.state()["contacts"] is None and MEM.Memory.load(prefs.env["FASTCU_MEMORY"]).everyone() == ["tuhaas bhat"]


def test_the_contacts_reader_says_when_macos_says_no():
    import subprocess
    from fastcu import contacts as CT

    def no(argv, **k):
        return subprocess.CompletedProcess(argv, 1, "", "execution error: Not authorized to send Apple events to Contacts. (-1743)")
    with pytest.raises(CT.ContactsError, match="Automation") as e:
        CT.read(run=no)
    assert e.value.denied


def test_the_onboarding_import_adds_everyone_new_and_keeps_who_is_there(prefs):
    """Onboarding › Add your contacts: no list to tick; people already in People are left as they are."""
    import json
    from fastcu import contacts as CT
    from fastcu import memory as MEM
    rows = [{"id": "1", "name": "Sam  Lee", "phones": ["not a number", "(555) 123-4567"], "emails": []},
            {"id": "2", "name": "Jo", "phones": [], "emails": ["jo@example.com", "jo2@example.com"]},
            {"id": "3", "name": "Nobody", "phones": [], "emails": []},
            {"id": "4", "name": "Tuhaas Bhat", "phones": ["555 999 0000"], "emails": []}]
    prefs.command({"cmd": "person_save", "name": "Tuhaas Bhat", "phone": "555 111 2222"})
    prefs.shell.read_contacts = lambda: CT.parse(json.dumps(rows))
    assert prefs.import_contacts() == 2
    m = MEM.Memory.load(prefs.env["FASTCU_MEMORY"])
    assert m.phones == {"sam lee": "+15551234567", "tuhaas bhat": "+15551112222"}   # Tuhaas kept as he was
    assert m.people == {"jo": "jo@example.com"}
    assert prefs.import_contacts() == 0                                  # again: nobody new
    assert [p["name"] for p in prefs.state()["people"]] == ["Jo", "Sam Lee", "Tuhaas Bhat"]


def test_add_new_maps_contacts_into_the_people_tables():
    from fastcu import contacts as CT

    class M:
        phones, people = {}, {"ann": "ann@example.com"}

        def everyone(self):
            return sorted(set(self.people) | set(self.phones))
    m = M()
    assert CT.add_new(m, [{"name": "Ann", "phones": ["5551234567"]}, {"name": "Bo Diddley", "phones": ["+44 20 7946 0958"],
                                                                      "emails": ["bo@example.com"]}]) == 1
    assert m.people == {"ann": "ann@example.com", "bo diddley": "bo@example.com"} and list(m.phones) == ["bo diddley"]


def test_a_first_time_parakeet_download_shows_its_progress():
    eb = _Rec("earlybird")
    seen, pushes = [], []

    def factory(name, values, progress=None):
        progress(0, 2_500_000_000)
        seen.append(ctl.download_state())
        progress(1_000_000_000, 2_500_000_000)
        seen.append(ctl.download_state())
        progress(2_500_000_000, 2_500_000_000)
        return _Rec(name)

    ctl = P.SpeechControl(PK.SwitchRecognizer(eb, "earlybird"), factory)
    ctl.select("parakeet", {}, run_async=lambda fn: fn(), on_progress=lambda: pushes.append(1))
    assert seen[0]["fraction"] == 0 and seen[0]["text"] == "0 MB of 2.5 GB"
    assert seen[1]["fraction"] == 0.4 and seen[1]["text"].startswith("1.0 of 2.5 GB")
    assert ctl.download_state() is None and ctl.loading is None and ctl.current() == "parakeet"
    assert pushes                                    # the window was told while it moved


def test_fetch_parakeet_reports_bytes_and_skips_what_is_cached():
    pytest.importorskip("tqdm")
    class F:
        def __init__(self, size, will):
            self.file_size, self.will_download = size, will
    got = []

    def download(bar):
        b = bar(total=300, unit="B", desc="model.safetensors")
        b.update(100)
        b.update(200)
        b.close()
    PK.fetch_parakeet("org/model", lambda d, t: got.append((d, t)), download=download,
                      dry_run=lambda: [F(300, True), F(10, False)])
    assert got[0] == (100, 300) and got[-1] == (300, 300)
    calls = []
    PK.fetch_parakeet("org/model", None, download=lambda bar: calls.append(1), dry_run=lambda: [F(10, False)])
    assert calls == []                               # all cached: no download
    assert PK.download_text(1_200_000_000, 2_400_000_000, 60).endswith("1 min left")


def test_the_chatgpt_host_id_is_a_urn_uuid_made_once_and_kept():
    from fastcu.agent import chatgpt_auth as CA
    st = K.MemoryStore()
    st.set(K.CHATGPT, '{"host_id": "abcDEF123_-xyz"}')       # the old random form OpenAI refused
    a = CA.SignIn(lambda ok, msg: None, st=st)
    assert a.host_id.startswith("urn:uuid:") and CA.host_id_ok(a.host_id)
    b = CA.SignIn(lambda ok, msg: None, st=st)
    assert b.host_id == a.host_id                              # kept from before the first sign-in
    assert CA.status(st)["signed_in"] is False


def test_a_long_keychain_value_is_kept_in_pieces():
    """Owner's Mac, 12-18: `security -i` refused the ChatGPT sign-in (several KB on one line, status 1)."""
    items = {}

    def run(args, stdin=None):
        if args == ["-i"]:
            assert len(stdin) < 1100                         # every command line stays short
            acct = stdin.split(" -a ")[1].split()[0]
            items[acct] = stdin.split(" -w ")[1].strip()
            return 0, ""
        acct = args[args.index("-a") + 1]
        if args[0] == "find-generic-password":
            return (0, items[acct] + "\n") if acct in items else (K.NOT_FOUND, "")
        if args[0] == "delete-generic-password":
            return (0, "") if items.pop(acct, None) is not None else (K.NOT_FOUND, "")
        return 1, ""
    big = json.dumps({"access_token": "a" * 2500, "id_token": "b" * 2500, "refresh_token": "c" * 300})
    K.KeychainStore(run=run).set(K.CHATGPT, big)
    assert items[K.CHATGPT].startswith(K.PARTS) and len(items) > 3
    assert K.KeychainStore(run=run).get(K.CHATGPT) == big   # a fresh store reads it back whole
    K.KeychainStore(run=run).set(K.ANTHROPIC_KEY, ANT)      # a short one stays one item
    assert items[K.ANTHROPIC_KEY].startswith("b64:")
    K.KeychainStore(run=run).delete(K.CHATGPT)
    assert set(items) == {K.ANTHROPIC_KEY}


def test_gateway_key_can_be_saved_and_removed_from_accounts_without_echoing_it(prefs, monkeypatch):
    key = "sample-gateway-key-for-testing"
    seen = []
    def check(provider, values, env, store):
        seen.append((provider, values["handoff.model"], store.get(K.GATEWAY_KEY) == key))
        return True, "The selected model returned text.", []

    monkeypatch.setattr(P, "test_connection", check)
    prefs.command({"cmd": "provider", "provider": ST.GATEWAY})
    prefs.command({"cmd": "save_key", "provider": ST.GATEWAY, "value": key})
    state = prefs.pushed[-1]
    assert seen == [(ST.GATEWAY, ST.GATEWAY_MODEL, True)]
    assert state["handoff"]["keys"][K.GATEWAY_KEY] == {"saved": True, "masked": "", "where": "memory"}
    assert state["handoff"]["tests"][ST.GATEWAY]["ok"]
    assert key not in json.dumps(state)
    with open(prefs.path) as settings_file:
        assert key not in settings_file.read()
    prefs.command({"cmd": "remove_key", "provider": ST.GATEWAY})
    assert not prefs.pushed[-1]["handoff"]["keys"][K.GATEWAY_KEY]["saved"]
