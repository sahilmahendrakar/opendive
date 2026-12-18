"""The settings window's brain: the state the page shows, and what each of its commands does.

    prefs = Prefs(push=lambda state: ..., handoff=session.handoff_ctl, engine=engine, speech=switch)
    prefs.state()                                  # everything the page draws (never a secret)
    prefs.command({"cmd": "set", "key": "speech.model", "value": "parakeet"})

The page (fastcu/ui/settings/) is a plain web page in a WKWebView (fastcu/ui/mac.py SettingsWindow); this module
is platform-independent and tested on Linux (tests/test_prefs.py). Every change applies at once (Mac settings
convention, no Save button), is written to the settings file (fastcu.settings), and reaches the running app:

    handoff.*          the hand-off controller (fastcu.agent.Handoff.reconfigure) and the HUD's hand-off status
    ui.mode            the engine (Act / Show me)
    speech.model       the recogniser: loaded on a worker thread, switched in between utterances
    ui.shortcut ...    the shell re-registers the hot keys (`rebind`)

Secrets go to the Keychain (fastcu.keychain), never to the file, never back to the page (only a masked form).
Slow things (a key test, loading Parakeet, the ChatGPT sign-in) run on worker threads and push a new state.
"""
from __future__ import annotations

import inspect
import os
import threading
import time
from pathlib import Path

from .. import keychain as K
from .. import settings as ST

PANES = ("welcome", "general", "models", "memory", "accounts", "shortcuts", "privacy", "about")

# The hand-off choices as the window shows them: a family of models and how to reach it.
PROVIDERS = [
    {"id": ST.ANTHROPIC, "family": "claude", "name": "Anthropic", "via": "Claude models, with an API key",
     "secret": K.ANTHROPIC_KEY, "help": "Claude plans can't be used by other apps, so Claude needs an API key. "
                                        "Usage is billed to that Claude Console account."},
    {"id": ST.CHATGPT, "family": "gpt", "name": "OpenAI (ChatGPT plan)", "via": "GPT models, with your ChatGPT sign-in",
     "help": "Uses your ChatGPT Plus or Pro plan, no API key needed. Your browser opens to sign in."},
    {"id": ST.OPENAI, "family": "gpt", "name": "OpenAI (API key)", "via": "GPT models, with an API key", "secret": K.OPENAI_KEY,
     "help": "Usage is billed to that OpenAI API account."},
    {"id": ST.GATEWAY, "name": "Vercel AI Gateway", "via": "Kimi and other Gateway models",
     "secret": K.GATEWAY_KEY},
]
AWS_IDS = (ST.BEDROCK, ST.OPENAI_BEDROCK)

MODELS = {
    ST.GATEWAY: [{"id": ST.GATEWAY_MODEL, "name": "Kimi K3.1 Pro", "note": "Vision model for cloud hand-off."}],
    ST.ANTHROPIC: [
        {"id": "claude-sonnet-5-5", "name": "Claude Sonnet 5.5", "note": "Recommended. Quick, and good at using apps."},
        {"id": "claude-opus-5-5", "name": "Claude Opus 5.5", "note": "Stronger on long, tricky tasks."},
        {"id": "claude-fable-5-2", "name": "Claude Fable 5.2", "note": "Most capable. Slower, costs the most."},
    ],
    ST.CHATGPT: [
        {"id": "gpt-6-luna", "name": "GPT-6 Luna", "note": "Recommended. Fast and light on your plan."},
        {"id": "gpt-6.1-sol", "name": "GPT-6.1 Sol", "note": "Stronger on long, tricky tasks."},
        {"id": "gpt-6.2-sol", "name": "GPT-6.2 Sol", "note": "Newer Sol."},
    ],
    ST.OPENAI: [
        {"id": "gpt-6-luna", "name": "GPT-6 Luna", "note": "Recommended. Fast, the cheapest."},
        {"id": "gpt-6.1-sol", "name": "GPT-6.1 Sol", "note": "Stronger on long, tricky tasks."},
        {"id": "gpt-6.2-sol", "name": "GPT-6.2 Sol", "note": "Newer Sol."},
    ],
}

SPEECH = [
    {"id": ST.EARLYBIRD, "name": "Earlybird", "tag": "Fastest",
     "note": "Hears words while you're still saying them, so OpenDive can act mid-sentence.",
     "meta": "29M parameters · 17 MB"},
    {"id": ST.PARAKEET, "name": "Parakeet", "tag": "Most accurate",
     "note": "Fewer mistakes, better with names. Words arrive a moment later.",
     "meta": "600M parameters · 1.2 GB download, once"},
]
ACTIONS = [
    {"id": ST.KINGLET, "name": "Kinglet", "tag": "Fastest", "local": True,
     "note": "OpenDive's own model. Reads what's on screen and picks the action, usually in under a second.",
     "meta": "23M + 2B parameters"},
    {"id": ST.JEV, "name": "Jev", "tag": "By TypeSafe", "local": False,
     "note": "TypeSafe's decision model picks the action. Timing, clicks and typing still run on this Mac.",
     "meta": "Needs a TypeSafe API key"},
]
JEV_HELP = ("While Jev is on, the words you say and the names of the buttons, menus and links on screen go to "
            "TypeSafe. Audio and screenshots stay on this Mac. If TypeSafe can't be reached, Kinglet answers.")


def _have(module: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def ui_provider(provider: str) -> str:
    """The window's tile for a settings provider ("bedrock" / "openai-bedrock" -> "aws")."""
    return "aws" if provider in AWS_IDS else provider


class Prefs:
    def __init__(self, push=None, path: str | None = None, env=None, handoff=None, engine=None, speech=None,
                 shell=None, store=None, run_async=None, info: dict | None = None, actions=None):
        """push(state): send a new state to the page (the shell evaluates it on the main thread).
        handoff: fastcu.agent.Handoff (or None). engine: fastcu.ui.engine.Engine (or None). speech: a SpeechControl
        (or None). shell: has rebind(key, value) and permissions() (or None). run_async(fn): start fn on a worker
        (default: a daemon thread; tests run it inline). info: shown on the About pane."""
        self.push_fn = push or (lambda s: None)
        self.path = path
        self.env = os.environ if env is None else env
        self.handoff, self.engine, self.speech, self.shell = handoff, engine, speech, shell
        self.actions = actions                      # fastcu.live.jev.JevWhich (or None: no run behind the window)
        self.goal_started: bool | None = None       # was goal mode on when this run started (None: no run)
        self.store = store
        self.run_async = run_async or (lambda fn: threading.Thread(target=fn, daemon=True).start())
        self.info = dict(info or {})
        self.tests: dict[str, dict] = {}            # provider -> {"ok": bool, "message": str, "busy": bool}
        self.flash: dict | None = None              # a one-off message for the page ({"kind", "text"})
        self.signin = None                          # fastcu.agent.chatgpt_auth.SignIn while one is open
        self.signin_msg = ""
        self.contacts: dict | None = None           # Import from Contacts while its sheet is open: {"busy", "list", "error"}
        self.fetched_models: dict[str, list] = {}
        self.lock = threading.RLock()
        self.pane = "models"
        try:                                        # the welcome opens by itself once (the shell asks first_run)
            self.first_run = not self.settings().values["ui.welcomed"]
        except ST.SettingsError:
            self.first_run = False

    # -- helpers
    def _st(self):
        return self.store or K.store()

    def settings(self) -> ST.Settings:
        return ST.load(self.path, env=self.env)

    def push(self) -> None:
        try:
            self.push_fn(self.state())
        except Exception:
            pass

    # -- the state the page draws
    def state(self) -> dict:
        with self.lock:
            s = self.settings()
            values = dict(s.values)
            st = self._st()
            keys = {}
            for name in (K.ANTHROPIC_KEY, K.OPENAI_KEY, K.TYPESAFE_KEY):
                v, where = K.key(name, self.env, st)
                keys[name] = {"saved": bool(v), "masked": K.mask(v), "where": where}
            from ..agent.vercel_gateway import key_source
            gateway_key, gateway_where = key_source(self.env, st)
            keys[K.GATEWAY_KEY] = {"saved": bool(gateway_key), "masked": "", "where": gateway_where}
            from ..agent import chatgpt_auth as CA
            from ..agent import client as C
            chat = CA.status(st)
            ho = self.handoff.status() if self.handoff is not None else None
            ok, why = C.availability(values, self.env)
            prov = ui_provider(values["handoff.provider"])
            connected = {
                ST.ANTHROPIC: keys[K.ANTHROPIC_KEY]["saved"],
                ST.OPENAI: keys[K.OPENAI_KEY]["saved"],
                ST.CHATGPT: chat["signed_in"] and chat["plan"],
                ST.GATEWAY: keys[K.GATEWAY_KEY]["saved"],
            }
            models = {p: list(m) for p, m in MODELS.items()}
            for p, ids in self.fetched_models.items():
                known = {m["id"] for m in models.get(p, [])}
                models[p] = models.get(p, []) + [{"id": i, "name": i, "note": ""} for i in ids if i not in known]
            return {
                "v": 1,
                "pane": self.pane,
                "settings": values,
                "sources": dict(s.sources),
                "path": s.path,
                "speech": {
                    "models": SPEECH,
                    "current": self.speech.current() if self.speech else values["speech.model"],
                    "loading": self.speech.loading if self.speech else None,
                    "download": self.speech.download_state() if self.speech else None,
                    "error": self.speech.error if self.speech else "",
                    "parakeet_ready": _have("parakeet_mlx"),
                    "voice": self.speech is not None,
                },
                "actions": self._actions(values, keys[K.TYPESAFE_KEY]),
                "handoff": {
                    "providers": [p for p in PROVIDERS if not values["privacy.gateway_only"] or p["id"] == ST.GATEWAY],
                    "provider": prov,
                    "models": models,
                    "connected": connected,
                    "keys": keys,
                    "chatgpt": {**chat, "busy": self.signin is not None, "message": self.signin_msg},
                    "ready": bool(ok),
                    "why": "" if ok else why,
                    "running": ho,          # what this run is doing ({"mode", "available", ...}) or None
                    "tests": dict(self.tests),
                },
                "shortcuts": {"listen": values["ui.shortcut"], "type": values["ui.type_shortcut"],
                              "hold": values["ui.hold"], "fixed": [["Stop", "esc-esc"],
                                                                   ["Menu at the pointer", "ctrl-opt-comma"]]},
                "permissions": self.shell.permissions() if self.shell is not None and hasattr(
                    self.shell, "permissions") else {},
                "goal": {"started": self.goal_started},
                "memory": self._memory(),
                "people": self._people(),
                "contacts": self.contacts,
                "about": self.info,
                "flash": self.flash,
            }

    def _actions(self, values: dict, key: dict) -> dict:
        chosen = values["actions.model"]
        st = self.actions.status() if self.actions is not None else None
        # in use: Jev only when chosen AND it has a key (else Kinglet answers); without a run, what is chosen
        current = ("jev" if st["on"] else "kinglet") if st is not None else (
            chosen if chosen != ST.JEV or key["saved"] else ST.KINGLET)
        models = [item for item in ACTIONS if item["local"]] if values["privacy.gateway_only"] else ACTIONS
        return {"models": models, "chosen": chosen, "current": current, "pair": self.info.get("pair", ""),
                "key": key, "help": JEV_HELP, "running": st, "test": self.tests.get("typesafe"),
                "jev_model": values["actions.jev_model"]}

    def _memory(self) -> dict:
        try:
            from .. import memory as MEM
            path = MEM.default_path(self.env)
            m = MEM.Memory.load(path)
            counts = {t: len(getattr(m, t, {}) or {}) for t in ("people", "apps", "sites")}
            return {"path": path, "exists": os.path.exists(path), "counts": counts}
        except Exception:
            return {"path": "", "exists": False, "counts": {}}

    # -- People: the names OpenDive listens for, with a number and/or an email; the memory file's
    # [phones] and [people] tables. Contacts are read only when Import is clicked, and only ticked people are kept.
    def _mem(self):
        from .. import memory as MEM
        m = MEM.Memory.load(MEM.default_path(self.env))
        if m.problem:
            raise ValueError("The memory file could not be read, so nothing was changed: " + m.problem)
        return m

    def _people(self) -> list:
        try:
            from .. import memory as MEM
            m = MEM.Memory.load(MEM.default_path(self.env))
            return [{"key": k, "name": MEM.show_name(k), "phone": m.phones.get(k, ""),
                     "phone_shown": MEM.show_phone(m.phones.get(k, "")), "email": m.people.get(k, "")}
                    for k in m.everyone()]
        except Exception:
            return []

    def _saved(self, m) -> None:
        """The memory file changed here: the running app re-reads it (rules + the names the recogniser leans to)."""
        m.save()
        try:
            from .. import memory as MEM
            from .. import skills as SK
            live = SK.active()
            if live is not None and live.path and os.path.realpath(live.path) == os.path.realpath(m.path):
                fresh = MEM.Memory.load(live.path)
                for t in MEM.TABLES:
                    setattr(live, t, getattr(fresh, t))
                SK.changed()
        except Exception:
            pass

    def _cmd_person_save(self, c):
        from .. import memory as MEM
        old = MEM.key(str(c.get("old") or ""))
        name = MEM.key(str(c.get("name") or ""))
        phone_in, email_in = str(c.get("phone") or "").strip(), str(c.get("email") or "").strip()
        if not name:
            raise ValueError("Add a name.")
        if not phone_in and not email_in:
            raise ValueError("Add a phone number or an email.")
        phone = MEM.spoken_phone(phone_in) if phone_in else ""
        if phone is None:
            raise ValueError("That doesn't look like a phone number.")
        email = MEM.spoken_email(email_in) if email_in else ""
        if email is None:
            raise ValueError("That doesn't look like an email address.")
        m = self._mem()
        if name != old and name in m.everyone():
            raise ValueError(f"{MEM.show_name(name)} is already in the list.")
        for t in ("phones", "people"):
            getattr(m, t).pop(old, None)
        if phone:
            m.phones[name] = phone
        if email:
            m.people[name] = email
        self._saved(m)

    def _cmd_person_remove(self, c):
        from .. import memory as MEM
        k = MEM.key(str(c.get("name") or ""))
        m = self._mem()
        if k not in m.everyone():
            return
        m.phones.pop(k, None)
        m.people.pop(k, None)
        self._saved(m)

    def _cmd_contacts_load(self, c):
        """Import from Contacts: read them on a worker (macOS may ask first) and show the list in a sheet."""
        from .. import contacts as CT
        self.contacts = {"busy": True, "list": [], "error": ""}

        def run():
            try:
                got = (self.shell.read_contacts() if self.shell is not None and hasattr(self.shell, "read_contacts")
                       else CT.read())
                with self.lock:
                    if self.contacts is not None:
                        self.contacts = {"busy": False, "list": got, "error": ""}
            except Exception as e:                      # noqa: BLE001 - the sheet says what went wrong
                with self.lock:
                    if self.contacts is not None:
                        self.contacts = {"busy": False, "list": [], "error": str(e)}
            self.push()
        self.run_async(run)

    def _cmd_contacts_close(self, c):
        self.contacts = None                             # what was read is dropped

    def _cmd_contacts_add(self, c):
        """The ticked people of the sheet, each with the phone and email the sheet shows for them (the first of
        each in Contacts unless the page sends another). People already in the list are updated."""
        from .. import memory as MEM
        if not self.contacts or not self.contacts.get("list"):
            raise ValueError("Nothing to add.")
        want = {str(x.get("id")): x for x in (c.get("people") or []) if isinstance(x, dict)}
        m, added = self._mem(), 0
        for r in self.contacts["list"]:
            pick = want.get(r["id"])
            if pick is None:
                continue
            name = MEM.key(r["name"])
            phone = next((MEM.spoken_phone(p) for p in ([pick.get("phone")] if pick.get("phone") else r["phones"])
                          if MEM.spoken_phone(p)), None)
            email = next((MEM.spoken_email(e) for e in ([pick.get("email")] if pick.get("email") else r["emails"])
                          if MEM.spoken_email(e)), None)
            if not name or not (phone or email):
                continue
            if phone:
                m.phones[name] = phone
            if email:
                m.people[name] = email
            added += 1
        if not added:
            raise ValueError("None of those have a phone number or email OpenDive can use.")
        self._saved(m)
        self.contacts = None
        self.flash = {"kind": "info", "text": f"Added {added} {'person' if added == 1 else 'people'}."}

    def import_contacts(self) -> int:
        """The onboarding's Import Contacts: everyone in Contacts who isn't in People yet, no list to tick.
        Runs on a worker (macOS may ask first); raises fastcu.contacts.ContactsError or ValueError."""
        from .. import contacts as CT
        got = (self.shell.read_contacts() if self.shell is not None and hasattr(self.shell, "read_contacts")
               else CT.read())
        with self.lock:
            m = self._mem()
            added = CT.add_new(m, got)
            if added:
                self._saved(m)
        self.push()                                      # an open Settings window shows the new people
        return added

    # -- commands from the page
    def command(self, c: dict) -> None:
        if not isinstance(c, dict):
            return
        name = c.get("cmd")
        with self.lock:
            self.flash = None
            try:
                fn = getattr(self, "_cmd_" + str(name), None)
                if fn is None:
                    return
                fn(c)
            except (ST.SettingsError, K.SecretError, ValueError) as e:
                self.flash = {"kind": "error", "text": str(e)}
        self.push()

    def _cmd_ready(self, c):
        pass

    def _cmd_pane(self, c):
        if c.get("pane") in PANES:
            self.pane = c["pane"]

    def _write(self, changes: dict, unset: tuple = ()) -> dict:
        ST.set_values(changes, self.path, self.env, unset=unset)
        values = self.settings().values
        self._apply(set(changes) | set(unset), values)
        return values

    def _apply(self, keys: set, values: dict) -> None:
        if any(k.startswith("handoff.") for k in keys) and self.handoff is not None:
            status = self.handoff.reconfigure(values)
            if self.engine is not None:
                self.engine.tr.set_handoff(status, quiet=True)
        if "actions.model" in keys and self.actions is not None:
            self.actions.use = values["actions.model"] == ST.JEV
        if "actions.jev_model" in keys and self.actions is not None:
            self.actions.client.model = values["actions.jev_model"]
        if "ui.mode" in keys and self.engine is not None:
            from . import events as E
            self.engine.command(E.command("mode", mode=values["ui.mode"]))
        if "speech.model" in keys and self.speech is not None:
            def loaded():
                if self.speech.error:          # it did not load: the file says what is really in use
                    try:
                        ST.set_values({"speech.model": self.speech.current()}, self.path, self.env)
                    except ST.SettingsError:
                        pass
                    self.flash = {"kind": "error", "text": f"Could not load that model: {self.speech.error}"}
                self.push()
            self.speech.select(values["speech.model"], values, on_change=loaded, run_async=self.run_async,
                               on_progress=self.push)
        for k in ("ui.shortcut", "ui.type_shortcut", "ui.hold"):
            if k in keys and self.shell is not None and hasattr(self.shell, "rebind"):
                why = self.shell.rebind(k, values[k])
                if why:
                    self.flash = {"kind": "error", "text": why}

    def _cmd_set(self, c):
        key, value = c.get("key"), c.get("value")
        if key not in ST.SCHEMA or key in ("handoff.provider", "handoff.model"):
            if key == "handoff.model":
                return self._cmd_model({"model": value})
            if key == "handoff.provider":
                return self._cmd_provider({"provider": value})
            raise ValueError(f"unknown setting {key!r}")
        if key in ("ui.shortcut", "ui.type_shortcut", "ui.hold"):
            value = str(value or "").strip().lower() or "none"
            if key == "ui.shortcut" and value == "none":
                raise ValueError("Listening needs a shortcut.")
            if value != "none":
                from .mac import parse_hold, parse_shortcut
                (parse_hold if key == "ui.hold" else parse_shortcut)(value)     # ValueError says why
                taken = [k for k in ("ui.shortcut", "ui.type_shortcut") if k != key and
                         self.settings().values[k] == value]
                if taken:
                    raise ValueError("That shortcut is already used for " +
                                     ("listening." if taken[0] == "ui.shortcut" else "typing a command."))
        if key == "speech.model" and value == ST.PARAKEET and not _have("parakeet_mlx"):
            raise ValueError("Parakeet needs the parakeet-mlx package first: pip install parakeet-mlx")
        self._write({key: value})

    def _cmd_provider(self, c):
        """A tile: "anthropic" | "chatgpt" | "openai". Picks the provider and a model that fits it."""
        p = c.get("provider")
        cur = self.settings().values
        if cur["privacy.gateway_only"] and p != ST.GATEWAY:
            raise ValueError("Only Vercel AI Gateway is allowed by the privacy setting.")
        if p in ST.PROVIDERS:
            provider = p
            ids = {m["id"] for m in MODELS[p]} | set(self.fetched_models.get(p, []))
            model = cur["handoff.model"] if cur["handoff.model"] in ids else ST.DEFAULT_MODELS[p]
        else:
            raise ValueError(f"unknown provider {p!r}")
        self._write({"handoff.provider": provider, "handoff.model": model})

    def _cmd_model(self, c):
        model = str(c.get("model") or "").strip()
        if not model:
            raise ValueError("Pick a model.")
        cur = self.settings().values
        provider = cur["handoff.provider"]
        self._write({"handoff.provider": provider, "handoff.model": model})

    def _cmd_goal(self, c):
        """The Multi-step tasks switch. Turning it on makes the reasoning model the step picker unless one was
        chosen (it did best on the 24 practice tasks, 12-16). Read when OpenDive starts."""
        on = bool(c.get("on"))
        changes = {"goal.on": on}
        if on and self.settings().values["goal.picker"] == "auto":
            changes["goal.picker"] = "handoff"
        self._write(changes)                         # the page says "takes effect the next time" (goal.started)

    def _cmd_online(self, c):
        """The "Stay on this Mac / Hand off online" switch."""
        self._write({"handoff.mode": ST.ONLINE if c.get("on") else ST.LOCAL})

    def _cmd_save_key(self, c):
        name = KEY_NAMES.get(c.get("provider"))
        if name is None:
            raise ValueError("That provider takes no key.")
        value = str(c.get("value") or "").strip()
        why = K.looks_like(name, value)
        if why:
            raise ValueError(why)
        self._st().set(name, value)
        self.tests.pop(c["provider"], None)
        self.fetched_models.pop(c["provider"], None)
        self._reapply()
        self._test(c["provider"])

    def _cmd_remove_key(self, c):
        name = KEY_NAMES.get(c.get("provider"))
        if name is None:
            raise ValueError("That provider takes no key.")
        self._st().delete(name)
        self.tests.pop(c["provider"], None)
        self.fetched_models.pop(c["provider"], None)
        self._reapply()

    def _reapply(self):
        """Credentials changed: the hand-off (or Jev) may now be usable (or not)."""
        if self.actions is not None:
            self.actions.reload_key()
        if self.handoff is not None:
            status = self.handoff.reconfigure(self.settings().values)
            if self.engine is not None:
                self.engine.tr.set_handoff(status, quiet=True)

    def _cmd_test(self, c):
        self._test(c.get("provider"))

    def _test(self, provider: str) -> None:
        """Check a connection with one small free request (list the models), on a worker."""
        if provider not in (ST.ANTHROPIC, ST.OPENAI, ST.CHATGPT, ST.GATEWAY, "typesafe"):
            return
        self.tests[provider] = {"busy": True, "ok": False, "message": "Checking…"}

        def run():
            ok, msg, ids = test_connection(provider, self.settings().values, self.env, self._st())
            with self.lock:
                self.tests[provider] = {"busy": False, "ok": ok, "message": msg}
                if ids:
                    self.fetched_models[provider] = ids
            self.push()
        self.run_async(run)

    def _cmd_signin(self, c):
        if self.settings()["privacy.gateway_only"]:
            raise ValueError("Only Vercel AI Gateway is allowed by the privacy setting.")
        from ..agent import chatgpt_auth as CA
        if self.signin is not None:
            self.signin.cancel()

        def done(ok, msg):
            with self.lock:
                self.signin = None
                self.signin_msg = msg
                if ok:                                  # the row says "Signed in as ..." itself: no second line
                    self.tests.pop(ST.CHATGPT, None)
            if ok:
                self._reapply()
            self.push()

        self.signin = CA.SignIn(done, st=self._st())
        url = self.signin.start()
        self.signin_msg = "Finish signing in in your browser…"
        if self.shell is not None and hasattr(self.shell, "open_url"):
            self.shell.open_url(url)
        else:
            self.flash = {"kind": "open", "text": url}

    def _cmd_cancel_signin(self, c):
        if self.signin is not None:
            self.signin.cancel()
            self.signin = None
        self.signin_msg = ""

    def _cmd_signout(self, c):
        from ..agent import chatgpt_auth as CA

        def run():
            CA.sign_out(self._st())
            with self.lock:
                self.tests.pop(ST.CHATGPT, None)
                self.fetched_models.pop(ST.CHATGPT, None)
                self.signin_msg = ""
            self._reapply()
            self.push()
        self.run_async(run)

    def _cmd_open(self, c):
        """Links and System Settings panes (the shell opens them; only known targets)."""
        target = str(c.get("target") or "")
        url = OPEN_TARGETS.get(target)
        if target == "memory":
            url = self._memory().get("path") and "file://" + self._memory()["path"]
        if target == "spoken-shortcuts":
            path = Path(self.settings().path).absolute().with_name("spoken-shortcuts.toml")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as file:
                    file.write('[shortcuts]\n# "shiv on" = "Siobhan"\n# "my sign off" = "Thanks, Jay"\n')
            except FileExistsError:
                pass
            except OSError:
                raise ValueError("The spoken shortcuts file could not be created.") from None
            url = path.as_uri()
        if url and self.shell is not None and hasattr(self.shell, "open_url"):
            self.shell.open_url(url, reveal=target == "memory")

    def _cmd_copy(self, c):
        text = str(c.get("text") or "")[:500]
        if text and self.shell is not None and hasattr(self.shell, "copy_text"):
            self.shell.copy_text(text)
            self.flash = {"kind": "info", "text": "Copied. Paste it in Terminal, then reopen OpenDive."}

    def _cmd_recording(self, c):
        """A shortcut is being recorded: the hold keys and hot keys must not fire meanwhile."""
        if self.shell is not None and hasattr(self.shell, "pause_shortcuts"):
            self.shell.pause_shortcuts(bool(c.get("on")))

    def _cmd_close(self, c):
        if self.shell is not None and hasattr(self.shell, "close_settings"):
            self.shell.close_settings()

    def _cmd_drag(self, c):
        if self.shell is not None and hasattr(self.shell, "drag_settings"):
            self.shell.drag_settings()

    def _cmd_welcomed(self, c):
        """The welcome's Get Started: never shown by itself again; the window closes so the shortcut can be tried."""
        self._write({"ui.welcomed": True})
        self.first_run = False
        self.pane = "general"
        if c.get("close", True) and self.shell is not None and hasattr(self.shell, "close_settings"):
            self.shell.close_settings()

    def _cmd_onboarding(self, c):
        """General's Show Welcome: the first-run onboarding again (the Settings window steps aside)."""
        if self.shell is not None and hasattr(self.shell, "open_onboarding"):
            if hasattr(self.shell, "close_settings"):
                self.shell.close_settings()
            self.shell.open_onboarding()

    def _cmd_reset(self, c):
        """Back to the defaults for the given keys (the page's "Reset" links)."""
        keys = tuple(k for k in (c.get("keys") or []) if k in ST.SCHEMA)
        self._write({}, unset=keys)

    def close(self) -> None:
        if self.signin is not None:
            self.signin.cancel()
            self.signin = None


KEY_NAMES = {ST.ANTHROPIC: K.ANTHROPIC_KEY, ST.OPENAI: K.OPENAI_KEY, ST.GATEWAY: K.GATEWAY_KEY,
             "typesafe": K.TYPESAFE_KEY}

OPEN_TARGETS = {
    "typesafe-keys": "https://typesafe.ai",
    "privacy-microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    "privacy-accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "privacy-screen": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
    "anthropic-keys": "https://console.anthropic.com/settings/keys",
    "openai-keys": "https://platform.openai.com/api-keys",
    "vercel-gateway-keys": "https://vercel.com/ai-gateway",
    "chatgpt-usage": "https://chatgpt.com/#settings",
    "github": "https://github.com/sahilmahendrakar/opendive",
    "earlybird": "https://huggingface.co/sahilmahendrakar/Earlybird-29M",
    "parakeet": "https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v2",
}


def test_connection(provider: str, values: dict, env, st) -> tuple[bool, str, list]:
    """Connection status with a model list or a small, synthetic Gateway request."""
    if values.get("privacy.gateway_only") and provider != ST.GATEWAY:
        return False, "Only Vercel AI Gateway is allowed by the privacy setting.", []
    try:
        if provider == ST.GATEWAY:
            from ..agent.vercel_gateway import GatewayClient, key_source
            if not key_source(env, st)[0]:
                return False, "Add a key first.", []
            model = values["handoff.model"] if values.get("handoff.provider") == ST.GATEWAY else ST.GATEWAY_MODEL
            answer = GatewayClient(env, store=st).create(
                model=model, max_tokens=128, system="This is a connection test.",
                messages=[{"role": "user", "content": "Reply with the word ready."}], plain=True,
            )
            if not any(b.get("type") == "text" and b.get("text", "").strip() for b in answer["content"]):
                return False, "The selected model did not return text.", []
            return True, "The selected model returned text.", []
        if provider == "typesafe":
            from ..live import jev as J
            key, _ = K.key(K.TYPESAFE_KEY, env, st)
            if not key:
                return False, "Add a key first.", []
            ok, msg = J.JevClient(lambda: key, model=values.get("actions.jev_model") or J.DEFAULT_MODEL,
                                  timeout=10).check()
            return ok, msg, []
        if provider == ST.ANTHROPIC:
            key, _ = K.key(K.ANTHROPIC_KEY, env, st)
            if not key:
                return False, "Add a key first.", []
            if not _have("anthropic"):
                return False, "Saved. The anthropic package is not installed: pip install anthropic", []
            import anthropic
            page = anthropic.Anthropic(api_key=key, max_retries=0, timeout=15).models.list(limit=20)
            ids = [m.id for m in page.data if getattr(m, "id", "").startswith("claude")]
            return True, "Connected.", ids
        if provider in (ST.OPENAI, ST.CHATGPT):
            from ..agent.openai_responses import ResponsesClient, describe
            if provider == ST.OPENAI:
                key, _ = K.key(K.OPENAI_KEY, env, st)
                if not key:
                    return False, "Add a key first.", []
                cl = ResponsesClient(lambda: key)
            else:
                from ..agent import chatgpt_auth as CA
                cl = ResponsesClient(lambda: CA.access_token(st), plan=True)
            try:
                ids = [i for i in cl.models() if i.startswith("gpt-")]
            except Exception as e:
                return False, (describe(e) or f"{type(e).__name__}").capitalize() + ".", []
            return True, "Connected.", ids
    except Exception as e:
        from ..agent.client import describe_error
        msg = describe_error(e)
        return False, msg[:1].upper() + msg[1:] + ("" if msg.endswith(".") else "."), []
    return False, "Unknown provider.", []


class SpeechControl:
    """The speech model in use, switchable at run time (fastcu.live.parakeet.SwitchRecognizer)."""

    def __init__(self, switch, factory, log=None):
        """switch: the SwitchRecognizer the Listener holds. factory(name, values) -> a loaded recogniser (slow)."""
        self.switch, self.factory, self.log = switch, factory, log or (lambda s: None)
        self.loading: str | None = None
        self.error = ""
        self.download: dict | None = None       # a first-time download in flight: {"done", "total", "started"}
        self.lock = threading.Lock()
        try:
            self._takes_progress = "progress" in inspect.signature(factory).parameters
        except (TypeError, ValueError):
            self._takes_progress = False

    def download_state(self) -> dict | None:
        with self.lock:
            d = dict(self.download) if self.download else None
        if not d or not d["total"]:
            return None
        from ..live.parakeet import download_text
        elapsed = time.monotonic() - d["started"]
        return {"done": d["done"], "total": d["total"], "fraction": round(min(d["done"] / d["total"], 1.0), 4),
                "text": download_text(d["done"], d["total"], elapsed)}

    def current(self) -> str:
        nxt = getattr(self.switch, "next", None)
        return nxt[1] if nxt else self.switch.name

    def select(self, name: str, values: dict, on_change=None, run_async=None, on_progress=None) -> None:
        """on_progress(): called (throttled to ~2 a second) while a first-time download moves."""
        if name == self.current() and not self.loading:
            return
        if name in getattr(self.switch, "loaded", {}):
            self.switch.switch(self.switch.loaded[name], name)
            self.error = ""
            self.log(f"voice: speech model {name} (from the next thing you say)")
            return
        with self.lock:
            self.loading, self.error, self.download = name, "", None
        last = [0.0]

        def progress(done: int, total: int) -> None:
            with self.lock:
                if self.download is None:
                    self.download = {"done": 0, "total": 0, "started": time.monotonic()}
                self.download.update(done=int(done), total=int(total))
            now = time.monotonic()
            if on_progress and (now - last[0] >= 0.5 or done >= total):
                last[0] = now
                on_progress()

        def run():
            try:
                rec = self.factory(name, values, progress=progress) if self._takes_progress else self.factory(name, values)
                self.switch.switch(rec, name)
                self.log(f"voice: speech model {name} loaded (from the next thing you say)")
                err = ""
            except Exception as e:
                err = str(e)
                self.log(f"voice: could not load {name}: {err}")
            with self.lock:
                self.loading, self.error, self.download = None, err, None
            if on_change:
                on_change()
        (run_async or (lambda fn: threading.Thread(target=fn, daemon=True).start()))(run)
