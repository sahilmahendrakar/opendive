"""What happens on a hand-off: local (nothing is sent anywhere) or online (the agent, fastcu.agent.loop).

    ho = Handoff(settings.load(), local_only=args.local_only)
    ho.status()            # {"mode": "local" | "online", "available": bool, "label": str, "why": str}
    ho.set_mode("online")  # from the pill / the menu; stays local (and says why) without credentials
    Session(..., handoff=ho)   # the session calls ho.run(text, session) on a hand-off while ho.mode is online

Local is the default and the fallback: online needs handoff.mode = "online" (settings, or the switch for this
run), the SDK installed and credentials present, and no --local-only. Without those fastcu says so plainly and
behaves as local. Credentials are never stored or printed here; only their presence is checked (no request).
"""
from __future__ import annotations

import os

from ..settings import LOCAL, ONLINE, Settings
from . import client as C
from .loop import Agent, Outcome

LOCAL_NOTE = "This needs an online model. Turn on hand-off in Settings."


class Handoff:
    def __init__(self, settings: Settings | dict, *, local_only: bool = False, env=None, client_factory=None,
                 check=None, extra_stop=None, agent_cls=Agent):
        """client_factory() -> SDK client (default: fastcu.agent.client.make_client; tests pass a fake).
        check() -> (ok, why): can online be used (default: package + credentials, no network).
        extra_stop() -> bool: a stop besides the interface's gate (the terminal REPL: a key was pressed)."""
        self.values = dict(settings.values if isinstance(settings, Settings) else settings)
        self.env = os.environ if env is None else env
        self.local_only = local_only
        self.factory = client_factory or (lambda: C.make_client(self.values, self.env))
        self.check = check or (lambda: C.availability(self.values, self.env))
        self.extra_stop = extra_stop
        self.agent_cls = agent_cls
        self.client = None
        self.mode, self.why = LOCAL, ""
        self.startup_note = ""
        self.last: Outcome | None = None
        if self.values.get("handoff.mode") == ONLINE:
            st = self.set_mode(ONLINE)
            if st["mode"] != ONLINE:
                self.startup_note = f"online hand-off is set, but {st['why']}: hand-offs stay local (nothing is sent)"

    # -- mode
    @property
    def label(self) -> str:
        return C.label(self.values)

    def available(self) -> tuple[bool, str]:
        if self.local_only:
            return False, "--local-only is set for this run"
        return self.check()

    def status(self) -> dict:
        ok, why = self.available()
        return {"mode": self.mode, "available": bool(ok), "label": self.label, "why": "" if ok else why}

    def set_mode(self, mode: str) -> dict:
        if mode not in (LOCAL, ONLINE):
            raise ValueError(f"hand-off mode {mode!r}")
        if mode == LOCAL:
            self.mode = LOCAL
        else:
            ok, why = self.available()
            self.mode = ONLINE if ok else LOCAL
        return self.status()

    def reconfigure(self, values: dict) -> dict:
        """New settings from the settings window, for this run: provider, model, limits, ask_first, and the mode
        (online only if it can be used). The next hand-off builds a new client. Returns the status."""
        self.values.update({k: v for k, v in values.items() if k.startswith("handoff.") or k == "privacy.gateway_only"})
        self.client = None
        self.startup_note = ""
        return self.set_mode(self.values.get("handoff.mode", LOCAL))

    def provider_name(self) -> str:
        return {"anthropic": "Claude", "bedrock": "Claude on Amazon Bedrock", "openai": "OpenAI",
                "chatgpt": "ChatGPT", "vercel-gateway": "Vercel AI Gateway", "openai-bedrock": "OpenAI on Amazon Bedrock"}.get(
                    self.values.get("handoff.provider", ""), "the online model")

    # -- a hand-off
    def confirm(self, text: str, session) -> bool:
        """handoff.ask_first: one yes/no before anything of this command is sent (both online routes)."""
        if session.dry_run and self.values.get("privacy.gateway_only"):
            session.out("  [hand-off] Show me keeps this request on this Mac")
            self.last = Outcome("declined", "no cloud hand-off in Show me")
            return False
        must_ask = self.values.get("privacy.gateway_only") or self.values.get("handoff.ask_first")
        if not must_ask or session.dry_run:
            return True
        q = f"  confirm: hand this off to {self.provider_name()}? It will see your screen -- {text!r}"
        session._note("ask", candidate="handoff", what=f"Hand off to {self.provider_name()}",
                      reason="it will see your screen", text=text, asked=True)
        yes = bool(session._ask(q))
        session.trace.log("confirm", candidate="handoff", reason="ask_first", answer=yes)
        if not yes:
            session.out("  [hand-off] not sent (you said no)")
            self.last = Outcome("declined", "not sent: you said no")
        return yes

    def run(self, text: str, session, confirmed: bool = False) -> Outcome:
        dry = bool(session.dry_run)
        if not confirmed and not self.confirm(text, session):
            return self.last
        session.out(f"  [hand-off] to the online agent ({self.label}; {'Show me' if dry else 'Act'}): {text!r}")
        session.trace.log("handoff", text=text, route=ONLINE)
        try:
            if self.client is None:
                self.client = self.factory()
        except Exception as e:                           # no package / credentials / a client that cannot be built
            why = str(e) if isinstance(e, C.AgentUnavailable) else f"{type(e).__name__}: {e}"
            session.trace.log("agent", phase="start", model=C.model_id(self.values), label=self.label,
                              mode="show" if dry else "act", max_steps=0, max_seconds=0)
            session.trace.log("agent", phase="end", status="failed", text=f"cannot reach the online agent: {why}",
                              steps=0, calls=0, input_tokens=0, output_tokens=0, cache_read_tokens=0,
                              cache_write_tokens=0, seconds=0.0)
            session.out(f"  [online] failed: cannot reach the online agent: {why}")
            self.last = Outcome("failed", why)
            return self.last
        gate = getattr(session, "stop_gate", None)

        def stop() -> bool:
            return bool((gate is not None and gate.closed) or (self.extra_stop is not None and self.extra_stop()))

        hands = session.hands
        agent = self.agent_cls(self.client, C.model_id(self.values), ops=hands.ops, allow=getattr(hands, "allow", None),
                               ask=self._asker(session), log=session.trace.log, out=session.out, stop=stop,
                               max_steps=self.values.get("handoff.max_steps", 20),
                               max_seconds=self.values.get("handoff.max_seconds", 180.0), dry_run=dry, label=self.label)
        self.last = agent.run(text, transcript=" ".join(str(w) for w in session.words))
        return self.last

    @staticmethod
    def _asker(session):
        """The agent's confirmations through the session's own ask path (the REPL's y/N, the HUD's card)."""
        def ask(cid: str, what: str, reason: str, text: str | None = None) -> bool:
            q = f"  confirm: {what}" + (f" {text!r}" if text else "") + f" -- {reason}?"
            session._note("ask", candidate=cid, what=what, reason=reason, text=text, asked=not session.dry_run)
            if session.dry_run:
                session.out(q + "  (dry run: not asked)")
                return False
            yes = bool(session._ask(q))
            session.trace.log("confirm", candidate=cid, reason=reason, answer=yes)
            return yes
        return ask


def terminal_key_pressed(stream) -> bool:
    """The terminal REPL's "your input takes control back": a key is waiting on `stream` (a tty). The waiting
    characters are read and dropped. False when the stream cannot be polled."""
    try:
        import select
        fd = stream.fileno()
        got = False
        while select.select([fd], [], [], 0)[0]:
            if not os.read(fd, 64):
                break
            got = True
        return got
    except (OSError, ValueError, AttributeError):
        return False
