"""The engine side of the interface: session records -> interface events, interface commands -> session input.

    tr = Translator(emit)                           # emit(event dict), thread-safe
    big = ObservedBig(big, tr)                      # "thinking" while a 2B call is in flight
    sess = Session(policy(big), ..., observer=tr)   # every trace record goes through tr
    eng = Engine(sess, tr); eng.start()             # the session on a worker thread
    eng.command({"v": 1, "cmd": "word", "text": "open"})

Why a translator and not events built in the session: the session's trace calls are already the complete,
ordered list of what happens (capture, decision, fire, plan, confirm, result, typing, hand-off, stop, end);
the interface needs more than they say (labels, the target's rectangle from the capture's sidecar fields,
which state to show), and none of that belongs in the session. So the session only hands its records (and
each heard word and the confirmation question) to an optional observer, and everything about the
interface is here.

Threads: the translator is called from the session's thread, and from the 2B worker (ObservedBig) in async
mode; one lock orders its events. Engine.command is called from the interface's thread (AppKit main
thread on the Mac); it only puts things into queues.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback

from ..schema import HANDOFF, NONE
from . import events as E
from . import labels as L

END_FLOOR_WHO = "2b:end-floor"           # fastcu.whenbig.END_FLOOR_WHO (not imported: keeps fastcu.ui light)
LOCAL_NOTE = "This needs an online model. Turn on hand-off in Settings."   # fastcu.agent.handoff.LOCAL_NOTE (same reason)
AGENT_RING = 14.0                        # points: the ring around an agent's click point (a 28 x 28 square)


class Translator:
    """Session records (fastcu.live.session observer) -> schema events (fastcu.ui.events)."""

    def __init__(self, emit, clock=time.monotonic, mode: str = "show", source: str = "live"):
        self.emit_fn, self.clock = emit, clock
        self.t0 = clock()
        self.mode, self.source = mode, source
        self.lock = threading.RLock()
        self.state = "idle"
        self.listening = False
        self.big_inflight = 0
        self.acting = self.typing = self.confirming = self.handed_off = False
        self.in_command = False
        self.n_action = self.n_confirm = 0
        self.words: list[str] = []
        self.shown = 0                           # how many word places the line has in this command
        self.step = -1
        self.fire: dict | None = None
        self.decision: dict | None = None
        self.cur_action: int | None = None
        self.cur_candidate: str | None = None
        self.typing_action: int | None = None
        self.typing_candidate: str | None = None
        self.typed = ""
        self.actions: dict[int, dict] = {}
        self.pending_confirm: int | None = None
        self.stop_reason: str | None = None
        self.stopping = False                    # Engine.stop: shown at once, until the session drops the command
        self.on_stop_record = None               # Engine: called when the session has dropped the command
        self.errors = 0
        self.agent: str | None = None            # the online agent is running: "show" | "act"
        self.agent_label = ""
        self.handoff_status: dict | None = None  # Engine with a hand-off controller: the last handoff_mode event
        self.voice: bool | None = None           # Engine: is a microphone attached (hello says so; None: not said)

    # -- output
    def emit(self, type_: str, **fields) -> dict:
        with self.lock:
            e = E.event(type_, self.clock() - self.t0, **fields)
            self.emit_fn(e)
            return e

    def hello(self) -> None:
        with self.lock:
            self.emit("hello", mode=self.mode, engine="fastcu", source=self.source,
                      **({} if self.voice is None else {"voice": self.voice}))
            self.emit("state", state=self.state, prev=None)
            if self.handoff_status is not None:
                self.emit("handoff_mode", **self.handoff_status)

    def set_handoff(self, status: dict, quiet: bool = False) -> None:
        """The hand-off mode changed (or was asked to): the HUD's Local only / Online indicator.
        quiet: a change made in Settings (the capsule says nothing about it: owner, 12-17)."""
        with self.lock:
            self.handoff_status = {k: status[k] for k in ("mode", "available", "label", "why")}
            self.emit("handoff_mode", **self.handoff_status, **({"quiet": True} if quiet else {}))

    def set_mode(self, mode: str, pending: bool = False) -> None:
        with self.lock:
            if not pending:
                self.mode = mode
            self.emit("mode", mode=mode, pending=pending)

    def set_listening(self, on: bool) -> None:
        with self.lock:
            self.listening = on
            self._state()

    def level(self, x: float) -> None:
        """The microphone's level (0..1) while listening: the orb follows it. Nothing when not listening."""
        if self.listening:
            self.emit("level", level=round(min(1.0, max(0.0, float(x))), 3))

    def big(self, delta: int) -> None:
        """ObservedBig: a 2B call started (+1) or ended (-1)."""
        with self.lock:
            self.big_inflight = max(0, self.big_inflight + delta)
            self._state()

    def _state(self, force: str | None = None) -> None:
        if self.stopping and force is None:
            force = "stopped"
        s = force or ("confirming" if self.confirming else "acting" if (self.acting or self.agent == "act")
                      else "typing" if self.typing
                      else "thinking" if (self.big_inflight or self.agent == "show") else "handed_off" if self.handed_off
                      else "listening" if (self.in_command or self.listening) else "idle")
        if s != self.state:
            prev, self.state = self.state, s
            self.emit("state", state=s, prev=prev)

    # -- the session's observer
    def __call__(self, rec: dict, session) -> None:
        with self.lock:
            try:
                getattr(self, "_on_" + rec.get("event", ""), lambda r, s: None)(rec, session)
            except Exception as e:               # the interface must never take the session down
                self.errors += 1
                self.emit("error", where=f"ui:{rec.get('event')}", message=f"{type(e).__name__}: {e}")
            self._state()

    def _start_command(self) -> None:
        if not self.in_command:
            self.in_command = True
            self.words, self.step, self.shown = [], -1, 0
            self.emit("command", phase="start")

    def _on_heard(self, rec, s) -> None:
        self._start_command()
        self.words.append(rec["word"])
        i = len(self.words) - 1
        self.emit("word", i=i, text=rec["word"], revised=i < self.shown)   # a place the line already has: replaced
        self.shown = max(self.shown, i + 1)

    def _on_revise(self, rec, s) -> None:
        """The final reading replaces the words after the first `keep` (fastcu.live.session.Session.revise):
        they are heard again right after this, and written over the ones on the line."""
        self._start_command()
        self.words = self.words[:max(0, int(rec.get("keep", 0)))]

    def _on_revise_done(self, rec, s) -> None:
        for i in range(len(self.words), self.shown):         # the final reading is shorter: the rest goes blank
            self.emit("word", i=i, text="", revised=True)

    def _on_capture(self, rec, s) -> None:
        self._start_command()
        self.step += 1
        tm = rec.get("timings_ms") or {}
        ms = tm.get("capture_total")
        if ms is not None and tm.get("encode") is not None:
            ms += tm["encode"]
        self.emit("step", step=self.step, app=(rec.get("front") or {}).get("name"),
                  candidates=len((rec.get("context") or {}).get("candidates") or []),
                  capture_ms=None if ms is None else round(float(ms), 1), rescreen=bool(rec.get("rescreen")))

    def _on_decision(self, rec, s) -> None:
        self.decision = rec
        if not rec.get("terminal") or rec.get("held"):
            return                               # held: the command goes on (session._hold_none / _rejoin)
        if rec["answer"] == HANDOFF:
            self.handed_off = True
        elif rec["answer"] == NONE:
            ignored = rec.get("who") == END_FLOOR_WHO
            pend = rec.get("pending") or ""
            self.emit("result", action=None, status="ignored" if ignored else "none",
                      label=f"“{pend}” is not a command" if ignored else f"Nothing here does “{pend}”",
                      why="not a command" if ignored else "no matching action on this screen", reason="", ms=0.0)

    def _word_indices(self, pending: str) -> tuple[list[int], int | None]:
        """The command's word indices of the step's words (matched backwards from the latest heard word)."""
        pend = pending.split()
        if not pend:
            return [], None
        j = len(self.words) - 1
        while j >= 0 and self.words[j] != pend[-1]:
            j -= 1
        if j < 0:
            return [], None
        idx = [j]
        k = len(pend) - 2
        while k >= 0 and idx[0] - 1 >= 0 and self.words[idx[0] - 1] == pend[k]:
            idx.insert(0, idx[0] - 1)
            k -= 1
        return idx, j

    def _new_action(self, s, cid: str, slots: dict | None, fire: dict | None, pending: str,
                    reuse: int | None = None, label=None) -> int:
        screen = s.screen
        c = screen.candidate(cid) if screen is not None else None
        ex = (screen.extras.get(cid) or {}) if screen is not None else {}
        kind, text = (c.kind, c.text) if c else ("unknown", cid)
        present, past, would = L.labels(kind, cid, text, c.detail if c else "", slots, c.app if c else "")
        if label and len(label) == 2 and all(label):     # a memory rule's own words ("Start a draft to Sam")
            present, past = str(label[0]), str(label[1])
            would = "Would " + present[:1].lower() + present[1:]
        rect = ex.get("frame") if kind in ("element", "menu") else None
        if rect is not None and (len(rect) != 4 or rect[2] <= 0 or rect[3] <= 0):
            rect = None
        words, trig = self._word_indices(pending)
        aid = reuse if reuse is not None else self.n_action + 1
        self.n_action = max(self.n_action, aid)
        app = (c.app if c and c.app else None) or (text if kind == "app" else (screen.front.get("name") if screen else None))
        a = dict(id=aid, candidate=cid, kind=kind, tier=c.tier if c else None, label=present, past=past, would=would,
                 app=app, rect=[float(x) for x in rect] if rect else None, words=words, trigger=trig,
                 own=bool(fire and fire.get("own")), end_signal=(fire or {}).get("end_signal"),
                 who=(fire or {}).get("who") or (self.decision or {}).get("who"),
                 mode="show" if s.dry_run else "act")
        self.actions[aid] = a
        self.emit("action", **a)
        return aid

    def _on_fire(self, rec, s) -> None:
        self.fire = rec
        if self.typing_action is not None and rec.get("candidate") == self.typing_candidate:
            self.emit("timing", action=self.typing_action, word_to_action_ms=rec.get("word_to_action_ms"),
                      own=bool(rec.get("own")))

    def _on_plan(self, rec, s) -> None:
        cid = rec["candidate"]
        fire = self.fire if self.fire and self.fire.get("candidate") == cid else None
        pending = (self.decision or {}).get("pending") or ""
        reuse = self.typing_action if (self.typing_candidate == cid and self.typing_action is not None) else None
        self.cur_action = self._new_action(s, cid, rec.get("slots"), fire, pending, reuse, rec.get("label"))
        self.cur_candidate = cid
        if reuse is not None:                    # preview typing: the one-shot route at commit is the same action
            self.typing_action = self.typing_candidate = None
        if fire is not None:
            self.emit("timing", action=self.cur_action, word_to_action_ms=fire.get("word_to_action_ms"),
                      own=bool(fire.get("own")))
        self.fire = None
        self.acting = True

    def _on_ask(self, rec, s) -> None:
        aid = self.cur_action if self.cur_candidate == rec.get("candidate") else self.typing_action
        a = self.actions.get(aid) or {}
        self.n_confirm += 1
        asked = bool(rec.get("asked"))
        self.emit("confirm", id=self.n_confirm, action=aid, what=a.get("label") or rec.get("what") or "",
                  text=rec.get("text"), reason=L.confirm_reason(rec.get("reason") or ""), asked=asked)
        if asked:
            self.pending_confirm = self.n_confirm
            self.confirming = True

    def _on_confirm(self, rec, s) -> None:
        if self.pending_confirm is not None:
            self.emit("confirm_result", id=self.pending_confirm, answer="yes" if rec.get("answer") else "no")
        self.pending_confirm = None
        self.confirming = False

    def _on_result(self, rec, s) -> None:
        live = str(rec.get("what") or "").startswith("live text")
        aid = self.typing_action if (live and self.typing_action is not None) else self.cur_action
        if aid is None:                          # a declined live-text commit has no plan of its own
            aid = self.typing_action
        a = self.actions.get(aid) or {}
        st = rec.get("status") or "failed"
        reason = rec.get("reason") or ""
        if reason.startswith(STOPPED_PREFIX):  # the stop gate: asked for after a stop, not done
            label = "Stopped, not done: " + a.get("label", "the action")
        elif st == "done":
            label = a.get("past", "Done")
        elif st == "dry_run":
            label = a.get("would", "Would do it")
        elif st == "declined":
            label = "Cancelled: " + _lower(a.get("label", "the action"))
        elif st == "unsupported":
            label = "Can’t " + _lower(a.get("label", "do that")) + " yet"
        else:
            label = "Couldn’t " + _lower(a.get("label", "do that"))
        why = "you stopped it" if reason.startswith(STOPPED_PREFIX) else \
            L.short_reason(st, reason) if st not in ("done", "dry_run") else ""
        self.emit("result", action=aid, status=st, label=label, why=why, reason=reason,
                  ms=float(rec.get("ms") or 0.0))
        if live:
            self.typing_action = self.typing_candidate = None
            self.typing = False
        self.cur_action = self.cur_candidate = None
        self.acting = False

    def _on_stale(self, rec, s) -> None:
        self.emit("result", action=self.cur_action, status="stale", label="The screen changed: deciding again",
                  why="the screen changed", reason="the front app is not the captured one", ms=0.0)
        self.cur_action = self.cur_candidate = None
        self.acting = False

    def _on_typing(self, rec, s) -> None:
        phase = rec["phase"]
        lt = s.live
        if phase == "start":
            pending = (self.decision or {}).get("pending") or ""
            cid = rec["candidate"]
            self.typing_candidate = cid
            self.typing_action = self._new_action(s, cid, None, None, pending)
            self.typed = ""
            self.typing = lt is not None and lt.mode != "preview"
        aid = self.typing_action
        removed = len(self.typed) if phase == "cancel" else 0
        text = rec.get("text") or ""
        if phase in ("start", "update", "commit"):
            self.typed = text
        target = lt.what if lt is not None else ""
        enter = bool(lt is not None and lt.form.enter)
        mode = lt.mode if lt is not None else "type"
        self.emit("typing", action=aid, phase=phase, text=text if phase != "cancel" else "", target=target,
                  enter=enter, live=mode if mode in ("type", "reissue", "preview") else "type", removed=removed,
                  reason=rec.get("reason") or "")
        if phase == "commit" and rec.get("status") == "failed":
            self.emit("result", action=aid, status="failed", label="Not entered", why=L.short_reason("failed",
                      rec.get("reason") or ""), reason=rec.get("reason") or "", ms=0.0)
            self.typing_action = self.typing_candidate = None
            self.typing = False
        elif phase in ("cancel", "stop"):
            if phase == "cancel":
                self.typing_action = self.typing_candidate = None
            self.typing = False
            self.typed = ""

    def _on_handoff(self, rec, s) -> None:
        self.handed_off = True
        online = rec.get("route") == "online"
        self.emit("handoff", text=rec.get("text") or "", connected=online, route="online" if online else "local",
                  note="" if online else LOCAL_NOTE)

    # -- the online agent (fastcu.agent.loop records)
    def _on_agent(self, rec, s) -> None:
        phase = rec.get("phase")
        if phase == "start":
            self.agent = rec.get("mode") or ("show" if s.dry_run else "act")
            self.agent_label = rec.get("label") or rec.get("model") or ""
        if phase not in ("start", "plan", "end"):
            return                               # "call": per model call, numbers for the trace only
        mode = rec.get("mode") or self.agent or ("show" if s.dry_run else "act")
        self.emit("agent", phase=phase, label=self.agent_label, mode=mode if mode in E.MODES else "show",
                  text=str(rec.get("text") or ""), status=rec.get("status") if phase == "end" else None,
                  steps=int(rec.get("steps") or 0), calls=int(rec.get("calls") or 0),
                  input_tokens=int(rec.get("input_tokens") or 0) + int(rec.get("cache_read_tokens") or 0)
                  + int(rec.get("cache_write_tokens") or 0),
                  output_tokens=int(rec.get("output_tokens") or 0))
        if phase == "end":
            self.agent = None
            self.acting = False

    def _on_agent_action(self, rec, s) -> None:
        p = rec.get("point")
        rect = [float(p[0]) - AGENT_RING, float(p[1]) - AGENT_RING, 2 * AGENT_RING, 2 * AGENT_RING] if p else None
        self.n_action += 1
        aid = self.n_action
        a = dict(id=aid, candidate=rec.get("candidate") or f"agent:{rec.get('n')}", kind="agent", tier=None,
                 label=rec.get("label") or "", past=rec.get("past") or "", would=rec.get("would") or "",
                 app=rec.get("app"), rect=rect, words=[], trigger=None, own=False, end_signal=None, who="agent",
                 mode="show" if s.dry_run else "act")
        self.actions[aid] = a
        self.emit("action", **a)
        self.cur_action, self.cur_candidate = aid, a["candidate"]
        self.acting = True

    def _on_agent_result(self, rec, s) -> None:
        self._on_result({"status": rec.get("status"), "reason": rec.get("reason") or "", "ms": rec.get("ms") or 0.0,
                         "what": ""}, s)

    def _on_memory(self, rec, s) -> None:
        """A "remember ..." / "forget ..." command was taken by the memory file: one line says what it did."""
        self.emit("note", text=str(rec.get("text") or ""), sub=str(rec.get("sub") or ""),
                  tone="" if rec.get("ok") else "warn")

    def _on_stop(self, rec, s) -> None:
        self.confirming = self.acting = self.typing = False
        self.pending_confirm = None
        self.stopping = False
        self._state(force="stopped")
        if self.on_stop_record is not None:
            self.on_stop_record()

    def stop_requested(self) -> None:
        """Engine.stop (the interface's thread): show "stopped" now, before the session gets to the stop."""
        with self.lock:
            self.stopping = True
            self._state()

    def _on_end(self, rec, s) -> None:
        stopped = bool(rec.get("stopped"))
        self.emit("command", phase="end", utterance=rec.get("utterance") or "", stopped=stopped)
        self.in_command = self.handed_off = self.acting = self.typing = self.confirming = False
        self.agent = None
        self.typing_action = self.typing_candidate = self.cur_action = self.cur_candidate = None
        self.fire = self.decision = None
        self.stop_reason = None

    def _on_error(self, rec, s) -> None:
        self.emit("error", where=str(rec.get("where") or "engine"), message=str(rec.get("error") or ""))


def _lower(s: str) -> str:
    return s[:1].lower() + s[1:] if s[1:2].islower() or len(s) < 2 else s


STOPPED_PREFIX = "Stopped: "


class Stopped(Exception):
    """Raised by GatedOps for an input event asked for after a stop (Hands turns it into a FAILED result)."""


class StopGate:
    """What makes "stop" honest while something is in flight (the session only sees the stop at its next event).

    `close(why)` (Engine.stop, from the interface's thread) takes effect at once: from then on no action runs
    (GatedHands answers every execute / live call with a FAILED "Stopped: <why>" result without running it),
    typing stops before its next batch of at most 20 UTF-16 units and Delete presses before their next batch of
    10 (GatedOps), a confirmation asked meanwhile is a no (Engine._ask), and a 2B answer that comes back in the
    meantime can still be decided on but whatever it decides is not done. Nothing is typed OR deleted after a
    stop: what fastcu already typed is left where it is (deleting it could eat keys the person is typing).
    `open()` runs when the session has dropped the command (its "stop" record): the next command acts again."""

    def __init__(self):
        self._closed = threading.Event()
        self.why = ""

    def close(self, why: str) -> None:
        self.why = why
        self._closed.set()

    def open(self) -> None:
        self._closed.clear()

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def check(self) -> None:
        if self._closed.is_set():
            raise Stopped(self.why or "stop")

    def result(self, candidate_id: str, kind: str, what: str):
        from ..live import hands as H
        return H.Result(H.FAILED, candidate_id, kind, what, reason=STOPPED_PREFIX + (self.why or "stop"))


class GatedOps:
    """MacOps behind the gate: every call that posts input or changes something checks it first; reading
    passes through. type_text / backspace are cut into batches so that a stop lands between two of them."""

    ACTING = ("perform", "set_attr", "activate", "run", "osascript", "click", "key", "media_key",
              "mouse_click", "mouse_move", "scroll")     # the last three: the online agent (fastcu.agent)

    def __init__(self, ops, gate: StopGate, text_units: int = 20, delete_batch: int = 10):
        self._ops, self._gate = ops, gate
        self.text_units, self.delete_batch = text_units, delete_batch
        self.before_keys = None                  # the Mac shell: give the keyboard back to the front app first

    def __getattr__(self, name):
        fn = getattr(self._ops, name)
        if name in GatedOps.ACTING:
            def gated(*a, **k):
                self._gate.check()
                if name == "key":
                    self._keys()
                return fn(*a, **k)
            return gated
        return fn

    def _keys(self) -> None:
        if self.before_keys is not None:
            self.before_keys()

    def type_text(self, text: str) -> None:
        from ..live.macos import utf16_chunks
        for chunk in utf16_chunks(text, self.text_units):
            self._gate.check()
            self._keys()
            self._ops.type_text(chunk)

    def backspace(self, n: int) -> None:
        while n > 0:
            self._gate.check()
            self._keys()
            k = min(n, self.delete_batch)
            self._ops.backspace(k)
            n -= k


class GatedHands:
    """Hands behind the gate: after a stop, execute and the live-text calls return "Stopped" without running."""

    def __init__(self, hands, gate: StopGate):
        self._hands, self._gate = hands, gate
        if not isinstance(hands.ops, GatedOps):
            hands.ops = GatedOps(hands.ops, gate)

    def __getattr__(self, name):
        return getattr(self._hands, name)

    def __setattr__(self, name, value):
        # a flag set on the hands (goal mode's `goal_steps`) belongs to the hands that act: set on this wrapper,
        # it never reached Hands._route, so in the app goal steps ran without goal mode's typing fallbacks
        # (Gmail in Aside, owner's Mac 12-18) while the practice Mac (no wrapper) had them
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._hands, name, value)

    def execute(self, plan, dry_run: bool = True):
        if self._gate.closed:
            return self._gate.result(plan.candidate_id, plan.kind, plan.what)
        return self._hands.execute(plan, dry_run=dry_run)

    def _live(self, name, lt, *a, dry_run: bool = True):
        if self._gate.closed:
            return self._gate.result(lt.candidate_id, "route", f"[{name}] {lt.what}")
        return getattr(self._hands, name)(lt, *a, dry_run=dry_run)

    def live_begin(self, lt, dry_run: bool = True):
        return self._live("live_begin", lt, dry_run=dry_run)

    def live_update(self, lt, text: str, dry_run: bool = True):
        return self._live("live_update", lt, text, dry_run=dry_run)

    def live_commit(self, lt, dry_run: bool = True):
        return self._live("live_commit", lt, dry_run=dry_run)

    def live_cancel(self, lt, dry_run: bool = True):
        return self._live("live_cancel", lt, dry_run=dry_run)


REWARM_S = 30.0          # a 2B unused this long is warmed up again when listening starts


class ObservedBig:
    """The 2B behind the policy, telling the translator when a call is in flight (the "thinking" state).
    `rewarm()` (when listening starts): if the 2B has not run for REWARM_S, one warm-up call in the background,
    so that the first real call does not pay for weights macOS paged out meanwhile (on the Mac: a call after
    a quiet spell took up to 12.5 s instead of ~0.3 s). Calls are serialized: a real call waits for it."""

    def __init__(self, big, translator: Translator):
        self._big, self._tr = big, translator
        self._lock = threading.Lock()
        self.last_t = time.monotonic()
        self.rewarms: list[float] = []           # ms of each background warm-up

    def score(self, context, pending, shortlist=None):
        self._tr.big(+1)
        try:
            with self._lock:
                return self._big.score(context, pending, shortlist)
        finally:
            self.last_t = time.monotonic()
            self._tr.big(-1)

    def rewarm(self, older_than: float = REWARM_S) -> bool:
        if not hasattr(self._big, "warm_up") or time.monotonic() - self.last_t < older_than or self._lock.locked():
            return False

        def run():
            with self._lock:
                t = time.perf_counter()
                try:
                    self._big.warm_up()
                except Exception:
                    return
                self.rewarms.append(round((time.perf_counter() - t) * 1000, 1))
                self.last_t = time.monotonic()
        threading.Thread(target=run, name="fastcu-rewarm", daemon=True).start()
        return True

    def keep_warm(self, every: float, stopped=None) -> threading.Thread | None:
        """While nobody talks: a warm-up whenever the 2B has not run for `every` seconds, so that macOS does
        not page its weights out (on the Mac under memory pressure: the first call after 5 min idle took
        0.9 s, after 15 min 7.8 s, instead of ~0.27 s). `stopped()` -> True ends it. every <= 0: off."""
        if every <= 0 or not hasattr(self._big, "warm_up"):
            return None

        def loop():
            while not (stopped and stopped()):
                time.sleep(min(every, 30.0))
                if not (stopped and stopped()):
                    self.rewarm(older_than=every)
        t = threading.Thread(target=loop, name="fastcu-keep-warm", daemon=True)
        t.start()
        return t

    def __getattr__(self, name):
        return getattr(self._big, name)


class Engine:
    """One Session on a worker thread, fed from an input queue: typed words from the capsule, the voice
    source while listening, stop. Commands arrive from the interface's thread (`command`)."""

    def __init__(self, session, translator: Translator, voice=None, idle_wait_s: float = 10.0, gate: bool = True,
                 screen_off=None):
        from ..live.speech import END, STOP, WORD, WordEvent
        self._WE, self._WORD, self._END, self._STOP = WordEvent, WORD, END, STOP
        self.session, self.tr, self.voice = session, translator, voice
        self.inbox: queue.Queue = queue.Queue()
        self.answers: queue.Queue = queue.Queue()
        self.pending_mode: str | None = None
        self.idle_wait_s = idle_wait_s
        self.thread: threading.Thread | None = None
        self._voice_thread: threading.Thread | None = None
        self._utterance_open = False
        self._drain = None                       # set while a listen(False, flush=True) lets the last words through
        self._vlock = threading.Lock()           # listening on / off against the voice thread's own end
        self._voice_running = False              # the voice thread is there (it reopens the microphone itself)
        self._primed = False                     # prime(): the microphone is open ahead of listening
        self._held = False                       # the listening that is on came from the hold keys
        self.closed = False
        self.screen_off = screen_off             # () -> "the screen is locked" | "the display is asleep" | ""
        self.listen_at_start = False             # --ui-listen
        self.keep_warm_s = 0.0                   # --ui-keep-warm: the 2B is warmed up when quiet this long
        session.ask = self._ask
        self.tr.mode = "show" if session.dry_run else "act"
        self.tr.voice = voice is not None
        if voice is not None and hasattr(voice, "on_level"):
            voice.on_level = self.tr.level       # the voice thread: one level event per audio block (80 ms)
        self.gate = StopGate()                   # stop takes effect at once (StopGate), not only at the next event
        self.ops = None                          # GatedOps (the shell hooks before_keys into it)
        if gate:
            session.hands = GatedHands(session.hands, self.gate)
            self.ops = session.hands.ops
        self.tr.on_stop_record = self.gate.open
        if gate:
            session.stop_gate = self.gate        # the online agent checks it between its actions
        ho = getattr(session, "handoff_ctl", None)
        if ho is not None:
            self.tr.handoff_status = {k: v for k, v in ho.status().items()}

    # -- the session's input
    def _idle(self) -> bool:
        s = self.session
        return s.policy.context is None and not s.words and s.live is None and not s.ending

    def events(self):
        """The session's word source (runs on the session's thread in sync mode, on its reader thread in async)."""
        at_start = True
        while True:
            ev = self.inbox.get()
            if ev is None:
                return
            if ev.kind == self._WORD and at_start and self.pending_mode is not None:
                t = time.monotonic()
                while not self._idle() and time.monotonic() - t < self.idle_wait_s:
                    time.sleep(0.02)
                if self._idle():
                    self._apply_mode()
            at_start = ev.kind in (self._END, self._STOP)
            yield ev

    def _apply_mode(self) -> None:
        mode, self.pending_mode = self.pending_mode, None
        self.session.dry_run = mode != "act"
        self.tr.set_mode(mode)

    def _ask(self, q: str) -> bool:
        """Sync confirmation: wait for the interface's yes / no (never a timer). Async sessions answer with the
        next word instead (Session._ask), which `command` provides."""
        while not self.answers.empty():
            self.answers.get_nowait()
        if self.gate.closed:                     # stopped before the question: no
            return False
        return bool(self.answers.get())

    # -- commands from the interface
    def command(self, c: dict) -> None:
        E.validate_command(c)
        name = c["cmd"]
        if name == "ready":
            self.tr.hello()
        elif name == "word":
            for w in str(c["text"]).split():
                self.inbox.put(self._WE(self._WORD, w))
        elif name == "end":
            self.inbox.put(self._WE(self._END))
        elif name == "stop":
            self.stop("stop")
        elif name == "confirm":
            if self.tr.pending_confirm is None or c["id"] != self.tr.pending_confirm:
                return                           # an answer to a question no longer asked
            yes = c["answer"] == "yes"
            if self.session.asynchronous:
                self.inbox.put(self._WE(self._WORD, "yes" if yes else "no"))
                self.inbox.put(self._WE(self._END))
            else:
                self.answers.put(yes)
        elif name == "mode":
            if c["mode"] == self.tr.mode and self.pending_mode is None:
                return
            self.pending_mode = c["mode"]
            if self._idle() and self.inbox.empty():
                self._apply_mode()
            else:
                self.tr.set_mode(c["mode"], pending=True)
        elif name == "listen":
            self.listen(c["on"])
        elif name == "handoff_mode":
            ho = getattr(self.session, "handoff_ctl", None)
            if ho is None:
                self.tr.set_handoff({"mode": "local", "available": False, "label": "",
                                     "why": "the online hand-off is not set up in this run"})
            else:
                self.tr.set_handoff(ho.set_mode(c["mode"]))
        # "layout" and "focus" are for the shell (its panel's size and key focus); nothing to do here

    def stop(self, why: str = "stop") -> None:
        """Stop everything: nothing more is done from now on (StopGate), a pending confirmation is a no, the
        HUD shows "stopped" at once, then the session drops what is pending at its next event."""
        self.gate.close(why)
        self.tr.stop_reason = why
        self.tr.stop_requested()
        if self.tr.listening:
            self.listen(False)                   # stop means stop listening too
        if self.tr.pending_confirm is not None and not self.session.asynchronous:
            self.answers.put(False)
        self.inbox.put(self._WE(self._STOP))

    def listen(self, on: bool, flush: bool = False, tail_s: float = 0.0, held: bool = False) -> None:
        """Listening on / off. `flush` (with `on` False; the hold key was let go): the command ends here, so the
        microphone closes after `tail_s`, the words the recogniser still holds are let through, the command
        ends and only then listening goes off. A plain listen(False) drops what was still held. `held` (with
        `on`; the hold keys): the speaker is talking NOW, so the recogniser starts on the first block of audio
        instead of waiting for the level detector to find speech."""
        why = self.screen_off() if on and self.screen_off is not None else ""
        if why:                                  # nothing could be done anyway (fastcu.live.macos.ScreenLocked)
            self.tr.emit("error", where="ui:screen", message=f"Not listening: {why}")
            return
        if on:                                   # weights paged out while it was quiet: page them in now
            rewarm = getattr(getattr(self.session.policy, "big", None), "rewarm", None)
            if rewarm is not None:
                rewarm()
        if self.voice is None:
            self.tr.set_listening(on)            # typed input only: the state shows it, nothing else changes
            return
        audio = getattr(self.voice, "audio", None)
        with self._vlock:
            if (not on and flush and self.tr.listening and audio is not None and hasattr(audio, "close")
                    and self._voice_running):
                self._drain = token = object()

                def end():
                    with self._vlock:
                        if self._drain is token:     # not listening again meanwhile, not stopped another way
                            audio.close()            # the voice loop ends: held words, `end`, then listening off
                if tail_s > 0:
                    t = threading.Timer(tail_s, end)
                    t.daemon = True
                    t.start()
                else:
                    self._drain = token
                    audio.close()
                return
            self._drain = None
            self._primed = False
            if not on and self._utterance_open:
                self.inbox.put(self._WE(self._END))
                self._utterance_open = False
            self.tr.set_listening(on)
            if not on:
                # the microphone is closed while not listening (macOS's orange indicator goes away); the voice
                # thread ends within a block or two, and the next listen opens it again
                if audio is not None and hasattr(audio, "close"):
                    audio.close()
                return
            self._held = bool(held)
            self.session.held_listen = self._held   # the release ends the command: no pause is held open
            fn = getattr(getattr(self.voice, "listener", None), "begin" if held else "unhold", None)
            if fn is not None:                   # held: starts at once, ends at the release; else: at a pause
                fn()
            if not self._voice_running:
                # (a voice thread that is still closing the microphone sees `listening` at its end and opens
                # it again itself: a hold that follows a release at once is never lost, and nothing waits here)
                if audio is not None and hasattr(audio, "closed"):
                    audio.closed = False
                self._voice_running = True
                self._voice_thread = threading.Thread(target=self._voice_main, name="fastcu-voice", daemon=True)
                self._voice_thread.start()

    def prime(self) -> None:
        """Open the microphone ahead of listening (the hold keys just went down; whether it is a hold or a
        shortcut is known a moment later). Nothing heard is passed on until listen(True), and unprime() closes
        the microphone again if it was a shortcut. The time the microphone takes to open (about 0.2 s) then
        runs during the hold's short wait instead of after it, and the listener's lead-in keeps what was said
        meanwhile."""
        if self.voice is None or self.closed or (self.screen_off is not None and self.screen_off()):
            return
        audio = getattr(self.voice, "audio", None)
        with self._vlock:
            if self.tr.listening or self._voice_running or audio is None or not hasattr(audio, "closed"):
                return
            audio.closed = False
            self._primed = self._voice_running = True
            self._voice_thread = threading.Thread(target=self._voice_main, name="fastcu-voice", daemon=True)
            self._voice_thread.start()

    def unprime(self) -> None:
        """It was not a hold: the microphone opened by prime() closes, and what it heard is dropped (it is not
        kept by --voice-save either)."""
        audio = getattr(self.voice, "audio", None)
        with self._vlock:
            if self._primed and not self.tr.listening and audio is not None and hasattr(audio, "close"):
                drop = getattr(getattr(self.voice, "recordings", None), "drop", None)
                if drop is not None:
                    drop()
                audio.close()
            self._primed = False

    def _voice_main(self) -> None:
        """The voice thread: one pass per opening of the microphone, again while listening is (back) on."""
        audio = getattr(self.voice, "audio", None)
        try:
            while True:
                self._voice_loop()
                with self._vlock:
                    if self._drain is not None and not self.closed:  # listen(False, flush=True): the command is over
                        self._drain = None
                        if self._utterance_open:
                            self.inbox.put(self._WE(self._END))
                            self._utterance_open = False
                        self.tr.set_listening(False)
                    again = (self.tr.listening and not self.closed and audio is not None
                             and getattr(audio, "closed", False))
                    if not again:
                        self._voice_running = False
                        return
                    audio.closed = False                             # listening came back while it was closing
                    if self._held:
                        # ... as a hold: the close of the last opening (Listener.close) has just cleared the
                        # hold this listen(True, held=True) had set, so a pause would end the new command
                        begin = getattr(getattr(self.voice, "listener", None), "begin", None)
                        if begin is not None:
                            begin()
        except Exception as e:
            self._voice_failed(e)

    def _voice_failed(self, e: Exception) -> None:
        """The voice thread ends on an error (there is no microphone, or it does not open): listening goes off and
        the interface says why. Nothing is said when only prime() had opened it: nobody asked to listen yet."""
        from ..live.voice import VoiceUnavailable
        known = isinstance(e, VoiceUnavailable)
        with self._vlock:
            self._voice_running = self._primed = False
            self._drain = None
            if self.tr.listening and not self.closed:
                if self._utterance_open:         # half a command is dropped, not acted on
                    self.inbox.put(self._WE(self._STOP))
                    self._utterance_open = False
                self.tr.emit("error", where="ui:voice", message=str(e) if known else f"Not listening: {type(e).__name__}: {e}")
                self.tr.set_listening(False)
        if not known:
            traceback.print_exc()

    def _voice_loop(self) -> None:
        for ev in self.voice.events():
            if self.closed:
                return
            if not self.tr.listening:
                continue                         # words heard while not listening are dropped
            self._utterance_open = ev.kind == self._WORD or (self._utterance_open and ev.kind != self._END)
            self.inbox.put(ev)

    # -- running
    def start(self) -> threading.Thread:
        def run():
            try:
                self.session.run(self)
            except Exception as e:
                self.tr.emit("error", where="engine", message=f"{type(e).__name__}: {e}")
        self.thread = threading.Thread(target=run, name="fastcu-engine", daemon=True)
        self.thread.start()
        if self.listen_at_start:
            self.listen(True)
        kw = getattr(getattr(self.session.policy, "big", None), "keep_warm", None)
        if kw is not None and self.keep_warm_s > 0:
            kw(self.keep_warm_s, stopped=lambda: self.closed)
        return self.thread

    def close(self) -> None:
        self.closed = True
        self.stop("quit")
        self.inbox.put(None)
