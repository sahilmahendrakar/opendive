"""fastcu.live.voice: commit rules, end of speech, normalisation, audio inputs and the CLI wiring, with a
scripted recognizer and synthetic audio (no network, no model, no microphone); plus one run of the real
Earlybird model on a recording, skipped when the model is not available offline."""
import io
import os
import sys
import types
import wave

import numpy as np
import pytest

from fastcu.live import __main__ as cli
from fastcu.live import voice as V
from fastcu.live.speech import END, WORD

from test_live_session import WB_BIG, WB_SMALL, Model, SlowBig, _Loaded, world  # noqa: F401 (world: fixture)

SR, STEP = V.SR, V.STEP
SAMPLE = os.path.join(os.path.dirname(__file__), "..", "results", "voice-v1", "sample-open-spotify.wav")


def tone(s, amp=0.3):
    t = np.arange(int(s * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def talk(s):
    """Speech-like: 240 ms syllables with 80 ms dips 20 dB down between them."""
    x = tone(s)
    for a in range(int(0.24 * SR), len(x), int(0.32 * SR)):
        x[a: a + STEP] *= 0.1
    return x


def quiet(s, db=-75.0, seed=0):
    return np.random.default_rng(seed).normal(0, 10 ** (db / 20), int(s * SR)).astype(np.float32)


class FakeRec:
    """Each 80 ms step fed reveals the next scripted hypothesis [(word, confidence)] of the utterance; a new
    utterance (start) takes the next script."""

    def __init__(self, *scripts):
        self.scripts, self.u, self.i, self.starts, self.fed = list(scripts), -1, 0, 0, 0

    def start(self):
        self.u, self.i, self.starts = self.u + 1, 0, self.starts + 1

    def _cur(self):
        s = self.scripts[min(self.u, len(self.scripts) - 1)]
        return s[min(self.i, len(s) - 1)] if s else []

    def feed(self, chunk):
        out = []
        for _ in range(max(1, len(chunk) // STEP)):
            out.append(self._cur())
            self.i += 1
            self.fed += 1
        return out

    def finish(self):
        s = self.scripts[min(self.u, len(self.scripts) - 1)]
        return s[-1] if s else []


def hyps(*lines):
    """'open:0.9 spot:0.4' -> [('open', 0.9), ('spot', 0.4)] per line."""
    return [[(w.split(":")[0], float(w.split(":")[1])) for w in l.split()] for l in lines]


def run_listener(rec, audio, rule="s1", eos_ms=500, **kw):
    lis = V.Listener(rec, rule, eos_ms=eos_ms, **kw)
    out = []
    for i in range(0, len(audio), STEP):
        out += lis.push(audio[i: i + STEP])
    return out + lis.close(), lis


# ------------------------------------------------------------------ normalisation

@pytest.mark.parametrize("raw,want", [
    ("Remind", ["remind"]), ("meeting.", ["meeting"]), ("Don't", ["dont"]), ("today’s", ["todays"]),
    ("Wi-Fi", ["wifi"]), ("flip-flop", ["flip", "flop"]), ("github.com", ["github", "dot", "com"]),
    ("50%", ["50", "percent"]), ("3,000", ["3000"]), ("8", ["eight"]), ("20", ["twenty"]), ("500", ["500"]),
    ("8:30", ["eight", "30"]), ("R&D", ["r", "and", "d"]), ("Spotify,", ["spotify"]), ("?", []),
    ("I'm", ["im"]), ("e-mail", ["email"]), ("2.5", ["two", "point", "five"]),
])
def test_normalize_matches_the_training_text_conventions(raw, want):
    assert V.normalize(raw) == want


def test_normalize_words_keeps_each_words_confidence():
    assert V.normalize_words([("Open", 0.9), ("github.com.", 0.5)]) == [
        ("open", 0.9), ("github", 0.5), ("dot", 0.5), ("com", 0.5)]


# ------------------------------------------------------------------ commit rules

def test_rule_parsing_presets_and_errors():
    assert V.CommitRule.parse("s2+next") == V.CommitRule(stable=2, need_next=True)
    assert V.CommitRule.parse("c0.9").conf == 0.9
    any_rule = V.CommitRule.parse("c0.9|s3")
    assert isinstance(any_rule, V.AnyRule) and any_rule.name == "c0.9|s3"
    assert V.CommitRule.parse("final") == V.CommitRule.parse(V.COMMIT_RULES["final"])
    for name in V.COMMIT_RULES:
        V.CommitRule.parse(name)
    with pytest.raises(ValueError):
        V.CommitRule.parse("soon")


def feed(c, steps, t0=0.0):
    out = []
    for i, h in enumerate(steps):
        out += [(x.word, round(x.t, 2)) for x in c.update(h, t0 + 0.08 * (i + 1))]
    return out


def test_stable_rule_waits_n_steps_and_resets_when_the_word_changes():
    steps = hyps("open:0.5", "open:0.9 spot:0.3", "open:0.9 spotify:0.6", "open:0.9 spotify:0.9",
                 "open:0.9 spotify:0.9")
    c = V.Committer("s3")
    assert feed(c, steps) == [("open", 0.24), ("spotify", 0.4)]   # spot -> spotify restarted its count


def test_next_rule_waits_for_a_later_word_and_flush_emits_the_rest():
    steps = hyps("open:0.99", "open:0.99", "open:0.99 spotify:0.99", "open:0.99 spotify:0.99")
    c = V.Committer("next")
    assert feed(c, steps) == [("open", 0.24)]
    rest = c.flush(steps[-1], 0.9)
    assert [(x.word, x.flushed) for x in rest] == [("spotify", True)]


def test_confidence_rule_emits_mid_word_and_records_a_revision():
    steps = hyps("play:0.95 my:0.92", "play:0.95 mike:0.6", "play:0.95 my:0.97 liked:0.4")
    c = V.Committer("c0.9")
    got = feed(c, steps)
    assert got == [("play", 0.08), ("my", 0.08)]
    assert c.revisions == [(1, "my", "mike")]                       # emitted, then contradicted
    assert c.committed[1].shown_t == pytest.approx(0.08)


def test_words_are_emitted_in_order_a_low_confidence_word_holds_later_ones():
    steps = hyps("remind:0.99 me:0.99 in:0.8 one:0.99", "remind:0.99 me:0.99 in:0.8 one:0.99 hour:0.99")
    assert [w for w, _ in feed(V.Committer("c0.9"), steps)] == ["remind", "me"]
    assert [w for w, _ in feed(V.Committer("c0.9|s2"), steps)] == ["remind", "me", "in", "one", "hour"]


def test_an_emitted_word_is_never_emitted_twice_and_a_shrunk_hypothesis_waits():
    c = V.Committer("s1")
    assert feed(c, hyps("open:0.9 notes:0.9")) == [("open", 0.08), ("notes", 0.08)]
    assert feed(c, hyps("open:0.9")) == []
    assert feed(c, hyps("open:0.9 notes:0.9 now:0.9")) == [("now", 0.08)]


# ------------------------------------------------------------------ end of speech

def test_energy_vad_follows_the_noise_floor():
    vad = V.EnergyVad()
    assert not any(vad(quiet(0.08, db=-65, seed=i)) for i in range(10))   # a quiet room
    assert vad(tone(0.08, amp=0.01))                                       # -43 dB: speech
    vad = V.EnergyVad()
    noisy = [vad(quiet(0.08, db=-40, seed=i)) for i in range(30)]          # a fan at -40 dB from the start
    assert not any(noisy[13:])                                             # adapted after the first second
    assert vad(tone(0.08, amp=0.1)) and not vad(tone(0.08, amp=0.01))     # -23 dB is speech, -43 dB not
    assert not V.EnergyVad()(np.zeros(STEP, np.float32))


def test_one_end_per_utterance_after_the_silence_and_words_after_it_start_a_new_one():
    rec = FakeRec(hyps("open:0.9", "open:0.9 notes:0.9"), hyps("zoom:0.9", "zoom:0.9 in:0.9"))
    audio = np.concatenate([quiet(0.4), tone(0.8), quiet(0.8), tone(0.8), quiet(1.0)])
    out, lis = run_listener(rec, audio, eos_ms=500)
    assert [(h.kind, h.text) for h in out] == [(WORD, "open"), (WORD, "notes"), (END, ""),
                                               (WORD, "zoom"), (WORD, "in"), (END, "")]
    ends = [h.t for h in out if h.kind == END]
    assert ends[0] == pytest.approx(1.2 + 0.48, abs=0.09)      # speech stopped at 1.2 s, + 480-560 ms
    assert rec.starts == 2 and lis.utterances == 2


def test_eos_ms_changes_when_the_end_comes_and_a_short_pause_does_not_split():
    rec = FakeRec(hyps("open:0.9", "open:0.9 notes:0.9"))
    audio = np.concatenate([tone(0.5), quiet(0.3), tone(0.5), quiet(1.5)])
    out, _ = run_listener(rec, audio, eos_ms=500)
    assert [h.kind for h in out].count(END) == 1
    out, _ = run_listener(FakeRec(hyps("open:0.9")), audio, eos_ms=200)
    assert [h.kind for h in out].count(END) == 2                # 200 ms: the 300 ms pause splits it
    t1000 = [h.t for h in run_listener(FakeRec(hyps("go:0.9")), audio, eos_ms=1000)[0] if h.kind == END]
    assert t1000[0] == pytest.approx(1.3 + 1.0, abs=0.09)


def test_noise_without_words_gives_no_end_and_the_model_idles_in_silence():
    rec = FakeRec([])
    out, _ = run_listener(rec, np.concatenate([quiet(1.0), tone(0.16), quiet(1.0)]))
    assert out == [] and rec.starts == 1
    assert rec.fed <= 14             # pre-roll + the click + 500 ms: not the 27 blocks of audio
    rec = FakeRec(hyps("x:0.9"))
    run_listener(rec, quiet(2.0))
    assert rec.starts == 0 and rec.fed == 0


def test_end_of_input_flushes_and_ends_an_open_utterance():
    rec = FakeRec(hyps("open:0.9", "open:0.9 notes:0.5"))
    out, _ = run_listener(rec, tone(0.6), rule="next")
    assert [(h.kind, h.text, h.flushed) for h in out] == [(WORD, "open", False), (WORD, "notes", True),
                                                          (END, "", False)]


def test_pre_roll_reaches_the_recognizer():
    rec = FakeRec(hyps("a:0.9"))
    run_listener(rec, np.concatenate([quiet(1.0), tone(0.08), quiet(0.1)]), preroll_ms=320)
    assert rec.fed >= 5


def test_max_utterance_length_forces_an_end():
    rec = FakeRec(hyps("talk:0.9"))
    out, _ = run_listener(rec, talk(3.0), max_utt_s=1.0)
    assert [h.kind for h in out].count(END) == rec.starts == 4      # every 0.96 s, and the rest at the end


# ------------------------------------------------------------------ audio inputs and the source

def write_wav(path, x, sr=SR):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def test_wav_input_reads_resamples_and_paces(tmp_path, monkeypatch):
    p = tmp_path / "a.wav"
    write_wav(p, tone(1.0)[::2], sr=8000)
    monkeypatch.setitem(sys.modules, "soundfile", None)          # the standard-library reader
    x = V.read_audio(str(p))
    assert len(x) == pytest.approx(SR, abs=2) and x.dtype == np.float32
    clock = [0.0]
    slept = []
    wi = V.WavInput(str(p), realtime=True, tail_s=0.5, sleep=lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)),
                    clock=lambda: clock[0])
    blocks = list(wi.chunks())
    assert sum(len(b) for b in blocks) == pytest.approx(1.5 * SR, abs=STEP)
    assert clock[0] == pytest.approx(len(blocks) * V.STEP_S, abs=1e-6)
    fast = V.WavInput(str(p), realtime=False, sleep=lambda s: pytest.fail("slept"))
    assert len(list(fast.chunks())) == 25                       # 1 s + the default 1 s tail


def test_voice_source_yields_word_events_and_logs_each_utterance(tmp_path):
    logs = []
    audio = np.concatenate([quiet(0.3), tone(0.8), quiet(1.0)])
    src = V.VoiceSource(V.WavInput("", audio=audio, tail_s=0), FakeRec(hyps("Open:0.9", "Open:0.9 Notes.:0.9")),
                        rule="s1", log=logs.append)
    evs = list(src.events())
    assert [(e.kind, e.text) for e in evs] == [(WORD, "open"), (WORD, "notes"), (END, "")]
    assert logs == ['voice: heard "open notes"']
    assert all(isinstance(e.t, float) for e in evs)


def test_a_microphone_that_gives_exact_zeros_gets_a_permission_hint():
    logs = []
    src = V.VoiceSource(V.WavInput("", audio=np.zeros(4 * SR, np.float32), tail_s=0), FakeRec([]), log=logs.append)
    assert list(src.events()) == []
    assert len(logs) == 1 and "Microphone" in logs[0]


def test_missing_packages_and_weights_say_how_to_install(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    with pytest.raises(V.VoiceUnavailable, match="pip install"):
        V.MicInput.check()
    with pytest.raises(V.VoiceUnavailable, match="hf download"):
        V.load_earlybird(str(tmp_path))                          # a folder without the weights


# ------------------------------------------------------------------ CLI wiring

class FakeEarlybird(FakeRec):
    """Stands in for voice.EarlybirdRecognizer in a whole CLI run."""
    SCRIPT = [hyps("open:0.9", "open:0.9 spotify:0.9", "open:0.9 spotify:0.9 and:0.9",
                   "open:0.9 spotify:0.9 and:0.9 open:0.9", "open:0.9 spotify:0.9 and:0.9 open:0.9 finder:0.9")]
    made: list = []

    def __init__(self, model=None, threads=1):
        super().__init__(*self.SCRIPT)
        self.model = model
        FakeEarlybird.made.append(self)

    def load(self):
        return self

    def warm_up(self):
        return 1.0


@pytest.fixture
def speech_wav(tmp_path):
    p = tmp_path / "cmd.wav"
    write_wav(p, np.concatenate([quiet(0.3), tone(1.2), quiet(0.2)]))
    return str(p)


def test_cli_listen_prints_the_words_heard(monkeypatch, capsys, speech_wav):
    monkeypatch.setattr(V, "EarlybirdRecognizer", FakeEarlybird)
    assert cli.main(["--voice-file", speech_wav, "--no-fetch", "--voice-fast", "--listen", "--commit", "s2", "--eos-ms", "300"]) == 0
    out = capsys.readouterr()
    lines = [l.split()[1:] for l in out.out.splitlines()]
    assert lines == [["word", "open"], ["word", "spotify"], ["word", "and"], ["word", "open"], ["word", "finder"],
                     ["end"]]
    assert "commit s2 (s2), end of speech after 300 ms" in out.err


def test_cli_voice_errors_explain_and_exit(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    assert cli.main(["--voice"]) == 2
    assert "pip install" in capsys.readouterr().err
    assert cli.main(["--voice-file", str(tmp_path / "missing.wav"), "--listen"]) == 2
    monkeypatch.setattr(V, "EarlybirdRecognizer", FakeEarlybird)
    assert cli.main(["--voice-file", __file__, "--commit", "whenever", "--listen"]) == 2
    assert "commit rule" in capsys.readouterr().err


def test_typed_input_stays_the_default():
    a = cli.build_parser().parse_args([])
    assert not a.voice and a.voice_file is None and not a.async_2b and a.eos_ms == 500 and a.commit is None


def test_cli_whole_voice_run_acts_with_the_async_2b(world, tmp_path, monkeypatch, capsys, speech_wav):
    from fastcu.live import brain as B
    from fastcu.live import screen
    monkeypatch.setattr(V, "EarlybirdRecognizer", FakeEarlybird)
    monkeypatch.setattr(B, "BiencWhen", lambda *a, **k: _Loaded(Model(WB_SMALL)))
    monkeypatch.setattr(B, "D1Which", lambda *a, **k: _Loaded(SlowBig(WB_BIG)))
    monkeypatch.setattr(B, "check_whenbig_adapter", lambda *a: {})
    real = screen.Capturer
    monkeypatch.setattr(screen, "Capturer", lambda reader, **k: real(reader, app_scanner=lambda: world.installed, **k))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    rc = cli.main(["--voice-file", speech_wav, "--no-fetch", "--voice-fast", "--execute", "--slots", "none",
                   "--trace-dir", str(tmp_path / "t")])
    assert rc == 0 and world.opened == ["Spotify", "Finder"]
    err = capsys.readouterr().err
    assert "2B async" in err and "listening" in err and 'voice: heard "open spotify and open finder"' in err


# ------------------------------------------------------------------ the real model

def test_real_earlybird_on_a_recording():
    """Kokoro voice am_michael (held out of Earlybird's training) saying "open spotify and play my liked
    songs". Uses the weights in the HF cache (or a folder in $EARLYBIRD); never downloads."""
    if not os.path.exists(SAMPLE):
        pytest.skip("no sample recording")
    try:
        rec = V.EarlybirdRecognizer(os.environ.get("EARLYBIRD", V.DEFAULT_MODEL), local_only=True).load()
    except V.VoiceUnavailable:
        rec = None
    if rec is None:
        pytest.skip("Earlybird (torch, transformers>=5, weights in the HF cache) not available offline")
    logs = []
    src = V.VoiceSource(V.WavInput(SAMPLE), rec, log=logs.append)
    evs = [(e.kind, e.text) for e in src.events()]
    words = [t for k, t in evs if k == WORD]
    assert [k for k, _ in evs].count(END) == 1 and evs[-1] == (END, "")
    assert words[:2] == ["open", "spotify"] and "songs" in words, logs


# ---------------------------------------------------------------- known names (fastcu.live.namebias)

class PieceTok:
    """A tokenizer of two-letter pieces: "tuhaas" -> tu ha as; words in ONE are one token."""
    ONE = {"notes", "home", "sam"}

    def __init__(self):
        self.ids = {}

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.split():
            parts = [w] if w.lower() in self.ONE else [w[i:i + 2] for i in range(0, len(w), 2)]
            for k, part in enumerate(parts):
                out.append(self.ids.setdefault(("_" if k == 0 else "") + part, len(self.ids) + 10))
        return out


def test_name_bias_adds_to_the_tokens_that_go_on_a_known_name_and_never_starts_one():
    import torch
    from fastcu.live import namebias as NB
    tok = PieceTok()
    b = NB.NameBias(tok, ["tuhaas", "Notes", "sam", "Sam Test", ""], bonus=4.0, first=0.0)
    su, ha, as_ = (tok.ids[k] for k in ("_su", "ha", "as"))
    assert b and "notes" not in [n.lower() for n in b.names] and "sam" not in b.names      # one token: left alone
    assert b.adds([]) == {} and b.adds([1, 2]) == {}                                       # no name is started
    assert b.adds([1, su]) == {ha: 4.0} and b.adds([su, ha]) == {as_: 4.0} and b.adds([su, ha, as_]) == {}
    row = torch.full((200,), -9.0)
    row[5], row[ha] = -0.5, -3.0                                   # "ha" is 2.5 behind the best token
    assert b.pick(row, [su]) == ha and b.pick(row, [1]) == 5       # wins after "su" only
    row[ha] = -6.0
    assert b.pick(row, [su]) == 5                                  # too far behind: nothing is forced
    assert not NB.NameBias(tok, ["notes", "home"])                 # nothing to lean to: off
    two = NB.NameBias(tok, ["tuhaas"], bonus=4.0, first=2.0)       # a start bonus is possible, not the default
    assert two.adds([])[tok.ids["_su"]] == 2.0


def test_real_earlybird_reads_the_same_with_names_it_did_not_hear():
    """The recording says "open spotify": leaning to other names must not change a word of it."""
    try:
        rec = V.EarlybirdRecognizer(os.environ.get("EARLYBIRD", V.DEFAULT_MODEL), local_only=True).load()
    except V.VoiceUnavailable as e:
        pytest.skip(str(e))
    x = V.read_audio(SAMPLE)

    def hear():
        rec.start()
        for i in range(0, len(x), V.STEP):
            rec.feed(x[i:i + V.STEP])
        return [w for w, _ in rec.finish()]
    plain = hear()
    assert rec.set_names(["Tuhaas", "BlueBubbles", "Automator", "TablePlus"]) > 0
    assert hear() == plain
    assert rec.set_names([]) == 0 and rec.bias is None


def test_recordings_are_kept_per_utterance_on_this_computer_only(tmp_path):
    """--voice-save (owner, 2026-12-15: "Yes, keep them on my Mac"): one WAV per utterance with a short lead-in,
    a manifest line with what was heard; quiet audio between utterances is not piled up."""
    import json
    import wave
    r = V.Recordings(str(tmp_path / "rec"), lead_s=1.0, info={"model": "m"})
    block = np.full(V.STEP, 0.1, np.float32)
    for _ in range(100):                                    # 8 s of quiet: only the lead-in is held
        r.add(block, active=False)
    assert V.SR <= r.n < V.SR + 2 * V.STEP
    for _ in range(25):                                     # 2 s of speech
        r.add(block, active=True)
    path = r.save(["open", "notes"], ["open", "notes"])
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and 2.9 < w.getnframes() / 16000 < 3.2
    line = json.loads(open(tmp_path / "rec" / "manifest.jsonl").read())
    assert line["emitted"] == "open notes" and line["file"] == path.rsplit("/", 1)[-1] and line["model"] == "m"
    assert r.save([], []) is None and r.n == 0              # nothing held: nothing written
    r.max_bytes = 0                                         # the folder is full: no more audio is kept
    for _ in range(25):
        r.add(block, active=True)
    assert r.save(["x"], ["x"]) is None and r.full

    class Audio:
        def chunks(self):
            yield from [np.zeros(V.STEP, np.float32)] * 30

        def close(self):
            pass

    class Rec:
        def start(self): pass
        def feed(self, c): return []
        def finish(self): return []
    src = V.VoiceSource(Audio(), Rec())
    src.recordings = V.Recordings(str(tmp_path / "rec2"))
    assert list(src.events()) == []
    files = sorted(p.name for p in (tmp_path / "rec2").iterdir())
    assert len(files) == 2 and files[1] == "manifest.jsonl"   # closed with audio nothing was heard in: kept, marked
    assert json.loads(open(tmp_path / "rec2" / "manifest.jsonl").read())["why"] == "closed"


def test_a_headset_microphone_is_passed_over_for_the_computers_own():
    """Owner's Mac, 2026-12-15: the AirPods' microphone gave half a second of exact silence each time it was
    opened (the first word of 8 of 12 commands was lost) and call-quality sound."""
    devs = [{"name": "Sam’s AirPods Pro", "max_input_channels": 1},
            {"name": "Sam’s AirPods Pro", "max_input_channels": 0},
            {"name": "MacBook Pro Microphone", "max_input_channels": 1},
            {"name": "MacBook Pro Speakers", "max_input_channels": 0}]
    i, why = V.pick_input(devs, 0)
    assert i == 2 and "AirPods Pro" in why and "MacBook Pro Microphone" in why
    assert V.pick_input(devs, 2) == (None, "")                       # the default is the Mac's own: as it is
    usb = devs + [{"name": "Shure MV7", "max_input_channels": 1}]
    assert V.pick_input(usb, 4) == (None, "")                        # a microphone the owner chose: respected
    assert V.pick_input(devs[:2], 0) == (None, "")                   # no own microphone (lid closed): the headset
    assert V.pick_input([], None) == (None, "") and V.pick_input(devs, 9) == (None, "")


def test_a_hold_ends_only_when_the_microphone_closes_not_at_a_pause():
    class Rec:
        def start(self): pass
        def feed(self, c): return [[("open", 0.95), ("notes", 0.95)]]
        def finish(self): return [("open", 0.95), ("notes", 0.95)]
    loud, quiet = np.full(V.STEP, 0.1, np.float32), np.zeros(V.STEP, np.float32)
    li = V.Listener(Rec(), eos_ms=160)
    li.begin()                                             # the hold keys: starts on the first block, even a quiet one
    heard = li.push(quiet) + li.push(loud)
    for _ in range(10):                                    # a long pause inside the hold: no end
        heard += li.push(quiet)
    assert li.active and [h.kind for h in heard].count(V.END) == 0
    heard += li.close()                                    # let go: the last word and the end
    assert [h.text for h in heard if h.kind == V.WORD] == ["open", "notes"] and heard[-1].kind == V.END
    assert not li.held and not li.forced
    li2 = V.Listener(Rec(), eos_ms=160)                    # without the hold keys a pause ends the command
    heard = li2.push(loud)
    for _ in range(4):
        heard += li2.push(quiet)
    assert heard[-1].kind == V.END and not li2.active


def test_the_final_reading_is_said_before_the_end_when_it_differs_from_the_words_emitted():
    """Owner's Mac, 2026-12-15: "book granola" was emitted, the model's final reading was "open granola"."""
    loud = np.full(V.STEP * 6, 0.1, np.float32)
    script = hyps("book:0.95", "book:0.95 gran:0.5", "book:0.95 granola:0.95", "open:0.95 granola:0.95 now:0.95")
    # off (every evaluation): words and the end, as before
    heard, li = run_listener(FakeRec(script), loud, rule="s1")
    assert [h.kind for h in heard] == [V.WORD, V.WORD, V.WORD, V.END]
    assert [h.text for h in heard[:3]] == ["book", "gran", "now"]   # emitted early, never taken back
    # on: the final reading comes right before the end, after every word
    li = V.Listener(FakeRec(script), "s1")
    li.revise_at_end = True
    heard = li.push(loud) + li.close()
    assert [h.kind for h in heard] == [V.WORD, V.WORD, V.WORD, V.REVISE, V.END]
    assert heard[3].text == "open granola now" and heard[-1].info["emitted"] == ["book", "gran", "now"]
    # the same reading: nothing extra
    li = V.Listener(FakeRec(hyps("open:0.95", "open:0.95 notes:0.95")), "s1")
    li.revise_at_end = True
    heard = li.push(loud) + li.close()
    assert [h.kind for h in heard] == [V.WORD, V.WORD, V.END]


def test_cli_voice_run_the_final_reading_corrects_the_unfinished_step_async(world, tmp_path, monkeypatch, capsys,
                                                                             speech_wav):
    """The whole path with the async 2B: "open spotify" is acted on mid-sentence and stays; "and book finder"
    (emitted) starts again as "and open finder" (the final reading) before the end."""
    from fastcu import skills as SK
    from fastcu.live import brain as B
    from fastcu.live import screen

    class Misheard(FakeEarlybird):
        SCRIPT = [hyps("open:0.9", "open:0.9 spotify:0.9", "open:0.9 spotify:0.9 and:0.9",
                       "open:0.9 spotify:0.9 and:0.9 book:0.9", "open:0.9 spotify:0.9 and:0.9 book:0.9 finder:0.9",
                       "open:0.9 spotify:0.9 and:0.9 open:0.9 finder:0.9")]
    monkeypatch.setattr(V, "EarlybirdRecognizer", Misheard)
    monkeypatch.setattr(B, "BiencWhen", lambda *a, **k: _Loaded(Model(WB_SMALL)))
    monkeypatch.setattr(B, "D1Which", lambda *a, **k: _Loaded(SlowBig(WB_BIG)))
    monkeypatch.setattr(B, "check_whenbig_adapter", lambda *a: {})
    real = screen.Capturer
    monkeypatch.setattr(screen, "Capturer", lambda reader, **k: real(reader, app_scanner=lambda: world.installed, **k))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    try:
        rc = cli.main(["--voice-file", speech_wav, "--no-fetch", "--voice-fast", "--execute", "--slots", "none",
                       "--memory", str(tmp_path / "memory.toml"), "--trace-dir", str(tmp_path / "t")])
    finally:
        SK.use(None)
    out = capsys.readouterr()
    assert rc == 0 and world.opened == ["Spotify", "Finder"], out.out + out.err
    assert "[final reading] 'and book finder' -> 'and open finder'" in out.out + out.err


def fake_sounddevice(monkeypatch, devices, refuses=()):
    """sounddevice with these devices; InputStream fails as the real one does without a device, or at a refused rate."""
    class PortAudioError(Exception):
        pass

    class InputStream:
        def __init__(self, samplerate, **kw):
            if not any(d["max_input_channels"] for d in devices):
                raise PortAudioError("Error querying device -1")
            if samplerate in refuses:
                raise PortAudioError("Invalid sample rate")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def query_devices(device=None, kind=None):
        if kind is None:
            return devices
        found = [d for d in devices if d["max_input_channels"]]
        if not found:
            raise PortAudioError("Error querying device -1")
        return found[0]
    sd = types.SimpleNamespace(PortAudioError=PortAudioError, InputStream=InputStream, query_devices=query_devices,
                               default=types.SimpleNamespace(device=[-1, 0]))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)


def test_no_microphone_is_said_plainly(monkeypatch):
    """A Mac mini has no microphone of its own (issue #5)."""
    speakers = {"name": "Mac mini Speakers", "max_input_channels": 0, "default_samplerate": 48000.0}
    for devices in ([], [speakers]):
        fake_sounddevice(monkeypatch, devices)
        with pytest.raises(V.VoiceUnavailable, match="No microphone"):
            next(V.MicInput().chunks())
    usb = {"name": "Shure MV7", "max_input_channels": 1, "default_samplerate": 48000.0}
    fake_sounddevice(monkeypatch, [speakers, usb], refuses=(SR,))     # one that refuses 16 kHz: its own rate, as before
    mic = V.MicInput()
    mic.closed = True
    assert list(mic.chunks()) == [] and mic.rate == 48000


def test_after_an_error_the_next_utterance_starts_clean(tmp_path):
    """The recognizer fails in the middle of a held command: none of its audio is in the next one."""
    class Audio:
        level = 0.5

        def chunks(self):
            yield from [np.full(STEP, self.level, np.float32)] * 4

        def close(self):
            pass

    class Rec:
        started, fed, broken = 0, [], True

        def start(self):
            self.started, self.fed = self.started + 1, []

        def feed(self, chunk):
            self.fed.append(float(chunk[0]))
            if self.broken and len(self.fed) == 3:
                raise RuntimeError("the model failed")
            return []

        def finish(self):
            return []
    audio, rec = Audio(), Rec()
    src = V.VoiceSource(audio, rec)
    src.recordings = V.Recordings(str(tmp_path / "rec"))
    src.listener.begin()
    with pytest.raises(RuntimeError, match="the model failed"):
        list(src.events())
    assert rec.started == 1 and len(rec.fed) == 3 and src.recordings.n == 0
    rec.broken, audio.level = False, 0.25
    src.listener.begin()
    list(src.events())
    assert rec.started == 2 and rec.fed and set(rec.fed) == {0.25}
