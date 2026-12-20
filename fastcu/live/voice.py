"""Voice input: microphone (or a WAV file) -> Earlybird streaming recognizer -> commit policy -> WordEvents.

    audio input        MicInput (sounddevice, macOS) | WavInput (16 kHz mono file, paced or as fast as possible)
       | 80 ms blocks
    Listener           energy end-of-speech detector + pre-roll; the recognizer only runs inside an utterance
       | one hypothesis [(word, confidence)] per 80 ms step
    Committer          turns the changing hypothesis into words that are emitted once and never taken back
       | word ... word, end
    VoiceSource        a SpeechSource (fastcu/live/speech.py) for the session

Earlybird (sahilmahendrakar/Earlybird-29M, a 29M predictive streaming recognizer fine-tuned from Moonshine
Tiny) re-decodes the whole utterance at every 80 ms step, so ANY shown word can still change; it shows
words before they are finished, with a confidence per word. The harness acts on each word when it arrives
and cannot take a word back, so the Committer emits a word only when its rule says it is final:

    sN     the word (and every word before it) has been the same for N consecutive steps
    next   a later word is already in the hypothesis
    cX     the word's own confidence is at least X
    pN     the audio has been silent for N steps (the speaker paused: the last word is complete)
    done   the word is complete: a later word has started, or the audio went silent (next | p1); stops
           emitting the first part of a longer word ("spot" of "spotify")
    "+" joins parts that must all hold, "|" joins alternatives: "s4+done", "c0.9|s4"; presets in
    COMMIT_RULES (default "final" = "c0.9+done|s4+done").

At end of speech (eos_ms of silence) every word still held is flushed from the final hypothesis, then one
`end` is emitted. A word the hypothesis later contradicts stays emitted (counted as a revision).
Measured trade-off (delay vs revised words) for every rule: results/voice-v1/README.md.

Nothing heavy is imported at module load: numpy only; torch / transformers / huggingface_hub /
soundfile / sounddevice are imported when used, with an install hint when missing.
"""
from __future__ import annotations

import importlib.util
import math
import json
import os
import queue
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Protocol

import numpy as np

from .speech import END, REVISE, WORD, WordEvent

SR = 16000
STEP = 1280                     # 80 ms: one Earlybird step
STEP_S = STEP / SR
DEFAULT_MODEL = "sahilmahendrakar/Earlybird-29M"
INSTALL = ('pip install -e ".[voice]"   (or: pip install torch "transformers>=5" huggingface_hub '
           'soundfile sounddevice)')
EARLYBIRD_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                   "earlybird.safetensors", "earlybird.py"]


class VoiceUnavailable(RuntimeError):
    """A voice prerequisite is missing (package, weights, microphone); the message says how to fix it."""


# ------------------------------------------------------------------------------------------ text

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen twenty").split()
_KEEP_JOINED = {"wi-fi": "wifi", "e-mail": "email", "x-ray": "xray"}
_TLD = r"(com|org|net|io|ai|dev|app|co|edu|gov|me|tv|uk)"


def normalize(text: str) -> list[str]:
    """Recognizer text -> the words the fastcu models were trained on (data/golden/real-v1 conventions):
    lowercase, no punctuation, apostrophes dropped ("don't" -> "dont"), "Wi-Fi" -> "wifi", other hyphens
    split ("flip-flop" -> "flip flop"), "github.com" -> "github dot com", "50%" -> "50 percent",
    "&" -> "and", "3,000" -> "3000", whole numbers 0..20 as words ("at 8" -> "at eight"), larger numbers as
    digits ("port 3000"), "8:30" -> "eight 30"."""
    s = text.lower().replace("’", "'").replace("‘", "'")
    for k, v in _KEEP_JOINED.items():
        s = s.replace(k, v)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)                     # 3,000 -> 3000
    s = re.sub(r"([a-z0-9])\.(?=" + _TLD + r"\b)", r"\1 dot ", s)  # github.com -> github dot com
    s = s.replace("%", " percent ").replace("&", " and ").replace("+", " plus ")
    s = s.replace("'", "")
    s = re.sub(r"(?<=\d)\.(?=\d)", " point ", s)                  # 2.5 -> 2 point 5
    s = re.sub(r"[^a-z0-9]+", " ", s)
    out = []
    for w in s.split():
        if w.isdigit() and len(w) <= 2 and int(w) <= 20:
            w = _ONES[int(w)]
        out.append(w)
    return out


def normalize_words(words: Iterable[tuple[str, float]]) -> list[tuple[str, float]]:
    """[(raw word, confidence)] -> [(normalized word, confidence)]; a raw word may give 0..n words, each
    keeping the raw word's confidence."""
    out = []
    for w, c in words:
        out.extend((n, float(c)) for n in normalize(w))
    return out


# ------------------------------------------------------------------------------------------ audio

def to_mono_16k(x, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        try:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), SR)
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        except ImportError:
            n = int(round(len(x) * SR / sr))
            x = np.interp(np.arange(n) * sr / SR, np.arange(len(x)), x).astype(np.float32)
    return x


def read_audio(path: str) -> np.ndarray:
    """A sound file as 16 kHz mono float32. soundfile when installed (any format it reads, e.g. FLAC);
    otherwise the standard library's wave module (PCM WAV only)."""
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return to_mono_16k(x, sr)
    import wave
    with wave.open(path, "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise VoiceUnavailable(f"{path}: {8 * width}-bit WAV needs soundfile: {INSTALL}")
    return to_mono_16k(x.reshape(-1, ch), sr)


class AudioInput(Protocol):
    def chunks(self) -> Iterator[np.ndarray]: ...       # 16 kHz mono float32 blocks (any size)
    def close(self) -> None: ...


class WavInput:
    """A sound file through the same path as the microphone. realtime=True paces the blocks at the speed
    they were recorded (what a microphone does); False runs as fast as the recognizer can go. tail_s of
    silence is appended so end of speech can be detected after the last word."""

    def __init__(self, path: str, realtime: bool = False, block: int = STEP, tail_s: float = 1.0,
                 sleep=time.sleep, clock=time.monotonic, audio: np.ndarray | None = None):
        self.path, self.realtime, self.block, self.tail_s = path, realtime, block, tail_s
        self.sleep, self.clock, self._audio = sleep, clock, audio
        self.closed = False

    def chunks(self) -> Iterator[np.ndarray]:
        x = self._audio if self._audio is not None else read_audio(self.path)
        x = np.concatenate([x.astype(np.float32), np.zeros(int(self.tail_s * SR), np.float32)])
        t0 = self.clock()
        for i, a in enumerate(range(0, len(x), self.block)):
            if self.closed:
                return
            if self.realtime:
                wait = t0 + (i + 1) * self.block / SR - self.clock()   # a block exists once it was "heard"
                if wait > 0:
                    self.sleep(wait)
            yield x[a: a + self.block]

    def close(self) -> None:
        self.closed = True


HEADSET_WORDS = ("airpods", "beats", "hands-free", "handsfree", "headset", "headphone", "earbuds", "buds", "bose",
                 "jabra", "sony w", "bluetooth")
BUILTIN_WORDS = ("macbook", "built-in", "builtin", "imac", "studio display")


def pick_input(devices, default) -> tuple[int | None, str]:
    """Which microphone to open when none was asked for: (device index, why) or (None, "") for the system's
    default. A Bluetooth headset as the default input is passed over for the computer's own microphone when
    there is one: a headset's microphone takes about half a second to switch on each time it is opened (the
    first word is lost), sounds like a phone call, and drops the headset's own playback to call quality while
    it is open (measured with AirPods Pro on the owner's Mac, 2026-12-15)."""
    try:
        devs = [dict(d) for d in devices]
        name = str(devs[default]["name"]) if default is not None and 0 <= default < len(devs) else ""
    except Exception:
        return None, ""
    if not any(w in name.lower() for w in HEADSET_WORDS):
        return None, ""
    for i, d in enumerate(devs):
        n = str(d.get("name", "")).lower()
        if d.get("max_input_channels", 0) > 0 and "microphone" in n and any(w in n for w in BUILTIN_WORDS):
            return i, (f"the default microphone is {name} (a headset: slow to switch on, call quality); using "
                       f"{d['name']} instead (--mic-device default: the system's default anyway)")
    return None, ""


class MicInput:
    """The default (or `device`) microphone through sounddevice (PortAudio), 16 kHz mono float32 in 80 ms
    blocks. If the device refuses 16 kHz it is opened at its own rate and resampled here. With no device asked
    for, a headset's microphone is passed over for the computer's own (`pick_input`); "default" is the system's
    default whatever it is."""

    def __init__(self, device=None, block: int = STEP, log=None):
        self.device, self.block, self.log = device, block, log
        self.closed = False
        self.overflows = 0
        self.rate = SR
        self.using = ""                         # what pick_input said last (logged when it changes)

    @staticmethod
    def check() -> None:
        try:
            import sounddevice  # noqa: F401
        except ImportError as e:
            raise VoiceUnavailable(f"the microphone needs the sounddevice package ({e}): {INSTALL}") from e
        except OSError as e:                    # the package is there but PortAudio is not
            raise VoiceUnavailable(f"sounddevice cannot load PortAudio ({e})") from e

    def chunks(self) -> Iterator[np.ndarray]:
        self.check()
        import sounddevice as sd
        q: queue.Queue = queue.Queue()

        def callback(indata, frames, time_info, status):
            if status and status.input_overflow:
                self.overflows += 1
            q.put(indata[:, 0].copy())

        dev = int(self.device) if isinstance(self.device, str) and self.device.isdigit() else self.device
        if dev in (None, "", "auto"):
            dev, why = pick_input(sd.query_devices(), sd.default.device[0])
            if why != self.using and self.log:
                self.log("voice: " + (why or "back to the system's default microphone"))
            self.using = why
        elif dev == "default":
            dev = None
        try:
            stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=self.block,
                                    device=dev, callback=callback)
            self.rate = SR
        except sd.PortAudioError:
            if not any(d["max_input_channels"] > 0 for d in sd.query_devices()):
                # PortAudio lists the devices once, when it is loaded: one connected later is not seen
                raise VoiceUnavailable("No microphone found") from None
            rate = int(sd.query_devices(dev, "input")["default_samplerate"])
            stream = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                    blocksize=int(self.block * rate / SR), device=dev, callback=callback)
            self.rate = rate
        with stream:
            while not self.closed:
                try:
                    x = q.get(timeout=0.25)
                except queue.Empty:
                    continue
                yield x if self.rate == SR else to_mono_16k(x, self.rate)

    def close(self) -> None:
        self.closed = True


def list_devices() -> str:
    MicInput.check()
    import sounddevice as sd
    return str(sd.query_devices())


# ------------------------------------------------------------------------------------------ recognizer

Hyp = list  # [(word, confidence)] for the whole utterance so far; the last word may be unfinished


class Recognizer(Protocol):
    def start(self) -> None: ...                        # a new utterance
    def feed(self, chunk: np.ndarray) -> list[Hyp]: ... # one hypothesis per completed 80 ms step
    def finish(self) -> Hyp: ...                        # the final hypothesis of the utterance


def load_earlybird(model: str = DEFAULT_MODEL, threads: int = 1, local_only: bool = False):
    """Earlybird's own loader (its single file earlybird.py, shipped with the weights) from a local folder
    or a Hugging Face repo (downloaded once into the HF cache)."""
    try:
        import torch
        import transformers  # noqa: F401
        from transformers import MoonshineStreamingForConditionalGeneration  # noqa: F401
    except ImportError as e:
        raise VoiceUnavailable(f"Earlybird needs torch and transformers>=5 ({e}): {INSTALL}") from e
    if os.path.isdir(model):
        d = model
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise VoiceUnavailable(f"downloading Earlybird needs huggingface_hub: {INSTALL}") from e
        try:
            d = snapshot_download(model, allow_patterns=EARLYBIRD_FILES, local_files_only=local_only)
        except Exception as e:
            raise VoiceUnavailable(
                f"cannot get the Earlybird weights {model!r} ({type(e).__name__}: {e}). With a network once: "
                f"hf download {DEFAULT_MODEL} --local-dir models/earlybird, then --earlybird models/earlybird"
            ) from e
    missing = [f for f in EARLYBIRD_FILES if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise VoiceUnavailable(f"Earlybird folder {d} lacks {missing}: hf download {DEFAULT_MODEL} --local-dir {d}")
    spec = importlib.util.spec_from_file_location("earlybird", os.path.join(d, "earlybird.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    before = torch.get_num_threads()
    try:
        return mod.Earlybird.from_pretrained(d, threads=threads)
    finally:
        torch.set_num_threads(before)      # from_pretrained sets it; it is per thread: set again in feed()


class EarlybirdRecognizer:
    """Thin wrapper over Earlybird's streaming API (Earlybird.stream(): feed(float32) -> [Update],
    finish() -> Update, Update.words = [(word, confidence)]). One stream per utterance, so the cost per
    step stays small. `threads` is the torch thread count of the thread that runs the recognizer."""

    def __init__(self, model: str = DEFAULT_MODEL, threads: int = 1, eb=None, local_only: bool = False):
        self.model, self.threads, self.eb, self.local_only = model, threads, eb, local_only
        self.bias = None                    # fastcu.live.namebias.NameBias: known names (set_names); None = off
        self.stream = None
        self._threads_set: set[int] = set()
        self.steps, self.compute_s = 0, 0.0

    def load(self) -> "EarlybirdRecognizer":
        if self.eb is None:
            self.eb = load_earlybird(self.model, self.threads, self.local_only)
        return self

    def warm_up(self) -> float:
        """One second of silence through a stream; returns ms per step."""
        self.load()
        self.start()
        t = time.perf_counter()
        n = len(self.feed(np.zeros(SR, np.float32)))
        self.stream = None
        return (time.perf_counter() - t) * 1000 / max(1, n)

    def start(self) -> None:
        self.load()
        self.stream = self.eb.stream(guess=0)
        if self.bias:
            from .namebias import install
            install(self.stream, self.bias)

    def set_names(self, names, bonus: float | None = None, first: float | None = None) -> int:
        """Names this Mac knows (people, sites, apps): Earlybird leans to them while it decodes
        (fastcu.live.namebias). An empty list turns it off. Returns how many spellings are biased."""
        from . import namebias as NB
        self.load()
        b = NB.NameBias(self.eb.tok, names, NB.BONUS if bonus is None else bonus, NB.FIRST if first is None else first)
        self.bias = b if b else None
        return len(b.names)

    def _ensure_threads(self) -> None:
        import threading
        tid = threading.get_ident()
        if tid not in self._threads_set:
            import torch
            torch.set_num_threads(self.threads)
            self._threads_set.add(tid)

    def feed(self, chunk: np.ndarray) -> list[Hyp]:
        if self.stream is None:
            self.start()
        self._ensure_threads()
        t = time.perf_counter()
        ups = self.stream.feed(np.asarray(chunk, dtype=np.float32))
        self.compute_s += time.perf_counter() - t
        self.steps += len(ups)
        return [list(u.words) for u in ups]

    def finish(self) -> Hyp:
        if self.stream is None:
            return []
        u = self.stream.finish()
        self.stream = None
        return list(u.words)


# ------------------------------------------------------------------------------------------ commit policy

@dataclass(frozen=True)
class CommitRule:
    """A word is final when ALL of: the hypothesis up to and including it has been the same for `stable`
    steps; (`need_next`) a later word is already shown; its confidence >= `conf`."""
    stable: int = 1
    need_next: bool = False
    conf: float = 0.0
    pause: int = 0
    done: bool = False

    def ok(self, stable: int, has_next: bool, conf: float, silent: int = 0) -> bool:
        return (stable >= self.stable and (has_next or not self.need_next) and conf >= self.conf
                and silent >= self.pause and (not self.done or has_next or silent >= 1))

    @classmethod
    def parse(cls, spec) -> "CommitRule | AnyRule":
        """"s2+next" (all parts must hold), "c0.9|s3" (either side), or a preset name (COMMIT_RULES)."""
        if isinstance(spec, (CommitRule, AnyRule)):
            return spec
        spec = COMMIT_RULES.get(spec, spec)
        alts = [a for a in str(spec).split("|")]
        if len(alts) > 1:
            return AnyRule(tuple(cls.parse(a) for a in alts))
        kw: dict = {}
        for part in str(spec).split("+"):
            part = part.strip()
            if part == "next":
                kw["need_next"] = True
            elif part == "done":
                kw["done"] = True
            elif re.fullmatch(r"s\d+", part):
                kw["stable"] = int(part[1:])
            elif re.fullmatch(r"c(0?\.\d+|1(\.0*)?)", part):
                kw["conf"] = float(part[1:])
            elif re.fullmatch(r"p\d+", part):
                kw["pause"] = int(part[1:])
            else:
                raise ValueError(f"commit rule {spec!r}: parts are sN, cX, next, done, pN joined by + (all) or | (any), "
                                 f"e.g. s2+next, c0.9|s3; or a preset {sorted(COMMIT_RULES)}")
        return cls(**kw)

    @property
    def name(self) -> str:
        parts = [f"s{self.stable}"] if self.stable > 1 or not (self.need_next or self.conf or self.pause
                                                                or self.done) else []
        parts += [f"c{self.conf:g}"] if self.conf else []
        parts += ["next"] if self.need_next else []
        parts += [f"p{self.pause}"] if self.pause else []
        parts += ["done"] if self.done else []
        return "+".join(parts)


@dataclass(frozen=True)
class AnyRule:
    """Final when any of its rules says so."""
    rules: tuple

    def ok(self, stable: int, has_next: bool, conf: float, silent: int = 0) -> bool:
        return any(r.ok(stable, has_next, conf, silent) for r in self.rules)

    @property
    def name(self) -> str:
        return "|".join(r.name for r in self.rules)


# Presets (the CLI's --commit), chosen on the dev set only (results/voice-v1/README.md: Kokoro speech; delay =
# emit time - the word's acoustic end, median; revised = emitted words the model's final transcript changed):
COMMIT_RULES: dict[str, str] = {
    "final": "c0.9+done|s4+done",   # default: complete, and 90% sure or unchanged 4 steps. dev 153 ms, 3.6% revised
    "early": "c0.9|s4",             # 90% sure (often mid-word) or unchanged 4 steps. dev 35 ms, 6.7% revised
    "safe": "c0.95+done|s6+done",   # complete, and 95% sure or unchanged 6 steps. dev 220 ms, 2.7% revised
}
DEFAULT_COMMIT = "final"


@dataclass
class Commit:
    word: str
    conf: float
    t: float                 # audio time (s) at which it was emitted
    shown_t: float           # audio time at which this word was first shown at this place
    index: int               # place in the utterance
    flushed: bool = False    # emitted by the end-of-speech flush, not by the rule


class Committer:
    """Hypotheses in, final words out, in order, each word once. Positional: the k-th emitted word is
    the k-th word of the hypothesis when it was emitted; if the hypothesis later changes an emitted word,
    that word stays emitted and the change is recorded in `revisions` (place, emitted, now shown)."""

    def __init__(self, rule=DEFAULT_COMMIT):
        self.rule = CommitRule.parse(rule)
        self.reset()

    def reset(self) -> None:
        self.committed: list[Commit] = []
        self.prev: list[str] = []
        self.since: list[int] = []
        self.first: list[float] = []
        self.n = 0
        self.revisions: list[tuple[int, str, str]] = []
        self._rev_seen: set[tuple[int, str, str]] = set()

    def _track(self, words: list[str], t: float) -> None:
        self.n += 1
        since, first = [], []
        changed = False
        for i, w in enumerate(words):
            changed = changed or i >= len(self.prev) or self.prev[i] != w
            since.append(self.n if changed else self.since[i])
            first.append(t if changed else self.first[i])
        self.prev, self.since, self.first = list(words), since, first
        for c in self.committed:
            if c.index < len(words) and words[c.index] != c.word:
                key = (c.index, c.word, words[c.index])
                if key not in self._rev_seen:
                    self._rev_seen.add(key)
                    self.revisions.append(key)

    def _final(self, k: int, hyp: list[tuple[str, float]], silent: int) -> bool:
        return self.rule.ok(self.n - self.since[k] + 1, k < len(hyp) - 1, hyp[k][1], silent)

    def update(self, hyp: list[tuple[str, float]], t: float, silent: int = 0) -> list[Commit]:
        """One step's normalized hypothesis [(word, confidence)] at audio time t; `silent`: how many steps
        the audio has been silent (the speaker paused)."""
        self._track([w for w, _ in hyp], t)
        out = []
        k = len(self.committed)
        while k < len(hyp) and self._final(k, hyp, silent):
            out.append(self._emit(hyp, k, t))
            k += 1
        return out

    def flush(self, hyp: list[tuple[str, float]], t: float) -> list[Commit]:
        """End of speech: every word of the final hypothesis not yet emitted."""
        self._track([w for w, _ in hyp], t)
        return [self._emit(hyp, k, t, flushed=True) for k in range(len(self.committed), len(hyp))]

    def _emit(self, hyp, k, t, flushed=False) -> Commit:
        c = Commit(hyp[k][0], hyp[k][1], t, self.first[k], k, flushed)
        self.committed.append(c)
        return c


# ------------------------------------------------------------------------------------------ end of speech

class EnergyVad:
    """Speech / not speech per 80 ms block from its level: speech when the RMS level is above both
    `min_db` (dBFS) and the noise floor + `margin_db`. The noise floor is the quietest block of the last
    `window_s` seconds (minimum statistics), so it follows a steady fan or room noise both up and down,
    and speech from the first block on counts (see `floor`)."""

    def __init__(self, min_db: float = -50.0, margin_db: float = 12.0, window_s: float = 5.0,
                 seed_s: float = 1.0):
        from collections import deque
        self.min_db, self.margin_db = min_db, margin_db
        self.levels: deque = deque(maxlen=max(1, int(window_s / STEP_S)))
        self.level = -120.0
        self.n = 0
        self.seed_n = int(round(seed_s / STEP_S))

    @property
    def floor(self) -> float:
        """For the first `seed_s` a quiet level (min_db - margin_db) counts too, so speech from the very
        first block is heard; after that only what was measured."""
        f = min(self.levels) if self.levels else self.min_db - self.margin_db
        return min(f, self.min_db - self.margin_db) if self.n <= self.seed_n else f

    def __call__(self, block: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64)))) if len(block) else 0.0
        db = 20 * math.log10(rms) if rms > 1e-6 else -120.0
        self.level = db
        self.n += 1
        self.levels.append(db)
        return db > max(self.min_db, self.floor + self.margin_db)


def level01(block, floor_db: float = -55.0, top_db: float = -15.0) -> float:
    """The level of an audio block for a meter: its RMS in dBFS mapped from [floor_db, top_db] to 0..1."""
    rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64)))) if len(block) else 0.0
    db = 20 * math.log10(rms) if rms > 1e-6 else -120.0
    return min(1.0, max(0.0, (db - floor_db) / (top_db - floor_db)))


@dataclass
class Heard:
    """What the Listener produces: a word or an end, with audio times for measurement."""
    kind: str                       # word | end | revise (the final reading, right before the end)
    text: str = ""
    t: float = 0.0                  # audio time (s) when it was emitted
    conf: float | None = None
    shown_t: float | None = None
    flushed: bool = False
    info: dict = field(default_factory=dict)   # end: final hypothesis, revisions, speech end time


class Listener:
    """Blocks of audio in, Heard words and ends out. Outside an utterance only the level detector runs
    (the last `preroll_ms` are kept); the first speech block starts the recognizer on the pre-roll. After
    `eos_ms` without speech (or at `max_utt_s`, or at the end of the input) the held words are flushed from
    the final hypothesis and one `end` follows, if the utterance had any word."""

    def __init__(self, recognizer: Recognizer, rule: CommitRule | str = DEFAULT_COMMIT, eos_ms: int = 500,
                 vad=None, preroll_ms: int = 320, max_utt_s: float = 15.0, on_hyp=None):
        self.rec = recognizer
        self.committer = Committer(rule)
        self.eos_steps = max(1, int(round(eos_ms / (STEP_S * 1000))))
        self.vad = vad or EnergyVad()
        self.pre_n = max(0, int(round(preroll_ms / (STEP_S * 1000))))
        self.max_steps = int(max_utt_s / STEP_S)
        self.on_hyp = on_hyp                    # called with (normalized hyp, audio time) at each step
        self.buf = np.zeros(0, np.float32)
        self.samples = 0
        self.pre: list[np.ndarray] = []
        self.active = False
        self.silent = 0
        self.steps = 0
        self.last_speech_t = 0.0
        self.hyp: list[tuple[str, float]] = []
        self.utterances = 0
        self.forced = False                     # begin(): the next block starts an utterance whatever its level
        self.held = False                       # begin(): no end of speech at a pause; the close ends the command
        self.rewrite = None                     # optional: [(word, conf)] -> [(word, conf)] (known names as written)
        self.revise_at_end = False              # at the end, say the final reading when it differs from the words emitted

    def begin(self) -> None:
        """The speaker is talking now (the hold keys went down): do not wait for the level detector, and the
        command ends when the keys are let go (the microphone closes), not at a pause."""
        self.forced = self.held = True

    def unhold(self) -> None:
        """Listening goes on without the hold keys (the start / stop shortcut): a pause ends a command again."""
        self.forced = self.held = False

    @property
    def now(self) -> float:
        return self.samples / SR

    def push(self, audio: np.ndarray) -> list[Heard]:
        self.buf = np.concatenate([self.buf, np.asarray(audio, np.float32).reshape(-1)])
        out: list[Heard] = []
        while len(self.buf) >= STEP:
            block, self.buf = self.buf[:STEP], self.buf[STEP:]
            out += self._block(block)
        return out

    def close(self) -> list[Heard]:
        out = []
        if len(self.buf):
            out += self._block(np.concatenate([self.buf, np.zeros(STEP - len(self.buf), np.float32)]))
            self.buf = np.zeros(0, np.float32)
        if self.active:
            out += self._end()
        self.forced = self.held = False
        return out

    def drop(self) -> None:
        """Listening ended on an error: what was heard is forgotten, so that the next utterance starts clean."""
        self.buf, self.pre = np.zeros(0, np.float32), []
        self.active = self.forced = self.held = False

    def _block(self, block: np.ndarray) -> list[Heard]:
        self.samples += len(block)
        speech = self.vad(block)
        if not self.active:
            self.pre.append(block)
            if len(self.pre) > self.pre_n + 1:
                self.pre.pop(0)
            if not speech and not self.forced:
                return []
            self.forced = False
            self.active, self.silent, self.steps = True, 0, 0
            self.rec.start()
            self.committer.reset()
            self.hyp = []
            feed, self.pre = self.pre, []
        else:
            feed = [block]
        if speech:
            self.silent = 0
            self.last_speech_t = self.now
        else:
            self.silent += 1
        out = []
        for b in feed:
            for raw in self.rec.feed(b):
                out += self._hyp(raw)
        self.steps += 1
        if (self.silent >= self.eos_steps and not self.held) or self.steps >= self.max_steps:
            out += self._end()
        return out

    def _names(self, hyp):
        if self.rewrite is None:
            return hyp
        try:
            return list(self.rewrite(hyp))
        except Exception:                       # a rule about names never stops the listening
            return hyp

    def _hyp(self, raw: Hyp) -> list[Heard]:
        self.hyp = self._names(normalize_words(raw))
        if self.on_hyp:
            self.on_hyp(self.hyp, self.now)
        return [Heard(WORD, c.word, c.t, c.conf, c.shown_t)
                for c in self.committer.update(self.hyp, self.now, self.silent)]

    def _end(self) -> list[Heard]:
        final = self._names(normalize_words(self.rec.finish())) if self.steps else []
        if final or not self.hyp:
            self.hyp = final
        if self.on_hyp:
            self.on_hyp(self.hyp, self.now)
        out = [Heard(WORD, c.word, c.t, c.conf, c.shown_t, flushed=True)
               for c in self.committer.flush(self.hyp, self.now)]
        self.active, self.pre, self.silent = False, [], 0
        if self.revise_at_end and self.committer.committed and self.hyp:
            # words are emitted early and never taken back; the model's reading of the whole utterance is better
            # (owner's recordings, 2026-12-15: 15.6% of words wrong against 18.2% emitted). The session starts
            # the step that is not acted on yet again with these words; nothing emitted earlier comes later.
            said = [w for w, _ in self.hyp]
            if said != [c.word for c in self.committer.committed]:
                out.append(Heard(REVISE, " ".join(said), self.now, flushed=True))
        if self.committer.committed:
            self.utterances += 1
            out.append(Heard(END, t=self.now, info={
                "final": [w for w, _ in self.hyp],
                "emitted": [c.word for c in self.committer.committed],
                "revisions": list(self.committer.revisions),
                "speech_end_t": self.last_speech_t}))
        self.committer.reset()
        return out


# ------------------------------------------------------------------------------------------ the source

def default_save_dir() -> str:
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/OpenDive/recordings")
    return os.path.expanduser("~/.local/share/fastcu/recordings")


class Recordings:
    """Keeps the audio of what was said, on this computer only (`--voice-save`; owner, 2026-12-15: "Yes, keep
    them on my Mac", to compare speech models on his own voice). One 16 kHz WAV per utterance, with the audio
    before it since the last one (at most `lead_s`), and one line in manifest.jsonl: the file, the time, what was
    emitted and the model's final words. Nothing here is ever sent anywhere. Stops at `max_mb`."""

    def __init__(self, folder: str | None = None, lead_s: float = 3.0, max_s: float = 30.0, max_mb: float = 300.0,
                 info: dict | None = None, log=None):
        self.folder = folder or default_save_dir()
        os.makedirs(self.folder, mode=0o700, exist_ok=True)
        self.lead, self.max_n, self.max_bytes = int(lead_s * SR), int(max_s * SR), int(max_mb * 1e6)
        self.info, self.log = dict(info or {}), log
        self.chunks: list[np.ndarray] = []
        self.n = 0
        self.used = sum(os.path.getsize(os.path.join(self.folder, f)) for f in os.listdir(self.folder))
        self.full = False

    def add(self, chunk: np.ndarray, active: bool) -> None:
        self.chunks.append(np.asarray(chunk, np.float32).reshape(-1))
        self.n += len(self.chunks[-1])
        while not active and len(self.chunks) > 1 and self.n - len(self.chunks[0]) >= self.lead:
            self.n -= len(self.chunks.pop(0))                # quiet: only the lead-in is kept

    def drop(self) -> None:
        """Forget the audio held (the microphone was opened for a hold that turned out to be a shortcut)."""
        self.chunks, self.n = [], 0

    def save(self, emitted: list[str], final: list[str], why: str = "end") -> str | None:
        """Write what is held as one file; returns its path (None: nothing held, or the folder is full)."""
        x = np.concatenate(self.chunks)[-self.max_n:] if self.chunks else np.zeros(0, np.float32)
        self.chunks, self.n = [], 0
        if len(x) < SR // 4:
            return None
        if self.used + 2 * len(x) > self.max_bytes:
            if not self.full and self.log:
                self.log(f"voice: the recordings folder is full ({self.folder}): no more audio is kept")
            self.full = True
            return None
        import wave
        stamp = time.strftime("%Y%m%d-%H%M%S")
        k = 0
        while os.path.exists(path := os.path.join(self.folder, f"{stamp}-{k:02d}.wav")):
            k += 1
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        with open(os.path.join(self.folder, "manifest.jsonl"), "a") as mf:
            mf.write(json.dumps({"file": os.path.basename(path), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                 "seconds": round(len(x) / SR, 2), "emitted": " ".join(emitted),
                                 "final": " ".join(final), "why": why, **self.info}) + "\n")
        self.used += 2 * len(x) + 44
        return path


class VoiceSource:
    """A SpeechSource (fastcu/live/speech.py): final words and one `end` per utterance, from an audio
    input through the recognizer and the commit rule. `log` (e.g. print to stderr) gets one line per
    utterance: what was emitted and, if the model changed its mind after a word was emitted, what it
    finally heard."""

    def __init__(self, audio: AudioInput, recognizer: Recognizer, rule: CommitRule | str = DEFAULT_COMMIT,
                 eos_ms: int = 500, vad=None, log=None, clock=time.monotonic, silence_warn_s: float = 3.0):
        self.audio, self.rec, self.log, self.clock = audio, recognizer, log, clock
        self.listener = Listener(recognizer, rule, eos_ms=eos_ms, vad=vad)
        self.silence_warn_steps = int(silence_warn_s / STEP_S)
        self.heard: list[Heard] = []
        self.on_level = None                    # optional: called with the level (0..1) of every audio block
        self.recordings: Recordings | None = None   # --voice-save: the audio of each utterance, kept locally

    def events(self) -> Iterator[WordEvent]:
        zero_steps, warned = 0, False
        try:
            for chunk in self.audio.chunks():
                if not warned and self.log:
                    if np.any(chunk):
                        warned = True
                    else:
                        zero_steps += max(1, round(len(chunk) / STEP))
                        if zero_steps >= self.silence_warn_steps:
                            warned = True
                            self.log("voice: the microphone gives exact silence: on macOS allow the microphone "
                                     "for your terminal app (System Settings > Privacy & Security > Microphone)")
                if self.on_level is not None:
                    self.on_level(level01(chunk))
                heard = self.listener.push(chunk)
                if self.recordings is not None:
                    self.recordings.add(chunk, self.listener.active or bool(heard))
                yield from self._out(heard)
            yield from self._out(self.listener.close())
            if self.recordings is not None:         # the microphone closed with audio nothing was heard in
                self._keep(lambda: self.recordings.save([], [], why="closed"))
        except Exception:
            self.listener.drop()
            if self.recordings is not None:
                self.recordings.drop()
            raise
        finally:
            self.audio.close()

    def _keep(self, save) -> None:
        try:
            save()
        except Exception as e:                      # a full disk or a missing folder never stops the listening
            if self.log:
                self.log(f"voice: could not keep the recording ({type(e).__name__}: {e})")

    def _out(self, heard: list[Heard]) -> Iterator[WordEvent]:
        for h in heard:
            self.heard.append(h)
            if h.kind == END and self.recordings is not None:
                self._keep(lambda: self.recordings.save(h.info["emitted"], h.info["final"]))
            if h.kind == END and self.log:
                said = " ".join(h.info["emitted"])
                final = " ".join(h.info["final"])
                self.log(f"voice: heard \"{said}\"" + (f" (model's final: \"{final}\")" if final != said else ""))
            yield WordEvent(h.kind, h.text, self.clock())
