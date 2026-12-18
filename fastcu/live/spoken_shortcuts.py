"""Local substitutions for exact phrases in a streaming speech hypothesis."""

from __future__ import annotations

import tomllib
from pathlib import Path


class SpokenShortcuts:
    def __init__(self, entries: dict, normalize):
        self.rules = {}
        for spoken, written in entries.items():
            phrase = tuple(normalize(spoken))
            if not phrase or not isinstance(written, str) or not written.split() or phrase in self.rules:
                raise ValueError("each spoken shortcut needs a distinct spoken phrase and nonempty text")
            self.rules[phrase] = written.split()
        self.prefixes = {phrase[:n] for phrase in self.rules for n in range(1, len(phrase))}
        self.lengths = sorted({len(phrase) for phrase in self.rules}, reverse=True)

    @classmethod
    def load(cls, path: Path, normalize):
        try:
            with path.open("rb") as file:
                entries = tomllib.load(file).get("shortcuts", {})
        except FileNotFoundError:
            return None
        if not isinstance(entries, dict):
            raise ValueError("spoken shortcuts need a [shortcuts] table")
        return cls(entries, normalize) if entries else None

    def __call__(self, hyp, *, final=False):
        words = tuple(word.casefold() for word, _ in hyp)
        out = []
        i = 0
        while i < len(words):
            if not final and words[i:] in self.prefixes:
                break  # a later word may complete a longer shortcut
            for n in self.lengths:
                phrase = words[i:i + n]
                if len(phrase) == n and phrase in self.rules:
                    confidence = min(conf for _, conf in hyp[i:i + n])
                    out.extend((word, confidence) for word in self.rules[phrase])
                    i += n
                    break
            else:
                out.append(hyp[i])
                i += 1
        return out
