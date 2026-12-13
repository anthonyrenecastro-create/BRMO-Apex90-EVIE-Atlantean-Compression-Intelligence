"""SYNTHETIC smoke-test data. This is not real text and not a benchmark.

Directive section 2: "Use synthetic data only for smoke tests, clearly
marked." This module deterministically generates templated pseudo-text
so Gate 1 can check that the Transformer trains (loss goes down on a
fixed batch) without any external dataset download. It must never be
used for capability claims.
"""

from __future__ import annotations

import hashlib
import random

_SUBJECTS = ["the small model", "a byte stream", "the control run", "this synthetic corpus"]
_VERBS = ["counts", "repeats", "predicts", "stores"]
_OBJECTS = ["simple patterns", "short tokens", "fixed windows", "plain markers"]
_TAILS = ["again and again", "in order", "without noise", "for the smoke test"]


def synthetic_corpus(seed: int = 1234, n_sentences: int = 240) -> str:
    """Deterministic templated text. Same seed -> same corpus, always."""
    rng = random.Random(seed)
    sentences = []
    for i in range(n_sentences):
        s = _SUBJECTS[i % len(_SUBJECTS)]
        v = _VERBS[rng.randrange(len(_VERBS))]
        o = _OBJECTS[rng.randrange(len(_OBJECTS))]
        t = _TAILS[i % len(_TAILS)]
        sentences.append(f"{s} {v} {o} {t}.")
    return " ".join(sentences)


def corpus_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_windows(ids: list[int], context: int, n_windows: int) -> list[list[int]]:
    """First ``n_windows`` non-overlapping windows of length ``context``."""
    windows = []
    for start in range(0, len(ids) - context + 1, context):
        windows.append(ids[start : start + context])
        if len(windows) >= n_windows:
            break
    if not windows:
        raise ValueError("corpus too short for one window")
    return windows
