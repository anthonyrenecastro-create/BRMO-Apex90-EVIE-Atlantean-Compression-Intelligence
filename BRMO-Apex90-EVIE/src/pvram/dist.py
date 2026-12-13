"""Sparse byte distributions: listed symbols + uniform floor for the rest.

Clean-room research code for Apex90.  A Dist is deterministic given the
same update history on encoder and decoder; probabilities are floats but
every consumer quantizes to integer frequencies before entropy coding, and
the quantization rule is part of the format.
"""
from __future__ import annotations

import math

ALPHABET = 256
FREQ_SCALE = 1 << 14          # plus <=256 min-frequency bumps < 2**15
LOG_FLOOR = -30.0


class Dist:
    __slots__ = ("floor", "probs")

    def __init__(self, floor: float, probs: dict[int, float]):
        self.floor = floor            # prob of each unlisted symbol
        self.probs = probs            # total prob of listed symbols

    @classmethod
    def uniform(cls) -> "Dist":
        return cls(1.0 / ALPHABET, {})

    def p(self, symbol: int) -> float:
        return self.probs.get(symbol, self.floor)

    def logp(self, symbol: int) -> float:
        return math.log(max(self.p(symbol), 1e-300))

    def total(self) -> float:
        return sum(self.probs.values()) + self.floor * (ALPHABET - len(self.probs))

    def normalized(self) -> "Dist":
        t = self.total()
        if t <= 0:
            return Dist.uniform()
        inv = 1.0 / t
        return Dist(self.floor * inv, {s: v * inv for s, v in self.probs.items()})

    def sharpen(self, gamma: float) -> "Dist":
        if gamma == 1.0:
            return self
        return Dist(self.floor ** gamma,
                    {s: v ** gamma for s, v in self.probs.items()}).normalized()

    def frequencies(self) -> list[int]:
        """Quantize to integer frequencies, each >=1, total <= 2**15."""
        scale = FREQ_SCALE - ALPHABET
        base = max(1, int(self.floor * scale + 0.5))
        freqs = [base] * ALPHABET
        for sym, prob in self.probs.items():
            freqs[sym] = max(1, int(prob * scale + 0.5))
        return freqs

    def interval(self, symbol: int) -> tuple[int, int, int]:
        """(cum, freq, total) identical to frequencies() without building it."""
        scale = FREQ_SCALE - ALPHABET
        base = max(1, int(self.floor * scale + 0.5))
        listed = {s: max(1, int(v * scale + 0.5)) for s, v in self.probs.items()}
        total = base * (ALPHABET - len(listed)) + sum(listed.values())
        cum = base * symbol
        for sym, freq in listed.items():
            if sym < symbol:
                cum += freq - base
        return cum, listed.get(symbol, base), total


def linear_mix(dists: list[Dist], weights: list[float]) -> Dist:
    # Every symbol starts at the mixed floor; listed symbols add the
    # excess over their own component's floor.  Exact and single-pass.
    floor = sum(w * d.floor for d, w in zip(dists, weights) if w)
    probs: dict[int, float] = {}
    for dist, w in zip(dists, weights):
        if w == 0.0:
            continue
        for sym, prob in dist.probs.items():
            probs[sym] = probs.get(sym, floor) + w * (prob - dist.floor)
    return Dist(floor, probs).normalized()
