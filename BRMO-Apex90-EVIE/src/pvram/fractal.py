"""Fractal context hierarchy (pVRAM E27-E30 inspired) + knowledge
diffusion smoothing (E17 inspired).  Clean-room adaptations.

Hierarchy levels: corpus (order-0), line, markup-state, word-prefix and
byte order-1 contexts, each an adaptive count table; level weights adapt
by causal recursive loss weighting.  Diffusion borrows probability mass
from sibling contexts sharing a prefix byte, with strength driven by
context sparsity -- compared against plain interpolation in ablation.
"""
from __future__ import annotations

from .dist import Dist, linear_mix
from .recursive import CausalRecursiveWeighting


class CountTable:
    """Adaptive counts keyed by context, rescaled to stay bounded."""

    def __init__(self, rescale_at: int = 1 << 13):
        self.tables: dict[bytes, dict[int, int]] = {}
        self.totals: dict[bytes, int] = {}
        self.rescale_at = rescale_at

    def distribution(self, ctx: bytes, prior: Dist, alpha: float) -> Dist:
        counts = self.tables.get(ctx)
        if not counts:
            return prior
        total = self.totals[ctx]
        # PPM-C style escape: backoff weight grows with distinct symbols,
        # so unseen-symbol mass never collapses on incompressible data.
        esc = max(alpha, float(len(counts)))
        denom = total + esc
        floor = esc * prior.floor / denom
        # Prior-listed symbols keep their backoff mass even when absent
        # from this context; only truly unlisted symbols get the floor.
        probs = {sym: esc * prob / denom for sym, prob in prior.probs.items()}
        for sym, c in counts.items():
            probs[sym] = probs.get(sym, floor) + c / denom
        return Dist(floor, probs).normalized()

    def update(self, ctx: bytes, symbol: int) -> None:
        counts = self.tables.get(ctx)
        if counts is None:
            counts = self.tables[ctx] = {}
            self.totals[ctx] = 0
        counts[symbol] = counts.get(symbol, 0) + 1
        self.totals[ctx] += 1
        if self.totals[ctx] >= self.rescale_at:
            new = {s: (c + 1) >> 1 for s, c in counts.items()}
            self.tables[ctx] = new
            self.totals[ctx] = sum(new.values())


def _word_context(history: bytes | bytearray) -> bytes:
    word = bytearray()
    for b in reversed(history[-16:]):
        if (65 <= b <= 90) or (97 <= b <= 122):
            word.append(b)
        else:
            break
    return bytes(reversed(word[-4:]))


def _line_context(history: bytes | bytearray) -> bytes:
    tail = bytes(history[-64:])
    nl = tail.rfind(b"\n")
    line = tail[nl + 1:] if nl >= 0 else tail
    return line[:2] + b"|" + bytes([min(len(line), 63)])


def _markup_context(history: bytes | bytearray) -> bytes:
    tail = bytes(history[-128:])
    inside = tail.rfind(b"<") > tail.rfind(b">")
    return (b"M" if inside else b"T") + bytes(history[-1:])


class FractalHierarchy:
    LEVELS = ("corpus", "line", "markup", "word", "byte")

    def __init__(self):
        self.tables = {name: CountTable() for name in self.LEVELS}
        self.weighter = CausalRecursiveWeighting(len(self.LEVELS), beta=2.0)
        self._last_dists: list[Dist] = []

    def _contexts(self, history: bytes | bytearray) -> list[bytes]:
        return [b"", _line_context(history), _markup_context(history),
                _word_context(history), bytes(history[-1:])]

    def distribution(self, history: bytes | bytearray) -> Dist:
        prior = Dist.uniform()
        dists = []
        for name, ctx in zip(self.LEVELS, self._contexts(history)):
            dist = self.tables[name].distribution(ctx, prior, alpha=4.0)
            dists.append(dist)
            prior = dist  # coarse-to-fine prior chaining
        self._last_dists = dists
        return linear_mix(dists, self.weighter.weights())

    def update(self, history: bytes | bytearray, symbol: int) -> None:
        if self._last_dists:
            self.weighter.update([d.logp(symbol) for d in self._last_dists])
        for name, ctx in zip(self.LEVELS, self._contexts(history)):
            self.tables[name].update(ctx, symbol)


def diffuse(dist: Dist, sibling: Dist, sparsity: float,
            max_alpha: float = 0.35) -> Dist:
    """P* = (1-a)P + a*sibling, a grows with context sparsity in [0,1]."""
    a = max_alpha * min(1.0, max(0.0, sparsity))
    if a == 0.0:
        return dist
    return linear_mix([dist, sibling], [1.0 - a, a])
