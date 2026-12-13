"""Deterministic fixed-point logistic context mixer (HRM-inspired).

Clean-room implementation.  Geometric (log-domain) mixing:
    log P(x) ~ sum_i w_i * log p_i(x)
Weights live on a fixed-point grid (multiples of 1/1024, summing to 1)
and are updated by projected online gradient descent on cross-entropy:
    dL/dw_i = E_P[log p_i] - log p_i(x)
then projected to the simplex and re-quantized by largest remainder, so
encoder and decoder states are bit-identical integers.
"""
from __future__ import annotations

import math

from pvram.dist import ALPHABET, Dist

GRID = 1024


def _project_quantize(weights: list[float]) -> list[int]:
    clipped = [max(0.0, w) for w in weights]
    total = sum(clipped)
    if total <= 0:
        clipped = [1.0] * len(weights)
        total = float(len(weights))
    scaled = [w / total * GRID for w in clipped]
    ints = [int(s) for s in scaled]
    remainder = GRID - sum(ints)
    order = sorted(range(len(weights)),
                   key=lambda i: (-(scaled[i] - ints[i]), i))
    for i in order[:remainder]:
        ints[i] += 1
    return ints


class FixedPointLogisticMixer:
    def __init__(self, n: int, lr: float = 0.01):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self.lr = lr
        self.weight_ints = _project_quantize([1.0] * n)
        self._last_dists: list[Dist] = []
        self._last_mixed: Dist | None = None

    def weights(self) -> list[float]:
        return [w / GRID for w in self.weight_ints]

    def mix(self, dists: list[Dist]) -> Dist:
        if len(dists) != self.n:
            raise ValueError("dists length mismatch")
        self._last_dists = dists
        weights = self.weights()
        symbols: set[int] = set()
        for d in dists:
            symbols.update(d.probs)
        log_floor = sum(w * math.log(max(d.floor, 1e-300))
                        for d, w in zip(dists, weights))
        log_probs = {}
        for sym in symbols:
            log_probs[sym] = sum(
                w * math.log(max(d.p(sym), 1e-300))
                for d, w in zip(dists, weights))
        peak = max([log_floor, *log_probs.values()])
        floor_mass = math.exp(log_floor - peak)
        probs = {s: math.exp(lp - peak) for s, lp in log_probs.items()}
        mixed = Dist(floor_mass, probs).normalized()
        self._last_mixed = mixed
        return mixed

    def update(self, symbol: int, lr_scale: float = 1.0) -> None:
        if not self._last_dists or self._last_mixed is None:
            return
        mixed = self._last_mixed
        weights = self.weights()
        new_weights = []
        for dist, w in zip(self._last_dists, weights):
            # E_P[log p_i] over listed symbols + aggregated floor mass.
            expect = 0.0
            listed_mass = 0.0
            for sym, prob in mixed.probs.items():
                expect += prob * math.log(max(dist.p(sym), 1e-300))
                listed_mass += prob
            floor_mass = max(0.0, 1.0 - listed_mass)
            expect += floor_mass * math.log(max(dist.floor, 1e-300))
            grad = expect - math.log(max(dist.p(symbol), 1e-300))
            new_weights.append(w - self.lr * lr_scale * grad)
        self.weight_ints = _project_quantize(new_weights)
