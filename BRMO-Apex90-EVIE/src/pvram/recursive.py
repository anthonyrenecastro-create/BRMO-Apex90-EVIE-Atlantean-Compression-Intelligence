"""Causal recursive predictor weighting (pVRAM E12-E13 inspired).

Clean-room adaptation, NOT a reproduction of the missing original E1-E48
specification.  Each predictor keeps exponentially-decayed loss histories
at several timescales; weights are a softmax over negative loss, so only
past bytes influence the weight used for the next byte (causal).
"""
from __future__ import annotations

import math


class CausalRecursiveWeighting:
    def __init__(self, n: int, alphas=(0.05, 0.005, 0.0005),
                 timescale_weights=(0.5, 0.35, 0.15), beta: float = 3.0):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self.alphas = tuple(alphas)
        self.timescale_weights = tuple(timescale_weights)
        self.beta = beta
        # losses[i][k]: EMA of -log2 p_i at timescale k; init at uniform loss.
        self.losses = [[8.0] * len(self.alphas) for _ in range(n)]
        self.steps = 0

    def combined_losses(self) -> list[float]:
        return [sum(w * loss for w, loss in zip(self.timescale_weights, row))
                for row in self.losses]

    def weights(self) -> list[float]:
        losses = self.combined_losses()
        best = min(losses)
        raw = [math.exp(-self.beta * (loss - best)) for loss in losses]
        total = sum(raw)
        return [r / total for r in raw]

    def update(self, logps: list[float]) -> None:
        """logps[i] = natural log prob predictor i gave the actual byte."""
        if len(logps) != self.n:
            raise ValueError("logps length mismatch")
        inv_ln2 = 1.0 / math.log(2.0)
        for i, logp in enumerate(logps):
            loss = -logp * inv_ln2
            row = self.losses[i]
            for k, alpha in enumerate(self.alphas):
                row[k] += alpha * (loss - row[k])
        self.steps += 1
