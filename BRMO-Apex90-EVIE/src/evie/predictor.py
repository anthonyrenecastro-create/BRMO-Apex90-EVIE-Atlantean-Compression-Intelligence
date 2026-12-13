"""Deterministic probability-export interface for the range coder.

Any EVIE-CE predictor (NumPy smoke model now, transformer later) exposes
next-symbol probabilities over 257 ids. For entropy coding those probabilities
are quantized to integer frequencies summing to TOTAL (2^14), every symbol
getting frequency >= 1 so no symbol is ever unencodable. Quantization is a
pure function of the probability vector: encoder and decoder, given identical
model state and context, derive identical cumulative tables. Bit-exactness
across machines additionally requires fixed-point inference (future native
work); float inference is deterministic only on identical hardware/software,
which is recorded as a limitation, not hidden.
"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

VOCAB = 257
TOTAL_FREQ = 1 << 14


class BytePredictor(Protocol):
    context: int

    def predict_proba(self, contexts: np.ndarray) -> np.ndarray:
        """contexts (batch, K) int ids -> (batch, 257) probabilities."""
        ...


def quantize_frequencies(probs: Sequence[float], total: int = TOTAL_FREQ) -> np.ndarray:
    """Probabilities -> integer frequencies, each >= 1, summing to `total`.

    Largest-remainder apportionment after reserving 1 per symbol; ties break
    toward lower symbol ids, so the result is fully deterministic.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.shape != (VOCAB,):
        raise ValueError(f"expected {VOCAB} probabilities, got shape {p.shape}")
    if not np.all(np.isfinite(p)) or (p < 0).any() or p.sum() <= 0:
        raise ValueError("probabilities must be finite, non-negative, positive-sum")
    p = p / p.sum()
    remaining = total - VOCAB
    raw = p * remaining
    freq = 1 + np.floor(raw).astype(np.int64)
    leftover = total - int(freq.sum())
    if leftover > 0:
        remainders = raw - np.floor(raw)
        order = np.lexsort((np.arange(VOCAB), -remainders))
        freq[order[:leftover]] += 1
    assert int(freq.sum()) == total and (freq >= 1).all()
    return freq


def cumulative_frequencies(probs: Sequence[float],
                           total: int = TOTAL_FREQ) -> np.ndarray:
    """Cumulative table of length 258 for range-coder interval lookup."""
    freq = quantize_frequencies(probs, total)
    cum = np.empty(VOCAB + 1, dtype=np.int64)
    cum[0] = 0
    np.cumsum(freq, out=cum[1:])
    return cum


def cross_entropy_bits(probs: np.ndarray, targets: np.ndarray) -> float:
    """Total -log2 p(target) over rows; divide by byte count for bpb."""
    p = np.maximum(probs[np.arange(len(targets)), targets], 1e-300)
    return float(-np.log2(p).sum())
