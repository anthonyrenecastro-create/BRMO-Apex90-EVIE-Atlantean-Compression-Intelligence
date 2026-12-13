"""Semantic-gravity context retrieval prototype (pVRAM E1-E6 inspired).

Clean-room adaptation.  Past contexts are stored as lightweight feature
vectors (byte-class signature of the preceding window plus the last two
bytes).  Retrieval buckets by last byte, ranks candidates by a
positive-semidefinite diagonal metric distance, and weights their
observed next bytes by exp(-alpha*d^2 - beta*loss) * relevance, where
loss is the prototype's own historical predictive loss.  Everything
retrieved was observed earlier in the same stream, so encoder and
decoder hold identical state.  Bounded store; deterministic tie-breaks.
"""
from __future__ import annotations

import math

from .dist import Dist

WINDOW = 12


def _byte_class(b: int) -> int:
    if b in b"<>/=\"'":
        return 1
    if 48 <= b <= 57:
        return 2
    if (65 <= b <= 90) or (97 <= b <= 122):
        return 3
    if b in b" \t\n\r":
        return 4
    if b >= 0x80:
        return 5
    return 0


def features(history: bytes | bytearray) -> tuple:
    tail = bytes(history[-WINDOW:]).rjust(WINDOW, b"\x00")
    classes = tuple(_byte_class(b) for b in tail)
    last2 = tail[-2:]
    return classes, last2


class SemanticGravity:
    def __init__(self, capacity: int = 4096, bucket_scan: int = 96,
                 alpha: float = 0.35, beta: float = 0.15,
                 store_every: int = 2):
        self.capacity = capacity
        self.bucket_scan = bucket_scan
        self.alpha = alpha
        self.beta = beta
        self.store_every = store_every
        # bucket by last byte -> list of [classes, last2, next_byte, loss_ema, step]
        self.buckets: dict[int, list[list]] = {}
        self.size = 0
        self.step = 0

    def distribution(self, history: bytes | bytearray) -> Dist:
        if not history:
            return Dist.uniform()
        classes, last2 = features(history)
        bucket = self.buckets.get(history[-1], [])
        if not bucket:
            return Dist.uniform()
        counts: dict[int, float] = {}
        total_w = 0.0
        for proto in bucket[-self.bucket_scan:]:
            p_classes, p_last2, nxt, loss, _step = proto
            # Diagonal PSD metric: recent positions weigh more.
            d2 = 0.0
            for i, (a, b) in enumerate(zip(classes, p_classes)):
                if a != b:
                    d2 += 0.25 + 0.75 * (i + 1) / WINDOW
            relevance = 1.5 if p_last2 == last2 else 1.0
            w = math.exp(-self.alpha * d2 - self.beta * max(loss - 2.0, 0.0)) \
                * relevance
            counts[nxt] = counts.get(nxt, 0.0) + w
            total_w += w
        if total_w <= 0:
            return Dist.uniform()
        # Blend retrieved evidence with a uniform prior of strength 2.
        prior = 2.0
        floor = (prior / 256.0) / (total_w + prior)
        probs = {s: (c + prior / 256.0) / (total_w + prior)
                 for s, c in counts.items()}
        return Dist(floor, probs).normalized()

    def update(self, history: bytes | bytearray, symbol: int) -> None:
        self.step += 1
        if not history or self.step % self.store_every:
            return
        classes, last2 = features(history)
        bucket = self.buckets.setdefault(history[-1], [])
        bucket.append([classes, last2, symbol, 4.0, self.step])
        self.size += 1
        if self.size > self.capacity:
            # Evict oldest from the largest bucket (deterministic).
            biggest = max(self.buckets.items(), key=lambda kv: len(kv[1]))[0]
            self.buckets[biggest].pop(0)
            self.size -= 1
