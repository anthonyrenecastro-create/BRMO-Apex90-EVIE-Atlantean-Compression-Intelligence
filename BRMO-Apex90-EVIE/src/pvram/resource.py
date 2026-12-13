"""Resource-aware context admission/pruning (pVRAM E43-E44 inspired).

Clean-room adaptation.  A bounded context table admits a new context only
after repeated sightings (candidate probation), scores resident contexts
by estimated marginal value (hits weighted by recency decay), and prunes
the lowest-value residents deterministically when over capacity.  This is
compared against unbounded tables and plain LRU-style caps in ablation;
it is not assumed to win.
"""
from __future__ import annotations


class ContextAdmissionPolicy:
    def __init__(self, capacity: int = 3000, probation_hits: int = 2,
                 candidate_capacity: int = 8192):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.probation_hits = probation_hits
        self.candidate_capacity = candidate_capacity
        self.residents: dict[bytes, list] = {}   # ctx -> [hits, last_step]
        self.candidates: dict[bytes, int] = {}
        self.step = 0
        self.admissions = 0
        self.prunes = 0
        self.rejections = 0

    def is_resident(self, ctx: bytes) -> bool:
        return ctx in self.residents

    def observe(self, ctx: bytes) -> bool:
        """Register a context sighting; return True if it may hold counts."""
        self.step += 1
        resident = self.residents.get(ctx)
        if resident is not None:
            resident[0] += 1
            resident[1] = self.step
            return True
        hits = self.candidates.get(ctx, 0) + 1
        if hits < self.probation_hits:
            if len(self.candidates) >= self.candidate_capacity and \
                    ctx not in self.candidates:
                # Deterministic eviction of an arbitrary-but-stable key.
                self.candidates.pop(min(self.candidates))
            self.candidates[ctx] = hits
            self.rejections += 1
            return False
        self.candidates.pop(ctx, None)
        self.residents[ctx] = [hits, self.step]
        self.admissions += 1
        if len(self.residents) > self.capacity:
            self._prune()
        return True

    def _score(self, entry: list) -> float:
        hits, last = entry
        age = self.step - last
        return hits / (1.0 + age / 4096.0)

    def _prune(self) -> None:
        # Prune down to 90% of capacity in one deterministic sweep.
        target = max(1, int(self.capacity * 0.9))
        ranked = sorted(self.residents.items(),
                        key=lambda kv: (self._score(kv[1]), kv[0]))
        for ctx, _ in ranked[:len(self.residents) - target]:
            del self.residents[ctx]
            self.prunes += 1

    def stats(self) -> dict:
        return {"residents": len(self.residents),
                "candidates": len(self.candidates),
                "admissions": self.admissions, "prunes": self.prunes,
                "rejections": self.rejections}
