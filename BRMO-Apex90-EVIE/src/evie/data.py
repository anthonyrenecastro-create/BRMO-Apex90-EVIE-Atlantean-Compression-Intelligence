"""Streaming / memory-mapped corpus loading and reproducible manifests.

The corpus is never loaded whole into RAM: files are memory-mapped and
training windows are sampled by offset. Batch order is a pure function of
(seed, step), so a run can be reproduced or resumed exactly from its manifest
plus checkpoint step.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np


class MmapCorpus:
    """Random-access byte corpus over one or more memory-mapped files."""

    def __init__(self, paths: list[str | Path]):
        if not paths:
            raise ValueError("at least one corpus file is required")
        self.paths = [Path(p) for p in paths]
        self._files = []
        self._maps = []
        self._sizes = []
        for p in self.paths:
            fh = open(p, "rb")
            size = os.fstat(fh.fileno()).st_size
            if size == 0:
                fh.close()
                raise ValueError(f"empty corpus file: {p}")
            self._files.append(fh)
            self._maps.append(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))
            self._sizes.append(size)
        self.total_bytes = sum(self._sizes)
        self._offsets = np.cumsum([0] + self._sizes)

    def close(self) -> None:
        for m in self._maps:
            m.close()
        for fh in self._files:
            fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def read_span(self, start: int, length: int) -> bytes:
        """Read `length` bytes at global offset `start` (must not wrap)."""
        if start < 0 or start + length > self.total_bytes:
            raise ValueError("span out of corpus bounds")
        idx = int(np.searchsorted(self._offsets, start, side="right") - 1)
        local = start - int(self._offsets[idx])
        if local + length <= self._sizes[idx]:
            return bytes(self._maps[idx][local:local + length])
        # Span crosses a file boundary: assemble piecewise (rare, small).
        out = bytearray()
        pos, remaining = start, length
        while remaining > 0:
            i = int(np.searchsorted(self._offsets, pos, side="right") - 1)
            loc = pos - int(self._offsets[i])
            take = min(remaining, self._sizes[i] - loc)
            out += self._maps[i][loc:loc + take]
            pos += take
            remaining -= take
        return bytes(out)

    def sha256(self) -> str:
        h = hashlib.sha256()
        for m in self._maps:
            for i in range(0, len(m), 1 << 20):
                h.update(m[i:i + (1 << 20)])
        return h.hexdigest()

    def batch(self, *, seed: int, step: int, batch_size: int, context: int):
        """Deterministic (inputs, targets) uint8 arrays for one step.

        Each row is `context` input bytes followed by the next byte as target
        at every position (shifted), i.e. inputs = window[:-1],
        targets = window[1:] for a window of context+1 bytes. Offsets are
        drawn from random.Random(seed, step) so resume reproduces order.
        """
        if self.total_bytes <= context + 1:
            raise ValueError("corpus too small for context")
        rng = random.Random(f"evie-ce:{seed}:{step}")
        max_start = self.total_bytes - context - 1
        inputs = np.empty((batch_size, context), dtype=np.uint8)
        targets = np.empty((batch_size, context), dtype=np.uint8)
        for row in range(batch_size):
            start = rng.randrange(max_start)
            window = np.frombuffer(self.read_span(start, context + 1), dtype=np.uint8)
            inputs[row] = window[:-1]
            targets[row] = window[1:]
        return inputs, targets


def lr_at(step: int, *, base_lr: float, warmup_steps: int, total_steps: int,
          min_ratio: float = 0.1) -> float:
    """Linear warmup then cosine decay to min_ratio * base_lr."""
    import math
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr * min_ratio
    progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def write_manifest(path: str | Path, *, config: dict, corpus: MmapCorpus,
                   seed: int, hyper: dict, extra: dict | None = None) -> dict:
    """Write a reproducible training manifest (JSON) and return it."""
    manifest = {
        "schema": "evie-ce-manifest/v1",
        "created_unix": int(time.time()),
        "seed": seed,
        "config": config,
        "hyperparameters": hyper,
        "corpus": {
            "files": [str(p) for p in corpus.paths],
            "total_bytes": corpus.total_bytes,
            "sha256": corpus.sha256(),
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "batch_order": "random.Random((seed, step)) offsets over mmap corpus",
    }
    if extra:
        manifest.update(extra)
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
