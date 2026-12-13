"""Apex90 HRM/pVRAM ensemble predictor + range-coded archive.

Clean-room research code.  Component predictors are adaptive order-0..3
context models; optional mechanisms (each independently toggleable for
ablation): fixed-point logistic mixing, causal recursive weighting,
cognitive-temperature sharpening, fractal hierarchy component, knowledge
diffusion from prefix-sibling contexts, semantic-gravity retrieval, and
resource-aware admission for order-3 contexts.

The archive uses the existing src/brmo/apex90.py range coder with
quantized frequencies (total <= 2**15).  Header: magic, config flags,
original length, SHA-256.  Decoder rebuilds identical state causally.
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "brmo"))

from apex90 import ArchiveError, RangeDecoder, RangeEncoder  # noqa: E402
from pvram.dist import Dist, linear_mix  # noqa: E402
from pvram.fractal import CountTable, FractalHierarchy, diffuse  # noqa: E402
from pvram.recursive import CausalRecursiveWeighting  # noqa: E402
from pvram.resource import ContextAdmissionPolicy  # noqa: E402
from pvram.semantic import SemanticGravity  # noqa: E402
from pvram.temperature import CognitiveTemperature  # noqa: E402

from .mixer import FixedPointLogisticMixer  # noqa: E402

MAGIC = b"APXH"
HEADER = struct.Struct(">4sBQ32s")
FLAG_BITS = {"logistic": 1, "recursive": 2, "temperature": 4, "fractal": 8,
             "diffusion": 16, "semantic": 32, "resource": 64}


@dataclass
class EnsembleConfig:
    logistic: bool = False
    recursive: bool = False
    temperature: bool = False
    fractal: bool = False
    diffusion: bool = False
    semantic: bool = False
    resource: bool = False
    order: int = 3            # max context order of base components
    resource_capacity: int = 3000

    def flags(self) -> int:
        value = 0
        for name, bit in FLAG_BITS.items():
            if getattr(self, name):
                value |= bit
        return value

    @classmethod
    def from_flags(cls, flags: int) -> "EnsembleConfig":
        cfg = cls()
        for name, bit in FLAG_BITS.items():
            setattr(cfg, name, bool(flags & bit))
        return cfg


class EnsemblePredictor:
    def __init__(self, config: EnsembleConfig | None = None):
        self.config = config or EnsembleConfig()
        cfg = self.config
        self.tables = [CountTable() for _ in range(cfg.order + 1)]
        self.prefix_table = CountTable()   # diffusion siblings: first byte
        self.n_base = cfg.order + 1
        self.n_components = self.n_base + bool(cfg.fractal) + bool(cfg.semantic)
        self.mixer = FixedPointLogisticMixer(self.n_components) \
            if cfg.logistic else None
        self.weighter = CausalRecursiveWeighting(self.n_components) \
            if cfg.recursive else None
        self.temperature = CognitiveTemperature() if cfg.temperature else None
        self.fractal = FractalHierarchy() if cfg.fractal else None
        self.semantic = SemanticGravity() if cfg.semantic else None
        self.policy = ContextAdmissionPolicy(cfg.resource_capacity) \
            if cfg.resource else None
        self._last_components: list[Dist] = []
        self._last_mixed: Dist | None = None

    def _context(self, history: bytes | bytearray, order: int) -> bytes:
        if order == 0:
            return b""
        return bytes(history[-order:]).rjust(order, b"\x00")

    def components(self, history: bytes | bytearray) -> list[Dist]:
        cfg = self.config
        dists: list[Dist] = []
        prior = Dist.uniform()
        for order in range(cfg.order + 1):
            ctx = self._context(history, order)
            if order == cfg.order and self.policy is not None and \
                    not self.policy.is_resident(ctx):
                dist = prior  # not admitted: back off entirely
            else:
                alpha = 2.0 if order else 1.0
                dist = self.tables[order].distribution(ctx, prior, alpha)
            if order == cfg.order and cfg.diffusion and len(history) >= 2:
                sibling = self.prefix_table.distribution(
                    bytes(history[-2:-1]), prior, alpha=4.0)
                counts = self.tables[order].tables.get(ctx, {})
                total = self.tables[order].totals.get(ctx, 0)
                sparsity = len(counts) / (total + len(counts)) if total else 1.0
                dist = diffuse(dist, sibling, sparsity)
            dists.append(dist)
            prior = dist
        if self.fractal is not None:
            dists.append(self.fractal.distribution(history))
        if self.semantic is not None:
            dists.append(self.semantic.distribution(history))
        return dists

    def distribution(self, history: bytes | bytearray) -> Dist:
        dists = self.components(history)
        self._last_components = dists
        if self.mixer is not None:
            mixed = self.mixer.mix(dists)
            if self.weighter is not None:
                # Blend logistic output with recursive-weighted linear mix.
                linear = linear_mix(dists, self.weighter.weights())
                mixed = linear_mix([mixed, linear], [0.5, 0.5])
        elif self.weighter is not None:
            mixed = linear_mix(dists, self.weighter.weights())
        else:
            mixed = linear_mix(dists, [1.0 / len(dists)] * len(dists))
        if self.temperature is not None:
            mixed = mixed.sharpen(self.temperature.gamma(history))
        self._last_mixed = mixed
        return mixed

    def update(self, history: bytes | bytearray, symbol: int) -> None:
        cfg = self.config
        if self.weighter is not None and self._last_components:
            self.weighter.update([d.logp(symbol)
                                  for d in self._last_components])
        if self.mixer is not None:
            scale = self.temperature.adaptation_scale(history) \
                if self.temperature is not None else 1.0
            self.mixer.update(symbol, lr_scale=scale)
        if self.temperature is not None and self._last_mixed is not None:
            self.temperature.update(history, self._last_mixed.logp(symbol))
        for order in range(cfg.order + 1):
            ctx = self._context(history, order)
            if order == cfg.order and self.policy is not None:
                if not self.policy.observe(ctx):
                    continue
            self.tables[order].update(ctx, symbol)
        if len(history) >= 2:
            self.prefix_table.update(bytes(history[-2:-1]), symbol)
        if self.fractal is not None:
            self.fractal.update(history, symbol)
        if self.semantic is not None:
            self.semantic.update(history, symbol)


def compress(data: bytes, config: EnsembleConfig | None = None) -> bytes:
    cfg = config or EnsembleConfig()
    predictor = EnsemblePredictor(cfg)
    enc = RangeEncoder()
    history = bytearray()
    for symbol in data:
        dist = predictor.distribution(history)
        enc.encode(*dist.interval(symbol))
        predictor.update(history, symbol)
        history.append(symbol)
    payload = enc.flush() if data else b""
    header = HEADER.pack(MAGIC, cfg.flags(), len(data),
                         hashlib.sha256(data).digest())
    return header + payload


def decompress(archive: bytes) -> bytes:
    if len(archive) < HEADER.size:
        raise ArchiveError("archive shorter than header")
    magic, flags, length, digest = HEADER.unpack(archive[:HEADER.size])
    if magic != MAGIC:
        raise ArchiveError("bad magic")
    if flags & ~sum(FLAG_BITS.values()):
        raise ArchiveError("unknown flags")
    payload = archive[HEADER.size:]
    if length == 0:
        if hashlib.sha256(b"").digest() != digest:
            raise ArchiveError("SHA-256 mismatch for empty payload")
        return b""
    if len(payload) < 5:
        raise ArchiveError("payload truncated")
    predictor = EnsemblePredictor(EnsembleConfig.from_flags(flags))
    dec = RangeDecoder(payload)
    out = bytearray()
    while len(out) < length:
        dist = predictor.distribution(out)
        freqs = dist.frequencies()
        total = sum(freqs)
        cum = dec.decode_cum(total)
        acc = 0
        symbol = 255
        for sym, freq in enumerate(freqs):
            if cum < acc + freq:
                symbol = sym
                break
            acc += freq
        dec.update(acc, freqs[symbol])
        predictor.update(out, symbol)
        out.append(symbol)
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ArchiveError("SHA-256 mismatch")
    return bytes(out)
