"""Cognitive-temperature / regime controller (pVRAM E16-E19 inspired).

Clean-room adaptation.  Temperature is an EMA of recent predictive loss
(bits/byte), tracked globally and per byte-class regime of the preceding
byte.  Predictable regimes sharpen the distribution (gamma > 1);
surprising regimes flatten it.  All state is causal.
"""
from __future__ import annotations

import math

REGIMES = ("markup", "digit", "alpha", "space", "utf8", "other")


def regime_of(history: bytes | bytearray) -> str:
    if not history:
        return "other"
    b = history[-1]
    if b in b"<>/=\"'":
        return "markup"
    if 48 <= b <= 57:
        return "digit"
    if (65 <= b <= 90) or (97 <= b <= 122):
        return "alpha"
    if b in b" \t\n\r":
        return "space"
    if b >= 0x80:
        return "utf8"
    return "other"


class CognitiveTemperature:
    def __init__(self, alpha: float = 0.02, regime_alpha: float = 0.01,
                 strength: float = 0.12, gamma_min: float = 0.75,
                 gamma_max: float = 1.30):
        self.alpha = alpha
        self.regime_alpha = regime_alpha
        self.strength = strength
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.temperature = 8.0
        self.regime_temp = {r: 8.0 for r in REGIMES}
        self.regime_counts = {r: 0 for r in REGIMES}

    def gamma(self, history: bytes | bytearray) -> float:
        regime = regime_of(history)
        # Only trust a regime estimate after it has some evidence.
        if self.regime_counts[regime] < 32:
            local = self.temperature
        else:
            local = self.regime_temp[regime]
        gamma = 1.0 + self.strength * (self.temperature - local)
        return min(self.gamma_max, max(self.gamma_min, gamma))

    def adaptation_scale(self, history: bytes | bytearray) -> float:
        """Faster mixer adaptation when the regime is hotter than average."""
        regime = regime_of(history)
        ratio = self.regime_temp[regime] / max(self.temperature, 1e-9)
        return min(2.0, max(0.5, ratio))

    def update(self, history: bytes | bytearray, logp: float) -> None:
        loss = -logp / math.log(2.0)
        self.temperature += self.alpha * (loss - self.temperature)
        regime = regime_of(history)
        self.regime_temp[regime] += self.regime_alpha * (
            loss - self.regime_temp[regime])
        self.regime_counts[regime] += 1
