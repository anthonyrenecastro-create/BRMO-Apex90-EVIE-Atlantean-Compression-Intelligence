"""Configuration for the AZ-Transformer scientific control.

Two configurations are defined:

* ``research_config`` — the directive section 2 proposed configuration:
  byte vocab 257, context 256, width 384, 6 blocks, 6 heads, MLP x4,
  RMSNorm pre-norm, RoPE, tied embedding/output. This is a proposed
  configuration, not a claimed optimum.
* ``smoke_config`` — a tiny CPU configuration for Gate 1 smoke tests
  (overfit checks, causality/mask unit tests). Nothing about the smoke
  configuration is a capability claim.

Padding: there is no PAD id in the 257-id byte vocabulary. Sequences are
right-padded with id 0 and every padded position is excluded by explicit
attention and label masks, so id 0 in a padded slot is never a target and
never attended to. EOS (256) is a real trained token, never padding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int = 257
    context: int = 256
    d_model: int = 384
    n_layer: int = 6
    n_head: int = 6
    mlp_expansion: int = 4
    eos_id: int = 256
    pad_id: int = 0  # only ever used inside explicit masks; see module docstring
    rope_theta: float = 10000.0
    dropout: float = 0.0
    # Opt-in SPI branch. Off preserves original architecture/checkpoints.
    spi_mode: str = 'off'
    spi_grid: int = 8
    spi_scale: float = 0.1
    spi_aux: bool = False

    def __post_init__(self) -> None:
        if self.spi_mode not in ('off', 'coupled', 'lif', 'static', 'excitability', 'resource', 'feedback_off'):
            raise ValueError('unknown SPI mode')
        if type(self.spi_grid) is not int or not 4 <= self.spi_grid <= 16:
            raise ValueError('SPI grid side must be 4-16')
        if type(self.spi_scale) not in (int, float) or not math.isfinite(self.spi_scale) or not 0 <= self.spi_scale <= 1:
            raise ValueError('SPI residual scale must be finite and in [0,1]')
        if type(self.spi_aux) is not bool:
            raise ValueError('SPI auxiliary flag must be boolean')
        if self.spi_mode != 'off' and not 2 <= self.context <= 256:
            raise ValueError('SPI context must be 2-256 for bounded unroll')
        if self.n_head <= 0 or self.d_model <= 0 or self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def spi_active(self) -> bool:
        return self.spi_mode != 'off' and self.spi_scale > 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def d_mlp(self) -> int:
        return self.d_model * self.mlp_expansion

    def parameter_count(self) -> int:
        """Exact total parameter count (includes frozen SPI auxiliaries).

        embedding        vocab * d
        per block        attn qkv d*3d + attn out d*d
                         + mlp d*4d + mlp 4d*d
                         + 2 RMSNorm weights of size d
        final RMSNorm    d
        (No biases anywhere; the output head shares the embedding matrix.)
        """
        d, v = self.d_model, self.vocab_size
        per_block = (d * 3 * d) + (d * d) + (d * self.d_mlp) + (self.d_mlp * d) + 2 * d
        base = v * d + self.n_layer * per_block + d
        if self.spi_mode == 'off':
            return base
        n, a, b, o = self.spi_grid**2, 128, 256, 64
        # Full SPI including frozen auxiliary layers, plus two projections.
        pattern = a*b+b + b*b+b + b*a+a
        auxiliary = 4*(a*a+a)
        field = a*n+n + n*n + 4*n*o+o
        return base + pattern + auxiliary + field + d*(a+o)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TransformerConfig":
        return cls(**d)


def research_config() -> TransformerConfig:
    return TransformerConfig()


def smoke_config() -> TransformerConfig:
    return TransformerConfig(
        context=64, d_model=128, n_layer=2, n_head=4, mlp_expansion=4
    )
