"""EVIE-CE clean-room byte-transformer configurations and exact accounting.

Architecture (research target, implemented for PyTorch in torch_model.py when
torch is available; counted exactly here regardless):

- Vocabulary: 257 ids = 256 byte values + EOS (256). No PAD id; padding, if
  ever needed, must be masked explicitly and never used as a target.
- Pre-norm transformer blocks, RMSNorm, RoPE positions (no learned position
  table, so context length costs no parameters), no biases anywhere.
- Tied embedding/output head: one vocab x d_model matrix serves both.
- MLP expansion x4 (two matrices d->4d and 4d->d).
- Attention: fused QKV (d->3d) + output projection (d->d).

Exact parameter count:
    embedding            vocab * d
    per block            attn 4d^2 + mlp 8d^2 + 2 RMSNorm weights (2d)
    final RMSNorm        d
    total = vocab*d + L*(12d^2 + 2d) + d
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

VOCAB_SIZE = 257
EOS_ID = 256


@dataclass(frozen=True)
class EvieCEConfig:
    name: str
    d_model: int
    n_layer: int
    n_head: int
    context: int = 256
    vocab_size: int = VOCAB_SIZE
    mlp_expansion: int = 4
    rope_theta: float = 10000.0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_layer <= 0 or self.n_head <= 0:
            raise ValueError("dimensions must be positive")
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError("EVIE-CE vocabulary is fixed at 257 (256 bytes + EOS)")
        if not 2 <= self.context <= 4096:
            raise ValueError("context out of supported range")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def parameter_breakdown(self) -> dict:
        d, layers = self.d_model, self.n_layer
        embedding = self.vocab_size * d
        per_block = {
            "attention_qkv": 3 * d * d,
            "attention_out": d * d,
            "mlp_up": self.mlp_expansion * d * d,
            "mlp_down": self.mlp_expansion * d * d,
            "rmsnorm_x2": 2 * d,
        }
        per_block_total = sum(per_block.values())
        final_norm = d
        return {
            "embedding_tied_output": embedding,
            "per_block": per_block,
            "per_block_total": per_block_total,
            "blocks_total": layers * per_block_total,
            "final_rmsnorm": final_norm,
            "total": embedding + layers * per_block_total + final_norm,
        }

    def parameter_count(self) -> int:
        return self.parameter_breakdown()["total"]

    def tensor_count(self) -> int:
        """Weight tensors, for per-tensor quantization scale accounting.

        embedding(1) + per block [qkv, attn_out, mlp_up, mlp_down, norm, norm]
        + final norm(1).
        """
        return 1 + 6 * self.n_layer + 1

    def weight_bytes(self, precision: str) -> dict:
        """Stored weight bytes at a precision, with quantization overhead.

        INT8/INT4 assume one fp32 scale + one fp32 zero-point per tensor
        (8 bytes/tensor). INT4 packs two weights per byte (ceil). These are
        storage figures only; dequantization accuracy must be measured, not
        assumed. `hutter_counted_twice` doubles the stored bytes because the
        same weights must ship in both the compressor and the decompressor
        side of a Hutter-style combined submission accounting used here.
        """
        params = self.parameter_count()
        scales = 8 * self.tensor_count()
        if precision == "fp32":
            stored, overhead = 4 * params, 0
        elif precision == "fp16":
            stored, overhead = 2 * params, 0
        elif precision == "int8":
            stored, overhead = params + scales, scales
        elif precision == "int4":
            stored, overhead = math.ceil(params / 2) + scales, scales
        else:
            raise ValueError(f"unknown precision: {precision}")
        return {
            "precision": precision,
            "parameters": params,
            "stored_bytes": stored,
            "quantization_overhead_bytes": overhead,
            "hutter_counted_twice_bytes": 2 * stored,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["parameter_count"] = self.parameter_count()
        return d


# Presets spanning the directive's model-size ladder. Counts are exact for the
# architecture above; names are approximate targets, not rounded claims.
PRESETS: dict[str, EvieCEConfig] = {
    "evie-ce-0.5m": EvieCEConfig("evie-ce-0.5m", d_model=144, n_layer=2, n_head=4),
    "evie-ce-1m": EvieCEConfig("evie-ce-1m", d_model=200, n_layer=2, n_head=5),
    "evie-ce-2m": EvieCEConfig("evie-ce-2m", d_model=288, n_layer=2, n_head=4),
    "evie-ce-4m": EvieCEConfig("evie-ce-4m", d_model=256, n_layer=5, n_head=4),
    # Directive's initial research configuration: 6 layers, width 256, 4 heads.
    "evie-ce-6l256": EvieCEConfig("evie-ce-6l256", d_model=256, n_layer=6, n_head=4),
    "evie-ce-6m": EvieCEConfig("evie-ce-6m", d_model=320, n_layer=5, n_head=5),
    "evie-ce-8m": EvieCEConfig("evie-ce-8m", d_model=368, n_layer=5, n_head=4),
    # Original AZ-Transformer scale control: width 384, 6 layers, 6 heads.
    "evie-ce-10.72m": EvieCEConfig("evie-ce-10.72m", d_model=384, n_layer=6, n_head=6),
}


def preset_table() -> list[dict]:
    rows = []
    for cfg in PRESETS.values():
        row = cfg.to_dict()
        row["weight_bytes"] = {p: cfg.weight_bytes(p) for p in ("fp32", "fp16", "int8", "int4")}
        rows.append(row)
    return rows


if __name__ == "__main__":
    for cfg in PRESETS.values():
        wb = {p: cfg.weight_bytes(p)["stored_bytes"] for p in ("fp32", "int8", "int4")}
        print(f"{cfg.name:16s} d={cfg.d_model:3d} L={cfg.n_layer} H={cfg.n_head} "
              f"params={cfg.parameter_count():>10,} fp32={wb['fp32']:>10,} "
              f"int8={wb['int8']:>10,} int4={wb['int4']:>10,} "
              f"int4x2={2 * wb['int4']:>10,}")
