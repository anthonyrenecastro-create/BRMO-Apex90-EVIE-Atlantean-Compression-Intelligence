"""EVIE-CE transformer definition for PyTorch environments (optional).

PyTorch is NOT installed in the current VM and must not be installed for this
scaffold; importing this module without torch raises a clear error and the
NumPy smoke path (model_numpy.py) is used instead. Where torch exists, this
defines the exact architecture counted in config.py: pre-norm RMSNorm blocks,
RoPE, no biases, tied embedding/output, MLP x4, 257-id byte vocabulary.
Training supports CPU and, when available and explicitly requested, CUDA;
competition inference remains deterministic single-core CPU by design.
"""
from __future__ import annotations

from .config import EvieCEConfig

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "PyTorch is not installed; use the NumPy smoke model "
        "(src/evie/model_numpy.py) or run in an environment with torch."
    ) from exc


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def _rope_tables(context: int, head_dim: int, theta: float, device):
    pos = torch.arange(context, device=device, dtype=torch.float32)
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    angles = torch.outer(pos, freqs)
    return angles.cos(), angles.sin()


def _apply_rope(x, cos, sin):
    # x: (batch, heads, seq, head_dim)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class Block(nn.Module):
    def __init__(self, cfg: EvieCEConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.mlp_up = nn.Linear(d, cfg.mlp_expansion * d, bias=False)
        self.mlp_down = nn.Linear(cfg.mlp_expansion * d, d, bias=False)

    def forward(self, x, cos, sin):
        cfg = self.cfg
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, cfg.n_head, cfg.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        q, k = _apply_rope(q, cos[:t], sin[:t]), _apply_rope(k, cos[:t], sin[:t])
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_out(attn.transpose(1, 2).reshape(b, t, d))
        x = x + self.mlp_down(F.gelu(self.mlp_up(self.norm2(x))))
        return x


class EvieCETransformer(nn.Module):
    def __init__(self, cfg: EvieCEConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.final_norm = RMSNorm(cfg.d_model)
        cos, sin = _rope_tables(cfg.context, cfg.head_dim, cfg.rope_theta, "cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        # Tied output head: logits use the embedding matrix directly.

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids):
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        return self.final_norm(x) @ self.embedding.weight.T

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def select_device(requested: str = "cpu") -> "torch.device":
    """CPU by default; CUDA only when explicitly requested and available."""
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if requested != "cpu":
        raise ValueError(f"unknown device: {requested}")
    return torch.device("cpu")
