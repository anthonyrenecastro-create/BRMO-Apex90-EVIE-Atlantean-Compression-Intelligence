"""AZ-Transformer: a small decoder-only causal Transformer, from scratch.

Gate 1 scientific control for AZ-LLM (directive section 2). Standard
components only: RMSNorm pre-norm blocks, RoPE position encoding, causal
self-attention, GELU MLP, tied embedding/output head, no biases.

Masking contract (directive section 2): the training objective is defined
on labels, not inputs:

    L = -sum_t mask_t * log p(x_t | x_<t) / sum_t mask_t

``lm_loss`` takes an explicit per-position label mask. Padding is
right-padding with id 0 plus explicit masks; EOS (256) is a real token
and is trained like any other.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig


class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(var + 1e-6)
        return (xf * self.weight.float()).to(dtype)


def build_rope_cache(context: int, head_dim: int, theta: float, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(context, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    return freqs.cos().to(device), freqs.sin().to(device)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D). cos/sin: (T, D/2). Interleaved RoPE."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    s = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    out = torch.stack([out1, out2], dim=-1).flatten(-2)
    return out.to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        cos, sin = build_rope_cache(cfg.context, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, D). key_padding_mask: (B, T) with 1 = real token, 0 = pad."""
        B, T, D = x.shape
        H, Dh = self.cfg.n_head, self.cfg.head_dim
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, Dh)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)  # (B, H, T, Dh)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)  # (B, H, T, T)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        if key_padding_mask is not None:
            pad_keys = key_padding_mask == 0  # (B, T)
            scores = scores.masked_fill(pad_keys[:, None, None, :], float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attn = self.drop(attn)
        y = attn @ v  # (B, H, T, Dh)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.out(y)


class MLP(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.proj = nn.Linear(cfg.d_mlp, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class AZTransformer(nn.Module):
    """Decoder-only causal LM over the 257-id byte vocabulary."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(self._init_weights)
        # Instantiate after the original initialization so matched seeds share
        # exactly the same Transformer weights across all SPI modes.
        self.atlantean = None
        if cfg.spi_mode != 'off':
            from research.atlantean.adapter import AtlanteanResidual
            self.atlantean = AtlanteanResidual(cfg)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids: (B, T) long. Returns logits (B, T, vocab).

        The output head is tied to the embedding matrix.
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be (batch, time)")
        if input_ids.shape[1] > self.cfg.context:
            raise ValueError(
                f"sequence length {input_ids.shape[1]} exceeds context {self.cfg.context}"
            )
        x = self.drop(self.embed(input_ids))
        for block in self.blocks:
            x = block(x, key_padding_mask)
        if self.cfg.spi_active:
            x = self.atlantean(x, key_padding_mask)
        x = self.norm_f(x)
        return F.linear(x, self.embed.weight)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Losses. Masks are defined on LABELS (directive section 2): the label for
# position t is input_ids[t+1], predicted by logits[t].
# ---------------------------------------------------------------------------

def _masked_nll(logits: torch.Tensor, input_ids: torch.Tensor, label_mask: torch.Tensor) -> torch.Tensor:
    if logits.shape[:2] != input_ids.shape:
        raise ValueError("logits and input_ids shapes disagree")
    pred = logits[:, :-1, :]  # position t predicts token t+1
    labels = input_ids[:, 1:]
    mask = label_mask[:, 1:].to(pred.dtype)
    logp = F.log_softmax(pred.float(), dim=-1)
    nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    denom = mask.sum()
    if denom == 0:
        raise ValueError("label mask selects no positions")
    return (nll * mask).sum() / denom


def lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    label_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shifted next-token cross-entropy, averaged over unmasked labels.

    Default mask: every label counts except labels that are padding.
    Padding is identified by the caller-supplied mask; when no mask is
    given, all positions count (use for unpadded batches only).
    """
    if label_mask is None:
        label_mask = torch.ones_like(input_ids)
    return _masked_nll(logits, input_ids, label_mask)


def completion_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_lengths: torch.Tensor,
    label_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prompt-masked completion loss: only completion labels count.

    ``prompt_lengths[b]`` is the number of prompt tokens in row b. A label
    at sequence position j (j >= 1) counts only if j >= prompt_lengths[b],
    i.e. the label itself is a completion token (the first completion
    token sits at position prompt_lengths[b]; the EOS appended after the
    completion also counts). Combined multiplicatively with ``label_mask``
    when given (e.g. to also exclude padding).
    """
    B, T = input_ids.shape
    positions = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1, T)
    completion_mask = (positions >= prompt_lengths.unsqueeze(1)).to(input_ids.dtype)
    if label_mask is not None:
        completion_mask = completion_mask * label_mask.to(input_ids.dtype)
    return _masked_nll(logits, input_ids, completion_mask)
