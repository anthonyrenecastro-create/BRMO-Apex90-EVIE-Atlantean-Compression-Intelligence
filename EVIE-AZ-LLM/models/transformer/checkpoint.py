"""Checkpoint save/reload for AZ-Transformer.

A checkpoint is a single torch.save file containing the config, the
model state_dict, and a metadata dict (step, seed, notes). The model
hash is the SHA-256 over the canonical concatenation of parameter
bytes — used to identify exactly which weights produced a result
(e.g. in BlackBox training records).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .config import TransformerConfig
from .model import AZTransformer

FORMAT_VERSION = 1


def model_hash(model: AZTransformer) -> str:
    h = hashlib.sha256()
    # Preserve historical baseline digests; bind the new branch's execution
    # configuration to the digest so mode/scale tampering is detected.
    if model.cfg.spi_mode != 'off':
        h.update(b'evie-spi-config-v1\0')
        h.update(json.dumps(model.cfg.to_dict(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(model: AZTransformer, path: str | Path, *, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT_VERSION,
        "config": model.cfg.to_dict(),
        "state_dict": model.state_dict(),
        "meta": dict(meta or {}),
        "model_hash": model_hash(model),
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, *, device: str = "cpu") -> tuple[AZTransformer, dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format {payload.get('format')!r}")
    cfg = TransformerConfig.from_dict(payload["config"])
    if (cfg.vocab_size != 257 or cfg.eos_id != 256 or cfg.pad_id != 0
            or not 2 <= cfg.context <= 8192 or not 1 <= cfg.n_layer <= 48
            or not 1 <= cfg.n_head <= 64 or not 2 <= cfg.d_model <= 4096
            or not 1 <= cfg.mlp_expansion <= 8
            or cfg.parameter_count() > 250_000_000):
        raise ValueError("checkpoint config outside standalone reference limits")
    model = AZTransformer(cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    if model_hash(model) != payload.get("model_hash"):
        raise ValueError("checkpoint model hash mismatch")
    model.to(device)
    model.eval()
    return model, payload
