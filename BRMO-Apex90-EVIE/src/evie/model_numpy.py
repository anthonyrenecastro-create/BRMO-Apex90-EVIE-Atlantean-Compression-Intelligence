"""Tiny trainable NumPy byte predictor (smoke model).

PyTorch is not installed in the current environment and packages must not be
installed for this scaffold, so the executable smoke path is a small
context-embedding MLP trained with manual backprop + Adam:

    last K bytes -> per-position embeddings (K x emb) -> concat
                 -> hidden tanh layer -> 257 logits (256 bytes + EOS)

This is NOT the EVIE-CE transformer and makes no capability claim. It exists
to exercise the full pipeline end-to-end (mmap batches, LR schedule, gradient
accumulation, checkpoint continuation, probability export, bpb evaluation)
with real gradient training. The transformer itself is defined in
torch_model.py for environments where PyTorch is available.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VOCAB = 257


class TinyByteMLP:
    def __init__(self, context: int = 8, emb_dim: int = 24, hidden: int = 128,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        self.context, self.emb_dim, self.hidden = context, emb_dim, hidden
        scale = lambda *shape: (rng.standard_normal(shape) *
                                np.sqrt(2.0 / shape[0])).astype(np.float64)
        self.params = {
            "emb": (rng.standard_normal((VOCAB, emb_dim)) * 0.1),
            "w1": scale(context * emb_dim, hidden),
            "b1": np.zeros(hidden),
            "w2": scale(hidden, VOCAB),
            "b2": np.zeros(VOCAB),
        }
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def _forward(self, contexts: np.ndarray):
        """contexts: (batch, K) int ids -> (logits, cache)."""
        p = self.params
        e = p["emb"][contexts].reshape(len(contexts), -1)      # (B, K*emb)
        h_pre = e @ p["w1"] + p["b1"]
        h = np.tanh(h_pre)
        logits = h @ p["w2"] + p["b2"]
        return logits, (contexts, e, h)

    def predict_proba(self, contexts: np.ndarray) -> np.ndarray:
        logits, _ = self._forward(np.asarray(contexts, dtype=np.int64))
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def loss_and_grads(self, contexts: np.ndarray, targets: np.ndarray):
        """Mean cross-entropy (nats) and gradients for one micro-batch."""
        p = self.params
        logits, (ctx, e, h) = self._forward(contexts)
        n = len(targets)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -float(np.log(np.maximum(probs[np.arange(n), targets], 1e-300)).mean())
        dlogits = probs
        dlogits[np.arange(n), targets] -= 1.0
        dlogits /= n
        grads = {}
        grads["w2"] = h.T @ dlogits
        grads["b2"] = dlogits.sum(axis=0)
        dh = (dlogits @ p["w2"].T) * (1.0 - h ** 2)
        grads["w1"] = e.T @ dh
        grads["b1"] = dh.sum(axis=0)
        de = (dh @ p["w1"].T).reshape(n, self.context, self.emb_dim)
        demb = np.zeros_like(p["emb"])
        np.add.at(demb, ctx.reshape(-1), de.reshape(-1, self.emb_dim))
        grads["emb"] = demb
        return loss, grads

    def apply_grads(self, grads: dict, lr: float,
                    beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.step_count += 1
        t = self.step_count
        for k, g in grads.items():
            self._adam_m[k] = beta1 * self._adam_m[k] + (1 - beta1) * g
            self._adam_v[k] = beta2 * self._adam_v[k] + (1 - beta2) * g ** 2
            m_hat = self._adam_m[k] / (1 - beta1 ** t)
            v_hat = self._adam_v[k] / (1 - beta2 ** t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # -- checkpointing -----------------------------------------------------
    def save(self, path: str | Path, meta: dict | None = None) -> None:
        path = Path(path)
        arrays = {f"param_{k}": v for k, v in self.params.items()}
        arrays.update({f"adam_m_{k}": v for k, v in self._adam_m.items()})
        arrays.update({f"adam_v_{k}": v for k, v in self._adam_v.items()})
        np.savez(path, **arrays)
        sidecar = {
            "model": "TinyByteMLP",
            "context": self.context, "emb_dim": self.emb_dim,
            "hidden": self.hidden, "step_count": self.step_count,
            "parameter_count": self.parameter_count(),
            "meta": meta or {},
        }
        path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> tuple["TinyByteMLP", dict]:
        path = Path(path)
        sidecar = json.loads(path.with_suffix(".json").read_text())
        model = cls(context=sidecar["context"], emb_dim=sidecar["emb_dim"],
                    hidden=sidecar["hidden"], seed=0)
        with np.load(path) as data:
            for k in model.params:
                model.params[k] = data[f"param_{k}"].copy()
                model._adam_m[k] = data[f"adam_m_{k}"].copy()
                model._adam_v[k] = data[f"adam_v_{k}"].copy()
        model.step_count = int(sidecar["step_count"])
        return model, sidecar
