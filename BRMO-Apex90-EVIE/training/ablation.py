"""Ablation harness: neural smoke model vs statistical controls, in bpb.

Controls are prequential (online-adaptive) order-0/1/2 byte models with
add-alpha smoothing and hierarchical backoff interpolation — the same family
as the Apex90 statistical prototype, reimplemented here as cross-entropy
scorers so every system is compared on identical bytes with identical
accounting (bits per original byte). The neural model is trained on the
training corpus only and evaluated frozen on holdout; controls adapt online
on the holdout itself, which favors the controls. That asymmetry is stated in
the evidence rather than hidden.

Weight-overhead accounting: for each transformer preset, the payload saving
needed to break even is reported — at enwik9 scale, 0.01 bpb = 1.25 MB, so a
model whose weights (counted twice) cost W bytes must improve bpb by more
than W / 125,000,000 * ... precisely W*8/1e9 bpb over the full corpus.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from corpus import generate  # noqa: E402
from evie.config import preset_table  # noqa: E402
from train import evaluate_bpb, train  # noqa: E402


class OrderControl:
    """Prequential order-k byte model with backoff interpolation."""

    def __init__(self, order: int, alpha: float = 0.1):
        self.order, self.alpha = order, alpha
        self.counts = [defaultdict(lambda: np.zeros(256)) for _ in range(order + 1)]
        self.totals = [defaultdict(float) for _ in range(order + 1)]

    def _probs(self, history: bytes) -> np.ndarray:
        # Interpolate from order 0 up: P_k = (count_k + a*256*P_{k-1})/(tot_k + a*256)
        p = np.full(256, 1.0 / 256)
        for k in range(self.order + 1):
            ctx = history[-k:] if k else b""
            counts = self.counts[k][ctx]
            total = self.totals[k][ctx]
            p = (counts + self.alpha * 256 * p) / (total + self.alpha * 256)
        return p

    def score(self, data: bytes) -> dict:
        bits = 0.0
        for i, byte in enumerate(data):
            history = data[max(0, i - self.order):i]
            p = self._probs(history)
            bits += -math.log2(max(p[byte], 1e-300))
            for k in range(self.order + 1):
                ctx = history[-k:] if k else b""
                self.counts[k][ctx][byte] += 1
                self.totals[k][ctx] += 1
        return {"bytes_evaluated": len(data), "cross_entropy_bits": bits,
                "bits_per_byte": bits / len(data)}


def run_ablation(out_dir: Path, steps: int = 300) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_data = generate(seed=1, target_bytes=65536)
    holdout = generate(seed=2, target_bytes=16384, entity_offset=5000)
    train_path = out_dir / "smoke-train.bin"
    train_path.write_bytes(train_data)

    t0 = time.perf_counter()
    controls = {f"order{k}": OrderControl(k).score(holdout) for k in (0, 1, 2)}
    control_runtime = time.perf_counter() - t0

    neural = train(corpus_paths=[str(train_path)], holdout=holdout, steps=steps,
                   batch_size=256, accum=2, base_lr=3e-3, seed=20261212,
                   out_dir=out_dir, resume=None)

    # Checkpoint-continuation proof: resume and run 10 more steps.
    resumed = train(corpus_paths=[str(train_path)], holdout=holdout, steps=10,
                    batch_size=256, accum=2, base_lr=1e-3, seed=20261212,
                    out_dir=out_dir / "resumed",
                    resume=Path(neural["checkpoint"]))

    presets = []
    for row in preset_table():
        int4 = row["weight_bytes"]["int4"]
        int8 = row["weight_bytes"]["int8"]
        presets.append({
            "name": row["name"], "d_model": row["d_model"],
            "n_layer": row["n_layer"], "n_head": row["n_head"],
            "context": row["context"], "parameters": row["parameter_count"],
            "weight_bytes": row["weight_bytes"],
            "breakeven_bpb_gain_vs_no_model_at_enwik9": {
                "int8_counted_twice": int8["hutter_counted_twice_bytes"] * 8 / 1e9,
                "int4_counted_twice": int4["hutter_counted_twice_bytes"] * 8 / 1e9,
            },
        })

    return {
        "schema": "evie-ce-smoke/v1",
        "date": "2026-12-12",
        "environment": {
            "torch_installed": False,
            "note": "PyTorch absent in VM; NumPy smoke model only. Transformer "
                    "defined in src/evie/torch_model.py, not executed.",
        },
        "corpus": {
            "kind": "generated structured wiki-like XML (training/corpus.py)",
            "train_bytes": len(train_data), "holdout_bytes": len(holdout),
            "train_seed": 1, "holdout_seed": 2,
            "holdout_disjoint_entities": True,
        },
        "statistical_controls_prequential_on_holdout": controls,
        "control_runtime_seconds": control_runtime,
        "neural_smoke": neural,
        "checkpoint_resume_proof": {
            "resumed_from_step": resumed["start_step"],
            "end_step": resumed["end_step"],
            "holdout_final_bpb": resumed["holdout_final"]["bits_per_byte"],
        },
        "transformer_presets": presets,
        "accounting_note": "Weight bytes counted twice (compressor + "
                           "decompressor copies). Breakeven bpb gain = "
                           "counted-twice bytes * 8 / 1e9 over full enwik9; "
                           "0.01 bpb = 1.25 MB at that scale.",
        "asymmetry_note": "Controls adapt online on holdout (favors controls); "
                          "neural model is frozen after training-corpus "
                          "training. Smoke corpus is generated, not enwik9; "
                          "no enwik9 claim is made.",
        "limitations": [
            "TinyByteMLP is a pipeline smoke model, not the EVIE-CE transformer.",
            "No PyTorch in VM: transformer training, CUDA path, KV-cache "
            "inference, quantization-aware training and native export are "
            "scaffolded (torch_model.py) but unexecuted.",
            "Float inference is not bit-exact across machines; fixed-point "
            "inference is required before competition use.",
            "INT8/INT4 figures are storage accounting only; accuracy after "
            "quantization is unmeasured.",
            "Generated smoke corpus; bpb values do not transfer to enwik9.",
        ],
    }


if __name__ == "__main__":
    evidence = run_ablation(ROOT / "evidence" / "evie-ce-work", steps=300)
    out = ROOT / "evidence" / "evie-ce-smoke.json"
    out.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({
        "controls_bpb": {k: v["bits_per_byte"] for k, v in
                         evidence["statistical_controls_prequential_on_holdout"].items()},
        "neural_initial_bpb": evidence["neural_smoke"]["holdout_initial"]["bits_per_byte"],
        "neural_final_bpb": evidence["neural_smoke"]["holdout_final"]["bits_per_byte"],
        "resume": evidence["checkpoint_resume_proof"],
        "evidence": str(out),
    }, indent=2))
