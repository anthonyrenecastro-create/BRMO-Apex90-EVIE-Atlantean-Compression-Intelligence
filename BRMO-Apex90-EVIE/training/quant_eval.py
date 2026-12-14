#!/usr/bin/env python3
"""Measure held-out bpb under per-tensor symmetric INT8/INT4 weight quantization.

Fake-quantization: each weight tensor is quantized to int8/int4 grid with one
fp32 scale per tensor (matching config.weight_bytes accounting), dequantized
back to float, and evaluated. This measures accuracy cost of the stored
precision; it is not yet a fixed-point inference implementation.
"""
from __future__ import annotations
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "training"))
from evie.config import PRESETS  # noqa: E402
from evie.torch_model import EvieCETransformer  # noqa: E402
from train_torch import evaluate  # noqa: E402

def fake_quantize(model, bits: int, per_row: bool = False) -> int:
    """Returns number of fp32 scales used (overhead accounting)."""
    qmax = 2 ** (bits - 1) - 1
    scales = 0
    with torch.no_grad():
        for p in model.parameters():
            if per_row and p.dim() == 2:
                scale = (p.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-12)
                scales += p.shape[0]
            else:
                scale = (p.abs().max() / qmax).clamp(min=1e-12)
                scales += 1
            p.copy_(torch.clamp(torch.round(p / scale), -qmax - 1, qmax) * scale)
    return scales

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--data", default=str(Path.home() / "workspace/bmro-hybrid-nnnc/run/enwik9"))
    ap.add_argument("--holdout-offset", type=int, default=990_000_000)
    ap.add_argument("--eval-bytes", type=int, default=262144)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()
    device = torch.device(args.device)
    cfg = PRESETS[args.preset]
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    raw = np.memmap(args.data, dtype=np.uint8, mode="r")
    holdout = raw[args.holdout_offset:]
    results = {"checkpoint": args.checkpoint, "preset": args.preset,
               "step": ck.get("step"), "eval_bytes": args.eval_bytes, "precisions": {}}
    for name, bits, per_row in [("fp32", None, False), ("int8", 8, False), ("int8_row", 8, True), ("int4", 4, False), ("int4_row", 4, True)]:
        model = EvieCETransformer(cfg).to(device)
        model.load_state_dict(ck["model"])
        n_scales = fake_quantize(model, bits, per_row) if bits else 0
        res = evaluate(model, holdout, cfg.context, args.eval_bytes, args.batch_size, device)
        base = name.split("_")[0]
        wb = cfg.weight_bytes(base) if base in ("int8", "int4") else cfg.weight_bytes("fp32")
        if per_row:
            wb = {**wb, "stored_bytes": wb["stored_bytes"] - wb["quantization_overhead_bytes"] + 4 * n_scales,
                  "quantization_overhead_bytes": 4 * n_scales,
                  "hutter_counted_twice_bytes": 2 * (wb["stored_bytes"] - wb["quantization_overhead_bytes"] + 4 * n_scales)}
        results["precisions"][name] = {**res, "weight_bytes": wb}
        print(name, json.dumps(results["precisions"][name]), flush=True)
        del model
    print(json.dumps(results, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
