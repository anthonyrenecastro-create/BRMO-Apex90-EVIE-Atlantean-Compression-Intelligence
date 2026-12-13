"""EVIE-CE smoke training CLI (NumPy model; transformer needs PyTorch).

Exercises: mmap corpus batches, deterministic (seed, step) batch order,
warmup+cosine LR schedule, gradient accumulation, checkpoint save/resume with
optimizer state, reproducible manifest, holdout bpb evaluation.

Examples:
  python3 training/train.py --steps 300 --out-dir /tmp/evie-smoke
  python3 training/train.py --steps 300 --resume /tmp/evie-smoke/checkpoint.npz
  python3 training/train.py --corpus somefile.bin --steps 1000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from corpus import generate  # noqa: E402
from evie.config import PRESETS, preset_table  # noqa: E402
from evie.data import MmapCorpus, lr_at, write_manifest  # noqa: E402
from evie.model_numpy import TinyByteMLP  # noqa: E402
from evie.predictor import cross_entropy_bits  # noqa: E402


def contexts_and_targets(data: bytes, context: int):
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    n = len(arr) - context
    ctx = np.lib.stride_tricks.sliding_window_view(arr, context)[:n]
    return np.ascontiguousarray(ctx), arr[context:context + n]


def evaluate_bpb(model: TinyByteMLP, data: bytes, chunk: int = 4096) -> dict:
    ctx, targets = contexts_and_targets(data, model.context)
    total_bits = 0.0
    for i in range(0, len(targets), chunk):
        probs = model.predict_proba(ctx[i:i + chunk])
        total_bits += cross_entropy_bits(probs, targets[i:i + chunk])
    return {
        "bytes_evaluated": int(len(targets)),
        "cross_entropy_bits": total_bits,
        "bits_per_byte": total_bits / len(targets),
        "cross_entropy_nats_per_byte": total_bits / len(targets) * np.log(2),
    }


def train(*, corpus_paths, holdout: bytes, steps: int, batch_size: int,
          accum: int, base_lr: float, seed: int, out_dir: Path,
          resume: Path | None, context: int = 8) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = MmapCorpus(corpus_paths)
    try:
        if resume is not None:
            model, sidecar = TinyByteMLP.load(resume)
            start_step = int(sidecar["step_count"])
            resumed_from = str(resume)
        else:
            model = TinyByteMLP(context=context, seed=seed)
            start_step, resumed_from = 0, None
        hyper = {"steps": steps, "batch_size": batch_size,
                 "gradient_accumulation": accum, "base_lr": base_lr,
                 "warmup_steps": max(1, steps // 20), "schedule": "warmup+cosine",
                 "optimizer": "Adam(0.9,0.999)", "resumed_from": resumed_from,
                 "start_step": start_step}
        manifest = write_manifest(
            out_dir / "manifest.json",
            config={"smoke_model": "TinyByteMLP", "context": model.context,
                    "emb_dim": model.emb_dim, "hidden": model.hidden,
                    "parameters": model.parameter_count(),
                    "transformer_presets": preset_table()},
            corpus=corpus, seed=seed, hyper=hyper)
        initial = evaluate_bpb(model, holdout)
        losses = []
        t0 = time.perf_counter()
        for step in range(start_step, start_step + steps):
            lr = lr_at(step - start_step, base_lr=base_lr,
                       warmup_steps=hyper["warmup_steps"], total_steps=steps)
            grads, micro_losses = None, []
            for micro in range(accum):
                inputs, targets = corpus.batch(
                    seed=seed, step=step * accum + micro,
                    batch_size=batch_size, context=model.context + 1)
                # Use the last `context` input bytes to predict the final
                # target byte of each window.
                ctx = inputs[:, -model.context:].astype(np.int64)
                tgt = targets[:, -1].astype(np.int64)
                loss, g = model.loss_and_grads(ctx, tgt)
                micro_losses.append(loss)
                grads = g if grads is None else {k: grads[k] + g[k] / accum
                                                 for k in grads}
                if micro == 0 and accum > 1:
                    grads = {k: v / accum for k, v in grads.items()}
            model.apply_grads(grads, lr)
            losses.append(float(np.mean(micro_losses)))
        runtime = time.perf_counter() - t0
        final = evaluate_bpb(model, holdout)
        ckpt = out_dir / "checkpoint.npz"
        model.save(ckpt, meta={"seed": seed, "corpus_sha256": manifest["corpus"]["sha256"]})
        return {
            "model": "TinyByteMLP (NumPy smoke; not the EVIE-CE transformer)",
            "parameters": model.parameter_count(),
            "seed": seed, "steps_run": steps, "start_step": start_step,
            "end_step": model.step_count, "resumed_from": resumed_from,
            "batch_size": batch_size, "gradient_accumulation": accum,
            "base_lr": base_lr, "runtime_seconds": runtime,
            "train_loss_nats_first10_mean": float(np.mean(losses[:10])),
            "train_loss_nats_last10_mean": float(np.mean(losses[-10:])),
            "holdout_initial": initial, "holdout_final": final,
            "checkpoint": str(ckpt),
            "manifest": str(out_dir / "manifest.json"),
        }
    finally:
        corpus.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", action="append", default=[],
                    help="corpus file (repeatable); default: generated smoke corpus")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out-dir", default="/tmp/evie-ce-smoke")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.corpus:
        corpus_paths = args.corpus
        holdout = generate(seed=999, target_bytes=16384, entity_offset=5000)
    else:
        train_path = out_dir / "smoke-train.bin"
        train_path.write_bytes(generate(seed=1, target_bytes=65536))
        corpus_paths = [str(train_path)]
        holdout = generate(seed=2, target_bytes=16384, entity_offset=5000)
    result = train(corpus_paths=corpus_paths, holdout=holdout, steps=args.steps,
                   batch_size=args.batch_size, accum=args.accum, base_lr=args.lr,
                   seed=args.seed, out_dir=out_dir,
                   resume=Path(args.resume) if args.resume else None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
