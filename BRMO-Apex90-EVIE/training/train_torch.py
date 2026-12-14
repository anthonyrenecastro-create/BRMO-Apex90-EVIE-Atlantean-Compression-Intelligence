#!/usr/bin/env python3
"""Train EVIE-CE transformer on enwik8 (CPU PyTorch).

Split: train on first 90,000,000 bytes, hold out final 10,000,000 bytes.
Evaluation reports cross-entropy bits/byte on a held-out slice using
non-overlapping context windows. This is predictor evidence, not yet a
complete compressor: fixed-point deterministic inference and archive
integration remain separate gates.
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evie.config import PRESETS  # noqa: E402
from evie.torch_model import EvieCETransformer  # noqa: E402

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

@torch.no_grad()
def evaluate(model, data: np.ndarray, context: int, max_bytes: int, batch: int, device="cpu") -> dict:
    model.eval()
    n = min(max_bytes, len(data) - context)
    starts = list(range(0, n, context))
    total_nats, total_tokens = 0.0, 0
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        x = np.stack([data[s:s + context] for s in chunk]).astype(np.int64)
        y = np.stack([data[s + 1:s + context + 1] for s in chunk]).astype(np.int64)
        logits = model(torch.from_numpy(x).to(device))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               torch.from_numpy(y).to(device).reshape(-1), reduction="sum")
        total_nats += float(loss); total_tokens += y.size
    model.train()
    return {"bytes_evaluated": total_tokens,
            "cross_entropy_nats_per_byte": total_nats / total_tokens,
            "bits_per_byte": total_nats / total_tokens / math.log(2)}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "workspace/apex90-data/enwik8"))
    ap.add_argument("--preset", default="evie-ce-2m", choices=sorted(PRESETS))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--eval-bytes", type=int, default=1024 * 1024)
    ap.add_argument("--out-dir", default=str(Path.home() / "workspace/apex90-data/evie-ce-enwik8"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--train-bytes", type=int, default=90_000_000)
    ap.add_argument("--expected-bytes", type=int, default=100_000_000)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    data_path = Path(args.data); out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = np.memmap(data_path, dtype=np.uint8, mode="r")
    assert len(raw) == args.expected_bytes, len(raw)
    train_data, holdout = raw[:args.train_bytes], raw[args.train_bytes:]
    cfg = PRESETS[args.preset]
    model = EvieCETransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
    print(json.dumps({"preset": args.preset, "parameters": model.count_parameters(),
                      "config_parameters": cfg.parameter_count(),
                      "torch": torch.__version__, "threads": torch.get_num_threads(),
                      "start_step": start_step}), flush=True)
    initial = evaluate(model, holdout, cfg.context, args.eval_bytes, args.batch_size, device)
    print("initial", json.dumps(initial), flush=True)
    rng = np.random.default_rng(args.seed + start_step)
    losses, t0 = [], time.perf_counter()
    warmup = max(1, args.steps // 20)
    for step in range(args.steps):
        global_step = start_step + step
        if step < warmup:
            lr = args.lr * (step + 1) / warmup
        else:
            p = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups: g["lr"] = lr
        starts = rng.integers(0, len(train_data) - cfg.context - 1, size=args.batch_size)
        x = np.stack([train_data[s:s + cfg.context] for s in starts]).astype(np.int64)
        y = np.stack([train_data[s + 1:s + cfg.context + 1] for s in starts]).astype(np.int64)
        logits = model(torch.from_numpy(x).to(device))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               torch.from_numpy(y).to(device).reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss))
        if args.checkpoint_every and (step + 1) % args.checkpoint_every == 0:
            periodic = out / f"checkpoint-{args.preset}-step{global_step + 1}.pt"
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "step": global_step + 1, "preset": args.preset,
                        "config": cfg.to_dict(), "seed": args.seed}, periodic)
        if (step + 1) % 25 == 0 or step == 0:
            print(json.dumps({"step": global_step + 1, "loss_nats": losses[-1],
                              "loss_bpb": losses[-1] / math.log(2), "lr": lr,
                              "elapsed_seconds": time.perf_counter() - t0,
                              "tokens_seen": (step + 1) * args.batch_size * cfg.context}), flush=True)
    runtime = time.perf_counter() - t0
    final = evaluate(model, holdout, cfg.context, args.eval_bytes, args.batch_size, device)
    ckpt = out / f"checkpoint-{args.preset}-step{start_step + args.steps}.pt"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "step": start_step + args.steps, "preset": args.preset,
                "config": cfg.to_dict(), "seed": args.seed}, ckpt)
    result = {
        "dataset": {"path": str(data_path), "bytes": len(raw), "sha256": sha256(data_path),
                    "train_bytes": args.train_bytes, "holdout_bytes": len(raw)-args.train_bytes,
                    "holdout_offset": args.train_bytes},
        "preset": args.preset, "config": cfg.to_dict(),
        "parameters": model.count_parameters(),
        "weight_bytes": {p: cfg.weight_bytes(p) for p in ("fp32", "fp16", "int8", "int4")},
        "torch_version": torch.__version__, "threads": torch.get_num_threads(), "device": str(device), "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": args.seed, "steps_run": args.steps, "start_step": start_step,
        "end_step": start_step + args.steps, "batch_size": args.batch_size,
        "context": cfg.context, "tokens_seen_this_run": args.steps * args.batch_size * cfg.context,
        "base_lr": args.lr, "runtime_seconds": runtime,
        "train_loss_nats_first10_mean": float(np.mean(losses[:10])),
        "train_loss_nats_last10_mean": float(np.mean(losses[-10:])),
        "holdout_initial": initial, "holdout_final": final,
        "checkpoint": str(ckpt), "checkpoint_bytes": ckpt.stat().st_size,
        "checkpoint_sha256": sha256(ckpt),
        "limitations": ["float CPU inference, not fixed-point deterministic competition inference",
                        "holdout bpb is predictor cross-entropy, not a complete archive result",
                        "quantized accuracy not yet measured"],
    }
    evidence = out / f"evidence-{args.preset}-step{start_step + args.steps}.json"
    evidence.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
