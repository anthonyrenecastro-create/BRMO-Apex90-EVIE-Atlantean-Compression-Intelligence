"""Gate 1 training smoke: tiny overfit run.

    python -m training.train_smoke [--steps 60] [--seed 1234]

Trains the smoke-config AZ-Transformer on a fixed batch of SYNTHETIC
windows (see training/synthetic_data.py — synthetic data, smoke test
only, no capability claim) and saves a checkpoint under checkpoints/
(gitignored). Exits non-zero if the loss does not drop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models.transformer.checkpoint import model_hash, save_checkpoint  # noqa: E402
from models.transformer.config import smoke_config  # noqa: E402
from models.transformer.model import AZTransformer, lm_loss  # noqa: E402
from tokenizer import ByteTokenizer  # noqa: E402
from training.synthetic_data import corpus_sha256, make_windows, synthetic_corpus  # noqa: E402


def run_smoke(steps: int = 60, seed: int = 1234, out_root: Path | None = None) -> dict:
    torch.manual_seed(seed)
    cfg = smoke_config()
    tok = ByteTokenizer()

    corpus = synthetic_corpus(seed=seed)
    data_hash = corpus_sha256(corpus)
    ids = tok.encode(corpus, add_eos=False)
    windows = make_windows(ids, cfg.context, n_windows=8)
    batch = torch.tensor(windows, dtype=torch.long)
    label_mask = torch.ones_like(batch)

    model = AZTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    run_id = f"smoke-{seed}-{int(time.time())}"
    out_dir = (out_root or (REPO_ROOT / "checkpoints" / "smoke")) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    losses: list[float] = []
    model.train()
    for step in range(steps):
        logits = model(batch)
        loss = lm_loss(logits, batch, label_mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if step == 0 or (step + 1) % 20 == 0 or step == steps - 1:
            print(f"step {step + 1:3d}/{steps}  loss {losses[-1]:.4f}")

    ckpt_path = save_checkpoint(
        model,
        out_dir / "model.pt",
        meta={"step": steps, "seed": seed, "initial_loss": losses[0], "final_loss": losses[-1], "kind": "synthetic-smoke-only"},
    )
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    result = {
        "run_id": run_id,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "steps": steps,
        "param_count": model.num_parameters(),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "model_hash": model_hash(model),
        "data_sha256": data_hash,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="train_smoke")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args(argv)
    result = run_smoke(steps=args.steps, seed=args.seed)
    print(
        f"initial loss {result['initial_loss']:.4f} -> final loss {result['final_loss']:.4f} "
        f"over {result['steps']} steps"
    )
    if not result["final_loss"] < result["initial_loss"]:
        print("LOSS DID NOT DROP", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
