"""Gate 1 training smoke: tiny overfit run + BlackBox recording + verification.

    python -m training.train_smoke [--steps 60] [--seed 1234]

Trains the smoke-config AZ-Transformer on a fixed batch of SYNTHETIC
windows (see training/synthetic_data.py — synthetic data, smoke test
only, no capability claim), saves a checkpoint under checkpoints/
(gitignored), records the run in a BlackBox ledger (run start,
checkpoint, run end), and then verifies that ledger with the BlackBox
package's independent verifier (public key only). Exits non-zero if
the loss does not drop or the ledger does not verify.

The BlackBox package is imported from its immutable upstream location
at services/accountability/blackbox-py (read-only use; nothing there is
modified). FieldKit is deferred (decision D7) and is not used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
BLACKBOX_DIR = REPO_ROOT / "services" / "accountability" / "blackbox-py"
sys.path.insert(0, str(BLACKBOX_DIR))

from blackbox.checkpoint import FileSink, load_records  # noqa: E402
from blackbox.crypto import FileSigner, PublicKey  # noqa: E402
from blackbox.recorder import Recorder  # noqa: E402
from blackbox.verify import verify  # noqa: E402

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
    bb_dir = out_dir / "blackbox"
    bb_dir.mkdir(parents=True, exist_ok=True)

    signer = FileSigner.generate()
    signer.save(bb_dir / "device.key", bb_dir / "device.pub")
    ledger_path = bb_dir / "ledger.jsonl"
    vault_path = bb_dir / "vault.jsonl"
    cps_path = bb_dir / "checkpoints.jsonl"
    rec = Recorder(
        ledger_path,
        signer,
        vault=vault_path,
        sinks=[FileSink(cps_path)],
        checkpoint_every=2,
    )
    session = run_id
    rec.model("az-transformer", "gate1-smoke", session=session)
    rec.record(
        "note",
        {
            "event": "run_start",
            "kind_detail": "training_smoke",
            "seed": seed,
            "config": cfg.to_dict(),
            "param_count": model.num_parameters(),
            "data": "SYNTHETIC (training/synthetic_data.py)",
            "data_sha256": data_hash,
            "torch": torch.__version__,
            "device": "cpu",
            "python": platform.python_version(),
        },
        session=session,
    )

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
    rec.record(
        "note",
        {
            "event": "checkpoint_saved",
            "path": str(ckpt_path),
            "model_hash": model_hash(model),
            "checkpoint_sha256": ckpt_sha,
            "step": steps,
        },
        session=session,
    )
    rec.record(
        "note",
        {
            "event": "run_end",
            "steps": steps,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "status": "ok",
        },
        session=session,
        meta={"status": "ok"},
    )
    rec.close()

    report = verify(
        ledger_path,
        PublicKey.load(bb_dir / "device.pub"),
        checkpoints=load_records(cps_path),
        vault_path=vault_path,
    )
    print(report.summary())

    result = {
        "run_id": run_id,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "steps": steps,
        "param_count": model.num_parameters(),
        "checkpoint": str(ckpt_path),
        "ledger": str(ledger_path),
        "ledger_ok": report.ok,
        "ledger_entries": report.entries,
        "ledger_errors": report.errors,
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
        f"over {result['steps']} steps; ledger ok={result['ledger_ok']} "
        f"entries={result['ledger_entries']}"
    )
    if not result["ledger_ok"]:
        print("LEDGER VERIFICATION FAILED", file=sys.stderr)
        return 1
    if not result["final_loss"] < result["initial_loss"]:
        print("LOSS DID NOT DROP", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
