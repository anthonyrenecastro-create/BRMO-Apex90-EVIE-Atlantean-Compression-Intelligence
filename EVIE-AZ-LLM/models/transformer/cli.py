"""Inference CLI for AZ-Transformer.

    python -m models.transformer.cli --checkpoint path/to/model.pt \
        --prompt "The capital of France is" --max-new 64

    python -m models.transformer.cli --allow-untrained --config smoke \
        --prompt "abc" --max-new 16

Directive section 2: no fake answers. Without a checkpoint the CLI
refuses to generate unless --allow-untrained is given, in which case the
output is labelled as coming from an untrained, freshly initialised
model. A missing checkpoint file is a typed failure (exit code 2),
never a silent fallback.
"""

from __future__ import annotations

import argparse
import sys

import torch

from tokenizer import ByteTokenizer

from .checkpoint import load_checkpoint
from .config import research_config, smoke_config
from .generate import generate
from .model import AZTransformer


class InferenceFailure(Exception):
    """Typed failure: the caller gets this, not fabricated output."""


def build_model(args) -> tuple[AZTransformer, str]:
    if args.checkpoint:
        from pathlib import Path

        if not Path(args.checkpoint).exists():
            raise InferenceFailure(f"checkpoint not found: {args.checkpoint}")
        model, payload = load_checkpoint(args.checkpoint)
        return model, f"checkpoint {args.checkpoint} (hash {payload['model_hash'][:16]}...)"
    if args.allow_untrained:
        cfg = smoke_config() if args.config == "smoke" else research_config()
        torch.manual_seed(args.seed)
        return AZTransformer(cfg), f"UNTRAINED {args.config} model (random init, seed {args.seed})"
    raise InferenceFailure(
        "no checkpoint given and --allow-untrained not set: refusing to fabricate output"
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="az-transformer")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--allow-untrained", action="store_true")
    p.add_argument("--config", choices=["research", "smoke"], default="smoke")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--strategy", choices=["greedy", "sample"], default="greedy")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    try:
        model, source = build_model(args)
    except InferenceFailure as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    tok = ByteTokenizer()
    prompt_ids = tok.encode(args.prompt, add_eos=False)
    gen = torch.Generator().manual_seed(args.seed)
    result = generate(
        model,
        prompt_ids,
        max_new_tokens=args.max_new,
        strategy=args.strategy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_id=tok.eos_id,
        generator=gen,
    )
    print(f"[model: {source}]", file=sys.stderr)
    print(tok.decode(result.ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
