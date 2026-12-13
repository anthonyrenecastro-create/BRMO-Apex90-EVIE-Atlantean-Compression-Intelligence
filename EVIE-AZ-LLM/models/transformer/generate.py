"""Generation for AZ-Transformer: greedy and sampled decoding.

Strategies: greedy, or sampling with temperature and optional top-k /
top-p filtering. Generation stops when EOS is produced or when
``max_new_tokens`` is reached. Sampling is deterministic for a fixed
``torch.Generator`` seed. No KV cache in Gate 1 (correctness first;
the directive allows caching only after correctness).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class GenerationResult:
    ids: list[int]  # generated token ids, excluding the prompt and excluding EOS
    stopped_on_eos: bool
    prompt_ids: list[int]


def _filter_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    logits = logits / max(temperature, 1e-8)
    if top_k and top_k > 0:
        k = min(top_k, logits.shape[-1])
        threshold = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative - probs >= top_p  # keep the first token crossing top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_idx, sorted_logits)
    return logits


@torch.no_grad()
def generate(
    model,
    prompt_ids,
    *,
    max_new_tokens: int = 64,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_id: int = 256,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Generate from any model exposing ``forward(ids) -> logits`` and ``cfg.context``.

    The prompt is cropped to the model's context window (keeping the most
    recent tokens) so generation never exceeds it.
    """
    if strategy not in ("greedy", "sample"):
        raise ValueError(f"unknown strategy {strategy!r}")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    model.eval()
    context = model.cfg.context
    ids = list(prompt_ids)[-context:]
    prompt_kept = list(ids)
    generated: list[int] = []
    stopped = False

    device = next(model.parameters(), torch.empty(0)).device
    for _ in range(max_new_tokens):
        window = ids[-context:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x)[0, -1, :].float()
        if strategy == "greedy":
            next_id = int(torch.argmax(logits).item())
        else:
            filtered = _filter_logits(logits, temperature, top_k, top_p)
            probs = F.softmax(filtered, dim=-1)
            next_id = int(torch.multinomial(probs, 1, generator=generator).item())
        if next_id == eos_id:
            stopped = True
            break
        generated.append(next_id)
        ids.append(next_id)

    return GenerationResult(ids=generated, stopped_on_eos=stopped, prompt_ids=prompt_kept)
