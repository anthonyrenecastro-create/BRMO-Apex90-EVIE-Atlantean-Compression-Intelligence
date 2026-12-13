"""Gate 1 tests for the AZ-Transformer control.

Covers the Gate 1 acceptance list: forward/backward, causality, masks,
EOS, deterministic generation, overfit smoke, checkpoint/reload, CLI
surface. All CPU, all tiny. The overfit test uses SYNTHETIC data and
proves only that training runs — it is not a capability claim.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.transformer.checkpoint import load_checkpoint, model_hash, save_checkpoint
from models.transformer.config import research_config, smoke_config
from models.transformer.generate import generate
from models.transformer.model import AZTransformer, completion_loss, lm_loss
from training.synthetic_data import make_windows, synthetic_corpus
from tokenizer import ByteTokenizer


def _model(seed: int = 0) -> AZTransformer:
    torch.manual_seed(seed)
    m = AZTransformer(smoke_config())
    m.eval()
    return m


def _manual_masked_nll(logits, ids, label_mask):
    pred = logits[:, :-1, :]
    labels = ids[:, 1:]
    mask = label_mask[:, 1:].float()
    logp = F.log_softmax(pred.float(), dim=-1)
    nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (nll * mask).sum() / mask.sum()


# ---------------------------------------------------------------- masks/loss

def test_label_mask_objective_matches_manual():
    model = _model()
    torch.manual_seed(1)
    ids = torch.randint(0, 257, (2, 24))
    mask = torch.ones_like(ids)
    mask[0, 10:] = 0  # pretend row 0 is padded from position 10
    mask[1, 1] = 0
    with torch.no_grad():
        logits = model(ids)
        got = lm_loss(logits, ids, mask)
        want = _manual_masked_nll(logits, ids, mask)
    assert torch.allclose(got, want, atol=1e-6)


def test_completion_loss_counts_only_completion_labels():
    model = _model()
    torch.manual_seed(2)
    ids = torch.randint(0, 257, (2, 20))
    prompt_lengths = torch.tensor([3, 5])
    with torch.no_grad():
        logits = model(ids)
        got = completion_loss(logits, ids, prompt_lengths)
        mask = torch.zeros_like(ids)
        for b in range(2):
            mask[b, prompt_lengths[b] :] = 1
        want = _manual_masked_nll(logits, ids, mask)
    assert torch.allclose(got, want, atol=1e-6)


def test_padding_does_not_change_real_logits_or_loss():
    model = _model()
    torch.manual_seed(3)
    seq = torch.randint(0, 257, (10,))
    padded = torch.zeros(1, 16, dtype=torch.long)
    padded[0, :10] = seq
    key_mask = torch.zeros(1, 16, dtype=torch.long)
    key_mask[0, :10] = 1
    with torch.no_grad():
        alone = model(seq.unsqueeze(0))
        inpadded = model(padded, key_padding_mask=key_mask)
    assert torch.allclose(alone[0], inpadded[0, :10], atol=1e-5)


# ---------------------------------------------------------------- causality

def test_causality_future_tokens_cannot_change_past_logits():
    model = _model()
    torch.manual_seed(4)
    ids = torch.randint(0, 257, (2, 32))
    changed = ids.clone()
    changed[:, 17:] = torch.randint(0, 257, (2, 15))
    with torch.no_grad():
        a = model(ids)
        b = model(changed)
    # logits at positions 0..16 depend only on tokens 0..16
    assert torch.allclose(a[:, :17], b[:, :17], atol=1e-6)
    assert not torch.allclose(a[:, 17:], b[:, 17:])


# ---------------------------------------------------------------- generation

class _StubModel(torch.nn.Module):
    """Scripted model: emits token 66 after 65, EOS after 66, else 65."""

    def __init__(self):
        super().__init__()
        self.cfg = smoke_config()

    def forward(self, x):
        B, T = x.shape
        logits = torch.full((B, T, 257), -10.0)
        last = int(x[0, -1])
        nxt = 66 if last == 65 else (256 if last == 66 else 65)
        logits[:, -1, nxt] = 10.0
        return logits


def test_generation_stops_on_eos():
    result = generate(_StubModel(), [65], max_new_tokens=50, strategy="greedy")
    assert result.ids == [66]
    assert result.stopped_on_eos is True


class _NeverEosStub(torch.nn.Module):
    """Always favours token 65; never emits EOS."""

    def __init__(self):
        super().__init__()
        self.cfg = smoke_config()

    def forward(self, x):
        B, T = x.shape
        logits = torch.full((B, T, 257), -10.0)
        logits[:, -1, 65] = 10.0
        return logits


def test_generation_respects_max_length():
    result = generate(_NeverEosStub(), [10], max_new_tokens=5, strategy="greedy")
    assert result.ids == [65] * 5
    assert result.stopped_on_eos is False


def test_deterministic_generation_under_fixed_seed():
    model = _model(seed=5)
    prompt = [104, 101, 108, 108, 111]  # "hello"
    r1 = generate(model, prompt, max_new_tokens=24, strategy="sample",
                  temperature=1.0, generator=torch.Generator().manual_seed(42))
    r2 = generate(model, prompt, max_new_tokens=24, strategy="sample",
                  temperature=1.0, generator=torch.Generator().manual_seed(42))
    assert r1.ids == r2.ids
    g1 = generate(model, prompt, max_new_tokens=24, strategy="greedy")
    g2 = generate(model, prompt, max_new_tokens=24, strategy="greedy")
    assert g1.ids == g2.ids


# ---------------------------------------------------------------- training

def test_tiny_overfit_loss_drops_materially():
    torch.manual_seed(6)
    cfg = smoke_config()
    tok = ByteTokenizer()
    ids = tok.encode(synthetic_corpus(seed=99), add_eos=False)
    windows = make_windows(ids, cfg.context, n_windows=8)
    batch = torch.tensor(windows, dtype=torch.long)
    mask = torch.ones_like(batch)
    model = AZTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    losses = []
    model.train()
    for _ in range(50):
        loss = lm_loss(model(batch), batch, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < 0.6 * losses[0], f"loss {losses[0]:.3f} -> {losses[-1]:.3f}"


# ---------------------------------------------------------------- checkpoint

def test_checkpoint_reload_produces_identical_logits(tmp_path):
    model = _model(seed=7)
    ids = torch.randint(0, 257, (2, 16))
    with torch.no_grad():
        before = model(ids)
    path = save_checkpoint(model, tmp_path / "m.pt", meta={"step": 3})
    loaded, payload = load_checkpoint(path)
    with torch.no_grad():
        after = loaded(ids)
    assert payload["meta"]["step"] == 3
    assert loaded.cfg == model.cfg
    assert model_hash(loaded) == model_hash(model)
    assert torch.allclose(before, after, atol=1e-7)


def test_context_overflow_is_a_typed_error():
    model = _model()
    ids = torch.randint(0, 257, (1, smoke_config().context + 1))
    try:
        model(ids)
    except ValueError as exc:
        assert "context" in str(exc)
    else:
        raise AssertionError("expected ValueError for over-context input")


def test_research_config_parameter_count():
    cfg = research_config()
    model = AZTransformer(cfg)
    assert model.num_parameters() == cfg.parameter_count()
    assert 10_000_000 < model.num_parameters() < 20_000_000
