# Gate 1 results — AZ-Transformer control

Date: 2026-12-03. Branch: `gate-0-1-foundation`.
Implementation commit: `f6d1b4c85abdd520e5b1c498f59064f03c7411b8`.

Gate 1 acceptance (directive section 9): local CPU Transformer
forward/backprop, causality, masks, EOS, deterministic generation,
overfit smoke, checkpoint/reload, CLI; first training events recorded
in BlackBox and the test ledger independently verified.

## Environment

- Python 3.12.3; venv at `.venv/` (gitignored)
- torch 2.15.0+cpu, numpy 2.5.5, pytest 9.2.0, cryptography 51.0.0
  (pinned in `requirements.txt`; torch installed from the PyTorch CPU
  wheel index)
- Device: CPU only. No GPU used. No external datasets downloaded.

## Commands run and exact outcomes

### 1. BlackBox original test suite (run FIRST, before any use)

```
cd services/accountability/blackbox-py
../../../.venv/bin/python -m pytest tests/ -q
```
Result: **24 passed, 1 skipped, 0 failed** (0.30s).
The skip is `tests/test_fieldkit_bridge.py:31: fieldkit-py not found`
— the bridge test skips itself because the FieldKit package is absent.
FieldKit is deferred (decision D7); the snapshot was not modified.

### 2. AZ-LLM repo test suite

```
.venv/bin/python -m pytest tests/ -q
```
First run: 13 passed, 1 failed. The failure was a bug in the test, not
the model: `test_generation_respects_max_length` used a stub whose
scripted cycle reaches EOS within 3 tokens, so generation correctly
stopped at 2 tokens instead of the asserted 5. The test was fixed to
use a never-EOS stub; the model code was not changed.

Final run: **14 passed, 0 failed** (13.11s). Coverage: label-mask
objective vs manual NLL, completion loss vs manual masked NLL, padding
invariance of real-position logits, causality (future tokens cannot
change past logits), EOS stop, max-length cap, deterministic sampling
under a fixed seed, tiny overfit, checkpoint reload producing identical
logits, context-overflow typed error, research parameter count,
tokenizer roundtrip/EOS.

### 3. Parameter count (directive section 2: report exact count)

Research configuration (vocab 257, context 256, width 384, 6 blocks,
6 heads, MLP x4, RMSNorm, RoPE, tied head, no biases):

- Formula count: **10,720,512**
- `AZTransformer(research_config()).num_parameters()`: **10,720,512**
  (agrees; also asserted by a test, and inside the directive's
  10-20M band)
- Smoke configuration (context 64, width 128, 2 blocks, 4 heads):
  426,752 parameters.

### 4. Training smoke with BlackBox recording

```
.venv/bin/python -m training.train_smoke --steps 60 --seed 1234
```
Full-batch AdamW (lr 3e-3) on 8 fixed windows of SYNTHETIC templated
text (training/synthetic_data.py — synthetic data, smoke test only):

- Step 1 loss **5.5212** -> step 60 loss **2.1783**
- Checkpoint saved to `checkpoints/smoke/smoke-1234-1796348967/model.pt`
  (gitignored; model hash `ada97acbdfa5aa92...`)
- BlackBox ledger (dev FileSigner, FileSink checkpoints, vault):
  4 entries — 1 `model` + 3 `note` (run_start with config/seed/data
  SHA-256, checkpoint_saved with model hash + checkpoint SHA-256,
  run_end with initial/final loss).

Independent verification, two ways, both PASS:

- In-process, public key only (`blackbox.verify.verify` with the
  checkpoint records and vault): `result: PASS, entries: 4,
  checkpoints: 3, witnessed through: seq 3, unwitnessed tail: 0,
  vault rows: 4, errors: []`.
- Separate process via the package CLI
  (`python -m blackbox verify --ledger ... --device-key device.pub
  --checkpoints checkpoints.jsonl --vault vault.jsonl`): **PASS,
  exit code 0**, identical summary.

"Witnessed" here means checkpoints delivered to the local FileSink and
re-checked by the verifier; Gate 1 used **no independent witness
countersignature and no HSM** — the signer is a dev file key, as the
directive permits for development only.

### 5. Inference CLI

```
python -m models.transformer.cli --checkpoint <smoke ckpt> --prompt "the small model counts" --max-new 32
python -m models.transformer.cli --checkpoint /nonexistent.pt --prompt x   # exit 2, typed error
python -m models.transformer.cli --prompt x                                # exit 2, typed error (refuses to fabricate)
python -m models.transformer.cli --allow-untrained --config smoke --prompt abc --max-new 8  # works, labelled UNTRAINED
```
All four paths behaved as specified (directive section 2: typed
failure rather than fake answers).

## Honest limitations

- The smoke run trains a 426,752-parameter model for 60 steps on
  synthetic templated text. Its sampled output is degenerate (repeated
  tokens). **No coherent-language claim is made or implied.**
- The research configuration (10,720,512 params) was instantiated and
  counted but **not trained** in Gate 1; training it is Gate 2.
- No KV cache (directive permits it only after correctness; deferred).
- No BPE tokenizer (out of scope for Gate 1; byte-level only).
- BlackBox in Gate 1: dev FileSigner + local FileSink only. Production
  requirements from directive section 6 (isolated signer/HSM,
  independent witness domain, witness-timeout policy) are not yet met.
- HRMIT v1 snapshot was inventoried read-only (see
  `docs/hrmit-v1-inventory.md`); none of its code was executed, and its
  own licensing is unstated in the snapshot (only the vendored HRM
  reference subproject carries a license file — PolyForm
  Noncommercial 1.0.0). Import remains blocked on the operator
  resolving license/revision per directive section 0.
- FieldKit: not integrated (decision D7). The BlackBox
  `fieldkit_bridge` module is untouched and unused.
