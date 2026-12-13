# EVIE-CE training scaffold

EVIE-CE is trained strictly as a next-byte/symbol predictor for lossless
compression — never as a conversational model. Every mechanism must earn its
place against statistical controls at equal **total** submission size
(payload + decoder + compressor + weights + dictionaries + metadata).

## Environment reality (2026-12-12)

- **PyTorch is not installed** in this VM and no packages were installed.
  The executable smoke path is a tiny NumPy model (`src/evie/model_numpy.py`,
  manual backprop + Adam). The EVIE-CE transformer is defined in
  `src/evie/torch_model.py` (guarded import; CPU default, CUDA only when
  explicitly requested and available) but is **unexecuted** here.
- No existing EVIE checkpoints were executed; preserved EVIE code was read as
  text only. No downloads, no paid cloud, nothing published.

## Architecture counted exactly (`src/evie/config.py`)

257-id vocabulary (256 bytes + EOS), context 256, pre-norm RMSNorm blocks,
RoPE (no learned position table), no biases, MLP ×4, tied embedding/output.

Exact count: `vocab·d + L·(12d² + 2d) + d`.

| Preset | d | Layers | Heads | Parameters (exact) | INT8 bytes | INT4 bytes | INT4 counted twice* | Breakeven Δbpb at enwik9 (INT4×2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| evie-ce-0.5m | 144 | 2 | 4 | 535,392 | 535,504 | 267,808 | 535,616 | 0.00428 |
| evie-ce-1m | 200 | 2 | 5 | 1,012,400 | 1,012,512 | 506,312 | 1,012,624 | 0.00810 |
| evie-ce-2m | 288 | 2 | 4 | 2,066,112 | 2,066,224 | 1,033,168 | 2,066,336 | 0.01653 |
| evie-ce-4m | 256 | 5 | 4 | 4,000,768 | 4,001,024 | 2,000,640 | 4,001,280 | 0.03201 |
| evie-ce-6l256 (directive config) | 256 | 6 | 4 | 4,787,712 | 4,788,016 | 2,394,160 | 4,788,320 | 0.03831 |
| evie-ce-6m | 320 | 5 | 5 | 6,229,760 | 6,230,016 | 3,115,136 | 6,230,272 | 0.04984 |
| evie-ce-8m | 368 | 5 | 4 | 8,224,064 | 8,224,320 | 4,112,288 | 8,224,576 | 0.06580 |
| evie-ce-10.72m (AZ-Transformer scale) | 384 | 6 | 6 | 10,720,512 | 10,720,816 | 5,360,560 | 10,721,120 | 0.08577 |

\* Weights ship in both compressor and decompressor, so stored bytes are
counted twice. INT8/INT4 include one fp32 scale + zero-point per tensor
(8 bytes × tensor count). Breakeven Δbpb = counted-twice bytes × 8 / 10⁹:
the payload improvement over the full enwik9 needed just to pay for the
weights (0.01 bpb = 1.25 MB at that scale). Quantization figures are storage
accounting only — post-quantization accuracy is unmeasured.

Note the directive's 6-layer/width-256 configuration is 4.79M parameters,
inside its 4–6M target band.

## Pipeline (`src/evie/data.py`, `training/train.py`)

- **Streaming/mmap corpus**: files memory-mapped, never loaded whole;
  windows sampled by offset (`MmapCorpus.batch`).
- **Reproducible order**: batch offsets are a pure function of `(seed, step)`.
- **Manifest**: `manifest.json` records config, hyperparameters, corpus
  files/bytes/SHA-256, seed, and environment (`write_manifest`).
- **LR schedule**: linear warmup + cosine decay to 10% of base.
- **Gradient accumulation**: `--accum` micro-batches per optimizer step.
- **Checkpoint continuation**: `.npz` weights + Adam state + JSON sidecar;
  `--resume` continues step count and optimizer exactly (proven below).
- **Probability export** (`src/evie/predictor.py`): any predictor exposes
  257-symbol probabilities; `quantize_frequencies` maps them deterministically
  to integer frequencies summing to 2¹⁴ with every symbol ≥ 1, ready for the
  range coder's cumulative table.

## Smoke run (evidence: `evidence/evie-ce-smoke.json`)

Generated structured wiki-like XML (`training/corpus.py`, no downloads):
65,536-byte train corpus (seed 1), 16,384-byte holdout (seed 2, disjoint
entities). TinyByteMLP: context 8, embedding 24, hidden 128, **64,025
parameters**; 300 steps × batch 256 × accumulation 2, Adam, base LR 3e-3.

| System | Holdout bpb |
|---|---:|
| Neural smoke, before training | 8.029 |
| **Neural smoke, after 300 steps** | **1.258** |
| Order-0 control (prequential) | 4.957 |
| Order-1 control (prequential) | 3.236 |
| Order-2 control (prequential) | 2.117 |
| Neural after checkpoint resume (+10 steps) | 1.245 |

- Train loss: 5.485 → 0.822 nats/byte (first-10 vs last-10 step means).
- Runtime: 25.5 s training (VM: 4 cores); controls 0.61 s total.
- Checkpoint resume proof: resumed at step 300, ended at step 310, holdout
  bpb improved 1.258 → 1.245.
- Asymmetry, stated plainly: controls adapt online on the holdout (favors
  controls); the neural model is frozen after training-corpus training.
  The corpus is generated and highly templated — **these bpb values do not
  transfer to enwik9** and no enwik9 claim is made. At holdout scale the
  smoke model's own weights (64,025 params ≈ 128 KB counted twice at INT8)
  dwarf any payload saving; model size only pays at corpus scale, which is
  exactly what the breakeven table quantifies.

## Commands

```sh
python3 src/evie/config.py            # preset table with exact counts
python3 training/test_evie_ce.py      # 6 tests
python3 training/train.py --steps 300 --out-dir /tmp/evie-smoke
python3 training/train.py --steps 300 --resume /tmp/evie-smoke/checkpoint.npz
python3 training/train.py --corpus FILE.bin --steps 1000   # real corpus via mmap
python3 training/ablation.py          # regenerates evidence/evie-ce-smoke.json
```

## Limitations / outstanding

- Transformer training, CUDA path, incremental KV-cache inference,
  quantization-aware training, distillation, and native C++ export are
  scaffolded or specified but **unexecuted** (no PyTorch in VM).
- Float inference is not bit-exact across machines; fixed-point inference is
  required before any competition use.
- INT8/INT4 accuracy unmeasured; storage accounting only.
- Next evidence step: train the smallest transformer preset on enwik8-scale
  data in a PyTorch environment and ablate against the order-2/mixed PPM
  control at equal total size before scaling up.
