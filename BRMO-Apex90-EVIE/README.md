# BRMO Apex90 — EVIE Atlantean Compression Intelligence

Axiom Zeta Innovations R&D branch for a unified, exactly lossless compression engine targeting a combined enwik9 submission below 90,000,000 bytes (stretch: below 85,000,000). These are engineering objectives, not claimed results.

## Current state (2026-12-12)

- Original EVIE archive and extracted `EVIE-AZ-LLM/` tree are preserved on `main`.
- Python statistical prototype v0: deterministic 32-bit range coding, adaptive PPM order-0/1/2, interpolated context mixing, optional long-range match prediction, SHA-256 verification, and malformed-archive rejection. 17 tests pass.
- Native C++ statistical engine v2 in `native/`: order-0/1/2/3 PPM-style contexts, mixed models with word-prefix/partial-byte contexts, cost-aware match gating, stored-block fallback, bounded deterministic context pruning/renormalization, streaming I/O, SHA-256 verification, and malformed-archive rejection. 24 tests pass; evidence is in `native/BENCHMARKS_NATIVE.md`.
- EVIE-CE scaffold in `src/evie/` and `training/`: exact 0.5M-10.72M parameter presets, INT8/INT4 counted-twice accounting, streaming/mmap data, reproducible manifests, checkpoint resume, probability quantization, and ablation controls. 6 tests pass. PyTorch transformer is defined but unexecuted in the current VM; NumPy smoke results are generated-corpus only.
- Hieromath reversible structural transform in `src/hieromath/` + `src/transforms/`: markup/word/template dictionaries (counted), case codes, number/timestamp deltas, exact SHA-256 reconstruction, 17 tests pass. Ablation (`ablations/HIEROMATH.md`): word dictionary −9.11% on synthetic XML/wiki vs order-2+match baseline; numbers/case/templates negative; transform loses on multilingual/repetitive/random/real local text. Not enabled by default.
- Generated-sample ablations are not enwik9 or Hutter results.
- Official-rule verification and source/evidence audit are in `docs/`.
- Historical BRMO benchmark evidence has not yet been recovered; those numbers are unverified until source, dataset hashes, and logs are supplied.
- HRM/pVRAM-inspired mixing in `src/hrm/` + `src/pvram/`: deterministic fixed-point logistic mixer beats order-3 on real local docs/code in Python ablation; recursive weighting is cheaper and mixed; temperature/fractal/diffusion/semantic/resource mechanisms mostly hurt at equal weight and all-combined is worse than logistic alone. 11 tests pass; native port required.
- Atlantean/Quadra SPI, qualified EVIE-CE training, enwik-scale tuning, and large-corpus benchmarks remain experimental work gated by ablations and total-size accounting.

## Quick start

Linux/macOS:

```bash
./scripts/run_tests.sh
python3 src/brmo/apex90.py --help
```

Windows PowerShell:

```powershell
.\scripts\run_tests.ps1
python src\brmo\apex90.py --help
```

## Accounting rule

TOTAL SIZE = encoded payload + decoder + compressor + model weights + dictionaries + metadata + all other required assets. A mechanism is retained only if it reproducibly reduces that total against strong controls.

## Licensing

No license has been selected for this branch. Hutter Prize payout requires OSI-licensed public source; that disclosure/licensing decision is separate and has not been made here.
