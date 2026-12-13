# BRMO Apex90 — EVIE Atlantean Compression Intelligence

Axiom Zeta Innovations R&D branch for a unified, exactly lossless compression engine targeting a combined enwik9 submission below 90,000,000 bytes (stretch: below 85,000,000). These are engineering objectives, not claimed results.

## Current state (2026-12-12)

- Original EVIE archive and extracted `EVIE-AZ-LLM/` tree are preserved on `main`.
- This branch adds the first executable Apex90 statistical prototype: deterministic 32-bit range coding, adaptive PPM order-0/1/2, interpolated context mixing, optional long-range match prediction, SHA-256 verification, and malformed-archive rejection.
- 17 prototype tests pass. Generated-sample ablations are in `benchmarks/BENCHMARKS.md`; they are not enwik9 or Hutter results.
- Official-rule verification and source/evidence audit are in `docs/`.
- Historical BRMO benchmark evidence has not yet been recovered; those numbers are unverified until source, dataset hashes, and logs are supplied.
- EVIE-CE neural prediction, pVRAM/HRM/Atlantean/Hieromath mechanisms, native inference, and large-corpus benchmarks remain experimental work gated by ablations and total-size accounting.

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
