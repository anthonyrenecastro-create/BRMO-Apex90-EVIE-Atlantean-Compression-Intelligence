# Continuation instructions

## Verify current state

Linux/macOS:

```bash
bash scripts/run_tests.sh
bash native/build.sh
python3 -m unittest -v native/tests/test_native.py
```

Windows PowerShell:

```powershell
.\scripts\run_tests.ps1
.\native\build.ps1
python -m unittest -v native/tests/test_native.py
```

## Next engineering gates

1. Recover historical BRMO source/evidence or retire those claims from acceptance criteria.
2. Benchmark native engine on enwik8 and disjoint larger windows before full enwik9.
3. Tune bounded context caps and match gating at larger scale; port logistic mixing natively.
4. Corpus-gate Hieromath word/markup transform; keep numbers/case/templates off unless re-ablated positive.
5. Train EVIE-CE on real corpus with PyTorch/GPU only under explicit compute approval; compare total counted size, not loss alone.
6. Implement fixed-point/quantized deterministic neural inference and native export.
7. Package official-score assets and measure S exactly.
8. Decide OSI licensing/disclosure and GPL separation before any submission.
