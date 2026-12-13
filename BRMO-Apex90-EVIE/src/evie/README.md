# EVIE-CE

Byte/symbol predictor for BRMO Apex90. EVIE is treated strictly as a
next-byte predictor and must beat statistical controls at equal total
submission size (weights counted twice: compressor + decompressor).

- `config.py` — clean-room transformer presets (0.5M–10.72M) with exact
  parameter counts and FP32/FP16/INT8/INT4 weight-byte accounting.
- `data.py` — streaming/mmap corpus loader, deterministic (seed, step) batch
  order, LR schedule, reproducible training manifests.
- `model_numpy.py` — tiny trainable NumPy smoke model (PyTorch is not
  installed in the current VM; no packages were installed).
- `torch_model.py` — the EVIE-CE transformer for PyTorch environments
  (guarded import, CPU default, optional CUDA); unexecuted here.
- `predictor.py` — deterministic probability → integer-frequency export
  (total 2¹⁴, min frequency 1) compatible with the range coder.

Training pipeline, smoke results, and limitations: `training/README.md`.
Evidence: `evidence/evie-ce-smoke.json`.
