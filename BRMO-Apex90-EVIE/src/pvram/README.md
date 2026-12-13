# pVRAM adaptations

Clean-room computational adaptations inspired by the directive's
E1-E48 descriptions. The original specification has not been recovered;
no mechanism is assumed beneficial without ablation, and none claims
fidelity to the original equations.

- `dist.py` — sparse byte distributions + range-coder quantization.
- `recursive.py` — causal recursive predictor weighting, multi-timescale
  loss EMAs, softmax weights (E12-E13 inspired).
- `temperature.py` — cognitive-temperature/regime controller (E16-E19).
- `fractal.py` — fractal context hierarchy (corpus/line/markup/word/byte)
  and knowledge-diffusion smoothing from prefix siblings (E27-E30, E17).
- `semantic.py` — semantic-gravity context retrieval prototype: diagonal
  PSD metric over byte-class feature windows, loss/relevance weighting
  (E1-E6). Bounded, causal, deterministic.
- `resource.py` — resource-aware context admission/pruning: probation,
  value-scored deterministic pruning under a capacity cap (E43-E44).

Ablation: `ablations/pvram_hrm_ablation.py`, evidence in
`evidence/pvram-hrm-ablation.json`. Tests: `tests/test_pvram_hrm.py`.
