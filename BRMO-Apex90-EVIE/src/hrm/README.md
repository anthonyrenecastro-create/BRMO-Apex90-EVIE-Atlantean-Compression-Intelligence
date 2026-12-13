# HRM recursive context mixing

Clean-room research code (original HRM/pVRAM E1-E48 specification not
available; no fidelity claimed).

- `mixer.py` — deterministic fixed-point logistic (geometric) context
  mixer: weights are integers on a 1/1024 grid summing to 1, updated by
  projected online gradient descent on cross-entropy.
- `ensemble.py` — order-0..3 adaptive context components plus toggleable
  pVRAM-inspired mechanisms, producing quantized frequencies for the
  existing `src/brmo/apex90.py` range coder; self-describing archive
  (magic `APXH`, config flags, length, SHA-256), exact round-trip.

Ablation: `ablations/pvram_hrm_ablation.py`, evidence in
`evidence/pvram-hrm-ablation.json`. Tests: `tests/test_pvram_hrm.py`.
