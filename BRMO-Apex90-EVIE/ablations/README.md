# Ablations

Every mechanism requires individual and combined ablation against strong
controls. Negative evidence is preserved.

## HRM/pVRAM mixing ablation (2026-12-12)

`pvram_hrm_ablation.py` -> `evidence/pvram-hrm-ablation.json`.
Clean-room adaptations only; original E1-E48 spec unavailable.
Datasets: 16 KiB generated XML / multilingual / repetitive, 8 KiB random,
16 KiB real local docs, 16 KiB real local code (hashes in evidence JSON).
Variants: order2, order3, equal-weight interpolated mix of order0..3,
each mechanism alone, all combined. Metrics: cross-entropy bpb, actual
range-coded archive bytes, runtime, process peak RSS.

Findings (bpb; see JSON for archive/runtime/memory):

- Equal-weight interpolation is a weak control (order-0 drag): e.g. XML
  1.491 vs order3 0.786. Gains vs interp_mix overstate mechanism value;
  order3 is the meaningful bar.
- Fixed-point logistic mixing beats order3 on real docs (3.484 vs 3.536),
  real code (2.219 vs 2.238), random (8.078 vs 8.858), ties repetitive
  (0.437 vs 0.435), loses XML (0.801 vs 0.786) and multilingual
  (0.554 vs 0.507).
- Causal recursive weighting beats order3 only on real docs (3.479),
  near-ties real code (2.240 vs 2.238), loses elsewhere; ~2x cheaper
  than logistic mixing in Python.
- Temperature, fractal, diffusion, semantic-gravity and resource
  admission, added at equal component weight, mostly hurt vs interp_mix
  on structured/real text (semantic +0.043..+0.079 bpb; fractal
  +0.020..+0.126; diffusion ~0 to +0.026; temperature mixed,
  -0.024 XML to +0.041 multilingual). Fractal/semantic help only on
  repetitive/random. They need learned (logistic) weighting, not equal
  weight, before any claim.
- Resource cap 3000 never pruned at these sizes; probation (2 sightings)
  is the binding constraint and costs +0.030..+0.043 bpb on real text.
  Admission policy is a memory bound, not a compression win here.
- All-combined is worse than logistic alone on every dataset except
  repetitive/random-adjacent cases (XML 0.843 vs 0.801; multilingual
  0.672 vs 0.554; real code 2.311 vs 2.219) at ~3x logistic runtime.
  Combining unweighted weak components dilutes the mixer.
- Python speed is far from competition grade: all-combined ~17-24 s per
  16 KiB (~1 KB/s); logistic alone ~6-10 s per 16 KiB. Native
  implementation required before any enwik-scale use.
