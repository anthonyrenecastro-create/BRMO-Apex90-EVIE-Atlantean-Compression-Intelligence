# Hieromath transform ablation (2026-12-12)

Reproduce: `python3 benchmarks/ablation_hieromath.py`
Evidence: `evidence/hieromath-ablation.json` (sizes, bpb, runtime,
peak RSS, dictionary/metadata accounting, dataset SHA-256; exact
reconstruction verified every run).

Compressor: Python apex90, model=order2, match on. Total = full
archive bytes; transform header/dictionaries/metadata are inside the
archive and itemized in the JSON. Seed 20261212.

| Dataset | Bytes | Baseline | All | Words only | Numbers only | Best config |
|---|---:|---:|---:|---:|---:|---|
| synthetic_xml_wiki | 90,381 | 20,366 | 19,293 (−5.27%) | 18,511 (−9.11%) | 21,257 (+4.38%) | all−numbers 18,451 (−9.40%) |
| multilingual | 70,112 | 3,118 | 3,268 (+4.81%) | 3,268 (+4.81%) | 3,181 (+2.02%) | baseline |
| repetitive | 70,000 | 157 | 241 (+53.50%) | 231 (+47.13%) | 229 (+45.86%) | baseline |
| random | 40,000 | 44,697 | 44,866 (+0.38%) | 44,795 (+0.22%) | 44,845 (+0.33%) | baseline |
| real_local_text | 90,000 | 26,995 | 27,529 (+1.98%) | 27,181 (+0.69%) | 27,388 (+1.46%) | baseline |

Component verdicts (alone vs baseline, synthetic wiki / elsewhere):

- **Words**: −9.11% synthetic; +0.22% to +47% elsewhere. Only
  component with a real win, and only on wiki-shaped text with a
  small repeated vocabulary. Dictionary there: 33 entries, 238 B.
- **Markup**: −0.56% synthetic; no entries selected elsewhere
  (identical to all-off control). Small candidate win.
- **Templates**: +0.08% synthetic; neutral elsewhere. Not retained
  as-is.
- **Case**: +0.87% synthetic, positive everywhere. Rejected as-is.
- **Numbers/timestamps**: +4.38% synthetic, positive everywhere.
  Delta varints break digit-level predictability and long matches.
  Rejected as a pre-transform; a numeric *predictor* inside the
  mixer remains a separate hypothesis.
- **All-off control**: +54 to +99 B vs baseline — the container
  header/SHA/dictionary framing cost when nothing is transformed.

Negative results preserved. Generated/local corpora only; not
enwik9 evidence. Re-ablate against the native engine and any
EVIE-CE predictor before enabling anything by default; corpus-gated
selection (transform only when it wins on a sample) is the likely
integration shape.
