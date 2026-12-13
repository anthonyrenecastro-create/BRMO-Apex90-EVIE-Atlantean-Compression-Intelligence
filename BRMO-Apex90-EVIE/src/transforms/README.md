# Reversible transforms

`pipeline.py` integrates the Hieromath transform
(`../hieromath/transform.py`) with the Python apex90 compressor:
original → counted container (header + dictionaries + token stream)
→ apex90 archive. The whole container is compressed, so dictionary
and metadata bytes are inside the archive and counted in its size.
Baseline for ablation is the same compressor on raw bytes.

Lossy semantic substitution is prohibited; decoding verifies the
original length and SHA-256.

Ablation: `benchmarks/ablation_hieromath.py`, evidence in
`evidence/hieromath-ablation.json`, summary in
`ablations/HIEROMATH.md`. Headline: word dictionary −9.11% on
synthetic XML/wiki; numbers/case/templates negative; transform
loses to baseline on multilingual/repetitive/random/real local
text. Not enabled by default anywhere.
