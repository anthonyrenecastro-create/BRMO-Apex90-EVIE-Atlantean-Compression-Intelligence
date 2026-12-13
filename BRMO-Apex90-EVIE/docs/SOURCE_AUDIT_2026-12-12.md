# BRMO Apex90 — Source Audit (2026-12-12)

Read-only audit. No code was executed, no checkpoint was loaded, no large file was
downloaded, and no repository was modified. Sources inspected: the local extracted
tree `~/workspace/BRMO-Apex90-EVIE-Atlantean-Compression-Intelligence/EVIE-AZ-LLM`
(101 files), workspace filename/content search, and GitHub connector read tools
(`search_repositories`, `search_code`, `get_file_contents`, `list_commits`) under
`anthonyrenecastro-create` and `axiomzeta`.

Classification key (per directive §1): **D** = experimentally demonstrated,
**I** = implemented but insufficiently validated, **P** = mathematically proposed /
unimplemented, **U** = unsuitable for competition compression as-is.

## Headline findings

1. **The historical BRMO benchmark evidence is not in any accessible source.**
   The directive's numbers (Flash Extreme 230,795,548 bytes on enwik9, XZ
   224,220,496, PPMd 199,089,389, compact PPM 265,280,845 / 259,656,801,
   synthetic XML 2,399,542 → 76,009) appear nowhere in the workspace or GitHub
   code search except in the goal file that records the directive itself.
   Exact-string searches for `230795548`, `230,795,548`, and `enwik9` returned
   zero code hits under both owners. These remain **unverified claims** until
   Anthony supplies the original implementations, datasets, and run records.
2. **A BRMO Flash Extreme artifact does exist on GitHub, but only as a zip.**
   `anthonyrenecastro-create/BRMO-Nexus` (head `9af02d5580cfd7a54058f42fda16071a0da47a4d`,
   2026-12-10) contains exactly `.gitignore` and
   `BRMO-Flash-Extreme-Starter-v0.1.0.zip` (28,266 bytes, blob
   `16cdc6e1cebe123570cf5bbf3ade5ccc958e87fb`). The prior commit
   `171e0e288ab739a919a5e69cd532d779d67c0d6e` ("BRMO Unified R&D Initial
   Release") contains only `.gitignore`. Zip contents were not downloaded or
   extracted in this audit; whether it is the code behind the 230.8 MB result
   is unknown. At 28 KB it is plausibly a starter, not a full benchmark suite.
3. **`anthonyrenecastro-create/brmo-basline` is an empty repository** (409
   "Git Repository is empty" on root/commits) despite a description claiming
   unified lossless compression/dedup/predictive modeling. No code.
4. **No BRMO Project Apex v0.5, BRMO-pVRAM v0.2.0, Hieroboolean MRO, or
   Hierocoding source exists** in the workspace or either GitHub owner
   (exact-phrase code search: 0 hits each; repository search: 0). These are
   **P — proposed/named only** from the audit's vantage point.
5. **The EVIE tree contains no compression engine.** No arithmetic/range coder,
   no PPM/context-mixing predictor, no dictionary transform, no enwik tooling.
   The only "compression" in code is zlib level-1 storage tiering in
   `research/pvram/manager.py:93-96`. EVIE is a byte-level LM + memory overlay;
   the entire entropy-coding half of Apex90 must be built or imported.

## EVIE-AZ-LLM v0.2.0-alpha (local tree) — what is actually there

- **AZ-Transformer** (`models/transformer/`): decoder-only causal LM, 257-id
  byte vocab (256 bytes + EOS, no PAD), RMSNorm, RoPE, tied embeddings.
  Smoke config: context 64, width 128, 2 layers, 4 heads, MLP×4 →
  426,752 params. Research config: context 256, width 384, 6 layers, 6 heads
  → 10,720,512 params (`config.py:101-107`; count asserted in
  `tests/test_transformer.py::test_research_config_parameter_count`).
  **Class I** for compression: real next-byte predictor, but trained only on
  synthetic smoke data (60 updates, loss 5.5212 → 2.1783,
  `results/smoke_result.json`); research-size weights are not bundled, and the
  only research-config run is 2 steps (val loss 5.594 → 4.096,
  `results/research_two_step_trial.json`). No held-out bits/byte on real text
  exists anywhere in the tree.
- **Trainer** (`azllm/train.py`, `training/train_smoke.py`): AdamW, clipping,
  fixed seed, dataset hashes, deterministic held-out windows. Loads whole
  corpora into RAM (no streaming/mmap), no LR schedule, no accumulation, no
  optimizer-state resume, no quantization. **Class I** (mechanics demonstrated
  at smoke scale only).
- **Byte tokenizer** (`tokenizer/byte_tokenizer.py`): trivially reversible,
  EOS handling tested. **Class D** (as a component; it is not a transform).
- **Atlantean / Quadra Matrix SPI** (`research/atlantean/quadra_spi.py`
  verbatim core + `adapter.py` residual branch): implements Atlantean
  equations 5–10 (semi-implicit excitability PDE, conservative resource
  transport, bounded gain/threshold, binary LIF + surrogate-gradient BPTT),
  grid 4–16 (default 8×8), residual scale 0.1, modes
  off/lif/static/excitability/resource/feedback_off/coupled. Hybrid demo:
  677,888 total params, warm-started, 3 updates on the tiny corpus.
  Evidence is a **clean negative at smoke scale**: five-seed paired trial,
  mean final val loss 3.492782 (off) / 3.492042 (field-free LIF) /
  3.492016 (coupled); coupled−LIF mean −0.0000265 (SD 0.0000711), at mean
  wall time 0.078 s / 0.944 s / 2.046 s (`results/atlantean_paired_smoke.json`,
  `docs/ATLANTEAN_INTEGRATION.md`). Standalone SPI retention probe: coupled
  vs LIF accuracy 79.6% vs 80.8% (delay 4), 50.0% vs 50.8% (delay 12),
  52.1% vs 47.9% (delay 24), chance 50%
  (`docs/upstream/QUADRA_SPI_v2_retention_results.json`). **Class I, trending
  U at per-byte activation** — implemented and honestly ablated, no
  demonstrated benefit, ~26× smoke-trial wall time vs transformer-only.
  Adaptive/amortized activation is unimplemented.
- **pVRAM-T3n overlay** (`research/pvram/`): `TieredMemory` (RAM / zlib disk /
  optional CUDA byte tiers, budgets, SHA-256 integrity, LRU fallback,
  deterministic regeneration via trusted callbacks), `CachedInference`
  (incremental KV + packed SPI state, parity with full-context), two-field
  `FieldAdvisor` (advisory only). Evidence: greedy-token parity across
  baseline/RAM/disk/advisory/spill (`results/standalone_benchmark.json`,
  median 18.9 ms baseline vs 232.2 ms RAM vs 379.9 ms disk for 12 tokens —
  the cache is far slower than recomputation at this scale); synthetic
  240-read replay where the field policy **loses to LRU** (152 vs 157 fast
  hits, `results/pvram_replay.json`). The tree itself states this is a new
  reference implementation, **not** the original pVRAM v5.0 and not a
  validation of E1–E48 (`docs/upstream/README_PVRAM.md:3`), and that missing
  pieces include E26, E38–E41, reserved E46–E47
  (`docs/upstream/EVIE_NEXT_DIRECTIVE.md:12`). **Class I** as a memory/cache
  mechanism; **U** as a compression predictor — it predicts nothing; its
  value to Apex90 is at most state management, and current overhead argues
  against it in the hot loop.
- **BlackBox recorder** (`services/accountability/blackbox-py/`): local
  Ed25519-signed append-only ledger, verifier, attack tests. **Class D** for
  provenance recording (94 passed / 2 skipped overall suite,
  `results/atlantean_test_results.txt`); zero compression value, useful for
  evidence discipline. Local/unwitnessed trust model.
- **Checkpoints** (`checkpoints/demo-smoke.pt` 1,712,465 B,
  `demo-atlantean.pt` 2,726,594 B): smoke/integration artifacts only; not
  loaded in this audit. **Class U** as competition weights (synthetic-trained).
- **Docs/provenance**: `docs/SOURCE_MAP.json`, `MANIFEST.sha256`,
  `docs/upstream/SOURCE_PROVENANCE.md` (HRMIT-FD Gate 0 record; notes missing
  originals: full HRM mesh/neural implementation, FieldKit Guard source,
  OscillatorySynapseTheory implementation), `docs/reference/Atlantean_Algorithm_Revised.docx`
  (spec, not read as code), `docs/reference/HRMIT_FD_MASTER_DIRECTIVE.md`.
  Explicit non-claims recorded in `docs/INTEGRATION_AND_LIMITS.md:28`
  (no 27× holographic compression, no 99.9% efficiency, not all ten T3n
  fields). No LICENSE file in the tree; README states existing licensing
  restrictions remain and no redistribution permission is inferred.

## GitHub inventory (both owners)

Repository search hits (name/description): personal — `BRMO-Nexus`,
`brmo-basline` (empty), `BRMO-Apex90-EVIE-Atlantean-Compression-Intelligence`
(head `3635fe0113b0f8366a8728e9b88bf0d4c53beb9d`; root = `EVIE-AZ-LLM/` +
the retained zip), `EVIE-AZ-LLM`, `E.V.I.E.-NE` (single file: the same
v0.2.0-alpha zip, blob `cc3415dfe4846c554b8a942a3b94cca7a29f7c19`, head
`8785fd2d3d3709663359ce28d242dceb452a597e`), `hieromath-mode-quadra-seer`,
`thoth-hieromath-arc-arena`, 14 HRM-named repos (incl. `hrm-reference`,
`hrmit-equalibra`, `hrmit-intelligence-version-1.0`), 6 IFT repos.
`axiomzeta` — no BRMO/Apex90/pVRAM/EVIE/Hieromath/Hieroboolean/compression
repos; one Atlantean hit (`quadra-seer-equalibra-sovereign`), one HRM hit
(`sentinel-solo`), one IFT hit (`ift-quantum-circuit-experiment`).

Code search (personal owner): `BRMO` 9 hits — all in `trigame-ascendant`
(docs/integrations adapter stubs, not a compressor); `pVRAM` 10 hits —
`EVIE-AZ-LLM` scaling/readme/notebooks + trigame stubs; `T3n` 51 hits — real
ones in `EVIE-AZ-LLM` (`scaling/evie_t3n_2p5b.py`, `research/t3n_evie/`,
`experiments/t3n_evie/`), rest lockfile noise; `Quadra Matrix SPI` 1 hit
(`quadra-matrix777/tails_memory.py`); `Hieromathematics` 6 hits, all
`pvnp-millenial-problem-software`; `Atlantean` 298 hits across many
Quadra-Seer-family repos (chatbot/simulation cores, not compression).
Caveat: GitHub code search does not index zip contents and lagged the newly
pushed Apex90 tree (`Apex90` code search returned 0 despite the repo
existing), so "0 hits" means "not in indexed text," not proof of absence
inside archives.

Notable: **`EVIE-AZ-LLM` repo** (head
`98062a628662c001de0d55361adde59a7e48fbc9`) holds work beyond the local tree:
a 2,492,344,320-parameter T3n configuration (22 blocks, width 3072, 24
heads, context 1024; four active field residuals at strength 0.05;
`README_UNIFIED.md`) and a vectorized Attractor (41.82× forward / 39.16×
fwd+bwd CPU speedup at 256 positions, attention-only;
`experiments/t3n_evie/ATTRACTOR_OPTIMIZATION.md`). Evidence is mechanics-only:
73 CPU tests passed/3 skipped, four small-model updates val NLL
5.57565 → 5.18271, full 2.5B training/CUDA fit unverified. **Class I**;
**U** for Hutter purposes at that scale (weights alone would be ~10 GB FP32,
~2.5 GB INT8 — two orders of magnitude over the entire 90 MB budget), but the
field-residual code is a candidate mechanism source. Six of ten T3n fields
are retained-but-inactive there, including "Finisher," explicitly assigned
to compression and not activated.

## Workspace inventory (outside the EVIE tree)

- **HRM**: formal theory docs (`~/workspace/user/files/HRM_Formal_Theory_Revised_2026.docx`
  and predecessors), `az-sentinel/renamed/` (Rust HRM engine + gateway),
  `hrmit-nexus-train/` (JAX byte RNN-LM on WikiText-2), telemetry/HRMIT zips
  in `~/workspace/user/files/`. Best evidence is negative for the mesh as a
  predictive add-on: Sentinel falsifier battery (seed 20261023, 12 trials,
  18×18 mesh) — topology/field/geometry/cognition/efficiency/hierarchy
  falsified or inert, memory and attribution supported; full-vs-statistics
  separation 0.5045 vs 0.8177, paired −0.2036
  (`az-sentinel/renamed/benchmarks/REPORT.md`). HRMIT LM: loss floor ~3.16–3.20
  across lanes, prompt conditioning failed. **Class I** as a dynamical system;
  **U** as an assumed compression mixer until it beats a conventional mixer
  head-to-head — no such test exists. The directive's HRM recursive context
  mixing is **P** (no implementation found).
- **Hieromathematics**: only concrete code is `pvnp-src/src/hieromath.ts` — a
  bounded linear combiner compiling HRM state into SAT/TSP search directives
  (clamped weighted averages; explicitly never waives proof checks). No
  structural/XML/grammar compression code anywhere. **Class I** in its own
  domain, **P** for every compression use in directive §7.
- **IFT**: `ift-drsstc/` (propulsion), quantum-circuit experiments,
  `hrmit-nexus-train/run_ift_coupling.py` with a clean negative result: IFT
  field coupling collapsed prompt diversity monotonically (collapse step
  105.7 → 6.3/1.2/0.0 as λ rose 0→0.1/0.3/0.5;
  `hrmit-push-staging/nexus/results/diag_ift_coupling_notes.md`).
  **Class U** for compression in tested form; no T3n-compression adaptation
  found beyond EVIE's field residuals.
- **Atlantean (other copies)**: `quadra-mode-insight/`, `quadra-sovereign-local/`,
  `quadra-audit/` carry chatbot Atlantean cores — same lineage, no compression
  relevance beyond the SPI core already in EVIE.
- **No enwik8/enwik9 data, no cmix/fx2/neif, no PPM implementation, no
  arithmetic coder** anywhere in the workspace.

## Mechanism classification summary

| Mechanism | Class | Basis |
|---|---|---|
| Byte tokenizer / EOS | D | Tested, reversible |
| AZ-Transformer next-byte predictor | I | Real code; smoke training only; no real-corpus bpb |
| EVIE trainer | I | Smoke-scale mechanics; no streaming/schedule/quantization |
| Atlantean/SPI residual branch | I→U per-byte | Ablated; no benefit, large overhead |
| pVRAM tiered memory / KV cache | I (U as predictor) | Parity proven; slower than recompute; field policy < LRU |
| T3n field residuals (2.5B track) | I | Mechanics tests; untrained at scale; oversized for budget |
| BlackBox ledger | D | Provenance only |
| BRMO Flash Extreme | P (artifact exists, contents unaudited) | Zip in BRMO-Nexus; benchmark numbers unverified |
| BRMO Project Apex v0.5 / Apex90 prior / BRMO-pVRAM v0.2.0 | P | Not found anywhere |
| pVRAM E1–E48 original | P | Explicitly not supplied; E26/E38–E41/E46–E47 missing |
| Directive §4 modules (semantic gravity, causal recursive, temperature, fractal hierarchy, diffusion, renormalization, meta-efficiency) | P | No implementations found |
| HRM recursive context mixing | P | HRM exists; mixing does not; mesh evidence negative |
| Hieromath structural compression / Hierocoding / Hieroboolean MRO | P | Only SAT/TSP directive compiler exists |
| IFT/T3n compression adaptation | U/P | Tested IFT coupling is a clean negative |

## Missing sources needed from Anthony (in priority order)

1. **BRMO Flash Extreme v0.1 source + benchmark evidence** — is
   `BRMO-Flash-Extreme-Starter-v0.1.0.zip` in BRMO-Nexus the real engine or a
   starter? Needed: the code that produced 230,795,548 bytes, the exact
   enwik9 file/hash used, run logs, and the synthetic XML dataset + archive
   (2,399,542 → 76,009). Without these, Gate "historical baseline" cannot be
   reproduced and the numbers cannot be cited as demonstrated.
2. **BRMO Project Apex v0.5 and any prior Apex90/BRMO-pVRAM v0.2.0 code** —
   not present in workspace or GitHub under either owner.
3. **Original pVRAM v5.0 specification/source (E1–E48)**, including the
   already-flagged missing E26, E38–E41 and reserved E46–E47.
4. **Hieromathematics/Hierocoding/Hieroboolean MRO specifications or code** —
   nothing compression-related exists locally.
5. **Any trained EVIE weights beyond smoke checkpoints** and the corpora/
   manifests behind them, if they exist; otherwise EVIE-CE starts from
   random initialization.
6. **License/ownership confirmation** for the EVIE tree and BRMO-Nexus zip
   before any public competition disclosure (tree has no LICENSE; README
   reserves rights).

## Bottom line

What is demonstrably in hand: a real, honestly-ablated byte-LM research
prototype (EVIE + Atlantean + pVRAM overlay) with clean negative results for
its two novel branches at smoke scale, plus strong provenance tooling. What
is not in hand: every BRMO compression implementation and benchmark artifact
the directive's baseline rests on, the original pVRAM mathematics, all
Hieromath compression material, and the entire entropy-coding/predictor
stack (PPM, context mixing, arithmetic coding, structural transforms) that a
sub-90 MB enwik9 entry is mostly made of. The fastest path to ground truth
is item 1 above: audit the BRMO-Nexus zip contents against the claimed
230.8 MB result.
