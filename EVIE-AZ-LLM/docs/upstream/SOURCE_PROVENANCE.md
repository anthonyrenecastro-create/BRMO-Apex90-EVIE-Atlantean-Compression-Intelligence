# Source Provenance — AZ-LLM / HRMIT-FD

Gate 0 record. All imported snapshots are preserved as supplied; corrections and
new work are separate commits, never edits to upstream snapshots in place.

## Handoff bundle (verified 2026-12-03)

- Package: `AZ_LLM_Muse_Master_Handoff.zip` supplied by the operator (Zebulon).
- `SOURCE_MANIFEST.json` verification: **147/147 files match SHA-256 and byte
  size; 0 mismatches, 0 missing.** Manifest status line: "Source snapshots and
  implementation directive, not an implemented integrated platform."
- Excluded from the bundle by its own manifest: `FieldKit-App-Debug-Nov25.apk`
  (not selected for handoff).

## Import map (bundle path -> this repository)

| Bundle source | Imported to | Notes |
| --- | --- | --- |
| `sources/blackbox/blackbox-py/` | `services/accountability/blackbox-py/` | Upstream Python recorder/verifier, exact copy incl. tests |
| `sources/triunity_mcal/` | `services/orchestrator/triunity_mcal/` | Upstream TypeScript MCAL extraction incl. original tests and its own SOURCE_MANIFEST.json |
| `sources/hrmit/encoder_text.py` | `research/hrmit/legacy/encoder_text.py` | Original JAX experiment |
| `sources/hrmit/gru_text.py` | `research/hrmit/legacy/gru_text.py` | Original JAX experiment |
| `sources/hrmit/original_gated_step.py` | `research/hrmit/legacy/original_gated_step.py` | User-supplied cell fragment; NOT the full original generator |
| `sources/hrmit/training_record.pdf` | `research/hrmit/legacy/training_record.pdf` | Historical training ledger dated 2026-12-02; values are reported history, not re-verified |
| `sources/hrm_telemetry/` | `research/hrm/telemetry/` | HRM telemetry application snapshot; a telemetry app, not a validated LM backbone |
| `sources/sovereign_vault/sovereign-vault-main/` | `services/vault/sovereign-vault/` | Existing Next.js/Payload implementation, AGPL-3.0 (LICENSE preserved in place) |
| `sources/fieldkit_reference/*.pdf` | `docs/reference/fieldkit/` | Reviewer packet + draft test protocol only; no Guard source supplied |

## Additional operator-supplied sources (2026-12-03, held outside this repo)

| Source | Held at | Notes |
| --- | --- | --- |
| Quadra-Seer Sovereign repo snapshot (`quadra-seer-equalibra-sovereign-main`, commit 61dd6d6f) | workspace `sources/quadra-seer/` | Separate product repository; integration is via its API surface per directive section 7, not by merging code |
| HRMIT intelligence v1.0 repo snapshot (`hrmit-intelligence-version-1.0-main`, commit cce449f3, 343 files) | workspace `sources/hrmit-v1/` | **Imported 2026-12-03** to `research/hrmit/v1/` (code only, 322 files; weights/datasets excluded and hash-recorded) — see the HRMIT v1 import section below and DECISIONS D12/D15 |
| `Atlantean_Algorithm_Revised.docx` (2026-12-03) | `docs/reference/Atlantean_Algorithm_Revised.docx` (copy) | Revised HRMIT-FD technical specification: corrected field equations, discretization, falsifiable criteria |
| `Unconfirmed_354448.crdownload` | not imported | Byte-identical to `research/hrmit/legacy/encoder_text.py` (SHA-256 71134cf9...502b) |
| `Unconfirmed_929197.crdownload` | not imported | Byte-identical to `research/hrmit/legacy/gru_text.py` (SHA-256 6c294eb4...6b0e0) |
| `blackbox-py.zip` (standalone) | not imported | Same upstream package as the bundle copy already imported |
| `triunity_mcal_cognitive_orchestration.zip` (standalone) | not imported | Same extraction as the bundle copy already imported |

## HRMIT v1 import (2026-12-03, decision D15)

- Source: workspace `sources/hrmit-v1/` (`hrmit-intelligence-version-1.0-main`,
  upstream commit `cce449f3`, 343 files / 39,017,347 bytes as supplied).
- Destination: `research/hrmit/v1/` — internal structure preserved exactly.
- Imported: **322 files / 1,791,721 bytes** (code, tests, docs, notebooks, and
  small metadata/record JSONs, incl. `checkpoints/*.json` placeholder records
  and `nexus/results/weights/*.run.json` run records).
- **License status: UNLICENSED / all rights reserved** per operator directive
  (DECISIONS D12). No license file is added for the v1 code. The only license
  in the tree remains the vendored
  `hrm-reference-tpu-version-main/LICENSE` (PolyForm Noncommercial 1.0.0),
  intact in place, covering only that subproject.
- Excluded per the no-weights/no-datasets rule (D15): **21 files /
  37,225,626 bytes**, recorded below by SHA-256 so any copy can be verified
  against this record. The files remain in the operator's local snapshot.

| Excluded path (relative to snapshot root) | Kind | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `nexus/results/weights/cami_critic_2026-10-17T18-18-40Z.npz` | Weight (.npz) | 572 | `3a676a8c88f50b450f29f898d546f6071d6a49250ab89ef3ff15ab126a2604dd` |
| `nexus/results/weights/cami_critic_2026-10-17T18-22-31Z.npz` | Weight (.npz) | 572 | `3a676a8c88f50b450f29f898d546f6071d6a49250ab89ef3ff15ab126a2604dd` |
| `nexus/results/weights/cami_critic_2026-10-17T22-20-19Z.npz` | Weight (.npz) | 572 | `3a676a8c88f50b450f29f898d546f6071d6a49250ab89ef3ff15ab126a2604dd` |
| `nexus/results/weights/cami_critic_2026-10-18T05-09-17Z.npz` | Weight (.npz) | 572 | `3a676a8c88f50b450f29f898d546f6071d6a49250ab89ef3ff15ab126a2604dd` |
| `nexus/results/weights/hrm_cogtext.npz` | Weight (.npz) | 5,513,936 | `a8efd394df661369657bfd46c74d18eca59bd69643ad4da1c3dd7ca6fdd88025` |
| `nexus/results/weights/hrm_cogtext_cami_lr_sweep.npz` | Weight (.npz) | 2,627,792 | `a14552bb7c03f509748fc386cdba7488118bf1b686aa1edc4c870c9fe5706957` |
| `nexus/results/weights/hrm_cogtext_evie_baseline.npz` | Weight (.npz) | 2,627,762 | `399226d0cdca23596a8f49d5efbbed2962fb42ecedd25d2729466b24a4f0a561` |
| `nexus/results/weights/hrm_cogtext_evie_cpu_validation.npz` | Weight (.npz) | 790,224 | `6f36184ae3417eb45fb57d372e11c31164bb7215a0f432e8d30248899a87a703` |
| `nexus/results/weights/hrm_cogtext_prompt_conditioned.npz` | Weight (.npz) | 2,627,792 | `2d74f67bfd5b5d1ba36125fb08055b19d9ff03fc46be9f06a1d251fab7feccb7` |
| `nexus/results/weights/hrm_cogtext_scale_final.npz` | Weight (.npz) | 2,627,792 | `2eff2c93392b2ff690d2d1a4652fb58b42d1dbe687e7e269916db088d5e8d629` |
| `nexus/results/weights/hrm_enc_text.npz` | Weight (.npz) | 73,414 | `a652c79c7942d257f662466db67fa4297f1c56395a53f968f4a387cff1573a66` |
| `nexus/results/weights/hrm_gru_hier_text.npz` | Weight (.npz) | 44,210 | `c6b8a7f0e89991c40b6425e24c91b1355c59d4c9f65a9bde721bff463b33be3e` |
| `nexus/corpus/prompt_completion_full_train.jsonl` | Dataset | 5,203,910 | `ec00799518087eafed79694fb2e6e7735845aec6ba24d27c5f33995ce9b747f5` |
| `nexus/corpus/prompt_completion_train.jsonl` | Dataset | 1,252,192 | `2eb7575c7da9ef21ade6b016bbbb43a5a2252eff79694329647dd9b3face7e0e` |
| `nexus/corpus/prompt_completion_heldout.jsonl` | Dataset | 156,838 | `4e04531f9e75fbfb2e2aa6a1fc942d110ad396d81708169c620d08650d294661` |
| `nexus/corpus/wikitext-2.txt` | Dataset | 13,173,557 | `9dc602c916a5d12ef7f63d2c1ab84baf463e770044a5fa694f428fde20631e38` |
| `nexus/results/cami_experiences_2026-10-17T18-18-40Z.json` | Dataset | 128,381 | `9653235252e39e9c56eb5a8f83bba919fb59c7bd570fc89f146817a47aec04bd` |
| `nexus/results/cami_experiences_2026-10-17T18-22-31Z.json` | Dataset | 128,440 | `281dfc502de52b5932706b051194ce65b139680561caa2c32f76d7d2b941fc12` |
| `nexus/results/cami_experiences_2026-10-17T22-20-19Z.json` | Dataset | 116,136 | `457212ba7090057eb1f6267a8895344e03a15bb4bb7a0cf2f6c270990557513f` |
| `nexus/results/cami_experiences_2026-10-18T05-09-17Z.json` | Dataset | 114,307 | `954ac9a60b52f43028f8c1bcaff82fd57c3140a572e8fde53158d726e0d8e890` |
| `hrm-reference-tpu-version-main.zip` | Nested archive | 16,655 | `b836055cb979cbc23a5d601125cd594c7c7a1ef9249aafe59e2f84d656b7b054` |

## Missing inputs (per directive section 0; do not fabricate)

- Full original HRMIT gated-generator implementation — **supplied 2026-12-03** as the v1 snapshot and imported code-only (see HRMIT v1 import above); its trained weights exist only in the operator's local snapshot (excluded from Git, hash-recorded).
- Exact historical training JSONL and historical evaluators/ledger files beyond
  the two scripts and the training record.
- Complete HRM mesh/neural implementation if distinct from the telemetry app.
- Original FieldKit Guard/pack/index source and authorized content packs.
- Any separate OscillatorySynapseTheory implementation.

## GitLab workspace (verified 2026-12-03 via signed-in browser)

- Group: `axiom-zeta-innovations-team-apex` (private, Group ID 149429607).
- Project: `hrmit-equalibra` (private, Project ID 89847994), default branch
  `main`, created 2026-12-03 by the operator; initial content is GitLab's
  template README.md and .gitlab-ci.yml (3 commits).
- A second group project, `HRMIT`, also exists (created 2026-12-03).
- Signed-in account: Anthony Castro (@anthony.castro3).
- This local repository is the Gate 0/Gate 1 working copy; it will be reconciled
  with the GitLab project once a push route (personal access token) is provided.
