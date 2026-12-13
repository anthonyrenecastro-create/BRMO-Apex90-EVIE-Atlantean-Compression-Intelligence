# Decisions — AZ-LLM / HRMIT-FD

## 2026-12-03 — Gate 0

- **D1. Build home.** The build lives in the operator's private GitLab project
  `axiom-zeta-innovations-team-apex/hrmit-equalibra` (Project ID 89847994).
  Work proceeds in a local working copy on branch `gate-0-1-foundation` until a
  push route (personal access token) is provided; no history is rewritten to
  fake a GitLab state that does not exist yet.
- **D2. Upstream snapshots are immutable.** Imported sources keep their files,
  names, and licenses. Repairs happen in separate commits and are documented
  here, per directive section 0.
- **D3. Standalone duplicate uploads not imported.** The separately uploaded
  MCAL zip, BlackBox zip, and the two `.crdownload` files are byte-identical to
  bundle copies (hash-verified) and are recorded in SOURCE_PROVENANCE.md
  instead of being imported twice.
- **D4. Quadra-Seer stays a separate codebase.** Its repo snapshot is held as a
  reference for API integration (directive section 7); its code is not merged
  into this repository.
- **D5. Atlantean Algorithm (revised, 2026-12-03) is the HRMIT-FD spec of
  record** for Phase C, alongside directive section 4. Its corrected equations
  agree with the directive's formulations.
- **D6. Nothing is claimed beyond evidence.** Historical HRMIT values from the
  training record are reported history. The Transformer is the scientific
  control; HRMIT/HRMIT-FD must earn promotion through the directive's gates.
- **D7. FieldKit deferred (operator directive, 2026-12-03).** FieldKit is not
  essential to the initial build; its Android implementation adds an
  unnecessary platform dependency at this stage. Accountability rests on
  BlackBox. In place of FieldKit integration, a lightweight server-side policy
  and verification gateway will be implemented under `services/policy/`
  (default-deny, allowlisted, decisions recorded to BlackBox). The FieldKit
  reference PDFs remain documentation only; the upstream `fieldkit_bridge`
  module stays unmodified in the BlackBox snapshot, unused.
- **D8. HRMIT v1 full source received (2026-12-03).** The operator supplied the
  complete `hrmit-intelligence-version-1.0` repository snapshot (343 files,
  incl. `hrm/generation/`, `hrm/learning/train_prompt_conditioned.py`,
  `hrm/data/build_prompt_completion.py`, `hrm/eval/prompt_conditioning_eval.py`).
  It is held as a reference snapshot at workspace `sources/hrmit-v1/` pending a
  Gate 0 inventory addendum (exact revision/license/manifest resolution per
  directive section 0) before any import into this repository.

## 2026-12-03 — Gate 1

- **D9. Gate 1 delivered: AZ-Transformer control.** Byte-level (257)
  decoder-only Transformer in `models/transformer/` (RMSNorm pre-norm,
  RoPE, tied head, no biases), byte reference tokenizer in `tokenizer/`,
  synthetic-only training smoke in `training/`, tests in `tests/`
  (14 passed). Research configuration is exactly **10,720,512**
  parameters (formula and instantiated count agree); it was counted,
  not trained — training it is Gate 2. Full record:
  `docs/gate1-results.md` (implementation commit `f6d1b4c`).
- **D10. Masks are defined on labels.** The objective is the directive's
  label-mask form; padding is right-padding with id 0 plus explicit
  attention/label masks — there is no PAD id in the byte vocabulary and
  EOS (256) is never padding.
- **D11. BlackBox from the first run, dev-grade only for now.** The
  original BlackBox suite passes (24 passed, 1 skipped — the FieldKit
  bridge test self-skips; D7). The Gate 1 smoke run's ledger (4 entries)
  verifies PASS via the package's independent verifier, in-process and
  via its CLI. Gate 1 used a dev `FileSigner` and a local `FileSink`;
  no independent witness or HSM yet (directive section 6 production
  requirements remain open).
- **D12. RESOLVED (operator, 2026-12-03): HRMIT v1 carries NO license.** The v1 code is unlicensed / all rights reserved; no license file is added to it and it is not covered by any AGPL framing in this project. As the operator's own code it may be imported into this private repository with that status recorded in provenance. (Earlier heading: HRMIT v1 inventoried; import blocked on licensing.) The
  full gated generator exists in the v1 snapshot
  (`hrm/generation/hrm_text.py`, `HRMCognitionText`), along with the
  dataset builder, conditioning evaluator, and real `.npz` weights in
  `nexus/results/weights/` (the top-level `checkpoints/*.json` files
  are placeholder records, not weights). Legacy imports are
  byte-identical to snapshot files (no version conflict). But the v1
  code carries **no license file of its own** in the snapshot (only the
  vendored HRM reference subproject is licensed, PolyForm
  Noncommercial 1.0.0), so per directive section 0 nothing is imported
  until the operator resolves its license/revision. Full inventory:
  `docs/hrmit-v1-inventory.md`.
- **D13. Quadra-Seer Sovereign is the primary AZ-LLM frontend (operator
  directive, 2026-12-03).** The adapted interface lives in `frontend/`,
  preserving Quadra-Seer's design system and local-first philosophy. All model
  access flows through a single client (`frontend/services/azllm.ts`) to the
  versioned native API in `docs/api-contract-v1.md`; external model endpoints
  (Ollama dispatch, the browser-direct Gemini TTS path) are removed from the
  frontend, with no silent fallbacks — unimplemented endpoints fail closed
  with typed unavailable states. Experimental surfaces are feature-flagged:
  the HRMIT/Atlantean research dashboard defaults OFF until Gate 4; Gate 3
  panels (MCAL memory, Triunity orchestration, BlackBox verification, Vault)
  render explicit not-yet-implemented states. Frontend and backend evolve
  independently; the API contract is the only seam. Build verified in the
  staging area (vite build passes; 12/12 unit tests pass; 6 TypeScript errors
  are pre-existing in the original snapshot and were left untouched).
- **D14. Native inference service built; the pre-push caveat is closed
  (Gate 1.5, 2026-12-03).** The caveat after D13 was that the frontend
  had no real backend — Gate 1 shipped the model as a library + CLI.
  `inference/` now serves the contract's Gate 1 surface over HTTP
  (FastAPI + uvicorn, loopback 127.0.0.1 only, port 8001 /
  `AZLLM_PORT`): health, model list/select, completions, and true
  per-token SSE streaming, all from the native AZ-Transformer. The
  policy gateway (D7) is implemented in `services/policy/` —
  default-deny, allowlist = inference + selection of `available`
  models, every decision recorded to BlackBox. The registry is honest:
  `az-transformer-cpu-smoke` is `available` (the Gate 1 smoke
  checkpoint); `az-transformer-research` is listed `disabled` — no
  checkpoint exists, and there is deliberately no code path that
  serves an untrained model. Every inference request leaves a BlackBox
  receipt (model id, prompt SHA-256 — never raw prompt text, token
  counts, latency); the service ledger verifies PASS with the
  package's independent verifier. Dev `FileSigner`, local sink, no
  independent witness (D11 still applies). All Gate 3/4 contract
  surfaces are routed as fail-closed 501 `not_implemented` stubs — no
  fake data. Full record: `docs/gate1-5-service-results.md`.
- **D15. HRMIT v1 imported, code only (operator directive, 2026-12-03).**
  The full v1 snapshot (upstream commit `cce449f3`) is imported to
  `research/hrmit/v1/` with its internal structure preserved: 322 files /
  1,791,721 bytes of code, tests, docs, notebooks, and small metadata
  records. Excluded per the standing no-weights/no-datasets-in-Git rule:
  21 files / 37,225,626 bytes — all 12 `.npz` weight files, the
  `nexus/corpus/` training corpora (3 `.jsonl` + `wikitext-2.txt`), the 4
  `cami_experiences_*.json` experience corpora, and the nested
  `hrm-reference-tpu-version-main.zip` (its extracted directory is kept).
  Every excluded file is recorded by path, size, and SHA-256 in
  `docs/SOURCE_PROVENANCE.md`; the files themselves remain in the
  operator's local snapshot. License status per D12: the v1 code is
  **unlicensed / all rights reserved** — no license file is added; the
  vendored PolyForm Noncommercial LICENSE inside
  `hrm-reference-tpu-version-main/` stays in place and covers only that
  subproject.
