# Gate 1.5 Results — Native Inference Service

Date: 2026-12-03 (America/Chicago). Branch: `gate-0-1-foundation`.
Purpose: close the pre-push caveat recorded after D13 — the Quadra-Seer
frontend had a contract and a client but no real backend. Gate 1 shipped
the model as a library + CLI; this gate adds the HTTP service.

## What was built

- `inference/server.py` — FastAPI + uvicorn app, binds **127.0.0.1
  only**, port from `AZLLM_PORT` (default 8001). Run:
  `python -m inference.server`.
- `inference/service.py` — framework-independent core: health, model
  list/select, completions, streaming completions (stepwise decoding —
  real per-token SSE events, not chunked replay).
- `inference/registry.py` — model registry. `az-transformer-cpu-smoke`
  (426,752 params, context 64) is `available`, loaded lazily from
  `checkpoints/smoke/smoke-1234-1796348967/model.pt`.
  `az-transformer-research` (10,720,512 params, context 256) is listed
  `disabled`: no checkpoint exists, and no code path serves it.
- `inference/receipts.py` — BlackBox recording via the upstream package
  (read-only import, same pattern as `training/train_smoke.py`):
  service-start event, one receipt per inference request, one event per
  policy decision. Ledger at `checkpoints/service-ledger/` (gitignored).
- `services/policy/gateway.py` — default-deny policy gateway (D7).
  Allowlist: `inference.completion`, `inference.completion.stream`,
  `models.select` — the latter two only for models with status
  `available`. Denials are `403 {"error": {"code": "policy_denied"}}`.
- Gate 3/4 contract surfaces (memory, orchestration, verification,
  vault, research — 15 routes) are explicit fail-closed stubs:
  `501 {"error": {"code": "not_implemented", ...}}`, no data keys.

Framework: **FastAPI 0.165.1 + uvicorn 0.55.0** — the install into
`.venv` succeeded (`pip install fastapi uvicorn httpx`), so the stdlib
fallback was not needed. Pinned in `requirements.txt` (with
httpx 0.29.0 for the test client).

## Endpoint status

| Endpoint | Status |
| --- | --- |
| `GET /api/v1/health` | LIVE (local) |
| `GET /api/v1/models` | LIVE (local) |
| `POST /api/v1/models/select` | LIVE (local), policy-gated |
| `POST /api/v1/inference/completions` | LIVE (local) |
| `POST /api/v1/inference/completions/stream` | LIVE (local), SSE |
| Memory / orchestration / verification / vault (Gate 3) | PLANNED — 501 stub |
| Research dashboard (Gate 4) | PLANNED — 501 stub |

## Tests

Repo suite (`.venv/bin/python -m pytest tests/ -q`):

```
35 passed, 1 warning in 16.16s
```

14 pre-existing Gate 1 tests + 21 new in `tests/test_inference_service.py`
(health; registry honesty; greedy and seeded-sampling determinism;
streaming shape incl. terminal done event; unknown model → 404
`model_not_found`; policy deny on selecting and on inferring with the
disabled model → 403 `policy_denied`; 12 parametrized fail-closed stub
checks). One assertion was corrected during development: an early test
assumed decoded output byte-length equals token count, but the smoke
model emits invalid UTF-8 which decodes with replacement characters —
the test now asserts token-count bounds. The service was not at fault.

BlackBox original suite (run in its own directory):

```
24 passed, 1 skipped in 0.48s
```

(unchanged from Gate 1; the skip is the FieldKit bridge self-skip, D7.)

## End-to-end evidence (real server, curl)

Server: `AZLLM_PORT=8001 .venv/bin/python -m inference.server`
(uvicorn on http://127.0.0.1:8001).

`GET /api/v1/health`:

```json
{"status":"ok","version":"v1","active_model":"az-transformer-cpu-smoke"}
```

`GET /api/v1/models`:

```json
{"models":[{"id":"az-transformer-cpu-smoke","family":"az-transformer","parameters":426752,"context":64,"kind":"native","status":"available","active":true},{"id":"az-transformer-research","family":"az-transformer","parameters":10720512,"context":256,"kind":"native","status":"disabled","active":false}],"active_model":"az-transformer-cpu-smoke"}
```

`POST /api/v1/inference/completions` with
`{"input":"hello az","temperature":0,"max_tokens":16,"seed":42,"session_id":"e2e"}`:

```json
{"id":"cmp-67aea746e205","model":"az-transformer-cpu-smoke","response":"�������������net","session_id":"e2e","finish_reason":"length","usage":{"prompt_tokens":8,"completion_tokens":16},"receipt_id":"bb-19"}
```

A second identical call returned the identical `response` with a fresh
receipt (`bb-21`) — greedy determinism over HTTP. All fields the client
parses (`id`, `model`, `response`, `session_id`, `finish_reason`,
`usage{prompt_tokens, completion_tokens}`, `receipt_id`) are present
with the contract's names and types.

`POST /api/v1/inference/completions/stream` emitted real per-token SSE
events (`data: {"token": "s"}`, `data: {"token": " "}`, …) followed by
the terminal `{"done": true, "response", "session_id", "receipt_id"}`
event (asserted in the test suite).

Error paths over HTTP:

- select disabled model → `403 {"error":{"code":"policy_denied","message":"action 'models.select' is allowlisted only for models with status 'available' (got 'disabled')"}}`
- `GET /api/v1/research/status` → `501 {"error":{"code":"not_implemented", ...}}`
- completion with unknown model → `404 {"error":{"code":"model_not_found", ...}}`

BlackBox service ledger after the test + e2e runs, checked with the
package's independent verifier (public key only):

```
result:            PASS
entries:           24
vault rows:        24
kinds:             {'note': 24}
```

Events recorded: 3 `service_start`, 8 `inference`, 13 `policy_decision`.
A grep of both the ledger and its vault copy confirms **no raw prompt
text is stored** — receipts carry the prompt's SHA-256 only.

Frontend build re-check (`frontend/`: `npm install && npm run build`):
**passes** — `✓ built in 1.95s`.

## Honest limitations

- **Output quality is degenerate.** The only servable checkpoint is the
  Gate 1 smoke model (426K params, overfit on a tiny synthetic corpus);
  its completions are mostly replacement characters and fragments, as
  the sample above shows. Serving works end to end; language quality
  is a Gate 2 training matter. Nothing here is a capability claim.
- **Dev signer, no witness.** Receipts are signed with a locally
  persisted dev `FileSigner` and checkpointed to a local `FileSink`.
  Per D11 they are *locally signed*, never "witnessed"; the
  verifier's checkpoint terminology does not change that.
- **Loopback only, no auth.** The service binds 127.0.0.1 and has no
  authentication layer; it is a local research service, not a
  deployment. Do not expose it beyond loopback without a further gate.
- No KV cache (same as Gate 1); streaming decodes stepwise without one.
- The runtime ledger under `checkpoints/service-ledger/` accumulates
  across runs and is gitignored; receipt ids (`bb-<seq>`) are
  ledger-sequence numbers, unique within that ledger only.
