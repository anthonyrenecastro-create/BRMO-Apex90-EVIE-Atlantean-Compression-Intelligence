# Quadra Matrix SPI — Atlantean Edition

**Axiom Zeta Innovations | v2.0.0-alpha | spi-atlantean-0.2.0**

CPU-first PyTorch reference implementation integrating the original Quadra Matrix Symbolic Predictive Interpreter with *The Atlantean Algorithm: Field-modulated spiking neural computation*, revised December 3, 2026. Research code, not a validated LLM, consciousness model, production moderation system or physical simulation of a brain.

## What's included

| File | Purpose |
|---|---|
| `quadra_spi.py` | Complete neural core, PDE solver, LIF, explicit state, deterministic text encoding, optional legacy SPI branches, HRMIT-style adapter |
| `app.py` | Repaired Flask routes with separate user/admin bearer tokens, request validation, local-only listener |
| `social_gov.py` | Mock-by-default governance queue with explicit human approval and optional HTTPS provider |
| `demo.py` | Offline text inference demonstration |
| `benchmark_retention.py` | Paired multi-seed cue-retention experiment across six variants |
| `tests/` | Numerical, neural, state isolation, governance and HTTP tests |
| `demo_output.json` | Actual default CPU demo output |
| `retention_results.json` | Actual five-seed exploratory retention results |
| `requirements.txt` | Dependencies for full installation |

## Install (Windows PowerShell)

Use Python 3.11 or 3.12 with an appropriate PyTorch wheel for your platform.

```powershell
cd quadra_matrix_atlantean
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python demo.py
python -m pytest -q
```

If you need only the CPU core without HTTP dependencies, install PyTorch using its CPU wheel distribution and run `python demo.py`. All neural inference is local; installation may require internet access to download packages. The code has no remote AI inference dependencies. Core testing was done using PyTorch 2.10.0+cpu. Python 3.10+ syntax is used; compatibility beyond the tested environment is not verified.

## API (optional)

Create separate strong tokens for normal requests and administrative actions. Set them in your local environment rather than committing secrets. For example in PowerShell, using randomly generated tokens:

```powershell
$env:API_TOKEN = (python -c "import secrets; print(secrets.token_urlsafe(32))")
$env:ADMIN_TOKEN = (python -c "import secrets; print(secrets.token_urlsafe(32))")
python app.py
```

The development server binds `127.0.0.1:8080` by default (`PORT` overrides the port). In a separate terminal use the same user token value (do not paste it into a public chat or repo). `CORS_ORIGINS` is empty by default; set explicit comma-separated origins only if needed. Health reports initialization status, not benchmark validity.

```powershell
$headers = @{Authorization = "Bearer $env:API_TOKEN"}
$body = @{text="Field dynamics modulate temporal neural computation."; mode="coupled"} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8080/api/analyze -Method Post -Headers $headers -ContentType application/json -Body $body
```

| Endpoint | Method | Authorization / body |
|---|---|---|
| `/health` | GET | Public, local service status |
| `/api/process` | POST | User; `{"input":[128 numbers],"mode":"coupled"}` or sequence of 128-vectors; max 10,000 numeric values |
| `/api/analyze` | POST | User; `{"text":"...","mode":"coupled"}`; max 10,000 chars and 256 tokens |
| `/api/governance/rules` | GET, POST | Admin; POST `{"rules":[{"action":"block","contains":"literal"}]}` |
| `/api/governance/post` | POST | User; `{"text":"..."}` queues for review |
| `/api/governance/review` | GET | Admin; list pending and uncertain publications |
| `/api/governance/moderate` | POST | Admin; `{"id":"...","action":"approve"}` or `reject`, optional reason |

The old input endpoint did not define a usable shape; the new endpoint requires exactly 128 components per step by default. The former random text vector is replaced with deterministic signed BLAKE2b token/character n-gram hashing, normalized to `0.5 * sqrt(input_dim)`. This is a feature encoder, not a tokenizer or embedding trained for linguistic meaning. The API returns a 64-dimensional experimental representation and diagnostics, not generated prose. Inputs with invalid shape, nonfinite values, or invalid resource states are rejected. `API_TOKEN` and `ADMIN_TOKEN` must be configured or the corresponding endpoints fail closed.

Governance is separate from neural inference. The missing original `social_gov` implementation was not provided, so this package supplies a replacement with a literal-block rule schema, in-memory queue, and explicit administrator approval. It ignores client-provided model scores. Default mock mode cannot publish externally. `SOCIAL_PROVIDER=rest` additionally requires `SOCIAL_BASE_URL` (HTTPS) and `SOCIAL_TOKEN`; its assumed `POST <base>/posts` contract must be adapted and independently validated against the provider. No external publication was attempted. The queue and rules reset on restart, are not shared across workers, and are not production-ready. The development Flask server is for local testing only. Persistent moderation/audit storage, TLS termination, rate limiting, operator identity, and provider-specific handling are required before external deployment.

## Architecture

```
Text -> deterministic local feature encoder
or numerical vector / sequence
                   |
             PatternModule (residual)
                   |
     Optional activation-memory / syntropy /
     feedback / oscillation branches (off by default)
                   |
        Atlantean field-modulated LIF layer
        +-----------------------------------+
        | prior Phi -> phi1 PDE -> threshold|
        | prior Phi -> rho PDE -> gain      |
        | input + recurrent spike drive     |
        | membrane retention -> spike/reset |
        | spikes -> EMA Phi                 |
        +-----------------------------------+
                   |
         bounded 64-dimensional readout
                   |
       local API or HRMIT-style adapter
```

Default grid: 16 x 16 (256 neurons); input: 128; original pattern hidden width: 256; readout: 64. The total parameter count is 361,920, including disabled optional branches; this is **not** the active parameter count. Each sequence starts with an independent state. Streaming code can explicitly pass the previous `SPIState`; no mutable hidden state, persistent neural weight updates or cross-request memory is used. All inference is CPU-first. Explicit model state can be detached at unroll boundaries for training.

### Equation mapping

- Eq. 1, 2, 5: signed excitability field with cubic saturation and negative bi-Laplacian. Discrete periodic five-point stencil; Fourier semi-implicit solve. The default linear continuum parameters have `r < 0` and `r + gamma1^2/(4*kappa1) > 0`; grid/time refinement still needs broad validation.
- Eq. 3, 4, 6: positive resource density. Shared centered-diffusion / upwind-drift face fluxes, CFL-based subdivision, retry on invalid density, exact logarithmic reaction. Reaction is disabled by default. Invalid/nonfinite steps are rejected without mutating input state; no density floors or hidden projections.
- Eq. 7, 8: bounded threshold and resource gain mappings, respectively.
- Eq. 9: per-step integrated input/recurrent current, membrane retention, hard spikes and reset. The forward pass is binary; backward uses a fast-sigmoid surrogate.
- Eq. 10: spatial activity EMA, with previous potential used in the next field step. Readout follows the specified concatenation of spike, voltage, excitability and relative resource density.
- Eq. 11–13: `HRMITFieldAdapter` is an independent PyTorch reference using new gates and projections; zero couplings bypass SPI. The original HRMIT/JAX source and weights were not supplied. This is not a verified integration into that original recurrence.

The optional `NeuroplasticityManager` is activation EMA, not synaptic learning. The original `SpikingFieldUpdateNN` was replaced by `AtlanteanFieldSNN` with real temporal state; the other legacy module names are retained with documented computational (not physical) meanings. Optional SPI branches must remain disabled or matched across ablations. No STDP or resource-dependent weight update is enabled.

### Ablation modes

| Mode | Field execution |
|---|---|
| `coupled` | Excitability + resource dynamics, spike feedback |
| `lif` | True field-free LIF compute control; constant field channels in matched readout |
| `static` | Fixed initial random excitability and normalized positive random resource |
| `excitability` | Excitability only; resource fixed at rho0 |
| `resource` | Resource only; excitability fixed at zero |
| `feedback_off` | Both fields evolve; no activity potential feedback |

## Python integration example

```python
import torch
from quadra_spi import SymbolicConfig, create_model, HRMITFieldAdapter

cfg = SymbolicConfig()
model = create_model(cfg)
with torch.no_grad():
    result = model.analyze("Local field-modulated intelligence")
    print(result["diagnostics"])
    x = torch.randn(1, 8, cfg.input_dim)
    z, state = model(x, mode="coupled")
    z_next, state = model(x, state, mode="coupled")
    adapter = HRMITFieldAdapter(model, cognitive_dim=128, vocab_size=256)
    hs = adapter.initial_state(batch=1)
    logits, hs = adapter.step(torch.tensor([65]), hs, lam=0.1, mu=0.1)
```

The adapter outputs untrained logits, not coherent language. An EVIE or original HRMIT integration requires a compatible learned embedding, original recurrent weights where applicable, and a trained downstream objective. Do not substitute hash features for EVIE's learned token representations when connecting an existing LLM.

### Training hook

The neural core supports BPTT through fields and a fast-sigmoid surrogate derivative. Use short unrolls, a task-specific head and loss, finite-gradient checks, and clipping. This example demonstrates optimization mechanics only; the target is deliberately synthetic.

```python
import torch
from quadra_spi import create_model
model = create_model().train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x = torch.randn(2, 8, model.config.input_dim)
target = torch.zeros(2, 8, model.config.output_dim)
opt.zero_grad(set_to_none=True)
z, state = model(x, mode="coupled")
loss = (z - target).square().mean()
if not torch.isfinite(loss):
    raise FloatingPointError("invalid loss")
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
opt.step()
# For a new bounded unroll of the same sequence, explicitly detach state.
state = state.detach()
torch.save(model.state_dict(), "spi_weights.pt")
```

Load trusted local weights with `python demo.py --checkpoint spi_weights.pt`, or set `SPI_CHECKPOINT` before starting Flask. The architecture/config must match; no optimizer state or training provenance is included in a bare state dictionary. Loading weights is not proof of training quality.

## Verification and preliminary measurements

Actual local run: **24 tests passed, 1 test module skipped** (Flask and Flask-CORS were unavailable; installation also could not resolve them in this environment). All Python source files compile. API route tests are included but not executed. Core tests cover the Laplacian, Fourier mode growth and damping, spatial/time refinement, chemotactic direction, positive transport, mass conservation, reaction, bounded modulation, binary spikes, reset, deterministic text, explicit streaming, BPTT and zero-coupling reference equivalence. Governance mock tests passed. These are targeted correctness tests, not exhaustive stability proof.

Default text smoke test (7 tokens, FP32 CPU): mean firing rate 7.8683%; final density range approximately 0.9392–1.0813; final mass 256; largest per-step mass change 1.5259e-5. Untrained parameters; this is a functionality check, not a cognitive benchmark.

The supplied exploratory retention experiment used 5 seeds, 48 balanced training and 48 balanced held-out examples per seed/delay, fixed random SNN features, and a ridge probe. A cue appears once, then independent distractors. Actual paired results:

| Delay (steps) | Coupled | Field-free LIF |
|---:|---:|---:|
| 0 | 100.0% | 100.0% |
| 4 | 79.6% | 80.8% |
| 12 | 50.0% | 50.8% |
| 24 | 52.1% | 47.9% |

Chance is 50%. The coupled variant does not show a consistent advantage, and long-delay values are near chance. No statistical significance claim is made. Raw seed-level scores, sample standard deviations, paired differences and measured inference runtimes are in `retention_results.json`. Reproduce the supplied run:

```powershell
python benchmark_retention.py --seeds 5 --train 48 --test 48 --delays 0 4 12 24
```

Larger default sample sizes are 96/96. CPU timings vary by hardware. No energy measurement, production throughput, Mackey–Glass replication, full trained retention experiment, original HRMIT validation, language coherence or matched Transformer comparison has been performed. These remain necessary research gates as defined in the revised specification. No claim of indefinite memory or performance superiority is supported.

## Provenance

Based on the user-provided Quadra Matrix SPI v1.0.1 Python paste and revised *Atlantean Algorithm* specification (Axiom Zeta Innovations, December 3, 2026), especially equations 1–13 and validation gates A–E. This implementation is a new reference integration, with numerical settings and API security choices selected for a CPU-first prototype. The original document's research hypotheses are preserved as hypotheses. No license has been added because distribution terms were not specified by the owner.
