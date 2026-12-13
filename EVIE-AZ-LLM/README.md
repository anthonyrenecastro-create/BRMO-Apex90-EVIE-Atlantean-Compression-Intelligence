# EVIE / AZ-LLM Standalone v0.2.0-alpha — Atlantean Edition

**Axiom Zeta Innovations | Native language-model research engine**

This independent project extracts the byte tokenizer, original AZ-Transformer, checkpoint format, synthetic smoke trainer, and BlackBox recorder from HRMIT-Equalibra Gate 0-1. It incorporates the supplied pVRAM-T3n overlay into the actual inference path. It does not require Equalibra, a Quadra-Seer frontend, a Kubernetes cluster, GitLab, an API key for a cloud AI provider, or a pretrained external language model.

**Important:** this is a trainable base language model, not a completed chat assistant. The supplied checkpoint is a 426,752-parameter model trained on synthetic smoke data for 60 updates. Expect incomplete or incoherent text. The original 10,720,512-parameter research configuration is available to train; its trained weights are not bundled. The code does not implement the complete HRMIT-FD directive, full pVRAM v5.0 equations, or all ten T3n fields.

## 0. New: Quadra Matrix SPI / Atlantean integration

The original causal Transformer is unchanged when SPI is off. The new optional
residual branch connects the actual contextual token representation to the
previously delivered Quadra Matrix SPI v2.0.0-alpha core. Its bounded neural
readout is projected back into the Transformer hidden width before the final
normalization and tied byte-output head. This is one hybrid model, not an
external text-scoring service.

```text
bytes -> embeddings -> causal Transformer blocks -> contextual hidden state
                                                     |             |
                                                     |       SPI input projection
                                                     |       pattern module
                                                     |       field-modulated LIF
                                                     |       recurrent readout
                                                     |       output projection
                                                     +---- residual addition
                                                           final norm -> byte logits
```

The Atlantean core implements the corrected semi-implicit excitability PDE,
positive conservative resource transport, bounded gain and threshold, binary
LIF spikes/reset, activity-potential feedback, and surrogate-gradient BPTT.
State is recreated for each sequence or request. The optional original SPI
activation-memory, syntropy, feedback, and oscillatory branches can be enabled
with `--spi-aux` when training. We do not perform inference-time weight updates.

The same recurrence is executed in the full-context and incremental inference
paths. The pVRAM manager stores both KV tensors and the packed SPI recurrent
state (phi1, rho, Phi, membrane, spikes, activation memory, previous drive).
The packed tensor is losslessly encoded without pickle, hash-verified on reads,
and reset on context rollover. Capacity failure recomputes the **same loaded
architecture**; corruption fails closed. BlackBox receipts remain local and
unwitnessed. The T3n memory-policy advisor is still advisory and distinct from
the neural Atlantean fields.

### Use the bundled hybrid checkpoint

```sh
python -m azllm info --atlantean-demo
python -m azllm generate --atlantean-demo --prompt "The garden" --max-new 8 --cache disk --ram-mib 0
```

The demo has 677,888 total parameters (611,840 trainable with auxiliary branches
frozen), an 8 x 8 neuron grid, and 64-byte context. It was warm-started from the
original 426,752-parameter synthetic Transformer demo and trained for only three
updates on the tiny bundled corpus. It is an integration smoke checkpoint, not a
coherent conversational model. `--demo` still loads the unchanged original.

### Train with SPI enabled

```sh
python -m azllm train --train data/example_train.txt --validation data/example_validation.txt --output checkpoints/evie-atlantean.pt --config smoke --spi-mode coupled --spi-grid 8 --steps 100 --batch 2 --init-checkpoint checkpoints/demo-smoke.pt --confirm-data-rights
python -m azllm generate --checkpoint checkpoints/evie-atlantean.pt --prompt "The " --cache ram --max-new 16
```

`--spi-mode off` is the unchanged Transformer; `lif`, `static`, `excitability`,
`resource`, `feedback_off`, and `coupled` are experimental controls. Grid side
4-16, scale 0-1 (default 0.1), context at most 256 bytes for hybrid training.
A scale of zero bypasses the branch exactly, but its weights remain allocated.
The 8 x 8 default is an explicit CPU integration choice; use `--spi-grid 16` for
the original SPI's 256-neuron grid. `--spi-aux` enables all four optional branches;
otherwise their stored weights are frozen. The model configuration is saved and
bound to the hybrid checkpoint digest. A warm start requires a matching original
Transformer checkpoint; omit it to initialize all weights from scratch. The
original research configuration is available with `--config research`; no trained
research-sized hybrid weights are included. Use float32 on CPU; float64 is also
supported by the core, but mixed precision and accelerator runs are unverified.

### Reproduce the five-seed comparison

```sh
python -m evaluation.atlantean_trial --output results/my_trial.json
python -m pytest -q tests services/accountability/blackbox-py/tests
```

See [the integration record](docs/ATLANTEAN_INTEGRATION.md) and
[paired smoke results](results/atlantean_paired_smoke.json). On the bundled tiny
corpus, the new branch produced no demonstrated meaningful loss advantage and
cost more CPU time. The purpose is a falsifiable comparison, not a superiority
claim. The independent HRMIT-FD architecture is not substituted for this
Transformer adapter. The standalone SPI Flask/social-governance API was not
merged; the existing authenticated EVIE API remains the single service boundary.

## 1. Quick start (Windows, Linux, macOS)

Use Python 3.11 or 3.12 in a terminal at the extracted `AZ-LLM-Standalone` root. The independently tested host used Python 3.13.5 and CPU PyTorch 2.10.0. Other platforms and accelerator versions have not been exercised here. For CPU Linux/Windows installation, use a virtual environment and the PyTorch CPU wheel index. macOS users should use the normal PyTorch wheel appropriate to their platform instead of the CPU index if needed.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` (Windows PowerShell) or `source .venv/bin/activate` (Linux/macOS). Then:

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m azllm info --demo
python -m azllm generate --demo --prompt "Axiom Zeta Innovations" --max-new 16 --cache ram
```

The JSON response includes actual model-generated bytes decoded as UTF-8, model identity, token usage, memory statistics, and a locally verified BlackBox receipt. Dependencies may require an initial internet download. The installed engine runs locally without network calls. Use `--threads 2` before a subcommand to set CPU thread count. The demo weights are explicitly selected using `--demo`; otherwise supply a checkpoint.

## 2. pVRAM is integrated, not just copied

```sh
python -m azllm generate --demo --prompt "Memory is" --cache baseline --max-new 12
python -m azllm generate --demo --prompt "Memory is" --cache ram --field-advisory --max-new 12
python -m azllm generate --demo --prompt "Memory is" --cache disk --ram-mib 0 --max-new 12
python -m azllm generate --demo --prompt "Memory is" --cache ram --ram-mib 0 --disk-mib 16 --max-new 12
```

`baseline` (default) calls full-context inference with the loaded architecture. With the original checkpoint it is the original Transformer; with the hybrid checkpoint it includes SPI. `ram`, `disk`, and `gpu` use the real incremental KV adapter and, when active, cache SPI state as well. `gpu` requires an appropriate CUDA installation, a CUDA model device, and a nonzero GPU cache budget, e.g. `--device cuda:0 --cache gpu --gpu-mib 64`. **CUDA is untested here.** GPU-tier overflow tries RAM, then compressed filesystem storage. RAM overflow tries disk. If all configured tiers are exhausted, decoding falls back to full-context recomputation of the same loaded model. Integrity errors fail rather than silently substituting data. The memory manager also includes exact, hash-verified algorithmic reconstruction via trusted local callbacks, tested independently; KV generation does not currently place entries in that tier.

The optional two-field T3n controller evaluates the memory-object graph during decoding. It is strictly advisory; no live eviction ranking is automatically applied. This is intentional because the original overlay's active field policy underperformed LRU in its synthetic replay. No external axioms, autonomous code execution, or unverified policy changes are used.

Each generation owns its own ephemeral cache directory and deletes it on normal completion. Cache budgets count serialized payloads, **not** all process RAM/VRAM, temporary buffers, model weights, or CUDA allocator overhead. Disk means the selected filesystem; actual NVMe hardware is not required or verified. Disk cache contents are not encrypted. Do not use sensitive input on an untrusted machine; a crash can leave scratch files. This is not a production secure memory allocator.

## 3. Train your own independent model

The example corpora are small original demonstration text created for this package, not a language-quality benchmark. Use your own appropriately licensed UTF-8 training and separately prepared validation corpora for research.

```sh
python -m azllm train --train data/example_train.txt --validation data/example_validation.txt --output checkpoints/my-model.pt --config smoke --steps 100 --batch 4 --confirm-data-rights
python -m azllm generate --checkpoint checkpoints/my-model.pt --prompt "The " --cache ram --max-new 32
```

Choose `--config research` for the original six-layer, width-384, context-256, 10,720,512-parameter model. Begin with small explicit step counts. CUDA training is opt-in and unverified; use `--device cuda:0` only if supported. The trainer uses AdamW, gradient clipping, fixed seed and token-level loss, appends EOS to each corpus file, records dataset hashes, and evaluates a deterministic sample of held-out windows. It checks for identical files, not semantic or near-duplicate contamination; prepare independent splits yourself. It saves an integrity-checked weights checkpoint, not optimizer-state resume. Training does not use pVRAM, because the lossless inference adapter detaches tensors and would break backpropagation. No cloud jobs are triggered.

For historical reproduction:

```sh
python -m training.train_smoke --steps 60 --seed 1234
```

The bundle includes newly reproduced smoke weights, not the original withheld checkpoint. Only load trusted local checkpoint files. Loading uses PyTorch `weights_only=True`, validates the architecture and model-content digest, and places the verified model on the requested device. A self-contained digest detects accidental inconsistency, not a malicious party who can replace both weights and digest. Verify the archive manifest independently if authenticity matters.

## 4. Local inference API

In PowerShell, set a long private token with `$env:AZLLM_API_TOKEN = 'replace-with-a-long-random-secret'`; in Bash, use `export AZLLM_API_TOKEN='replace-with-a-long-random-secret'`. Generate a suitable random token locally, e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep it out of source control.

```sh
python -m azllm serve --demo --cache ram --port 8001
# Or serve the experimental hybrid:
python -m azllm serve --atlantean-demo --cache ram --port 8001
```

The service binds only to `127.0.0.1`, requires a bearer token, serializes completion requests, and has no external provider or remote tool execution. Every endpoint requires authorization:

- `GET /api/v1/health`
- `GET /api/v1/models`
- `POST /api/v1/inference/completions`

Example JSON body (non-streaming). Omit `model` to use the loaded checkpoint, or specify `az-transformer-atlantean` for the hybrid. A mismatched explicit model ID is rejected:

```json
{"input":"The garden","model":"az-transformer","max_tokens":12,"temperature":0.0,"cache":"disk","field_advisory":true}
```

Example Bash client:

```sh
curl -s http://127.0.0.1:8001/api/v1/inference/completions -H "Authorization: Bearer $AZLLM_API_TOKEN" -H 'Content-Type: application/json' -d '{"input":"The garden","max_tokens":12,"cache":"disk"}'
```

This deliberately small API is not OpenAI-compatible, does not stream, and is not a multi-tenant production service. Quadra-Seer can be connected later through a client adapter. No orchestrator, vault, or memory endpoint is falsely advertised.

## 5. Historical v0.1.0 verification and results

```sh
python -m pytest -q tests services/accountability/blackbox-py/tests
python -m evaluation.standalone_benchmark
python -m evaluation.pvram_replay
```

See `results/` for actual recorded runs. The smoke training ledger was verified with its public key; only the public verification material and non-private metadata are included. The standalone runtime creates a new per-operation local Ed25519 key and ledger under `.runtime/audit/`. It stores only operational metadata, never raw prompts, model outputs or tensor contents. Before releasing a successful completion it checks for memory-audit errors and verifies the ledger. Local signer and local checkpoint files do not constitute independent witnessing or proof of model correctness. Keep the runtime directory private; use a stronger independent key/witness boundary for production. Runtime private keys and experimental corpora/checkpoints are not committed to Git.

The benchmark demonstrates identical greedy token sequences for the tested prompt across baseline, RAM, disk, T3n advisory and forced RAM-to-disk spill paths. The reference KV implementation is much slower than recomputation on this small CPU model due to serialization and signed recording overhead. Its purpose is correctness and resource-management experimentation, not a measured speed or total-memory improvement.

## 6. Layout and development scope

```
azllm/                         Standalone CLI, trainer, API, runtime audit
models/transformer/            Extracted original AZ-Transformer
tokenizer/                    Original byte tokenizer
research/pvram/                 Integrated pVRAM tiering, KV adapter, T3n advisor
services/accountability/       Original BlackBox Python implementation
evaluation/                    Repeatable CPU benchmarks
tests/                         Original model/overlay tests and new integration tests
checkpoints/demo-smoke.pt       Freshly trained synthetic smoke model
results/                       Actual test and benchmark records
docs/reference/                HRMIT-FD directive and Atlantean specification
```

The HRMIT-FD master directive remains a research reference; its full recurrent HRMIT architecture is not integrated. The revised Atlantean field equations now run in the SPI branch. Other HRMIT recurrent/HRM engines, Triunity, MCAL, Sovereign Vault, FieldKit, Quadra-Seer, and full S-Vault deployment are not bundled as live dependencies. The original Equalibra remains a separate research/integration platform. The standalone model can serve as its scientific control or as a separate local product base.

See `docs/INTEGRATION_AND_LIMITS.md` for implementation boundaries, source changes and the next development priorities. `docs/upstream/` contains historical source notes, not current product claims. Existing licensing restrictions remain in force; no new license or redistribution permission is inferred.
