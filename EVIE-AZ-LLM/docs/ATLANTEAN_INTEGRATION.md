# EVIE v0.2.0-alpha integration record

## Inputs and implementation

Two actual archives were used: AZ-LLM Standalone pVRAM-T3n v0.1.0 and Quadra
Matrix SPI Atlantean v2.0.0-alpha. Their SHA-256 digests and file-level provenance
are in `SOURCE_MAP.json` (relative to this directory). Original manifests and
standalone SPI retention results are retained in `upstream/`.

The SPI core is copied verbatim to `research/atlantean/quadra_spi.py`. The causal
adapter in `research/atlantean/adapter.py` uses normalized causal hidden states,
not the original standalone text-hashing path. The readout is added to the last
Transformer block's hidden state before final RMSNorm/tied output weights.
It implements Atlantean equations 5-10 from the attached revised specification;
it does not implement the full HRMIT recurrent equations 11-13 as the EVIE
recurrence. The core retains the separate HRMIT reference adapter for experiments.

A new config stores the mode, grid, residual scale, and auxiliary flag. Off
creates no SPI parameters and preserves the legacy demo digest and weights.
Zero scale bypasses a configured branch. Each sequence uses deterministic
identical initial fields independent of batch position, and the adapter respects
nonempty right-padded sequences. BPTT is bounded by at most 256 byte steps.
No learned state or weights are updated during generation.

For cached generation, the existing lossless pVRAM byte-object manager stores
one additional tensor under the SPI state key. This includes five spatial state
arrays, activation memory and previous drive. The scalar time step is derived
from the prefix length. The cache uses the same SPI step as the full-context
model. Rebuilding on a rolling context discards both KV and field state; this
is intentionally equivalent to full-context recomputation, not indefinite memory.
A capacity error falls back to full-context inference of the same hybrid model;
corruption or missing SPI state is an integrity error. Cache state is not part of
checkpoint weights. Metadata records mode, scale, reads and writes, not field or
prompt contents. Scratch remains unencrypted and can survive abnormal process
termination; pVRAM budgets exclude transient tensors and allocator overhead.

The original FastAPI, token auth, local corpus training, tokenizer, and BlackBox
recording path remain. The standalone Quadra Flask/social governance wrapper
was not merged: it is not needed for native language generation and would add a
second service and unrelated provider capability. The existing API is loopback
only. No cloud, GitHub push, network service or external model was used.

## Decisions and limitations

- Grid defaults to 8 x 8 (64 cells), adjustable to 16 x 16 (256), to limit CPU
  training overhead. The core's original numerical constants are unchanged.
- A fixed residual coefficient of 0.1 is a research default, not calibrated.
- Pattern processing is on; the optional original four auxiliary branches are
  off by default and frozen when disabled. They can be enabled with `--spi-aux`.
  The auxiliary activation EMA is not synaptic plasticity.
- The original demo weights remain; hybrid checkpoints contain newly initialized
  SPI weights and explicitly recorded local training. The bundled hybrid demo is
  only three optimizer updates on tiny original example data after warm-start.
- The field-free LIF comparison has matched parameters with coupled SPI. The
  original Transformer is smaller; the trial does not match compute budgets.
  The same seed uses identical training window indices across modes. Held-out
  corpus windows can overlap; repeated labels are counted as in upstream trainer.
- Five-seed, three-update experiment is a smoke test, not an independent test of
  language quality, memory retention, energy, or efficiency. The observed coupled
  loss difference vs LIF is negligible relative to its computational overhead.
  No GPU/TPU, mixed precision, long-context or full research-scale test was run.
- pVRAM's logical payload counts do not establish physical RAM/VRAM savings.
  The neural fields and the advisory pVRAM T3n graph are separate experiments.
  Full pVRAM v5.0, BRMO, and the rest of HRMIT-FD are not implemented here.

## Measured CPU gates

See `../results/atlantean_test_results.txt` and
`../results/atlantean_paired_smoke.json` for the current release. All original
v0.1.0 results remain historical. Tests cover original weights, zero coupling,
causality, mask, batch independence, solver stability, gradients, storage and
context rollover, checkpoint integrity, API auth, audit and capacity fallback.
The CUDA and FieldKit tests require unavailable capabilities.

On the five-seed example trial, mean final next-byte validation loss was
3.492782 (original), 3.492042 (field-free LIF), 3.492016 (coupled). The paired
coupled-minus-LIF mean was -0.0000265, with sample SD 0.0000711. The three-update
runs took mean 0.078 s, 0.944 s, and 2.046 s respectively, including validation
and audit within the local trainer. These measurements are specific to this
small CPU setup, and do not show a meaningful benefit. The hybrid demo's greedy
8-token completion agreed across full-context, RAM, and disk paths. RAM and disk
paths each performed 16 SPI-state reads and 17 writes; all three receipts
verified locally. Scratch disk was cleaned up after inference.
