# Historical v0.1.0 integration decision record

This is the original standalone decision record, retained for provenance. The v0.2.0 Atlantean extension is documented in [ATLANTEAN_INTEGRATION.md](ATLANTEAN_INTEGRATION.md).


## Extract, do not replace

User requested a standalone AZ-LLM extracted from HRMIT-Equalibra with the supplied pVRAM overlay integrated. The current request specifies the Transformer engine, not a complete new implementation of the much larger attached HRMIT-FD directive. The original model architecture, config, tokenizer, synthetic corpus, and upstream BlackBox implementation are retained. Source hashes identify copied and changed files. No original archive was modified. The standalone code retains the original import namespaces to avoid a risky rewrite.

## Concrete changes

1. Added a local wrapper that routes generation through either full-context recomputation or `CachedInference` and `TieredMemory` from the overlay. The latter actually serializes, stores, retrieves and verifies per-layer key/value tensors. Added GPU-to-RAM-to-disk fallback and explicit capacity fallback to full-context inference. Preserved `FieldAdvisor` as advisory only.
2. Added a corpus trainer, command line interface, and a single-model bearer-token-protected loopback HTTP API. The API is non-streaming; old hardcoded checkpoint registry and unrelated planned endpoints were intentionally omitted. The model architecture itself was not rewritten.
3. Reused the original BlackBox package with per-operation local signed records, checked audit failures and completion verification. Raw private prompt/output content is not logged. No independent witness or encrypted vault is provided.
4. Hardened checkpoint loading with restricted deserialization and model digest checks; added device handling to the original generator. The existing smoke trainer now explicitly labels its outputs as synthetic-only. Existing optimizer and model configuration are preserved.
5. Bundled a freshly regenerated CPU smoke checkpoint, public verification evidence, tests, and bounded example corpora. Original HRMIT weights and datasets were excluded from the upstream source archive and are not fabricated. Neither the research-sized model nor the original HRMIT-FD has usable pretrained weights in this package.

## Next priorities

- Train the conventional control on a properly licensed and independently partitioned real corpus; evaluate held-out loss, coherence, semantic relevance and repetition.
- Optimize cache storage to avoid repeated host serialization, synchronous disk writes and full-cache rewrites. Implement true block paging, bounded pinned buffers, async transfers, prefetch, low-overhead event batching and real hardware accounting. Compare with mainstream cache engines; do not infer savings from logical payload bytes alone.
- Test GPU placement and numerical parity on available hardware. The current GPU tier is a reference byte buffer, not a replacement for CUDA allocator or VRAM hardware.
- Add encrypted scratch/storage, process isolation, robust crash recovery and independently witnessed audit checkpoints before multi-user or sensitive deployment.
- If desired, build HRMIT-FD separately using the attached directive. Keep the standalone Transformer independent and use its outputs as a scientific control. Original pVRAM v5.0 source and the full original HRMIT research assets are required for faithful implementation of the original mechanisms. The overlay is a reference implementation, not the complete 48-equation pVRAM framework.

## Explicit non-claims

No demonstrated coherent native assistant, 27x holographic compression, 99.9% efficiency, quantum computing, autonomous self-improvement, total GPU memory savings, production-grade encryption, or all ten T3n fields. No remote deployment, no GitLab push, no GPU/TPU spending. CPU runs only. Source-derived historical records are distinct from this package's measured results.
