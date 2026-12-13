# Equalibra / pVRAM-T3n reference overlay (experimental)

Extract the archive at the root of a clean branch of `hrmit-equalibra`. Files are additive; do not replace the original model, tokenizer, training, inference API, or imported research. No original pVRAM v5.0 source was supplied: this is a new reference implementation of the practical memory mechanisms, not a port or validation of all E1-E48. Preserve the original mathematical specification separately and request the original repo when available.

## Run
From the repository root with the existing PyTorch, NumPy, pytest and cryptography dependencies installed:

```sh
python -m pytest -q tests/test_pvram_overlay.py
python -m evaluation.pvram_replay
```

`research/pvram/manager.py`: RAM and losslessly compressed disk storage, optional CUDA byte storage, explicit migration, budgeted LRU fallback, SHA-256 checks, exact deterministic regeneration through trusted registered callbacks, and a BlackBox event adapter. `fields.py`: bounded two-field graph advisory controller, separate from actual memory manager. `kv_adapter.py`: optional incremental inference against the existing Transformer, batch size one and no padding, lossless tensor serialization, context rollover rebuild. Example: `with TieredMemory(root, ram_bytes=8*1024**2, disk_bytes=32*1024**2) as mem: ...` then `cache=CachedInference(model,mem); logits=cache.logits([1,2,3])`. Use a fresh manager per session, eval mode and immutable model weights. No server routes or default model path changed.

## Evidence and limitations
CPU tests cover storage and budgets, integrity failures, deterministic reconstruction, bounded/advisory fields, telemetry privacy, independent BlackBox verification and cached logits parity. CUDA skipped (CPU-only host). Replay is a synthetic 240-read trace of 24 eight-KiB objects, six-object fast tier; actual filesystem operations but not confirmed NVMe hardware. No real model speed/energy or end-to-end language quality measurement. The field controller is worse than LRU on this first trace (152 vs 157 fast hits); do not promote. JSON reports observed timing on this machine, not portable benchmarks. No performance claim.

The storage tier is an ephemeral scratch namespace, not a durable database. The budgets count stored payload bytes, not resident process or allocated CUDA memory, temporary writes, allocator overhead or staging buffers. Disk compression is zlib (lossless), not LZ4 or holographic compression. No WAL, durable index, encryption, recovery across restarts, HNSW, quantization, prefetch, pinned-memory transfers, async execution, production allocator hooks, distributed coordination, or all ten T3n fields implemented. Recompute callbacks are trusted local code, never external proposals. CUDA byte storage is not zero-copy and has not run here. The reference KV adapter stages through host memory and rewrites growing tensors; this proves parity, not throughput improvements. Audit bridge records minimal metadata via existing BlackBox; failures counted, not fail-closed. Production approval requires hard resource budgets, real telemetry, encrypted storage, session isolation, transactional audit and rollback. No GPU spending or network calls are performed by this overlay.

See `docs/EVIE_NEXT_DIRECTIVE.md` for the next build steps. Preserve the field controller in shadow mode until it wins against simpler policies.
