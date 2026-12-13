# Apex90 statistical compression prototype v0

First executable prototype for the BRMO Apex90 engine. Pure Python 3
stdlib, deterministic, exact lossless. **Not** a competition submission and
not yet in the GitHub repo — this is the local evidence baseline the later
EVIE-CE / pVRAM / HRM work must beat.

## What's implemented

- **Range coder** — 32-bit byte range (arithmetic) coder with carry-safe
  cache shifting; symbols encoded from cumulative frequency intervals.
- **PPM-style predictors** — adaptive order-0, order-1, order-2 context
  counts with PPM-C-like escape (escape frequency = distinct symbols seen)
  and backoff to lower orders, ending in a uniform order-(-1) model.
  Counts rescale at 2^14 to stay bounded.
- **Context mixing** — interpolated distribution
  `P_k(x) = (count_k(x) + esc_k · P_{k-1}(x)) / (total_k + esc_k)`
  over orders 2←1←0←uniform, quantized to frequencies and coded directly.
- **Long-range match predictor** (optional flag) — hash chains over 4-byte
  sequences, 1 MiB window, max length 258, overlapping matches allowed.
  Match flag/length/distance are coded with adaptive binary models and
  Elias gamma codes. Matched bytes still update the PPM counts on both
  sides, keeping encoder/decoder synchronized.
- **Archive format** — 47-byte header: magic `APX9`, version, model id,
  flags, original length (uint64 BE), SHA-256 of the original, then the
  range-coded payload. Header bytes are counted in all reported sizes.
- **Malformed-archive rejection** — bad magic/version/model/flags,
  truncated header/payload, declared-length cap (default 512 MiB),
  match distance/overrun checks, and SHA-256 mismatch all raise
  `ArchiveError`. The CLI writes output atomically and only after
  verification, so a corrupt archive never produces an output file.
  `compress` also self-checks the round trip before writing.

## Usage

```sh
python3 apex90.py compress input.bin output.apx [--model order0|order1|order2|mixed] [--match|--no-match]
python3 apex90.py decompress output.apx restored.bin
python3 apex90.py verify output.apx [original.bin]
python3 apex90.py info output.apx
python3 -m unittest -v        # 17 tests
python3 benchmark.py          # regenerates evidence.json + BENCHMARKS.md
```

Default: `--model mixed --match`.

## Measured results (generated local samples only)

Full table in `BENCHMARKS.md`, raw data in `evidence.json`. Headlines
(archive bytes including the 47-byte header; bpb = bits per original byte):

| Sample | Original | order0 | order1 | order2 | mixed | mixed+match | zlib-9 ref |
|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic XML | 32,897 | 19,291 (4.69) | 12,972 (3.15) | 8,154 (1.98) | **7,888 (1.92)** | 8,165 (1.99) | 9,685 |
| repetitive text | 32,768 | 18,530 (4.52) | 6,073 (1.48) | 1,772 (0.43) | 1,813 (0.44) | **173 (0.04)** | 209 |
| random bytes | 8,192 | **8,465 (8.27)** | 9,240 (9.02) | 9,301 (9.08) | 9,151 (8.94) | 9,152 (8.94) | 8,203 |
| multilingual | 16,451 | 11,474 (5.58) | 4,544 (2.21) | 1,921 (0.93) | 1,855 (0.90) | **829 (0.40)** | 773 |
| small text | 1,000 | 614 (4.91) | 387 (3.10) | 241 (1.93) | 226 (1.81) | **152 (1.22)** | 115 |

Every configuration round-tripped with SHA-256 verified. 17/17 unit tests
pass (round trips for all models × match modes, determinism, header
fields, 10 malformed-archive cases, CLI round trip and corrupt-input
behavior).

### Ablation findings

- **Context order dominates**: order0 → order1 → order2 cuts synthetic XML
  4.69 → 3.15 → 1.98 bpb. This is the statistical floor EVIE-CE must beat.
- **Mixing helps slightly, costs a lot**: mixed beats order2 by ~3% on XML
  and multilingual, loses slightly on repetitive text, and is ~25× slower
  to compress in Python (full 256-symbol distribution per literal).
- **Match predictor is conditional**: huge win on repetitive (1,813 → 173)
  and multilingual (1,855 → 829), small win on small text, but it
  *regresses* synthetic XML (7,888 → 8,165) and random data (flag
  overhead). First version regressed XML far worse (9,561) because matched
  bytes didn't train the PPM counts and short matches were accepted;
  fixing both shrank but did not eliminate the regression. A real
  cost-model parse (compare match token bits vs literal bits) is the
  known fix — greedy thresholding is not enough.
- **Random data expands** under every config (best: order0, 8.27 bpb).
  Escape overhead in higher orders makes it worse; no stored-block
  fallback exists yet. zlib-9's stored blocks win here (8,203).
- Peak traced memory during compression stayed under ~4.3 MiB on these
  samples (match hash chains dominate).

## Limitations

- Python speed: mixed model compresses ~1.8 KB/s–7 KB/s on these samples
  under tracemalloc; order2 ~45 KB/s. Nowhere near enwik9 scale — this is
  a correctness/evidence prototype. Native implementation required before
  any large-corpus run.
- No order-3+ contexts, no word/lexical model, no structural (XML/wiki)
  transform, no dictionary, no neural predictor yet.
- Match distance coding (gamma) is more expensive than slot+mantissa
  schemes; no lazy matching or optimal parsing.
- Whole file is held in memory; no streaming.
- 47-byte header (mostly SHA-256) dominates tiny inputs by design —
  integrity evidence over size at this stage. A competition package would
  count it or drop it per official rules.
- Benchmarks are small generated samples, **not** enwik8/enwik9 and not
  comparable to historical BRMO or Hutter numbers. The synthetic XML here
  is word-salad pages, not the historical synthetic XML benchmark.

## Next steps (in evidence order)

1. Cost-model / lazy match parsing so match mode never regresses.
2. Stored-block fallback for incompressible regions.
3. Higher-order and word-level contexts; measure against this baseline.
4. EVIE-CE byte predictor behind the same range coder, ablated against
   mixed/order2 at equal total size (weights counted).
5. Native (C++) port before any enwik8/enwik9-scale benchmark.
