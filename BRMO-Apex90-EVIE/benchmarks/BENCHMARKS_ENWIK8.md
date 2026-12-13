# enwik8 staged benchmark — 2026-12-12

Dataset: `enwik8`, 100,000,000 bytes, downloaded from Matt Mahoney's compression benchmark site.
Verified MD5 `a1fa5ffddb56f4953e226637dabbb36a`, SHA-1 `57b8363b814821dc9d47aa4d41f58733519076b2`, SHA-256 `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`.
Zip SHA-256 `547994d9980ebed1288380d652999f38a14fe291a6247c157c3d33d4932534bc`.

Engine: Apex90 native C++ v2, bounded contexts, streaming I/O. Every Apex90 run below was decompressed and SHA-256 verified exact. Reference xz/gzip entries are size-only in this script.
Raw evidence: `evidence/enwik8-benchmark.json`. Reproduce with `python3 benchmarks/enwik8_benchmark.py --full` after placing enwik8 at `~/workspace/apex90-data/enwik8` or passing `--data`.

## Full enwik8

| Config | Archive bytes | bpb | Compress s | Decompress s | Exact |
|---|---:|---:|---:|---:|---|
| order3 | 31,758,927 | 2.5407 | 52.6 | 26.6 | yes |
| mixed | 31,233,044 | 2.4986 | 227.0 | 115.2 | yes |
| mixed+match | 28,137,797 | 2.2510 | 521.4 | 97.3 | yes |
| xz-9 reference | 24,865,244 | 1.9892 | 144.6 | — | size only |
| gzip-9 reference | 36,445,255 | 2.9156 | 10.7 | — | size only |

Mixed+match is 3,272,553 bytes (13.16%) larger than xz-9 on full enwik8. Naive linear extrapolation to enwik9 archive size is about 281 MB before compressor/weights, far from the <90 MB combined target; this statistical engine is a baseline, not a contender yet.

## Staged windows

| Stage | order3 | mixed | mixed+match | xz-9 | gzip-9 |
|---|---:|---:|---:|---:|---:|
| 1 MiB @ 0 | 345,335 | 330,581 | 304,728 | 302,764 | 370,599 |
| 1 MiB @ 25,000,000 | 356,272 | 341,315 | 317,808 | 319,784 | 384,936 |
| 1 MiB @ 50,000,000 | 357,900 | 342,403 | 319,421 | 319,520 | 389,228 |
| 1 MiB @ 75,000,000 | 353,831 | 338,385 | 315,276 | 314,428 | 379,630 |
| 10 MiB @ 0 | 3,381,223 | 3,307,852 | 2,997,341 | 2,844,472 | 3,859,585 |
| 10 MiB @ 50,000,000 | 3,386,000 | 3,312,133 | 3,000,255 | 2,863,976 | 3,846,083 |
| 50 MiB @ 0 | 16,704,236 | 16,417,013 | — | 13,344,808 | 19,115,046 |
| final 50,000,000 @ 50,000,000 | 15,898,478 | 15,623,236 | — | 12,762,904 | 18,220,403 |

## Findings

- Match prediction is the largest measured gain: full mixed 31,233,044 → mixed+match 28,137,797 bytes (−9.91%).
- Mixed contexts gain only −1.66% over order3 on full enwik8 while costing about 4.3× compress time.
- Bounded word contexts prune heavily at scale: 1,773 prune events and 13,258,908 contexts evicted on full mixed/mixed+match. Caps tuned for small samples are likely ratio-limiting under the 10 GB Hutter RAM allowance.
- Apex90 mixed+match beats xz-9 on two 1 MiB windows and essentially ties another, but loses clearly at 10 MiB and full scale. Long-range modeling/window and higher-order context quality are the gap.
- RSS field in JSON is cumulative child-process maximum including xz reference runs; do not read it as per-run Apex90 peak RSS.

## Next optimization gates

1. Raise/tune context caps under explicit RAM budgets; ablate cap sizes on 10 MiB and full enwik8.
2. Add order-4/order-5 or sparse higher-order contexts with bounded tables.
3. Port deterministic logistic mixing to native and ablate against interpolated mixing.
4. Improve match parsing: larger window, lazy/optimal parsing, better length/distance coding.
5. Corpus-gate Hieromath word/markup transform on enwik8 windows with dictionary counted.
6. Train EVIE-CE on real corpus and compare total counted size against this 28,137,797-byte enwik8 baseline.
