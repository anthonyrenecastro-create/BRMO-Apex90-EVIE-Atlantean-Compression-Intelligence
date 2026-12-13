# Apex90 native v2 — benchmark evidence

C++17 single executable (101552 bytes) on Linux-7.0.0-56-generic-x86_64-with-glibc2.39. Generated samples plus real local text/code corpora assembled from the staging tree (disjoint 64 KiB windows; file manifest and hashes in `evidence/native-v2-evidence.json`); no downloads, no enwik9. Archive sizes include the 47-byte header (magic, version, model, flags, original length, SHA-256) and 9-byte block headers; bpb is bits per original byte on the total archive. Times are best-of-repeats wall time including process startup and the compressor's streaming decode-verify pass. Peak RSS is child-process ru_maxrss. zlib-9/xz-9 (lzma preset 9) are reference controls only. Context tables are bounded (order2/order3/word caps 12288/49152/12288) with deterministic renormalization/pruning; prune counts are per compress run.

Real corpus: 325040 bytes, 63 files, SHA-256 `717eaecace7c79fc9f3bff11d6d79f05012c16b1318124fb117a3684278f64a5`.

## synthetic_xml — 32897 bytes (SHA-256 `02546edd81722b79…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 7406 | 1.801 | 19.8 | 11.1 | 11728 / 11608 | 0/1 | 0 | OK |
| mixed | 6670 | 1.622 | 46.0 | 54.6 | 11580 / 11608 | 0/1 | 0 | OK |
| mixed+match | 6621 | 1.610 | 64.9 | 23.1 | 11728 / 11584 | 0/1 | 0 | OK |
| zlib-9 (ref) | 9685 | 2.355 | 2.5 | — | 22840 / — | — | — | OK |
| xz-9 (ref) | 8912 | 2.167 | 58.1 | — | 76896 / — | — | — | OK |

Python v0 comparison (archive bytes, compress s): order2 8154 B, 0.73 s; mixed 7888 B, 18.08 s; mixed+match 8165 B, 10.25 s.

## repetitive_text — 32768 bytes (SHA-256 `3ad03b0f1ca5d71a…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 701 | 0.171 | 13.4 | 8.2 | 11488 / 11608 | 0/1 | 0 | OK |
| mixed | 715 | 0.175 | 28.0 | 15.4 | 11488 / 11612 | 0/1 | 0 | OK |
| mixed+match | 185 | 0.045 | 16.3 | 8.6 | 11584 / 11500 | 0/1 | 0 | OK |
| zlib-9 (ref) | 209 | 0.051 | 0.3 | — | 22984 / — | — | — | OK |
| xz-9 (ref) | 212 | 0.052 | 77.3 | — | 76900 / — | — | — | OK |

Python v0 comparison (archive bytes, compress s): order2 1772 B, 0.67 s; mixed 1813 B, 6.45 s; mixed+match 173 B, 0.52 s.

## random_bytes — 8192 bytes (SHA-256 `d5ef0daa44bab75a…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 8248 | 8.055 | 16.3 | 54.4 | 11728 / 11728 | 1/1 | 0 | OK |
| mixed | 8248 | 8.055 | 52.3 | 9.6 | 11612 / 11608 | 1/1 | 0 | OK |
| mixed+match | 8248 | 8.055 | 53.6 | 9.6 | 11728 / 11728 | 1/1 | 0 | OK |
| zlib-9 (ref) | 8203 | 8.011 | 0.3 | — | 22984 / — | — | — | OK |
| xz-9 (ref) | 8252 | 8.059 | 49.7 | — | 76480 / — | — | — | OK |

Python v0 comparison (archive bytes, compress s): order2 9301 B, 1.10 s; mixed 9151 B, 7.49 s; mixed+match 9152 B, 7.86 s.

## multilingual_text — 16451 bytes (SHA-256 `ec48d3b93a614b35…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 1131 | 0.550 | 12.0 | 7.3 | 11612 / 11608 | 0/1 | 0 | OK |
| mixed | 975 | 0.474 | 27.7 | 15.1 | 11552 / 11508 | 0/1 | 0 | OK |
| mixed+match | 853 | 0.415 | 20.4 | 9.9 | 11552 / 11728 | 0/1 | 0 | OK |
| zlib-9 (ref) | 773 | 0.376 | 0.3 | — | 22984 / — | — | — | OK |
| xz-9 (ref) | 816 | 0.397 | 74.5 | — | 76672 / — | — | — | OK |

Python v0 comparison (archive bytes, compress s): order2 1921 B, 0.35 s; mixed 1855 B, 9.20 s; mixed+match 829 B, 0.58 s.

## small_text — 1000 bytes (SHA-256 `7d4a1eed8b3ee2a7…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 205 | 1.640 | 9.3 | 6.0 | 11608 / 11552 | 0/1 | 0 | OK |
| mixed | 177 | 1.416 | 11.7 | 6.9 | 11584 / 11612 | 0/1 | 0 | OK |
| mixed+match | 164 | 1.312 | 11.8 | 6.6 | 11576 / 11728 | 0/1 | 0 | OK |
| zlib-9 (ref) | 115 | 0.920 | 0.1 | — | 22984 / — | — | — | OK |
| xz-9 (ref) | 180 | 1.440 | 50.6 | — | 76644 / — | — | — | OK |

Python v0 comparison (archive bytes, compress s): order2 241 B, 0.02 s; mixed 226 B, 0.20 s; mixed+match 152 B, 0.03 s.

## synthetic_xml_1m — 1049045 bytes (SHA-256 `2b2feff899ccc10b…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 177812 | 1.356 | 355.5 | 181.6 | 11600 / 11488 | 0/2 | 0 | OK |
| mixed | 176474 | 1.346 | 1081.3 | 569.7 | 11648 / 11728 | 0/2 | 0 | OK |
| mixed+match | 175035 | 1.335 | 5313.0 | 556.5 | 16324 / 11580 | 0/2 | 0 | OK |
| zlib-9 (ref) | 274081 | 2.090 | 182.0 | — | 22984 / — | — | — | OK |
| xz-9 (ref) | 225796 | 1.722 | 822.4 | — | 87476 / — | — | — | OK |

## repetitive_text_1m — 1048576 bytes (SHA-256 `b6516c0cb687e535…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 15529 | 0.118 | 200.4 | 110.0 | 11612 / 11728 | 0/1 | 0 | OK |
| mixed | 18330 | 0.140 | 695.0 | 342.4 | 11404 / 11584 | 0/1 | 0 | OK |
| mixed+match | 254 | 0.002 | 218.5 | 106.2 | 15708 / 11612 | 0/1 | 0 | OK |
| zlib-9 (ref) | 3653 | 0.028 | 4.8 | — | 25948 / — | — | — | OK |
| xz-9 (ref) | 364 | 0.003 | 98.7 | — | 86836 / — | — | — | OK |

## random_bytes_256k — 262144 bytes (SHA-256 `cd8525a0e4f874c8…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 262200 | 8.002 | 373.7 | 123.6 | 16072 / 12316 | 1/1 | 24 | OK |
| mixed | 262200 | 8.002 | 996.5 | 219.2 | 17956 / 17044 | 1/1 | 34 | OK |
| mixed+match | 262200 | 8.002 | 1061.8 | 221.0 | 20104 / 17248 | 1/1 | 34 | OK |
| zlib-9 (ref) | 262230 | 8.003 | 9.4 | — | 25948 / — | — | — | OK |
| xz-9 (ref) | 262216 | 8.002 | 193.0 | — | 79796 / — | — | — | OK |

## real_text_code_w1 — 65536 bytes (SHA-256 `84b9fb6930e2d945…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 25780 | 3.147 | 49.2 | 53.1 | 11608 / 11596 | 0/1 | 0 | OK |
| mixed | 24421 | 2.981 | 219.1 | 111.8 | 11480 / 11584 | 0/1 | 0 | OK |
| mixed+match | 23697 | 2.893 | 283.5 | 101.3 | 11608 / 11576 | 0/1 | 0 | OK |
| zlib-9 (ref) | 24678 | 3.013 | 5.1 | — | 25948 / — | — | — | OK |
| xz-9 (ref) | 22592 | 2.758 | 140.5 | — | 77240 / — | — | — | OK |

## real_text_code_w2 — 65536 bytes (SHA-256 `60adc50090886283…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 21534 | 2.629 | 40.6 | 20.8 | 11612 / 11612 | 0/1 | 0 | OK |
| mixed | 20322 | 2.481 | 182.7 | 95.8 | 11580 / 11728 | 0/1 | 0 | OK |
| mixed+match | 19335 | 2.360 | 245.3 | 64.6 | 11580 / 11536 | 0/1 | 0 | OK |
| zlib-9 (ref) | 20518 | 2.505 | 6.7 | — | 25948 / — | — | — | OK |
| xz-9 (ref) | 19008 | 2.320 | 114.6 | — | 77244 / — | — | — | OK |

## real_text_code_w3 — 65536 bytes (SHA-256 `e28ec9bf26d97c69…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 19851 | 2.423 | 37.7 | 20.3 | 11608 / 11504 | 0/1 | 0 | OK |
| mixed | 18790 | 2.294 | 149.5 | 91.5 | 11604 / 11584 | 0/1 | 0 | OK |
| mixed+match | 17579 | 2.146 | 213.6 | 53.1 | 11584 / 11552 | 0/1 | 0 | OK |
| zlib-9 (ref) | 17778 | 2.170 | 9.3 | — | 25948 / — | — | — | OK |
| xz-9 (ref) | 16708 | 2.040 | 99.6 | — | 77216 / — | — | — | OK |

## real_text_code_w4 — 65536 bytes (SHA-256 `a2970d4f71aaa5e5…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 21698 | 2.649 | 68.4 | 21.1 | 11728 / 11480 | 0/1 | 0 | OK |
| mixed | 20507 | 2.503 | 178.7 | 62.5 | 11580 / 11728 | 0/1 | 0 | OK |
| mixed+match | 19566 | 2.388 | 210.2 | 81.0 | 11432 / 11608 | 0/1 | 0 | OK |
| zlib-9 (ref) | 19994 | 2.441 | 9.9 | — | 25948 / — | — | — | OK |
| xz-9 (ref) | 18808 | 2.296 | 131.4 | — | 77152 / — | — | — | OK |

## real_text_code_w5 — 62896 bytes (SHA-256 `c5b8cfe022d6bd93…`)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored | Prunes | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order3 | 20733 | 2.637 | 37.7 | 19.8 | 11608 / 11608 | 0/1 | 0 | OK |
| mixed | 19557 | 2.487 | 157.1 | 95.8 | 11612 / 11444 | 0/1 | 0 | OK |
| mixed+match | 18492 | 2.352 | 206.5 | 55.4 | 11728 / 11552 | 0/1 | 0 | OK |
| zlib-9 (ref) | 18738 | 2.383 | 6.3 | — | 25948 / — | — | — | OK |
| xz-9 (ref) | 17644 | 2.244 | 70.5 | — | 77152 / — | — | — | OK |
