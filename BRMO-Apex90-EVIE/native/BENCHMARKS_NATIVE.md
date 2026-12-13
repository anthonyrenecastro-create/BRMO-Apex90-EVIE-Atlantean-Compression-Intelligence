# Apex90 native v1 — benchmark evidence

C++17 single executable (82064 bytes) on Linux-7.0.0-56-generic-x86_64-with-glibc2.39. Generated local samples only; no enwik9 download. Archive sizes include the 47-byte header (magic, version, model, flags, original length, SHA-256) and 9-byte block headers; bpb is bits per original byte on the total archive. Times are best-of-repeats wall time including process startup and the compressor's internal exact round-trip self-check. Peak RSS is child-process ru_maxrss. zlib-9 is a reference control only. Python v0 sizes/times are from `evidence/prototype-v0-evidence.json` (hash-matched samples; Python times include tracemalloc overhead, not apples-to-apples).

## synthetic_xml — 32897 bytes (zlib-9 reference: 9685 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 8163 | 1.985 | 9.6 | 6.5 | 11608 / 11724 | 0/1 | OK |
| order3 | 7406 | 1.801 | 13.9 | 8.5 | 11724 / 11724 | 0/1 | OK |
| mixed2 | 7897 | 1.920 | 45.3 | 24.5 | 11548 / 11604 | 0/1 | OK |
| mixed3 | 6676 | 1.623 | 53.9 | 29.4 | 11724 / 11584 | 0/1 | OK |
| mixed | 6670 | 1.622 | 67.4 | 36.8 | 11724 / 11608 | 0/1 | OK |
| mixed+match | 6625 | 1.611 | 102.4 | 35.3 | 11604 / 11608 | 0/1 | OK |

Python v0 comparison (archive bytes, compress s): order2 8154 B, 0.73 s; mixed 7888 B, 18.08 s; mixed+match 8165 B, 10.25 s.

## repetitive_text — 32768 bytes (zlib-9 reference: 209 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 1781 | 0.435 | 6.3 | 5.1 | 11604 / 11604 | 0/1 | OK |
| order3 | 701 | 0.171 | 7.9 | 5.5 | 11580 / 11724 | 0/1 | OK |
| mixed2 | 1822 | 0.445 | 31.0 | 17.6 | 11724 / 11608 | 0/1 | OK |
| mixed3 | 715 | 0.175 | 35.0 | 19.1 | 11608 / 11604 | 0/1 | OK |
| mixed | 715 | 0.175 | 40.6 | 23.4 | 11580 / 11724 | 0/1 | OK |
| mixed+match | 185 | 0.045 | 9.7 | 5.4 | 11608 / 11672 | 0/1 | OK |

Python v0 comparison (archive bytes, compress s): order2 1772 B, 0.67 s; mixed 1813 B, 6.45 s; mixed+match 173 B, 0.52 s.

## random_bytes — 8192 bytes (zlib-9 reference: 8203 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 8248 | 8.055 | 10.2 | 5.6 | 11608 / 11724 | 1/1 | OK |
| order3 | 8248 | 8.055 | 14.2 | 8.1 | 11604 / 11724 | 1/1 | OK |
| mixed2 | 8248 | 8.055 | 17.0 | 5.9 | 11608 / 11608 | 1/1 | OK |
| mixed3 | 8248 | 8.055 | 21.9 | 8.3 | 11724 / 11500 | 1/1 | OK |
| mixed | 8248 | 8.055 | 29.4 | 11.5 | 11576 / 11604 | 1/1 | OK |
| mixed+match | 8248 | 8.055 | 30.9 | 11.6 | 11484 / 11580 | 1/1 | OK |

Python v0 comparison (archive bytes, compress s): order2 9301 B, 1.10 s; mixed 9151 B, 7.49 s; mixed+match 9152 B, 7.86 s.

## multilingual_text — 16451 bytes (zlib-9 reference: 773 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 1930 | 0.939 | 6.3 | 4.6 | 11604 / 11724 | 0/1 | OK |
| order3 | 1131 | 0.550 | 7.9 | 5.5 | 11608 / 11604 | 0/1 | OK |
| mixed2 | 1864 | 0.906 | 25.6 | 15.1 | 11608 / 11604 | 0/1 | OK |
| mixed3 | 980 | 0.477 | 30.3 | 16.9 | 11608 / 11500 | 0/1 | OK |
| mixed | 975 | 0.474 | 38.1 | 21.2 | 11484 / 11604 | 0/1 | OK |
| mixed+match | 916 | 0.445 | 165.6 | 17.7 | 11604 / 11604 | 0/1 | OK |

Python v0 comparison (archive bytes, compress s): order2 1921 B, 0.35 s; mixed 1855 B, 9.20 s; mixed+match 829 B, 0.58 s.

## small_text — 1000 bytes (zlib-9 reference: 115 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 250 | 2.000 | 3.9 | 3.3 | 11604 / 11724 | 0/1 | OK |
| order3 | 205 | 1.640 | 4.7 | 3.8 | 11724 / 11604 | 0/1 | OK |
| mixed2 | 235 | 1.880 | 4.5 | 4.0 | 11500 / 11608 | 0/1 | OK |
| mixed3 | 176 | 1.408 | 5.5 | 4.5 | 11724 / 11724 | 0/1 | OK |
| mixed | 177 | 1.416 | 6.3 | 4.7 | 11724 / 11604 | 0/1 | OK |
| mixed+match | 164 | 1.312 | 6.8 | 4.2 | 11608 / 11724 | 0/1 | OK |

Python v0 comparison (archive bytes, compress s): order2 241 B, 0.02 s; mixed 226 B, 0.20 s; mixed+match 152 B, 0.03 s.

## synthetic_xml_1m — 1049045 bytes (zlib-9 reference: 274081 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 222653 | 1.698 | 163.3 | 82.3 | 11608 / 11608 | 0/2 | OK |
| order3 | 177812 | 1.356 | 244.7 | 122.1 | 11604 / 11580 | 0/2 | OK |
| mixed2 | 224115 | 1.709 | 1363.0 | 703.4 | 11608 / 11604 | 0/2 | OK |
| mixed3 | 176487 | 1.346 | 1572.2 | 807.1 | 11604 / 11580 | 0/2 | OK |
| mixed | 176474 | 1.346 | 1986.0 | 1022.1 | 11608 / 11608 | 0/2 | OK |
| mixed+match | 176315 | 1.345 | 4000.4 | 1005.5 | 12172 / 11724 | 0/2 | OK |

## repetitive_text_1m — 1048576 bytes (zlib-9 reference: 3653 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 50209 | 0.383 | 80.5 | 40.7 | 11500 / 11724 | 0/1 | OK |
| order3 | 15529 | 0.118 | 99.2 | 51.9 | 11604 / 11604 | 0/1 | OK |
| mixed2 | 53038 | 0.405 | 914.6 | 461.1 | 11608 / 11576 | 0/1 | OK |
| mixed3 | 18330 | 0.140 | 990.0 | 501.1 | 11500 / 11724 | 0/1 | OK |
| mixed | 18330 | 0.140 | 1173.1 | 605.3 | 11604 / 11608 | 0/1 | OK |
| mixed+match | 254 | 0.002 | 126.8 | 58.6 | 11580 / 11604 | 0/1 | OK |

## random_bytes_256k — 262144 bytes (zlib-9 reference: 262230 bytes)

| Config | Archive | bpb | Compress ms | Decompress ms | Peak RSS KiB (c/d) | Stored blocks | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|:--:|
| order2 | 262200 | 8.002 | 236.0 | 98.9 | 11604 / 11432 | 1/1 | OK |
| order3 | 262200 | 8.002 | 816.0 | 381.7 | 41428 / 40972 | 1/1 | OK |
| mixed2 | 262200 | 8.002 | 596.3 | 99.7 | 11724 / 11576 | 1/1 | OK |
| mixed3 | 262200 | 8.002 | 1234.7 | 371.7 | 41504 / 40880 | 1/1 | OK |
| mixed | 262200 | 8.002 | 1871.2 | 681.4 | 56084 / 55544 | 1/1 | OK |
| mixed+match | 262200 | 8.002 | 1931.2 | 615.4 | 58272 / 55396 | 1/1 | OK |
