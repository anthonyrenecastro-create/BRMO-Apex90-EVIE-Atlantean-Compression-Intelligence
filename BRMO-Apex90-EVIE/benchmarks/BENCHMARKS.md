# Apex90 prototype v0 — benchmark evidence

Python 3.12.3 on Linux-7.0.0-56-generic-x86_64-with-glibc2.39. Generated local samples only; no enwik9 download. Archive header is 47 bytes (magic, version, model, flags, original length, SHA-256) and is included in "archive" sizes and total bpb. Compression times include tracemalloc overhead. zlib-9 is a reference control only.

## synthetic_xml — 32897 bytes (zlib-9 reference: 9685 bytes)

| Config | Archive | Payload | bpb (total) | bpb (payload) | Compress s | Decompress s | Peak traced KiB | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order0 | 19291 | 19244 | 4.691 | 4.680 | 1.678 | 0.237 | 97 | OK |
| order1 | 12972 | 12925 | 3.155 | 3.143 | 0.785 | 0.137 | 114 | OK |
| order2 | 8154 | 8107 | 1.983 | 1.972 | 0.728 | 0.139 | 290 | OK |
| mixed | 7888 | 7841 | 1.918 | 1.907 | 18.080 | 2.921 | 291 | OK |
| order2+match | 8328 | 8281 | 2.025 | 2.014 | 1.997 | 0.163 | 2165 | OK |
| mixed+match | 8165 | 8118 | 1.986 | 1.974 | 10.253 | 1.359 | 2162 | OK |

## repetitive_text — 32768 bytes (zlib-9 reference: 209 bytes)

| Config | Archive | Payload | bpb (total) | bpb (payload) | Compress s | Decompress s | Peak traced KiB | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order0 | 18530 | 18483 | 4.524 | 4.513 | 0.876 | 0.129 | 94 | OK |
| order1 | 6073 | 6026 | 1.483 | 1.471 | 0.645 | 0.108 | 68 | OK |
| order2 | 1772 | 1725 | 0.433 | 0.421 | 0.673 | 0.119 | 79 | OK |
| mixed | 1813 | 1766 | 0.443 | 0.431 | 6.447 | 2.233 | 81 | OK |
| order2+match | 174 | 127 | 0.043 | 0.031 | 0.527 | 0.060 | 1372 | OK |
| mixed+match | 173 | 126 | 0.042 | 0.031 | 0.522 | 0.068 | 1372 | OK |

## random_bytes — 8192 bytes (zlib-9 reference: 8203 bytes)

| Config | Archive | Payload | bpb (total) | bpb (payload) | Compress s | Decompress s | Peak traced KiB | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order0 | 8465 | 8418 | 8.267 | 8.221 | 0.928 | 0.169 | 44 | OK |
| order1 | 9240 | 9193 | 9.023 | 8.977 | 0.992 | 0.180 | 356 | OK |
| order2 | 9301 | 9254 | 9.083 | 9.037 | 1.100 | 0.203 | 2950 | OK |
| mixed | 9151 | 9104 | 8.937 | 8.891 | 7.493 | 0.923 | 2965 | OK |
| order2+match | 9303 | 9256 | 9.085 | 9.039 | 1.188 | 0.239 | 4290 | OK |
| mixed+match | 9152 | 9105 | 8.938 | 8.892 | 7.860 | 0.944 | 4304 | OK |

## multilingual_text — 16451 bytes (zlib-9 reference: 773 bytes)

| Config | Archive | Payload | bpb (total) | bpb (payload) | Compress s | Decompress s | Peak traced KiB | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order0 | 11474 | 11427 | 5.580 | 5.557 | 0.862 | 0.121 | 56 | OK |
| order1 | 4544 | 4497 | 2.210 | 2.187 | 0.344 | 0.061 | 63 | OK |
| order2 | 1921 | 1874 | 0.934 | 0.911 | 0.346 | 0.079 | 138 | OK |
| mixed | 1855 | 1808 | 0.902 | 0.879 | 9.201 | 1.389 | 144 | OK |
| order2+match | 834 | 787 | 0.406 | 0.383 | 0.463 | 0.036 | 836 | OK |
| mixed+match | 829 | 782 | 0.403 | 0.380 | 0.579 | 0.061 | 836 | OK |

## small_text — 1000 bytes (zlib-9 reference: 115 bytes)

| Config | Archive | Payload | bpb (total) | bpb (payload) | Compress s | Decompress s | Peak traced KiB | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| order0 | 614 | 567 | 4.912 | 4.536 | 0.018 | 0.004 | 5 | OK |
| order1 | 387 | 340 | 3.096 | 2.720 | 0.018 | 0.003 | 13 | OK |
| order2 | 241 | 194 | 1.928 | 1.552 | 0.020 | 0.004 | 36 | OK |
| mixed | 226 | 179 | 1.808 | 1.432 | 0.197 | 0.070 | 39 | OK |
| order2+match | 153 | 106 | 1.224 | 0.848 | 0.017 | 0.003 | 81 | OK |
| mixed+match | 152 | 105 | 1.216 | 0.840 | 0.034 | 0.009 | 81 | OK |
