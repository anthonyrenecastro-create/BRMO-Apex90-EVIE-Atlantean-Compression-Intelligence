# Apex90 native statistical compressor v1

Deterministic single-core C++17 executable (`apex90_native.cpp`, standard
library only, original implementation — no third-party compressor code).
This is the native port/extension of the Python v0 prototype
(`../docs/PROTOTYPE_V0.md`) and the statistical baseline EVIE-CE must beat.
Not a competition submission; no enwik8/enwik9 results yet.

## Build

Linux/macOS:

```bash
./build.sh            # g++ or clang++, -O2 -std=c++17, runs selftest
CXX=clang++ ./build.sh
```

Windows PowerShell (Developer PowerShell so MSVC `cl.exe` is on PATH;
falls back to clang++/g++):

```powershell
.\build.ps1
```

## Usage

```sh
./apex90-native compress input.bin output.apx [--model MODEL] [--match|--no-match] [--block-size N]
./apex90-native decompress output.apx restored.bin [--max-original N]
./apex90-native verify output.apx [original.bin]
./apex90-native info output.apx
./apex90-native selftest
```

Models: `order0`, `order1`, `order2`, `order3` (adaptive PPM-style
contexts with PPM-C-like escape/backoff), `mixed2` (interpolated
order-2/1/0, the Python v0 "mixed"), `mixed3` (interpolated
order-3/2/1/0), `mixed` (mixed3 + word-prefix + partial-byte contexts).
Default: `--model mixed --match`.

## What's implemented

- **Range coder** — 32-bit byte range (arithmetic) coder with carry-safe
  cache shifting, same scheme as Python v0.
- **Adaptive contexts** — sparse per-context symbol counts (insertion
  order), rescale at 2^14. Order-3 contexts are hash-mapped; order-2 is a
  direct 64K table. Word-prefix context = up to 12 preceding alphabetic
  bytes, lowercased, FNV-1a hashed (collisions only merge contexts; both
  sides hash identically, so reconstruction stays exact). Partial-byte
  context = previous byte + high nibble of the byte before it.
- **Context mixing** — interpolated distribution
  `P_level(x) = (count(x) + esc · P_lower(x)) / (total + esc)` with
  `esc = distinct symbols`, uniform base, computed in deterministic
  fixed-point (2^24 scale, sparse base+increments) and quantized to
  frequencies. No floating point in the coded path.
- **Match predictor** (optional, default on) — hash chains over 4-byte
  sequences (candidates verified byte-for-byte), 1 MiB window, max length
  258, overlapping matches allowed. **Cost-aware gating**: a match is
  accepted only if estimated token bits (flag + Elias-gamma length and
  distance, adaptive binary models) beat estimated literal bits for the
  same span (mixed-model symbol probabilities + per-literal flag bits),
  with a 1-bit margin. This fixes the Python v0 greedy-match regression
  on synthetic XML; see `BENCHMARKS_NATIVE.md`.
- **Stored-block fallback** — input is split into blocks (default 1 MiB).
  Each block is trial-encoded; if the coded payload is not smaller than
  the raw block, the block is stored raw. Predictor state persists across
  blocks (stored bytes train the model identically on both sides), so
  incompressible regions no longer expand beyond header overhead.
- **Archive format v2** — 47-byte header: magic `APX9`, version, model
  id, flags, original length (uint64 BE), SHA-256 of the original
  (implemented from FIPS 180-4, known-answer tested in `selftest`).
  Then per block: type byte (0 stored / 1 coded), original length and
  payload length (uint32 BE), payload. All header/block bytes are
  counted in reported sizes.
- **Malformed-archive rejection** — bad magic/version/model/flags,
  truncated header/block/payload, unknown block type, invalid/overrunning
  block lengths, stored-length mismatch, trailing bytes, declared-length
  cap (default 512 MiB), match distance/overrun, and SHA-256 mismatch
  are all rejected. Decompression writes output atomically and only
  after SHA-256 verification; compression self-checks the exact round
  trip in memory before writing.

## Tests and benchmarks

```bash
./build.sh
python3 -m unittest discover -s tests -v   # 20 tests
python3 benchmark_native.py                # writes BENCHMARKS_NATIVE.md
                                           # + ../evidence/native-v1-evidence.json
```

Tests cover all 7 models × match on/off round trips (empty, random,
multilingual, XML, long-match, word-salad samples), multi-block
stored/coded mixes, stored fallback size on random data, determinism,
header fields, and 13 malformed-archive cases (no output file produced).

Benchmarks use the same generated samples as Python v0 plus 1 MiB
variants, comparing native configs against recorded Python v0 sizes and
zlib-9 as a reference control. See `BENCHMARKS_NATIVE.md`.

## Limitations

- Whole input and output are held in memory; no streaming. Input capped
  below 2 GiB; decompression cap defaults to 512 MiB.
- Match distance/length use Elias-gamma codes (more expensive than
  slot+mantissa schemes); no lazy matching or optimal parsing. Cost
  gating uses current-model probability estimates, not a full parse.
- Predictor state resets only in the match bit-models per block; context
  tables grow with distinct contexts (order-3/word maps are unbounded),
  so peak memory on large corpora needs measurement and a pruning policy
  (pVRAM renormalization) before enwik9-scale runs.
- No structural (XML/wiki) transform, dictionary, or neural predictor
  yet — those are EVIE-CE / Hieromath work gated by ablation against
  this baseline at equal total size.
- 47-byte header (mostly SHA-256) plus 9 bytes/block dominate tiny
  inputs by design: integrity evidence over size at this stage.
- Windows build script is provided but was not executed in the Linux
  development environment; MSVC/clang++ detection is untested there.

## Ablation findings (generated samples, 2026-12-12)

From `BENCHMARKS_NATIVE.md` (archive bytes incl. header; exact
reconstruction SHA-256-verified in every cell):

- **Order-3 is the big win**: synthetic XML 8,163 (order2) → 7,406
  (order3); multilingual 1,930 → 1,131; 1 MiB XML 222,653 → 177,812.
  Pure order3 is also ~8x faster than mixed at 1 MiB scale
  (245 ms vs 1,986 ms compress incl. self-check) for ~0.8% larger
  archives — the speed/size frontier EVIE-CE must beat.
- **Mixing over order-3 helps modestly**: XML 7,406 → 6,676 (mixed3),
  multilingual 1,131 → 980, 1 MiB XML 177,812 → 176,487.
- **Word-prefix + partial-byte contexts are marginal so far**: mixed3 →
  mixed saves 6 bytes on XML (6,676 → 6,670), 5 on multilingual
  (980 → 975), 13 at 1 MiB (176,487 → 176,474), at ~25% more compress
  time. Retained for now as the lexical-context hook; they must earn
  their cost on larger/real corpora or be dropped.
- **Cost-aware match gating fixed the Python v0 regression**: XML
  mixed 6,670 → mixed+match 6,625 (Python v0 regressed 7,888 → 8,165).
  Match still wins big where repetition exists (repetitive 715 → 185;
  1 MiB repetitive 18,330 → 254) and helps multilingual (975 → 916),
  though Python v0's greedy match was smaller there (829) and on small
  text (152 vs 164) — the 1-bit margin + gamma-cost upper bound is
  conservative; a better token-cost model is the next match improvement.
- **Stored fallback caps expansion**: random 8,192 → 8,248 bytes total
  (8.055 bpb; Python v0 best was 8,465, zlib-9 8,203) and random
  256 KiB → 262,200 (8.002 bpb, beats zlib-9's 262,230). Overhead is
  exactly the 47-byte header + 9 bytes/block.
- **Context-table growth is the memory risk**: peak RSS ~11.6 MiB on
  text samples, but 58 MiB compressing 256 KiB of random data under
  `mixed` (order-3/word contexts proliferate). A pruning/renormalization
  policy is required before large-corpus runs.
- Versus Python v0 on identical samples: XML mixed+match 8,165 →
  6,625 bytes and 10.25 s → 0.10 s; multilingual mixed 1,855 → 975.
  zlib-9 still wins on multilingual (773), repetitive (209 vs 185 —
  native wins), and small text (115 vs 164, header-dominated).
