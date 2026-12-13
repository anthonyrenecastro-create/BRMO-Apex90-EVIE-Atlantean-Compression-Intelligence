# Apex90 native statistical compressor v2

Deterministic single-core C++17 executable (`apex90_native.cpp`, standard
library only, original implementation — no third-party compressor code).
This is the native port/extension of the Python v0 prototype
(`../docs/PROTOTYPE_V0.md`) and the statistical baseline EVIE-CE must beat.
Not a competition submission; no enwik8/enwik9 results yet.

v2 adds bounded context-table management with deterministic
renormalization/pruning, streaming block I/O, and faster match gating /
context mixing. It writes archive format v3 and still decodes v2 archives.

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
Default: `--model mixed --match`. Compress prints context-table sizes,
prune-event and eviction counts alongside the size summary.

## What's implemented

- **Range coder** — 32-bit byte range (arithmetic) coder with carry-safe
  cache shifting, same scheme as Python v0.
- **Adaptive contexts** — sparse per-context symbol counts with
  small-buffer storage (first 4 entries inline, no allocation for most
  high-order contexts), rescale at 2^14. v3 keeps entries symbol-sorted
  for binary-search updates. Word-prefix context = up to 12 preceding
  alphabetic bytes, lowercased, FNV-1a hashed (collisions only merge
  contexts; both sides hash identically, so reconstruction stays exact).
  Partial-byte context = previous byte + high nibble of the byte before
  it.
- **Bounded context tables (v3)** — order-2, order-3, and word-prefix
  contexts live in fixed-capacity flat hash tables (caps 12,288 /
  49,152 / 12,288 contexts). When a table is full and a new context
  arrives, both sides deterministically renormalize — halve every count,
  drop zeroed entries and empty contexts — and, if still above half
  capacity, evict lowest-total contexts (ties broken by key) down to
  half capacity, then rebuild probe chains. Trigger and outcome depend
  only on the synchronized update sequence, so encoder and decoder prune
  identically; no side information is stored. This caps the random-data
  context proliferation that took v1 to ~58 MiB RSS on 256 KiB.
- **Context mixing** — interpolated distribution
  `P_level(x) = (count(x) + esc · P_lower(x)) / (total + esc)` with
  `esc = distinct symbols`, uniform base, computed in deterministic
  fixed-point (2^24 scale). The recurrence is unrolled into per-level
  weights so each context entry is visited once per byte instead of
  rescaling every touched symbol at every level. No floating point in
  the coded path.
- **Match predictor** (optional, default on) — hash chains over 4-byte
  sequences (candidates verified byte-for-byte, 8-byte extension
  compares, quick-reject on the byte at the current best length),
  1 MiB window, max length 258, overlapping matches allowed, at most 8
  candidates checked. **Cost-aware gating**: a match is accepted only if
  estimated token bits (flag + Elias-gamma length and distance, adaptive
  binary models) beat estimated literal bits. Literal cost is sampled
  over the leading 16 bytes of the candidate span (partial/order-2/
  order-3 interpolation estimate) and extrapolated — evaluating the full
  span under the full mixture dominated compress time on repetitive/XML
  data in v1. Gating is encoder-only, so sampling cannot desync the
  decoder.
- **Stored-block fallback** — input is split into blocks (default 1 MiB).
  Each block is trial-encoded; if the coded payload is not smaller than
  the raw block, the block is stored raw. Predictor state persists across
  blocks (stored bytes train the model identically on both sides), so
  incompressible regions no longer expand beyond header overhead.
- **Streaming I/O** — the CLI never holds the whole input, output, or
  archive in memory. Compress makes a hashing pass, an encoding pass
  (one block + 1 MiB history window + bounded model resident), then a
  streaming decode-verify pass over the temporary archive before
  renaming it into place. Decompress streams block by block to a
  temporary file and renames only after SHA-256 verification. `verify`
  and `info` also stream. Resident memory is therefore bounded by block
  size (user-capped, default 1 MiB) plus the window and model tables,
  independent of file size.
- **Archive format v3** — 47-byte header: magic `APX9`, version, model
  id, flags, original length (uint64 BE), SHA-256 of the original
  (implemented from FIPS 180-4, known-answer tested in `selftest`).
  Then per block: type byte (0 stored / 1 coded), original length and
  payload length (uint32 BE), payload. All header/block bytes are
  counted in reported sizes. **v2 archives remain decodable**: the
  version byte selects the legacy model (insertion-ordered entries,
  unbounded tables) for v2 and the bounded sorted model for v3.
  Compression always writes v3.
- **Malformed-archive rejection** — bad magic/version/model/flags,
  truncated header/block/payload, unknown block type, invalid/overrunning
  block lengths, forged payload length, stored-length mismatch, trailing
  bytes, declared-length cap (default 512 MiB), match distance/overrun,
  and SHA-256 mismatch are all rejected. Decompression writes output
  atomically and only after SHA-256 verification; compression
  self-checks the exact round trip (streamed) before renaming.

## Tests and benchmarks

```bash
./build.sh
python3 -m unittest discover -s tests -v   # 24 tests
python3 benchmark_native.py                # writes BENCHMARKS_NATIVE.md
                                           # + ../evidence/native-v2-evidence.json
```

Tests cover all 7 models × match on/off round trips (empty, random,
multilingual, XML, long-match, word-salad samples), multi-block
stored/coded mixes, stored fallback size on random data, bounded-table
pruning on 256 KiB random data (prune events > 0, caps respected, exact
SHA-256), legacy v2 mixed-archive decoding, streaming cross-block
matches at 2 KiB block size, determinism, header fields, and 14
malformed-archive cases (no output file produced).

Benchmarks compare order3 / mixed / mixed+match against zlib-9 and xz-9
(lzma preset 9) reference controls on the generated samples plus real
local text/code corpora assembled from the staging tree (sorted path
order, disjoint 64 KiB windows, file manifest + hashes recorded in the
evidence JSON). Every cell verifies exact SHA-256 reconstruction. See
`BENCHMARKS_NATIVE.md`. Reference-compressor RSS includes the Python
child process that runs them; native RSS is the bare executable.

## Limitations

- Decompression cap defaults to 512 MiB (`--max-original` to raise);
  block size is capped at 64 MiB. Streaming bounds resident memory, but
  compress makes three passes over the data (hash, encode,
  decode-verify), so I/O and decode time are paid on every compress.
- Match distance/length use Elias-gamma codes (more expensive than
  slot+mantissa schemes); no lazy matching or optimal parsing. Gating
  samples 16 bytes and extrapolates, which can misjudge spans whose
  literal cost changes mid-match.
- Bounded tables trade a little ratio for bounded memory on
  context-rich data: once caps are hit, renormalization halves counts
  and evicts cold contexts, so very large corpora lose some long-tail
  context statistics. Caps are compile-time constants, not yet tuned on
  enwik-scale data.
- No structural (XML/wiki) transform, dictionary, or neural predictor
  yet — those are EVIE-CE / Hieromath work gated by ablation against
  this baseline at equal total size.
- 47-byte header (mostly SHA-256) plus 9 bytes/block dominate tiny
  inputs by design: integrity evidence over size at this stage.
- Windows build script is provided but was not executed in the Linux
  development environment; MSVC/clang++ detection is untested there.
  The 8-byte match extension has a portable byte-loop fallback.

## Ablation findings (2026-12-12, native v2)

From `BENCHMARKS_NATIVE.md` (archive bytes incl. header; exact
reconstruction SHA-256-verified in every cell). Wall times on this
machine vary with CPU throttling; v1 comparisons below were re-measured
same-session where noted.

- **Random-data context proliferation is capped**: 256 KiB random under
  mixed+match went from 58,272 KiB peak RSS (v1) to 20,104 KiB compress
  / 17,248 KiB decompress, archive unchanged at 262,200 bytes (stored
  fallback). 34 prune events evicted ~600k short-lived contexts; final
  tables held 3,631 order-2 / 16,015 order-3 / 4,636 word contexts,
  all within caps. Order3-only: 16,072 / 12,316 KiB.
- **1 MiB XML mixed+match is faster and smaller**: 175,035 bytes
  (1.335 bpb) vs v1's 176,315, and ~5.0–5.3 s compress same-session vs
  v1's ~8.7 s (v1 recorded 4.0 s on a less-throttled machine). The win
  comes from sampled gating, 8-candidate chains with quick-reject and
  8-byte extension, compact flat tables, and unrolled context mixing.
  Mixed without match: 176,474 bytes in ~1.1 s (v1 same-session ~4.3 s);
  order3: 177,812 bytes in ~0.36 s. Match still costs ~5x the mixed
  compress time for a 0.8% size gain on XML — gating/chain scanning at
  every literal position is the remaining hotspot.
- **Real text/code windows** (5 disjoint 64 KiB windows, 325,040-byte
  corpus): mixed+match beats zlib-9 on every window (e.g. w3: 17,579 vs
  17,778 bytes; w1: 23,697 vs 24,678) and beats mixed by 3–7% and
  order3 by 8–11%. xz-9 beats mixed+match on every window by ~4–5%
  (w3: 16,708 vs 17,579) — the gap EVIE-CE/structural work must close.
  No pruning triggered at this scale; peak RSS ~11.6 MiB.
- **Generated samples**: synthetic XML mixed+match 6,621 (zlib-9 9,685;
  xz-9 8,912); multilingual 853 (zlib-9 773, xz-9 816 — references win);
  repetitive 185 (zlib-9 209, xz-9 212); 1 MiB repetitive 254 (xz-9
  364, zlib-9 3,653); random 256 KiB 262,200 (zlib-9 262,230, xz-9
  262,216). Small text remains header-dominated (164 vs zlib-9 115).
- Word-prefix + partial-byte contexts remain marginal on generated
  samples but are retained as the lexical-context hook; they must earn
  their cost on larger/real corpora or be dropped.
