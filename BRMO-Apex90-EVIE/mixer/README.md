# Apex90 cmix-class mixer v0.1

Local-only build, 2026-12-20. Anthony directed: "Build a cmix-class mixer
partner first, EVIE-CE inside it" (resuming Apex90 paused 2026-12-15).
Nothing here has been pushed or committed anywhere.

## What this is

A PAQ/cmix-architecture bit-wise context-mixing codec in C++17
(`src/mixer.cpp`, single file, ~26 KB source):

- **Arithmetic coding**: 32-bit byte range coder with carry-safe cache
  shifting, adapted from Anthony's own `apex90_native.cpp`. Probabilities
  are P(bit=1) scaled by 4096, clamped to [1, 4095].
- **Context models** (23 hashed bit models, each entry an adaptive
  probability + observation count driving its learning rate; splitmix32
  finalizer on hashed contexts): byte orders 0–10 and 12 (partial-byte
  prefix included), sparse contexts (1,3,5), (2,4,6), (1,4,7), (1,2,4,8),
  current-word hash, previous-word+word, XML tag/structure hash, fast-rate
  order-3 and order-5 variants, line-column + prev-byte class, word +
  prev-byte class. Table sizes 256 … 4M entries (~150 MB total tables).
- **Match model**: 4-byte-context hash table (1M entries) tracking the most
  recent previous occurrence; while a match continues it predicts the next
  byte, confidence growing with match length, fed to the mixer as a bit
  predictor.
- **Logistic mixing**: inputs are stretched (logit×256) model
  probabilities; weights are context-selected by (previous byte × bit
  position) = 2048 weight sets, updated online by integer gradient descent
  with symmetric rounding. Squash via sigmoid table.
- **SSE calibration**: secondary table indexed by (previous byte, bit
  position, 32 probability bins), entries initialized to bin centres,
  blended 1:1 with the mixer output.
- **Determinism**: all-integer/fixed-point prediction path; encoder and
  decoder perform identical operations and agree exactly (verified by
  SHA-256 reconstruction on every benchmark).

Archive format: `APXM` magic, version, config byte, mixer lr-shift,
w-init/rate-bias byte, u64 original size, range-coded payload. Ablation
flags are stored in the header so the decoder needs no side information
(except EVIE probs, below).

## EVIE-CE predictor hook

The mixer accepts one extra input from an external byte-distribution
predictor via a probability-dump file (`--evie-probs file.evp`), format
`EVP1`:

- magic `EVP1`, u64le byte_count, u32le scale (=4096), u32le reserved
- then byte_count×8 u16le values: P(bit=1)×4096, bits MSB-first

An EVIE exporter must convert its 256-way byte distribution to
bit-conditional probabilities:
P(bit_k=1 | prefix) = Σ_{byte: prefix matches, bit_k=1} P(byte) /
Σ_{byte: prefix matches} P(byte), quantized to [1, 4095].

The hook is exercised by `selftest` (in-memory synthetic oracle/neutral
probs) and by `make_synthetic_evie.py` + CLI runs (file path). The .pt
checkpoint was **not** loaded locally, per instructions.

What real EVIE integration still needs:

1. An exporter run where the checkpoint can be loaded (Colab): run
   EVIE-CE over target windows, dump EVP1 files. Note the dump is
   16 bytes per input byte — for a 10 MB window that's 160 MB, fine for
   offline mixing tests, not a submission format.
2. For a real submission, EVIE must run *inside* the codec (weights
   counted twice: INT8 per-row = 12,576,864 B counted) with deterministic
   fixed-point inference matching encoder/decoder exactly. Current
   evidence JSON already flags float inference as not competition-legal.
3. Mixing-weight check: EVIE input starts at weight 160 (vs 16 for
   statistical models); whether that survives contact with real EVIE
   probabilities (1.300 bpb alone, far stronger than any single model
   here) needs the offline test in (1).

## Usage

```
g++ -O2 -std=c++17 -o mixer src/mixer.cpp
./mixer selftest
./mixer compress in out [--no-match] [--no-sse] [--small]
        [--sse-w N] [--mixer-ctx 0|1|2|3] [--lr-shift N] [--w-init N]
        [--rate-bias N] [--evie-probs file.evp]
./mixer decompress in out [--evie-probs file.evp]
python3 bench.py        # enwik9 window benchmarks + ablations
```

Default configuration (all benchmark "full" numbers): match on, SSE **off**
(ablation showed SSE hurt on 5 MB windows; `--sse` re-enables, w=1),
full model set, mixer-ctx=3 (prev byte × bitpos), lr-shift=18,
w-init=16, rate-bias=0. Compiled `-O2`, g++ 13.3, binary 51,536 bytes
(counted program size for Hutter purposes, before any packing).

## Benchmarks

All runs: exact reconstruction verified by SHA-256. Peak RSS 166.8 MB
(children max, includes 10 MB in/out buffers + ~150 MB tables).
Times on this shared VM, single thread.

### Full model, default config, 10 MB windows

| Window | Archive bytes | bpb | Compress | Decompress | mixed3+match | xz-9 |
|---|---:|---:|---:|---:|---:|---:|
| enwik9 @200M | 2,394,635 | 1.916 | 74.4 s | 75.5 s | 2,793,679 / 2.235 | 2,680,312 / 2.144 |
| enwik9 @500M | 806,733 | 0.645 | 60.8 s | 62.1 s | 1,234,922 / 0.988 | 1,007,256 / 0.806 |

The mixer beats mixed3+match by 14.3% (@200M) and 34.7% (@500M), and
xz-9 by 10.7% and 19.9% respectively. @500M is a templated/XML-heavy
window that compresses far better than prose; neither window is
representative of full enwik9 alone. Two-window average: 1.601 bpb.

(With SSE enabled the same windows gave 2,401,345 / 1.921 and
822,152 / 0.658 — SSE hurt on both, hence default off.)

### Ablations, 5 MB slices of the same windows

| Config | @200M bytes / bpb | @500M bytes / bpb |
|---|---:|---:|
| full (SSE on, pre-ablation default) | 1,273,932 / 2.038 | 409,086 / 0.655 |
| no-match (SSE on) | 1,303,829 / 2.086 | 431,831 / 0.691 |
| no-SSE | 1,271,106 / 2.034 | 401,676 / 0.643 |
| small models (orders 0–3 + match + SSE) | 1,421,199 / 2.274 | 511,035 / 0.818 |

Match model is worth ~2.3% (@200M) to ~5.3% (@500M). The full model set
vs small is worth ~10–20%. SSE as implemented is a small net negative
(−0.2% @200M, −1.8% @500M) and is off by default.

### EVIE hook synthetic tests (1 MB @200M slice)

| Input | Archive bytes | bpb | Exact |
|---|---:|---:|---|
| no EVIE input | 269,441 | 2.156 | yes |
| synthetic neutral probs (P=0.5) | 269,441 | 2.156 | yes |
| synthetic oracle probs (P(true bit)=0.9) | 24,106 | 0.193 | yes |

Neutral probs cost exactly nothing (mixer learns/keeps zero effective
contribution); oracle probs show the hook can dominate when the external
predictor is strong. These are plumbing tests, not EVIE results.

### Tuning notes (1 MB @200M slice)

Two bugs found and fixed during bring-up, each worth more than any
parameter: (1) mixer gradient update used floor-shift rounding, biasing
every negative update by −1 (weights collapsed); symmetric rounding
fixed it (3.34 → 2.28 bpb). (2) Match table inserted the current context
before lookup, so the candidate was always the position itself and the
match model never fired; insert-after-lookup fixed it. Also: SSE context
must include bit position, and SSE entries must initialize to bin
centres, not 0.5.

## Honest gap analysis

Counted bytes today: program 51,536 B (×2 under Hutter counting =
103,072 B) + archive. No dictionary, no EVIE weights yet.

Where this stands, honestly:

- Two-window average 1.601 bpb vs cmix-class ~0.886 bpb (fx2 2024,
  full-file) and the <90 MB gate of 0.6194 bpb archive at INT8 EVIE
  weights. Even allowing that these windows may not represent the full
  file, the mixer alone is roughly **0.7 bpb behind cmix-class** and
  **~1.0 bpb behind the gate**. Naive full-file extrapolation of the
  two-window average is ~200 MB archive — better than mixed3+match
  (~229 MB by the same crude method) and xz-9, nowhere near 90 MB.
- EVIE-CE inside will help — it is a 1.300 bpb predictor on held-out
  tail vs this mixer's ~1.6–1.9 on prose windows — but mixing two
  correlated predictors does not subtract their bpbs. A realistic
  EVIE+mixer outcome is plausibly ~1.1–1.3 bpb, still far from 0.619.
  This must be measured with a real EVP1 dump, not assumed.
- The big missing pieces vs cmix, in likely order of value:
  1. Dictionary + text/XML preprocessing (cmix's dictionary alone is a
     large fraction of its enwik9 advantage).
  2. Many more/better context models (cmix uses hundreds: word models
     with hashed word pairs, indirect/context-map models, match models
     at several lengths, run/position models) and multiple mixer/APM
     layers instead of one mixer + optional SSE.
  3. PAQ state-table probability adaptation instead of exponential
     counters.
  4. EVIE-CE trained longer / longer context / distilled, then mixed.
  5. Speed: ~0.13 MB/s here; full enwik9 would take ~2 hours each way
     on this VM. Optimization (or a faster machine) is needed before
     full-file runs are routine.

Verdict: v0.1 is a working cmix-architecture partner that already beats
mixed3+match and xz-9 on both test windows, with the EVIE hook ready.
It is not yet a cmix-class *performer*; the gap is architecture breadth
(dictionary, model count, mixer layers), not a single missing trick.

## Limitations

- Whole input/output held in memory (v0.1); tables ~150 MB, peak RSS
  measured per benchmark. Not streaming.
- Single-threaded, ~0.13 MB/s compress on this VM — two orders of
  magnitude slower than cmix-class entries need for full enwik9 in
  reasonable time, though Hutter has no strict time limit per se
  (decompression must be practical; this needs optimization).
- No dictionary/preprocessing (cmix uses a large English dictionary and
  XML/text transforms — a major part of its advantage on enwik9).
- Model adaptation is exponential-averaging counters, not PAQ state
  tables; mixer is single-layer (cmix stacks multiple mixer/APM layers).
- EVIE integration is a hook + synthetic tests only; no real EVIE
  probabilities have been mixed yet.

## v0.2 — dictionary + XML preprocessing (2026-12-20)

Anthony directed adding dictionary + XML preprocessing. Two reversible
layers in front of the mixer, independently toggleable, plus three
token-aware context models (last token code, code pair, code+prev-class)
that are only enabled when a preprocessing layer is on. Pipeline:
input -> XML layer -> dictionary layer -> mixer (`--dict-first` reverses
layer order; measured worse, see below). Archive v2 header (32 B) stores
layer flags + original/transformed sizes; no-preprocessing archives keep
the v1 header and reproduce v0.1 bytes exactly. Program is now
90,536 B (counted twice = 181,072 B; growth is preprocessing code +
`unordered_map` for the dynamic-dictionary ablation).

**EVIE interaction:** preprocessing changes the byte stream, so EVP1
probabilities must be over the *transformed* stream (count =
transformed size, enforced by the CLI) or preprocessing must be off for
EVIE runs. EVIE trained on raw enwik9 does not match transformed bytes.
Not solved here, by design.

### Dictionary layer (`--dict dict.bin`, builder `build_dict.py`)

Static WRT-style dictionary built **only from the first 100 MB of
enwik9** (benchmark windows at 200/500 MB are disjoint — no leakage).
Candidates: whole words, space+word, word+space, XML tags, entities,
namespace prefixes; greedy selection by estimated saving per dictionary
byte. Codes are **alphabetical, fixed-width 2-byte big-endian** (token =
`0x01` + code; code 0 = literal `0x01`), whole-token boundary enforced
both sides, longest match wins. Variants: `dict-64k.bin` (7,491
entries, 65,535 B), `dict-256k.bin` (28,731 entries, 262,144 B),
`dict-1m.bin` (65,535-entry cap reached, 610,234 B actual).

Counted bytes: dictionary counted twice = 131,070 B (64k) / 524,288 B
(256k) / 1,220,468 B (1m-capped), i.e. amortized over 1 GB:
0.00105 / 0.00419 / 0.00976 bpb. Transformed stream shrinks 31–41%,
but archive gain is far smaller (below) — the mixer already predicted
most spelling redundancy.

Two failed designs measured first, kept as negative evidence:
frequency-ranked varint codes with substring/suffix fragments:
+3.0% (64k) to +4.9% (256k) archive on 5 MB @200M. Dynamic adaptive
word dictionary (`--dyn-dict`, no counted file): +1.6% @200M 5 MB,
-4.1% @500M, net +0.23% over both 5 MB slices — off by default.

### XML/text layer (`--xml`)

Fixed token table in code (counted in program size): 38 most frequent
tokens (wiki markup `[[ ]] {{ }} ==`, entities, `<text>`, common tags,
`http://`, `[[Category:`...) get **single-byte codes** in unused byte
ranges (0x03–0x1D, 0xF5–0xFF; literals escaped `0x02 0x00 b`), the rest
two-byte `0x02` codes; whitespace-run packing. Digit-run BCD packing
(`--xml-numbers`) measured net-negative on both windows and is off by
default.

### Benchmarks v0.2 (SHA-256 exact reconstruction on every run)

10 MB windows, default mixer config otherwise. Peak RSS 201 MB.

| Config | @200M bytes / bpb | @500M bytes / bpb | Pooled bpb | vs v0.1 |
|---|---:|---:|---:|---:|
| v0.1 default | 2,394,635 / 1.916 | 806,733 / 0.645 | 1.281 | — |
| dict-64k | 2,392,044 / 1.914 | 756,803 / 0.605 | 1.260 | -1.64% |
| dict-256k | 2,411,375 / 1.929 | 755,084 / 0.604 | 1.267 | -1.09% |
| xml | 2,359,097 / 1.887 | 784,359 / 0.628 | 1.257 | -1.81% |
| dict-64k + xml | 2,400,601 / 1.921 | 756,340 / 0.605 | 1.263 | -1.39% |

Compress/decompress ~48–76 s per 10 MB window (dictionary layer is
faster: shorter stream). 5 MB-slice ablations in
`results/benchmarks-v02-5mb.json`, 10 MB in
`results/benchmarks-v02-10mb.json` (`bench2.py`).

Findings, honestly:

- **XML layer is the best single addition**: -1.48% @200M, -2.77%
  @500M, no counted dictionary. The token-aware models are essential:
  XML layer without them measured +0.3% @200M; with them -1.59%
  (5 MB slices).
- **Dictionary helps templated text, ~neutral on prose**: dict-64k
  -6.19% @500M but only -0.11% @200M (10 MB). Bigger dictionaries are
  worse on prose (256k: +0.70% @200M) and barely better @500M, so
  64k is the right size of the three. Net counted benefit at full-file
  scale, *if* these windows represented enwik9: ~2.63 MB archive saved
  per GB vs 131 KB counted dictionary — clearly net-positive, but the
  @500M window is stub/template-heavy and likely overstates the gain.
- **Layers do not stack**: dict+xml (-1.39% pooled) is worse than
  either alone. XML-first tokenization breaks dictionary matching and
  vice versa; dict-first order measured much worse @200M 5 MB
  (1,304,661 vs 1,275,989 xml-first, vs 1,250,916 xml alone).
- Recommended configuration today: `--xml` alone; add `--dict
  dict-64k.bin` only if full-file composition resembles @500M more
  than @200M — needs a full-file or multi-window run to decide.

### Gap after v0.2

Pooled two-window 1.257 bpb (xml) vs cmix-class ~0.886 and gate
0.6194. Preprocessing bought ~0.023 bpb pooled — real, but an order of
magnitude smaller than the remaining ~0.37 bpb to cmix-class. Next
levers unchanged in order: many more/better context models + multi-layer
mixing/APM, PAQ state-table adaptation, real EVIE mixing measurement
(EVP1 dump from Colab; note transformed-stream caveat above), EVIE
longer training/context/distillation, speed optimization.
