#!/usr/bin/env python3
"""Build Apex90 dictionary (WRT-style) from a disjoint training region.

Training region: first 100 MB of enwik9 (benchmark windows are at
200 MB and 500 MB, so no overlap / no leakage).
Candidates: words, space+word, word+space, XML tags, entities,
namespace prefixes (Word:), word suffixes.  Selection: greedy by
estimated raw saving per dictionary byte; codes assigned by count
(top entries get shorter varint codes).
Output format APXD: magic, u32le count, then per entry u8 len + bytes,
in code order (entry i has code i+1; code 0 = literal escape).
"""
import re, struct, sys
from collections import Counter

ENWIK9 = "/home/hatch/workspace/bmro-hybrid-nnnc/run/enwik9"
TRAIN_BYTES = 100_000_000

def count_candidates(data: bytes) -> Counter:
    c = Counter()
    # words (allow internal apostrophe), len>=3
    for m in re.finditer(rb"[A-Za-z]{2,}(?:'[A-Za-z]+)?", data):
        w = m.group()
        if len(w) >= 3:
            c[w] += 1
    # space+word and word+space, len>=4 total
    for m in re.finditer(rb" [A-Za-z]{3,}", data):
        c[m.group()] += 1
    for m in re.finditer(rb"[A-Za-z]{3,} ", data):
        c[m.group()] += 1
    # XML tags and entities
    for m in re.finditer(rb"</?[A-Za-z][A-Za-z0-9_]* ?/?>", data):
        c[m.group()] += 1
    for m in re.finditer(rb"&[A-Za-z]+;|&#[0-9]+;", data):
        c[m.group()] += 1
    # namespace / scheme prefixes
    for m in re.finditer(rb"[A-Za-z]{3,}://|[A-Za-z]{3,}:", data):
        c[m.group()] += 1
    # v0.2 iteration: NO suffix/substring fragments. Fragmenting words
    # destroyed spelling structure and hurt (+3-5% archive, measured).
    # Whole tokens only; boundary enforced in the codec.
    return c

def token_len(rank: int) -> int:
    # escape byte + LEB128(code=rank+1)
    code = rank + 1
    if code < 128: return 2
    if code < 16384: return 3
    return 4

def select(cands: Counter, budget: int):
    # Estimated raw saving over the 100MB training region if every
    # occurrence were replaced (upper bound; greedy overlap ignored).
    # Density = saving / dictionary bytes (len+1).  Assume token cost 3
    # during selection; exact token cost applied after ranking.
    items = []
    for w, n in cands.items():
        if len(w) < 3 or len(w) > 48:
            continue
        saving = n * max(0, len(w) - 3)
        if saving <= 0:
            continue
        items.append((saving / (len(w) + 1), saving, n, w))
    items.sort(reverse=True)
    chosen, used = [], 8  # header
    for dens, saving, n, w in items:
        cost = len(w) + 1
        if used + cost > budget:
            continue
        chosen.append((n, w))
        used += cost
    # Assign codes ALPHABETICALLY with fixed-width big-endian codes:
    # code prefix bytes then correlate with spelling, so context models
    # generalize across similar words. Frequency-ranked varint codes
    # measured +3-5% archive (v0.2 first attempt) and were abandoned.
    # Token = escape + 2 code bytes (dict capped at 65535 entries).
    chosen = [(n, w) for n, w in chosen if len(w) > 3]
    chosen.sort(key=lambda x: x[1])
    return chosen[:65535], used

def write_dict(path, entries):
    out = bytearray(b"APXD") + struct.pack("<I", len(entries))
    for n, w in entries:
        out.append(len(w)); out += w
    with open(path, "wb") as f:
        f.write(out)
    return len(out)

def main():
    with open(ENWIK9, "rb") as f:
        data = f.read(TRAIN_BYTES)
    print(f"training region: first {len(data)} bytes of enwik9")
    cands = count_candidates(data)
    print(f"candidates: {len(cands)}")
    for budget, name in [(64*1024, "dict-64k.bin"), (256*1024, "dict-256k.bin"),
                         (1024*1024, "dict-1m.bin")]:
        entries, used = select(cands, budget)
        size = write_dict(name, entries)
        # estimated raw saving on training region, scaled to 1GB
        est100 = sum(n * (len(w) - 3) for n, w in entries)
        print(f"{name}: entries={len(entries)} file={size} B counted-twice={2*size} B "
              f"est.raw-saving/100MB={est100} B  x10={est100*10} B/GB "
              f"amortized counted cost={2*size/1e9*8:.5f} bpb")
        print("  top:", [w.decode('latin1') for n, w in entries[:15]])

if __name__ == "__main__":
    main()
