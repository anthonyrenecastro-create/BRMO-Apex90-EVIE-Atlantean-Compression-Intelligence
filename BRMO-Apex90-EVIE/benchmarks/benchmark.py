#!/usr/bin/env python3
"""Benchmark the Apex90 prototype on generated local samples only.

No downloads. Samples are deterministic (seeded) synthetic XML, repetitive
text, random bytes, multilingual text, and a small text. For each sample and
configuration we record exact archive/payload sizes, bits per original byte,
compress/decompress wall time, tracemalloc peak during compression, and
SHA-256 round-trip verification. Writes evidence.json and BENCHMARKS.md
next to this script.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import time
import tracemalloc
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "brmo"))

import apex90

CONFIGS = [
    ("order0", apex90.MODEL_ORDER0, False),
    ("order1", apex90.MODEL_ORDER1, False),
    ("order2", apex90.MODEL_ORDER2, False),
    ("mixed", apex90.MODEL_MIXED, False),
    ("order2+match", apex90.MODEL_ORDER2, True),
    ("mixed+match", apex90.MODEL_MIXED, True),
]

WORDS = ("the of and a to in is you that it he was for on are as with his "
         "they I at be this have from or one had by word but not what all "
         "were we when your can said there use an each which she do how "
         "their if will up other about out many then them these so some "
         "her would make like him into time has look two more write go "
         "see number no way could people my than first water been call "
         "who oil its now find long down day did get come made may part "
         "compression entropy prediction context model archive").split()


def synthetic_xml(target: int = 32768) -> bytes:
    rng = random.Random(101)
    parts = ['<?xml version="1.0" encoding="UTF-8"?>\n<mediawiki>\n']
    size = len(parts[0])
    page = 0
    while size < target:
        page += 1
        title = " ".join(rng.choice(WORDS) for _ in range(3)).title()
        body = " ".join(rng.choice(WORDS) for _ in range(120))
        chunk = (f"<page>\n<title>{title}</title>\n<id>{100000 + page}</id>\n"
                 f"<revision><timestamp>2026-12-{(page % 28) + 1:02d}T"
                 f"{page % 24:02d}:00:00Z</timestamp>\n"
                 f"<text xml:space=\"preserve\">== {title} ==\n{body} "
                 f"[[Category:{rng.choice(WORDS).title()}]] "
                 f"&lt;ref&gt;{rng.choice(WORDS)}&lt;/ref&gt;</text>\n"
                 f"</revision>\n</page>\n")
        parts.append(chunk)
        size += len(chunk)
    parts.append("</mediawiki>\n")
    return "".join(parts).encode("utf-8")


def repetitive_text(target: int = 32768) -> bytes:
    sentence = (b"The quick brown fox jumps over the lazy dog. "
                b"Pack my box with five dozen liquor jugs. ")
    return (sentence * (target // len(sentence) + 1))[:target]


def random_bytes(target: int = 8192) -> bytes:
    rng = random.Random(20261212)
    return bytes(rng.randrange(256) for _ in range(target))


def multilingual_text(target: int = 16384) -> bytes:
    phrases = [
        "La compresión sin pérdida preserva cada byte original. ",
        "Die verlustfreie Kompression bewahrt jedes Byte. ",
        "La compression sans perte préserve chaque octet. ",
        "Сжатие без потерь сохраняет каждый байт. ",
        "无损压缩保留每一个原始字节。",
        "ロスレス圧縮はすべてのバイトを保持します。",
        "A compressão sem perdas preserva cada byte. ",
        "Lossless compression preserves every original byte. ",
    ]
    rng = random.Random(77)
    out = []
    size = 0
    while size < target:
        phrase = rng.choice(phrases)
        out.append(phrase)
        size += len(phrase.encode("utf-8"))
    return "".join(out).encode("utf-8")


def small_text() -> bytes:
    return (b"Apex90 prototype note: every predictor must justify its cost, "
            b"every archive must reconstruct exactly, and every byte "
            b"counts. " * 8)


def make_samples() -> dict[str, bytes]:
    return {
        "synthetic_xml": synthetic_xml(),
        "repetitive_text": repetitive_text(),
        "random_bytes": random_bytes(),
        "multilingual_text": multilingual_text(),
        "small_text": small_text(),
    }


def bench_one(data: bytes, model_id: int, use_match: bool) -> dict:
    tracemalloc.start()
    start = time.perf_counter()
    archive = apex90.compress(data, model_id, use_match)
    compress_s = time.perf_counter() - start
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    start = time.perf_counter()
    restored = apex90.decompress(archive)
    decompress_s = time.perf_counter() - start

    payload = len(archive) - apex90.HEADER_SIZE
    return {
        "archive_bytes": len(archive),
        "payload_bytes": payload,
        "header_bytes": apex90.HEADER_SIZE,
        "bits_per_byte_total": round(8 * len(archive) / len(data), 4),
        "bits_per_byte_payload": round(8 * payload / len(data), 4),
        "ratio_total": round(len(data) / len(archive), 4),
        "compress_seconds": round(compress_s, 4),
        "decompress_seconds": round(decompress_s, 4),
        "compress_peak_traced_bytes": peak,
        "sha256_verified": restored == data and
        hashlib.sha256(restored).digest() == hashlib.sha256(data).digest(),
    }


def main() -> int:
    samples = make_samples()
    evidence = {
        "prototype": "apex90-prototype-v0",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "header_bytes": apex90.HEADER_SIZE,
        "note": ("Generated local samples only; no enwik9 download. "
                 "Times include tracemalloc overhead during compression. "
                 "zlib-9 shown as a reference control, not a competitor."),
        "samples": {},
    }
    for name, data in samples.items():
        entry = {
            "original_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "zlib9_bytes": len(zlib.compress(data, 9)),
            "configs": {},
        }
        for config_name, model_id, use_match in CONFIGS:
            result = bench_one(data, model_id, use_match)
            assert result["sha256_verified"], (name, config_name)
            entry["configs"][config_name] = result
            print(f"{name:18s} {config_name:14s} {len(data):6d} -> "
                  f"{result['archive_bytes']:6d} bytes "
                  f"({result['bits_per_byte_total']:.3f} bpb total, "
                  f"{result['compress_seconds']:.2f}s compress)")
        evidence["samples"][name] = entry

    with open(os.path.join(HERE, "evidence.json"), "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2)
        fh.write("\n")

    lines = [
        "# Apex90 prototype v0 — benchmark evidence",
        "",
        f"Python {evidence['python']} on {evidence['platform']}. "
        "Generated local samples only; no enwik9 download. "
        f"Archive header is {apex90.HEADER_SIZE} bytes (magic, version, "
        "model, flags, original length, SHA-256) and is included in "
        "\"archive\" sizes and total bpb. Compression times include "
        "tracemalloc overhead. zlib-9 is a reference control only.",
        "",
    ]
    for name, entry in evidence["samples"].items():
        lines.append(f"## {name} — {entry['original_bytes']} bytes "
                     f"(zlib-9 reference: {entry['zlib9_bytes']} bytes)")
        lines.append("")
        lines.append("| Config | Archive | Payload | bpb (total) | "
                     "bpb (payload) | Compress s | Decompress s | "
                     "Peak traced KiB | SHA-256 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:--:|")
        for config_name, r in entry["configs"].items():
            lines.append(
                f"| {config_name} | {r['archive_bytes']} | "
                f"{r['payload_bytes']} | {r['bits_per_byte_total']:.3f} | "
                f"{r['bits_per_byte_payload']:.3f} | "
                f"{r['compress_seconds']:.3f} | "
                f"{r['decompress_seconds']:.3f} | "
                f"{r['compress_peak_traced_bytes'] / 1024:.0f} | "
                f"{'OK' if r['sha256_verified'] else 'FAIL'} |")
        lines.append("")
    with open(os.path.join(HERE, "BENCHMARKS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("wrote evidence.json and BENCHMARKS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
