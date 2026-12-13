#!/usr/bin/env python3
"""Benchmark apex90-native on generated local samples only. No downloads.

Samples are the same deterministic generated samples as the Python v0
prototype benchmark (benchmarks/benchmark.py), plus larger 1 MiB variants
for speed. Python v0 comparison numbers are read from
evidence/prototype-v0-evidence.json when the sample hashes match (those
times include tracemalloc overhead and are not apples-to-apples).
zlib-9 is a reference control only.

Writes ../evidence/native-v1-evidence.json and BENCHMARKS_NATIVE.md.
Run native/build.sh first.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import benchmark as pybench  # noqa: E402  (sample generators only)

BIN = os.environ.get(
    "APEX90_NATIVE",
    os.path.join(HERE, "apex90-native.exe" if os.name == "nt"
                 else "apex90-native"))

CONFIGS = [
    ("order2", ["--model", "order2", "--no-match"]),
    ("order3", ["--model", "order3", "--no-match"]),
    ("mixed2", ["--model", "mixed2", "--no-match"]),
    ("mixed3", ["--model", "mixed3", "--no-match"]),
    ("mixed", ["--model", "mixed", "--no-match"]),
    ("mixed+match", ["--model", "mixed", "--match"]),
]

# Wrapper: time one child run and report its peak RSS (ru_maxrss of
# terminated children; KiB on Linux, bytes on macOS).
WRAPPER = r"""
import resource, subprocess, sys, time
start = time.perf_counter()
result = subprocess.run(sys.argv[1:], capture_output=True)
elapsed = time.perf_counter() - start
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
sys.stdout.write(f"{elapsed:.6f} {rss} {result.returncode}\n")
sys.stderr.write(result.stderr.decode(errors="replace"))
"""


def run_timed(args, repeats):
    best = None
    peak_rss = 0
    for _ in range(repeats):
        result = subprocess.run([sys.executable, "-c", WRAPPER, BIN, *args],
                                capture_output=True, text=True)
        elapsed_s, rss_s, rc_s = result.stdout.split()
        if int(rc_s) != 0:
            raise RuntimeError(f"{args} failed: {result.stderr}")
        elapsed = float(elapsed_s)
        rss = int(rss_s)
        if sys.platform == "darwin":
            rss //= 1024
        peak_rss = max(peak_rss, rss)
        best = elapsed if best is None else min(best, elapsed)
    return best, peak_rss


def bench_sample(name, data, repeats, tmp):
    src = os.path.join(tmp, name + ".bin")
    with open(src, "wb") as fh:
        fh.write(data)
    entry = {
        "original_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "zlib9_bytes": len(zlib.compress(data, 9)),
        "configs": {},
    }
    for config_name, opts in CONFIGS:
        arc = os.path.join(tmp, name + ".apx")
        out = os.path.join(tmp, name + ".out")
        compress_s, compress_rss = run_timed(
            ["compress", src, arc, *opts], repeats)
        with open(arc, "rb") as fh:
            archive = fh.read()
        decompress_s, decompress_rss = run_timed(
            ["decompress", arc, out], repeats)
        with open(out, "rb") as fh:
            restored = fh.read()
        verified = (restored == data and
                    hashlib.sha256(restored).digest() ==
                    hashlib.sha256(data).digest())
        assert verified, (name, config_name)
        # Stored blocks: type byte 0 at each block header.
        stored_blocks = 0
        blocks = 0
        pos = 47
        covered = 0
        while covered < len(data):
            block_len = int.from_bytes(archive[pos + 1:pos + 5], "big")
            payload_len = int.from_bytes(archive[pos + 5:pos + 9], "big")
            if archive[pos] == 0:
                stored_blocks += 1
            blocks += 1
            covered += block_len
            pos += 9 + payload_len
        entry["configs"][config_name] = {
            "archive_bytes": len(archive),
            "bits_per_byte_total": round(8 * len(archive) / len(data), 4)
            if data else 0,
            "ratio_total": round(len(data) / len(archive), 4),
            "compress_seconds_best": round(compress_s, 4),
            "decompress_seconds_best": round(decompress_s, 4),
            "compress_peak_rss_kib": compress_rss,
            "decompress_peak_rss_kib": decompress_rss,
            "blocks": blocks,
            "stored_blocks": stored_blocks,
            "sha256_verified": verified,
        }
        r = entry["configs"][config_name]
        print(f"{name:22s} {config_name:12s} {len(data):8d} -> "
              f"{len(archive):8d} bytes ({r['bits_per_byte_total']:.3f} bpb, "
              f"{compress_s * 1000:.1f} ms compress, "
              f"{decompress_s * 1000:.1f} ms decompress)")
    return entry


def main() -> int:
    if not os.path.exists(BIN):
        print(f"binary not built: {BIN} (run native/build.sh first)",
              file=sys.stderr)
        return 1
    samples = pybench.make_samples()
    large = {
        "synthetic_xml_1m": pybench.synthetic_xml(1 << 20),
        "repetitive_text_1m": pybench.repetitive_text(1 << 20),
        "random_bytes_256k": bytes(
            random.Random(99).randrange(256) for _ in range(1 << 18)),
    }
    # Fix random generation: one RNG stream, not reseeded per byte.
    rng = random.Random(99)
    large["random_bytes_256k"] = bytes(rng.randrange(256)
                                       for _ in range(1 << 18))

    evidence = {
        "engine": "apex90-native-v1",
        "format_version": 2,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable_bytes": os.path.getsize(BIN),
        "header_bytes": 47,
        "block_header_bytes": 9,
        "note": ("Generated local samples only; no enwik9 download. "
                 "Archive sizes include the 47-byte header (with SHA-256) "
                 "and 9-byte block headers. Times are best-of-repeats "
                 "wall time including process startup and the compressor's "
                 "internal round-trip self-check. Peak RSS is the child "
                 "process ru_maxrss. zlib-9 is a reference control only."),
        "samples": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in samples.items():
            evidence["samples"][name] = bench_sample(name, data, 5, tmp)
        for name, data in large.items():
            evidence["samples"][name] = bench_sample(name, data, 3, tmp)

    # Python v0 comparison from recorded evidence, hash-checked.
    py_evidence_path = os.path.join(ROOT, "evidence",
                                    "prototype-v0-evidence.json")
    py_samples = {}
    if os.path.exists(py_evidence_path):
        with open(py_evidence_path, encoding="utf-8") as fh:
            py_samples = json.load(fh).get("samples", {})
    for name, entry in evidence["samples"].items():
        py = py_samples.get(name)
        if py and py.get("sha256") == entry["sha256"]:
            entry["python_v0"] = {
                cfg: {
                    "archive_bytes": py["configs"][cfg]["archive_bytes"],
                    "compress_seconds": py["configs"][cfg]
                    ["compress_seconds"],
                }
                for cfg in ("order2", "mixed", "mixed+match")
                if cfg in py["configs"]
            }

    evidence_path = os.path.join(ROOT, "evidence", "native-v1-evidence.json")
    with open(evidence_path, "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2)
        fh.write("\n")

    lines = [
        "# Apex90 native v1 — benchmark evidence",
        "",
        f"C++17 single executable ({evidence['executable_bytes']} bytes) on "
        f"{evidence['platform']}. Generated local samples only; no enwik9 "
        "download. Archive sizes include the 47-byte header (magic, "
        "version, model, flags, original length, SHA-256) and 9-byte "
        "block headers; bpb is bits per original byte on the total "
        "archive. Times are best-of-repeats wall time including process "
        "startup and the compressor's internal exact round-trip "
        "self-check. Peak RSS is child-process ru_maxrss. zlib-9 is a "
        "reference control only. Python v0 sizes/times are from "
        "`evidence/prototype-v0-evidence.json` (hash-matched samples; "
        "Python times include tracemalloc overhead, not apples-to-apples).",
        "",
    ]
    for name, entry in evidence["samples"].items():
        lines.append(f"## {name} — {entry['original_bytes']} bytes "
                     f"(zlib-9 reference: {entry['zlib9_bytes']} bytes)")
        lines.append("")
        lines.append("| Config | Archive | bpb | Compress ms | "
                     "Decompress ms | Peak RSS KiB (c/d) | Stored blocks | "
                     "SHA-256 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|:--:|")
        for config_name, r in entry["configs"].items():
            lines.append(
                f"| {config_name} | {r['archive_bytes']} | "
                f"{r['bits_per_byte_total']:.3f} | "
                f"{r['compress_seconds_best'] * 1000:.1f} | "
                f"{r['decompress_seconds_best'] * 1000:.1f} | "
                f"{r['compress_peak_rss_kib']} / "
                f"{r['decompress_peak_rss_kib']} | "
                f"{r['stored_blocks']}/{r['blocks']} | "
                f"{'OK' if r['sha256_verified'] else 'FAIL'} |")
        if "python_v0" in entry:
            py = entry["python_v0"]
            lines.append("")
            lines.append(
                "Python v0 comparison (archive bytes, compress s): " +
                "; ".join(
                    f"{cfg} {v['archive_bytes']} B, "
                    f"{v['compress_seconds']:.2f} s"
                    for cfg, v in py.items()) + ".")
        lines.append("")
    with open(os.path.join(HERE, "BENCHMARKS_NATIVE.md"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("wrote evidence/native-v1-evidence.json and "
          "native/BENCHMARKS_NATIVE.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
