#!/usr/bin/env python3
"""Benchmark apex90-native on generated samples and real local corpora.

No downloads. Generated samples are the deterministic samples from the
Python v0 prototype benchmark (benchmarks/benchmark.py), plus 1 MiB
variants. Real corpora are assembled at run time from this staging tree's
text/code files (docs, src, native, training, tests, benchmarks; evidence
and this benchmark's own output excluded), concatenated in sorted path
order with a newline separator, and split into disjoint 64 KiB windows.
The file manifest (path, bytes, SHA-256) and every window hash are
recorded in the evidence JSON, so a run is reproducible from the tree.

Configs: order3, mixed, mixed+match, plus zlib-9 and xz-9 (lzma preset 9)
reference controls. Every cell verifies exact SHA-256 reconstruction.
Archive sizes include the 47-byte header and 9-byte block headers.
Compress times include process startup and the compressor's streaming
decode-verify pass. Peak RSS is child-process ru_maxrss.

Writes ../evidence/native-v2-evidence.json and BENCHMARKS_NATIVE.md.
Run native/build.sh first.
"""
from __future__ import annotations

import hashlib
import json
import lzma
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
    ("order3", ["--model", "order3", "--no-match"]),
    ("mixed", ["--model", "mixed", "--no-match"]),
    ("mixed+match", ["--model", "mixed", "--match"]),
]

TEXT_EXTS = {".py", ".md", ".cpp", ".h", ".sh", ".ps1", ".json", ".txt",
             ".toml", ".yml", ".yaml"}

# Wrapper: time one child run and report its peak RSS (ru_maxrss of
# terminated children; KiB on Linux, bytes on macOS). Also forwards the
# child's stdout so compress stats can be parsed.
WRAPPER = r"""
import resource, subprocess, sys, time
start = time.perf_counter()
result = subprocess.run(sys.argv[1:], capture_output=True)
elapsed = time.perf_counter() - start
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
sys.stdout.write(f"{elapsed:.6f} {rss} {result.returncode}\n")
sys.stdout.write(result.stdout.decode(errors="replace"))
sys.stderr.write(result.stderr.decode(errors="replace"))
"""

# Reference compressors run in a child python process so timing/RSS are
# measured the same way as the native binary.
REF_WRAPPER = r"""
import lzma, resource, sys, time, zlib
kind, src_path, arc_path = sys.argv[1], sys.argv[2], sys.argv[3]
data = open(src_path, "rb").read()
start = time.perf_counter()
if kind == "zlib9":
    archive = zlib.compress(data, 9)
else:
    archive = lzma.compress(data, preset=9)
elapsed = time.perf_counter() - start
open(arc_path, "wb").write(archive)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
sys.stdout.write(f"{elapsed:.6f} {rss} 0\n")
"""


def run_timed(argv, repeats):
    best = None
    peak_rss = 0
    stdout = ""
    for _ in range(repeats):
        result = subprocess.run([sys.executable, "-c", WRAPPER, *argv],
                                capture_output=True, text=True)
        first, _, rest = result.stdout.partition("\n")
        elapsed_s, rss_s, rc_s = first.split()
        if int(rc_s) != 0:
            raise RuntimeError(f"{argv} failed: {result.stderr}")
        elapsed = float(elapsed_s)
        rss = int(rss_s)
        if sys.platform == "darwin":
            rss //= 1024
        peak_rss = max(peak_rss, rss)
        best = elapsed if best is None else min(best, elapsed)
        stdout = rest
    return best, peak_rss, stdout


def parse_stats(stdout):
    stats = {}
    if "(" in stdout:
        for part in stdout.split("(", 1)[1].rstrip(")\n").split(", "):
            if "=" in part:
                key, value = part.split("=", 1)
                if value.isdigit():
                    stats[key] = int(value)
    return stats


def bench_reference(kind, data, repeats, tmp, name):
    src = os.path.join(tmp, name + ".bin")
    arc = os.path.join(tmp, name + "." + kind)
    best = None
    peak_rss = 0
    for _ in range(repeats):
        result = subprocess.run(
            [sys.executable, "-c", REF_WRAPPER, kind, src, arc],
            capture_output=True, text=True)
        elapsed_s, rss_s, rc_s = result.stdout.split()
        if int(rc_s) != 0:
            raise RuntimeError(f"{kind} failed: {result.stderr}")
        rss = int(rss_s)
        if sys.platform == "darwin":
            rss //= 1024
        peak_rss = max(peak_rss, rss)
        elapsed = float(elapsed_s)
        best = elapsed if best is None else min(best, elapsed)
    with open(arc, "rb") as fh:
        archive = fh.read()
    restored = (zlib.decompress(archive) if kind == "zlib9"
                else lzma.decompress(archive))
    verified = (restored == data and
                hashlib.sha256(restored).digest() ==
                hashlib.sha256(data).digest())
    assert verified, (name, kind)
    return {
        "archive_bytes": len(archive),
        "bits_per_byte_total": round(8 * len(archive) / len(data), 4)
        if data else 0,
        "compress_seconds_best": round(best, 4),
        "compress_peak_rss_kib": peak_rss,
        "sha256_verified": verified,
    }


def bench_sample(name, data, repeats, tmp):
    src = os.path.join(tmp, name + ".bin")
    with open(src, "wb") as fh:
        fh.write(data)
    entry = {
        "original_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "configs": {},
        "references": {},
    }
    for kind in ("zlib9", "xz9"):
        entry["references"][kind] = bench_reference(
            kind, data, repeats, tmp, name)
    for config_name, opts in CONFIGS:
        arc = os.path.join(tmp, name + ".apx")
        out = os.path.join(tmp, name + ".out")
        compress_s, compress_rss, stdout = run_timed(
            [BIN, "compress", src, arc, *opts], repeats)
        with open(arc, "rb") as fh:
            archive = fh.read()
        decompress_s, decompress_rss, _ = run_timed(
            [BIN, "decompress", arc, out], repeats)
        with open(out, "rb") as fh:
            restored = fh.read()
        verified = (restored == data and
                    hashlib.sha256(restored).digest() ==
                    hashlib.sha256(data).digest())
        assert verified, (name, config_name)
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
        stats = parse_stats(stdout)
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
            "order2_contexts": stats.get("order2_contexts"),
            "order3_contexts": stats.get("order3_contexts"),
            "word_contexts": stats.get("word_contexts"),
            "prune_events": stats.get("prune_events"),
            "contexts_evicted": stats.get("contexts_evicted"),
            "sha256_verified": verified,
        }
        r = entry["configs"][config_name]
        print(f"{name:22s} {config_name:12s} {len(data):8d} -> "
              f"{len(archive):8d} bytes ({r['bits_per_byte_total']:.3f} bpb, "
              f"{compress_s * 1000:.1f} ms compress, "
              f"{decompress_s * 1000:.1f} ms decompress, "
              f"RSS {compress_rss}/{decompress_rss} KiB)")
    for kind, r in entry["references"].items():
        print(f"{name:22s} {kind:12s} {len(data):8d} -> "
              f"{r['archive_bytes']:8d} bytes "
              f"({r['bits_per_byte_total']:.3f} bpb, "
              f"{r['compress_seconds_best'] * 1000:.1f} ms compress)")
    return entry


def assemble_real_corpus():
    """Concatenate staging text/code files in sorted path order."""
    manifest = []
    parts = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d != "evidence")
        for filename in sorted(filenames):
            path = os.path.join(dirpath, filename)
            rel = os.path.relpath(path, ROOT)
            if os.path.splitext(filename)[1] not in TEXT_EXTS:
                continue
            if rel in (os.path.join("native", "BENCHMARKS_NATIVE.md"),
                       os.path.join("native", "README.md")):
                continue  # benchmark output docs; keep corpus stable
            with open(path, "rb") as fh:
                data = fh.read()
            manifest.append({
                "path": rel,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            })
            parts.append(data)
    corpus = b"\n".join(parts)
    return corpus, manifest


def main() -> int:
    if not os.path.exists(BIN):
        print(f"binary not built: {BIN} (run native/build.sh first)",
              file=sys.stderr)
        return 1
    samples = pybench.make_samples()
    rng = random.Random(99)
    large = {
        "synthetic_xml_1m": pybench.synthetic_xml(1 << 20),
        "repetitive_text_1m": pybench.repetitive_text(1 << 20),
        "random_bytes_256k": bytes(rng.randrange(256)
                                   for _ in range(1 << 18)),
    }
    corpus, manifest = assemble_real_corpus()
    window = 65536
    real = {}
    for i in range(0, len(corpus), window):
        real[f"real_text_code_w{i // window + 1}"] = corpus[i:i + window]

    evidence = {
        "engine": "apex90-native-v2",
        "format_version": 3,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable_bytes": os.path.getsize(BIN),
        "header_bytes": 47,
        "block_header_bytes": 9,
        "context_caps": {"order2": 12288, "order3": 49152, "word": 12288},
        "note": ("Generated samples plus real local text/code corpora "
                 "assembled from the staging tree (disjoint 64 KiB "
                 "windows, manifest below); no downloads, no enwik9. "
                 "Archive sizes include the 47-byte header (with SHA-256) "
                 "and 9-byte block headers. Times are best-of-repeats "
                 "wall time including process startup and the "
                 "compressor's streaming decode-verify pass. Peak RSS is "
                 "the child process ru_maxrss. zlib-9/xz-9 (lzma preset "
                 "9) are reference controls only."),
        "real_corpus": {
            "assembly": ("staging text/code files sorted by relative path, "
                         "newline-joined; evidence/ and "
                         "native/BENCHMARKS_NATIVE.md and native/README.md excluded"),
            "total_bytes": len(corpus),
            "sha256": hashlib.sha256(corpus).hexdigest(),
            "window_bytes": window,
            "files": manifest,
        },
        "samples": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in samples.items():
            evidence["samples"][name] = bench_sample(name, data, 3, tmp)
        for name, data in large.items():
            evidence["samples"][name] = bench_sample(name, data, 2, tmp)
        for name, data in real.items():
            evidence["samples"][name] = bench_sample(name, data, 2, tmp)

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

    evidence_path = os.path.join(ROOT, "evidence", "native-v2-evidence.json")
    with open(evidence_path, "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2)
        fh.write("\n")

    lines = [
        "# Apex90 native v2 — benchmark evidence",
        "",
        f"C++17 single executable ({evidence['executable_bytes']} bytes) on "
        f"{evidence['platform']}. Generated samples plus real local "
        "text/code corpora assembled from the staging tree (disjoint "
        "64 KiB windows; file manifest and hashes in "
        "`evidence/native-v2-evidence.json`); no downloads, no enwik9. "
        "Archive sizes include the 47-byte header (magic, version, model, "
        "flags, original length, SHA-256) and 9-byte block headers; bpb "
        "is bits per original byte on the total archive. Times are "
        "best-of-repeats wall time including process startup and the "
        "compressor's streaming decode-verify pass. Peak RSS is "
        "child-process ru_maxrss. zlib-9/xz-9 (lzma preset 9) are "
        "reference controls only. Context tables are bounded "
        "(order2/order3/word caps 12288/49152/12288) with deterministic "
        "renormalization/pruning; prune counts are per compress run.",
        "",
        f"Real corpus: {len(corpus)} bytes, "
        f"{len(manifest)} files, SHA-256 "
        f"`{evidence['real_corpus']['sha256']}`.",
        "",
    ]
    for name, entry in evidence["samples"].items():
        lines.append(f"## {name} — {entry['original_bytes']} bytes "
                     f"(SHA-256 `{entry['sha256'][:16]}…`)")
        lines.append("")
        lines.append("| Config | Archive | bpb | Compress ms | "
                     "Decompress ms | Peak RSS KiB (c/d) | Stored | "
                     "Prunes | SHA-256 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:--:|")
        for config_name, r in entry["configs"].items():
            lines.append(
                f"| {config_name} | {r['archive_bytes']} | "
                f"{r['bits_per_byte_total']:.3f} | "
                f"{r['compress_seconds_best'] * 1000:.1f} | "
                f"{r['decompress_seconds_best'] * 1000:.1f} | "
                f"{r['compress_peak_rss_kib']} / "
                f"{r['decompress_peak_rss_kib']} | "
                f"{r['stored_blocks']}/{r['blocks']} | "
                f"{r['prune_events']} | "
                f"{'OK' if r['sha256_verified'] else 'FAIL'} |")
        for kind, r in entry["references"].items():
            label = "zlib-9" if kind == "zlib9" else "xz-9"
            lines.append(
                f"| {label} (ref) | {r['archive_bytes']} | "
                f"{r['bits_per_byte_total']:.3f} | "
                f"{r['compress_seconds_best'] * 1000:.1f} | — | "
                f"{r['compress_peak_rss_kib']} / — | — | — | "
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
    print("wrote evidence/native-v2-evidence.json and "
          "native/BENCHMARKS_NATIVE.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
