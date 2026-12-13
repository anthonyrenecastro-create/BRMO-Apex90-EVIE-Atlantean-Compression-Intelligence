#!/usr/bin/env python3
"""Staged enwik8 benchmark for Apex90 native engine.

Dataset must already exist (default ~/workspace/apex90-data/enwik8).
Verifies official MD5/SHA-1 and entrant-standard SHA-256 before running.
Every Apex90 archive is decompressed and SHA-256 compared to its window.
"""
from __future__ import annotations
import argparse, hashlib, json, os, resource, subprocess, sys, time
from pathlib import Path

EXPECTED = {
    "size": 100_000_000,
    "md5": "a1fa5ffddb56f4953e226637dabbb36a",
    "sha1": "57b8363b814821dc9d47aa4d41f58733519076b2",
    "sha256": "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8",
    "zip_sha256": "547994d9980ebed1288380d652999f38a14fe291a6247c157c3d33d4932534bc",
}

def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def run(cmd: list[str]) -> dict:
    start = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if p.returncode != 0:
        raise RuntimeError(f"command failed {cmd}: {p.stdout} {p.stderr}")
    return {"seconds": elapsed, "child_peak_rss_kib_cumulative": rss_kib,
            "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "workspace/apex90-data/enwik8"))
    ap.add_argument("--native", default=str(Path(__file__).resolve().parents[1] / "native/apex90-native"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "evidence/enwik8-benchmark.json"))
    ap.add_argument("--work", default=str(Path.home() / "workspace/apex90-data/bench-work"))
    ap.add_argument("--full", action="store_true", help="include full 100MB runs")
    args = ap.parse_args()
    data, native, out, work = Path(args.data), Path(args.native), Path(args.out), Path(args.work)
    work.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
    checks = {"size": data.stat().st_size, "md5": digest(data, "md5"),
              "sha1": digest(data, "sha1"), "sha256": digest(data, "sha256")}
    for k, v in EXPECTED.items():
        if k in checks and checks[k] != v:
            raise SystemExit(f"dataset {k} mismatch: {checks[k]} != {v}")
    evidence = {"dataset": {"path": str(data), **checks, "expected": EXPECTED},
                "native_binary_bytes": native.stat().st_size,
                "native_binary_sha256": digest(native, "sha256"), "runs": []}
    mib = 1024 * 1024
    stages = []
    for off in (0, 25_000_000, 50_000_000, 75_000_000):
        stages.append((f"1MiB@{off}", off, mib, ["order3", "mixed", "mixed+match"]))
    for off in (0, 50_000_000):
        stages.append((f"10MiB@{off}", off, 10 * mib, ["order3", "mixed", "mixed+match"]))
    stages.append(("50MiB@0", 0, 50 * mib, ["order3", "mixed"]))
    stages.append(("50MB@50000000", 50_000_000, 50_000_000, ["order3", "mixed"]))
    if args.full:
        stages.append(("full100MB", 0, 100_000_000, ["order3", "mixed", "mixed+match"]))
    raw = data.read_bytes()
    for label, off, size, configs in stages:
        window = raw[off:off + size]
        wpath = work / f"{label.replace('@','_')}.bin"; wpath.write_bytes(window)
        whash = hashlib.sha256(window).hexdigest()
        for cfg in configs:
            model = cfg.replace("+match", ""); match = cfg.endswith("+match")
            apx = work / f"{label.replace('@','_')}-{cfg}.apx"
            restored = work / f"{label.replace('@','_')}-{cfg}.out"
            c = run([str(native), "compress", str(wpath), str(apx), "--model", model,
                     "--match" if match else "--no-match"])
            d = run([str(native), "decompress", str(apx), str(restored)])
            rhash = digest(restored, "sha256")
            rec = {"stage": label, "offset": off, "original_bytes": size,
                   "window_sha256": whash, "config": cfg,
                   "archive_bytes": apx.stat().st_size,
                   "bits_per_byte": apx.stat().st_size * 8 / size,
                   "compress_seconds": c["seconds"], "decompress_seconds": d["seconds"],
                   "child_peak_rss_kib_cumulative": max(c["child_peak_rss_kib_cumulative"], d["child_peak_rss_kib_cumulative"]),
                   "restored_sha256": rhash, "exact": rhash == whash,
                   "compress_stdout": c["stdout"]}
            evidence["runs"].append(rec); out.write_text(json.dumps(evidence, indent=2))
            print(json.dumps(rec), flush=True)
            if not rec["exact"]:
                raise SystemExit(f"exact reconstruction failed: {label} {cfg}")
            apx.unlink(); restored.unlink()
        # references on same window
        for name, cmd in [("xz-9", ["xz", "-9", "-c", str(wpath)]),
                          ("gzip-9", ["gzip", "-9", "-c", str(wpath)])]:
            start = time.perf_counter()
            p = subprocess.run(cmd, capture_output=True)
            elapsed = time.perf_counter() - start
            if p.returncode != 0:
                continue
            rec = {"stage": label, "offset": off, "original_bytes": size,
                   "window_sha256": whash, "config": name,
                   "archive_bytes": len(p.stdout),
                   "bits_per_byte": len(p.stdout) * 8 / size,
                   "compress_seconds": elapsed, "exact": None,
                   "note": "reference size only; decompression not timed"}
            evidence["runs"].append(rec); out.write_text(json.dumps(evidence, indent=2))
            print(json.dumps(rec), flush=True)
        wpath.unlink()
    print(f"evidence written to {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
