#!/usr/bin/env python3
"""Benchmark mixer on enwik9 windows; verify exact reconstruction (SHA-256)."""
import hashlib, json, os, resource, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
ENWIK9 = os.path.expanduser("~/workspace/bmro-hybrid-nnnc/run/enwik9")
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

def slice_file(offset, size):
    path = os.path.join(DATA, f"enwik9-{offset//1000000}m-{size//1000000}mb")
    if not os.path.exists(path) or os.path.getsize(path) != size:
        with open(ENWIK9, "rb") as f, open(path, "wb") as out:
            f.seek(offset)
            remaining = size
            while remaining:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    raise RuntimeError("short enwik9")
                out.write(chunk)
                remaining -= len(chunk)
    return path

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def run(args):
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    dt = time.time() - t0
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if r.returncode != 0:
        raise RuntimeError(f"{args} failed: {r.stderr}")
    return dt, rss_kb / 1024.0, r.stderr.strip()

def bench(label, offset, size, extra):
    src = slice_file(offset, size)
    arc = src + ".apxm"
    back = src + ".back"
    ct, crss, _ = run([os.path.join(ROOT, "mixer"), "compress", src, arc] + extra)
    dt, drss, _ = run([os.path.join(ROOT, "mixer"), "decompress", arc, back] +
                       (["--evie-probs", extra[extra.index("--evie-probs") + 1]]
                        if "--evie-probs" in extra else []))
    ok = sha256(src) == sha256(back)
    arc_bytes = os.path.getsize(arc)
    rec = {"label": label, "offset": offset, "size": size, "args": extra,
           "archive_bytes": arc_bytes, "bpb": 8 * arc_bytes / size,
           "compress_s": round(ct, 2), "decompress_s": round(dt, 2),
           "peak_rss_mb_children_max": round(max(crss, drss), 1),
           "sha256_exact": ok, "src_sha256": sha256(src)}
    print(json.dumps(rec), flush=True)
    if not ok:
        raise RuntimeError("reconstruction mismatch " + label)
    return rec

if __name__ == "__main__":
    results = []
    # Full 10 MB windows (same windows as prior mixed3/xz benchmarks).
    results.append(bench("full-200m-10mb", 200_000_000, 10_000_000, []))
    results.append(bench("full-500m-10mb", 500_000_000, 10_000_000, []))
    # Ablations on 5 MB slices of the same windows.
    for label, extra in [("no-match", ["--no-match"]),
                         ("no-sse", ["--no-sse"]),
                         ("small-models", ["--small"])]:
        results.append(bench(f"{label}-200m-5mb", 200_000_000, 5_000_000, extra))
        results.append(bench(f"{label}-500m-5mb", 500_000_000, 5_000_000, extra))
    results.append(bench("full-200m-5mb", 200_000_000, 5_000_000, []))
    results.append(bench("full-500m-5mb", 500_000_000, 5_000_000, []))
    out = os.path.join(ROOT, "results", "benchmarks.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)
