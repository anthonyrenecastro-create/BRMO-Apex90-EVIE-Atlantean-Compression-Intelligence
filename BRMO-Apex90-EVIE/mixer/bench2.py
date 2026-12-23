#!/usr/bin/env python3
"""v0.2 preprocessing benchmarks: exact reconstruction (SHA-256) every run."""
import hashlib, json, os, resource, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def run(window, label, args):
    src = os.path.join(ROOT, 'data', window)
    arc, back = '/tmp/bench2.apxm', '/tmp/bench2.out'
    t0 = time.time()
    subprocess.run([os.path.join(ROOT, 'mixer'), 'compress', src, arc] + args,
                   check=True, capture_output=True)
    tc = time.time() - t0
    t0 = time.time()
    subprocess.run([os.path.join(ROOT, 'mixer'), 'decompress', arc, back] + args,
                   check=True, capture_output=True)
    td = time.time() - t0
    exact = sha(src) == sha(back)
    n, a = os.path.getsize(src), os.path.getsize(arc)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    r = dict(window=window, config=label, args=args, input=n, archive=a,
             bpb=round(8 * a / n, 4), compress_s=round(tc, 1),
             decompress_s=round(td, 1), exact=exact, peak_rss_mb=round(rss, 1))
    print(f"{window:22s} {label:28s} arc={a:9d} bpb={r['bpb']:.4f} "
          f"c={tc:.1f}s d={td:.1f}s exact={exact} rss={rss:.0f}MB", flush=True)
    assert exact
    return r

CONFIGS_5MB = [
    ("v0.1-default", []),
    ("dict-64k", ["--dict", "dict-64k.bin"]),
    ("dict-256k", ["--dict", "dict-256k.bin"]),
    ("dict-1m", ["--dict", "dict-1m.bin"]),
    ("xml", ["--xml"]),
    ("xml+numbers", ["--xml-numbers"]),
    ("dyn-dict", ["--dyn-dict"]),
    ("dict256k+xml", ["--dict", "dict-256k.bin", "--xml"]),
]
CONFIGS_10MB = [
    ("v0.1-default", []),
    ("dict-64k", ["--dict", "dict-64k.bin"]),
    ("dict-256k", ["--dict", "dict-256k.bin"]),
    ("xml", ["--xml"]),
    ("dict64k+xml", ["--dict", "dict-64k.bin", "--xml"]),
]

if __name__ == '__main__':
    os.chdir(ROOT)
    which = sys.argv[1] if len(sys.argv) > 1 else '5mb'
    results = []
    if which == '5mb':
        for w in ['enwik9-200m-5mb', 'enwik9-500m-5mb']:
            for label, args in CONFIGS_5MB:
                results.append(run(w, label, args))
        out = 'results/benchmarks-v02-5mb.json'
    else:
        for w in ['enwik9-200m-10mb', 'enwik9-500m-10mb']:
            for label, args in CONFIGS_10MB:
                results.append(run(w, label, args))
        out = 'results/benchmarks-v02-10mb.json'
    with open(out, 'w') as f:
        json.dump(results, f, indent=1)
    print('wrote', out)
