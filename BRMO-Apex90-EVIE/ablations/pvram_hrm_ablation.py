#!/usr/bin/env python3
"""Ablate HRM/pVRAM-inspired mechanisms vs controls. Clean-room research.

Variants: order2 / order3 (single interpolated context model),
interp_mix (equal linear mix of order0..3), each mechanism added alone,
and all combined.  Metrics per dataset: cross-entropy bpb, actual
range-coded archive bytes (header included), runtime, process peak RSS (ru_maxrss, cumulative).
Datasets are deterministic generated corpora plus real local text windows
(hashed for provenance).  Negative results are reported as-is.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import resource

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "brmo"))

from apex90 import RangeEncoder  # noqa: E402
from hrm.ensemble import HEADER, EnsembleConfig, EnsemblePredictor  # noqa: E402

SEED = 20261212


def gen_xml(n: int) -> bytes:
    rng = random.Random(SEED)
    words = ("compression prediction context entropy archive model data "
             "wikipedia article history science mathematics language").split()
    out = []
    size = 0
    page = 0
    while size < n:
        page += 1
        title = " ".join(rng.choice(words) for _ in range(rng.randint(1, 4)))
        body = " ".join(rng.choice(words) for _ in range(rng.randint(40, 160)))
        chunk = (f"<page>\n<title>{title.title()}</title>\n<id>{100000+page}</id>\n"
                 f"<revision><timestamp>2026-12-{(page % 28) + 1:02d}T"
                 f"{page % 24:02d}:{(page * 7) % 60:02d}:00Z</timestamp>\n"
                 f"<text>{body} [[{rng.choice(words)}]] {{{{cite|year="
                 f"{1950 + page % 76}}}}}</text>\n</revision>\n</page>\n")
        out.append(chunk)
        size += len(chunk)
    return "".join(out).encode()[:n]


def gen_multilingual(n: int) -> bytes:
    rng = random.Random(SEED + 1)
    phrases = [
        "La compresión sin pérdida preserva cada byte original. ",
        "Die verlustfreie Kompression erhält jedes ursprüngliche Byte. ",
        "La compression sans perte préserve chaque octet d'origine. ",
        "无损压缩保留每一个原始字节，信息熵决定了极限。",
        "ロスレス圧縮は元のバイトをすべて保持します。",
        "Сжатие без потерь сохраняет каждый исходный байт. ",
        "ضغط البيانات دون فقدان يحافظ على كل بايت أصلي. ",
        "Lossless compression preserves every original byte exactly. ",
    ]
    out = []
    size = 0
    while size < n:
        chunk = rng.choice(phrases)
        out.append(chunk)
        size += len(chunk.encode())
    return "".join(out).encode()[:n]


def gen_repetitive(n: int) -> bytes:
    rng = random.Random(SEED + 2)
    pattern = bytearray(b"abcabcab-abcd-abcabcab-xyz-")
    out = bytearray()
    while len(out) < n:
        out.extend(pattern)
        if rng.random() < 0.02:
            out[-1] = rng.randrange(256)
        if rng.random() < 0.005:
            pattern[rng.randrange(len(pattern))] = rng.randrange(97, 123)
    return bytes(out[:n])


def gen_random(n: int) -> bytes:
    return random.Random(SEED + 3).randbytes(n)


def real_text_window(paths: list[str], n: int) -> tuple[bytes, list[str]]:
    blob = bytearray()
    used = []
    for path in paths:
        if len(blob) >= n:
            break
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        blob.extend(data)
        blob.extend(b"\n")
        used.append(os.path.relpath(path, ROOT))
    return bytes(blob[:n]), used


def datasets() -> dict[str, dict]:
    evie = os.path.expanduser(
        "~/workspace/BRMO-Apex90-EVIE-Atlantean-Compression-Intelligence"
        "/EVIE-AZ-LLM")
    docs = [os.path.join(ROOT, "README.md"),
            os.path.join(ROOT, "docs", "PROTOTYPE_V0.md"),
            os.path.join(ROOT, "docs", "SOURCE_AUDIT_2026-12-12.md"),
            os.path.join(evie, "README.md"),
            os.path.join(evie, "docs", "ATLANTEAN_INTEGRATION.md"),
            os.path.join(evie, "docs", "INTEGRATION_AND_LIMITS.md")]
    code = [os.path.join(ROOT, "src", "brmo", "apex90.py"),
            os.path.join(ROOT, "src", "evie", "model_numpy.py"),
            os.path.join(evie, "azllm", "engine.py"),
            os.path.join(evie, "research", "atlantean", "quadra_spi.py")]
    real_docs, used_docs = real_text_window(docs, 16384)
    real_code, used_code = real_text_window(code, 16384)
    raw = {
        "xml_generated": (gen_xml(16384), "generated seed 20261212"),
        "multilingual_generated": (gen_multilingual(16384), "generated"),
        "repetitive_generated": (gen_repetitive(16384), "generated"),
        "random_generated": (gen_random(8192), "generated incompressible"),
        "real_docs": (real_docs, f"local files {used_docs}"),
        "real_code": (real_code, f"local files {used_code}"),
    }
    return {name: {"data": data, "provenance": prov,
                   "sha256": hashlib.sha256(data).hexdigest()}
            for name, (data, prov) in raw.items()}


def variants() -> dict[str, EnsembleConfig]:
    return {
        "order2": EnsembleConfig(order=2),
        "order3": EnsembleConfig(order=3),
        "interp_mix": EnsembleConfig(),
        "logistic": EnsembleConfig(logistic=True),
        "recursive": EnsembleConfig(recursive=True),
        "temperature": EnsembleConfig(temperature=True),
        "fractal": EnsembleConfig(fractal=True),
        "diffusion": EnsembleConfig(diffusion=True),
        "semantic": EnsembleConfig(semantic=True),
        "resource_cap3000": EnsembleConfig(resource=True),
        "all_combined": EnsembleConfig(
            logistic=True, recursive=True, temperature=True, fractal=True,
            diffusion=True, semantic=True, resource=True),
    }


def single_order_bpb(data: bytes, order: int) -> dict:
    """Pure single-order interpolated model (control), range-coded."""
    cfg = EnsembleConfig(order=order)
    predictor = EnsemblePredictor(cfg)
    enc = RangeEncoder()
    history = bytearray()
    bits = 0.0
    start = time.perf_counter()
    for symbol in data:
        # Highest-order component only (it already backs off via priors).
        dist = predictor.components(history)[-1]
        predictor._last_components = [dist]
        bits -= dist.logp(symbol) / math.log(2.0)
        enc.encode(*dist.interval(symbol))
        predictor.update(history, symbol)
        history.append(symbol)
    payload = enc.flush()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {"bpb": bits / len(data), "archive_bytes": HEADER.size + len(payload),
            "runtime_s": time.perf_counter() - start, "peak_bytes": peak}


def evaluate(data: bytes, cfg: EnsembleConfig) -> dict:
    predictor = EnsemblePredictor(cfg)
    enc = RangeEncoder()
    history = bytearray()
    bits = 0.0
    start = time.perf_counter()
    for symbol in data:
        dist = predictor.distribution(history)
        bits -= dist.logp(symbol) / math.log(2.0)
        enc.encode(*dist.interval(symbol))
        predictor.update(history, symbol)
        history.append(symbol)
    payload = enc.flush()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    result = {"bpb": bits / len(data),
              "archive_bytes": HEADER.size + len(payload),
              "runtime_s": time.perf_counter() - start,
              "peak_bytes": peak}
    if predictor.policy is not None:
        result["policy"] = predictor.policy.stats()
    return result


def main() -> int:
    data_sets = datasets()
    report = {"seed": SEED, "note": "clean-room adaptations; original "
              "E1-E48 spec unavailable, no fidelity claimed",
              "datasets": {}, "results": {}}
    for name, info in data_sets.items():
        report["datasets"][name] = {
            "bytes": len(info["data"]), "sha256": info["sha256"],
            "provenance": info["provenance"]}
        report["results"][name] = {}
        for variant, cfg in variants().items():
            if variant in ("order2", "order3"):
                result = single_order_bpb(info["data"], cfg.order)
            else:
                result = evaluate(info["data"], cfg)
            report["results"][name][variant] = result
            print(f"{name:26s} {variant:16s} bpb={result['bpb']:.4f} "
                  f"archive={result['archive_bytes']:6d} "
                  f"t={result['runtime_s']:.2f}s", flush=True)
    out = os.path.join(ROOT, "evidence", "pvram-hrm-ablation.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
