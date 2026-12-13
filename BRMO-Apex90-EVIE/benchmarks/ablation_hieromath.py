#!/usr/bin/env python3
"""Hieromath transform ablation.

Datasets (deterministic, generated locally; no downloads):
  synthetic_xml_wiki  generated enwik9-shaped XML/wiki articles
  multilingual        generated mixed-script text
  repetitive          structured repetition
  random              seeded incompressible bytes
  real_local_text     this repo's own docs/source text (sorted concat)

Configs: raw baseline (apex90 order-2 + match on original bytes),
transform container with all components off (overhead control), each
component alone, all components, and all-minus-one for the dictionary
components. Total size = full archive bytes (container header +
dictionaries + metadata are inside the compressed archive). Exact
SHA-256 reconstruction is verified for every run. Negative results
are preserved in the evidence JSON.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import time
import resource

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "brmo"))

import apex90  # noqa: E402
from hieromath.transform import TransformConfig  # noqa: E402
from transforms.pipeline import (  # noqa: E402
    compress_baseline,
    compress_with_transform,
    decompress_with_transform,
)

SEED = 20261212
MODEL = apex90.MODEL_ORDER2


def synthetic_xml_wiki(target: int = 90_000) -> bytes:
    rng = random.Random(SEED)
    words = ("river history city mountain people language culture trade "
             "war peace king queen village market temple school science "
             "music art law land sea island forest desert climate animal "
             "plant stone metal water fire earth wind star moon sun").split()
    out = [b"<mediawiki>\n"]
    page_id = 100000
    rev_id = 900000000
    ts = 1_700_000_000
    while sum(len(x) for x in out) < target:
        page_id += rng.randint(1, 37)
        rev_id += rng.randint(100, 9000)
        ts += rng.randint(60, 86400 * 3)
        title = " ".join(rng.choice(words).title()
                         for _ in range(rng.randint(1, 4)))
        body_words = []
        for _ in range(rng.randint(120, 320)):
            w = rng.choice(words)
            r = rng.random()
            if r < 0.08:
                w = w.title()
            elif r < 0.10:
                w = w.upper()
            body_words.append(w)
        body = " ".join(body_words)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
        out.append(
            f"<page><title>{title}</title><ns>0</ns><id>{page_id}</id>"
            f"<revision><id>{rev_id}</id><timestamp>{stamp}</timestamp>"
            f"<contributor><username>Editor{rng.randint(1,999)}</username>"
            f"<id>{rng.randint(1000,999999)}</id></contributor>"
            f"<comment>/* History */ update {rng.randint(1,999)}</comment>"
            f"<text xml:space=\"preserve\">== History ==\n{body} "
            f"[[Category:{rng.choice(words).title()}]] "
            f"[[{rng.choice(words).title()}|the {rng.choice(words)}]] "
            f"{{{{cite web|url=https://example.org/{page_id}"
            f"|title={title}|date={stamp[:10]}}}}} "
            f"<ref name=\"src{rng.randint(1,50)}\">note</ref> "
            f"{{{{infobox settlement|name={title}"
            f"|population={rng.randint(100,9999999)}"
            f"|area={rng.randint(10,99999)}}}}} &amp; more text here."
            f"</text></revision></page>\n".encode())
    out.append(b"</mediawiki>\n")
    return b"".join(out)


def multilingual(target: int = 70_000) -> bytes:
    rng = random.Random(SEED + 1)
    phrases = [
        "The history of the city and its people",
        "История города и его народа",
        "城市的历史和它的人民",
        "Η ιστορία της πόλης και των ανθρώπων της",
        "Die Geschichte der Stadt und ihrer Menschen",
        "La historia de la ciudad y su gente",
        "L'histoire de la ville et de ses habitants",
        "A história da cidade e do seu povo",
        "مدينة وتاريخها وشعبها",
        "都市の歴史とその人々",
        "Naïve café résumé Zürich São Paulo",
    ]
    out = []
    total = 0
    while total < target:
        line = " ".join(rng.choice(phrases)
                        for _ in range(rng.randint(2, 6))) + ".\n"
        out.append(line)
        total += len(line.encode())
    return "".join(out).encode()


def repetitive(target: int = 70_000) -> bytes:
    block = (b"<row><cell>alpha</cell><cell>beta</cell>"
             b"<cell>gamma</cell><cell>12345</cell></row>\n")
    return (block * (target // len(block) + 1))[:target]


def random_bytes(target: int = 40_000) -> bytes:
    return random.Random(SEED + 2).randbytes(target)


def real_local_text(target: int = 90_000) -> bytes:
    parts = []
    for dirpath, _dirs, files in os.walk(ROOT):
        if "evidence" in dirpath or "__pycache__" in dirpath:
            continue
        for name in sorted(files):
            if name.endswith((".md", ".py", ".cpp", ".sh", ".ps1", ".txt")):
                path = os.path.join(dirpath, name)
                with open(path, "rb") as fh:
                    parts.append(fh.read())
    data = b"\n".join(parts)
    return data[:target] if len(data) > target else data


DATASETS = {
    "synthetic_xml_wiki": synthetic_xml_wiki,
    "multilingual": multilingual,
    "repetitive": repetitive,
    "random": random_bytes,
    "real_local_text": real_local_text,
}

OFF = dict(markup=False, words=False, case=False, numbers=False,
           templates=False)
CONFIGS = {
    "baseline_raw": None,  # apex90 on original bytes, no container
    "transform_all_off": TransformConfig(**OFF),
    "markup_only": TransformConfig(**{**OFF, "markup": True}),
    "words_only": TransformConfig(**{**OFF, "words": True}),
    "case_only": TransformConfig(**{**OFF, "case": True}),
    "numbers_only": TransformConfig(**{**OFF, "numbers": True}),
    "templates_only": TransformConfig(**{**OFF, "templates": True}),
    "all": TransformConfig(),
    "all_minus_markup": TransformConfig(markup=False),
    "all_minus_words_case": TransformConfig(words=False, case=False),
    "all_minus_numbers": TransformConfig(numbers=False),
    "all_minus_templates": TransformConfig(templates=False),
}


def run_one(data: bytes, cfg: TransformConfig | None) -> dict:
    t0 = time.perf_counter()
    if cfg is None:
        archive = compress_baseline(data, MODEL, True)
        accounting = None
    else:
        archive, result = compress_with_transform(data, cfg, MODEL, True)
        accounting = result.accounting()
    compress_s = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    t0 = time.perf_counter()
    if cfg is None:
        restored = apex90.decompress(archive)
    else:
        restored = decompress_with_transform(archive)
    decompress_s = time.perf_counter() - t0

    exact = restored == data
    sha_ok = hashlib.sha256(restored).digest() == \
        hashlib.sha256(data).digest()
    if not (exact and sha_ok):
        raise AssertionError("reconstruction failed")
    return {
        "archive_bytes": len(archive),
        "total_bytes": len(archive),  # dict+metadata inside archive
        "bpb": round(8 * len(archive) / len(data), 4) if data else None,
        "compress_s": round(compress_s, 4),
        "decompress_s": round(decompress_s, 4),
        "peak_rss_bytes_process": peak,
        "exact": exact,
        "sha256_ok": sha_ok,
        "transform": accounting,
    }


def main() -> int:
    evidence = {
        "experiment": "hieromath-transform-ablation",
        "date": "2026-12-12",
        "seed": SEED,
        "compressor": "apex90 python prototype, model=order2, match=True",
        "accounting": "total = full archive bytes; transform header, "
                      "dictionaries and metadata are inside the archive "
                      "and also itemized per run",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "datasets": {},
    }
    for name, gen in DATASETS.items():
        data = gen()
        entry = {
            "original_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "configs": {},
        }
        baseline = None
        for cfg_name, cfg in CONFIGS.items():
            run = run_one(data, cfg)
            if cfg_name == "baseline_raw":
                baseline = run["total_bytes"]
            run["delta_vs_baseline_bytes"] = run["total_bytes"] - baseline
            run["delta_vs_baseline_pct"] = round(
                100.0 * (run["total_bytes"] - baseline) / baseline, 3)
            entry["configs"][cfg_name] = run
            print(f"{name:20s} {cfg_name:22s} total={run['total_bytes']:8d} "
                  f"delta={run['delta_vs_baseline_bytes']:+8d} "
                  f"({run['delta_vs_baseline_pct']:+.2f}%) "
                  f"bpb={run['bpb']}", flush=True)
        evidence["datasets"][name] = entry

    out_path = os.path.join(ROOT, "evidence", "hieromath-ablation.json")
    with open(out_path, "w") as fh:
        json.dump(evidence, fh, indent=2)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
