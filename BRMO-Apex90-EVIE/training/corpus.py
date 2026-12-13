"""Deterministic generated smoke corpora (no downloads).

Structured wiki-like XML text with templated articles, titles, timestamps,
numeric ids, references and repeated phrases — enough regularity for both
statistical controls and the tiny neural model to show measurable bpb, while
train/holdout use disjoint seeds and disjoint entity names so holdout numbers
are not memorization of identical articles. This is a smoke corpus only; it
says nothing about enwik9 performance.
"""
from __future__ import annotations

import random

_WORDS = ("compression prediction entropy context model archive symbol byte "
          "sequence article history science river mountain city language "
          "system data record structure pattern memory signal research "
          "theorem proof measure weight archive decoder encoder").split()
_CITIES = "Alder Birch Cedar Dover Elm Frost Granite Harbor Ivory Juniper".split()
_PEOPLE = "Ada Bruno Clara Dmitri Elena Felix Greta Hugo Ines Jonas".split()


def generate(seed: int, target_bytes: int, entity_offset: int = 0) -> bytes:
    rng = random.Random(seed)
    out = []
    size = 0
    article = entity_offset
    while size < target_bytes:
        article += 1
        city = _CITIES[(article + entity_offset) % len(_CITIES)]
        person = _PEOPLE[(article * 3 + entity_offset) % len(_PEOPLE)]
        title = f"{city} {rng.choice(_WORDS).title()} {article}"
        ts = f"2026-{1 + article % 12:02d}-{1 + article % 28:02d}T{article % 24:02d}:"
        ts += f"{(article * 7) % 60:02d}:{(article * 13) % 60:02d}Z"
        sentences = []
        for _ in range(rng.randint(3, 6)):
            words = [rng.choice(_WORDS) for _ in range(rng.randint(6, 14))]
            sentences.append(" ".join(words).capitalize() + ".")
        body = " ".join(sentences)
        ref = (f"<ref>{{{{cite web |title={title} |author={person} "
               f"|year={1990 + article % 37}}}}}</ref>")
        page = (f"<page>\n<title>{title}</title>\n<id>{100000 + article * 17}</id>\n"
                f"<timestamp>{ts}</timestamp>\n<text>[[{city}]] {body} {ref} "
                f"See also [[{person}]] and [[{city} history]].</text>\n</page>\n")
        out.append(page)
        size += len(page.encode())
    return "".join(out).encode()[:target_bytes]
