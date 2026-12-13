#!/usr/bin/env python3
"""Transform + compress pipeline for Apex90.

Pipeline: original -> Hieromath container (header + counted
dictionaries + token stream) -> apex90 statistical compressor.
The whole container is compressed, so dictionary and metadata bytes
are inside the archive and counted in its size. The baseline for
ablation is the same apex90 compressor on the raw original bytes.

Accounting rule: TOTAL = archive bytes (payload + header +
dictionaries + metadata). Decoder/compressor executable bytes are
shared between baseline and pipeline and are reported separately by
the packaging accounting, not hidden here.
"""
from __future__ import annotations

import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "brmo"))

import apex90  # noqa: E402  (src/brmo/apex90.py)
from hieromath.transform import (  # noqa: E402
    TransformConfig,
    TransformResult,
    inverse,
    transform,
)

DEFAULT_MODEL = apex90.MODEL_ORDER2


def compress_with_transform(
    data: bytes,
    config: TransformConfig | None = None,
    model_id: int = DEFAULT_MODEL,
    use_match: bool = True,
) -> tuple[bytes, TransformResult]:
    """Return (archive, transform accounting). Archive is self-contained."""
    result = transform(data, config)
    archive = apex90.compress(result.container, model_id, use_match)
    return archive, result


def decompress_with_transform(archive: bytes) -> bytes:
    container = apex90.decompress(archive)
    return inverse(container)  # verifies length + SHA-256 of original


def compress_baseline(
    data: bytes,
    model_id: int = DEFAULT_MODEL,
    use_match: bool = True,
) -> bytes:
    return apex90.compress(data, model_id, use_match)


def roundtrip_ok(data: bytes, archive: bytes) -> bool:
    restored = decompress_with_transform(archive)
    return restored == data and \
        hashlib.sha256(restored).digest() == hashlib.sha256(data).digest()
