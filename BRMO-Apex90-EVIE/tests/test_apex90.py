#!/usr/bin/env python3
"""Tests for the Apex90 prototype v0. Run: python3 -m unittest -v"""
import hashlib
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src", "brmo")
sys.path.insert(0, SRC)

import apex90
from apex90 import ArchiveError


def samples():
    rng = random.Random(20261212)
    return {
        "empty": b"",
        "one_byte": b"\x00",
        "repetitive": b"hello world " * 200,
        "random": bytes(rng.randrange(256) for _ in range(4096)),
        "all_bytes": bytes(range(256)) * 16,
        "multilingual": ("héllo wörld — ünïcode テスト 中文测试 "
                         "Привет мир " * 100).encode("utf-8"),
        "xml": (b"<page><title>Test</title><text>"
                + b"The quick brown fox jumps over the lazy dog. " * 200
                + b"</text></page>"),
        "long_match": b"abcdefgh" + b"x" * 5000 + b"abcdefgh" * 100,
        "zeros": b"\x00" * 10000,
    }


class RoundTripTests(unittest.TestCase):
    def test_all_models_and_match_modes(self):
        for name, data in samples().items():
            for model_id in apex90.MODEL_NAMES:
                for use_match in (False, True):
                    with self.subTest(sample=name, model=model_id,
                                      match=use_match):
                        archive = apex90.compress(data, model_id, use_match)
                        restored = apex90.decompress(archive)
                        self.assertEqual(restored, data)
                        self.assertEqual(
                            hashlib.sha256(restored).hexdigest(),
                            hashlib.sha256(data).hexdigest())

    def test_deterministic(self):
        data = samples()["xml"]
        first = apex90.compress(data, apex90.MODEL_MIXED, True)
        second = apex90.compress(data, apex90.MODEL_MIXED, True)
        self.assertEqual(first, second)

    def test_header_fields(self):
        data = samples()["repetitive"]
        archive = apex90.compress(data, apex90.MODEL_ORDER2, True)
        model_id, flags, length, digest, payload = apex90.parse_header(archive)
        self.assertEqual(model_id, apex90.MODEL_ORDER2)
        self.assertTrue(flags & apex90.FLAG_MATCH)
        self.assertEqual(length, len(data))
        self.assertEqual(digest, hashlib.sha256(data).digest())
        self.assertEqual(len(archive), apex90.HEADER_SIZE + len(payload))

    def test_compression_actually_shrinks_repetitive(self):
        data = samples()["xml"]
        archive = apex90.compress(data, apex90.MODEL_MIXED, True)
        self.assertLess(len(archive), len(data) // 4)

    def test_verify_info(self):
        data = samples()["multilingual"]
        archive = apex90.compress(data, apex90.MODEL_MIXED, True)
        info = apex90.verify(archive, data)
        self.assertTrue(info["verified"])
        self.assertTrue(info["matches_original"])


class MalformedArchiveTests(unittest.TestCase):
    def setUp(self):
        self.data = samples()["xml"]
        self.archive = apex90.compress(self.data, apex90.MODEL_MIXED, True)

    def test_empty_input(self):
        with self.assertRaises(ArchiveError):
            apex90.decompress(b"")

    def test_truncated_header(self):
        with self.assertRaises(ArchiveError):
            apex90.decompress(self.archive[:20])

    def test_bad_magic(self):
        bad = b"XXXX" + self.archive[4:]
        with self.assertRaises(ArchiveError):
            apex90.decompress(bad)

    def test_bad_version(self):
        bad = bytearray(self.archive)
        bad[4] = 99
        with self.assertRaises(ArchiveError):
            apex90.decompress(bytes(bad))

    def test_bad_model(self):
        bad = bytearray(self.archive)
        bad[5] = 42
        with self.assertRaises(ArchiveError):
            apex90.decompress(bytes(bad))

    def test_unknown_flags(self):
        bad = bytearray(self.archive)
        bad[6] |= 0x80
        with self.assertRaises(ArchiveError):
            apex90.decompress(bytes(bad))

    def test_truncated_payload(self):
        with self.assertRaises(ArchiveError):
            apex90.decompress(self.archive[: apex90.HEADER_SIZE + 3])

    def test_corrupted_payload_rejected_by_sha(self):
        bad = bytearray(self.archive)
        mid = apex90.HEADER_SIZE + (len(bad) - apex90.HEADER_SIZE) // 2
        bad[mid] ^= 0xFF
        with self.assertRaises(ArchiveError):
            apex90.decompress(bytes(bad))

    def test_length_cap(self):
        with self.assertRaises(ArchiveError):
            apex90.decompress(self.archive, max_original=10)

    def test_forged_length_rejected(self):
        magic, version, model_id, flags, _length, digest = \
            apex90.HEADER.unpack(self.archive[: apex90.HEADER_SIZE])
        forged = apex90.HEADER.pack(magic, version, model_id, flags,
                                    len(self.data) + 1000, digest)
        with self.assertRaises(ArchiveError):
            apex90.decompress(forged + self.archive[apex90.HEADER_SIZE:])


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, os.path.join(SRC, "apex90.py"), *args],
            capture_output=True, text=True)

    def test_cli_round_trip_and_verify(self):
        data = samples()["multilingual"]
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.bin")
            arc = os.path.join(tmp, "in.apx")
            out = os.path.join(tmp, "out.bin")
            with open(src, "wb") as fh:
                fh.write(data)
            result = self.run_cli("compress", src, arc,
                                  "--model", "mixed")
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.run_cli("verify", arc, src)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("verified: True", result.stdout)
            result = self.run_cli("decompress", arc, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(out, "rb") as fh:
                self.assertEqual(fh.read(), data)

    def test_cli_rejects_corrupt_without_writing_output(self):
        data = samples()["repetitive"]
        archive = bytearray(apex90.compress(data, apex90.MODEL_MIXED, True))
        archive[-1] ^= 0xFF
        with tempfile.TemporaryDirectory() as tmp:
            arc = os.path.join(tmp, "bad.apx")
            out = os.path.join(tmp, "out.bin")
            with open(arc, "wb") as fh:
                fh.write(bytes(archive))
            result = self.run_cli("decompress", arc, out)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
