#!/usr/bin/env python3
"""Tests for apex90-native. Build first (../build.sh), then:
   python3 -m unittest discover -s native/tests -v   (from repo root)
or python3 native/tests/test_native.py
Binary path override: APEX90_NATIVE=/path/to/apex90-native
"""
import hashlib
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.dirname(HERE)
BIN = os.environ.get(
    "APEX90_NATIVE",
    os.path.join(NATIVE, "apex90-native.exe" if os.name == "nt"
                 else "apex90-native"))
MODELS = ["order0", "order1", "order2", "order3", "mixed2", "mixed3", "mixed"]
HEADER_SIZE = 47


def samples():
    rng = random.Random(20261212)
    return {
        "empty": b"",
        "one_byte": b"\x00",
        "repetitive": b"hello world " * 200,
        "random": bytes(rng.randrange(256) for _ in range(8192)),
        "all_bytes": bytes(range(256)) * 16,
        "multilingual": ("héllo wörld — ünïcode テスト 中文测试 "
                         "Привет мир " * 100).encode("utf-8"),
        "xml": (b"<page><title>Test</title><text>"
                + b"The quick brown fox jumps over the lazy dog. " * 200
                + b"</text></page>"),
        "long_match": b"abcdefgh" + b"x" * 5000 + b"abcdefgh" * 100,
        "zeros": b"\x00" * 10000,
        "words": b" ".join(
            rng.choice([b"compression", b"entropy", b"context", b"model",
                        b"archive", b"prediction", b"dictionary"])
            for _ in range(3000)),
    }


class NativeTestCase(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(BIN):
            self.fail(f"binary not built: {BIN} (run native/build.sh first)")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_cli(self, *args):
        return subprocess.run([BIN, *args], capture_output=True, text=True)

    def write(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def compress(self, data, *opts):
        src = self.write("in.bin", data)
        arc = os.path.join(self.tmp.name, "in.apx")
        result = self.run_cli("compress", src, arc, *opts)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(arc, "rb") as fh:
            return fh.read()

    def decompress(self, archive, *opts):
        arc = self.write("in.apx", archive)
        out = os.path.join(self.tmp.name, "out.bin")
        result = self.run_cli("decompress", arc, out, *opts)
        return result, out


class RoundTripTests(NativeTestCase):
    def test_selftest(self):
        result = self.run_cli("selftest")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("selftest: OK", result.stdout)

    def test_all_models_and_match_modes(self):
        for name, data in samples().items():
            for model in MODELS:
                for match in ("--match", "--no-match"):
                    with self.subTest(sample=name, model=model, match=match):
                        archive = self.compress(
                            data, "--model", model, match)
                        result, out = self.decompress(archive)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        with open(out, "rb") as fh:
                            restored = fh.read()
                        self.assertEqual(restored, data)
                        self.assertEqual(
                            hashlib.sha256(restored).hexdigest(),
                            hashlib.sha256(data).hexdigest())

    def test_multi_block_and_stored_mix(self):
        # Compressible + incompressible + compressible, small blocks:
        # exercises stored fallback with predictor state carried across.
        rng = random.Random(7)
        data = (b"abcabcabc " * 500
                + bytes(rng.randrange(256) for _ in range(6000))
                + b"xyzxyzxyz " * 500)
        archive = self.compress(data, "--block-size", "2048")
        result, out = self.decompress(archive)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), data)
        arc = self.write("mix.apx", archive)
        info = self.run_cli("info", arc)
        self.assertEqual(info.returncode, 0, info.stderr)
        self.assertIn("stored_blocks: ", info.stdout)
        stored = int(info.stdout.split("stored_blocks: ")[1].split()[0])
        self.assertGreaterEqual(stored, 1)

    def test_random_data_uses_stored_and_barely_expands(self):
        data = samples()["random"]  # 8192 incompressible bytes
        archive = self.compress(data)
        # 47-byte header + 9-byte block header + raw payload.
        self.assertEqual(len(archive), HEADER_SIZE + 9 + len(data))
        self.assertEqual(archive[HEADER_SIZE], 0)  # stored block type

    def test_deterministic(self):
        data = samples()["xml"]
        self.assertEqual(self.compress(data), self.compress(data))

    def test_header_fields(self):
        data = samples()["repetitive"]
        archive = self.compress(data, "--model", "order3", "--match")
        self.assertEqual(archive[:4], b"APX9")
        self.assertEqual(archive[4], 3)          # format version
        self.assertEqual(archive[5], 4)          # order3 model id
        self.assertEqual(archive[6] & 0x01, 1)   # match flag
        length = struct.unpack(">Q", archive[7:15])[0]
        self.assertEqual(length, len(data))
        self.assertEqual(archive[15:47], hashlib.sha256(data).digest())

    def test_bounded_context_pruning_random(self):
        # 256 KiB of random bytes proliferates order-2/3/word contexts far
        # past the bounded-table caps. Pruning must trigger, stay within
        # caps, and reconstruct exactly (encoder/decoder prune in sync).
        rng = random.Random(99)
        data = bytes(rng.randrange(256) for _ in range(262144))
        src = self.write("rand.bin", data)
        arc = os.path.join(self.tmp.name, "rand.apx")
        result = self.run_cli("compress", src, arc,
                              "--model", "mixed", "--match")
        self.assertEqual(result.returncode, 0, result.stderr)
        stats = dict(
            part.split("=", 1) for part in
            result.stdout.split("(", 1)[1].rstrip(")\n").split(", ")
            if "=" in part)
        self.assertGreater(int(stats["prune_events"]), 0)
        self.assertGreater(int(stats["contexts_evicted"]), 0)
        self.assertLessEqual(int(stats["order2_contexts"]), 12288)
        self.assertLessEqual(int(stats["order3_contexts"]), 49152)
        self.assertLessEqual(int(stats["word_contexts"]), 12288)
        with open(arc, "rb") as fh:
            archive = fh.read()
        result, out = self.decompress(archive)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(out, "rb") as fh:
            restored = fh.read()
        self.assertEqual(hashlib.sha256(restored).hexdigest(),
                         hashlib.sha256(data).hexdigest())

    def test_legacy_v2_mixed_archive_decodes(self):
        # A v2 mixed archive's coded stream does not depend on context
        # entry order, so relabeling exercises the legacy unbounded-model
        # decode path selected by the version byte.
        data = samples()["xml"]
        archive = bytearray(self.compress(data, "--model", "mixed",
                                          "--match"))
        archive[4] = 2
        result, out = self.decompress(bytes(archive))
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), data)

    def test_streaming_cross_block_match(self):
        # Small blocks with a repeat spanning many blocks: exercises the
        # streaming history window and per-block match finder rebuild.
        rng = random.Random(4242)
        pattern = b" ".join(
            rng.choice([b"alpha", b"beta", b"gamma", b"delta", b"epsilon"])
            for _ in range(800))
        filler = b" ".join(
            rng.choice([b"one", b"two", b"three", b"four"])
            for _ in range(4000))
        data = pattern + b" " + filler + b" " + pattern
        archive = self.compress(data, "--model", "mixed", "--match",
                                "--block-size", "2048")
        result, out = self.decompress(archive)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), data)
        arc = self.write("stream.apx", archive)
        info = self.run_cli("info", arc)
        self.assertEqual(info.returncode, 0, info.stderr)
        self.assertIn("version: 3", info.stdout)
        blocks = int(info.stdout.split("blocks: ")[1].split()[0])
        self.assertGreater(blocks, 4)

    def test_verify_and_info(self):
        data = samples()["multilingual"]
        archive = self.compress(data)
        arc = self.write("v.apx", archive)
        src = self.write("v.bin", data)
        result = self.run_cli("verify", arc, src)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("verified: true", result.stdout)
        self.assertIn("matches_original: true", result.stdout)


class MalformedArchiveTests(NativeTestCase):
    def setUp(self):
        super().setUp()
        self.data = samples()["xml"]
        self.archive = self.compress(self.data)

    def assert_rejected(self, archive, *opts):
        result, out = self.decompress(archive, *opts)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(os.path.exists(out),
                         "corrupt archive must not produce output")

    def test_empty_input(self):
        self.assert_rejected(b"")

    def test_truncated_header(self):
        self.assert_rejected(self.archive[:20])

    def test_bad_magic(self):
        self.assert_rejected(b"XXXX" + self.archive[4:])

    def test_bad_version(self):
        bad = bytearray(self.archive); bad[4] = 99
        self.assert_rejected(bytes(bad))

    def test_bad_model(self):
        bad = bytearray(self.archive); bad[5] = 42
        self.assert_rejected(bytes(bad))

    def test_unknown_flags(self):
        bad = bytearray(self.archive); bad[6] |= 0x80
        self.assert_rejected(bytes(bad))

    def test_truncated_block(self):
        self.assert_rejected(self.archive[:HEADER_SIZE + 12])

    def test_corrupted_payload_rejected(self):
        bad = bytearray(self.archive)
        mid = HEADER_SIZE + (len(bad) - HEADER_SIZE) // 2
        bad[mid] ^= 0xFF
        self.assert_rejected(bytes(bad))

    def test_trailing_bytes_rejected(self):
        self.assert_rejected(self.archive + b"\x00")

    def test_length_cap(self):
        self.assert_rejected(self.archive, "--max-original", "10")

    def test_forged_length_rejected(self):
        bad = bytearray(self.archive)
        bad[7:15] = struct.pack(">Q", len(self.data) + 1000)
        self.assert_rejected(bytes(bad))

    def test_forged_digest_rejected(self):
        bad = bytearray(self.archive)
        bad[15] ^= 0xFF
        self.assert_rejected(bytes(bad))

    def test_forged_payload_length_rejected(self):
        bad = bytearray(self.archive)
        bad[HEADER_SIZE + 5:HEADER_SIZE + 9] = struct.pack(">I", 0xFFFFFFFF)
        self.assert_rejected(bytes(bad))

    def test_unknown_block_type_rejected(self):
        bad = bytearray(self.archive)
        bad[HEADER_SIZE] = 7
        self.assert_rejected(bytes(bad))


if __name__ == "__main__":
    unittest.main()
