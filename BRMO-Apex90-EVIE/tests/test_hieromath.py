#!/usr/bin/env python3
"""Tests for Hieromath reversible transforms and the pipeline."""
import hashlib
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "brmo"))

from hieromath.transform import (  # noqa: E402
    TransformConfig,
    TransformError,
    inverse,
    transform,
)
from transforms.pipeline import (  # noqa: E402
    compress_baseline,
    compress_with_transform,
    decompress_with_transform,
)

ALL_OFF = TransformConfig(False, False, False, False, False)
CONFIGS = [
    TransformConfig(),
    ALL_OFF,
    TransformConfig(markup=False),
    TransformConfig(words=False),
    TransformConfig(case=False),
    TransformConfig(numbers=False),
    TransformConfig(templates=False),
    TransformConfig(markup=True, words=False, case=False,
                    numbers=False, templates=False),
    TransformConfig(markup=False, words=True, case=False,
                    numbers=False, templates=False),
    TransformConfig(markup=False, words=False, case=False,
                    numbers=True, templates=False),
]

XML_WIKI = (
    b"<mediawiki><page><title>History of the River</title><id>123456</id>"
    b"<revision><id>987654</id><timestamp>2026-12-12T21:36:15Z</timestamp>"
    b"<contributor><username>Editor</username><id>4242</id></contributor>"
    b"<text>== History ==\nThe History of the river HISTORY and history. "
    b"[[Category:History]] [[River|the river]] {{cite web|url=https://x"
    b"|title=History}} <ref name=\"src\">note 00042</ref> "
    b"{{infobox river|name=River|length=1234}} &amp; &lt;tag&gt;</text>"
    b"</revision></page></mediawiki>\n"
) * 40


class TransformRoundTrip(unittest.TestCase):
    def assert_roundtrip(self, data: bytes):
        for cfg in CONFIGS:
            result = transform(data, cfg)
            restored = inverse(result.container)
            self.assertEqual(restored, data)
            self.assertEqual(hashlib.sha256(restored).digest(),
                             hashlib.sha256(data).digest())
            # Accounting identity: every container byte is classified.
            self.assertEqual(
                result.total_bytes,
                result.header_bytes + result.dictionary_bytes
                + result.stream_bytes)
            self.assertEqual(
                result.dictionary_bytes,
                result.markup_dict_bytes + result.word_dict_bytes
                + result.template_dict_bytes)

    def test_empty_and_nul(self):
        self.assert_roundtrip(b"")
        self.assert_roundtrip(b"\x00")
        self.assert_roundtrip(b"\x00\x00hello\x00world\x00" * 30)

    def test_xml_wiki(self):
        self.assert_roundtrip(XML_WIKI)

    def test_multilingual(self):
        text = ("Москва 北京 東京 αλφα βήτα — naïve café résumé, "
                "Zürich São Paulo. ") * 100
        self.assert_roundtrip(text.encode("utf-8"))

    def test_random_binary(self):
        self.assert_roundtrip(random.Random(7).randbytes(20000))

    def test_mixed_case_words_stay_exact(self):
        self.assert_roundtrip(
            b"McDonald MacArthur iPhone XMLParser HTTPSConnection "
            b"camelCase PascalCase snake_case ABCDef " * 60)

    def test_case_forms(self):
        self.assert_roundtrip(
            b"history History HISTORY river River RIVER " * 80)

    def test_numbers_leading_zeros_and_widths(self):
        self.assert_roundtrip(
            b"00042 00043 42 1000000 999999999999 000000000001 7 08 09 " * 50)

    def test_timestamps(self):
        self.assert_roundtrip(
            b"2026-01-01 2026-01-02 2025-12-31T23:59:59 "
            b"2026-01-01T00:00:01Z 1999-02-28 2000-02-29 1900-03-01 " * 40)

    def test_invalid_dates_not_lossy(self):
        # Out-of-range fields must round-trip via literal/number paths.
        self.assert_roundtrip(b"2026-13-45 2026-00-00 9999-99-99 " * 40)

    def test_repetitive(self):
        self.assert_roundtrip(b"abcabcabc " * 2000)
        self.assert_roundtrip(bytes(range(256)) * 40)


class DictionaryAccounting(unittest.TestCase):
    def test_dictionary_bytes_counted(self):
        result = transform(XML_WIKI)
        self.assertGreater(result.markup_entries, 0)
        self.assertGreater(result.dictionary_bytes, 3)
        self.assertGreater(result.metadata_bytes, result.header_bytes)

    def test_no_dictionary_when_components_off(self):
        result = transform(XML_WIKI, ALL_OFF)
        self.assertEqual(result.markup_entries, 0)
        self.assertEqual(result.word_entries, 0)
        self.assertEqual(result.template_entries, 0)
        # Three empty dictionary sections: one count byte each.
        self.assertEqual(result.dictionary_bytes, 3)


class Malformed(unittest.TestCase):
    def test_bad_magic(self):
        with self.assertRaises(TransformError):
            inverse(b"XXXX" + b"\x00" * 50)

    def test_truncated(self):
        container = transform(XML_WIKI).container
        with self.assertRaises(TransformError):
            inverse(container[:30])

    def test_corrupted_stream_rejected(self):
        container = bytearray(transform(XML_WIKI).container)
        container[-1] ^= 0xFF
        with self.assertRaises(TransformError):
            inverse(bytes(container))

    def test_unknown_flags(self):
        container = bytearray(transform(b"hello world " * 10).container)
        container[4] = 0x80
        with self.assertRaises(TransformError):
            inverse(bytes(container))


class Pipeline(unittest.TestCase):
    def test_pipeline_roundtrip_and_sizes(self):
        for data in (b"", XML_WIKI, random.Random(3).randbytes(5000)):
            archive, result = compress_with_transform(data)
            self.assertEqual(decompress_with_transform(archive), data)
            self.assertGreater(len(archive), 0)
            self.assertGreater(len(compress_baseline(data)), 0)
            self.assertEqual(result.original_bytes, len(data))


if __name__ == "__main__":
    unittest.main()
