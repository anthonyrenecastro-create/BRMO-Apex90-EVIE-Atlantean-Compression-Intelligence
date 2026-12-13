#!/usr/bin/env python3
"""Apex90 statistical compression prototype v0.

Pure-Python (stdlib only), deterministic, exact-lossless prototype:
  * 32-bit range (arithmetic) coder
  * Adaptive PPM-style order-0/1/2 predictors with escape/backoff (PPM-C-like)
  * Interpolated context-mixing predictor (order-2 <- order-1 <- order-0 <- uniform)
  * Optional long-range match predictor (hash chains over 4-byte sequences)
  * Self-describing archive header with original length + SHA-256
  * Malformed-archive rejection (bad magic/version/model/flags, truncation,
    length cap, SHA-256 mismatch). Output is only produced after verification.

This is a research prototype, not a competition submission. See README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
import tempfile

MAGIC = b"APX9"
VERSION = 1
HEADER = struct.Struct(">4sBBBQ32s")  # magic, version, model, flags, length, sha256
HEADER_SIZE = HEADER.size  # 47 bytes

MODEL_ORDER0 = 0
MODEL_ORDER1 = 1
MODEL_ORDER2 = 2
MODEL_MIXED = 3
MODEL_NAMES = {0: "order0", 1: "order1", 2: "order2", 3: "mixed"}
MODEL_IDS = {v: k for k, v in MODEL_NAMES.items()}

FLAG_MATCH = 0x01
KNOWN_FLAGS = FLAG_MATCH

ESCAPE = 256
# Range is renormalized to >= 2**24 before each symbol, so totals up to
# 2**15 keep range//total >= 512. PPM totals (counts + distinct) and the
# quantized mixed distribution both stay below this.
MAX_TOTAL_FREQ = 1 << 15
RESCALE_AT = 1 << 14
DEFAULT_MAX_ORIGINAL = 512 * 1024 * 1024  # decompression safety cap

MATCH_MIN = 4
MATCH_MAX = 258
MATCH_WINDOW = 1 << 20
MATCH_CANDIDATES = 16


class ArchiveError(ValueError):
    """Raised when an archive is malformed or fails verification."""


# --------------------------------------------------------------------------
# Range coder (LZMA-style byte range coder, 32-bit range)
# --------------------------------------------------------------------------
class RangeEncoder:
    __slots__ = ("low", "range", "cache", "cache_size", "out")

    def __init__(self) -> None:
        self.low = 0
        self.range = 1 << 32
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def _shift_low(self) -> None:
        low = self.low
        if low < 0xFF000000 or low >> 32:
            carry = low >> 32
            self.out.append((self.cache + carry) & 0xFF)
            fill = (0xFF + carry) & 0xFF
            for _ in range(self.cache_size - 1):
                self.out.append(fill)
            self.cache = (low >> 24) & 0xFF
            self.cache_size = 1
        else:
            self.cache_size += 1
        self.low = (low << 8) & 0xFFFFFFFF

    def encode(self, cum_freq: int, freq: int, total: int) -> None:
        if not (0 <= cum_freq and 0 < freq and cum_freq + freq <= total):
            raise ValueError("invalid frequency interval")
        if total > MAX_TOTAL_FREQ:
            raise ValueError("total frequency too large")
        self.range //= total
        self.low += cum_freq * self.range
        self.range *= freq
        while self.range < (1 << 24):
            self.range = (self.range << 8) & 0xFFFFFFFF
            self._shift_low()

    def encode_bit(self, bit: int, prob_one_num: int, prob_den: int = 1 << 12) -> None:
        """Encode one bit; prob_one_num/prob_den = P(bit=1)."""
        if bit:
            self.encode(prob_den - prob_one_num, prob_one_num, prob_den)
        else:
            self.encode(0, prob_den - prob_one_num, prob_den)

    def flush(self) -> bytes:
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class RangeDecoder:
    __slots__ = ("range", "code", "data", "pos")

    def __init__(self, data: bytes) -> None:
        if len(data) < 5:
            raise ArchiveError("payload too short")
        self.data = data
        self.pos = 5
        self.range = 1 << 32
        self.code = int.from_bytes(data[:5], "big")

    def _normalize(self) -> None:
        while self.range < (1 << 24):
            byte = self.data[self.pos] if self.pos < len(self.data) else 0
            self.pos += 1
            self.code = ((self.code << 8) | byte) & 0xFFFFFFFF
            self.range = (self.range << 8) & 0xFFFFFFFF

    def decode_cum(self, total: int) -> int:
        """Return cumulative frequency value in [0, total)."""
        self.range //= total
        cum = self.code // self.range
        return total - 1 if cum >= total else cum

    def update(self, cum_freq: int, freq: int) -> None:
        self.code -= cum_freq * self.range
        self.range *= freq
        self._normalize()

    def decode_bit(self, prob_one_num: int, prob_den: int = 1 << 12) -> int:
        cum = self.decode_cum(prob_den)
        if cum >= prob_den - prob_one_num:
            self.update(prob_den - prob_one_num, prob_one_num)
            return 1
        self.update(0, prob_den - prob_one_num)
        return 0


# --------------------------------------------------------------------------
# Adaptive binary bit models (for match flag / gamma-coded integers)
# --------------------------------------------------------------------------
class BitModel:
    """Adaptive P(1) estimator with counts, rescaled to stay bounded."""

    __slots__ = ("c0", "c1")

    def __init__(self) -> None:
        self.c0 = 1
        self.c1 = 1

    def prob_one(self) -> int:
        den = 1 << 12
        p = (self.c1 * den) // (self.c0 + self.c1)
        return min(max(p, 1), den - 1)

    def update(self, bit: int) -> None:
        if bit:
            self.c1 += 1
        else:
            self.c0 += 1
        if self.c0 + self.c1 >= 1 << 12:
            self.c0 = (self.c0 + 1) >> 1
            self.c1 = (self.c1 + 1) >> 1


class BitCoder:
    """Encode/decode bits and Elias-gamma integers with per-context models."""

    def __init__(self) -> None:
        self.models: dict[tuple, BitModel] = {}

    def _model(self, ctx: tuple) -> BitModel:
        m = self.models.get(ctx)
        if m is None:
            m = self.models[ctx] = BitModel()
        return m

    def encode_bit(self, enc: RangeEncoder, ctx: tuple, bit: int) -> None:
        m = self._model(ctx)
        enc.encode_bit(bit, m.prob_one())
        m.update(bit)

    def decode_bit(self, dec: RangeDecoder, ctx: tuple) -> int:
        m = self._model(ctx)
        bit = dec.decode_bit(m.prob_one())
        m.update(bit)
        return bit

    def encode_gamma(self, enc: RangeEncoder, field: str, value: int) -> None:
        """Elias gamma code for value >= 1."""
        if value < 1:
            raise ValueError("gamma value must be >= 1")
        bits = value.bit_length()
        for i in range(bits - 1):
            self.encode_bit(enc, (field, "unary", i), 0)
        self.encode_bit(enc, (field, "unary", bits - 1), 1)
        # Leading 1 bit is the unary terminator; send only lower bits.
        for i in range(bits - 2, -1, -1):
            self.encode_bit(enc, (field, "mantissa", i), (value >> i) & 1)

    def decode_gamma(self, dec: RangeDecoder, field: str, max_value: int) -> int:
        zeros = 0
        while self.decode_bit(dec, (field, "unary", zeros)) == 0:
            zeros += 1
            if zeros > 31:
                raise ArchiveError("gamma code too large")
        value = 1
        for i in range(zeros - 1, -1, -1):
            value = (value << 1) | self.decode_bit(dec, (field, "mantissa", i))
        if value > max_value:
            raise ArchiveError("gamma value out of range")
        return value


# --------------------------------------------------------------------------
# PPM-style adaptive context model (orders 0..2)
# --------------------------------------------------------------------------
class ContextCounts:
    __slots__ = ("counts", "total")

    def __init__(self) -> None:
        self.counts: dict[int, int] = {}
        self.total = 0

    @property
    def distinct(self) -> int:
        return len(self.counts)

    def add(self, symbol: int) -> None:
        self.counts[symbol] = self.counts.get(symbol, 0) + 1
        self.total += 1
        if self.total >= RESCALE_AT:
            new_counts = {}
            new_total = 0
            for sym, c in self.counts.items():
                c = (c + 1) >> 1
                new_counts[sym] = c
                new_total += c
            self.counts = new_counts
            self.total = new_total


class PPMModel:
    """Adaptive order-0/1/2 counts. Context = preceding bytes of the stream.

    Both encoder and decoder call update() for every byte (literal or
    match-copied) with the same history, so counts stay synchronized.
    """

    def __init__(self, max_order: int) -> None:
        self.max_order = max_order
        self.tables: list[dict[bytes, ContextCounts]] = [
            dict() for _ in range(max_order + 1)
        ]

    def _context(self, history: bytes | bytearray, order: int) -> bytes:
        if order == 0:
            return b""
        if len(history) < order:
            return bytes(history).rjust(order, b"\x00")
        return bytes(history[-order:])

    def counts_for(self, history: bytes | bytearray, order: int) -> ContextCounts | None:
        return self.tables[order].get(self._context(history, order))

    def update(self, history: bytes | bytearray, symbol: int) -> None:
        for order in range(self.max_order + 1):
            ctx = self._context(history, order)
            table = self.tables[order]
            cc = table.get(ctx)
            if cc is None:
                cc = table[ctx] = ContextCounts()
            cc.add(symbol)


def _ppm_interval(cc: ContextCounts | None, symbol: int) -> tuple[int, int, int] | None:
    """(cum, freq, total) for symbol (0..255) or ESCAPE in this context.

    PPM-C style: escape frequency = number of distinct symbols seen.
    Returns None if the symbol has zero frequency here (must escape first).
    An unseen/empty context gives escape frequency 1/1 (no information).
    """
    if cc is None or cc.total == 0:
        if symbol == ESCAPE:
            return (0, 1, 1)
        return None
    total = cc.total + cc.distinct
    if symbol == ESCAPE:
        return (cc.total, cc.distinct, total)
    freq = cc.counts.get(symbol, 0)
    if freq == 0:
        return None
    cum = 0
    for sym in sorted(cc.counts):
        if sym >= symbol:
            break
        cum += cc.counts[sym]
    return (cum, freq, total)


def _ppm_symbol_at(cc: ContextCounts | None, cum: int) -> tuple[int, int, int]:
    """Inverse of _ppm_interval: symbol whose interval contains cum."""
    if cc is None or cc.total == 0:
        return (ESCAPE, 0, 1)
    if cum >= cc.total:
        return (ESCAPE, cc.total, cc.distinct)
    acc = 0
    for sym in sorted(cc.counts):
        freq = cc.counts[sym]
        if cum < acc + freq:
            return (sym, acc, freq)
        acc += freq
    raise ArchiveError("cumulative frequency out of range")  # unreachable


def _mixed_frequencies(model: PPMModel, history: bytes | bytearray) -> list[int]:
    """Interpolated order-2/1/0 distribution quantized to frequencies.

    P_k(x) = (count_k(x) + esc_k * P_{k-1}(x)) / (total_k + esc_k),
    P_-1 = uniform. Computed sparsely: result = base + per-symbol increments.
    """
    base = 1.0 / 256.0
    increments: dict[int, float] = {}
    for order in range(0, model.max_order + 1):
        cc = model.counts_for(history, order)
        if cc is None or cc.total == 0:
            continue
        esc = float(cc.distinct)
        denom = cc.total + esc
        keep = esc / denom
        base *= keep
        increments = {s: v * keep for s, v in increments.items()}
        inv = 1.0 / denom
        for sym, c in cc.counts.items():
            increments[sym] = increments.get(sym, 0.0) + c * inv
    scale = 1 << 14  # + up to 256 min-frequency bumps stays < MAX_TOTAL_FREQ
    freqs = []
    for sym in range(256):
        p = base + increments.get(sym, 0.0)
        f = int(p * scale + 0.5)
        freqs.append(f if f >= 1 else 1)
    return freqs


# --------------------------------------------------------------------------
# Long-range match finder (encoder side only)
# --------------------------------------------------------------------------
class MatchFinder:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.chains: dict[bytes, list[int]] = {}

    def insert(self, pos: int) -> None:
        if pos + MATCH_MIN <= len(self.data):
            key = self.data[pos : pos + MATCH_MIN]
            chain = self.chains.get(key)
            if chain is None:
                self.chains[key] = [pos]
            else:
                chain.append(pos)

    def find(self, pos: int) -> tuple[int, int]:
        """Return (length, distance) of best match at pos, or (0, 0)."""
        data = self.data
        if pos + MATCH_MIN > len(data):
            return (0, 0)
        chain = self.chains.get(data[pos : pos + MATCH_MIN])
        if not chain:
            return (0, 0)
        max_len = min(MATCH_MAX, len(data) - pos)
        best_len = 0
        best_dist = 0
        checked = 0
        for cand in reversed(chain):
            dist = pos - cand
            if dist > MATCH_WINDOW:
                break
            if dist <= 0:
                continue
            length = MATCH_MIN
            # Overlapping matches are allowed (decoder copies byte by byte).
            while length < max_len and data[cand + length] == data[pos + length]:
                length += 1
            if length > best_len:
                best_len = length
                best_dist = dist
                if best_len >= max_len:
                    break
            checked += 1
            if checked >= MATCH_CANDIDATES:
                break
        return (best_len, best_dist)


def _match_worthwhile(length: int, distance: int) -> bool:
    # A match token costs roughly 2*log2(distance) + 2*log2(length) bits
    # (gamma codes) plus the flag bit. Short matches only pay when the
    # distance is tiny; benchmark v0 showed len>=6 matches regressing
    # synthetic XML (see BENCHMARKS.md history in README).
    if length >= 10:
        return True
    if length >= 6 and distance <= 256:
        return True
    if length >= MATCH_MIN and distance <= 16:
        return True
    return False


# --------------------------------------------------------------------------
# Compress / decompress
# --------------------------------------------------------------------------
def _encode_literal(enc: RangeEncoder, model: PPMModel, model_id: int,
                    history: bytearray, symbol: int) -> None:
    if model_id == MODEL_MIXED:
        freqs = _mixed_frequencies(model, history)
        total = sum(freqs)
        cum = sum(freqs[:symbol])
        enc.encode(cum, freqs[symbol], total)
    else:
        order = model_id  # 0, 1 or 2
        while order >= 0:
            cc = model.counts_for(history, order)
            interval = _ppm_interval(cc, symbol)
            if interval is not None:
                enc.encode(*interval)
                break
            enc.encode(*_ppm_interval(cc, ESCAPE))  # type: ignore[arg-type]
            order -= 1
        else:
            enc.encode(symbol, 1, 256)  # order -1: uniform
    model.update(history, symbol)


def _decode_literal(dec: RangeDecoder, model: PPMModel, model_id: int,
                    history: bytearray) -> int:
    if model_id == MODEL_MIXED:
        freqs = _mixed_frequencies(model, history)
        total = sum(freqs)
        cum = dec.decode_cum(total)
        acc = 0
        symbol = 255
        for sym, f in enumerate(freqs):
            if cum < acc + f:
                symbol = sym
                break
            acc += f
        dec.update(acc, freqs[symbol])
    else:
        order = model_id
        symbol = -1
        while order >= 0:
            cc = model.counts_for(history, order)
            total = 1 if (cc is None or cc.total == 0) else cc.total + cc.distinct
            cum = dec.decode_cum(total)
            sym, start, freq = _ppm_symbol_at(cc, cum)
            dec.update(start, freq)
            if sym != ESCAPE:
                symbol = sym
                break
            order -= 1
        if symbol < 0:
            cum = dec.decode_cum(256)
            dec.update(cum, 1)
            symbol = cum
    model.update(history, symbol)
    return symbol


def compress(data: bytes, model_id: int = MODEL_MIXED, use_match: bool = True) -> bytes:
    if model_id not in MODEL_NAMES:
        raise ValueError(f"unknown model id {model_id}")
    max_order = 2 if model_id == MODEL_MIXED else model_id
    model = PPMModel(max_order)
    bits = BitCoder()
    enc = RangeEncoder()
    history = bytearray()
    finder = MatchFinder(data) if use_match else None

    pos = 0
    n = len(data)
    while pos < n:
        length = distance = 0
        if finder is not None:
            length, distance = finder.find(pos)
        if finder is not None and _match_worthwhile(length, distance):
            bits.encode_bit(enc, ("match_flag",), 1)
            bits.encode_gamma(enc, "match_length", length - (MATCH_MIN - 1))
            bits.encode_gamma(enc, "match_distance", distance)
            for i in range(pos, pos + length):
                finder.insert(i)
                model.update(history, data[i])
                history.append(data[i])
            pos += length
        else:
            if finder is not None:
                bits.encode_bit(enc, ("match_flag",), 0)
                finder.insert(pos)
            symbol = data[pos]
            _encode_literal(enc, model, model_id, history, symbol)
            history.append(symbol)
            pos += 1

    payload = enc.flush() if n else b""
    flags = FLAG_MATCH if use_match else 0
    header = HEADER.pack(MAGIC, VERSION, model_id, flags, n,
                         hashlib.sha256(data).digest())
    return header + payload


def parse_header(archive: bytes) -> tuple[int, int, int, bytes, bytes]:
    """Return (model_id, flags, original_length, sha256_digest, payload)."""
    if len(archive) < HEADER_SIZE:
        raise ArchiveError("archive shorter than header")
    magic, version, model_id, flags, length, digest = HEADER.unpack(
        archive[:HEADER_SIZE])
    if magic != MAGIC:
        raise ArchiveError("bad magic")
    if version != VERSION:
        raise ArchiveError(f"unsupported version {version}")
    if model_id not in MODEL_NAMES:
        raise ArchiveError(f"unknown model id {model_id}")
    if flags & ~KNOWN_FLAGS:
        raise ArchiveError(f"unknown flags {flags:#x}")
    return model_id, flags, length, digest, archive[HEADER_SIZE:]


def decompress(archive: bytes, max_original: int = DEFAULT_MAX_ORIGINAL) -> bytes:
    model_id, flags, length, digest, payload = parse_header(archive)
    if length > max_original:
        raise ArchiveError(
            f"declared original length {length} exceeds cap {max_original}")
    if length == 0:
        if hashlib.sha256(b"").digest() != digest:
            raise ArchiveError("SHA-256 mismatch for empty payload")
        return b""
    if len(payload) < 5:
        raise ArchiveError("payload truncated")

    use_match = bool(flags & FLAG_MATCH)
    max_order = 2 if model_id == MODEL_MIXED else model_id
    model = PPMModel(max_order)
    bits = BitCoder()
    dec = RangeDecoder(payload)
    out = bytearray()

    while len(out) < length:
        if use_match and bits.decode_bit(dec, ("match_flag",)) == 1:
            mlen = bits.decode_gamma(dec, "match_length",
                                     MATCH_MAX - (MATCH_MIN - 1)) + (MATCH_MIN - 1)
            dist = bits.decode_gamma(dec, "match_distance", MATCH_WINDOW)
            if dist > len(out):
                raise ArchiveError("match distance beyond start of output")
            if len(out) + mlen > length:
                raise ArchiveError("match overruns declared length")
            start = len(out) - dist
            for i in range(mlen):
                byte = out[start + i]
                model.update(out, byte)
                out.append(byte)
        else:
            out.append(_decode_literal(dec, model, model_id, out))

    if len(out) != length:
        raise ArchiveError("decoded length mismatch")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ArchiveError("SHA-256 mismatch")
    return bytes(out)


def verify(archive: bytes, original: bytes | None = None) -> dict:
    model_id, flags, length, digest, payload = parse_header(archive)
    restored = decompress(archive)
    info = {
        "model": MODEL_NAMES[model_id],
        "match": bool(flags & FLAG_MATCH),
        "original_bytes": length,
        "archive_bytes": len(archive),
        "payload_bytes": len(payload),
        "header_bytes": HEADER_SIZE,
        "sha256": digest.hex(),
        "restored_sha256": hashlib.sha256(restored).hexdigest(),
        "verified": True,
    }
    if original is not None:
        info["matches_original"] = restored == original
        if not info["matches_original"]:
            raise ArchiveError("restored data differs from supplied original")
    return info


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _write_atomic(path: str, data: bytes) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".apex90-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="apex90", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compress")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", choices=sorted(MODEL_IDS), default="mixed")
    p.add_argument("--match", dest="match", action="store_true", default=True)
    p.add_argument("--no-match", dest="match", action="store_false")

    p = sub.add_parser("decompress")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--max-original", type=int, default=DEFAULT_MAX_ORIGINAL)

    p = sub.add_parser("verify")
    p.add_argument("archive")
    p.add_argument("original", nargs="?")

    p = sub.add_parser("info")
    p.add_argument("archive")

    args = parser.parse_args(argv)
    try:
        if args.command == "compress":
            with open(args.input, "rb") as fh:
                data = fh.read()
            archive = compress(data, MODEL_IDS[args.model], args.match)
            # Self-check before writing anything.
            if decompress(archive) != data:
                raise ArchiveError("internal round-trip check failed")
            _write_atomic(args.output, archive)
            print(f"{len(data)} -> {len(archive)} bytes "
                  f"(model={args.model}, match={args.match}, "
                  f"sha256={hashlib.sha256(data).hexdigest()})")
        elif args.command == "decompress":
            with open(args.input, "rb") as fh:
                archive = fh.read()
            data = decompress(archive, max_original=args.max_original)
            _write_atomic(args.output, data)
            print(f"restored {len(data)} bytes, SHA-256 verified")
        elif args.command == "verify":
            with open(args.archive, "rb") as fh:
                archive = fh.read()
            original = None
            if args.original:
                with open(args.original, "rb") as fh:
                    original = fh.read()
            info = verify(archive, original)
            for key, value in info.items():
                print(f"{key}: {value}")
        elif args.command == "info":
            with open(args.archive, "rb") as fh:
                archive = fh.read()
            model_id, flags, length, digest, payload = parse_header(archive)
            print(f"model: {MODEL_NAMES[model_id]}")
            print(f"match: {bool(flags & FLAG_MATCH)}")
            print(f"original_bytes: {length}")
            print(f"archive_bytes: {len(archive)}")
            print(f"payload_bytes: {len(payload)}")
            print(f"sha256: {digest.hex()}")
    except (ArchiveError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
