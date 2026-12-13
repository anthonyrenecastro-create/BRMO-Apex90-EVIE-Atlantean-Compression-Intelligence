#!/usr/bin/env python3
"""Hieromath reversible structural transform for Apex90.

Exact, byte-for-byte reversible transform. No lossy substitution: every
token either expands from a dictionary stored (and counted) in the
container header, or carries enough side information (case code, field
width, delta) to reconstruct the original bytes exactly. The container
carries the original length and SHA-256; decoding verifies both.

Components (each independently toggleable for ablation):
  markup    XML/wiki markup tokens (tags, [[ ]], {{ }}, entities,
            heading runs) replaced by dictionary references.
  words     Frequent ASCII words replaced by dictionary references.
            Dictionary stores the lowercase form; a case code restores
            lower / Capitalized / UPPER forms exactly.
  case      Capitalized/UPPER words not in the dictionary are emitted
            as case-code + lowercase bytes.
  numbers   Digit runs (IDs, years, counts) delta-coded against the
            previous number, with field width preserved (leading
            zeros restored). ISO timestamps/date-times delta-coded
            in seconds/days against the previous timestamp.
  templates Repeated template/attribute heads (e.g. ``{{cite web|``,
            ``<ref name="``) replaced by dictionary references.

Stream format: literal bytes pass through; byte 0x00 is the escape
introducer. ``0x00 0x00`` is a literal NUL. Other second bytes are
opcodes (see OP_* constants). Varints are unsigned LEB128; signed
deltas are zigzag-encoded varints.

Container format:
  magic b"HTR1", flags byte, original length varint, SHA-256 (32 B),
  markup dictionary, word dictionary, template dictionary
  (each: count varint, then per entry length varint + raw bytes),
  then the transformed stream.

Accounting: ``transform()`` returns the container plus a breakdown of
header / dictionary / metadata / stream bytes so every required byte
is counted. Dictionaries are dynamic (built from the input) and stored
in the container; there is no uncounted static table.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

MAGIC = b"HTR1"
ESC = 0x00
OP_LITERAL_ZERO = 0
OP_MARKUP = 1
OP_WORD = 2
OP_NUMBER = 3
OP_TIMESTAMP = 4
OP_TEMPLATE = 5
OP_CASE_WORD = 6

FLAG_MARKUP = 0x01
FLAG_WORDS = 0x02
FLAG_CASE = 0x04
FLAG_NUMBERS = 0x08
FLAG_TEMPLATES = 0x10
KNOWN_FLAGS = FLAG_MARKUP | FLAG_WORDS | FLAG_CASE | FLAG_NUMBERS | FLAG_TEMPLATES

CASE_LOWER = 0
CASE_CAPITALIZED = 1
CASE_UPPER = 2

MAX_DICT_ENTRIES = 4096
MAX_ORIGINAL = 512 * 1024 * 1024


class TransformError(ValueError):
    """Raised when a transform container is malformed or fails checks."""


@dataclass(frozen=True)
class TransformConfig:
    markup: bool = True
    words: bool = True
    case: bool = True
    numbers: bool = True
    templates: bool = True
    # Minimum estimated net saving (bytes) for a dictionary entry.
    min_entry_saving: int = 4
    max_dict_entries: int = MAX_DICT_ENTRIES

    @property
    def flags(self) -> int:
        f = 0
        if self.markup:
            f |= FLAG_MARKUP
        if self.words:
            f |= FLAG_WORDS
        if self.case:
            f |= FLAG_CASE
        if self.numbers:
            f |= FLAG_NUMBERS
        if self.templates:
            f |= FLAG_TEMPLATES
        return f

    @classmethod
    def from_flags(cls, flags: int) -> "TransformConfig":
        if flags & ~KNOWN_FLAGS:
            raise TransformError(f"unknown transform flags {flags:#x}")
        return cls(
            markup=bool(flags & FLAG_MARKUP),
            words=bool(flags & FLAG_WORDS),
            case=bool(flags & FLAG_CASE),
            numbers=bool(flags & FLAG_NUMBERS),
            templates=bool(flags & FLAG_TEMPLATES),
        )


@dataclass
class TransformResult:
    container: bytes
    original_bytes: int
    header_bytes: int          # magic+flags+length+sha256
    dictionary_bytes: int      # all three dictionaries incl. counts/lengths
    markup_dict_bytes: int
    word_dict_bytes: int
    template_dict_bytes: int
    stream_bytes: int          # transformed token stream
    markup_entries: int
    word_entries: int
    template_entries: int
    token_counts: dict = field(default_factory=dict)

    @property
    def metadata_bytes(self) -> int:
        return self.header_bytes + self.dictionary_bytes

    @property
    def total_bytes(self) -> int:
        return len(self.container)

    def accounting(self) -> dict:
        return {
            "original_bytes": self.original_bytes,
            "container_bytes": self.total_bytes,
            "header_bytes": self.header_bytes,
            "dictionary_bytes": self.dictionary_bytes,
            "markup_dict_bytes": self.markup_dict_bytes,
            "word_dict_bytes": self.word_dict_bytes,
            "template_dict_bytes": self.template_dict_bytes,
            "metadata_bytes": self.metadata_bytes,
            "stream_bytes": self.stream_bytes,
            "markup_entries": self.markup_entries,
            "word_entries": self.word_entries,
            "template_entries": self.template_entries,
            "token_counts": dict(self.token_counts),
        }


# ----------------------------------------------------------------------
# Varints
# ----------------------------------------------------------------------
def _enc_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint must be non-negative")
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_zigzag(value: int) -> bytes:
    return _enc_varint((value << 1) ^ (value >> 63) if value >= 0
                       else ((-value << 1) - 1))


class _Reader:
    __slots__ = ("data", "pos")

    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    def byte(self) -> int:
        if self.pos >= len(self.data):
            raise TransformError("unexpected end of container")
        b = self.data[self.pos]
        self.pos += 1
        return b

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise TransformError("unexpected end of container")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def varint(self, max_value: int = 1 << 62) -> int:
        result = 0
        shift = 0
        while True:
            b = self.byte()
            result |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
            if shift > 63:
                raise TransformError("varint too large")
        if result > max_value:
            raise TransformError("varint out of range")
        return result

    def zigzag(self) -> int:
        v = self.varint()
        return (v >> 1) if not (v & 1) else -((v + 1) >> 1)


# ----------------------------------------------------------------------
# Candidate patterns (bytes regexes; input is never assumed UTF-8)
# ----------------------------------------------------------------------
# ISO timestamp / date. Calendar validity is NOT assumed for encoding:
# conversion uses a days-from-civil formula that is exact for any
# 4-digit year and month 01-12 / day 01-31 fields as written, and the
# inverse reproduces the same fields. Out-of-range fields are not
# matched (they fall through to number/literal handling).
_TIMESTAMP_RE = re.compile(
    rb"(?P<date>\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))"
    rb"(?:T(?P<time>(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d)(?P<z>Z)?)?"
)
# Template / attribute heads: {{name| , {{name}} handled by markup,
# <tag attr=" , <tag attr=' . Longest-first via alternation order.
_TEMPLATE_RE = re.compile(
    rb"\{\{[A-Za-z][A-Za-z0-9 _-]{1,40}\|"
    rb"|</?[A-Za-z][A-Za-z0-9:._-]* [A-Za-z][A-Za-z0-9:._-]*=[\"']"
    rb"|\[\[[A-Za-z][A-Za-z0-9 _-]{1,40}\|"
)
_MARKUP_RE = re.compile(
    rb"</?[A-Za-z][A-Za-z0-9:._-]* ?/?>"          # <tag>, </tag>, <tag />
    rb"|<[A-Za-z][A-Za-z0-9:._-]*"                # <tag  (attrs follow)
    rb"|\[\[|\]\]|\{\{|\}\}|\{\||\|\}|\|-|!!"      # wiki link/template/table
    rb"|&(?:amp|lt|gt|quot|apos|nbsp);|&#\d+;"    # entities
    rb"|={2,6}(?=[ \t])|(?<=[ \t])={2,6}"          # heading runs
    rb"|<ref[^>]{0,60}>|</ref>"                    # refs with attributes
    rb"|<!--|-->"
)
_WORD_RE = re.compile(rb"[A-Za-z]{3,}")
_NUMBER_RE = re.compile(rb"\d{2,18}(?!\d)")

# Master scanner. Alternation order = priority at a given position.
_TOKEN_RE = re.compile(
    rb"(?P<ts>\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    rb"(?:T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\dZ?)?)"
    rb"|(?P<template>\{\{[A-Za-z][A-Za-z0-9 _-]{1,40}\|"
    rb"|</?[A-Za-z][A-Za-z0-9:._-]* [A-Za-z][A-Za-z0-9:._-]*=[\"']"
    rb"|\[\[[A-Za-z][A-Za-z0-9 _-]{1,40}\|)"
    rb"|(?P<markup></?[A-Za-z][A-Za-z0-9:._-]* ?/?>"
    rb"|<[A-Za-z][A-Za-z0-9:._-]*"
    rb"|\[\[|\]\]|\{\{|\}\}|\{\||\|\}|\|-|!!"
    rb"|&(?:amp|lt|gt|quot|apos|nbsp);|&#\d+;"
    rb"|={2,6}(?=[ \t])|(?<=[ \t])={2,6}"
    rb"|<ref[^>]{0,60}>|<!--|-->)"
    rb"|(?P<word>[A-Za-z]{3,})"
    rb"|(?P<number>\d{2,18}(?!\d))"
)


def _case_of(word: bytes) -> int | None:
    """Case code if word is lower/Capitalized/UPPER, else None."""
    if word.islower():
        return CASE_LOWER
    if word.isupper():
        return CASE_UPPER
    if word[:1].isupper() and word[1:].islower():
        return CASE_CAPITALIZED
    return None


def _apply_case(lower: bytes, case: int) -> bytes:
    if case == CASE_LOWER:
        return lower
    if case == CASE_UPPER:
        return lower.upper()
    if case == CASE_CAPITALIZED:
        return lower[:1].upper() + lower[1:]
    raise TransformError(f"bad case code {case}")


def _days_from_civil(y: int, m: int, d: int) -> int:
    """Howard Hinnant's algorithm; exact inverse of _civil_from_days."""
    y -= 1 if m <= 2 else 0
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    mp = (m + 9) % 12
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _civil_from_days(z: int) -> tuple[int, int, int]:
    z += 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    return (y + 1 if m <= 2 else y), m, d


def _timestamp_value(token: bytes) -> tuple[int, int]:
    """Return (value, format): format 0=date(days), 1=datetime s,
    2=datetime s with trailing Z."""
    y, m, d = int(token[0:4]), int(token[5:7]), int(token[8:10])
    days = _days_from_civil(y, m, d)
    if len(token) == 10:
        return days, 0
    hh, mm, ss = int(token[11:13]), int(token[14:16]), int(token[17:19])
    fmt = 2 if token.endswith(b"Z") else 1
    return days * 86400 + hh * 3600 + mm * 60 + ss, fmt


def _timestamp_bytes(value: int, fmt: int) -> bytes:
    if fmt == 0:
        y, m, d = _civil_from_days(value)
        return f"{y:04d}-{m:02d}-{d:02d}".encode()
    if fmt not in (1, 2):
        raise TransformError(f"bad timestamp format {fmt}")
    days, rem = divmod(value, 86400)
    y, m, d = _civil_from_days(days)
    hh, rem = divmod(rem, 3600)
    mm, ss = divmod(rem, 60)
    out = f"{y:04d}-{m:02d}-{d:02d}T{hh:02d}:{mm:02d}:{ss:02d}".encode()
    return out + b"Z" if fmt == 2 else out


# ----------------------------------------------------------------------
# Dictionary selection: keep an entry only if estimated net saving
# (occurrences * (len - token_cost) - stored entry cost) clears the bar.
# Token cost estimate: ESC + opcode + varint id (+ case byte for words).
# ----------------------------------------------------------------------
def _select_dictionary(counter: Counter, config: TransformConfig,
                       token_cost: int) -> list[bytes]:
    scored = []
    for entry, freq in counter.items():
        saving = freq * (len(entry) - token_cost) - (len(entry) + 1)
        if saving >= config.min_entry_saving:
            scored.append((-saving, entry))
    scored.sort()
    return [e for _, e in scored[:config.max_dict_entries]]


def _scan(data: bytes, config: TransformConfig):
    """Yield (kind, token) covering data exactly, in order.

    kind in {literal, ts, template, markup, word, number}. Components
    that are disabled degrade to literal bytes (merged into runs).
    """
    pos = 0
    n = len(data)
    literal_start = 0

    def enabled(kind: str) -> bool:
        return {
            "ts": config.numbers,
            "template": config.templates,
            "markup": config.markup,
            "word": config.words or config.case,
            "number": config.numbers,
        }[kind]

    for m in _TOKEN_RE.finditer(data):
        kind = m.lastgroup
        if not enabled(kind):
            continue
        if kind == "word" and _case_of(m.group()) is None:
            continue  # mixed-case word: literal (exactness first)
        if m.start() > literal_start:
            yield "literal", data[literal_start:m.start()]
        yield kind, m.group()
        literal_start = m.end()
    if literal_start < n:
        yield "literal", data[literal_start:]


def transform(data: bytes,
              config: TransformConfig | None = None) -> TransformResult:
    config = config or TransformConfig()
    tokens = list(_scan(data, config))

    markup_counter: Counter = Counter()
    word_counter: Counter = Counter()
    template_counter: Counter = Counter()
    for kind, tok in tokens:
        if kind == "markup":
            markup_counter[tok] += 1
        elif kind == "template":
            template_counter[tok] += 1
        elif kind == "word" and config.words:
            word_counter[tok.lower()] += 1

    markup_dict = _select_dictionary(markup_counter, config, token_cost=3) \
        if config.markup else []
    template_dict = _select_dictionary(template_counter, config, token_cost=3) \
        if config.templates else []
    word_dict = _select_dictionary(word_counter, config, token_cost=4) \
        if config.words else []
    markup_id = {e: i for i, e in enumerate(markup_dict)}
    template_id = {e: i for i, e in enumerate(template_dict)}
    word_id = {e: i for i, e in enumerate(word_dict)}

    stream = bytearray()
    counts: Counter = Counter()
    prev_number = 0
    prev_ts = 0

    def emit_literal(raw: bytes) -> None:
        # Escape NUL bytes; everything else passes through.
        if b"\x00" not in raw:
            stream.extend(raw)
        else:
            for b in raw:
                if b == ESC:
                    stream.extend(b"\x00\x00")
                else:
                    stream.append(b)
        counts["literal_bytes"] += len(raw)

    for kind, tok in tokens:
        if kind == "literal":
            emit_literal(tok)
        elif kind == "markup" and tok in markup_id:
            stream += bytes((ESC, OP_MARKUP)) + _enc_varint(markup_id[tok])
            counts["markup"] += 1
        elif kind == "template" and tok in template_id:
            stream += bytes((ESC, OP_TEMPLATE)) + _enc_varint(template_id[tok])
            counts["template"] += 1
        elif kind == "word":
            case = _case_of(tok)
            lower = tok.lower()
            if config.words and lower in word_id:
                stream += bytes((ESC, OP_WORD)) + _enc_varint(word_id[lower])
                stream.append(case)
                counts["word"] += 1
            elif config.case and case in (CASE_CAPITALIZED, CASE_UPPER) \
                    and len(tok) >= 4:
                stream += bytes((ESC, OP_CASE_WORD, case))
                stream += _enc_varint(len(lower)) + lower
                counts["case_word"] += 1
            else:
                emit_literal(tok)
        elif kind == "number":
            value = int(tok)
            stream += bytes((ESC, OP_NUMBER, len(tok)))
            stream += _enc_zigzag(value - prev_number)
            prev_number = value
            counts["number"] += 1
        elif kind == "ts":
            value, fmt = _timestamp_value(tok)
            stream += bytes((ESC, OP_TIMESTAMP, fmt))
            stream += _enc_zigzag(value - prev_ts)
            prev_ts = value
            counts["timestamp"] += 1
        else:
            emit_literal(tok)

    def dict_section(entries: list[bytes]) -> bytes:
        out = bytearray(_enc_varint(len(entries)))
        for e in entries:
            out += _enc_varint(len(e)) + e
        return bytes(out)

    header = MAGIC + bytes((config.flags,)) \
        + _enc_varint(len(data)) + hashlib.sha256(data).digest()
    markup_sec = dict_section(markup_dict)
    word_sec = dict_section(word_dict)
    template_sec = dict_section(template_dict)
    container = header + markup_sec + word_sec + template_sec + bytes(stream)
    return TransformResult(
        container=container,
        original_bytes=len(data),
        header_bytes=len(header),
        dictionary_bytes=len(markup_sec) + len(word_sec) + len(template_sec),
        markup_dict_bytes=len(markup_sec),
        word_dict_bytes=len(word_sec),
        template_dict_bytes=len(template_sec),
        stream_bytes=len(stream),
        markup_entries=len(markup_dict),
        word_entries=len(word_dict),
        template_entries=len(template_dict),
        token_counts=dict(counts),
    )


def _read_dictionary(reader: _Reader) -> list[bytes]:
    count = reader.varint(max_value=1 << 20)
    entries = []
    for _ in range(count):
        entries.append(reader.take(reader.varint(max_value=1 << 20)))
    return entries


def inverse(container: bytes, max_original: int = MAX_ORIGINAL) -> bytes:
    if len(container) < len(MAGIC) + 1:
        raise TransformError("container too short")
    if container[:len(MAGIC)] != MAGIC:
        raise TransformError("bad magic")
    reader = _Reader(container, len(MAGIC))
    flags = reader.byte()
    TransformConfig.from_flags(flags)  # validates flags
    original_len = reader.varint()
    if original_len > max_original:
        raise TransformError("declared original length exceeds cap")
    digest = reader.take(32)
    markup_dict = _read_dictionary(reader)
    word_dict = _read_dictionary(reader)
    template_dict = _read_dictionary(reader)

    out = bytearray()
    prev_number = 0
    prev_ts = 0
    data = container
    pos = reader.pos
    n = len(data)
    while pos < n:
        b = data[pos]
        pos += 1
        if b != ESC:
            out.append(b)
            continue
        if pos >= n:
            raise TransformError("truncated escape")
        op = data[pos]
        pos += 1
        sub = _Reader(data, pos)
        if op == OP_LITERAL_ZERO:
            out.append(0)
        elif op == OP_MARKUP:
            idx = sub.varint()
            if idx >= len(markup_dict):
                raise TransformError("markup id out of range")
            out += markup_dict[idx]
        elif op == OP_TEMPLATE:
            idx = sub.varint()
            if idx >= len(template_dict):
                raise TransformError("template id out of range")
            out += template_dict[idx]
        elif op == OP_WORD:
            idx = sub.varint()
            if idx >= len(word_dict):
                raise TransformError("word id out of range")
            out += _apply_case(word_dict[idx], sub.byte())
        elif op == OP_CASE_WORD:
            case = sub.byte()
            out += _apply_case(sub.take(sub.varint(max_value=1 << 20)), case)
        elif op == OP_NUMBER:
            width = sub.byte()
            if width == 0 or width > 18:
                raise TransformError("bad number width")
            value = prev_number + sub.zigzag()
            if value < 0:
                raise TransformError("negative number value")
            prev_number = value
            digits = str(value).encode()
            if len(digits) > width:
                raise TransformError("number wider than declared width")
            out += digits.rjust(width, b"0")
        elif op == OP_TIMESTAMP:
            fmt = sub.byte()
            value = prev_ts + sub.zigzag()
            prev_ts = value
            out += _timestamp_bytes(value, fmt)
        else:
            raise TransformError(f"unknown opcode {op}")
        pos = sub.pos
        if len(out) > original_len:
            raise TransformError("decoded output overruns declared length")

    if len(out) != original_len:
        raise TransformError(
            f"decoded length {len(out)} != declared {original_len}")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise TransformError("SHA-256 mismatch")
    return bytes(out)
