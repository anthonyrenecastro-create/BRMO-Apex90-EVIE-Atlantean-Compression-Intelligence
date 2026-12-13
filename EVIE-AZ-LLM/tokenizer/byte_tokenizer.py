"""Byte-level reference tokenizer for AZ-LLM (Gate 1).

Vocabulary is exactly 257 ids: byte values 0-255 plus EOS = 256.
There is no separate PAD id in the vocabulary; padding is handled by
explicit label/attention masks (see models.transformer), never by
pretending a byte value is padding. EOS is a real, trainable token and
must never be used as padding.
"""

from __future__ import annotations

VOCAB_SIZE = 257
EOS_ID = 256


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer. encode -> byte ids (+EOS), decode -> str."""

    vocab_size = VOCAB_SIZE
    eos_id = EOS_ID

    def encode(self, text: str, *, add_eos: bool = True) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_bytes(self, data: bytes, *, add_eos: bool = True) -> list[int]:
        ids = list(data)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, *, skip_eos: bool = True) -> str:
        out = bytearray()
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                if not skip_eos:
                    break
                continue
            if not 0 <= i < 256:
                raise ValueError(f"token id out of range: {i}")
            out.append(i)
        return bytes(out).decode("utf-8", errors="replace")
