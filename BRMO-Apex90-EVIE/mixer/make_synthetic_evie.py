#!/usr/bin/env python3
"""Write a synthetic EVP1 probability-dump file to exercise the EVIE hook.

Modes:
  neutral  P(bit=1)=0.5 everywhere (must not help; checks plumbing cost)
  oracle   P(true bit)=0.9 (upper-bound plumbing check, NOT a real predictor)

Real EVIE export: for each byte position, EVIE outputs a 256-way byte
distribution. Convert to bit-conditional probabilities MSB-first:
  P(bit_k=1 | prefix) = sum_{byte: prefix matches, bit_k=1} P(byte)
                        / sum_{byte: prefix matches} P(byte)
quantize to u16 scale 4096, clamp [1,4095].
"""
import struct, sys

mode, src_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
data = open(src_path, "rb").read()
with open(out_path, "wb") as f:
    f.write(b"EVP1")
    f.write(struct.pack("<QII", len(data), 4096, 0))
    for byte in data:
        for b in range(7, -1, -1):
            if mode == "neutral":
                p = 2048
            elif mode == "oracle":
                p = 3686 if (byte >> b) & 1 else 410
            else:
                raise SystemExit("mode must be neutral|oracle")
            f.write(struct.pack("<H", p))
print(f"wrote {out_path}: {len(data)} bytes, mode={mode}")
