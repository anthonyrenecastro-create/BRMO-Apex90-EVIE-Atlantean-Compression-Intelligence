# EVIE-CE GPU apples-to-apples protocol

Question: does EVIE-CE learn faster per token, per wall-clock second, or per watt-hour than a comparable byte transformer?

## Fixed controls
- Dataset enwik9 SHA-256 `159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`
- Train first 990,000,000 bytes; hold out final 10,000,000; evaluate same 262,144-byte slice
- Same seed, batch 32, context 256, AdamW, LR schedule, token checkpoints at 600/1,400/3,000/6,200 steps
- Report held-out bpb, tokens/sec, wall time, GPU model, peak memory, and energy if measurable (nvidia-smi power samples integrated over time)

## Arms
1. EVIE-CE 2m (288d, 2L, 4H, tied head, RoPE, RMSNorm) — CPU reference: 1.879 bpb @3,000 steps / ~24.6M tokens
2. Parameter-matched conventional byte transformer (learned positions, biases, untied head, LayerNorm/GELU) adjusted to within 1% parameter count
3. Optional larger EVIE-CE preset (4m/6m) to measure scaling, not part of the controlled comparison

## Run
```
python3 training/train_torch.py --data enwik9 --expected-bytes 1000000000 \
  --train-bytes 990000000 --preset evie-ce-2m --steps 6200 \
  --batch-size 32 --lr 0.0005 --eval-bytes 262144 --device cuda \
  --out-dir evie-ce-enwik9-gpu
```
Larger batch sizes may be used for throughput arms only; the controlled arm keeps batch 32 so optimization trajectory stays comparable. Any batch/LR change must be reported as a separate arm.
