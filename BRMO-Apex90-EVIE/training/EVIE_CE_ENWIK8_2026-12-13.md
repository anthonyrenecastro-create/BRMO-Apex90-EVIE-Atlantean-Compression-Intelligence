# EVIE-CE enwik8 training — 2026-12-13

PyTorch 2.15.0+cpu, 4 threads. Preset `evie-ce-2m`: d_model 288, 2 layers, 4 heads, context 256, 2,066,112 parameters.
Dataset enwik8 SHA-256 `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`; train first 90,000,000 bytes, hold out final 10,000,000 bytes.
Batch 32, AdamW, base LR 0.0006, warmup+cosine.

## Runs

- Smoke, 20 steps, batch 16: held-out 65,536 bytes improved 7.993 → 5.204 bpb.
- First main run, target 1,200 steps: interrupted by runtime restart at step 275, no checkpoint; last train loss 2.728 bpb at 2,252,800 tokens.
- Checkpointed relaunch, target 600 steps: terminated by SIGTERM after step 200 checkpoint. Periodic checkpoints at steps 100 and 200 were saved locally (24,812,111 bytes each including optimizer state; not pushed).
- Step-200 checkpoint SHA-256 `dc8842643c137c86dfe2f0fee01f222e225deecef53127acacbe9b4edbc562e4`.
- Held-out evaluation of step-200 checkpoint on 1,048,576 bytes: **2.970 bpb** (2.0588 nats/byte), down from initial 7.977 bpb on same slice.
- Tokens seen by step 200: 1,638,400.

## Interpretation

The transformer learns real enwik8 structure, but at this training scale its 2.970 bpb held-out cross-entropy is still worse than the native statistical mixed+match archive rate of 2.251 bpb on full enwik8 and xz-9 at 1.989 bpb. This is not yet evidence of net compression benefit. Weight storage for this preset would be 2,066,224 bytes INT8 or 1,033,168 bytes INT4 before counted-twice submission accounting; quantized accuracy is unmeasured.

Next gates: resume from step-200 checkpoint for substantially more tokens, evaluate INT8/INT4 degradation, implement deterministic fixed-point inference, and test neural/statistical mixing by total counted archive size rather than loss alone.
