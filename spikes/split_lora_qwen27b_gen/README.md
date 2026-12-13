# Split-LoRA generalisation run: Qwen/Qwen3.8-27B on Kaggle T4x2

Private Kaggle kernel `smokedatascience/shipba-optc-qwen27b-gen`, status `COMPLETE`, 1789.8 s wall time.
All numbers below are copied from `results/results.json`; nothing is estimated.

## Setup
- Model `Qwen/Qwen3.8-27B`, split at K=32. Stage 0 (embed + layers 0..31) runs on GPU 0. Stage 1 (layers 32..63 + norm + lm_head) runs on GPU 1.
- The two stages are separate OS processes. They talk over HTTP with SBC1 binary frames (activations in fp16, gradients in fp32).
- NF4 base weights. LoRA r=16, alpha=32, on q/k/v/o_proj, in_proj_qkv and out_proj. 15.466M LoRA params per stage (160 tensors).
- Task: Spanish message -> fixed JSON schema (intencion, persona, fecha, hora, lugar, monto_ars).
- 80 train examples from 29 templates. 20 held-out examples from 10 *different* templates.
- lr 2e-4 (3 warmup steps, then cosine), micro batch 1, grad_accum 4, 2 epochs = 40 optimizer steps (39 applied, 1 skipped by the stage-0 overflow guard).

## Results (held-out, n=20)
| metric | before | after |
|---|---|---|
| held-out loss (token mean) | 0.9350 | 0.0040 (epoch 1: 0.0067) |
| valid JSON | 0.85 | 1.00 |
| exact schema | 0.00 | 1.00 |
| exact match (all 6 fields) | 0.00 | 0.90 |
| field acc intencion / persona / fecha / hora / lugar / monto_ars | 0.00 / 0.10 / 0.30 / 0.15 / 0.15 / 0.00 | 1.00 / 1.00 / 0.95 / 1.00 / 0.95 / 1.00 |

Train loss: mean 0.2364 in epoch 1, then 0.00176 in epoch 2. Per-micro-step curve: `results/train_curve.csv`.
Before/after generations: `results/gen_examples.md`.

## Systems
- Peak torch memory: GPU 0 (stage 0) 6.394 GiB, GPU 1 (stage 1) 8.766 GiB. nvidia-smi after training: 6845 MiB and 9297 MiB of 15360 MiB.
- Micro-step latency median 2677.1 ms (p90 2777.6). Network round trip median 1421.2 ms, of which stage 1 compute is 1411.7 ms. Stage 0 forward 432.8 ms, backward 810.8 ms.
- Wire per micro-step (median): request 1,009,691.5 B, response 2,017,520.5 B. Total for training: 163,128,836 B sent, 325,956,141 B received.
- Generation: greedy, KV cache (the cache matched no-cache decoding on the first 8 tokens), about 127-130 ms per token.

## Save / reload check
- Adapters (not committed, binary): stage0_lora.safetensors 61,888,456 B, sha256 4395226263c1b0e9c8833bec5a684c3ff710abff13c5204ee1d5a79b3c291acd; stage1_lora.safetensors 61,888,456 B, sha256 a784109708bfdb3be9d2ac29ea60a4ad2d7726835412115ca35dfd080c7263d7.
- After fresh re-init, loss on the first 2 held-out examples was 0.9642. After reloading both files, held-out loss was 0.004016874 (rel diff 0.0 vs post-train) and all 5 generations were identical. Result: PASS.

## Caveats
- The task is synthetic and the schema is easy to learn. Held-out templates differ from the train ones, but the domain is the same.
- Stage 1 startup dry run at T=160 with random input was not finite in fp16 (`dryrun_finite: false`). All 160 real train micro-steps were finite on stage 1 and no stage-1 optimizer step was skipped.
- 1 held-out example still got the wrong date ("salimos mañana" -> 2026-06-20 instead of 2026-06-19).

## Files
- `kaggle/run.py`, `kaggle/kernel-metadata.json`: the exact kernel that ran.
- `results/`: results.json, gen_examples.md, train_curve.csv, stage0.log, stage1.log, stage1_metrics.json, kaggle_kernel.log.

> **Package:** this run is now reusable as the `split-lora` package at the repo root (`split_lora/`, `split-lora` CLI). See `README.md` and `docs/quickstart-3node-venue.md`. Nothing in this directory changed.
