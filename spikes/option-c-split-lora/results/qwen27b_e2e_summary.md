# Qwen3.8-27B end-to-end Split-QLoRA: MacBook Air M5 (MLX) ↔ Kaggle T4×2 (CUDA NF4)

Measured on 13 Dec 2026 (00:50–01:07 ART, UTC-3). Model: `Qwen/Qwen3.8-27B` (64 layers, hidden 5120), cut at K=32.

Stage 0 and Stage 1 exchange `H_32` (forward) and `dL/dH_32` (backward) as SBC1 binary HTTP frames over cloudflared quick tunnels, with a rendezvous on the Mac and a per-run bearer token.

> **Not in this commit yet:** the Mac Stage-0 scripts and the raw JSON results (`qwen27b_e2e_metrics.json`, `qwen27b_e2e_client.log`, `qwen27b_stage1_kaggle_metrics.json`, `stage0_smoke_m5.json`, plus the README) are ready in `/Users/christianrojas/project/shipba-persona-patch-optc/spikes/split_lora_qwen27b/` on the MacBook Air. They will be committed from the Mac. The numbers below were checked against those raw files and against the Kaggle Stage-1 server metrics.

## Setup

| | Stage 0: MacBook Air M5 16 GB (MLX 0.32.5, mlx-lm 0.32.2) | Stage 1: Kaggle 2× Tesla T4 (torch 2.11, transformers 5.20.2, PEFT 0.21.2, bitsandbytes 0.51.0) |
|---|---|---|
| Layers | `embed_tokens` + layers 0..31, `mlx-community/Qwen3.8-27B-4bit` (affine 4-bit, group 64) | layers 32..63 + norm + `lm_head`, NF4, fp16 compute |
| Weights | 7.05 GiB. 7.57 GB (923 tensors) fetched with HTTP Range requests, not the full 16.05 GB checkpoint | 4.93 + 5.66 GiB across the two T4s (248 `Linear4bit`) |
| LoRA (r=16) | 15.47M params on 80 modules | 15.47M params |
| Peak memory (T=128, live run) | 9.10 GiB unified, with per-layer activation checkpointing (`mx.checkpoint`) | 6.26 / 7.44 GiB |
| Time per step (median, live run) | forward 10.6 s, backward 48.8 s (Mac under memory pressure, swap in use) | 1,310 ms (forward + loss + backward + AdamW) |

Uncontended local Stage-0 probe on the M5 (T=128, synthetic ids): forward 1.9 s, backward 9.9 s.

Kaggle Stage 1 was ready 412 s after start: slice build 258 s (9 shards, 27.75 GB) and load 107 s. The Mac found it through the rendezvous after 0.5 s of waiting.

## End-to-end run

20 steps, B=1, T=128, real text (Project Gutenberg #11, *Alice in Wonderland*; 8 training windows of 128 tokens, cycled; 2 held-out windows). AdamW, lr 2e-4, on both stages.

Loss per step:

```
0.7059 0.2795 0.6515 0.6014 0.7835 1.1427 0.7428 1.5924   (pass 1, steps 1–8)
0.558  0.2379 0.713  0.4767 0.3433 0.7604 0.7016 1.0308   (pass 2, steps 9–16)
0.6801 0.2731 0.815  0.457                                (pass 3, steps 17–20)
```

- Same 8 windows: mean loss **0.812** on pass 1 (sum 6.4997 / 8 = 0.8124625) → **0.603** on pass 2 (0.6027125), **−26%**.
- Held-out windows: **1.371 before, 1.503 after**. There is no held-out improvement: 20 steps on 8 windows overfits. This run shows that the split trains end to end; it does not show generalisation.
- Stage-0 LoRA gradients were finite on 20/20 steps. Stage 1 applied **19/20** AdamW steps: its fp16 overflow guard skipped step 10 of the curve (step index 9, static loss scale), where the returned `dL/dH_32` was zero.
- Wire per step: **1.31 MB up** (`H_32`, fp16, `[1,128,5120]`) + **2.62 MB down** (`dL/dH_32`, fp32). Median network time per round trip: **1.91 s**. `|H_32|max` ≤ 222, so fp16 on the wire is safe.
- Median end-to-end step: **62.8 s**. The Mac Stage 0 under memory pressure dominates; Stage 1 plus network is about 3.2 s of it.

## Boundary check

With random inputs, Stage 1 gave a loss of 16.67 (v2 benchmark). With the real `H_32` from the Mac, the held-out loss is 1.371. So the MLX 4-bit Stage 0 and the CUDA NF4 Stage 1 agree at the cut:
- Positions are `arange(T)` on both sides.
- Layer i uses full attention iff `(i+1) % 4 == 0` on both sides.
- `H_32` is the raw residual stream; Stage 1 owns the final norm.

## Earlier Stage-1 benchmark on Kaggle T4×2 (same slice)

Raw output: `kaggle_t4_layer_results_v2.json` in this folder.

| Case | Result |
|---|---|
| Qwen3.8-27B Stage 1, 2× T4, T=256, fp16 | ok, finite; 1,319 ms/step; peak 7.45 / 9.12 GiB; loss 16.6716 → 15.6615 |
| Qwen3.8-27B Stage 1, 2× T4, T=512, gradient checkpointing | ok, finite; 2,429 ms/step; peak 9.77 / 12.52 GiB |
| Qwen3.8-27B Stage 1, 1× T4, gradient checkpointing | OOM: 170 MiB short (10.59 GiB of weights) |
| Gemma 4 31B slice (L49–59 + head), fp16 | NaN loss and NaN `h` gradient |
| Gemma 4 31B slice, bf16 | finite; about 1.53–1.56 s per step on the slice |

## Pitch deck

`docs/pitch/split-lora-deck.html`: a self-contained 10-slide Three.js + Liquid Glass + KaTeX deck. Slide 08 covers this live 27B run.
