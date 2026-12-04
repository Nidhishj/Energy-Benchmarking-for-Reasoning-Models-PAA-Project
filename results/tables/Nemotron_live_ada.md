# Nemotron-Nano-9B-v2: live decode vs replayed step (NVIDIA RTX 6000 Ada Generation)

GPU `…73beecc5`, bf16, batch 1. Same text in all runs: ['aime2025/I-11 t0'] re-tokenized for Nemotron, prompt 508 tokens. Live = teacher-forced decode, energy per 512-token window; replay = CLEAR full step at context L (T = 10).

- NVIDIA's code (cat + repeat_kv): live `20261203-113807_Nemotron_live_cat_repeat_gpu1_979982e4` (complete, 64 windows, idle 47.4 W); replay `20261130-141326_Nemotron_decode_attn_cat_repeat_gpu1_684e0b79`
- fixed (in place + GQA): live `20261203-115845_Nemotron_live_inplace_gqa_gpu1_9e03e7f3` (complete, 64 windows, idle 52.9 W); replay `20261130-144819_Nemotron_decode_attn_inplace_gqa_gpu1_13951565`

## 1. J/token (ms/token) at context L

| Context | NVIDIA's code (cat + repeat_kv): live | replay | replay / live | fixed (in place + GQA): live | replay | replay / live |
|---|---|---|---|---|---|---|
| 256 | — | — | — | — | — | — |
| 1024 | 6.98 (33.1) | 7.14 (33.7) | 102% | 6.96 (32.3) | 6.90 (33.5) | 99% |
| 4096 | 7.41 (33.2) | 7.37 (33.5) | 99% | 7.13 (32.3) | 7.02 (33.6) | 98% |
| 8192 | 7.87 (34.1) | 7.67 (34.5) | 97% | 7.35 (32.3) | 7.06 (33.6) | 96% |
| 16384 | 8.65 (36.2) | 8.61 (36.6) | 99% | 7.22 (32.3) | 7.23 (33.7) | 100% |
| 32768 | 10.06 (39.8) | 9.82 (40.7) | 98% | 7.31 (32.4) | 7.28 (33.7) | 100% |

The live window is the one that starts at or just below L (windows start at the prompt length).

## 2. Whole live decode of the text

| Variant | Tokens | Live kJ | Replay curve kJ (same tokens) | Replay / live | Live minutes |
|---|---|---|---|---|---|
| NVIDIA's code (cat + repeat_kv) | 32768 | 284 | 279 | 98% | 19.8 |
| fixed (in place + GQA) | 32768 | 237 (-16.6%) | 235 | 99% | 17.6 |

Replay curve: the replayed full step, linear between measured contexts, evaluated at each window's midpoint. Prefill not included.

Joules are only comparable within this GPU.
