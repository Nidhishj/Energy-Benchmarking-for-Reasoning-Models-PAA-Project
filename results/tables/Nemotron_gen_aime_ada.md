# S0: Nemotron-Nano-9B-v2 vs Qwen3-8B on the same problems (NVIDIA RTX 6000 Ada Generation, same GPU)

- Nemotron: `20261203-230309_Nemotron_gen_aime_gpu1_5ba13d60` (complete), inplace KV, gqa attention, positions on cpu; own decode loop. Idle 55.5 W.
- Qwen3: `20261117-000045_B2b_aime_gpu1_725358c0` (complete), HF generate, DynamicCache. Idle 41.8 W.
- 15 problems in both runs; token limits on 32k / off 8k; same seeds scheme (different models, so different samples).

## 1. Per mode

| Mode | Model | Answers | Correct | Accuracy | Tokens / answer | Thinking tokens | kJ / answer | J / token | kJ / correct | Hit cap | Minutes / answer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| off | Qwen3-8B | 15 | 4 | 27% | 2552 | 0 | 17.1 | 6.71 | 64.2 | 0 | 1.1 |
| off | Nemotron-Nano-9B-v2 | 15 | 1 | 7% | 1007 | 0 | 6.6 | 6.52 | 98.4 | 0 | 0.4 |
| on | Qwen3-8B | 15 | 10 | 67% | 19280 | 18462 | 142.3 | 7.38 | 213.4 | 3 | 8.9 |
| on | Nemotron-Nano-9B-v2 | 15 | 7 | 47% | 20753 | 20391 | 138.2 | 6.66 | 296.1 | 6 | 8.6 |

## 2. Per problem, thinking on

| Problem | Qwen3 tokens | Qwen3 kJ | Qwen3 | Nemotron tokens | Nemotron kJ | Nemotron | Gold |
|---|---|---|---|---|---|---|---|
| aime2025/I-1 | 5780 | 39.2 | ✓ | 3630 | 24.1 | ✓ | 70 |
| aime2025/I-2 | 13577 | 94.0 | ✓ | 14429 | 96.4 | ✓ | 588 |
| aime2025/I-3 | 8371 | 57.3 | ✓ | 11142 | 74.2 | ✓ | 16 |
| aime2025/I-4 | 9912 | 67.7 | ✓ | 16153 | 107.9 | ✓ | 117 |
| aime2025/I-5 | 19047 | 134.0 | ✓ | 32768 CAP | 218.1 | ✗ | 279 |
| aime2025/I-6 | 5587 | 37.6 | ✓ | 3382 | 22.6 | ✓ | 504 |
| aime2025/I-7 | 19951 | 141.4 | ✓ | 10882 | 72.4 | ✗ | 821 |
| aime2025/I-8 | 18810 | 132.3 | ✓ | 3858 | 25.7 | ✓ | 77 |
| aime2025/I-9 | 16480 | 114.8 | ✓ | 32768 CAP | 218.6 | ✗ | 62 |
| aime2025/I-10 | 27327 | 206.5 | ✗ | 18592 | 123.8 | ✓ | 81 |
| aime2025/I-11 | 32768 CAP | 259.8 | ✗ | 32768 CAP | 218.4 | ✗ | 259 |
| aime2025/I-12 | 21277 | 152.4 | ✓ | 32768 CAP | 217.5 | ✗ | 510 |
| aime2025/I-13 | 32768 CAP | 258.1 | ✗ | 32619 | 217.2 | ✗ | 204 |
| aime2025/I-14 | 32768 CAP | 257.7 | ✗ | 32768 CAP | 217.9 | ✗ | 60 |
| aime2025/I-15 | 24773 | 181.7 | ✗ | 32768 CAP | 218.1 | ✗ | 735 |

## 3. J per token by position (thinking on, from E(k) checkpoints)

| Tokens | Qwen3 J/token (tokens pooled) | Nemotron J/token (tokens pooled) |
|---|---|---|
| 512–4096 | 6.74 (53760) | 6.64 (43008) |
| 4096–8192 | 6.91 (53248) | 6.66 (49152) |
| 8192–12288 | 6.93 (45056) | 6.67 (40960) |
| 12288–16384 | 7.23 (40960) | 6.66 (32768) |
| 16384–20480 | 7.83 (24576) | 6.67 (28672) |
| 20480–24576 | 8.56 (20480) | 6.66 (28672) |
| 24576–28672 | 9.17 (12288) | 6.66 (28672) |
| 28672–32768 | 9.78 (12288) | 6.66 (24576) |

Same GPU, so joules compare directly. The implementations differ (Qwen3: HF generate with DynamicCache; Nemotron: fixed attention, own loop); price both with the same-GPU replay curves for an implementation-matched comparison.
