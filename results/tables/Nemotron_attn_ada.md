# Nemotron-Nano-9B-v2 attention ablation: KV cache and head expansion (NVIDIA RTX 6000 Ada Generation)

GPU `…73beecc5`, bf16, batch 1, T = 10, attention block 14 (x 4 for the model), same context text as the main Nemotron run. Runs:

- cat + repeat_kv (NVIDIA): `20261130-141326_Nemotron_decode_attn_cat_repeat_gpu1_684e0b79` (complete, idle 47.6 W)
- cat + GQA: `20261130-142506_Nemotron_decode_attn_cat_gqa_gpu1_99c7e883` (complete, idle 54.1 W)
- in place + repeat_kv: `20261130-143641_Nemotron_decode_attn_inplace_repeat_gpu1_f5127706` (complete, idle 52.4 W)
- in place + GQA: `20261130-144819_Nemotron_decode_attn_inplace_gqa_gpu1_13951565` (complete, idle 53.3 W)

- **cat**: NVIDIA's cache, `torch.cat` of the whole K/V every step. **in place**: pre-allocated buffer, one slot written per step.
- **repeat_kv**: NVIDIA's attention copies K/V from 8 to 40 heads before SDPA. **GQA**: SDPA `enable_gqa=True` reads the 8 KV heads directly (FlashAttention split-KV kernel), as transformers does for Qwen3.
- All four variants reproduce the uncached model's logits (results/logs/mamba/attn_check_20261130.log).

## 1. Attention block 14, one call (mJ; µs)

| Context | cat + repeat_kv (NVIDIA): block / mixer / SDPA | cat + GQA: block / mixer / SDPA | in place + repeat_kv: block / mixer / SDPA | in place + GQA: block / mixer / SDPA |
|---|---|---|---|---|
| 256 | 58.7 / 43.5 / 2.7 (360 µs) | 54.8 / 38.6 / 2.0 (315 µs) | 58.9 / 43.4 / 2.7 (359 µs) | 55.4 / 37.8 / 1.9 (329 µs) |
| 1024 | 71.3 / 47.6 / 4.6 (357 µs) | 57.7 / 40.9 / 2.6 (315 µs) | 67.4 / 45.3 / 4.5 (360 µs) | 55.3 / 38.2 / 2.6 (328 µs) |
| 4096 | 90.7 / 88.2 / 9.4 (369 µs) | 65.7 / 50.0 / 4.4 (317 µs) | 87.5 / 74.3 / 9.4 (361 µs) | 57.7 / 40.0 / 4.3 (329 µs) |
| 8192 | 175.2 / 171.3 / 49.5 (679 µs) | 75.9 / 59.0 / 5.8 (316 µs) | 152.2 / 141.7 / 50.2 (595 µs) | 60.8 / 41.7 / 5.7 (329 µs) |
| 16384 | 330.3 / 323.7 / 96.8 (1251 µs) | 107.7 / 100.2 / 8.0 (425 µs) | 278.7 / 263.3 / 98.2 (1053 µs) | 64.8 / 43.4 / 8.1 (330 µs) |
| 32768 | 604.0 / 625.6 / 192.8 (2309 µs) | 194.4 / 184.1 / 40.9 (737 µs) | 497.7 / 489.4 / 195.4 (1868 µs) | 93.4 / 76.3 / 41.2 (372 µs) |

## 2. Full decode step (J; ms; change vs NVIDIA's code; attention share = 4 x block / step)

| Context | cat + repeat_kv (NVIDIA) | cat + GQA | in place + repeat_kv | in place + GQA |
|---|---|---|---|---|
| 256 | 6.83 J, 33.6 ms, attn 3% | 6.59 J, 33.1 ms, -3.5%, attn 3% | 6.82 J, 33.5 ms, -0.2%, attn 3% | 6.88 J, 33.5 ms, +0.7%, attn 3% |
| 1024 | 7.14 J, 33.7 ms, attn 4% | 6.95 J, 33.2 ms, -2.7%, attn 3% | 6.96 J, 33.4 ms, -2.5%, attn 4% | 6.90 J, 33.5 ms, -3.4%, attn 3% |
| 4096 | 7.37 J, 33.5 ms, attn 5% | 7.06 J, 33.3 ms, -4.1%, attn 4% | 7.15 J, 33.5 ms, -3.0%, attn 5% | 7.02 J, 33.6 ms, -4.7%, attn 3% |
| 8192 | 7.67 J, 34.5 ms, attn 9% | 7.17 J, 33.2 ms, -6.4%, attn 4% | 7.46 J, 34.2 ms, -2.7%, attn 8% | 7.06 J, 33.6 ms, -8.0%, attn 3% |
| 16384 | 8.61 J, 36.6 ms, attn 15% | 7.25 J, 33.4 ms, -15.8%, attn 6% | 8.12 J, 36.1 ms, -5.7%, attn 14% | 7.23 J, 33.7 ms, -16.0%, attn 4% |
| 32768 | 9.82 J, 40.7 ms, attn 25% | 7.74 J, 34.7 ms, -21.1%, attn 10% | 9.28 J, 39.2 ms, -5.4%, attn 21% | 7.28 J, 33.7 ms, -25.8%, attn 5% |

Growth of the full step from 256 to 32768: cat + repeat_kv (NVIDIA) +44%; cat + GQA +17%; in place + repeat_kv +36%; in place + GQA +6%.

## 3. Where the saving comes from (full step, J, vs NVIDIA's code)

| Context | cat -> in place (with repeat_kv) | repeat_kv -> GQA (with cat) | both | sum of the two alone |
|---|---|---|---|---|
| 256 | -0.02 | -0.24 | +0.05 | -0.26 |
| 1024 | -0.18 | -0.19 | -0.24 | -0.37 |
| 4096 | -0.22 | -0.30 | -0.35 | -0.52 |
| 8192 | -0.21 | -0.49 | -0.61 | -0.70 |
| 16384 | -0.49 | -1.36 | -1.37 | -1.84 |
| 32768 | -0.53 | -2.07 | -2.53 | -2.61 |

## 4. Decoding a 32768-token answer (whole-model energy, integral of c(L) over L = 0 .. 32768)

| Variant | kJ | vs NVIDIA's code | of which attention (kJ) |
|---|---|---|---|
| cat + repeat_kv (NVIDIA) | 278 | — | 42 |
| cat + GQA | 239 | -13.8% | 15 |
| in place + repeat_kv | 265 | -4.6% | 36 |
| in place + GQA | 235 | -15.5% | 9 |

Prompt prefill not included. The integral assumes c(L) linear between the measured contexts.

## 5. Control: this session's NVIDIA variant vs the main run `20261130-115416_Nemotron_decode_gpu1_e260c4ed`

| Context | Component | Main run (mJ) | This session (mJ) | Difference |
|---|---|---|---|---|
| 256 | full_step | 6939.3 | 6832.3 | -1.5% |
| 256 | a_block@14 | 62.6 | 58.7 | -6.2% |
| 256 | a_mixer@14 | 43.6 | 43.5 | -0.3% |
| 256 | a_sdpa@14 | 2.9 | 2.7 | -6.4% |
| 1024 | full_step | 6947.7 | 7143.1 | +2.8% |
| 1024 | a_block@14 | 70.9 | 71.3 | +0.5% |
| 1024 | a_mixer@14 | 47.1 | 47.6 | +1.1% |
| 1024 | a_sdpa@14 | 4.4 | 4.6 | +5.5% |
| 4096 | full_step | 7104.5 | 7367.0 | +3.7% |
| 4096 | a_block@14 | 91.5 | 90.7 | -0.8% |
| 4096 | a_mixer@14 | 84.7 | 88.2 | +4.1% |
| 4096 | a_sdpa@14 | 9.5 | 9.4 | -0.8% |
| 8192 | full_step | 7525.6 | 7667.0 | +1.9% |
| 8192 | a_block@14 | 179.0 | 175.2 | -2.1% |
| 8192 | a_mixer@14 | 167.6 | 171.3 | +2.2% |
| 8192 | a_sdpa@14 | 50.9 | 49.5 | -2.6% |
| 16384 | full_step | 8424.0 | 8605.9 | +2.2% |
| 16384 | a_block@14 | 331.6 | 330.3 | -0.4% |
| 16384 | a_mixer@14 | 316.4 | 323.7 | +2.3% |
| 16384 | a_sdpa@14 | 98.0 | 96.8 | -1.3% |
| 32768 | full_step | 9733.0 | 9816.5 | +0.9% |
| 32768 | a_block@14 | 617.3 | 604.0 | -2.2% |
| 32768 | a_mixer@14 | 600.9 | 625.6 | +4.1% |
| 32768 | a_sdpa@14 | 192.9 | 192.8 | -0.1% |

Joules are only comparable within this GPU; the shares and % changes transfer.
