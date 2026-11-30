# Nemotron-Nano-9B-v2: component energy of one decode step vs context (NVIDIA RTX 6000 Ada Generation)

Run `20261130-115416_Nemotron_decode_gpu1_e260c4ed` (complete), GPU `…73beecc5`, idle 50.4 W. bf16, batch 1, T = 10, ~2.0 s per trial, Mamba state `evolve`. Blocks measured: Mamba 0, MLP 1, attention 14; counts {'mamba': 27, 'attention': 4, 'mlp': 25}. Context text: ['aime2025/I-11 t0'] (Qwen3 thinking text re-tokenized for Nemotron).

## 1. Energy per call (mJ, raw; std/mean over trials) and time per call

| Component | 256 | 1024 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| a_block@14 | 62.6 (6%), 360 µs | 70.9 (4%), 354 µs | 91.5 (6%), 367 µs | 179.0 (4%), 678 µs | 331.6 (2%), 1246 µs | 617.3 (5%), 2288 µs |
| a_k@14 | 2.6 (5%), 14 µs | 2.5 (6%), 14 µs | 2.6 (5%), 14 µs | 2.6 (6%), 14 µs | 2.6 (4%), 14 µs | 2.7 (6%), 15 µs |
| a_mixer@14 | 43.6 (5%), 166 µs | 47.1 (4%), 181 µs | 84.7 (5%), 321 µs | 167.6 (5%), 626 µs | 316.4 (3%), 1192 µs | 600.9 (4%), 2235 µs |
| a_norm@14 | 4.7 (10%), 64 µs | 4.8 (7%), 64 µs | 4.9 (7%), 65 µs | 5.1 (13%), 64 µs | 5.0 (12%), 65 µs | 5.1 (9%), 64 µs |
| a_o@14 | 13.4 (3%), 51 µs | 13.6 (4%), 51 µs | 13.8 (4%), 52 µs | 13.9 (4%), 52 µs | 13.7 (4%), 52 µs | 13.7 (4%), 52 µs |
| a_q@14 | 13.9 (4%), 52 µs | 14.0 (4%), 52 µs | 14.1 (4%), 53 µs | 14.1 (4%), 52 µs | 14.1 (6%), 53 µs | 13.8 (5%), 53 µs |
| a_sdpa@14 | 2.9 (5%), 20 µs | 4.4 (4%), 20 µs | 9.5 (6%), 37 µs | 50.9 (3%), 188 µs | 98.0 (3%), 368 µs | 192.9 (3%), 726 µs |
| a_v@14 | 2.5 (7%), 14 µs | 2.5 (5%), 14 µs | 2.6 (6%), 15 µs | 2.5 (7%), 14 µs | 2.5 (5%), 14 µs | 2.5 (5%), 14 µs |
| embed | 0.9 (8%), 13 µs | 1.0 (8%), 13 µs | 1.0 (16%), 13 µs | 1.0 (9%), 13 µs | 1.0 (12%), 13 µs | 1.0 (6%), 13 µs |
| f_act@1 | 1.1 (9%), 14 µs | 1.0 (9%), 14 µs | 1.0 (15%), 14 µs | 1.1 (10%), 14 µs | 1.1 (12%), 14 µs | 1.1 (8%), 14 µs |
| f_block@1 | 87.5 (4%), 330 µs | 87.6 (4%), 330 µs | 87.6 (3%), 330 µs | 87.1 (4%), 330 µs | 87.1 (4%), 330 µs | 88.0 (3%), 330 µs |
| f_down@1 | 41.1 (6%), 155 µs | 41.2 (3%), 155 µs | 41.5 (3%), 155 µs | 41.3 (4%), 155 µs | 41.1 (5%), 155 µs | 41.1 (4%), 155 µs |
| f_mixer@1 | 82.5 (4%), 312 µs | 82.4 (4%), 312 µs | 83.2 (4%), 312 µs | 83.2 (4%), 312 µs | 83.2 (3%), 312 µs | 82.6 (5%), 311 µs |
| f_norm@1 | 4.9 (9%), 65 µs | 5.4 (15%), 69 µs | 4.9 (13%), 65 µs | 4.9 (13%), 64 µs | 5.0 (10%), 65 µs | 4.9 (13%), 65 µs |
| f_up@1 | 41.3 (2%), 153 µs | 40.8 (4%), 153 µs | 40.9 (5%), 153 µs | 40.6 (5%), 153 µs | 40.6 (5%), 153 µs | 40.9 (4%), 153 µs |
| final_norm | 4.6 (4%), 66 µs | 4.7 (6%), 66 µs | 4.7 (7%), 67 µs | 4.6 (5%), 66 µs | 4.7 (9%), 67 µs | 4.7 (5%), 67 µs |
| full_step | 6939.3 (4%), 33678 µs | 6947.7 (5%), 33110 µs | 7104.5 (6%), 33319 µs | 7525.6 (6%), 34396 µs | 8424.0 (4%), 36727 µs | 9733.0 (5%), 40873 µs |
| lm_head | 333.6 (4%), 1254 µs | 339.0 (4%), 1254 µs | 337.6 (3%), 1254 µs | 332.7 (3%), 1254 µs | 332.0 (4%), 1254 µs | 330.3 (3%), 1254 µs |
| m_block@0 | 132.5 (3%), 808 µs | 145.0 (5%), 812 µs | 143.4 (7%), 797 µs | 143.7 (5%), 804 µs | 143.7 (6%), 805 µs | 146.8 (6%), 805 µs |
| m_conv@0 | 2.0 (10%), 25 µs | 2.0 (7%), 25 µs | 1.9 (10%), 25 µs | 2.0 (11%), 26 µs | 2.0 (15%), 25 µs | 2.0 (7%), 25 µs |
| m_gnorm@0 | 5.0 (8%), 75 µs | 5.9 (11%), 92 µs | 5.0 (6%), 75 µs | 4.9 (6%), 76 µs | 5.1 (5%), 76 µs | 5.0 (5%), 76 µs |
| m_in_proj@0 | 58.7 (4%), 220 µs | 58.2 (3%), 220 µs | 58.1 (4%), 220 µs | 58.3 (5%), 220 µs | 58.3 (4%), 220 µs | 58.3 (3%), 220 µs |
| m_mixer@0 | 133.8 (5%), 708 µs | 131.6 (6%), 709 µs | 131.5 (6%), 701 µs | 131.1 (6%), 706 µs | 131.5 (4%), 705 µs | 131.0 (5%), 707 µs |
| m_norm@0 | 4.6 (10%), 64 µs | 4.9 (10%), 65 µs | 4.8 (7%), 64 µs | 4.8 (6%), 64 µs | 4.6 (10%), 65 µs | 4.9 (11%), 65 µs |
| m_out_proj@0 | 26.8 (4%), 101 µs | 26.7 (5%), 101 µs | 26.9 (3%), 101 µs | 27.1 (4%), 101 µs | 26.8 (3%), 101 µs | 26.9 (4%), 101 µs |
| m_ssm@0 | 6.5 (7%), 88 µs | 6.4 (6%), 90 µs | 6.3 (7%), 88 µs | 6.7 (6%), 88 µs | 6.4 (6%), 89 µs | 6.7 (4%), 88 µs |

## 2. Where one new token's energy goes (whole model)

| Context | Full step (J) | ms | Mamba (27 blocks) | MLP (25) | Attention (4) | Embed + final norm + LM head | Other | Model %Capture |
|---|---|---|---|---|---|---|---|---|
| 256 | 6.94 | 33.7 | 52% | 32% | 4% | 5% | +8% | 91.6% |
| 1024 | 6.95 | 33.1 | 56% | 32% | 4% | 5% | +3% | 96.9% |
| 4096 | 7.10 | 33.3 | 54% | 31% | 5% | 5% | +5% | 95.3% |
| 8192 | 7.53 | 34.4 | 52% | 29% | 10% | 4% | +5% | 94.5% |
| 16384 | 8.42 | 36.7 | 46% | 26% | 16% | 4% | +8% | 91.7% |
| 32768 | 9.73 | 40.9 | 41% | 23% | 25% | 3% | +8% | 92.1% |

## 3. Inside each block (share of the block; glue = whole minus parts)

### Mamba block 0

| Context | Block (mJ) | Input norm | in_proj | conv | SSM step | gated norm | out_proj | Mixer glue | Residual | Mixer %Capture | Block %Capture |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 132.5 | 3% | 44% | 2% | 5% | 4% | 20% | +26% | -4% | 74.0% | 104.5% |
| 1024 | 145.0 | 3% | 40% | 1% | 4% | 4% | 18% | +22% | +6% | 75.4% | 94.2% |
| 4096 | 143.4 | 3% | 41% | 1% | 4% | 3% | 19% | +23% | +5% | 74.7% | 95.1% |
| 8192 | 143.7 | 3% | 41% | 1% | 5% | 3% | 19% | +22% | +5% | 75.5% | 94.6% |
| 16384 | 143.7 | 3% | 41% | 1% | 4% | 4% | 19% | +23% | +5% | 74.9% | 94.7% |
| 32768 | 146.8 | 3% | 40% | 1% | 5% | 3% | 18% | +22% | +7% | 75.5% | 92.6% |

### MLP block 1

| Context | Block (mJ) | Input norm | up_proj | ReLU² | down_proj | Mixer glue | Residual | Mixer %Capture | Block %Capture |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 87.5 | 6% | 47% | 1% | 47% | -1% | +0% | 101.2% | 99.8% |
| 1024 | 87.6 | 6% | 47% | 1% | 47% | -1% | -0% | 100.7% | 100.4% |
| 4096 | 87.6 | 6% | 47% | 1% | 47% | -0% | -0% | 100.2% | 100.5% |
| 8192 | 87.1 | 6% | 47% | 1% | 47% | +0% | -1% | 99.7% | 101.2% |
| 16384 | 87.1 | 6% | 47% | 1% | 47% | +0% | -1% | 99.5% | 101.2% |
| 32768 | 88.0 | 6% | 46% | 1% | 47% | -1% | +1% | 100.6% | 99.5% |

### Attention block 14

SDPA runs on K/V already expanded from 8 to 40 heads (repeat_kv). 'Cache + repeat_kv' = mixer − projections − SDPA (the KV-cache torch.cat, the 8 → 40 head copy, reshapes).

| Context | Block (mJ) | Input norm | q | k | v | o | SDPA | Cache + repeat_kv | Residual | Block %Capture |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 62.6 | 8% | 22% | 4% | 4% | 21% | 5% | +13% | +23% | 77.2% |
| 1024 | 70.9 | 7% | 20% | 3% | 4% | 19% | 6% | +14% | +27% | 73.2% |
| 4096 | 91.5 | 5% | 15% | 3% | 3% | 15% | 10% | +46% | +2% | 97.9% |
| 8192 | 179.0 | 3% | 8% | 1% | 1% | 8% | 28% | +47% | +4% | 96.5% |
| 16384 | 331.6 | 1% | 4% | 1% | 1% | 4% | 30% | +56% | +3% | 96.9% |
| 32768 | 617.3 | 1% | 2% | 0% | 0% | 2% | 31% | +61% | +2% | 98.2% |

## 4. State check: Mamba state restored before every call vs left to evolve

Restore run `20261130-114739_Nemotron_decode_statecheck_gpu1_d2f80166`. Restored value = measured − cost of the copy alone (conv: conv state; SSM: SSM state; mixer and block: both).

| Context | Component | Evolve (mJ) | Restore − copy (mJ) | Difference |
|---|---|---|---|---|
| 1024 | m_conv | 2.04 | 2.37 (copy 0.35) | +16.2% |
| 1024 | m_ssm | 6.43 | 6.70 (copy 0.67) | +4.2% |
| 1024 | m_mixer | 131.63 | 131.74 (copy 1.14) | +0.1% |
| 1024 | m_block | 144.96 | 141.08 (copy 1.14) | -2.7% |
| 16384 | m_conv | 1.96 | 2.36 (copy 0.34) | +20.2% |
| 16384 | m_ssm | 6.42 | 6.72 (copy 0.70) | +4.7% |
| 16384 | m_mixer | 131.53 | 135.06 (copy 1.16) | +2.7% |
| 16384 | m_block | 143.69 | 144.77 (copy 1.16) | +0.8% |

## 5. Layer check: a second block of each type

Run `20261130-130131_Nemotron_decode_layercheck_gpu1_7f1434e0`: Mamba 27 vs 0, MLP 28 vs 1, attention 39 vs 14.

| Context | Component | Main block (mJ) | Second block (mJ) | Difference |
|---|---|---|---|---|
| 1024 | m_block@0 vs m_block@27 | 144.96 | 134.61 | -7.1% |
| 1024 | m_in_proj@0 vs m_in_proj@27 | 58.23 | 58.43 | +0.3% |
| 1024 | m_conv@0 vs m_conv@27 | 2.04 | 1.98 | -2.9% |
| 1024 | m_ssm@0 vs m_ssm@27 | 6.43 | 6.51 | +1.2% |
| 1024 | m_gnorm@0 vs m_gnorm@27 | 5.88 | 5.03 | -14.4% |
| 1024 | m_out_proj@0 vs m_out_proj@27 | 26.72 | 26.98 | +1.0% |
| 1024 | f_block@1 vs f_block@28 | 87.56 | 87.15 | -0.5% |
| 1024 | f_up@1 vs f_up@28 | 40.79 | 40.49 | -0.8% |
| 1024 | f_down@1 vs f_down@28 | 41.20 | 41.38 | +0.4% |
| 1024 | a_block@14 vs a_block@39 | 70.88 | 70.07 | -1.1% |
| 1024 | a_mixer@14 vs a_mixer@39 | 47.12 | 47.72 | +1.3% |
| 1024 | a_sdpa@14 vs a_sdpa@39 | 4.40 | 4.50 | +2.2% |
| 16384 | m_block@0 vs m_block@27 | 143.69 | 143.31 | -0.3% |
| 16384 | m_in_proj@0 vs m_in_proj@27 | 58.27 | 57.96 | -0.5% |
| 16384 | m_conv@0 vs m_conv@27 | 1.96 | 2.06 | +5.3% |
| 16384 | m_ssm@0 vs m_ssm@27 | 6.42 | 6.31 | -1.7% |
| 16384 | m_gnorm@0 vs m_gnorm@27 | 5.09 | 4.96 | -2.5% |
| 16384 | m_out_proj@0 vs m_out_proj@27 | 26.78 | 26.81 | +0.1% |
| 16384 | f_block@1 vs f_block@28 | 87.14 | 88.14 | +1.1% |
| 16384 | f_up@1 vs f_up@28 | 40.55 | 40.44 | -0.3% |
| 16384 | f_down@1 vs f_down@28 | 41.14 | 41.38 | +0.6% |
| 16384 | a_block@14 vs a_block@39 | 331.58 | 330.64 | -0.3% |
| 16384 | a_mixer@14 vs a_mixer@39 | 316.38 | 321.59 | +1.6% |
| 16384 | a_sdpa@14 vs a_sdpa@39 | 98.04 | 97.58 | -0.5% |

## 6. Qwen3-8B vs Nemotron on the same GPU: one decode step at context L

Qwen3 run `20261129-115625_A_decode_p3base_gpu1_43ea41d9` (DynamicCache). Per decode step, i.e. per token of each model's own tokenizer: Nemotron's tokens hold somewhat more text, so per-answer comparisons need token counts.

| Context | Qwen3 J/step | Qwen3 ms | Qwen3 attention share | Nemotron J/step | Nemotron ms | Nemotron attention share | Nemotron Mamba share |
|---|---|---|---|---|---|---|---|
| 256 | 6.26 | 26.2 | 33% | 6.94 | 33.7 | 4% | 52% |
| 1024 | 6.29 | 26.1 | 36% | 6.95 | 33.1 | 4% | 56% |
| 4096 | 6.70 | 26.1 | 38% | 7.10 | 33.3 | 5% | 54% |
| 8192 | 6.89 | 26.2 | 43% | 7.53 | 34.4 | 10% | 52% |
| 16384 | 7.76 | 29.2 | 51% | 8.42 | 36.7 | 16% | 46% |
| 32768 | 10.67 | 40.9 | 63% | 9.73 | 40.9 | 25% | 41% |

Growth from 256 to 32768: Qwen3 +70%, Nemotron +40%.

Notes:
- One call = one module for one new token with L tokens before it. Shares multiply the measured block by the number of blocks of its type (27 Mamba, 25 MLP, 4 attention).
- m_conv / m_ssm / a_sdpa are function calls inside the mixer (causal_conv1d_update, selective_state_update, scaled_dot_product_attention), replayed directly with their recorded arguments.
- 'Other' = full step minus the parts: glue between blocks, mask set-up, Python overhead.
- Joules are only comparable within this GPU.
