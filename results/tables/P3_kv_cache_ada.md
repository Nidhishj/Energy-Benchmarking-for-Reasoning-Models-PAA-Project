# Phase 3: KV cache written in place vs DynamicCache (NVIDIA RTX 6000 Ada Generation)

GPU `…73beecc5`, trace aime2025/I-11 t0, layer 18, bf16, sdpa, T = 10.

Runs:

- replay, DynamicCache: `20261129-115625_A_decode_p3base_gpu1_43ea41d9` (complete), idle 56.5 W
- replay, in place: `20261129-120754_A_decode_inplace_gpu1_274ce77b` (complete), idle 52.9 W
- live, DynamicCache: `20261129-125025_Live_trace_dyn_gpu1_94061297` (complete), idle 53.0 W
- live, in place: `20261129-130627_Live_trace_inplace_gpu1_5f38d3a7` (complete), idle 54.5 W

## 1. Replay (CLEAR, one decode step at context L): mJ per call (std/mean), raw

| Context | Attention dyn → in place | MLP dyn → in place | Layer dyn → in place | Full step J/token dyn → in place | Attention share dyn → in place |
|---|---|---|---|---|---|
| 256 | 58.1 (5%) → 54.2 (5%), -7% | 89.2 (4%) → 89.3 (5%), +0% | 155.4 (5%) → 151.5 (6%), -2% | 6.26 → 6.18, -1% | 33% → 32% |
| 1024 | 63.7 (6%) → 60.8 (5%), -5% | 89.0 (4%) → 89.0 (4%), +0% | 156.7 (4%) → 155.0 (5%), -1% | 6.29 → 6.20, -1% | 36% → 35% |
| 4096 | 70.6 (5%) → 63.6 (7%), -10% | 89.4 (4%) → 89.4 (4%), +0% | 163.7 (5%) → 158.5 (5%), -3% | 6.70 → 6.33, -6% | 38% → 36% |
| 8192 | 82.3 (5%) → 58.7 (8%), -29% | 89.2 (3%) → 89.2 (4%), +0% | 173.1 (4%) → 151.8 (5%), -12% | 6.89 → 6.32, -8% | 43% → 33% |
| 16384 | 110.2 (5%) → 69.0 (6%), -37% | 89.1 (4%) → 88.3 (5%), -1% | 195.2 (4%) → 161.7 (5%), -17% | 7.76 → 6.73, -13% | 51% → 37% |
| 32768 | 186.3 (6%) → 94.0 (4%), -50% | 89.3 (4%) → 88.5 (3%), -1% | 285.2 (5%) → 178.7 (5%), -37% | 10.67 → 7.12, -33% | 63% → 48% |

## 2. Live decode (teacher-forced, 512-token windows) vs the replayed full step

J/token (ms/token). The live window is the one that starts at or just below the context.

| Context | Live dyn | Live in place | Live change | Replay dyn | Replay in place | Replay / live, dyn | Replay / live, in place |
|---|---|---|---|---|---|---|---|
| 256 | 5.97 (24.3) | 5.83 (23.4) | -2% | 6.26 (26.2) | 6.18 (27.2) | 105% | 106% |
| 1024 | 5.97 (23.6) | 6.01 (23.5) | +1% | 6.29 (26.1) | 6.20 (26.7) | 105% | 103% |
| 4096 | 6.33 (23.4) | 6.15 (23.3) | -3% | 6.70 (26.1) | 6.33 (27.2) | 106% | 103% |
| 8192 | 6.33 (23.5) | 6.28 (23.3) | -1% | 6.89 (26.2) | 6.32 (26.3) | 109% | 101% |
| 16384 | 7.12 (26.7) | 6.39 (23.4) | -10% | 7.76 (29.2) | 6.73 (26.3) | 109% | 105% |
| 32768 | 9.73 (36.4) | 7.06 (26.1) | -27% | 10.67 (40.9) | 7.12 (26.9) | 110% | 101% |

**Whole trace, live (64 windows, 32768 tokens):** 247 kJ → 211 kJ (-14%), 15.4 → 13.2 min (-14%).

Notes:
- In place = `llm/inplace_cache.py`: K/V written into a preallocated buffer, no `torch.cat` copy of the cache every step. Attention includes q/k/v/o projections, norms, RoPE, the cache update and SDPA.
- Attention share = 36 × layer-18 attention / full step.
- Live = one forward per token with logits for that token (no sampling), synced counter reads per window.
- All four runs are on the same physical GPU; joules are not comparable with other cards.
