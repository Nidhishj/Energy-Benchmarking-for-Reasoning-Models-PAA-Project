# Phase 3: KV cache written in place vs DynamicCache (NVIDIA RTX PRO 5000 Blackwell)

GPU `…327428f0`, trace aime2025/I-11 t0, layer 18, bf16, sdpa, T = 10.

Runs:

- replay, DynamicCache: `20261127-062321_A_decode_p3base_gpu0_43ea41d9` (complete), idle 45.9 W
- replay, in place: `20261127-063435_A_decode_inplace_gpu0_274ce77b` (complete), idle 44.8 W
- live, DynamicCache: `20261127-061052_Live_trace_dyn_gpu0_94061297` (complete), idle 46.1 W
- live, in place: `20261127-064545_Live_trace_inplace_gpu0_5f38d3a7` (complete), idle 43.9 W

## 1. Replay (CLEAR, one decode step at context L): mJ per call (std/mean), raw

| Context | Attention dyn → in place | MLP dyn → in place | Layer dyn → in place | Full step J/token dyn → in place | Attention share dyn → in place |
|---|---|---|---|---|---|
| 256 | 33.4 (1%) → 33.2 (2%), -1% | 78.3 (2%) → 78.8 (2%), +1% | 124.0 (1%) → 123.0 (2%), -1% | 4.88 → 4.88, -0% | 25% → 25% |
| 1024 | 40.1 (1%) → 36.6 (1%), -9% | 78.9 (2%) → 78.7 (2%), -0% | 126.0 (0%) → 125.2 (0%), -1% | 5.05 → 4.92, -2% | 29% → 27% |
| 4096 | 52.7 (2%) → 38.5 (1%), -27% | 78.5 (2%) → 78.8 (2%), +0% | 141.0 (0%) → 128.1 (0%), -9% | 5.63 → 5.03, -11% | 34% → 28% |
| 8192 | 69.4 (2%) → 40.6 (2%), -41% | 78.9 (2%) → 78.5 (2%), -1% | 157.5 (1%) → 130.2 (0%), -17% | 6.31 → 5.19, -18% | 40% → 28% |
| 16384 | 120.1 (1%) → 45.0 (2%), -63% | 78.2 (0%) → 78.8 (2%), +1% | 205.5 (1%) → 131.1 (0%), -36% | 7.76 → 5.49, -29% | 56% → 29% |
| 32768 | 206.4 (0%) → 72.9 (1%), -65% | 78.6 (2%) → 79.2 (2%), +1% | 292.9 (2%) → 160.7 (0%), -45% | 10.91 → 6.13, -44% | 68% → 43% |

## 2. Live decode (teacher-forced, 512-token windows) vs the replayed full step

J/token (ms/token). The live window is the one that starts at or just below the context.

| Context | Live dyn | Live in place | Live change | Replay dyn | Replay in place | Replay / live, dyn | Replay / live, in place |
|---|---|---|---|---|---|---|---|
| 256 | 4.86 (16.1) | 4.81 (16.0) | -1% | 4.88 (16.5) | 4.88 (16.4) | 100% | 101% |
| 1024 | 4.86 (16.3) | 4.80 (16.1) | -1% | 5.05 (17.0) | 4.92 (16.5) | 104% | 102% |
| 4096 | 5.21 (17.4) | 5.04 (16.8) | -3% | 5.63 (18.9) | 5.03 (17.0) | 108% | 100% |
| 8192 | 5.56 (18.6) | 5.21 (17.3) | -6% | 6.31 (21.3) | 5.19 (17.5) | 113% | 100% |
| 16384 | 6.38 (21.4) | 5.51 (18.4) | -14% | 7.76 (26.1) | 5.49 (18.5) | 122% | 100% |
| 32768 | 8.37 (27.9) | 6.09 (20.5) | -27% | 10.91 (36.7) | 6.13 (20.6) | 130% | 101% |

**Whole trace, live (64 windows, 32768 tokens):** 214 kJ → 181 kJ (-15%), 11.9 → 10.0 min (-15%).

Notes:
- In place = `llm/inplace_cache.py`: K/V written into a preallocated buffer, no `torch.cat` copy of the cache every step. Attention includes q/k/v/o projections, norms, RoPE, the cache update and SDPA.
- Attention share = 36 × layer-18 attention / full step.
- Live = one forward per token with logits for that token (no sampling), synced counter reads per window.
- All four runs are on the same physical GPU; joules are not comparable with other cards.
