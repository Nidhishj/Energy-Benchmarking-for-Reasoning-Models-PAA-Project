# Phase 3, Experiment B: decode-step energy of correct vs wrong traces at equal context (NVIDIA RTX PRO 5000 Blackwell)

GPU `…327428f0`, Qwen3-8B bf16, sdpa, layer 18, T = 10 trials per cell, DynamicCache. One call = one module (or the whole model forward) for one new token with L tokens in the KV cache.

Traces (correctness and length from the source B2b_aime run, same trial and mode):

| Trace | Mode | Class | Output tokens | Replay run | Idle W | Mean GPU temp |
|---|---|---|---|---|---|---|
| aime2024/I-8 t0 | on | correct | 26401 | `20261127-073044_A_decode_B_aime2024_I-8_t0_gpu0_02755788` (complete) | 40.5 | 79.2 °C |
| aime2025/I-7 t0 | on | correct | 19951 | `20261127-080611_A_decode_B_aime2025_I-7_t0_gpu0_5610d247` (complete) | 44.3 | 79.6 °C |
| aime2025/I-9 t0 | on | correct | 16480 | `20261127-074233_A_decode_B_aime2025_I-9_t0_gpu0_6da8ac8a` (complete) | 44.0 | 79.8 °C |
| aime2025/II-11 t1 | on | correct | 20293 | `20261127-080016_A_decode_B_aime2025_II-11_t1_gpu0_213ff646` (complete) | 45.3 | 80.0 °C |
| aime2025/II-15 t0 | on | correct | 19335 | `20261127-081800_A_decode_B_aime2025_II-15_t0_gpu0_a6ec2024` (complete) | 44.8 | 79.9 °C |
| aime2024/I-8 t1 | on | wrong | 23631 | `20261127-073639_A_decode_B_aime2024_I-8_t1_gpu0_5413ad6d` (complete) | 44.0 | 79.8 °C |
| aime2025/I-7 t1 | on | wrong | 30197 | `20261127-081205_A_decode_B_aime2025_I-7_t1_gpu0_74236053` (complete) | 45.5 | 79.8 °C |
| aime2025/I-9 t1 | on | wrong | 25373 | `20261127-074827_A_decode_B_aime2025_I-9_t1_gpu0_b77f1b51` (complete) | 44.9 | 79.8 °C |
| aime2025/II-11 t0 | on | wrong | 17527 | `20261127-075422_A_decode_B_aime2025_II-11_t0_gpu0_b89a18e1` (complete) | 44.5 | 79.6 °C |
| aime2025/II-15 t1 | on | wrong | 32563 | `20261127-082354_A_decode_B_aime2025_II-15_t1_gpu0_025cb29d` (complete) | 44.5 | 79.8 °C |
| aime2024/II-3 t0 | off | thinking off (wrong) | 8192 (hit token cap) | `20261127-083421_A_decode_Boff_aime2024_II-3_gpu0_fbe1da66` (complete) | 44.7 | 79.4 °C |
| aime2025/II-15 t0 | off | thinking off (wrong) | 8192 (hit token cap) | `20261127-082948_A_decode_Boff_aime2025_II-15_gpu0_4bf5e109` (complete) | 45.1 | 79.2 °C |
| aime2025/I-11 t0 | on | reference (wrong) | 32768 (hit token cap) | `20261127-062321_A_decode_p3base_gpu0_43ea41d9` (complete) | 45.9 | 80.5 °C |

## 1. Per trace: mJ per call (std/mean over trials), raw

**Attention**

| Trace | Class | L = 1024 | L = 4096 | L = 8192 | L = 16384 |
|---|---|---|---|---|---|
| aime2024/I-8 t0 (on) | correct | 35.9 (1.5%) | 51.8 (1.5%) | 69.2 (1.6%) | 119.5 (0.2%) |
| aime2025/I-7 t0 (on) | correct | 36.8 (2.0%) | 52.1 (1.6%) | 68.9 (1.7%) | 121.2 (0.1%) |
| aime2025/I-9 t0 (on) | correct | 36.6 (2.1%) | 52.0 (1.5%) | 68.9 (1.7%) | 120.6 (1.3%) |
| aime2025/II-11 t1 (on) | correct | 36.7 (2.1%) | 52.2 (1.2%) | 69.0 (1.6%) | 121.2 (0.1%) |
| aime2025/II-15 t0 (on) | correct | 36.8 (2.0%) | 52.2 (1.7%) | 69.2 (1.6%) | 120.1 (1.7%) |
| aime2024/I-8 t1 (on) | wrong | 36.8 (2.2%) | 52.0 (1.7%) | 69.4 (1.7%) | 120.2 (0.1%) |
| aime2025/I-7 t1 (on) | wrong | 36.8 (2.4%) | 52.3 (1.3%) | 69.0 (1.4%) | 117.7 (0.8%) |
| aime2025/I-9 t1 (on) | wrong | 36.7 (2.5%) | 52.4 (1.3%) | 69.2 (1.6%) | 121.0 (0.4%) |
| aime2025/II-11 t0 (on) | wrong | 36.7 (1.8%) | 52.5 (1.3%) | 69.4 (1.4%) | 119.5 (0.3%) |
| aime2025/II-15 t1 (on) | wrong | 36.8 (1.9%) | 52.3 (1.6%) | 69.0 (1.8%) | 119.4 (2.0%) |
| aime2024/II-3 t0 (off) | thinking off | 36.8 (1.9%) | 52.2 (1.5%) | 68.8 (1.5%) | – |
| aime2025/II-15 t0 (off) | thinking off | 36.8 (1.6%) | 52.4 (1.5%) | 69.2 (1.6%) | – |
| aime2025/I-11 t0 (on) | reference | 40.1 (1.2%) | 52.7 (1.6%) | 69.4 (1.7%) | 120.1 (0.5%) |

**MLP**

| Trace | Class | L = 1024 | L = 4096 | L = 8192 | L = 16384 |
|---|---|---|---|---|---|
| aime2024/I-8 t0 (on) | correct | 77.9 (1.5%) | 78.5 (1.7%) | 78.6 (1.6%) | 77.9 (0.1%) |
| aime2025/I-7 t0 (on) | correct | 78.3 (1.6%) | 78.7 (1.6%) | 79.4 (1.6%) | 78.8 (0.1%) |
| aime2025/I-9 t0 (on) | correct | 78.0 (1.7%) | 78.7 (1.7%) | 78.1 (1.7%) | 78.5 (0.3%) |
| aime2025/II-11 t1 (on) | correct | 78.3 (1.7%) | 78.9 (1.5%) | 78.3 (1.8%) | 78.3 (0.4%) |
| aime2025/II-15 t0 (on) | correct | 78.4 (1.9%) | 78.8 (1.7%) | 79.2 (1.5%) | 79.3 (0.0%) |
| aime2024/I-8 t1 (on) | wrong | 78.6 (1.7%) | 78.5 (1.5%) | 79.4 (1.6%) | 78.0 (0.1%) |
| aime2025/I-7 t1 (on) | wrong | 78.2 (1.6%) | 78.9 (1.7%) | 78.6 (1.6%) | 80.0 (0.1%) |
| aime2025/I-9 t1 (on) | wrong | 78.3 (1.9%) | 79.0 (1.6%) | 79.3 (1.5%) | 78.1 (0.5%) |
| aime2025/II-11 t0 (on) | wrong | 78.9 (1.5%) | 78.8 (1.7%) | 78.4 (1.8%) | 78.3 (1.4%) |
| aime2025/II-15 t1 (on) | wrong | 78.3 (1.5%) | 79.0 (1.6%) | 79.4 (1.6%) | 79.3 (0.2%) |
| aime2024/II-3 t0 (off) | thinking off | 78.7 (1.4%) | 78.7 (1.7%) | 78.4 (1.9%) | – |
| aime2025/II-15 t0 (off) | thinking off | 78.9 (1.6%) | 78.7 (1.7%) | 79.4 (1.6%) | – |
| aime2025/I-11 t0 (on) | reference | 78.9 (1.8%) | 78.5 (1.6%) | 78.9 (1.6%) | 78.2 (0.3%) |

**Full step**

| Trace | Class | L = 1024 | L = 4096 | L = 8192 | L = 16384 |
|---|---|---|---|---|---|
| aime2024/I-8 t0 (on) | correct | 5002.4 (1.7%) | 5600.4 (1.1%) | 6316.7 (1.7%) | 7749.9 (1.6%) |
| aime2025/I-7 t0 (on) | correct | 5044.6 (1.6%) | 5618.2 (1.2%) | 6386.2 (0.3%) | 7737.9 (1.5%) |
| aime2025/I-9 t0 (on) | correct | 5038.6 (1.7%) | 5605.1 (1.2%) | 6344.3 (1.8%) | 7753.8 (1.5%) |
| aime2025/II-11 t1 (on) | correct | 5042.1 (1.7%) | 5631.7 (1.5%) | 6318.2 (1.7%) | 7753.6 (1.6%) |
| aime2025/II-15 t0 (on) | correct | 5042.2 (1.6%) | 5651.7 (1.8%) | 6371.1 (0.2%) | 7738.6 (1.2%) |
| aime2024/I-8 t1 (on) | wrong | 5013.9 (1.5%) | 5630.2 (1.6%) | 6375.6 (0.4%) | 7719.9 (1.2%) |
| aime2025/I-7 t1 (on) | wrong | 5032.6 (1.7%) | 5608.8 (1.2%) | 6339.5 (1.8%) | 7767.6 (1.5%) |
| aime2025/I-9 t1 (on) | wrong | 5037.5 (1.7%) | 5607.6 (1.1%) | 6350.6 (0.5%) | 7761.2 (1.5%) |
| aime2025/II-11 t0 (on) | wrong | 5034.5 (1.7%) | 5638.2 (1.5%) | 6277.7 (0.4%) | 7743.4 (1.6%) |
| aime2025/II-15 t1 (on) | wrong | 5041.9 (1.7%) | 5626.8 (1.6%) | 6311.8 (1.4%) | 7761.1 (1.6%) |
| aime2024/II-3 t0 (off) | thinking off | 5025.1 (1.5%) | 5613.0 (1.1%) | 6404.3 (0.4%) | – |
| aime2025/II-15 t0 (off) | thinking off | 5036.0 (1.7%) | 5598.3 (1.0%) | 6334.4 (1.6%) | – |
| aime2025/I-11 t0 (on) | reference | 5045.7 (0.9%) | 5630.9 (1.6%) | 6305.4 (0.5%) | 7757.5 (1.5%) |

## 2. Per class: mean ± std across traces (spread = (max − min) / mean)

| L | Component | Correct | Wrong | Thinking off | I-11 t0 (reference) | Wrong − correct (class means) |
|---|---|---|---|---|---|---|
| 1024 | Attention | 36.6 ± 0.4, spread 2.7% (n = 5) | 36.7 ± 0.0, spread 0.3% (n = 5) | 36.8 ± 0.0, spread 0.0% (n = 2) | 40.1 | +0.5% |
| 1024 | MLP | 78.2 ± 0.2, spread 0.6% (n = 5) | 78.5 ± 0.3, spread 0.9% (n = 5) | 78.8 ± 0.1, spread 0.3% (n = 2) | 78.9 | +0.4% |
| 1024 | Full step | 5034.0 ± 17.8, spread 0.8% (n = 5) | 5032.1 ± 10.8, spread 0.6% (n = 5) | 5030.5 ± 7.7, spread 0.2% (n = 2) | 5045.7 | -0.0% |
| 4096 | Attention | 52.1 ± 0.2, spread 0.8% (n = 5) | 52.3 ± 0.2, spread 0.9% (n = 5) | 52.3 ± 0.1, spread 0.4% (n = 2) | 52.7 | +0.4% |
| 4096 | MLP | 78.7 ± 0.2, spread 0.6% (n = 5) | 78.9 ± 0.2, spread 0.7% (n = 5) | 78.7 ± 0.1, spread 0.1% (n = 2) | 78.5 | +0.2% |
| 4096 | Full step | 5621.4 ± 20.9, spread 0.9% (n = 5) | 5622.3 ± 13.5, spread 0.5% (n = 5) | 5605.7 ± 10.4, spread 0.3% (n = 2) | 5630.9 | +0.0% |
| 8192 | Attention | 69.1 ± 0.1, spread 0.5% (n = 5) | 69.2 ± 0.2, spread 0.6% (n = 5) | 69.0 ± 0.2, spread 0.5% (n = 2) | 69.4 | +0.2% |
| 8192 | MLP | 78.7 ± 0.6, spread 1.7% (n = 5) | 79.0 ± 0.5, spread 1.2% (n = 5) | 78.9 ± 0.7, spread 1.2% (n = 2) | 78.9 | +0.4% |
| 8192 | Full step | 6347.3 ± 31.1, spread 1.1% (n = 5) | 6331.0 ± 37.6, spread 1.5% (n = 5) | 6369.4 ± 49.5, spread 1.1% (n = 2) | 6305.4 | -0.3% |
| 16384 | Attention | 120.5 ± 0.7, spread 1.4% (n = 5) | 119.6 ± 1.2, spread 2.7% (n = 5) | – | 120.1 | -0.8% |
| 16384 | MLP | 78.6 ± 0.5, spread 1.8% (n = 5) | 78.7 ± 0.9, spread 2.5% (n = 5) | – | 78.2 | +0.2% |
| 16384 | Full step | 7746.8 ± 7.9, spread 0.2% (n = 5) | 7750.7 ± 19.4, spread 0.6% (n = 5) | – | 7757.5 | +0.0% |

## 3. Paired difference within each problem: (wrong − correct) / correct

Each problem has one correct and one wrong thinking-on trace (trial in brackets: correct / wrong). Noise column: two-run error from the within-run std, ±2·sqrt(cv_w² + cv_c²)/sqrt(T), averaged over the pairs.

| L | Component | aime2024/I-8 (t0/t1) | aime2025/I-7 (t0/t1) | aime2025/I-9 (t0/t1) | aime2025/II-11 (t1/t0) | aime2025/II-15 (t0/t1) | Mean | Range | Within-run noise (2σ) |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | Attention | +2.5% | -0.1% | +0.3% | -0.1% | -0.1% | +0.5% | -0.1% … +2.5% | ±1.8% |
| 4096 | Attention | +0.5% | +0.2% | +0.6% | +0.6% | +0.2% | +0.4% | +0.2% … +0.6% | ±1.3% |
| 8192 | Attention | +0.3% | +0.1% | +0.3% | +0.5% | -0.3% | +0.2% | -0.3% … +0.5% | ±1.4% |
| 16384 | Attention | +0.5% | -2.9% | +0.3% | -1.4% | -0.5% | -0.8% | -2.9% … +0.5% | ±0.7% |
| 1024 | MLP | +0.9% | -0.1% | +0.5% | +0.8% | -0.2% | +0.4% | -0.2% … +0.9% | ±1.5% |
| 4096 | MLP | +0.0% | +0.3% | +0.4% | -0.2% | +0.2% | +0.2% | -0.2% … +0.4% | ±1.5% |
| 8192 | MLP | +1.0% | -1.0% | +1.4% | +0.1% | +0.2% | +0.4% | -1.0% … +1.4% | ±1.5% |
| 16384 | MLP | +0.1% | +1.5% | -0.5% | +0.0% | -0.1% | +0.2% | -0.5% … +1.5% | ±0.3% |
| 1024 | Full step | +0.2% | -0.2% | -0.0% | -0.2% | -0.0% | -0.0% | -0.2% … +0.2% | ±1.5% |
| 4096 | Full step | +0.5% | -0.2% | +0.0% | +0.1% | -0.4% | +0.0% | -0.4% … +0.5% | ±1.2% |
| 8192 | Full step | +0.9% | -0.7% | +0.1% | -0.6% | -0.9% | -0.3% | -0.9% … +0.9% | ±1.1% |
| 16384 | Full step | -0.4% | +0.4% | +0.1% | -0.1% | +0.3% | +0.1% | -0.4% … +0.4% | ±1.3% |

## 4. Noise reference: the same trace measured twice

| Repeat | Component | L = 1024 | L = 4096 | L = 8192 | L = 16384 |
|---|---|---|---|---|---|
| aime2025/I-11 t0: `20261118-060530` A_decode → `20261127-062321` A_decode_p3base | Attention | +6.9% (70→81 °C) | +7.6% (69→82 °C) | +7.2% (73→82 °C) | +2.7% (74→83 °C) |
| aime2025/I-11 t0: `20261118-060530` A_decode → `20261127-062321` A_decode_p3base | MLP | +0.6% (74→81 °C) | +0.3% (73→82 °C) | +0.8% (73→82 °C) | +0.4% (74→81 °C) |
| aime2025/I-11 t0: `20261118-060530` A_decode → `20261127-062321` A_decode_p3base | Full step | +0.1% (80→82 °C) | +0.4% (80→82 °C) | +0.0% (80→82 °C) | +0.3% (80→82 °C) |
| aime2024/I-8 t0: `20261118-070708` A_decode_B_correct → `20261127-073044` A_decode_B_aime2024_I-8_t0 | Attention | -4.2% (71→66 °C) | +4.3% (73→81 °C) | +3.7% (74→83 °C) | +2.0% (74→81 °C) |
| aime2024/I-8 t0: `20261118-070708` A_decode_B_correct → `20261127-073044` A_decode_B_aime2024_I-8_t0 | MLP | -0.3% (73→74 °C) | +0.5% (73→80 °C) | +0.1% (74→81 °C) | -0.3% (74→81 °C) |
| aime2024/I-8 t0: `20261118-070708` A_decode_B_correct → `20261127-073044` A_decode_B_aime2024_I-8_t0 | Full step | -0.9% (80→78 °C) | -0.4% (80→82 °C) | +0.1% (80→81 °C) | +0.1% (78→82 °C) |
| aime2025/I-11 t0: `20261127-062321` A_decode_p3base → `20261127-072632` A_decode_sdpa_flash | Attention | -10.1% (81→66 °C) | – | -2.1% (82→79 °C) | – |
| aime2025/I-11 t0: `20261127-062321` A_decode_p3base → `20261127-072632` A_decode_sdpa_flash | Full step | -0.8% (82→75 °C) | – | -0.2% (82→81 °C) | – |
| aime2025/I-11 live J/token: `20261127-061052` → `20261127-091554` | live step | -0.00% | -0.01% | -0.02% | -0.05% |

Notes:
- Cells are raw mJ per call (idle not subtracted; idle power was similar across these runs, see the trace table). Full step = whole model forward for one token with logits, so it already counts all 36 layers.
- Within-run std/mean is 0.1–2.6% per cell; differences between two runs of the *same* trace (table 4) are larger than that, so the run-to-run spread, not the within-run std, is the noise floor for a wrong-vs-correct comparison.
- The traces differ only in which tokens fill the KV cache and form the input; the tensor shapes and kernels are identical at equal L, so any difference would have to come from data-dependent power.
- Thinking-off traces are both wrong (each hit the 8192-token cap) and only reach L = 8192. The I-11 reference trace is wrong and hit the 32768-token cap; it is not in the class means.
- Same-trace repeats (table 4): full step and MLP agree to within 0.9%; single attention cells move by 2–10% between runs (also within one session: the I-11 attention cell at L = 1024 in the baseline run is ~9% above every other trace and above the flash rerun of the same trace, so treat it as an outlier cell). The GPU temperature during each cell is shown; the cross-session offsets coincide with ~8–12 °C hotter cells on 2026-11-27, but this is not tested further here.
- Live row: whole-model J/token of the 512-token window containing L, two live runs of I-11 t0 in the same session (a repeat measured without replay).
- Mean power during a cell (mJ / µs): full step 295–301 W, attention 239–302 W; board power limit 300 W. The full step runs at the limit, so its energy is ≈ limit × time: a data-dependent power difference would show up as a clock/time change, which the µs per call would also show.
- In four of five problems the correct trace is trial 0, which was replayed first (II-11 is the exception), so order/drift and correctness are partly confounded; the run times are in the run ids.

Summary: largest |wrong − correct| over problems and contexts: Attention 2.9%, MLP 1.5%, Full step 0.9%; mean over problems at each L: Attention -0.8% … +0.5%, MLP +0.2% … +0.4%, Full step -0.3% … +0.1%. Largest same-trace repeat difference: Attention 10.1%, MLP 0.8%, Full step 0.9%. Paired cells beyond their within-run 2σ: 9 of 60, 5 with wrong higher and 4 with wrong lower (Attention L = 1024 aime2024/I-8 +2.5% (±1.7%); Attention L = 16384 aime2024/I-8 +0.5% (±0.2%); Attention L = 16384 aime2025/I-7 -2.9% (±0.5%); Attention L = 16384 aime2025/II-11 -1.4% (±0.2%); MLP L = 8192 aime2025/I-9 +1.4% (±1.4%); MLP L = 16384 aime2024/I-8 +0.1% (±0.1%); MLP L = 16384 aime2025/I-7 +1.5% (±0.1%); MLP L = 16384 aime2025/I-9 -0.5% (±0.4%); Full step L = 8192 aime2025/II-15 -0.9% (±0.9%)).

Command: `python analysis/analyze_expb_pairs.py --base results/runs/A_decode_p3base/20261127-062321_A_decode_p3base_gpu0_43ea41d9 --runs results/runs/A_decode_B_aime2024_I-8_t0/20261127-073044_A_decode_B_aime2024_I-8_t0_gpu0_02755788 results/runs/A_decode_B_aime2024_I-8_t1/20261127-073639_A_decode_B_aime2024_I-8_t1_gpu0_5413ad6d results/runs/A_decode_B_aime2025_I-7_t0/20261127-080611_A_decode_B_aime2025_I-7_t0_gpu0_5610d247 results/runs/A_decode_B_aime2025_I-7_t1/20261127-081205_A_decode_B_aime2025_I-7_t1_gpu0_74236053 results/runs/A_decode_B_aime2025_I-9_t0/20261127-074233_A_decode_B_aime2025_I-9_t0_gpu0_6da8ac8a results/runs/A_decode_B_aime2025_I-9_t1/20261127-074827_A_decode_B_aime2025_I-9_t1_gpu0_b77f1b51 results/runs/A_decode_B_aime2025_II-11_t0/20261127-075422_A_decode_B_aime2025_II-11_t0_gpu0_b89a18e1 results/runs/A_decode_B_aime2025_II-11_t1/20261127-080016_A_decode_B_aime2025_II-11_t1_gpu0_213ff646 results/runs/A_decode_B_aime2025_II-15_t0/20261127-081800_A_decode_B_aime2025_II-15_t0_gpu0_a6ec2024 results/runs/A_decode_B_aime2025_II-15_t1/20261127-082354_A_decode_B_aime2025_II-15_t1_gpu0_025cb29d results/runs/A_decode_Boff_aime2024_II-3/20261127-083421_A_decode_Boff_aime2024_II-3_gpu0_fbe1da66 results/runs/A_decode_Boff_aime2025_II-15/20261127-082948_A_decode_Boff_aime2025_II-15_gpu0_4bf5e109 --source results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0 results/runs/B2b_aime/20261117-000045_B2b_aime_gpu0_4d9566a3 --repeat results/runs/A_decode/20261118-060530_A_decode_gpu0_2973a123 results/runs/A_decode_p3base/20261127-062321_A_decode_p3base_gpu0_43ea41d9 --repeat results/runs/A_decode_B_correct/20261118-070708_A_decode_B_correct_gpu0_9e3882bc results/runs/A_decode_B_aime2024_I-8_t0/20261127-073044_A_decode_B_aime2024_I-8_t0_gpu0_02755788 --repeat results/runs/A_decode_p3base/20261127-062321_A_decode_p3base_gpu0_43ea41d9 results/runs/A_decode_sdpa_flash/20261127-072632_A_decode_sdpa_flash_gpu0_ab0e5c9e --live-repeat results/runs/Live_trace_dyn/20261127-061052_Live_trace_dyn_gpu0_94061297 results/runs/Live_trace_I11_rep_dynamic/20261127-091554_Live_trace_I11_rep_dynamic_gpu0_94061297 --out P3_expb_pairs_pro5000`
