# CUDA-graph ablation: CPU launch overhead in decode (RTX 6000 Ada, GPU 0)

A CUDA graph records one call of a component and replays it with one launch: the same kernels on the same inputs, without Python and per-kernel launch cost. Graph vs no graph = the CPU launch overhead. All graph replays give the same logits as the normal step (results/logs/graph_check_qwen_20261203.log, results/logs/mamba/graph_check_20261203.log). All arms ran in one queue on one GPU, I-11 text, T = 10.

**Repro gate (GPU 0 vs 28 Oct): failed at 6.9%** (all six lower; same time per token, ~5% lower power at ~10 °C lower temperature than the throttled reference). Decision 2026-12-03: continue; these joules are compared only within this queue, never with older GPU 0 runs.

## Qwen3-8B

- DynamicCache: `20261203-123415_A_decode_g0_dynamic_gpu0_8a59d2cb` (complete, idle 49.1 W, T = 10)
- DynamicCache + graph: `20261203-125815_A_decode_g0_dynamic_graph_gpu0_26241490` (complete, idle 66.4 W, T = 10)
- in-place cache: `20261203-132115_A_decode_g0_inplace_gpu0_0be03662` (complete, idle 65.7 W, T = 10)
- in-place cache + graph: `20261203-134515_A_decode_g0_inplace_graph_gpu0_795ba40a` (complete, idle 64.2 W, T = 10)

### Full decode step: J (ms), change vs the first arm

| Context | DynamicCache | DynamicCache + graph | in-place cache | in-place cache + graph |
|---|---|---|---|---|
| 256 | 6.54 J (26.6 ms) | 5.16 J (19.7 ms), -21.1% | 6.63 J (26.7 ms), +1.3% | 5.05 J (19.3 ms), -22.8% |
| 1024 | 6.82 J (27.3 ms) | 5.28 J (20.3 ms), -22.6% | 6.59 J (26.9 ms), -3.5% | 5.12 J (19.5 ms), -25.0% |
| 4096 | 7.34 J (29.5 ms) | 5.64 J (21.6 ms), -23.2% | 6.87 J (28.5 ms), -6.5% | 5.25 J (20.0 ms), -28.5% |
| 8192 | 8.21 J (32.0 ms) | 6.14 J (23.5 ms), -25.1% | 7.23 J (30.0 ms), -12.0% | 5.34 J (20.7 ms), -34.9% |
| 16384 | 9.11 J (35.6 ms) | 7.28 J (27.6 ms), -20.1% | 7.54 J (30.7 ms), -17.2% | 5.82 J (22.1 ms), -36.2% |
| 32768 | 12.83 J (48.2 ms) | 10.30 J (39.1 ms), -19.7% | 8.40 J (33.7 ms), -34.5% | 6.46 J (24.7 ms), -49.7% |

### A 32768-token answer (full step integrated over L = 0 .. 32768)

| Arm | kJ | vs first arm | minutes |
|---|---|---|---|
| DynamicCache | 311 | — | 20.1 |
| DynamicCache + graph | 245 | -21.2% | 15.5 |
| in-place cache | 247 | -20.5% | 16.8 |
| in-place cache + graph | 189 | -39.2% | 12.1 |

### Components at L = 1024: mJ per call (µs)

| Component | DynamicCache | DynamicCache + graph | in-place cache | in-place cache + graph |
|---|---|---|---|---|
| input_norm | 4.9 (58) | 1.2 (9) | 5.2 (57) | 1.1 (9) |
| attention | 66.1 (402) | 39.1 (155) | 63.3 (414) | 36.3 (144) |
| post_norm | 4.6 (58) | 1.1 (9) | 4.6 (58) | 1.1 (9) |
| mlp | 88.6 (339) | 88.0 (335) | 87.9 (337) | 87.6 (334) |
| layer | 165.3 (669) | 132.5 (512) | 162.4 (653) | 129.4 (501) |
| embed | 1.1 (12) | 0.4 (4) | 1.1 (12) | 0.4 (4) |
| final_norm | 4.5 (59) | 1.2 (9) | 4.7 (58) | 1.1 (9) |
| lm_head | 352.0 (1330) | 353.4 (1334) | 352.9 (1334) | 352.4 (1333) |
| full_step | 6823.0 (27334) | 5278.0 (20265) | 6586.0 (26866) | 5115.8 (19503) |
| *model %Capture* | 92.5% | 97.1% | 94.2% | 98.0% |
| *block %Capture* | 99.3% | 97.7% | 99.1% | 97.5% |

### Components at L = 32768: mJ per call (µs)

| Component | DynamicCache | DynamicCache + graph | in-place cache | in-place cache + graph |
|---|---|---|---|---|
| input_norm | 4.9 (59) | 1.2 (9) | 5.2 (57) | 1.2 (9) |
| attention | 221.2 (890) | 186.7 (703) | 95.1 (437) | 79.4 (308) |
| post_norm | 5.0 (59) | 1.1 (9) | 4.9 (57) | 1.1 (9) |
| mlp | 88.2 (337) | 87.9 (334) | 88.1 (337) | 88.3 (334) |
| layer | 325.0 (1281) | 277.2 (1045) | 218.8 (878) | 168.1 (648) |
| embed | 1.1 (12) | 0.4 (4) | 1.1 (12) | 0.4 (4) |
| final_norm | 4.8 (59) | 1.1 (9) | 4.4 (58) | 1.1 (9) |
| lm_head | 354.2 (1337) | 356.5 (1334) | 356.3 (1342) | 356.3 (1331) |
| full_step | 12834.1 (48159) | 10304.2 (39097) | 8404.4 (33682) | 6461.0 (24714) |
| *model %Capture* | 94.0% | 100.3% | 98.0% | 99.2% |
| *block %Capture* | 98.3% | 99.9% | 88.4% | 101.0% |

Largest trial-to-trial std/mean in this section: 13.5%.

## Nemotron-Nano-9B-v2 (in-place KV + GQA)

- positions on GPU (host syncs): `20261203-140801_Nemotron_decode_g0_gpupos_gpu0_7cff4147` (complete, idle 63.6 W, T = 10)
- positions on CPU: `20261203-145159_Nemotron_decode_g0_cpupos_gpu0_c04a167b` (complete, idle 65.4 W, T = 10)
- positions on CPU + graph: `20261203-153602_Nemotron_decode_g0_graph_gpu0_af428e6d` (complete, idle 64.5 W, T = 10)

### Full decode step: J (ms), change vs the first arm

| Context | positions on GPU (host syncs) | positions on CPU | positions on CPU + graph |
|---|---|---|---|
| 256 | 7.79 J (36.1 ms) | 5.95 J (22.9 ms), -23.6% | 5.08 J (19.4 ms), -34.8% |
| 1024 | 7.82 J (36.0 ms) | 5.88 J (23.0 ms), -24.8% | 5.12 J (19.4 ms), -34.5% |
| 4096 | 7.85 J (36.0 ms) | 5.91 J (23.0 ms), -24.8% | 5.15 J (19.6 ms), -34.4% |
| 8192 | 7.89 J (36.2 ms) | 5.89 J (23.0 ms), -25.3% | 5.14 J (19.7 ms), -34.9% |
| 16384 | 8.00 J (36.6 ms) | 5.90 J (22.9 ms), -26.3% | 5.16 J (19.8 ms), -35.5% |
| 32768 | 8.17 J (36.7 ms) | 5.97 J (22.9 ms), -26.9% | 5.23 J (20.0 ms), -35.9% |

### A 32768-token answer (full step integrated over L = 0 .. 32768)

| Arm | kJ | vs first arm | minutes |
|---|---|---|---|
| positions on GPU (host syncs) | 262 | — | 19.9 |
| positions on CPU | 194 | -26.0% | 12.5 |
| positions on CPU + graph | 169 | -35.3% | 10.8 |

### Components at L = 1024: mJ per call (µs)

| Component | positions on GPU (host syncs) | positions on CPU | positions on CPU + graph |
|---|---|---|---|
| m_block@0 | 168.7 (885) | 139.4 (603) | 91.8 (345) |
| m_norm@0 | 5.7 (65) | 5.5 (64) | 1.4 (11) |
| m_mixer@0 | 147.5 (727) | 113.7 (444) | 87.2 (332) |
| m_in_proj@0 | 59.2 (221) | 58.5 (221) | 58.7 (222) |
| m_conv@0 | 2.4 (25) | 2.2 (25) | 0.5 (4) |
| m_ssm@0 | 7.5 (89) | 7.2 (88) | 1.1 (4) |
| m_gnorm@0 | 5.5 (75) | 5.4 (75) | 0.4 (4) |
| m_out_proj@0 | 26.5 (102) | 26.8 (102) | 26.8 (102) |
| f_block@1 | 89.3 (344) | 89.6 (343) | 85.4 (324) |
| f_mixer@1 | 82.6 (314) | 83.5 (313) | 82.5 (311) |
| a_block@14 | 66.2 (332) | 63.7 (301) | 39.9 (154) |
| a_mixer@14 | 38.1 (146) | 38.2 (146) | 37.2 (143) |
| a_sdpa@14 | 3.0 (23) | 3.1 (23) | 1.5 (8) |
| embed | 1.1 (13) | 1.0 (13) | 0.4 (4) |
| final_norm | 5.2 (68) | 5.0 (66) | 1.3 (11) |
| lm_head | 336.6 (1259) | 334.6 (1258) | 334.3 (1255) |
| full_step | 7819.8 (35985) | 5881.1 (22955) | 5124.1 (19445) |
| *model %Capture* | 94.6% | 112.2% | 99.7% |
| *Mamba mixer %Capture* | 68.5% | 88.0% | 100.4% |

### Components at L = 32768: mJ per call (µs)

| Component | positions on GPU (host syncs) | positions on CPU | positions on CPU + graph |
|---|---|---|---|
| m_block@0 | 170.1 (881) | 144.6 (608) | 92.7 (345) |
| m_norm@0 | 5.7 (65) | 5.6 (65) | 1.4 (11) |
| m_mixer@0 | 148.3 (747) | 114.8 (448) | 88.3 (331) |
| m_in_proj@0 | 58.5 (221) | 59.9 (221) | 58.8 (221) |
| m_conv@0 | 2.1 (25) | 2.2 (25) | 0.5 (4) |
| m_ssm@0 | 7.1 (88) | 7.4 (88) | 1.1 (4) |
| m_gnorm@0 | 5.5 (75) | 5.2 (74) | 0.5 (4) |
| m_out_proj@0 | 26.6 (102) | 26.7 (102) | 26.8 (102) |
| f_block@1 | 89.4 (346) | 89.9 (346) | 85.0 (323) |
| f_mixer@1 | 83.1 (313) | 83.0 (314) | 83.6 (312) |
| a_block@14 | 112.8 (502) | 101.1 (402) | 80.3 (306) |
| a_mixer@14 | 85.8 (333) | 92.0 (358) | 77.3 (293) |
| a_sdpa@14 | 49.0 (189) | 52.2 (202) | 48.4 (186) |
| embed | 1.2 (13) | 1.1 (13) | 0.5 (4) |
| final_norm | 5.2 (67) | 5.0 (66) | 1.3 (11) |
| lm_head | 334.5 (1256) | 335.2 (1258) | 336.8 (1260) |
| full_step | 8169.7 (36679) | 5974.0 (22939) | 5234.2 (20035) |
| *model %Capture* | 93.3% | 115.4% | 101.0% |
| *Mamba mixer %Capture* | 67.3% | 88.3% | 99.3% |

Largest trial-to-trial std/mean in this section: 15.7%.

Joules are only comparable within this GPU and this queue; the % changes transfer.
