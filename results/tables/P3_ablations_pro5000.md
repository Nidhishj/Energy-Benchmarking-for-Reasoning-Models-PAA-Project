# Phase 3 ablations: attention kernel and measurement method (NVIDIA RTX PRO 5000 Blackwell)

GPU `…327428f0`, Qwen3-8B bf16, trace aime2025/I-11 t0 (thinking on), layer 18, DynamicCache. One call = one module (or the whole model forward) for one new token with L tokens in the KV cache. Raw mJ per call (std/mean over trials).

Runs:

- baseline (SDPA, default kernel): `20261127-062321_A_decode_p3base_gpu0_43ea41d9` (complete), idle 45.9 W, T = 10, contexts [256, 1024, 4096, 8192, 16384, 32768]
- eager attention: `20261127-065623_A_decode_eager_gpu0_e2ac0635` (complete), idle 46.2 W, T = 10, contexts [256, 1024, 4096, 8192, 16384, 32768]
- SDPA forced to math: `20261127-072154_A_decode_sdpa_math_gpu0_cba376db` (complete), idle 43.9 W, T = 10, contexts [1024, 8192, 32768]
- SDPA forced to flash: `20261127-072632_A_decode_sdpa_flash_gpu0_ab0e5c9e` (complete), idle 40.1 W, T = 10, contexts [1024, 8192, 32768]
- SDPA forced to efficient: `20261127-072547_A_decode_sdpa_efficient_gpu0_ab0b4e59` (complete), idle 44.3 W, T = 10, contexts [1024, 8192, 32768]
- SDPA forced to cudnn: `20261127-072959_A_decode_sdpa_cudnn_gpu0_da49c7a4` (complete), idle 44.2 W, T = 10, contexts [1024, 8192, 32768]
- no sync before counter reads: `20261127-070547_A_decode_nosync_gpu0_b4c18b45` (complete), idle 45.7 W, T = 10, contexts [1024, 16384]
- layers cycled: `20261127-071347_A_decode_cycled_gpu0_131efee8` (complete), idle 43.4 W, T = 10, contexts [1024, 16384]
- reference, all 9 components: `20261118-060530_A_decode_gpu0_2973a123` (complete), idle 46.3 W, T = 20, contexts [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
- single layer 0: `20261118-084520_A_decode_layer0_gpu0_cffee253` (complete), idle 43.7 W, T = 20, contexts [1024, 16384]
- single layer 35: `20261118-085059_A_decode_layer35_gpu0_53883e81` (complete), idle 43.4 W, T = 20, contexts [1024, 16384]
- live, sdpa: `20261127-061052_Live_trace_dyn_gpu0_94061297` (complete), idle 46.1 W
- live, eager: `20261127-093901_Live_trace_I11_eager_gpu0_481c5bed` (complete), idle 45.2 W

## 1. Attention kernel

### Attention module, per call: mJ (std/mean), µs, change in mJ vs baseline

| Context | SDPA default (baseline) | eager | SDPA math | SDPA flash |
|---|---|---|---|---|
| 256 | 33.4 (1.3%), 151 µs | 39.6 (1.4%), 190 µs, +18.4% | – | – |
| 1024 | 40.1 (1.2%), 152 µs | 51.2 (1.6%), 188 µs, +27.6% | 56.9 (1.3%), 202 µs, +42.0% | 36.0 (2.6%), 151 µs, -10.1% |
| 4096 | 52.7 (1.6%), 185 µs | 95.2 (1.4%), 318 µs, +80.4% | – | – |
| 8192 | 69.4 (1.7%), 235 µs | 163.4 (0.1%), 555 µs, +135.6% | 313.4 (1.0%), 1044 µs, +351.8% | 67.9 (1.5%), 234 µs, -2.1% |
| 16384 | 120.1 (0.5%), 401 µs | 299.9 (0.1%), 1014 µs, +149.6% | – | – |
| 32768 | 206.4 (0.3%), 692 µs | 561.6 (1.2%), 1906 µs, +172.1% | 1192.1 (0.9%), 4024 µs, +477.5% | 207.0 (0.0%), 691 µs, +0.3% |

### Full step (whole model, one token): J/token, ms/token, mean W, change vs baseline; attention share = 36 × attention / full step

| Context | SDPA default (baseline) | eager | SDPA math | SDPA flash |
|---|---|---|---|---|
| 256 | 4.88 J (1.5%), 16.5 ms, 296 W, share 25% | 5.07 J (1.8%), 17.1 ms, 297 W, +3.9%, share 28% | – | – |
| 1024 | 5.05 J (0.9%), 17.0 ms, 297 W, share 29% | 5.50 J (1.5%), 18.4 ms, 299 W, +9.0%, share 33% | 5.68 J (1.7%), 19.1 ms, 297 W, +12.6%, share 36% | 5.01 J (1.7%), 16.9 ms, 297 W, -0.8%, share 26% |
| 4096 | 5.63 J (1.6%), 18.9 ms, 297 W, share 34% | 6.99 J (1.5%), 23.6 ms, 297 W, +24.2%, share 49% | – | – |
| 8192 | 6.31 J (0.5%), 21.3 ms, 296 W, share 40% | 9.44 J (1.1%), 31.8 ms, 297 W, +49.8%, share 62% | 14.66 J (1.6%), 49.3 ms, 297 W, +132.5%, share 77% | 6.29 J (1.5%), 21.2 ms, 296 W, -0.2%, share 39% |
| 16384 | 7.76 J (1.5%), 26.1 ms, 298 W, share 56% | 14.33 J (1.6%), 48.3 ms, 297 W, +84.8%, share 75% | – | – |
| 32768 | 10.91 J (1.7%), 36.7 ms, 297 W, share 68% | 23.83 J (1.1%), 80.3 ms, 297 W, +118.5%, share 85% | 46.86 J (1.7%), 157.0 ms, 299 W, +329.6%, share 92% | 10.90 J (1.5%), 36.7 ms, 297 W, -0.0%, share 68% |

### Backends that cannot run

- **SDPA efficient** (`20261127-072547_A_decode_sdpa_efficient_gpu0_ab0b4e59`): cannot run at any context (1024, 8192, 32768; components attention, full_step): "No available kernel. Aborting execution.". PyTorch's reason (run log): "For dense input, both fused kernels require query, key and value to have the same num_heads. Query.sizes(): [1, 32, 1, 128], Key/Value sizes(): [1, 8, L+1, 128] instead."
- **SDPA cudnn** (`20261127-072959_A_decode_sdpa_cudnn_gpu0_da49c7a4`): cannot run at any context (1024, 8192, 32768; components attention, full_step): "No available kernel. Aborting execution.". PyTorch's reason (run log): "cudnn SDPA does not support sequence length 1."

## 2. Measurement method: no sync, cycling over all layers

mJ per call (std/mean), µs per call; change in mJ vs the reference run `20261118-060530_A_decode_gpu0_2973a123` (same GPU, same trace, synced, layer 18, all 9 components, T = 20).

**L = 1024**

| Component | reference (sync, layer 18) | baseline (sync, layer 18) | no sync | cycled (sync, 36 layers) | layer 0 | layer 35 |
|---|---|---|---|---|---|---|
| input_norm | 2.5 (5.5%), 25 µs | – | 2.3 (2.5%), 25 µs, -8.4% | 2.3 (2.5%), 25 µs, -10.3% | – | – |
| attention | 37.5 (2.1%), 152 µs | 40.1 (1.2%), 152 µs, +6.9% | 36.2 (1.5%), 150 µs, -3.4% | 36.7 (1.9%), 151 µs, -2.1% | 37.4 (2.3%), 153 µs, -0.3% | 37.1 (2.5%), 150 µs, -1.2% |
| post_norm | 2.4 (3.6%), 25 µs | – | 2.4 (2.7%), 25 µs, -1.3% | 2.4 (2.7%), 26 µs, -1.5% | – | – |
| mlp | 78.4 (1.7%), 263 µs | 78.9 (1.8%), 264 µs, +0.6% | 76.7 (1.2%), 256 µs, -2.3% | 77.9 (1.7%), 262 µs, -0.7% | 79.2 (1.5%), 265 µs, +1.0% | 78.6 (1.6%), 263 µs, +0.2% |
| layer | 127.2 (1.1%), 429 µs | 126.0 (0.1%), 429 µs, -1.0% | 125.9 (1.3%), 426 µs, -1.1% | 127.2 (0.3%), 431 µs, -0.0% | 128.1 (1.0%), 430 µs, +0.7% | 126.8 (0.7%), 429 µs, -0.3% |
| embed | 0.5 (5.1%), 5 µs | – | 0.5 (3.5%), 5 µs, -0.5% | 0.5 (3.8%), 5 µs, -0.6% | – | – |
| final_norm | 2.3 (3.2%), 26 µs | – | 2.4 (2.9%), 26 µs, +5.8% | 2.4 (2.7%), 26 µs, +6.4% | – | – |
| lm_head | 310.6 (1.6%), 1043 µs | – | 225.0 (13.7%), 753 µs, -27.6% | 310.2 (1.6%), 1043 µs, -0.1% | – | – |
| full_step | 5039.0 (1.7%), 16951 µs | 5045.7 (0.9%), 16978 µs, +0.1% | 4995.3 (1.6%), 16893 µs, -0.9% | 5024.0 (1.8%), 16906 µs, -0.3% | – | – |

**L = 16384**

| Component | reference (sync, layer 18) | baseline (sync, layer 18) | no sync | cycled (sync, 36 layers) | layer 0 | layer 35 |
|---|---|---|---|---|---|---|
| input_norm | 2.5 (5.7%), 25 µs | – | 2.6 (4.1%), 25 µs, +2.3% | 2.6 (3.8%), 25 µs, +3.4% | – | – |
| attention | 117.0 (1.8%), 395 µs | 120.1 (0.5%), 401 µs, +2.7% | 117.3 (1.4%), 393 µs, +0.2% | 117.1 (1.8%), 395 µs, +0.1% | 118.7 (0.5%), 400 µs, +1.4% | 119.2 (1.3%), 401 µs, +1.9% |
| post_norm | 2.5 (4.8%), 25 µs | – | 2.5 (3.4%), 25 µs, +0.5% | 2.5 (2.4%), 26 µs, +1.7% | – | – |
| mlp | 77.9 (1.7%), 262 µs | 78.2 (0.3%), 264 µs, +0.4% | 75.8 (1.6%), 256 µs, -2.7% | 78.2 (1.6%), 262 µs, +0.3% | 78.2 (0.0%), 265 µs, +0.4% | 78.4 (0.9%), 264 µs, +0.6% |
| layer | 205.2 (1.5%), 689 µs | 205.5 (1.2%), 690 µs, +0.1% | 202.1 (1.8%), 683 µs, -1.5% | 204.1 (1.4%), 687 µs, -0.6% | 205.0 (1.2%), 690 µs, -0.1% | 205.7 (1.1%), 691 µs, +0.2% |
| embed | 0.5 (4.8%), 5 µs | – | 0.5 (3.4%), 5 µs, -0.6% | 0.5 (3.0%), 5 µs, -1.6% | – | – |
| final_norm | 2.3 (2.9%), 26 µs | – | 2.4 (2.8%), 26 µs, +6.2% | 2.4 (1.6%), 26 µs, +6.3% | – | – |
| lm_head | 310.6 (1.6%), 1043 µs | – | 224.1 (12.3%), 752 µs, -27.8% | 310.7 (1.7%), 1042 µs, +0.0% | – | – |
| full_step | 7736.0 (1.7%), 25970 µs | 7757.5 (1.5%), 26062 µs, +0.3% | 7657.0 (1.5%), 25895 µs, -1.0% | 7709.3 (1.9%), 25905 µs, -0.3% | – | – |

### CLEAR checks

| Context | Run | Block %Capture | Model %Capture | 36 × layer / full step |
|---|---|---|---|---|
| 1024 | reference (sync, layer 18) | 95.0% | 97.1% | 90.9% |
| 1024 | baseline (sync, layer 18) | – (components not measured) | – (components not measured) | 89.9% |
| 1024 | no sync | 93.4% | 95.3% | 90.7% |
| 1024 | cycled (sync, 36 layers) | 93.8% | 97.4% | 91.2% |
| 16384 | reference (sync, layer 18) | 97.4% | 99.6% | 95.5% |
| 16384 | baseline (sync, layer 18) | – (components not measured) | – (components not measured) | 95.4% |
| 16384 | no sync | 98.0% | 98.0% | 95.0% |
| 16384 | cycled (sync, 36 layers) | 98.2% | 99.4% | 95.3% |

Summary: largest change vs the reference for attention / MLP / layer / full step: no sync 3.4%, cycled 2.1%; model %Capture change vs the reference (points, per context 1024, 16384): no sync -1.8 / -1.6, cycled +0.3 / -0.2.

## 3. Live decode (teacher-forced, 512-token windows): eager vs SDPA

J/token (ms/token) of the window that starts at or just below L (windows both runs have); replayed full step for comparison.

| Context | Window | Live SDPA | Live eager | Live change | Replay SDPA | Replay eager | Replay / live, SDPA | Replay / live, eager |
|---|---|---|---|---|---|---|---|---|
| 1024 | 1019–1531 | 4.86 (16.3) | 5.44 (18.1) | +12.0% | 5.05 (17.0) | 5.50 (18.4) | 104% | 101% |
| 4096 | 4091–4603 | 5.21 (17.4) | 6.68 (22.4) | +28.2% | 5.63 (18.9) | 6.99 (23.6) | 108% | 105% |
| 8192 | 8187–8699 | 5.56 (18.6) | 8.96 (29.8) | +61.0% | 6.31 (21.3) | 9.44 (31.8) | 113% | 105% |

**Common part of the trace, live (31 windows, tokens 507–16379):** SDPA 89 kJ → eager 141 kJ (+59.4%), 4.9 → 7.9 min (+59.4%). Mean power over these windows: SDPA 300 W, eager 300 W (board limit 300 W), so on this card live energy differences are time differences.

Notes:
- Baseline = `attn_implementation="sdpa"` with all SDPA backends enabled. Forcing flash reproduces it (compare columns), consistent with flash being the kernel PyTorch picks for this decode step; the remaining gap is of the size of the run-to-run differences in P3_expb_pairs_pro5000 table 4 (the baseline attention cell at L = 1024 is ~9% above other measurements of the same trace).
- Eager = transformers' matmul + softmax attention (no SDPA); SDPA math = PyTorch's reference implementation; both compute the full score matrix with separate matmul and softmax kernels, and their extra cost grows with L.
- Efficient / cuDNN failed for every cell, so no energy exists for them: the memory-efficient kernel needs equal query and key/value head counts (Qwen3-8B uses GQA, 32 query / 8 KV heads), and cuDNN attention does not accept query length 1 (a decode step). Error text from measurements.jsonl, reason from the run log.
- No sync: N is set from a synced timing probe, but each trial's counter and clock are read without waiting for the GPU, so work still queued at the end read is not counted. Only lm_head (the one module that is not launch-bound) moves much: −28% in both mJ and µs per call, with std/mean 12–14% instead of ~1.6%. Cycled: call i replays layer i mod 36 with that layer's own inputs and KV cache, so per-layer components are the mean over all layers; embed / final_norm / lm_head / full_step are not per-layer and are measured as in the reference. The norm cells (~2.4 mJ, std/mean 2–6%) move by up to ±10% in both runs, including final_norm, which is not cycled, so that is session-level noise.
- %Capture below 100% is therefore not explained by either fix: the block and model %Capture of the cycled and no-sync runs stay within ~2 points of the reference; the remainder is the step's glue (residual adds, mask/rotary set-up, Python overhead), see analyze_a_decode.py.
- Reference and baseline are different sessions (2026-11-18 vs 2026-11-27); the same-trace repeat differences in P3_expb_pairs_pro5000 table 4 are the noise scale for comparing them.
- Live = one forward per token with logits (no sampling); the eager live run stops at 16384 tokens.

Command: `python analysis/analyze_ablations.py --base results/runs/A_decode_p3base/20261127-062321_A_decode_p3base_gpu0_43ea41d9 --eager results/runs/A_decode_eager/20261127-065623_A_decode_eager_gpu0_e2ac0635 --sdpa results/runs/A_decode_sdpa_math/20261127-072154_A_decode_sdpa_math_gpu0_cba376db results/runs/A_decode_sdpa_flash/20261127-072632_A_decode_sdpa_flash_gpu0_ab0e5c9e results/runs/A_decode_sdpa_efficient/20261127-072547_A_decode_sdpa_efficient_gpu0_ab0b4e59 results/runs/A_decode_sdpa_cudnn/20261127-072959_A_decode_sdpa_cudnn_gpu0_da49c7a4 --logs results/logs/phase3_pro5000_20261127 --nosync results/runs/A_decode_nosync/20261127-070547_A_decode_nosync_gpu0_b4c18b45 --cycled results/runs/A_decode_cycled/20261127-071347_A_decode_cycled_gpu0_131efee8 --ref results/runs/A_decode/20261118-060530_A_decode_gpu0_2973a123 --other-layers results/runs/A_decode_layer0/20261118-084520_A_decode_layer0_gpu0_cffee253 results/runs/A_decode_layer35/20261118-085059_A_decode_layer35_gpu0_53883e81 --live-sdpa results/runs/Live_trace_dyn/20261127-061052_Live_trace_dyn_gpu0_94061297 --live-eager results/runs/Live_trace_I11_eager/20261127-093901_Live_trace_I11_eager_gpu0_481c5bed --out P3_ablations_pro5000`
