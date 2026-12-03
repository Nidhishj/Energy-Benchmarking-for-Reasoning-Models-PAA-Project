# E2: stopping rules on the probe signals (Qwen3-8B, AIME 2024+2025, 120 thinking traces)

Probes: `20261127-083833_Probe_signals_gpu0_4044c1cd` (1737 probes, one every 1024 thinking tokens). Traces: `B2b_aime` copies 1 and 2 (60 problems × 2 seeds). Hidden states: yes.

## 1. Cost model c(L) = a + b·L (J/token), fitted on live teacher-forced decode windows

| Accounting | a (J/token) | b (J/token²) | c(32k)/c(0) | Windows | RMSE (J/token) |
|---|---|---|---|---|---|
| PRO 5000 | 4.685 | 1.08e-04 | 1.76 | 224 | 0.062 |
| PRO 5000, in-place KV | 4.853 | 3.94e-05 | 1.27 | 224 | 0.029 |
| RTX 6000 Ada | 5.471 | 1.22e-04 | 1.73 | 64 | 0.262 |

## 2. Leave-one-problem-out results, PRO 5000 (DynamicCache) accounting

Selection on the other 59 problems: cheapest setting with accuracy ≥ full thinking on them (full: 68%). Brackets: 95% problem-bootstrap ranges. McNemar vs full thinking: +answers fixed / −answers broken.

| Policy | Accuracy | kJ/answer | Saved vs full | Saved vs 16k cap | Tokens saved | Amplification (J/tokens) | kJ per correct | Stopped early | Probes/trace | vs full |
|---|---|---|---|---|---|---|---|---|---|---|
| full thinking | 68% [57%, 78%] | 96.1 | 0% [0%, 0%] | -40% | 0% | nan | 142 | 0 | 0.0 | +0/−0, p=1.00 |
| cap 16k (fixed) | 66% [55%, 77%] | 68.6 | 29% [22%, 34%] | 0% | 23% | 1.23 | 104 | 48 | 0.4 | +1/−3, p=0.62 |
| cap T (LOPO) | 67% [54%, 78%] | 73.7 | 23% [17%, 28%] | -7% | 19% | 1.25 | 111 | 38 | 0.3 | +2/−3, p=1.00 |
| agree-twice | 27% [17%, 38%] | 15.9 | 83% [80%, 86%] | 77% | 80% | 1.04 | 60 | 118 | 3.1 | +1/−50, p=0.00 |
| R2 g=0 | 67% [56%, 78%] | 95.7 | 0% [-0%, 2%] | -40% | 0% | 1.15 | 144 | 2 | 14.4 | +0/−1, p=1.00 |
| R2 g=1 | 66% [56%, 76%] | 95.0 | 1% [-0%, 3%] | -39% | 1% | 1.11 | 144 | 4 | 14.3 | +0/−2, p=0.50 |
| R2 g=2 | 67% [56%, 77%] | 95.3 | 1% [-0%, 2%] | -39% | 1% | 1.14 | 143 | 5 | 14.3 | +0/−1, p=1.00 |
| R2 g=4 | 67% [56%, 77%] | 92.4 | 4% [2%, 6%] | -35% | 3% | 1.17 | 139 | 21 | 14.2 | +0/−1, p=1.00 |
| R3 g=0 | 42% [30%, 52%] | 38.4 | 60% [50%, 69%] | 44% | 57% | 1.05 | 92 | 76 | 6.3 | +1/−32, p=0.00 |
| R3 g=1 | 42% [30%, 53%] | 38.0 | 60% [50%, 69%] | 45% | 57% | 1.06 | 91 | 76 | 6.2 | +1/−32, p=0.00 |
| R3 g=2 | 41% [29%, 52%] | 39.5 | 59% [49%, 67%] | 42% | 56% | 1.05 | 97 | 76 | 6.4 | +1/−33, p=0.00 |
| R3 g=4 | 42% [31%, 52%] | 35.5 | 63% [55%, 71%] | 48% | 59% | 1.06 | 85 | 81 | 5.9 | +1/−32, p=0.00 |
| R4 g=0 | 67% [57%, 78%] | 79.3 | 18% [10%, 25%] | -16% | 14% | 1.26 | 119 | 24 | 12.4 | +0/−1, p=1.00 |
| R4 g=1 | 67% [56%, 78%] | 79.3 | 18% [10%, 24%] | -16% | 14% | 1.26 | 119 | 24 | 12.4 | +0/−1, p=1.00 |
| R4 g=2 | 67% [56%, 77%] | 79.3 | 18% [11%, 24%] | -16% | 14% | 1.26 | 119 | 24 | 12.4 | +0/−1, p=1.00 |
| R4 g=4 | 67% [56%, 77%] | 79.3 | 18% [10%, 25%] | -16% | 14% | 1.26 | 119 | 24 | 12.4 | +0/−1, p=1.00 |
| R6 g=0 | 66% [55%, 77%] | 78.8 | 18% [11%, 25%] | -15% | 14% | 1.25 | 120 | 25 | 12.4 | +0/−2, p=0.50 |
| R6 g=1 | 66% [55%, 76%] | 78.7 | 18% [11%, 25%] | -15% | 15% | 1.25 | 119 | 26 | 12.4 | +0/−2, p=0.50 |
| R6 g=2 | 66% [56%, 78%] | 78.4 | 18% [11%, 25%] | -14% | 15% | 1.24 | 119 | 28 | 12.4 | +0/−2, p=0.50 |
| R6 g=4 | 66% [53%, 75%] | 78.6 | 18% [11%, 25%] | -15% | 15% | 1.25 | 119 | 27 | 12.4 | +0/−2, p=0.50 |
| probe-LR | 66% [56%, 77%] | 85.9 | 11% [7%, 15%] | -25% | 11% | 0.98 | 131 | 50 | 13.3 | +0/−2, p=0.50 |
| oracle: first correct probe | 72% [61%, 82%] | 72.3 | 25% [18%, 33%] | -5% | 25% | 1.00 | 101 | 83 | 11.6 | +5/−0, p=0.06 |
| oracle: first correct probe, else first probe | 72% [62%, 81%] | 27.6 | 71% [64%, 78%] | 60% | 68% | 1.05 | 39 | 117 | 5.0 | +5/−0, p=0.06 |

Settings chosen across the 60 folds (most common first):

- cap: T=18k ×57, T=17k ×3
- R2 g=0: tau0=0.98 ×59, tau0=0.95 ×1
- R2 g=1: tau0=0.98 ×58, tau0=0.95 ×2
- R2 g=2: tau0=0.98 ×59, tau0=0.97 ×1
- R2 g=4: tau0=0.98 ×59, tau0=0.99 ×1
- R3 g=0: W=6k ×59, W=12k ×1
- R3 g=1: W=8k ×59, W=12k ×1
- R3 g=2: W=12k ×58, W=16k ×1, W=8k ×1
- R3 g=4: W=12k ×59, W=24k ×1
- R4 g=0: Bg=16k ×58, Bg=17k ×1, Bg=15k ×1
- R4 g=1: Bg=16k ×58, Bg=17k ×1, Bg=15k ×1
- R4 g=2: Bg=16k ×58, Bg=17k ×1, Bg=15k ×1
- R4 g=4: Bg=16k ×58, Bg=17k ×1, Bg=15k ×1
- R6 g=0: tau0=0.98,Bg=16k ×57, tau0=0.95,Bg=16k ×2, tau0=0.98,Bg=17k ×1
- R6 g=1: tau0=0.98,Bg=16k ×57, tau0=0.98,Bg=17k ×1, tau0=0.98,Bg=15k ×1, tau0=0.97,Bg=16k ×1
- R6 g=2: tau0=0.98,Bg=16k ×57, tau0=0.97,Bg=16k ×2, tau0=0.98,Bg=17k ×1
- R6 g=4: tau0=0.99,Bg=16k ×57, tau0=0.98,Bg=16k ×2, tau0=0.99,Bg=17k ×1
- probe-LR: tau=0.995 ×59, tau=0.97 ×1

## 3. γ test: does the measured energy shape (γ = 1) beat the token rule (γ = 0)?

Paired over the same 120 traces (LOPO outputs). Δ = γ minus γ = 0; 95% problem-bootstrap ranges.

| Rule | γ | Δ accuracy (pp) | Δ kJ/answer | Δ kJ range |
|---|---|---|---|---|
| R2 | 1 | -0.8 | -0.7 | [-2.0, +0.0] |
| R2 | 2 | +0.0 | -0.5 | [-1.1, +0.0] |
| R2 | 4 | +0.0 | -3.3 | [-5.1, -1.7] |
| R3 | 1 | +0.0 | -0.5 | [-1.7, +0.2] |
| R3 | 2 | -0.8 | +1.0 | [-1.1, +3.8] |
| R3 | 4 | +0.0 | -2.9 | [-5.7, -0.7] |
| R4 | 1 | +0.0 | +0.0 | [+0.0, +0.0] |
| R4 | 2 | +0.0 | +0.0 | [+0.0, +0.0] |
| R4 | 4 | +0.0 | +0.0 | [+0.0, +0.0] |
| R6 | 1 | +0.0 | -0.2 | [-0.5, +0.0] |
| R6 | 2 | +0.0 | -0.5 | [-1.0, +0.0] |
| R6 | 4 | +0.0 | -0.3 | [-0.8, +0.1] |

## 4. The LOPO policies priced on other hardware / cache

Same stopping decisions as section 2 (chosen with PRO 5000 pricing), energy re-priced. 'Measured Ada' reads the thinking energy from each trace's own NVML checkpoints on the Ada GPU it was generated on (probes still priced with the Ada fit).

| Policy | PRO 5000, in-place KV: kJ/answer (saved) | RTX 6000 Ada: kJ/answer (saved) | measured Ada: kJ/answer (saved) |
|---|---|---|---|
| full thinking | 86.6 (0%) | 111.6 (0%) | 128.7 (0%) |
| cap 16k (fixed) | 64.5 (26%) | 79.7 (29%) | 92.6 (28%) |
| cap | 68.8 (21%) | 85.6 (23%) | 99.1 (23%) |
| R2 g=1 | 86.2 (0%) | 110.2 (1%) | 127.2 (1%) |
| R4 g=0 | 73.3 (15%) | 92.1 (17%) | 106.5 (17%) |
| R4 g=1 | 74.5 (14%) | 92.3 (17%) | 106.6 (17%) |
| R6 g=0 | 72.8 (16%) | 91.6 (18%) | 105.9 (18%) |
| R6 g=1 | 74.1 (14%) | 91.5 (18%) | 105.9 (18%) |
| oracle+giveup | 26.6 (69%) | 32.2 (71%) | 37.1 (71%) |

## 5. R1: a joule budget per answer is a token cap, and it differs per GPU

Thinking tokens T reached by a thinking budget B (prompt 300 tokens). The accuracy-optimal cap is a property of the traces (tokens), not of the GPU, so a budget calibrated in tokens transfers between GPUs unchanged, while the same joule budget lands on different caps.

| Budget B (kJ) | T on PRO 5000 | T on PRO 5000, in-place KV | T on RTX 6000 Ada |
|---|---|---|---|
| 25 | 5.0k | 5.0k | 4.3k |
| 50 | 9.6k | 9.9k | 8.3k |
| 75 | 13.7k | 14.6k | 12.0k |
| 100 | 17.6k | 19.1k | 15.5k |
| 150 | 24.8k | 27.7k | 21.9k |
| 200 | 31.2k | 35.9k | 27.8k |

Notes:
- A stop at probe k emits the probe's ≤24-token greedy answer; a trace a rule never stops keeps its original answer, including its written solution, priced with c(L). Caps probe only once, at the cap.
- The probes are spaced 1,024 tokens apart, so R5 (probe only while probes cost ≤ 2% of thinking) never binds: a probe costs (1 + m)·c(L) with m ≈ 3–5, about 0.5% of the 1,024 tokens before it.
- R1 and R4's trigger are thresholds on position, so γ only relabels them (a monotone map of L). R4's grid is every 1k tokens, converted to γ cost units at a 300-token prompt, so all γ see the same positions; residual R4 differences come from prompt lengths. γ acts through R2's threshold shape, R3's window and R6's combination.
- 'oracle: first correct probe, else first probe' also gives up at the first probe on traces whose probes are never right and whose final answer is wrong: the ceiling for any rule on this probe grid.
- EAT (entropy right after `</think>`) is 0 for Qwen3 here and is not used (memo §2).
- Prompt prefill is the same for every policy and is left out; thinking off is not a policy here.
- Command: `python analysis/stop_rules_probes.py`
