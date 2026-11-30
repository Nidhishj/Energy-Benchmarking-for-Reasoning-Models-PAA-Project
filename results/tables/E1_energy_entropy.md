# E1 (first version, CPU only): does live thinking energy carry information about correctness?

Live energy: E(k) every 512 tokens in the AIME thinking-on runs (`B2b_aime`, Ada). Content signals: `20261127-083833_Probe_signals_gpu0_4044c1cd` (forced answer every 1,024 thinking tokens). Each GPU analysed on its own.

Residual r = J/token of a 512-token thinking interval ÷ c(L) − 1, with c(L) the median of the other problems' intervals on the same GPU at the same context (512-token bins).

## 1. How much does energy vary at equal context?

| GPU | Traces | Intervals | Residual std | Middle 90% of residuals | Residual vs ms/token (Pearson) |
|---|---|---|---|---|---|
| copy 1, Ada GPU 1 | 60 | 1681 | 0.9% | -1.5% … +1.5% | 0.54 |
| copy 2, Ada GPU 0 | 60 | 1756 | 0.8% | -1.4% … +1.1% | 0.36 |

## 2. Energy residual vs content signals (per probe, 1,024 tokens before it)

Pooled = all probes; within trace = both variables minus the trace's own mean (removes per-trace offsets such as temperature or clocks).

| GPU | Probes | Signal | Pearson (pooled) | Spearman (pooled) | Pearson (within trace) |
|---|---|---|---|---|---|
| copy 1, Ada GPU 1 | 789 | H_first | -0.129 (p=0.00029) | -0.124 (p=0.00046) | -0.059 (p=0.099) |
| copy 1, Ada GPU 1 | 789 | p_first | +0.175 (p=7.5e-07) | +0.164 (p=3.7e-06) | +0.076 (p=0.033) |
| copy 1, Ada GPU 1 | 789 | deer | +0.039 (p=0.28) | +0.028 (p=0.43) | +0.027 (p=0.45) |
| copy 2, Ada GPU 0 | 828 | H_first | -0.172 (p=6.6e-07) | -0.172 (p=6.7e-07) | -0.067 (p=0.055) |
| copy 2, Ada GPU 0 | 828 | p_first | +0.224 (p=7.8e-11) | +0.211 (p=8.3e-10) | +0.094 (p=0.0068) |
| copy 2, Ada GPU 0 | 828 | deer | +0.115 (p=0.00093) | +0.120 (p=0.00054) | +0.023 (p=0.51) |

## 3. Predicting correctness: AUC [95% bootstrap by problem]

Scores are oriented so that higher = more likely correct (−residual, −H_first, p_first, DEER). 0.5 = no information.

| GPU | Label | Probes (positive) | −Energy residual | −H_first | p_first | DEER | −Context L |
|---|---|---|---|---|---|---|---|
| copy 1, Ada GPU 1 | final answer right | 789 (428) | 0.48 [0.37, 0.59] | 0.71 [0.60, 0.81] | 0.69 [0.58, 0.80] | 0.74 [0.62, 0.83] | 0.75 [0.70, 0.80] |
| copy 1, Ada GPU 1 | right if stopped here | 789 (191) | 0.44 [0.35, 0.52] | 0.97 [0.95, 0.99] | 0.97 [0.95, 0.99] | 0.94 [0.90, 0.96] | 0.56 [0.45, 0.65] |
| copy 2, Ada GPU 0 | final answer right | 828 (286) | 0.49 [0.38, 0.60] | 0.77 [0.68, 0.85] | 0.76 [0.67, 0.84] | 0.77 [0.68, 0.85] | 0.78 [0.74, 0.82] |
| copy 2, Ada GPU 0 | right if stopped here | 828 (196) | 0.44 [0.35, 0.54] | 0.96 [0.93, 0.98] | 0.95 [0.92, 0.98] | 0.89 [0.81, 0.95] | 0.57 [0.46, 0.67] |

Trace level (one row per answer: mean residual over all its thinking intervals):

| GPU | Traces (correct) | −Mean energy residual | −Thinking length |
|---|---|---|---|
| copy 1, Ada GPU 1 | 60 (45) | 0.41 [0.26, 0.56] | 0.93 [0.83, 0.99] |
| copy 2, Ada GPU 0 | 60 (36) | 0.42 [0.28, 0.57] | 0.93 [0.83, 0.99] |

Notes:
- −Context L is a reference: it carries the length effect (wrong answers are longer), which the energy residual removes by construction. The question is whether energy says anything *beyond* L.
- Probes whose two preceding intervals are not both thinking (near the end of thinking) are dropped; 120 of 1737 probes have no matching energy block.
- Unparseable forced answers count as wrong (0 of 1737).
- Limitation: content signals come from one forced answer per 1,024 tokens, not per-token entropy averaged over the interval (the full E1 needs a teacher-forced GPU pass).
