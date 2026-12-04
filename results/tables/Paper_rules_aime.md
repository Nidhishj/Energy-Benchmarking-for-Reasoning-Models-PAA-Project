# DEER and Dynasor-CoT with the papers' settings, on recorded probes (AIME, thinking on)

Measured energy of each trace on the GPU it was generated on; probes priced at the trace's own J/token. Settings are the papers' defaults, not tuned, so there is no train/test split.

Probes `20261127-083833_Probe_signals_gpu0_4044c1cd` (every 1024 thinking tokens), source `20261117-000045_B2b_aime_gpu1_725358c0`, problems `-*`

## Qwen3-8B, 60 problems, GPU 1 copy, probes every 1,024: 60 thinking traces (5 ran to the token cap), 849 probes

| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct | Stopped early | Capped traces stopped | Probes / trace |
|---|---|---|---|---|---|---|---|---|---|
| full thinking | 45/60 | 75% | 117.0 | +0% | -35% | 155.9 | 0 | 0/5 | 0.0 |
| cap 16k | 42/60 | 70% | 86.7 | +26% | +0% | 123.8 | 24 | 5/5 | 0.4 |
| DEER λ=0.95 (paper) | 44/60 | 73% | 112.8 | +4% | -30% | 153.9 | 11 | 0/5 | 13.7 |
| DEER λ=0.90 | 42/60 | 70% | 98.8 | +15% | -14% | 141.2 | 34 | 1/5 | 12.5 |
| Dynasor N=2 | 16/60 | 27% | 20.3 | +83% | +77% | 76.0 | 59 | 5/5 | 2.9 |
| Dynasor N=3 (paper-style) | 25/60 | 42% | 39.6 | +66% | +54% | 95.0 | 54 | 5/5 | 5.5 |
| oracle: first correct probe | 47/60 | 78% | 88.1 | +25% | -2% | 112.5 | 45 | 1/5 | 11.3 |

Probes `20261204-153727_Probe_signals_fine128_gpu0_e9206c7b` (every 128 thinking tokens), source `20261117-000045_B2b_aime_gpu1_725358c0`, problems `-*`

## Qwen3-8B, 60 problems, GPU 1 copy, probes every 128: 60 thinking traces (5 ran to the token cap), 7042 probes

| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct | Stopped early | Capped traces stopped | Probes / trace |
|---|---|---|---|---|---|---|---|---|---|
| full thinking | 45/60 | 75% | 117.0 | +0% | -35% | 155.9 | 0 | 0/5 | 0.0 |
| cap 16k | 42/60 | 70% | 86.7 | +26% | +0% | 123.8 | 24 | 5/5 | 0.4 |
| DEER λ=0.95 (paper) | 42/60 | 70% | 111.1 | +5% | -28% | 158.7 | 28 | 1/5 | 103.4 |
| DEER λ=0.90 | 30/60 | 50% | 81.4 | +30% | +6% | 162.8 | 51 | 2/5 | 78.1 |
| Dynasor N=2 | 0/60 | 0% | 2.5 | +98% | +97% | nan | 60 | 5/5 | 2.7 |
| Dynasor N=3 (paper-style) | 4/60 | 7% | 5.2 | +96% | +94% | 77.4 | 60 | 5/5 | 5.5 |
| oracle: first correct probe | 47/60 | 78% | 92.6 | +21% | -7% | 118.2 | 47 | 1/5 | 88.1 |

Probes `20261127-083833_Probe_signals_gpu0_4044c1cd` (every 1024 thinking tokens), source `20261117-000045_B2b_aime_gpu0_4d9566a3`, problems `-*`

## Qwen3-8B, 60 problems, GPU 0 copy, probes every 1,024: 60 thinking traces (9 ran to the token cap), 888 probes

| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct | Stopped early | Capped traces stopped | Probes / trace |
|---|---|---|---|---|---|---|---|---|---|
| full thinking | 36/60 | 60% | 140.5 | +0% | -43% | 234.2 | 0 | 0/9 | 0.0 |
| cap 16k | 37/60 | 62% | 98.6 | +30% | +0% | 159.8 | 24 | 9/9 | 0.4 |
| DEER λ=0.95 (paper) | 36/60 | 60% | 140.6 | -0% | -43% | 234.3 | 2 | 0/9 | 14.6 |
| DEER λ=0.90 | 31/60 | 52% | 124.0 | +12% | -26% | 239.9 | 28 | 0/9 | 13.4 |
| Dynasor N=2 | 16/60 | 27% | 24.9 | +82% | +75% | 93.4 | 59 | 9/9 | 3.3 |
| Dynasor N=3 (paper-style) | 24/60 | 40% | 41.0 | +71% | +58% | 102.4 | 53 | 9/9 | 5.2 |
| oracle: first correct probe | 39/60 | 65% | 107.8 | +23% | -9% | 165.9 | 38 | 1/9 | 11.8 |

Probes `20261127-083833_Probe_signals_gpu0_4044c1cd` (every 1024 thinking tokens), source `20261117-000045_B2b_aime_gpu1_725358c0`, problems `aime2025/I-*`

## Qwen3-8B, AIME 2025 I-1..15 (GPU 1), every 1,024: 15 thinking traces (3 ran to the token cap), 262 probes

| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct | Stopped early | Capped traces stopped | Probes / trace |
|---|---|---|---|---|---|---|---|---|---|
| full thinking | 10/15 | 67% | 142.3 | +0% | -49% | 213.4 | 0 | 0/3 | 0.0 |
| cap 16k | 9/15 | 60% | 95.7 | +33% | +0% | 159.4 | 9 | 3/3 | 0.6 |
| DEER λ=0.95 (paper) | 10/15 | 67% | 135.8 | +5% | -42% | 203.8 | 3 | 0/3 | 16.7 |
| DEER λ=0.90 | 10/15 | 67% | 116.2 | +18% | -21% | 174.3 | 9 | 1/3 | 14.8 |
| Dynasor N=2 | 4/15 | 27% | 20.4 | +86% | +79% | 76.4 | 15 | 3/3 | 2.9 |
| Dynasor N=3 (paper-style) | 5/15 | 33% | 51.1 | +64% | +47% | 153.2 | 15 | 3/3 | 7.2 |
| oracle: first correct probe | 11/15 | 73% | 113.2 | +20% | -18% | 154.3 | 11 | 1/3 | 14.5 |

Probes `20261204-153727_Probe_signals_fine128_gpu0_e9206c7b` (every 128 thinking tokens), source `20261117-000045_B2b_aime_gpu1_725358c0`, problems `aime2025/I-*`

## Qwen3-8B, AIME 2025 I-1..15 (GPU 1), every 128: 15 thinking traces (3 ran to the token cap), 2155 probes

| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct | Stopped early | Capped traces stopped | Probes / trace |
|---|---|---|---|---|---|---|---|---|---|
| full thinking | 10/15 | 67% | 142.3 | +0% | -49% | 213.4 | 0 | 0/3 | 0.0 |
| cap 16k | 9/15 | 60% | 95.7 | +33% | +0% | 159.4 | 9 | 3/3 | 0.6 |
| DEER λ=0.95 (paper) | 10/15 | 67% | 134.0 | +6% | -40% | 201.0 | 8 | 1/3 | 125.5 |
| DEER λ=0.90 | 7/15 | 47% | 117.1 | +18% | -22% | 250.9 | 11 | 1/3 | 111.0 |
| Dynasor N=2 | 0/15 | 0% | 2.6 | +98% | +97% | nan | 15 | 3/3 | 2.8 |
| Dynasor N=3 (paper-style) | 2/15 | 13% | 5.9 | +96% | +94% | 44.3 | 15 | 3/3 | 6.3 |
| oracle: first correct probe | 11/15 | 73% | 119.4 | +16% | -25% | 162.8 | 11 | 1/3 | 112.5 |

Probes `20261204-130706_Probe_signals_nemotron_gpu1_79780bc7` (every 1024 thinking tokens), source `-`, problems `-*`

## Nemotron-Nano-9B-v2, AIME 2025 I-1..15 (GPU 1), every 1,024: 15 thinking traces (6 ran to the token cap), 289 probes

| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct | Stopped early | Capped traces stopped | Probes / trace |
|---|---|---|---|---|---|---|---|---|---|
| full thinking | 7/15 | 47% | 138.2 | +0% | -60% | 296.1 | 0 | 0/6 | 0.0 |
| cap 16k | 7/15 | 47% | 86.4 | +37% | +0% | 185.1 | 8 | 6/6 | 0.5 |
| DEER λ=0.95 (paper) | 6/15 | 40% | 131.4 | +5% | -52% | 328.6 | 4 | 0/6 | 18.3 |
| DEER λ=0.90 | 6/15 | 40% | 93.4 | +32% | -8% | 233.6 | 12 | 4/6 | 13.3 |
| Dynasor N=2 | 5/15 | 33% | 26.5 | +81% | +69% | 79.5 | 14 | 6/6 | 3.7 |
| Dynasor N=3 (paper-style) | 5/15 | 33% | 35.4 | +74% | +59% | 106.3 | 12 | 6/6 | 4.9 |
| oracle: first correct probe | 7/15 | 47% | 122.2 | +12% | -41% | 261.9 | 7 | 0/6 | 17.1 |

Probes `20261204-153728_Probe_signals_nemotron_fine256_gpu1_fa5e8224` (every 256 thinking tokens), source `-`, problems `-*`

## Nemotron-Nano-9B-v2, AIME 2025 I-1..15 (GPU 1), every 256: 15 thinking traces (6 ran to the token cap), 1184 probes

| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct | Stopped early | Capped traces stopped | Probes / trace |
|---|---|---|---|---|---|---|---|---|---|
| full thinking | 7/15 | 47% | 138.2 | +0% | -60% | 296.1 | 0 | 0/6 | 0.0 |
| cap 16k | 7/15 | 47% | 86.4 | +37% | +0% | 185.1 | 8 | 6/6 | 0.5 |
| DEER λ=0.95 (paper) | 6/15 | 40% | 125.5 | +9% | -45% | 313.7 | 7 | 2/6 | 67.9 |
| DEER λ=0.90 | 6/15 | 40% | 95.1 | +31% | -10% | 237.9 | 12 | 4/6 | 52.0 |
| Dynasor N=2 | 0/15 | 0% | 4.9 | +96% | +94% | nan | 15 | 6/6 | 2.7 |
| Dynasor N=3 (paper-style) | 2/15 | 13% | 9.5 | +93% | +89% | 71.3 | 15 | 6/6 | 5.3 |
| oracle: first correct probe | 7/15 | 47% | 127.8 | +7% | -48% | 274.0 | 7 | 0/6 | 69.4 |

Notes:
- Probe spacing is given per table (1,024, 256 or 128 thinking tokens). DEER checks at every "Wait" and Dynasor every 32-128 tokens, so on a coarse grid both can only stop later than in the papers.
- DEER confidence = geometric mean of the forced answer tokens' top-1 probabilities (DEER Eq. 4).
- Dynasor: a probe answer that is unparsed, unclosed or contains "wait"/"hmm" counts as no answer.
- 'Capped traces stopped': traces that originally ran to the token cap and the rule stopped early.
- Joules compare only within one table (one GPU and one model's code).
