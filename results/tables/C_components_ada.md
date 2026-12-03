# Experiment C by component: where the energy saved by cutting thinking comes from (Qwen3-8B, MATH-500)

- Exp C run `20261116-145354_C_gpu1_ba35d077` (complete), 81 traces, GPU NVIDIA RTX 6000 Ada Generation (`…73beecc5`).
- Per-token component curves: Exp A run `20261117-152101_A_decode_gpu1_21ae0d3c` (trace `aime2025/I-11`, layer 18 x 36, contexts 256, 1024, 2048, 4096, 8192, 16384, 32768), same physical GPU: yes.
- Contexts priced: L = 37 … 8957 tokens in the KV cache. Below 256 the 256-token value is used (prompt + first thinking tokens only); no token is beyond the largest measured context (32768).
- Command: `python analysis/expc_components.py results/runs/C/20261116-145354_C_gpu1_ba35d077 --curves results/runs/A_decode/20261117-152101_A_decode_gpu1_21ae0d3c --alt results/runs/A_decode_p3base/20261129-115625_A_decode_p3base_gpu1_43ea41d9 --out C_components_ada`

## 1. Priced energy per query by component (J/query, thinking + answer)

| Budget | Traces | Thinking tok | Answer tok | Accuracy | attention | MLP | norms | LM head + embed | other | Priced total | Measured | Priced ÷ measured: thinking / answer / total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p25 | 81 | 707 | 511 | 97.5% | 2500 | 3873 | 358 | 432 | 322 | 7485 | 7947 | 95% / 93% / 94% |
| p50 | 81 | 1414 | 531 | 100.0% | 4082 | 6194 | 576 | 690 | 506 | 12048 | 12757 | 95% / 93% / 94% |
| p75 | 81 | 2121 | 511 | 100.0% | 5632 | 8388 | 783 | 933 | 681 | 16418 | 17331 | 95% / 94% / 95% |
| full | 81 | 2828 | 552 | 100.0% | 7384 | 10782 | 1009 | 1199 | 860 | 21234 | 22357 | 95% / 94% / 95% |
| t512 | 81 | 512 | 575 | 95.1% | 2210 | 3456 | 318 | 386 | 294 | 6664 | 7090 | 95% / 93% / 94% |
| t1024 | 81 | 1024 | 544 | 96.3% | 3228 | 4987 | 463 | 556 | 401 | 9634 | 10203 | 95% / 93% / 94% |
| t2048 | 81 | 1817 | 545 | 97.5% | 4967 | 7526 | 702 | 838 | 567 | 14599 | 15470 | 95% / 93% / 94% |
| t4096 | 81 | 2461 | 535 | 100.0% | 6413 | 9551 | 893 | 1062 | 772 | 18690 | 19749 | 95% / 94% / 95% |

## 2. Share of the priced energy per component

| Budget | attention | MLP | norms | LM head + embed | other | Attention share, thinking part only | Attention share, answer part only |
|---|---|---|---|---|---|---|---|
| p25 | 33.4% | 51.7% | 4.8% | 5.8% | 4.3% | 33.0% | 34.0% |
| p50 | 33.9% | 51.4% | 4.8% | 5.7% | 4.2% | 33.6% | 34.6% |
| p75 | 34.3% | 51.1% | 4.8% | 5.7% | 4.2% | 34.0% | 35.4% |
| full | 34.8% | 50.8% | 4.8% | 5.6% | 4.1% | 34.5% | 36.2% |
| t512 | 33.2% | 51.9% | 4.8% | 5.8% | 4.4% | 32.5% | 33.7% |
| t1024 | 33.5% | 51.8% | 4.8% | 5.8% | 4.2% | 33.0% | 34.4% |
| t2048 | 34.0% | 51.5% | 4.8% | 5.7% | 3.9% | 33.7% | 35.1% |
| t4096 | 34.3% | 51.1% | 4.8% | 5.7% | 4.1% | 34.1% | 35.3% |

## 3. Energy saved vs full thinking, by component

Saved = priced(full) − priced(budget), mean J/query on the same traces. 'Drop' = saved ÷ that component's own energy at full thinking; compare it with the drop in thinking tokens.

| Budget | Thinking tokens cut | Priced saved (J) | Measured saved (J) | Attention: J, % of saving, drop | MLP: J, % of saving, drop | Rest (norms + head + other): J, % of saving, drop |
|---|---|---|---|---|---|---|
| p25 | 75% | 13749 | 14409 | 4884, 36%, 66% | 6908, 50%, 64% | 1956, 14%, 64% |
| p50 | 50% | 9186 | 9600 | 3303, 36%, 45% | 4588, 50%, 43% | 1295, 14%, 42% |
| p75 | 25% | 4815 | 5026 | 1752, 36%, 24% | 2394, 50%, 22% | 670, 14%, 22% |
| t512 | 82% | 14570 | 15266 | 5174, 36%, 70% | 7326, 50%, 68% | 2070, 14%, 67% |
| t1024 | 64% | 11599 | 12153 | 4157, 36%, 56% | 5795, 50%, 54% | 1648, 14%, 54% |
| t2048 | 36% | 6635 | 6886 | 2417, 36%, 33% | 3256, 49%, 30% | 961, 14%, 31% |
| t4096 | 13% | 2543 | 2608 | 972, 38%, 13% | 1231, 48%, 11% | 341, 13%, 11% |

Attention share of the priced energy at full thinking: 34.8% (thinking part 34.5%). A component whose '% of saving' is above its share at full thinking saves more than proportionally.

### 3b. By natural thinking length (percentage budgets)

| Natural length | Traces | Budget | Attention % at full | Attention % of saving | Attention drop | MLP drop | Thinking tokens cut |
|---|---|---|---|---|---|---|---|
| < 2048 | 36 | p25 | 33.8% | 34% | 64% | 62% | 75% |
| < 2048 | 36 | p50 | 33.8% | 35% | 42% | 41% | 50% |
| < 2048 | 36 | p75 | 33.8% | 35% | 23% | 22% | 25% |
| 2048–4095 | 31 | p25 | 34.4% | 35% | 66% | 64% | 75% |
| 2048–4095 | 31 | p50 | 34.4% | 35% | 44% | 43% | 50% |
| 2048–4095 | 31 | p75 | 34.4% | 35% | 23% | 22% | 25% |
| >= 4096 | 14 | p25 | 35.9% | 37% | 68% | 65% | 75% |
| >= 4096 | 14 | p50 | 35.9% | 37% | 47% | 44% | 50% |
| >= 4096 | 14 | p75 | 35.9% | 38% | 25% | 23% | 25% |

## 4. Thinking part only (the tokens that are removed)

| Budget | Thinking tok | Attention J/query | MLP J/query | Rest J/query | Attention % | Attention per thinking token (J) | MLP per thinking token (J) |
|---|---|---|---|---|---|---|---|
| p25 | 707 | 1425 | 2245 | 653 | 33.0% | 2.02 | 3.18 |
| p50 | 1414 | 2928 | 4499 | 1288 | 33.6% | 2.07 | 3.18 |
| p75 | 2121 | 4487 | 6755 | 1938 | 34.0% | 2.12 | 3.19 |
| full | 2828 | 6106 | 9015 | 2577 | 34.5% | 2.16 | 3.19 |
| t512 | 512 | 1014 | 1624 | 481 | 32.5% | 1.99 | 3.18 |
| t1024 | 1024 | 2069 | 3254 | 946 | 33.0% | 2.02 | 3.18 |
| t2048 | 1817 | 3769 | 5785 | 1631 | 33.7% | 2.07 | 3.18 |
| t4096 | 2461 | 5210 | 7841 | 2230 | 34.1% | 2.12 | 3.19 |

## 5. Sensitivity: alternative Exp A curves

Run `20261129-115625_A_decode_p3base_gpu1_43ea41d9` (session `20261129-115625_server_gpu1`, same GPU: yes; contexts 256, 1024, 4096, 8192, 16384, 32768); input_norm, post_norm, embed, final_norm, lm_head taken from the main curves.

| Budget | Priced total (J) | Priced ÷ measured | Attention % | MLP % | Attention % of saving | MLP % of saving |
|---|---|---|---|---|---|---|
| p25 | 7676 | 97% | 35.2% | 50.8% | 38% | 49% |
| p50 | 12360 | 97% | 35.9% | 50.5% | 38% | 49% |
| p75 | 16853 | 97% | 36.4% | 50.1% | 39% | 49% |
| full | 21808 | 98% | 36.9% | 49.7% | – | – |
| t512 | 6830 | 96% | 34.9% | 51.0% | 38% | 49% |
| t1024 | 9873 | 97% | 35.4% | 50.9% | 38% | 49% |
| t2048 | 14989 | 97% | 36.0% | 50.5% | 39% | 48% |
| t4096 | 19194 | 97% | 36.4% | 50.1% | 41% | 47% |

Notes:
- Priced ÷ measured: the thinking part is a teacher-forced replay (one forward per token, logits for the last position only), the same work as the Exp A full step, so its ratio checks the curves; the measured thinking energy also contains the prompt prefill, and the replay ran ~2% faster than generate(). The answer part is a generate() call, which adds sampling and bookkeeping the Exp A full step does not include.
- Answer tokens after the forced `</think>` are included (section 1–3). Their number changes a little between budgets, so part of each budget's saving (or cost) comes from a different answer length.
- The first answer forward feeds several tokens at once (thinking token b + the forced end text); it is priced as one decode step at its cache length.
- The curves come from one layer (18) of one AIME trace, scaled by the number of layers; 'other' is the full step minus the parts. Exp A attention includes the DynamicCache concatenation (`torch.cat`).
- Raw energy throughout (idle not subtracted), as in compare_on_off.py; Exp A and Exp C were measured in different sessions on the same card.
