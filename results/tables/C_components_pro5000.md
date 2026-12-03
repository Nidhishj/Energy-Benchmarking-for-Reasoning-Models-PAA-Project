# Experiment C by component: where the energy saved by cutting thinking comes from (Qwen3-8B, MATH-500)

- Exp C run `20261118-093151_C_gpu0_98bf22f5` (complete), 54 traces, GPU NVIDIA RTX PRO 5000 Blackwell (`…327428f0`).
- Per-token component curves: Exp A run `20261118-060530_A_decode_gpu0_2973a123` (trace `aime2025/I-11`, layer 18 x 36, contexts 256, 512, 1024, 2048, 4096, 8192, 16384, 32768), same physical GPU: yes.
- Contexts priced: L = 37 … 7832 tokens in the KV cache. Below 256 the 256-token value is used (prompt + first thinking tokens only); no token is beyond the largest measured context (32768).
- Command: `python analysis/expc_components.py results/runs/C/20261118-093151_C_gpu0_98bf22f5 --curves results/runs/A_decode/20261118-060530_A_decode_gpu0_2973a123 --alt results/runs/A_decode_p3base/20261127-062321_A_decode_p3base_gpu0_43ea41d9 --out C_components_pro5000`

## 1. Priced energy per query by component (J/query, thinking + answer)

| Budget | Traces | Thinking tok | Answer tok | Accuracy | attention | MLP | norms | LM head + embed | other | Priced total | Measured | Priced ÷ measured: thinking / answer / total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p25 | 54 | 701 | 507 | 98.1% | 1593 | 3394 | 215 | 376 | 466 | 6043 | 6056 | 100% / 99% / 100% |
| p50 | 54 | 1402 | 522 | 100.0% | 2653 | 5413 | 343 | 599 | 786 | 9793 | 9698 | 101% / 101% / 101% |
| p75 | 54 | 2103 | 516 | 100.0% | 3762 | 7370 | 464 | 814 | 1126 | 13536 | 13284 | 102% / 102% / 102% |
| full | 54 | 2804 | 541 | 100.0% | 5014 | 9416 | 590 | 1040 | 1509 | 17570 | 17088 | 103% / 103% / 103% |
| t512 | 54 | 512 | 550 | 96.3% | 1379 | 2982 | 189 | 330 | 401 | 5281 | 5315 | 100% / 99% / 99% |
| t1024 | 54 | 1024 | 522 | 98.1% | 2051 | 4347 | 276 | 481 | 595 | 7749 | 7736 | 101% / 100% / 100% |
| t2048 | 54 | 1833 | 527 | 100.0% | 3262 | 6639 | 422 | 734 | 970 | 12028 | 11900 | 101% / 101% / 101% |
| t4096 | 54 | 2543 | 534 | 100.0% | 4469 | 8659 | 544 | 957 | 1347 | 15976 | 15637 | 102% / 102% / 102% |

## 2. Share of the priced energy per component

| Budget | attention | MLP | norms | LM head + embed | other | Attention share, thinking part only | Attention share, answer part only |
|---|---|---|---|---|---|---|---|
| p25 | 26.4% | 56.2% | 3.6% | 6.2% | 7.7% | 25.8% | 27.0% |
| p50 | 27.1% | 55.3% | 3.5% | 6.1% | 8.0% | 26.6% | 28.3% |
| p75 | 27.8% | 54.4% | 3.4% | 6.0% | 8.3% | 27.4% | 29.4% |
| full | 28.5% | 53.6% | 3.4% | 5.9% | 8.6% | 28.1% | 30.6% |
| t512 | 26.1% | 56.5% | 3.6% | 6.3% | 7.6% | 25.4% | 26.7% |
| t1024 | 26.5% | 56.1% | 3.6% | 6.2% | 7.7% | 26.0% | 27.4% |
| t2048 | 27.1% | 55.2% | 3.5% | 6.1% | 8.1% | 26.7% | 28.6% |
| t4096 | 28.0% | 54.2% | 3.4% | 6.0% | 8.4% | 27.5% | 30.0% |

## 3. Energy saved vs full thinking, by component

Saved = priced(full) − priced(budget), mean J/query on the same traces. 'Drop' = saved ÷ that component's own energy at full thinking; compare it with the drop in thinking tokens.

| Budget | Thinking tokens cut | Priced saved (J) | Measured saved (J) | Attention: J, % of saving, drop | MLP: J, % of saving, drop | Rest (norms + head + other): J, % of saving, drop |
|---|---|---|---|---|---|---|
| p25 | 75% | 11527 | 11032 | 3422, 30%, 68% | 6022, 52%, 64% | 2083, 18%, 66% |
| p50 | 50% | 7777 | 7389 | 2361, 30%, 47% | 4003, 51%, 43% | 1413, 18%, 45% |
| p75 | 25% | 4034 | 3804 | 1253, 31%, 25% | 2046, 51%, 22% | 735, 18%, 23% |
| t512 | 82% | 12289 | 11773 | 3635, 30%, 72% | 6434, 52%, 68% | 2219, 18%, 71% |
| t1024 | 63% | 9821 | 9352 | 2964, 30%, 59% | 5069, 52%, 54% | 1787, 18%, 57% |
| t2048 | 35% | 5542 | 5188 | 1752, 32%, 35% | 2777, 50%, 29% | 1013, 18%, 32% |
| t4096 | 9% | 1594 | 1450 | 546, 34%, 11% | 757, 47%, 8% | 292, 18%, 9% |

Attention share of the priced energy at full thinking: 28.5% (thinking part 28.1%). A component whose '% of saving' is above its share at full thinking saves more than proportionally.

### 3b. By natural thinking length (percentage budgets)

| Natural length | Traces | Budget | Attention % at full | Attention % of saving | Attention drop | MLP drop | Thinking tokens cut |
|---|---|---|---|---|---|---|---|
| < 2048 | 21 | p25 | 26.7% | 27% | 64% | 62% | 75% |
| < 2048 | 21 | p50 | 26.7% | 28% | 44% | 41% | 50% |
| < 2048 | 21 | p75 | 26.7% | 28% | 22% | 21% | 25% |
| 2048–4095 | 25 | p25 | 28.1% | 29% | 67% | 63% | 75% |
| 2048–4095 | 25 | p50 | 28.1% | 30% | 46% | 42% | 50% |
| 2048–4095 | 25 | p75 | 28.1% | 30% | 24% | 21% | 25% |
| >= 4096 | 8 | p25 | 30.6% | 32% | 73% | 67% | 75% |
| >= 4096 | 8 | p50 | 30.6% | 33% | 50% | 44% | 50% |
| >= 4096 | 8 | p75 | 30.6% | 34% | 28% | 23% | 25% |

## 4. Thinking part only (the tokens that are removed)

| Budget | Thinking tok | Attention J/query | MLP J/query | Rest J/query | Attention % | Attention per thinking token (J) | MLP per thinking token (J) |
|---|---|---|---|---|---|---|---|
| p25 | 701 | 896 | 1966 | 605 | 25.8% | 1.28 | 2.81 |
| p50 | 1402 | 1880 | 3941 | 1238 | 26.6% | 1.34 | 2.81 |
| p75 | 2103 | 2948 | 5916 | 1905 | 27.4% | 1.40 | 2.81 |
| full | 2804 | 4104 | 7891 | 2598 | 28.1% | 1.46 | 2.82 |
| t512 | 512 | 639 | 1433 | 440 | 25.4% | 1.25 | 2.80 |
| t1024 | 1024 | 1319 | 2875 | 882 | 26.0% | 1.29 | 2.81 |
| t2048 | 1833 | 2466 | 5156 | 1621 | 26.7% | 1.35 | 2.81 |
| t4096 | 2543 | 3598 | 7156 | 2321 | 27.5% | 1.42 | 2.81 |

## 5. Sensitivity: alternative Exp A curves

Run `20261127-062321_A_decode_p3base_gpu0_43ea41d9` (session `20261127-062321_server_gpu0`, same GPU: yes; contexts 256, 1024, 4096, 8192, 16384, 32768); input_norm, post_norm, embed, final_norm, lm_head taken from the main curves.

| Budget | Priced total (J) | Priced ÷ measured | Attention % | MLP % | Attention % of saving | MLP % of saving |
|---|---|---|---|---|---|---|
| p25 | 6034 | 100% | 27.2% | 56.6% | 32% | 53% |
| p50 | 9784 | 101% | 28.4% | 55.7% | 33% | 52% |
| p75 | 13531 | 102% | 29.3% | 54.8% | 33% | 51% |
| full | 17569 | 103% | 30.3% | 53.9% | – | – |
| t512 | 5272 | 99% | 26.7% | 56.9% | 32% | 53% |
| t1024 | 7741 | 100% | 27.5% | 56.5% | 32% | 52% |
| t2048 | 12015 | 101% | 28.6% | 55.6% | 34% | 50% |
| t4096 | 15972 | 102% | 29.6% | 54.6% | 37% | 48% |

Notes:
- Priced ÷ measured: the thinking part is a teacher-forced replay (one forward per token, logits for the last position only), the same work as the Exp A full step, so its ratio checks the curves; the measured thinking energy also contains the prompt prefill, and the replay ran ~2% faster than generate(). The answer part is a generate() call, which adds sampling and bookkeeping the Exp A full step does not include.
- Answer tokens after the forced `</think>` are included (section 1–3). Their number changes a little between budgets, so part of each budget's saving (or cost) comes from a different answer length.
- The first answer forward feeds several tokens at once (thinking token b + the forced end text); it is priced as one decode step at its cache length.
- The curves come from one layer (18) of one AIME trace, scaled by the number of layers; 'other' is the full step minus the parts. Exp A attention includes the DynamicCache concatenation (`torch.cat`).
- Raw energy throughout (idle not subtracted), as in compare_on_off.py; Exp A and Exp C were measured in different sessions on the same card.
