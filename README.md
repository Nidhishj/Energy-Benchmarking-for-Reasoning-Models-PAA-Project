# Energy Benchmarking for Reasoning Models: component-level energy of long reasoning traces

**Team 3, *Programming AI Accelerators*:** Aaditya Bhatia · Nidhish Jain · Virat Garg

**Project blog (results and plots):** [Joules per Thought](https://github.com/ViratGarg2/Joules_per_thought) · **Final slides:** [PDF](https://drive.google.com/file/d/1jzry4bcr3srhvUit84Of9Ti691TVEo02/view?usp=sharing) · **Presentation video:** [Google Drive](https://drive.google.com/file/d/1WsoDkpxt9VzLdfynOpnOAg0PkJe0U79D/view?usp=sharing)

## Problem statement

Reasoning LLMs (e.g. Qwen3 with thinking on) write thousands of hidden "thinking" tokens before answering, and earlier studies show this costs several times more energy. Those studies measure only the **whole model**. This project asks:

> **Where does the decoding energy of a reasoning model go, component by component (attention, MLP, norms, LM head), and how does that split change as the reasoning answer grows from 256 to 32,768 tokens?**

At batch size 1 every decode step reads all model weights plus a **KV cache that grows by one token per step**. We therefore expect later tokens to cost more, with the extra landing on attention. Starting from that, we measure:

| Experiment | Question |
|---|---|
| **B: Baselines** | Reproduce CLEAR's component method (BERT); whole-model energy and accuracy with thinking on vs off |
| **A: Components vs context** | Per-token energy of each component at context L = 256 … 32k |
| **B: Correct vs wrong** | Do wrong answers cost more per token at the same context? |
| **C: Cut thinking short** | Force `</think>` at budgets / caps: accuracy vs energy |
| **Live decoding** | Does component replay agree with real token-by-token decoding at long context? |
| **Optimizations and ablations** | In-place KV cache, CUDA graphs, GQA attention; attention kernels, sync, layer choice |
| **Stopping rules** | Can confidence- or energy-aware rules (incl. DEER, Dynasor-CoT) beat a fixed token cap? |
| **Hybrids and decision models** | Nemotron-Nano-9B-v2 (Mamba-2 + attention), Laya (one-pass decision model) |

**Method.** We use CLEAR's replay (Jain et al., [arXiv:2510.02810](https://arxiv.org/abs/2510.02810)) with fixes:

1. Rebuild the real KV cache of a saved answer at context L.
2. Capture each module's exact inputs for token L+1.
3. Replay one module N times between two **GPU-synced** NVML energy-counter reads; energy per call = ΔE / N; repeat T = 10–20 trials.
4. Validate in two ways: the parts must add up to the full step, and replay must match live decoding.

**Models:** Qwen3-8B, Nemotron-Nano-9B-v2, BERT-base, Laya. **GPUs:** RTX PRO 5000 Blackwell, RTX 6000 Ada. **Data:** MATH-500 (fixed 30- and 200-problem subsets), AIME 2024+2025 (60 problems × 2 samples).

## Folder structure

```
.
├── energy/                  # measurement library
│   ├── meter.py             #   GpuMeter: NVML energy counter, synced reads, busy-GPU check, idle power
│   ├── clear.py             #   clear_measure(): CLEAR replay loop (warm-up, N calls between synced reads, T trials)
│   ├── graphs.py            #   graphed(): replay a module as a CUDA graph
│   ├── checkpoint.py        #   E(k) energy reads every 512 generated tokens inside generate()
│   ├── window.py            #   NVML + Zeus over the same window (cross-check)
│   ├── record.py            #   Recorder: run dir, run.json (config, versions, GPU, idle), measurements.jsonl, resume
│   └── fake.py              #   fake meter for dry runs without a GPU
├── llm/
│   ├── qwen.py              # loading Qwen3, chat template with thinking on/off, generation, grading (math-verify)
│   ├── inplace_cache.py     # in-place KV cache (drop-in DynamicCache; no torch.cat copy per token)
│   └── nemotron.py          # Nemotron-Nano-9B-v2 loading and cache fixes (runs in the separate Mamba env)
├── configs/                 # fixed problem subsets + scripts that build them
│   ├── math500_subset.json        (30 problems)   ├── math500_subset200.json (200, 40 per level)
│   └── aime_subset.json           (AIME 2024+2025, 60)
├── b1/                      # Baseline B1: CLEAR on BERT-base (run_b1.py) + capture / glue / idle debugging
├── b2/                      # Baseline B2: whole-model energy
│   ├── run_b2a.py           #   BERT-base on MRPC
│   ├── run_b2b.py           #   Qwen3 thinking on vs off (MATH-500 / AIME), E(k) checkpoints, Zeus cross-check
│   └── run_nemotron_gen.py  #   same for Nemotron-Nano-9B-v2
├── b3/                      # Baseline B3: energy vs number of output tokens (short range)
├── expa/                    # Experiment A/B and live decoding
│   ├── run_decode_components.py   # component replay of one decode step at context L (+ ablation flags)
│   ├── run_live_trace.py          # live teacher-forced decoding, energy every 512 tokens (dynamic / in-place cache)
│   ├── run_nemotron_components.py # same for Nemotron (Mamba-2 / MLP / attention blocks)
│   └── run_nemotron_live.py
├── expc/                    # Experiment C and stopping rules
│   ├── run_expc.py          #   cut thinking at 25/50/75% or fixed budgets inside saved traces (MATH)
│   ├── run_caps.py          #   fixed thinking caps 2k–16k on saved traces (AIME)
│   ├── run_probe_signals.py #   trial answers + confidence every Δ thinking tokens (for stopping rules)
│   └── run_probe_signals_nemotron.py
├── indic_models/            # Laya decision model: run_laya.py, analyze_laya.py
├── analysis/                # every table and figure, computed only from measurements.jsonl
├── scripts/                 # setup and multi-step GPU queues (resumable, stop at a deadline, repro gate)
├── results/
│   ├── runs/<experiment>/<run_id>/   run.json + measurements.jsonl (raw, one row per measurement)
│   ├── sessions/                     one JSON per GPU sitting (idle power, versions, GPU info)
│   ├── tables/                       Markdown/CSV tables written by analysis/
│   ├── figures/                      plots written by analysis/
│   └── logs/
├── models/                  # local Hugging Face weights (git-ignored; see models/README.md)
├── clear_repo/              # the original CLEAR scripts, for comparison
├── papers/                  # reference papers
├── presentation/            # Evaluation 2 slides (LaTeX) and speaker notes
└── *.md                     # plans, findings and notes (baselines.md, explain.md, findings_*.md, stopping_rules_memo.md, jev.md, …)
```

A run directory is named `<timestamp>_<experiment>_gpu<N>_<config hash>`. `run.json` holds the full config, library versions, GPU name, driver, power limit and idle power. `measurements.jsonl` holds the raw energy-counter values (`E_start_mJ`, `E_end_mJ`), times, temperature, clocks and power, so any energy definition can be recomputed later.

## Setup

**Requirements:** an NVIDIA GPU with ≥ 48 GB for the 32k-context runs on Qwen3-8B, and Python 3.11.

```bash
git clone https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project.git
cd Energy-Benchmarking-for-Reasoning-Models-PAA-Project

# Ada / Hopper / Ampere (driver ≥ 550): torch 2.6 + CUDA 12.4
pip install -r requirements.txt

# Blackwell (RTX PRO 5000 etc., driver ≥ 570): torch 2.8 + CUDA 12.8
pip install -r requirements-cu128.txt && pip install -r requirements-common.txt
#   (scripts/slot_setup.sh does this with uv and runs a GPU + NVML check)

# model weights go to models/<org>--<name>/
hf download Qwen/Qwen3-8B --local-dir models/Qwen--Qwen3-8B
hf download google-bert/bert-base-uncased --local-dir models/google-bert--bert-base-uncased   # B1 only
```

**Model-specific environments:**
- **Nemotron-Nano-9B-v2** needs a separate env with `mamba-ssm` (2.3.2) and `causal-conv1d` (1.7.0), same torch and transformers (see `plan_ssm_hybrid.md` and `llm/nemotron.py`). Its runners are called with that env's Python.
- **Laya** needs the `laya` package (0.4.17 was used).

**Measurement rules applied by every runner:**
- **GPU selection:** pick the GPU with `CUDA_VISIBLE_DEVICES`. Runs stop if another process appears on that GPU; `--allow-busy` overrides this.
- **Idle power** is measured before each run (`--idle-s`, default 30 s).
- **Resuming:** an interrupted run continues with `--resume <run dir>`.
- **Deadlines:** `--stop-at HH:MM` stops before a deadline without leaving a half-measured row.

## Re-running the experiments

All commands run from the repo root. `<run>` means a run directory under `results/runs/`. The runs behind the reported results are already in `results/runs/`, so every analysis step can be rerun without a GPU.

### 1. Baselines

```bash
# B1: CLEAR on BERT-base, 5 sequence lengths, T = 20 (needs the BERT weights)
CUDA_VISIBLE_DEVICES=0 python b1/run_b1.py
python b1/analyze_b1.py results/runs/B1/<run>

# B2b: Qwen3-8B thinking on vs off, whole-model energy per answer
python b2/run_b2b.py --subset configs/math500_subset200.json --modes off on --T-on 1 --T-off 1   # MATH-200
python b2/run_b2b.py --subset configs/aime_subset.json --modes off on --T-on 1 --T-off 1 \
    --max-new-off 8192 --max-new-on 32768 --tag aime                                             # AIME (one sample)
python analysis/analyze_b2b.py results/runs/B2b_aime/<run>

# Repro gate: rerun 3 October problems and compare (limit 5%) before trusting a new session
python b2/run_b2b.py --problems test/algebra/858.json test/algebra/246.json test/algebra/733.json \
    --T-on 1 --T-off 1 --idle-s 10 --tag repro
python analysis/compare_repro.py results/runs/B2b_repro/<new> results/runs/B2b_repro/<reference>
```

`scripts/run_aime.sh <trial>` runs the AIME generation and then the thinking caps (step 4) on the same GPU.

### 2. Experiment A: component energy vs context

```bash
SRC=results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0      # saved thinking answers
CUDA_VISIBLE_DEVICES=0 python expa/run_decode_components.py --source $SRC \
    --problem aime2025/I-11 --trial 0 --contexts 256 512 1024 2048 4096 8192 16384 32768
python analysis/analyze_a_decode.py results/runs/A_decode/<run>        # → results/tables/A_decode*.md
```

Ablation flags on the same script:

| Flag | Effect |
|---|---|
| `--cache inplace` | in-place KV cache instead of copying the cache every step |
| `--graph` | replay each component as a CUDA graph |
| `--attn eager` | Hugging Face's eager attention instead of SDPA |
| `--sdpa-backend {flash,efficient,math,cudnn}` | force one attention kernel |
| `--no-sync` | read the energy counter without syncing the GPU first |
| `--cycle-layers` | replay over all 36 layers instead of layer 18 only |
| `--layer N` | measure layer N instead of 18 |

These ablations are analysed with `analysis/analyze_ablations.py`, `analyze_kv_cache.py` and `analyze_graphs.py`.

**Nemotron:**
```bash
CUDA_VISIBLE_DEVICES=0 <mamba-env>/bin/python expa/run_nemotron_components.py --source $SRC \
    --problem aime2025/I-11 --trial 0 --contexts 256 1024 4096 8192 16384 32768 --kv inplace --attn gqa
python analysis/analyze_nemotron.py results/runs/Nemotron_decode/<run>
```

### 3. Live decoding (validating replay)

```bash
python expa/run_live_trace.py --source $SRC --problem aime2025/I-11 --trial 0 --cache dynamic
python expa/run_live_trace.py --source $SRC --problem aime2025/I-11 --trial 0 --cache inplace
python analysis/analyze_kv_cache.py --base <A_decode run> --inplace <A_decode_inplace run> ...   # replay vs live
python expa/run_nemotron_live.py --source $SRC --kv inplace --attn gqa --tag inplace_gqa         # Nemotron
```

### 4. Experiment B (correct vs wrong) and Experiment C (cut thinking short)

```bash
# Exp B: run Exp A on a correct and a wrong answer to the same question, then compare
python expa/run_decode_components.py --source $SRC --problem aime2024/I-8 --trial 0 --contexts 1024 4096 8192 16384 --T 10
python analysis/analyze_expb_pairs.py --base results/runs/A_decode_p3base/<run> --runs <A_decode_B_* runs> ...

# Exp C on MATH: force </think> at 25/50/75% and fixed budgets inside saved traces
python expc/run_expc.py --source results/runs/B2b/<run>
python analysis/analyze_expc.py results/runs/C/<run>
python analysis/expc_components.py results/runs/C/<run> --curves results/runs/A_decode/<run>    # saving by component

# Fixed thinking caps on AIME (live)
python expc/run_caps.py --source $SRC --caps 2048 4096 8192 16384 --tag aime
python analysis/analyze_caps.py --copy <B2b_aime run> <Caps run> --out Caps_aime
```

### 5. Stopping rules

```bash
# record trial answers + confidence every 1,024 thinking tokens (or --every 128), both AIME copies
python expc/run_probe_signals.py --source results/runs/B2b_aime/<copy 1> results/runs/B2b_aime/<copy 2>
# simulate our rules (leave-one-problem-out) and the published rules, offline, no GPU needed
python analysis/stop_rules_probes.py                       # → results/tables/E2_stop_rules.md
python analysis/paper_rules.py --probes results/runs/Probe_signals/<run> --label "Qwen3-8B" --out Paper_rules_aime
python analysis/e1_energy_entropy.py                       # does energy predict correctness?
```

### 6. Decision model (Laya)

```bash
CUDA_VISIBLE_DEVICES=0 python indic_models/run_laya.py --checkpoint english --method ours
CUDA_VISIBLE_DEVICES=0 python indic_models/run_laya.py --checkpoint english --method clear
python indic_models/analyze_laya.py results/runs/Laya_english_ours/<run> results/runs/Laya_english_clear/<run>
```

### Multi-step GPU queues

`scripts/run_eval2_*.sh`, `run_phase3_*.sh`, `run_graphs_ada0.sh` and `run_nemotron_*_ada.sh` run whole sessions in priority order. Each:
- runs the repro gate first;
- skips steps that are already finished and resumes a stopped one;
- stops at a deadline: `scripts/run_phase3_pro5000.sh 11:45`.

`DRY_RUN=1` prints the plan without running anything.

## Where to find the results

| Result | Table (`results/tables/`) |
|---|---|
| Thinking on vs off | `B2b_n200_uncapped.md`, `B2b_aime.md` |
| Component energy vs context | `A_decode_pro5000.md`, `A_decode.md` (Ada), `Nemotron_decode_ada.md` |
| Replay vs live, in-place cache | `P3_kv_cache_pro5000.md`, `Nemotron_live_ada.md` |
| CUDA graphs, optimizations | `Graphs_ada0.md`, `Nemotron_attn_ada.md` |
| Kernel and measurement ablations | `P3_ablations_pro5000.md` |
| Correct vs wrong | `P3_expb_pairs_pro5000.md` |
| Cut thinking short | `C_pro5000.md`, `C_components_*.md`, `Caps_aime.md` |
| Stopping rules | `E2_stop_rules.md`, `Paper_rules_aime.md` |
| Laya | `Laya_english.md` |
| CLEAR on BERT | `B1_*.md` |

## References

- Jain et al., *Dissecting Transformers: A CLEAR Perspective Towards Green AI*, [arXiv:2510.02810](https://arxiv.org/abs/2510.02810)
- Jin, Wei, Brooks, *The Energy Cost of Reasoning*, [arXiv:2505.14733](https://arxiv.org/abs/2505.14733)
- Yang et al., *DEER*, [arXiv:2504.15895](https://arxiv.org/abs/2504.15895) · Fu et al., *Dynasor / Certaindex*, [arXiv:2412.20993](https://arxiv.org/abs/2412.20993)
- Chung et al., *Zeus*, NSDI 2023
