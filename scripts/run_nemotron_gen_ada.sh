#!/usr/bin/env bash
# S0 (plan_ssm_hybrid.md): Nemotron-Nano-9B-v2 answers AIME 2025 I-1..I-15, thinking off (8k limit) then on (32k),
# trial 0 (same seeds scheme as Qwen3), on ONE RTX 6000 Ada: GPU 1, the GPU of the Qwen3 AIME copy with trial 0
# (results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0), so the energy per answer compares directly.
#   0. repro gate vs the 27 Oct GPU 1 run (Qwen3, 3 MATH problems, limit 5%; energy env)
#   1. Nemotron_gen_aime: fixed attention (in-place KV, GQA, CPU positions), E(k) every 512 tokens (mamba env)
# The WHOLE queue stops at the first failed step, including exit 3 (another process on the GPU). Rerun the same
# command to continue: finished steps are skipped, a stopped one resumes.
#
# Usage, from the repo root:
#   CUDA_VISIBLE_DEVICES=1 setsid nohup scripts/run_nemotron_gen_ada.sh 09:00 > results/logs/mamba/nemotron_gen_ada.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
STOP=${1:?usage: scripts/run_nemotron_gen_ada.sh HH:MM}
[[ ${CUDA_VISIBLE_DEVICES:-} == 1 ]] || { echo "this queue compares against GPU 1 runs: use CUDA_VISIBLE_DEVICES=1"; exit 2; }
PYQ=/scratch/nidhish/envs/energy/bin/python
PYM=/scratch/nidhish/envs/mamba/bin/python
PY=$PYQ
GPU_MATCH="RTX 6000 Ada"
export TMPDIR=/scratch/nidhish/tmp HF_HOME=/scratch/nidhish/hf_cache TRITON_CACHE_DIR=/scratch/nidhish/tmp/triton
mkdir -p "$TMPDIR"
LOGDIR=results/logs/mamba/nemotron_gen_ada_$(date +%Y%m%d)
mkdir -p "$LOGDIR"
source scripts/eval2_lib.sh
SINCE=$(date +%Y%m%d)
REF_REPRO=results/runs/B2b_repro/20261027-175550_B2b_repro_gpu1_a5135e7f
PROBS="aime2025/I-1 aime2025/I-2 aime2025/I-3 aime2025/I-4 aime2025/I-5 aime2025/I-6 aime2025/I-7 aime2025/I-8 aime2025/I-9 aime2025/I-10 aime2025/I-11 aime2025/I-12 aime2025/I-13 aime2025/I-14 aime2025/I-15"

if [[ ${DRY_RUN:-0} == 1 ]]; then
    run_step() { echo "[plan] $1 (~$2 min): ${*:3}"; }
fi

step() {
    run_step "$@"
    if (( ${#FAILED[@]} > 0 )); then
        echo "Step $1 failed or the GPU was taken: stopping the whole queue."
        summary
        exit 1
    fi
}

echo "Nemotron S0 on GPU $CUDA_VISIBLE_DEVICES until $STOP ($(minutes_left) min); logs in $LOGDIR"
step B2b_repro_g1 10 $PYQ -u b2/run_b2b.py --problems test/algebra/858.json test/algebra/246.json test/algebra/733.json --T-on 1 --T-off 1 --idle-s 10 --tag repro_g1
if [[ ${DRY_RUN:-0} != 1 ]]; then
    NEW_REPRO=$(complete_run B2b_repro_g1)
    [[ $NEW_REPRO == *_gpu1_* ]] || { echo "Repro run on GPU 1 did not complete ($NEW_REPRO); stopping."; summary; exit 1; }
    if ! $PYQ analysis/compare_repro.py "$NEW_REPRO" "$REF_REPRO" | tee "$LOGDIR/repro_check.md"; then
        echo "Repro gate FAILED: check clocks, power limit and driver before going on."
        summary
        exit 1
    fi
fi
step Nemotron_gen_aime 240 $PYM -u b2/run_nemotron_gen.py --subset configs/aime_subset.json --problems $PROBS --modes off on --T-on 1 --T-off 1 --max-new-on 32768 --max-new-off 8192 --tag aime --stop-at "$STOP"
summary
