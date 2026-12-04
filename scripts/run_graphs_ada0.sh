#!/usr/bin/env bash
# CUDA-graph ablation on ONE RTX 6000 Ada: GPU 0 only. Every comparison is within this queue (never against GPU 1 runs).
#   0. repro gate vs the 28 Oct GPU 0 run (Qwen3, 3 MATH problems, limit 5%). GATE_FAIL_OK=1: record a failure and go on
#   Qwen3-8B, Exp A on I-11, contexts 256..32k, all components, T = 10:
#     1. DynamicCache            2. DynamicCache + CUDA graph
#     3. in-place cache          4. in-place cache + CUDA graph
#   Nemotron-Nano-9B-v2 (in-place KV + GQA attention, unused causal mask skipped in all three), same text:
#     5. positions on the GPU (as generate() passes them: a host sync in every Mamba layer)
#     6. positions on the CPU (no syncs)
#     7. positions on the CPU + CUDA graph
# A graph replays the same kernels with one launch per call: graph vs no graph = the CPU launch overhead.
# All graph replays were checked first to give the same logits as the normal step (results/logs/graph_check_qwen_
# 20261203.log, results/logs/mamba/graph_check_20261203.log).
# The WHOLE queue stops at the first failed step, including exit 3 (another process on the GPU). Rerun the same
# command to continue: finished steps are skipped, a stopped one resumes.
#
# Usage, from the repo root:
#   CUDA_VISIBLE_DEVICES=0 setsid nohup scripts/run_graphs_ada0.sh 21:00 > results/logs/graphs_ada0.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
STOP=${1:?usage: scripts/run_graphs_ada0.sh HH:MM}
[[ ${CUDA_VISIBLE_DEVICES:-} == 0 ]] || { echo "this queue is for GPU 0: use CUDA_VISIBLE_DEVICES=0"; exit 2; }
PYQ=/scratch/nidhish/envs/energy/bin/python
PYM=/scratch/nidhish/envs/mamba/bin/python
PY=$PYQ   # for eval2_lib.sh helpers
GPU_MATCH="RTX 6000 Ada"
export TMPDIR=/scratch/nidhish/tmp HF_HOME=/scratch/nidhish/hf_cache TRITON_CACHE_DIR=/scratch/nidhish/tmp/triton
mkdir -p "$TMPDIR"
LOGDIR=results/logs/graphs_ada0_$(date +%Y%m%d)
mkdir -p "$LOGDIR"
source scripts/eval2_lib.sh
SINCE=$(date +%Y%m%d)

AIME1=results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0
REF_REPRO=results/runs/B2b_repro/20261028-230128_B2b_repro_gpu0_a5135e7f
CTX="--contexts 256 1024 4096 8192 16384 32768"
QA="$PYQ -u expa/run_decode_components.py --source $AIME1 --problem aime2025/I-11 --trial 0 $CTX --T 10"
NA="$PYM -u expa/run_nemotron_components.py --source $AIME1 --problem aime2025/I-11 --trial 0 $CTX --T 10 --kv inplace --attn gqa --skip-causal-mask --components m_block m_norm m_mixer m_in_proj m_conv m_ssm m_gnorm m_out_proj f_block f_mixer a_block a_mixer a_sdpa embed final_norm lm_head full_step"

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

echo "CUDA-graph ablation on GPU $CUDA_VISIBLE_DEVICES until $STOP ($(minutes_left) min); logs in $LOGDIR"

step B2b_repro 10 $PYQ -u b2/run_b2b.py --problems test/algebra/858.json test/algebra/246.json test/algebra/733.json --T-on 1 --T-off 1 --idle-s 10 --tag repro --stop-at "$STOP"
if [[ ${DRY_RUN:-0} != 1 ]]; then
    NEW_REPRO=$(complete_run B2b_repro)
    [[ $NEW_REPRO == *_gpu0_* ]] || { echo "Repro run on GPU 0 did not complete ($NEW_REPRO); stopping."; summary; exit 1; }
    if ! $PYQ analysis/compare_repro.py "$NEW_REPRO" "$REF_REPRO" | tee "$LOGDIR/repro_check.md"; then
        if [[ ${GATE_FAIL_OK:-0} == 1 ]]; then
            # Decided 2026-12-03 (Nidhish): continue. All 6 differences are negative (today cheaper), same time per
            # token, ~5% lower power at ~10 C lower temperature than the throttled 28 Oct reference. This queue only
            # compares arms within itself; its GPU 0 joules are not to be compared with older GPU 0 runs.
            echo "Repro gate FAILED, continuing as decided (GATE_FAIL_OK=1); results are within-queue only." \
                | tee -a "$LOGDIR/repro_check.md"
        else
            echo "Repro gate FAILED: check clocks, power limit and driver before going on."
            summary
            exit 1
        fi
    fi
fi

step A_decode_g0_dynamic 26 $QA --tag g0_dynamic
step A_decode_g0_dynamic_graph 26 $QA --graph --tag g0_dynamic_graph
step A_decode_g0_inplace 26 $QA --cache inplace --tag g0_inplace
step A_decode_g0_inplace_graph 26 $QA --cache inplace --graph --tag g0_inplace_graph
step Nemotron_decode_g0_gpupos 45 $NA --positions gpu --tag g0_gpupos
step Nemotron_decode_g0_cpupos 45 $NA --positions cpu --tag g0_cpupos
step Nemotron_decode_g0_graph 45 $NA --graph --tag g0_graph
summary
