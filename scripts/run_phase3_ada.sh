#!/usr/bin/env bash
# Phase 3 KV-cache test on ONE RTX 6000 Ada (GPU 1): does the in-place cache saving seen on the PRO 5000 hold here?
#   0. repro gate vs the 27 Oct GPU 1 run
#   1. Exp A same-session baseline on aime2025/I-11 (also the Ada repeat of the 17 Nov run), then in place
#   2. live decode of the same trace: DynamicCache, then in place
# Unlike the other queues, the WHOLE queue stops at the first failed step, including exit 3 (another process appeared
# on the GPU). Nothing restarts by itself; rerun the same command to skip finished steps and resume a stopped one.
#
# Usage, from the repo root:
#   CUDA_VISIBLE_DEVICES=1 setsid nohup scripts/run_phase3_ada.sh 16:00 > results/logs/phase3_ada.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
STOP=${1:?usage: scripts/run_phase3_ada.sh HH:MM}
PY=${PY:-/scratch/nidhish/envs/energy/bin/python}
GPU_MATCH="RTX 6000 Ada"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES=1}"
# The GPU 1 references below are only valid on GPU 1
[[ $CUDA_VISIBLE_DEVICES == 1 ]] || { echo "this queue compares against GPU 1 runs: use CUDA_VISIBLE_DEVICES=1"; exit 2; }
export TMPDIR=/scratch/nidhish/tmp   # the root disk (and /tmp) is full
export HF_HOME=/scratch/nidhish/hf_cache
mkdir -p "$TMPDIR"
LOGDIR=results/logs/phase3_ada_$(date +%Y%m%d)
mkdir -p "$LOGDIR"
source scripts/eval2_lib.sh
SINCE=20261129

AIME1=results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0
REF_REPRO=results/runs/B2b_repro/20261027-175550_B2b_repro_gpu1_a5135e7f
I11="--source $AIME1 --problem aime2025/I-11 --trial 0"
EXPA="$PY -u expa/run_decode_components.py $I11 --contexts 256 1024 4096 8192 16384 32768 --components attention mlp layer full_step --T 10"
LIVE="$PY -u expa/run_live_trace.py $I11"

if [[ ${DRY_RUN:-0} == 1 ]]; then
    run_step() { echo "[plan] $1 (~$2 min): ${*:3}"; }
fi

# run_step, but end the queue if the step failed
step() {
    run_step "$@"
    if (( ${#FAILED[@]} > 0 )); then
        echo "Step $1 failed or the GPU was taken: stopping the whole queue."
        summary
        exit 1
    fi
}

echo "GPU work on GPU $CUDA_VISIBLE_DEVICES until $STOP ($(minutes_left) min); logs in $LOGDIR"

step B2b_repro 10 $PY -u b2/run_b2b.py --problems test/algebra/858.json test/algebra/246.json \
    test/algebra/733.json --T-on 1 --T-off 1 --idle-s 10 --tag repro --stop-at "$STOP"
if [[ ${DRY_RUN:-0} != 1 ]]; then
    NEW_REPRO=$(complete_run B2b_repro)
    [[ -n $NEW_REPRO ]] || { echo "Repro run did not complete; stopping."; summary; exit 1; }
    if ! $PY analysis/compare_repro.py "$NEW_REPRO" "$REF_REPRO" | tee "$LOGDIR/repro_check.md"; then
        echo "Repro gate FAILED: check clocks, power limit and driver before going on."
        summary
        exit 1
    fi
fi

step A_decode_p3base 18 $EXPA --tag p3base
step A_decode_inplace 18 $EXPA --cache inplace --tag inplace
step Live_trace_dyn 25 $LIVE --cache dynamic --tag dyn
step Live_trace_inplace 22 $LIVE --cache inplace --tag inplace

summary
