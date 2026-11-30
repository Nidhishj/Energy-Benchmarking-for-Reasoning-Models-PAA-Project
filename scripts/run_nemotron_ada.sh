#!/usr/bin/env bash
# Nemotron-Nano-9B-v2 component energy (Exp A for the hybrid model) on ONE RTX 6000 Ada (GPU 1), mamba env.
#   1. state check: Mamba state restored before every call (+ the copies alone), contexts 1k and 16k
#   2. main sweep: every component, Mamba state evolving, contexts 256 .. 32k
#   3. layer check: a second Mamba (27), MLP (28) and attention (39) block at 1k and 16k
# The WHOLE queue stops at the first failed step, including exit 3 (another process appeared on the GPU); nothing
# restarts by itself. Rerun the same command: finished steps are skipped, a stopped one resumes.
#
# Usage, from the repo root:
#   CUDA_VISIBLE_DEVICES=1 setsid nohup scripts/run_nemotron_ada.sh 18:00 > results/logs/mamba/nemotron_ada.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
STOP=${1:?usage: scripts/run_nemotron_ada.sh HH:MM}
PY=${PY:-/scratch/nidhish/envs/mamba/bin/python}
GPU_MATCH="RTX 6000 Ada"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES=1}"
export TMPDIR=/scratch/nidhish/tmp HF_HOME=/scratch/nidhish/hf_cache TRITON_CACHE_DIR=/scratch/nidhish/tmp/triton
mkdir -p "$TMPDIR"
LOGDIR=results/logs/mamba/nemotron_ada_$(date +%Y%m%d)
mkdir -p "$LOGDIR"
source scripts/eval2_lib.sh
SINCE=20261130

AIME1=results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0
RUN="$PY -u expa/run_nemotron_components.py --source $AIME1 --problem aime2025/I-11 --trial 0 --T 10"
STATEFUL="m_block m_mixer m_conv m_ssm m_copy_conv m_copy_ssm m_copy_states"
INNER="m_block m_norm m_mixer m_in_proj m_conv m_ssm m_gnorm m_out_proj f_block f_norm f_mixer f_up f_act f_down a_block a_norm a_mixer a_q a_k a_v a_o a_sdpa"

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

echo "Nemotron queue on GPU $CUDA_VISIBLE_DEVICES until $STOP ($(minutes_left) min); logs in $LOGDIR"
step Nemotron_decode_statecheck 12 $RUN --contexts 1024 16384 --components $STATEFUL --state restore --tag statecheck
step Nemotron_decode 80 $RUN --contexts 256 1024 4096 8192 16384 32768 --tag ""
step Nemotron_decode_layercheck 22 $RUN --contexts 1024 16384 --components $INNER \
    --mamba-layers 27 --mlp-layers 28 --attn-layers 39 --tag layercheck
summary
