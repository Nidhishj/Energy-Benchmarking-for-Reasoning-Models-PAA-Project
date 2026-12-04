#!/usr/bin/env bash
# Nemotron-Nano-9B-v2 live decode vs replay on ONE RTX 6000 Ada (GPU 1), mamba env.
# Teacher-forced live decode of the same text as the Nemotron component runs (I-11 thinking, re-tokenized, ~33k
# tokens), energy every 512 tokens, twice:
#   1. NVIDIA's code (KV cache torch.cat, repeat_kv)   -> compare with Nemotron_decode_attn_cat_repeat replays
#   2. fixed attention (in-place KV cache, SDPA GQA)   -> compare with Nemotron_decode_attn_inplace_gqa replays
# The WHOLE queue stops at the first failed step, including exit 3 (another process on the GPU). Rerun the same
# command to continue: finished steps are skipped, a stopped one resumes.
#
# Usage, from the repo root:
#   CUDA_VISIBLE_DEVICES=1 setsid nohup scripts/run_nemotron_live_ada.sh 20:00 > results/logs/mamba/nemotron_live_ada.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
STOP=${1:?usage: scripts/run_nemotron_live_ada.sh HH:MM}
PY=${PY:-/scratch/nidhish/envs/mamba/bin/python}
GPU_MATCH="RTX 6000 Ada"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES=1}"
export TMPDIR=/scratch/nidhish/tmp HF_HOME=/scratch/nidhish/hf_cache TRITON_CACHE_DIR=/scratch/nidhish/tmp/triton
mkdir -p "$TMPDIR"
LOGDIR=results/logs/mamba/nemotron_live_ada_$(date +%Y%m%d)
mkdir -p "$LOGDIR"
source scripts/eval2_lib.sh
SINCE=$(date +%Y%m%d)

AIME1=results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0
RUN="$PY -u expa/run_nemotron_live.py --source $AIME1 --problem aime2025/I-11 --trial 0 --window 512"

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

echo "Nemotron live decode on GPU $CUDA_VISIBLE_DEVICES until $STOP ($(minutes_left) min); logs in $LOGDIR"
step Nemotron_live_cat_repeat 28 $RUN --kv cat --attn repeat --tag cat_repeat
step Nemotron_live_inplace_gqa 25 $RUN --kv inplace --attn gqa --tag inplace_gqa
summary
