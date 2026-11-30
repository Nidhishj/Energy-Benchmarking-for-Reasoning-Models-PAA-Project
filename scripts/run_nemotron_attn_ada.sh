#!/usr/bin/env bash
# Nemotron-Nano-9B-v2 attention ablation on ONE RTX 6000 Ada (GPU 1), mamba env. 2 x 2 design, same session:
#   --kv   cat | inplace    attention KV cache grown by torch.cat (NVIDIA) or written in place
#   --attn repeat | gqa     repeat_kv 8 -> 40 heads then SDPA (NVIDIA), or SDPA enable_gqa on the 8 KV heads
# cat + repeat is NVIDIA's code: the same-session control for the main Nemotron_decode run.
# Components: attention block / mixer / SDPA call (layer 14) and the full decode step, contexts 256 .. 32k, T = 10.
# Checked first (no energy): all four variants reproduce the uncached logits, results/logs/mamba/attn_check_20261130.log.
# The WHOLE queue stops at the first failed step, including exit 3 (another process on the GPU). Rerun the same
# command to continue: finished steps are skipped, a stopped one resumes.
#
# Usage, from the repo root:
#   CUDA_VISIBLE_DEVICES=1 setsid nohup scripts/run_nemotron_attn_ada.sh 18:00 > results/logs/mamba/nemotron_attn_ada.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
STOP=${1:?usage: scripts/run_nemotron_attn_ada.sh HH:MM}
PY=${PY:-/scratch/nidhish/envs/mamba/bin/python}
GPU_MATCH="RTX 6000 Ada"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES=1}"
export TMPDIR=/scratch/nidhish/tmp HF_HOME=/scratch/nidhish/hf_cache TRITON_CACHE_DIR=/scratch/nidhish/tmp/triton
mkdir -p "$TMPDIR"
LOGDIR=results/logs/mamba/nemotron_attn_ada_$(date +%Y%m%d)
mkdir -p "$LOGDIR"
source scripts/eval2_lib.sh
SINCE=20261130

AIME1=results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0
RUN="$PY -u expa/run_nemotron_components.py --source $AIME1 --problem aime2025/I-11 --trial 0 --T 10 --contexts 256 1024 4096 8192 16384 32768 --components a_block a_mixer a_sdpa full_step"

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

echo "Nemotron attention ablation on GPU $CUDA_VISIBLE_DEVICES until $STOP ($(minutes_left) min); logs in $LOGDIR"
for v in "cat repeat" "cat gqa" "inplace repeat" "inplace gqa"; do
    set -- $v
    step Nemotron_decode_attn_$1_$2 14 $RUN --kv $1 --attn $2 --tag attn_$1_$2
done
summary
