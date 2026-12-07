#!/usr/bin/env bash
#SBATCH --job-name=icpig-train-scratch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Single-GPU pure-scratch sequence model training template.
# Supports modules such as:
#   - icpig.models.neuro_deltanet_mcl
#   - icpig.models.neuro_mamba2_ssd
#   - icpig.models.neuro_mamba2_ursino
#   - icpig.models.neurojepa_v3
#
# Submit with:
#   sbatch --account=<YOUR_ACCOUNT> --partition=<YOUR_GPU_PARTITION> \
#          --export=ALL,MODEL_MODULE=icpig.models.neuro_deltanet_mcl,RUN_NAME=deltanet_mcl_48h \
#          slurm/train_scratch.sbatch

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/slurm/env.sh"

cd "${ICPIG_ROOT}"

MODEL_MODULE="${MODEL_MODULE:-icpig.models.neuro_deltanet_mcl}"
STORE_DIR="${STORE_DIR:-${ICPIG_DATA}/store_1m}"
FT_EXTRA_STORE="${FT_EXTRA_STORE:-}"
RUN_NAME="${RUN_NAME:-neuro_deltanet_mcl_48h}"
OUT_DIR="${OUT_DIR:-${ICPIG_RUNS}/${RUN_NAME}}"

CTX_LEN="${CTX_LEN:-2880}"
PATCH_LEN="${PATCH_LEN:-6}"
HOR_LEN="${HOR_LEN:-60}"
BATCH_SIZE="${BATCH_SIZE:-32}"
STEPS="${STEPS:-6500}"
EVAL_EVERY="${EVAL_EVERY:-650}"
OPTIMIZER="${OPTIMIZER:-muon}"
SEED="${SEED:-42}"

mkdir -p "${OUT_DIR}"

CMD=(
    python -m "${MODEL_MODULE}"
    --store-dir "${STORE_DIR}"
    --out-dir "${OUT_DIR}"
    --run-name "${RUN_NAME}"
    --ctx-len "${CTX_LEN}"
    --patch-len "${PATCH_LEN}"
    --hor-len "${HOR_LEN}"
    --batch-size "${BATCH_SIZE}"
    --steps "${STEPS}"
    --eval-every "${EVAL_EVERY}"
    --optimizer "${OPTIMIZER}"
    --seed "${SEED}"
)

if [[ -n "${FT_EXTRA_STORE}" ]]; then
    CMD+=(--ft-extra-store "${FT_EXTRA_STORE}")
fi

echo "[$(date)] Launching ${MODEL_MODULE} (${RUN_NAME}) -> ${OUT_DIR}"
"${CMD[@]}"
echo "[$(date)] Finished ${RUN_NAME}"
