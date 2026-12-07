#!/usr/bin/env bash
#SBATCH --job-name=icpig-distill-onnx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Single-GPU matched-mask knowledge distillation & browser-ready INT8 Opset-17 ONNX export.
# Submit with:
#   sbatch --account=<YOUR_ACCOUNT> --partition=<YOUR_GPU_PARTITION> \
#          --export=ALL,TEACHER_CKPT=/path/to/teacher.pt,RUN_NAME=icpig_1m_small_p12 \
#          slurm/distill_onnx.sbatch

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/slurm/env.sh"

cd "${ICPIG_ROOT}"

STORE_DIR="${STORE_DIR:-${ICPIG_DATA}/store_1m}"
FT_EXTRA_STORE="${FT_EXTRA_STORE:-}"
TEACHER_CKPT="${TEACHER_CKPT:?Set TEACHER_CKPT to the trained GPU teacher checkpoint (.pt)}"
RUN_NAME="${RUN_NAME:-icpig_1m_small_p12}"
OUT_DIR="${OUT_DIR:-${ICPIG_RUNS}/distill_onnx/${RUN_NAME}}"

CTX_LEN="${CTX_LEN:-2880}"
PATCH_LEN="${PATCH_LEN:-12}"
HOR_LEN="${HOR_LEN:-60}"
D_MODEL="${D_MODEL:-384}"
N_LAYERS="${N_LAYERS:-6}"
N_HEADS="${N_HEADS:-6}"
BATCH_SIZE="${BATCH_SIZE:-24}"
STEPS="${STEPS:-8000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
OPTIMIZER="${OPTIMIZER:-soap}"
SEED="${SEED:-42}"

mkdir -p "${OUT_DIR}"

CMD=(
    python -m icpig.models.distill_onnx
    --store-dir "${STORE_DIR}"
    --teacher-ckpt "${TEACHER_CKPT}"
    --out-dir "${OUT_DIR}"
    --run-name "${RUN_NAME}"
    --ctx-len "${CTX_LEN}"
    --patch-len "${PATCH_LEN}"
    --hor-len "${HOR_LEN}"
    --d-model "${D_MODEL}"
    --n-layers "${N_LAYERS}"
    --n-heads "${N_HEADS}"
    --batch-size "${BATCH_SIZE}"
    --steps "${STEPS}"
    --eval-every "${EVAL_EVERY}"
    --optimizer "${OPTIMIZER}"
    --seed "${SEED}"
)

if [[ -n "${FT_EXTRA_STORE}" ]]; then
    CMD+=(--ft-extra-store "${FT_EXTRA_STORE}")
fi

echo "[$(date)] Distilling ${RUN_NAME} from ${TEACHER_CKPT} -> ${OUT_DIR}"
"${CMD[@]}"
echo "[$(date)] Distillation & ONNX export complete for ${RUN_NAME}"
