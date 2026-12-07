#!/usr/bin/env bash
#SBATCH --job-name=icpig-train-fm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Single-GPU multivariate foundation model fine-tuning template (Chronos-3 + Hybrid DoRA + Muon + L2-SP).
# Override any configuration variable via `--export=ALL,KEY=VAL,...`:
#   sbatch --account=<YOUR_ACCOUNT> --partition=<YOUR_GPU_PARTITION> \
#          --export=ALL,HF_REPO=amazon/chronos-3-large,CTX_LEN=2880,HOR_LEN=60,DORA_RANK=64 \
#          slurm/train_fm.sbatch

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/slurm/env.sh"

cd "${ICPIG_ROOT}"

STORE_DIR="${STORE_DIR:-${ICPIG_DATA}/store_1m}"
FT_EXTRA_STORE="${FT_EXTRA_STORE:-}"
RUN_NAME="${RUN_NAME:-chronos3_large_48h_1m_dora_r64_l2sp}"
OUT_DIR="${OUT_DIR:-${ICPIG_RUNS}/${RUN_NAME}}"

HF_REPO="${HF_REPO:-amazon/chronos-3-large}"
CTX_LEN="${CTX_LEN:-2880}"
HOR_LEN="${HOR_LEN:-60}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
STEPS="${STEPS:-960}"
EVAL_EVERY="${EVAL_EVERY:-160}"
TRAIN_LAST_LAYERS="${TRAIN_LAST_LAYERS:-6}"
DORA_RANK="${DORA_RANK:-64}"
DORA_LR="${DORA_LR:-1.2e-4}"
LR="${LR:-1.4e-5}"
HEAD_LR="${HEAD_LR:-2.0e-4}"
ANCHOR_WD="${ANCHOR_WD:-2.0}"
FREDF_W="${FREDF_W:-0.08}"
OPTIMIZER="${OPTIMIZER:-muon}"
SEED="${SEED:-42}"

mkdir -p "${OUT_DIR}"

CMD=(
    python -m icpig.models.chronos3_eval
    --store-dir "${STORE_DIR}"
    --out-dir "${OUT_DIR}"
    --run-name "${RUN_NAME}"
    --hf-repo "${HF_REPO}"
    --mode finetune
    --cov-mode multivar
    --ctx-len "${CTX_LEN}"
    --hor-len "${HOR_LEN}"
    --batch-size "${BATCH_SIZE}"
    --grad-accum "${GRAD_ACCUM}"
    --steps "${STEPS}"
    --eval-every "${EVAL_EVERY}"
    --train-last-layers "${TRAIN_LAST_LAYERS}"
    --dora-rank "${DORA_RANK}"
    --dora-scope all
    --dora-lr "${DORA_LR}"
    --lr "${LR}"
    --head-lr "${HEAD_LR}"
    --anchor-wd "${ANCHOR_WD}"
    --fredf-w "${FREDF_W}"
    --optimizer "${OPTIMIZER}"
    --seed "${SEED}"
)

if [[ -n "${FT_EXTRA_STORE}" ]]; then
    CMD+=(--ft-extra-store "${FT_EXTRA_STORE}")
fi

echo "[$(date)] Launching ${RUN_NAME} -> ${OUT_DIR}"
"${CMD[@]}"
echo "[$(date)] Finished ${RUN_NAME}"
