#!/usr/bin/env bash
#SBATCH --job-name=icpig-push-hf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Publish a trained checkpoint or distilled ONNX model to Hugging Face Hub (CPU-only).
# Ensure HF_TOKEN is exported or ~/.cache/huggingface/token exists before submitting.
# Submit with:
#   sbatch --account=<YOUR_ACCOUNT> --partition=<YOUR_CPU_PARTITION> \
#          --export=ALL,RUN_DIR=/path/to/run,HF_REPO_ID=<your-org>/icpig-model \
#          slurm/push_hf.sbatch

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/slurm/env.sh"

cd "${ICPIG_ROOT}"

RUN_DIR="${RUN_DIR:?Set RUN_DIR to the model run directory to publish}"
HF_REPO_ID="${HF_REPO_ID:?Set HF_REPO_ID to the target Hugging Face repo (e.g. org/icpig-model)}"
MODEL_TITLE="${MODEL_TITLE:-$(basename "${RUN_DIR}")}"
MODEL_ARCH="${MODEL_ARCH:-ICPig Multivariate ICP Forecaster}"

echo "[$(date)] Publishing ${RUN_DIR} -> ${HF_REPO_ID} (private)"
python scripts/push_models_hf.py \
    --run-dir "${RUN_DIR}" \
    --repo-id "${HF_REPO_ID}" \
    --title "${MODEL_TITLE}" \
    --architecture "${MODEL_ARCH}"
echo "[$(date)] Publish complete."
