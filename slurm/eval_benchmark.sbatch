#!/usr/bin/env bash
#SBATCH --job-name=icpig-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run cross-hospital clinical evaluation and calibration summaries.
# Submit with:
#   sbatch --account=<YOUR_ACCOUNT> --partition=<YOUR_GPU_PARTITION> slurm/eval_benchmark.sbatch

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/slurm/env.sh"

cd "${ICPIG_ROOT}"

STORE_DIR="${STORE_DIR:-${ICPIG_DATA}/store_1m}"
RUNS_DIR="${RUNS_DIR:-${ICPIG_RUNS}}"
ENS_DIR="${ENS_DIR:-${ICPIG_RUNS}/summary}"
OUT_DIR="${OUT_DIR:-${ICPIG_RUNS}/clinical_analysis}"

mkdir -p "${OUT_DIR}"

echo "[$(date)] Running clinical evaluation -> ${OUT_DIR}"
python -m icpig.clinical_analysis \
    --store "${STORE_DIR}" \
    --runs "${RUNS_DIR}" \
    --ens "${ENS_DIR}" \
    --out "${OUT_DIR}"
echo "[$(date)] Evaluation complete."
