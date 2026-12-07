#!/usr/bin/env bash
#SBATCH --job-name=icpig-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Build canonical patient-disjoint 1m / 10s / 4h stores from raw PhysioNet downloads.
# Submit with:
#   sbatch --account=<YOUR_ACCOUNT> --partition=<YOUR_CPU_PARTITION> slurm/prep_stores.sbatch

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/slurm/env.sh"

mkdir -p "${ICPIG_LOGS}" "${ICPIG_DATA}"
cd "${ICPIG_ROOT}"

echo "[$(date)] Starting ICPig preprocessing (ICPIG_DATA=${ICPIG_DATA}, CPUs=${SLURM_CPUS_PER_TASK:-16})"
python -m icpig.preprocess
echo "[$(date)] Preprocessing complete."
