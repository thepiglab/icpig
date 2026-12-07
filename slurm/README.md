# Portable HPC / SLURM Templates

All templates in this directory are cluster-agnostic and hardware-agnostic so any researcher with SLURM access can run the full ICPig pipeline without modifying source code.

## Setup

1. Copy the environment template (your personal `slurm/env.sh` is `.gitignore`d):

```bash
cp slurm/env.sh.example slurm/env.sh
```

2. Edit `slurm/env.sh` to point `ICPIG_DATA`, `ICPIG_RUNS`, `ICPIG_VENV`, and `HF_HOME` to your cluster's storage volumes, and optionally set `SLURM_ACCOUNT`, `SLURM_GPU_PARTITION`, and `SLURM_CPU_PARTITION`.

3. Submit jobs by passing your cluster's `--account`, `--partition` (and optional `--qos` or GPU constraint) directly to `sbatch`:

```bash
source slurm/env.sh

# 1. Build patient-disjoint 1m / 10s / 4h clinical stores (CPU-only)
sbatch --account="${SLURM_ACCOUNT}" --partition="${SLURM_CPU_PARTITION}" \
    slurm/prep_stores.sbatch

# 2. Fine-tune a multivariate foundation model (single GPU)
sbatch --account="${SLURM_ACCOUNT}" --partition="${SLURM_GPU_PARTITION}" \
    --export=ALL,RUN_NAME=chronos3_large_48h_1m_dora_r64_l2sp \
    slurm/train_fm.sbatch

# 3. Train a pure-scratch sequence model (single GPU)
sbatch --account="${SLURM_ACCOUNT}" --partition="${SLURM_GPU_PARTITION}" \
    --export=ALL,MODEL_MODULE=icpig.models.neuro_deltanet_mcl,RUN_NAME=deltanet_mcl_48h \
    slurm/train_scratch.sbatch

# 4. Distill a GPU teacher into an INT8 browser-ready ONNX student (single GPU)
sbatch --account="${SLURM_ACCOUNT}" --partition="${SLURM_GPU_PARTITION}" \
    --export=ALL,TEACHER_CKPT="${ICPIG_RUNS}/chronos3_large_48h_1m_dora_r64_l2sp/best_chronos3_large_48h_1m_dora_r64_l2sp.pt",RUN_NAME=icpig_1m_small_p12 \
    slurm/distill_onnx.sbatch

# 5. Run cross-hospital clinical evaluation (single GPU)
sbatch --account="${SLURM_ACCOUNT}" --partition="${SLURM_GPU_PARTITION}" \
    slurm/eval_benchmark.sbatch

# 6. Upload a trained run to Hugging Face Hub (CPU-only, private by default)
sbatch --account="${SLURM_ACCOUNT}" --partition="${SLURM_CPU_PARTITION}" \
    --export=ALL,RUN_DIR="${ICPIG_RUNS}/icpig_1m_small_p12",HF_REPO_ID="<your-org>/icpig-1m-small-p12" \
    slurm/push_hf.sbatch
```

## Notes

- All GPU templates request a single generic GPU (`--gres=gpu:1`). Adjust `--cpus-per-task`, `--mem`, `--time`, or `--constraint` at submission time to match your cluster policy.
- Store preparation (`prep_stores.sbatch`) and Hugging Face uploads (`push_hf.sbatch`) require zero GPUs.
- If your cluster uses `module load` for CUDA or Python, add those lines to your local `slurm/env.sh`.
