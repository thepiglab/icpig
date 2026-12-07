# ICPig

**Multivariate Probabilistic Intracranial Pressure (ICP) Forecasting, Intracranial Hypertension Risk Prediction, and Browser-Ready ONNX Distillation**

ICPig is a research codebase for probabilistic forecasting of bedside intracranial pressure (`ICP`, mmHg) and early prediction of intracranial hypertension (`ICP >= 20 mmHg`) across three clinical timescales:

- **High-Frequency Acute (`10s -> 30m`)**: 12-hour context at 10-second cadence (`L = 4320`), forecasting 30 minutes ahead (`H = 180`).
- **Standard Neuro-ICU (`1m -> 60m`)**: 48-hour context at 1-minute cadence (`L = 2880`), forecasting 60 minutes ahead (`H = 60`).
- **Extended Horizon (`1m -> 4h`)**: 96-hour context at 1-minute cadence (`L = 5760`), forecasting 4 hours ahead (`H = 240`).

All headline models are **pure single models** (no ensembling or weight averaging) trained and evaluated under a strict **patient-disjoint, four-hospital, two-continent protocol** (`0/837` evaluation overlap across `970,364` training windows):

1. **US MIMIC-III** (held-out validation & test splits)
2. **EU Hospital Clínic de Barcelona SICU** (transatlantic held-out test split)
3. **US MIMIC-IV Waveform Database** (zero-shot external evaluation)
4. **US CHARIS Severe TBI** (zero-shot external severe traumatic brain injury evaluation)

---

## Highlights

- **4-Hospital Single-Model Accuracy**: Hybrid DoRA + `L2-SP` pretrained-prior anchored fine-tuning of multivariate time-series foundation models (Chronos-3-Large / Base) with Muon / NorMuon optimization and complex Fourier (`FreDF`) trajectory supervision achieves `1.3322` CRPS on MIMIC-III Test (`1m`), `1.0784` CRPS / `+20.79%` skill on MIMIC-III Test (`10s`), `2.2781` CRPS on Barcelona SICU (`4h`), and `0.96–0.99` 30-minute `IH >= 20 mmHg` AUROC across all four hospitals.
- **100×–350× Compression to Client-Side Browser ONNX**: Matched-mask 21-quantile knowledge distillation with second-order SOAP optimization compresses 1.51B-parameter (`3.0 GB` BF16) GPU teachers into **`5.4–19.4 MB` INT8 Opset-17 ONNX** models (`35` pure ONNX ops, `9–42 ms` single-thread CPU latency, zero NaNs) that run 100% locally in a static web browser via `onnxruntime-web`.
- **Cross-Continent Generalization in 15.1 MB**: The `15.1 MB` INT8 browser student (`icpig_1m_small_p12_xcad`, `13.0M` parameters) achieves **`1.5181` FP32 / `1.5216` INT8 CRPS** on EU Barcelona SICU (outperforming every larger single GPU checkpoint on that cohort) with `0.963–0.986` `IH >= 20` AUROC across all four hospitals.
- **Comprehensive Model & Optimizer Zoo**: Includes fine-tuning harnesses for six Western time-series foundation model families (Chronos-3, TimesFM-2.5/3.0, Toto-2.0, TiRex sLSTM, Granite-FlowState S5, Moirai-2.0), pure-scratch neuro-ICU sequence architectures (NeuroDeltaNet-MCL, NeuroMamba2-SSD, NeuroMamba2-Ursino physiology-informed SSM, NeuroJEPA, NeuroTitans, Samba Hybrid), GBDT baselines (LightGBM, XGBoost, CatBoost), and custom second-order optimizers (Muon, NorMuon, SOAP).
- **Cluster-Agnostic HPC Templates**: Includes parameterized, anonymized SLURM job templates (`slurm/`) so any researcher with HPC access can reproduce preprocessing, training, distillation, and evaluation.

---

## Benchmark Summary

Machine-readable metrics for all flagship single models, all 9 distilled ONNX browser students, and live ONNXRuntime evaluations on the 7 openly licensed demo recordings are stored in [`benchmarks/icpig_benchmarks_summary.json`](benchmarks/icpig_benchmarks_summary.json).

### Teacher-to-Browser Compression Pareto (`1m -> 60m`)

![Teacher-to-Browser Compression Pareto](assets/fig1_teacher_to_browser_pareto.png)

### Pure Single-Model GPU Champions (CRPS ↓ / MAE ↓ / 30m IH ≥ 20 AUROC ↑)

| Track | Model | MIMIC-III Test CRPS (MAE) | Barcelona EU CRPS (MAE) | Zero-Shot MIMIC-IV CRPS (MAE) | Zero-Shot CHARIS CRPS (MAE) | 30m IH ≥ 20 AUROC (M3 / BCN / M4 / CH) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1m -> 60m`** | `Chronos-3-Large` (48h, DoRA r=64, L2-SP) | **`1.3322`** (`2.1033`) | `1.5436` (`2.3028`) | `1.2395` (`1.8858`) | `2.5527` (`3.9447`) | `0.9686 / 0.9634 / 0.9855 / 0.9633` |
| **`1m -> 60m`** | `Chronos-3-Large` (48h, DoRA r=128, L2-SP) | `1.3326` (`2.1050`) | `1.5331` (`2.2949`) | **`1.2373`** (`1.8856`) | **`2.5456`** (`3.9398`) | `0.9685 / 0.9629 / 0.9848 / 0.9631` |
| **`1m -> 60m`** | `Chronos-3-Large` (48h, DoRA r=64, L2-SP + Reg) | `1.3382` (`2.1135`) | **`1.5278`** (`2.2794`) | `1.2423` (`1.8913`) | `2.5501` (**`3.9238`**) | `0.9661 / 0.9613 / 0.9853 / 0.9608` |
| **`10s -> 30m`** | `Chronos-3-Large` (12h, DoRA r=64, L2-SP) | **`1.0784`** (`1.6011`) | **`1.2399`** (`1.7870`) | **`1.0585`** (`1.5918`) | **`2.6208`** (`3.8720`) | `0.9871 / 0.9913 / 0.9884 / 0.9860` |
| **`1m -> 4h`** | `Chronos-3-Base` (96h, DoRA r=512, L2-SP) | `1.6834` (`2.7312`) | **`2.2781`** (`3.5369`) | **`1.7011`** (`2.7027`) | **`3.6030`** (`5.4263`) | `0.9530 / 0.9564 / 0.9767 / 0.9663` |
| **`1m -> 4h`** | `Chronos-3-Large` (96h, DoRA r=256, L2-SP) | `1.6907` (`2.7404`) | `2.3115` (`3.6014`) | `1.7139` (`2.7473`) | `3.6138` (`5.4046`) | `0.9604 / 0.9603 / 0.9777 / 0.9665` |

### Distilled Browser-Ready INT8 ONNX Models (35 Pure Opset-17 Ops)

| Track | Distilled Student | INT8 Size | CPU Latency (b=1) | MIMIC-III Test CRPS | Barcelona EU CRPS (FP32 / INT8) | Zero-Shot MIMIC-IV CRPS | Zero-Shot CHARIS CRPS (FP32 / INT8) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1m -> 60m`** | `icpig_1m_nano_p12_xcad` | **`5.39 MB`** | **`9.29 ms`** | `1.3639` | `1.5318` / `1.5338` | `1.2433` | `2.6950` / `2.6946` |
| **`1m -> 60m`** | `icpig_1m_small_p12_xcad` ★ | `15.10 MB` | `21.09 ms` | `1.3626` | **`1.5181` / `1.5216`** | `1.2400` | `2.6914` / `2.6940` |
| **`1m -> 60m`** | `icpig_1m_small_p8_xcad` | `15.28 MB` | `41.69 ms` | **`1.3611`** | `1.5342` / `1.5403` | `1.2379` | `2.6781` / `2.6788` |
| **`1m -> 60m`** | `icpig_1m_pro_p8_xcad` | `19.40 MB` | `40.54 ms` | `1.3642` | `1.5214` / `1.5253` | **`1.2345`** | **`2.6762` / `2.6794`** |
| **`10s -> 30m`** | `icpig_10s_nano_12h_p18_xcad` | **`5.39 MB`** | **`10.54 ms`** | `1.1137` | `1.2864` / **`1.2851`** | **`1.0917`** | `2.9556` / `2.9598` |
| **`10s -> 30m`** | `icpig_10s_small_12h_p18_r64` | `15.11 MB` | `28.58 ms` | **`1.1069`** | `1.2872` / `1.2890` | `1.0997` | **`2.8904` / `2.8989`** |
| **`1m -> 4h`** | `icpig_4h_nano_p18_1p5b` | **`5.39 MB`** | **`11.11 ms`** | **`1.7034`** | `2.3346` / `2.3359` | `1.6869` | `3.8919` / `3.8920` |
| **`1m -> 4h`** | `icpig_4h_small_p18_1p5b` | `15.11 MB` | `21.74 ms` | `1.7067` | **`2.2801` / `2.2905`** | `1.6901` | **`3.7796` / `3.7924`** |

*★ Active default model for the static browser viewer in `space/`.*

### Multi-Track Cross-Hospital Generalization & DoRA / L2-SP Scaling Laws

![Three-Track Four-Hospital Benchmarks](assets/fig2_multitrack_4hospital_benchmarks.png)

![DoRA Rank Scaling & L2-SP Ablation](assets/fig3_dora_l2sp_scaling_laws.png)

### Horizon Calibration & Live Browser ONNX Verification

![Horizon Error Growth, Clinical AUROC & INT8 Fidelity](assets/fig4_clinical_calibration_horizon.png)

![Live Browser ONNX Inference on Open ICU Recordings](assets/fig5_live_space_demo_forecasts.png)

---

## Installation

Requires Python 3.12+.

```bash
git clone https://github.com/thepiglab/icpig.git
cd icpig
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

Optional extras for ONNX quantization and browser verification:

```bash
pip install onnx onnxruntime
```

---

## Quickstart

### 1. Prepare Patient-Disjoint Clinical Stores

Download the source cohorts from [PhysioNet](https://physionet.org/) (see [Data & Licensing](#data--licensing) below), set `ICPIG_DATA` to your data directory, and build the canonical patient-disjoint stores (`store_1m`, `store_10s`, `store_4h`):

```bash
export ICPIG_DATA=/path/to/icpig_data
python -m icpig.preprocess
```

### 2. Fine-Tune a Multivariate Foundation Model

```bash
python -m icpig.models.chronos3_eval \
    --store-dir "${ICPIG_DATA}/store_1m" \
    --out-dir ./runs/chronos3_large_48h_1m_dora_r64_l2sp \
    --run-name chronos3_large_48h_1m_dora_r64_l2sp \
    --hf-repo amazon/chronos-3-large \
    --mode finetune \
    --cov-mode multivar \
    --ctx-len 2880 \
    --hor-len 60 \
    --train-last-layers 6 \
    --dora-rank 64 \
    --dora-scope all \
    --anchor-wd 2.0 \
    --fredf-w 0.08 \
    --optimizer muon
```

### 3. Distill to a Browser-Ready INT8 ONNX Student

```bash
python -m icpig.models.distill_onnx \
    --store-dir "${ICPIG_DATA}/store_1m" \
    --teacher-ckpt ./runs/chronos3_large_48h_1m_dora_r64_l2sp/best_chronos3_large_48h_1m_dora_r64_l2sp.pt \
    --out-dir ./runs/distill_onnx/icpig_1m_small_p12 \
    --run-name icpig_1m_small_p12 \
    --ctx-len 2880 \
    --patch-len 12 \
    --hor-len 60 \
    --d-model 384 \
    --n-layers 6 \
    --n-heads 6 \
    --optimizer soap
```

This exports both FP32 and dynamically quantized INT8 Opset-17 `.onnx` graphs alongside latency and accuracy benchmarks.

### 4. Run the Client-Side Browser App Locally

Drop your exported `icpig_1m_small_p12_xcad_int8.onnx` into `space/model/` (matching `space/model/model.json`) and serve `space/` from any static HTTP server:

```bash
python -m http.server 8000 --directory space
```

Open `http://localhost:8000` in your browser. All inference runs strictly client-side via `onnxruntime-web` inside a Web Worker (`space/worker.js`) with zero backend server calls.

### 5. Run on Any SLURM HPC Cluster

Portable, anonymized SLURM templates live under [`slurm/`](slurm/README.md). Copy the environment template, configure your storage paths and SLURM account/partition, and submit:

```bash
cp slurm/env.sh.example slurm/env.sh
$EDITOR slurm/env.sh
source slurm/env.sh

sbatch --account="${SLURM_ACCOUNT}" --partition="${SLURM_GPU_PARTITION}" slurm/train_fm.sbatch
```

---

## Repository Structure

```text
icpig/
├── assets/                     # Publication-grade 300-DPI benchmark & verification figures
├── benchmarks/
│   └── icpig_benchmarks_summary.json
├── scripts/
│   ├── audit_sanitize.py       # Pre-commit / pre-push repo sanitization checker
│   ├── build_space_data.py     # Build open-license browser demo recordings (CHARIS + Barcelona)
│   ├── download_m3_fast.py     # PhysioNet MIMIC-III waveform/numerics download helper
│   ├── eval_external_mimic4.py # External zero-shot MIMIC-IV evaluation helper
│   ├── extract_barcelona_shard.py
│   ├── fetch_m3_unmatched_icp.py
│   ├── fetch_m3_waveforms_aicp.py
│   ├── fetch_m4_charis.py
│   ├── generate_hf_figures.py  # Reproduces all 7 scientific figures & benchmark JSON
│   ├── plot_results.py         # Leaderboard evaluation charts
│   ├── push_models_hf.py       # Portable Hugging Face Hub publisher CLI
│   └── scan_fetch_m3_icp.py
├── slurm/                      # Cluster-agnostic, anonymized HPC/SLURM templates
│   ├── README.md
│   ├── env.sh.example
│   ├── prep_stores.sbatch
│   ├── train_fm.sbatch
│   ├── train_scratch.sbatch
│   ├── distill_onnx.sbatch
│   ├── eval_benchmark.sbatch
│   └── push_hf.sbatch
├── space/                      # Static client-side onnxruntime-web demo application
│   ├── index.html
│   ├── app.js
│   ├── worker.js
│   ├── figures.js
│   ├── style.css
│   ├── data/samples.json       # Openly licensed CHARIS (ODC-By 1.0) & Barcelona (CC BY 4.0) cases
│   └── model/model.json
└── src/icpig/
    ├── schema.py               # Canonical 11-channel ICU physiological schema & horizons
    ├── preprocess.py           # Patient-disjoint store builder (1m / 10s / 4h)
    ├── dataset.py              # Multivariate streaming window sampler
    ├── metrics.py              # 21-quantile CRPS, MAE, Cov90, IH & Onset IH AUROC
    ├── train_neural.py         # Pure-scratch neural training harness
    ├── clinical_analysis.py    # Clinical error, horizon, and calibration analysis
    ├── channel_ablation.py     # Sensor ablation & missingness robustness analysis
    ├── streaming_tta.py        # Causal streaming test-time adaptation
    ├── ensemble_cqr.py         # Conformalized quantile regression & baseline aggregation
    ├── waveform_aicp.py        # Non-invasive waveform-to-ICP (aICP) baselines
    ├── barcelona_waveform_aicp*.py
    ├── optim/
    │   ├── muon.py             # Muon & NorMuon orthogonalized 2D matrix optimizers
    │   └── soap.py             # Second-order Kronecker-factored SOAP optimizer
    └── models/
        ├── chronos3_eval.py    # Chronos-3-Base/Large + Hybrid DoRA + L2-SP + FreDF
        ├── distill_onnx.py     # Matched-mask 21-quantile KD + Opset-17 INT8 ONNX exporter
        ├── timesfm25_eval.py   # TimesFM-2.5 evaluation & fine-tuning
        ├── timesfm3_eval.py    # TimesFM-3.0 native multivariate evaluation & fine-tuning
        ├── toto2_eval.py       # Datadog Toto-2.0-313M multivariate fine-tuning
        ├── tirex_eval.py       # NX-AI TiRex sLSTM evaluation & fine-tuning
        ├── flowstate_eval.py   # IBM Granite-FlowState S5 continuous-time SSM
        ├── moirai2_eval.py     # Salesforce Moirai-2.0 multivariate transformer
        ├── neuro_deltanet*.py  # Chunkwise DeltaNet & Multi-Choice Laplace (MCL) models
        ├── neuro_mamba2*.py    # Chunkwise Mamba-2 SSD, MoE, Ursino physiology-informed SSM
        ├── neurojepa*.py       # NeuroJEPA self-supervised & SDE variants
        ├── neuro_titans_lmm.py # Test-time memory sequence model
        ├── neuro_samba_hybrid.py
        ├── baselines.py        # Persistence, Ridge, LightGBM, XGBoost, CatBoost
        └── neural.py           # PatchTST / ModernTCN / Dual-Stream baselines
```

---

## Pre-Push Sanitization Check

Before committing or pushing changes, run the built-in hygiene auditor to verify no hardcoded filesystem paths, cluster-specific SLURM directives, credentials, or oversized binaries are staged:

```bash
python scripts/audit_sanitize.py --staged
```

---

## Data & Licensing

**No credentialed patient data (MIMIC-III or MIMIC-IV) is included in this repository.** Researchers wishing to reproduce full training and evaluation must obtain credentialed access directly through [PhysioNet](https://physionet.org/):

- **MIMIC-III Waveform Database Matched Subset** (`mimic3wdb-matched`) — PhysioNet Credentialed Health Data License.
- **MIMIC-IV Waveform Database v0.1.0** (`mimic4wdb`) — PhysioNet Credentialed Health Data License.

The browser demonstration dataset in [`space/data/samples.json`](space/data/samples.json) contains **only** 7 openly redistributable PhysioNet recordings resampled to 1-minute resolution:

- **CHARIS Database v1.0.0** — Open Data Commons Attribution License v1.0 (`ODC-By 1.0`).
  Kim N, Krasner A, Kosinski C, et al. *Trending autoregulatory indices during treatment for traumatic brain injury.* Journal of Clinical Monitoring and Computing, 2016.
- **Hospital Clínic de Barcelona SICU Signals v1.0.0** — Creative Commons Attribution 4.0 International (`CC BY 4.0`).

All datasets are hosted via PhysioNet (Goldberger A, et al. *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.* Circulation, 2000).

## Disclaimer

ICPig is released strictly for **academic research and educational purposes**. It is not a cleared or approved medical device and must not be used for clinical diagnosis, monitoring, or patient care.
