---
title: ICPig
emoji: 🧠
colorFrom: gray
colorTo: yellow
sdk: static
pinned: false
license: apache-2.0
short_description: Intracranial pressure forecasting in the browser
---

# ICPig — Client-Side Intracranial Pressure Forecasting

Forecasts intracranial pressure (ICP) one hour ahead (plus 15/30/60-minute intracranial hypertension `≥ 20 mmHg` risk) from up to 48 hours of bedside ICU vitals. The model (`icpig-1m-small-p12`, 13.0M parameters, 15.1 MB INT8 Opset-17 ONNX) runs **100% locally in your browser** via `onnxruntime-web`; nothing is ever sent to a server.

> **Repository:** [thepiglab/icpig](https://github.com/thepiglab/icpig) — full training, distillation, evaluation, and portable HPC/SLURM workflows.

## Active Browser Model (`model/icpig_1m_small_p12_xcad_int8.onnx`)

| Metric | US MIMIC-III Test (7,644 win) | EU Barcelona SICU (1,658 win) | Zero-Shot US MIMIC-IV (1,164 win) | Zero-Shot US CHARIS TBI (5,547 win) |
| :--- | :---: | :---: | :---: | :---: |
| **CRPS (FP32 / INT8)** | `1.3626` | **`1.5181` / `1.5216`** *(All-Time 1m WR!)* | `1.2400` | `2.6914` / `2.6940` |
| **MAE (mmHg)** | `2.1459` | **`2.2735` / `2.2784`** | `1.8835` | `4.1304` / `4.1435` |
| **IH ≥ 20 AUROC (30m)** | `0.9696` | `0.9631` / `0.9627` | `0.9864` | `0.9645` / `0.9639` |

*Distilled from Amazon Chronos-3-Large (1.51B, Apache-2.0) with 2nd-order SOAP + matched-mask 21-quantile KD + FreDF + onset ranking. 35 pure Opset-17 ops, ~21 ms single-thread CPU latency.*

## Swapping the model

Drop any `.onnx` export produced by `icpig.models.distill_onnx` matching the 1-minute contract (`icp_vals`, `icp_mask`, `cov_vals`, `cov_mask`, `last_icp` → `q21`, `q7`, `ih_probs`) into `model/` and update `model/model.json`.

## Data

`data/samples.json` is built by `scripts/build_space_data.py` strictly from two openly redistributable PhysioNet datasets, resampled to one value per minute (no credentialed MIMIC data is redistributed):

- **CHARIS Database v1.0.0**, Open Data Commons Attribution License v1.0 (`ODC-By 1.0`).
  Kim N, et al. *Trending autoregulatory indices during treatment for traumatic brain injury.* J Clin Monit Comput, 2016.
- **Hospital Clínic de Barcelona SICU Signals v1.0.0**, Creative Commons Attribution 4.0 (`CC BY 4.0`).

Both via PhysioNet (Goldberger A, et al. *Circulation*, 2000). Research demo only — not a medical device.
