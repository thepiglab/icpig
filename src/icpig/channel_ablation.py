"""Test-Time Physiological Channel Attribution / Ablation Study.

Quantifies the exact causal physiological value of arterial blood pressure (ABP), cerebral perfusion pressure (CPP),
heart rate / respiration / SpO2, and cerebrovascular autoregulation (PRx / ICP_std) by masking covariate subsets
to NaN at inference time on our trained Timestral-123M and NeuroJEPA-v2 Champions (zero retraining, apples-to-apples!).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .metrics import evaluate_forecasts, save_eval_report
from .models.neurojepa import NeuroJEPAForecaster
from .models.timestral_models import RawICPWindowDataset, TIMESTRAL_COV_IDX, TimestralNativeFT
from .schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS

# Positions inside cov_ctx corresponding to TIMESTRAL_COV_IDX = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]:
#   0: ABPMean, 1: ABPSys, 2: ABPDias, 3: HR, 4: RESP, 5: SpO2, 6: CVP, 7: CPP, 8: PRx10, 9: ICP_std10
ABLATION_GROUPS: dict[str, list[int]] = {
    "full_multivariate": [],
    "drop_abp_only": [0, 1, 2],
    "drop_cpp_only": [7],
    "drop_abp_and_cpp": [0, 1, 2, 7],
    "drop_cardiopulm_hr_resp_spo2": [3, 4, 5],
    "drop_cvp": [6],
    "drop_autoreg_prx_icpstd": [8, 9],
    "icp_only_no_covariates": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
}


@torch.inference_mode()
def eval_ablated(
    model_kind: str,
    net: torch.nn.Module,
    ds: RawICPWindowDataset,
    drop_positions: list[int],
    batch_size: int,
    dev: torch.device,
) -> dict[str, Any]:
    net.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    q7s, ihs, ys, licps, pids = [], [], [], [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(dev)
        cov = batch["cov_ctx"].to(dev).clone()
        if drop_positions and cov.shape[1] > 0:
            valid_pos = [p for p in drop_positions if p < cov.shape[1]]
            if valid_pos:
                cov[:, valid_pos, :] = float("nan")
        licp = batch["last_icp"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            if model_kind == "timestral":
                _, q7, ih_log = net(icp, cov, licp)
            else:
                _, q7, ih_log = net.forward_forecast(icp, cov, licp, scale_drop_p=1.0)
        q7s.append(np.sort(q7.float().cpu().numpy(), axis=-1))
        ihs.append(torch.sigmoid(ih_log.float()).cpu().numpy())
        ym = batch["y_mask"].numpy().astype(bool)
        ys.append(np.where(ym, batch["y"].numpy(), np.nan))
        licps.append(batch["last_icp"].numpy())
        pids.append(batch["pid"].numpy())
    y_q = np.concatenate(q7s, axis=0)
    ih_arr = np.concatenate(ihs, axis=0)
    ih_dict = {}
    pos = 0
    for thr in IH_THRESHOLDS:
        for h in IH_HORIZONS:
            ih_dict[f"ih{int(thr)}_{h}m"] = ih_arr[:, pos]
            pos += 1
    return evaluate_forecasts(np.concatenate(ys), y_q, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict)


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ts-ckpt", required=True)
    ap.add_argument("--ts-model", default="mistralai/Timestral-123M")
    ap.add_argument("--jepa-ckpt", default="")
    ap.add_argument("--ctx-len", type=int, default=1536)
    args = ap.parse_args()

    from timestral import load_model

    store_dir = Path(args.store)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results: dict[str, Any] = {"ablation_groups": ABLATION_GROUPS, "models": {}}

    # 1. Timestral-123M Champion
    print(f"[ChannelAblation] Loading Timestral {args.ts_ckpt}", flush=True)
    base = load_model(args.ts_model, device="cpu", dtype=torch.float32, local_files_only=True)
    ts_net = TimestralNativeFT(base, cov_mode="joint", hor_len=HORIZON_LEN).to(dev)
    ts_net.load_state_dict(torch.load(args.ts_ckpt, map_location=dev, weights_only=False)["state_dict"])
    ts_net.model.transformer.rope.rebuild_inv_freq()

    results["models"]["timestral_123m_champ"] = {}
    for sp in ("test", "test_barcelona"):
        ds = RawICPWindowDataset(store_dir, sp, ctx_len=args.ctx_len, hor_len=HORIZON_LEN)
        results["models"]["timestral_123m_champ"][sp] = {}
        for gname, dpos in ABLATION_GROUPS.items():
            m = eval_ablated("timestral", ts_net, ds, dpos, batch_size=16, dev=dev)
            results["models"]["timestral_123m_champ"][sp][gname] = {
                "mae_all": m["mae_all"], "crps_all": m["crps_all"],
                "auroc_ih20_30m": m.get("auroc_ih20_30m"),
                "onset_auroc_ih20_30m": m.get("onset_auroc_ih20_30m"),
            }
            print(f"  [TS {sp}] {gname:30s}: MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} OnsetIH20={m.get('onset_auroc_ih20_30m')}", flush=True)
    del ts_net
    torch.cuda.empty_cache()

    # 2. NeuroJEPA-v2 ShiftInv Champion
    if args.jepa_ckpt and Path(args.jepa_ckpt).exists():
        print(f"[ChannelAblation] Loading NeuroJEPA-v2 {args.jepa_ckpt}", flush=True)
        ds_probe = RawICPWindowDataset(store_dir, "test", ctx_len=args.ctx_len, hor_len=HORIZON_LEN)
        n_vars = 1 + len(ds_probe.cov_idx)
        jnet = NeuroJEPAForecaster(
            n_vars=n_vars, ctx_len=args.ctx_len, hor_len=HORIZON_LEN,
            patch_size=16, d_model=384, n_layers=8, n_heads=6, d_pred=256, pred_layers=4,
            dropout=0.10, attn_type="full",
        ).to(dev)
        jnet.load_state_dict(torch.load(args.jepa_ckpt, map_location=dev, weights_only=False)["state_dict"])
        results["models"]["neurojepa2_full2d_shiftinv"] = {}
        for sp in ("test", "test_barcelona"):
            ds = RawICPWindowDataset(store_dir, sp, ctx_len=args.ctx_len, hor_len=HORIZON_LEN)
            results["models"]["neurojepa2_full2d_shiftinv"][sp] = {}
            for gname, dpos in ABLATION_GROUPS.items():
                m = eval_ablated("neurojepa", jnet, ds, dpos, batch_size=96, dev=dev)
                results["models"]["neurojepa2_full2d_shiftinv"][sp][gname] = {
                    "mae_all": m["mae_all"], "crps_all": m["crps_all"],
                    "auroc_ih20_30m": m.get("auroc_ih20_30m"),
                    "onset_auroc_ih20_30m": m.get("onset_auroc_ih20_30m"),
                }
                print(f"  [JEPA {sp}] {gname:30s}: MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} OnsetIH20={m.get('onset_auroc_ih20_30m')}", flush=True)

    save_eval_report(out_dir / "channel_ablation.json", results)
    print("Saved channel ablation report to", out_dir / "channel_ablation.json", flush=True)


if __name__ == "__main__":
    main()
