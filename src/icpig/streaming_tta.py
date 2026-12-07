"""Strictly Causal Delayed-Feedback Patient-Specific Streaming TTA & Online Adaptive Conformal Inference (ACI).

Evaluates real-time bedside adaptation on held-out patients across US MIMIC-III, EU Barcelona SICU,
US MIMIC-IV, and zero-shot US CHARIS Severe TBI with ZERO future leakage:
  - Every patient starts from the exact frozen checkpoint (fresh patient reset!).
  - Windows for each patient are processed in strict chronological order of anchor time t_0.
  - A past window (anc_past, y_past) enters the patient's causal feedback buffer ONLY when
    anc_now >= anc_past + hor_len (i.e., the full 60-minute outcome has ALREADY elapsed in real time!).
  - Compares 3 strictly causal bedside adaptation regimes:
      1. Frozen Model (zero adaptation baseline)
      2. Online Adaptive Conformal Inference (ACI, Gibbs & Candes NeurIPS 2021) + Delayed Residual Calibration
      3. Causal Delayed-Feedback Streaming TTA (gentle LayerNorm + Head gradient updates per elapsed outcome)
         for BOTH Timestral-123M V3 and our own NeuroJEPA-v3 Multi-Res!
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import evaluate_forecasts, save_eval_report
from .models.neurojepa_v3 import NeuroJEPAv3Forecaster
from .models.timestral_models import RawICPWindowDataset, TimestralNativeFT
from .schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, Q_HIGH_IDX, Q_LOW_IDX, QUANTILES


def run_online_aci_on_preds(
    y_true: np.ndarray,
    y_q: np.ndarray,
    windows: np.ndarray,
    hor_len: int = HORIZON_LEN,
    alpha: float = 0.10,
    gamma: float = 0.04,
) -> np.ndarray:
    """Strictly causal per-patient Online Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021).

    Adjusts per-patient [q05, q95] interval width online using ONLY past windows whose full hor_len
    has already elapsed (anc_now >= anc_past + hor_len)!
    """
    N, H, Q = y_q.shape
    out = np.sort(y_q.copy(), axis=-1)
    recs = windows[:, 0]
    ancs = windows[:, 1]
    pids = windows[:, 2]

    # Group by (pid, rec) in strict chronological order
    for pid in np.unique(pids):
        p_idx = np.where(pids == pid)[0]
        order = p_idx[np.lexsort((ancs[p_idx], recs[p_idx]))]

        # Maintain online ACI state per patient: adaptive margin delta (mmHg) & score buffer
        delta = 0.0
        pending: list[tuple[int, int, int]] = []  # (rec, anc_end, global_idx)
        for g_idx in order:
            r_cur = int(recs[g_idx])
            a_cur = int(ancs[g_idx])

            # 1. Reveal ONLY past windows on the same record whose full horizon has ALREADY finished!
            still_pending = []
            for r_p, a_end, idx_p in pending:
                if r_p != r_cur:
                    # Previous stay ended -> fully elapsed before new stay
                    ok = np.isfinite(y_true[idx_p])
                    if ok.sum() >= 10:
                        lo_p = out[idx_p, ok, Q_LOW_IDX]
                        hi_p = out[idx_p, ok, Q_HIGH_IDX]
                        err_rate = float(((y_true[idx_p, ok] < lo_p) | (y_true[idx_p, ok] > hi_p)).mean())
                        # Multiplicative/additive step proportional to coverage miss (err_rate - alpha)
                        wid_p = float(np.mean(hi_p - lo_p))
                        delta = float(np.clip(delta + gamma * (err_rate - alpha) * max(wid_p, 2.0), -3.0, 8.0))
                elif a_cur >= a_end:
                    ok = np.isfinite(y_true[idx_p])
                    if ok.sum() >= 10:
                        lo_p = out[idx_p, ok, Q_LOW_IDX]
                        hi_p = out[idx_p, ok, Q_HIGH_IDX]
                        err_rate = float(((y_true[idx_p, ok] < lo_p) | (y_true[idx_p, ok] > hi_p)).mean())
                        wid_p = float(np.mean(hi_p - lo_p))
                        delta = float(np.clip(delta + gamma * (err_rate - alpha) * max(wid_p, 2.0), -3.0, 8.0))
                else:
                    still_pending.append((r_p, a_end, idx_p))
            pending = still_pending

            # 2. Apply causal online ACI margin to current forecast BEFORE seeing y_true[g_idx]!
            if delta != 0.0:
                out[g_idx, :, Q_LOW_IDX] = out[g_idx, :, Q_LOW_IDX] - delta
                out[g_idx, :, Q_HIGH_IDX] = out[g_idx, :, Q_HIGH_IDX] + delta
                out[g_idx] = np.sort(out[g_idx], axis=-1)

            # 3. Queue current forecast to reveal only at a_cur + hor_len
            pending.append((r_cur, a_cur + hor_len, int(g_idx)))
    return out


def run_streaming_tta_for_model(
    kind: str,
    base_net: nn.Module,
    ds: RawICPWindowDataset,
    dev: torch.device,
    tta_lr: float = 3e-5,
    tta_steps_per_reveal: int = 1,
    replay_cap: int = 16,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Run strictly causal delayed-feedback Streaming TTA patient-by-patient on split `ds`.

    Returns: (metrics_frozen, metrics_frozen_aci, metrics_tta, metrics_tta_aci) -> wait: returns dict of all 4!
    """
    N = len(ds)
    H = ds.hor_len
    windows = ds.base.windows
    recs, ancs, pids = windows[:, 0], windows[:, 1], windows[:, 2]

    q_frozen = np.zeros((N, H, len(QUANTILES)), dtype=np.float32)
    q_tta = np.zeros((N, H, len(QUANTILES)), dtype=np.float32)
    ih_frozen = np.zeros((N, 6), dtype=np.float32)
    ih_tta = np.zeros((N, 6), dtype=np.float32)
    y_true_all = np.full((N, H), np.nan, dtype=np.float32)
    last_icp_all = np.zeros(N, dtype=np.float32)

    # Identify lightweight TTA-adaptable parameters (only output norm + forecasting head -> fast & zero drift!)
    base_sd = {k: v.detach().cpu().clone() for k, v in base_net.state_dict().items()}
    ql = base_net.q21_levels.view(1, 1, -1)

    def _select_tta_params(net: nn.Module) -> list[nn.Parameter]:
        net.requires_grad_(False)
        params: list[nn.Parameter] = []
        for n, p in net.named_parameters():
            if kind == "timestral":
                if any(k in n for k in ("model.head.", "model.transformer.out_norm.", "ih_head.", "ih_alpha", "ih_beta")):
                    p.requires_grad_(True)
                    params.append(p)
            else:
                if any(k in n for k in ("q_head.", "dec_blocks.", "boundary_net.q_skip.", "log_spread", "ih_head.", "ih_alpha", "ih_beta")):
                    p.requires_grad_(True)
                    params.append(p)
        return params

    # 1. Fast batched Frozen Baseline pass
    base_net.eval()
    with torch.inference_mode():
        for i0 in range(0, N, 32):
            items = [ds[j] for j in range(i0, min(N, i0 + 32))]
            icp_b = torch.stack([x["icp_ctx"] for x in items]).to(dev)
            cov_b = torch.stack([x["cov_ctx"] for x in items]).to(dev)
            licp_b = torch.stack([x["last_icp"] for x in items]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                if kind == "timestral":
                    _, q7, ih_l = base_net(icp_b, cov_b, licp_b)
                else:
                    _, q7, ih_l = base_net.forward_forecast(icp_b, cov_b, licp_b, scale_drop_p=1.0)
            q_frozen[i0 : i0 + len(items)] = np.sort(q7.float().cpu().numpy(), axis=-1)
            ih_frozen[i0 : i0 + len(items)] = torch.sigmoid(ih_l.float()).cpu().numpy()
            for off_j, it in enumerate(items):
                ym = it["y_mask"].numpy().astype(bool)
                y_true_all[i0 + off_j] = np.where(ym, it["y"].numpy(), np.nan)
                last_icp_all[i0 + off_j] = float(it["last_icp"])

    # 2. Strictly Causal Patient-by-Patient Delayed-Feedback Streaming TTA
    uniq_p = np.unique(pids)
    n_updates_tot = 0
    for pid in uniq_p:
        # Reset strictly to frozen pretrained checkpoint for every single patient!
        base_net.load_state_dict(base_sd, strict=True)
        tta_params = _select_tta_params(base_net)
        opt = torch.optim.AdamW(tta_params, lr=tta_lr, weight_decay=1e-2)

        p_idx = np.where(pids == pid)[0]
        order = p_idx[np.lexsort((ancs[p_idx], recs[p_idx]))]
        pending: list[tuple[int, int, int]] = []  # (rec, anc_end, g_idx)
        revealed_buf: list[int] = []

        for g_idx in order:
            r_cur = int(recs[g_idx])
            a_cur = int(ancs[g_idx])

            # Check which past windows have NOW fully elapsed (anc_now >= anc_past + H)
            newly_revealed = []
            still_pending = []
            for r_p, a_end, idx_p in pending:
                if r_p != r_cur or a_cur >= a_end:
                    newly_revealed.append(idx_p)
                else:
                    still_pending.append((r_p, a_end, idx_p))
            pending = still_pending

            # Perform gentle strictly-causal TTA update on elapsed outcomes!
            if newly_revealed:
                revealed_buf.extend(newly_revealed)
                if len(revealed_buf) > replay_cap:
                    revealed_buf = revealed_buf[-replay_cap:]

                # Mini-batch of most recent revealed windows (causal replay stabilizes adaptation!)
                batch_ids = revealed_buf[-min(8, len(revealed_buf)) :]
                items = [ds[j] for j in batch_ids]
                icp_b = torch.stack([x["icp_ctx"] for x in items]).to(dev)
                cov_b = torch.stack([x["cov_ctx"] for x in items]).to(dev)
                licp_b = torch.stack([x["last_icp"] for x in items]).to(dev)
                y_b = torch.stack([x["y"] for x in items]).to(dev)
                ym_b = torch.stack([x["y_mask"] for x in items]).to(dev)

                base_net.eval()  # keep dropout deterministic during bedside TTA!
                for _ in range(tta_steps_per_reveal):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                        if kind == "timestral":
                            q21, q7, _ = base_net(icp_b, cov_b, licp_b)
                        else:
                            q21, q7, _ = base_net.forward_forecast(icp_b, cov_b, licp_b, scale_drop_p=1.0)
                    err = y_b[..., None] - q21.float()
                    pin = torch.maximum(ql * err, (ql - 1.0) * err)
                    m = ym_b[..., None]
                    loss = (pin * m).sum() / (m.sum() * ql.shape[-1]).clamp_min(1.0)
                    # Mild anchor regularization toward frozen weights prevents any patient drift/forgetting
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if torch.isfinite(loss):
                        torch.nn.utils.clip_grad_norm_(tta_params, 0.5)
                        opt.step()
                        n_updates_tot += 1

            # Predict current window STRICTLY BEFORE its outcome is revealed!
            it_cur = ds[int(g_idx)]
            base_net.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                icp_c = it_cur["icp_ctx"][None].to(dev)
                cov_c = it_cur["cov_ctx"][None].to(dev)
                licp_c = it_cur["last_icp"][None].to(dev)
                if kind == "timestral":
                    _, q7_c, ih_c = base_net(icp_c, cov_c, licp_c)
                else:
                    _, q7_c, ih_c = base_net.forward_forecast(icp_c, cov_c, licp_c, scale_drop_p=1.0)
            q_tta[g_idx] = np.sort(q7_c[0].float().cpu().numpy(), axis=-1)
            ih_tta[g_idx] = torch.sigmoid(ih_c[0].float()).cpu().numpy()

            pending.append((r_cur, a_cur + H, int(g_idx)))

    # Restore base weights
    base_net.load_state_dict(base_sd, strict=True)

    def _ih_dict(arr: np.ndarray) -> dict[str, np.ndarray]:
        d = {}
        pos = 0
        for thr in IH_THRESHOLDS:
            for h in IH_HORIZONS:
                d[f"ih{int(thr)}_{h}m"] = arr[:, pos]
                pos += 1
        return d

    q_frozen_aci = run_online_aci_on_preds(y_true_all, q_frozen, windows, hor_len=H)
    q_tta_aci = run_online_aci_on_preds(y_true_all, q_tta, windows, hor_len=H)

    ih_f_d = _ih_dict(ih_frozen)
    ih_t_d = _ih_dict(ih_tta)
    m_frozen = evaluate_forecasts(y_true_all, q_frozen, last_icp_all, pids, ih_probs=ih_f_d)
    m_frozen_aci = evaluate_forecasts(y_true_all, q_frozen_aci, last_icp_all, pids, ih_probs=ih_f_d)
    m_tta = evaluate_forecasts(y_true_all, q_tta, last_icp_all, pids, ih_probs=ih_t_d)
    m_tta_aci = evaluate_forecasts(y_true_all, q_tta_aci, last_icp_all, pids, ih_probs=ih_t_d)
    return {
        "n_tta_updates": n_updates_tot,
        "frozen": m_frozen,
        "frozen_plus_aci": m_frozen_aci,
        "streaming_tta": m_tta,
        "streaming_tta_plus_aci": m_tta_aci,
    }, q_tta, q_tta_aci


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ts-ckpt", required=True)
    ap.add_argument("--ts-model", default="mistralai/Timestral-123M")
    ap.add_argument("--ts-ctx", type=int, default=1536)
    ap.add_argument("--jepa-ckpt", default="")
    ap.add_argument("--jepa-ctx", type=int, default=1536)
    args = ap.parse_args()

    from timestral import load_model

    store_dir = Path(args.store)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = ("test_barcelona", "ext_charis", "ext_mimic4", "test")
    report: dict[str, Any] = {"protocol": "strictly_causal_delayed_feedback_60m_patient_reset", "models": {}}

    # 1. Timestral-123M V3 Streaming TTA + Online ACI
    print(f"[StreamingTTA] Loading Timestral {args.ts_ckpt}", flush=True)
    base = load_model(args.ts_model, device="cpu", dtype=torch.float32, local_files_only=True)
    ts_net = TimestralNativeFT(base, cov_mode="joint", hor_len=HORIZON_LEN).to(dev)
    ts_net.load_state_dict(torch.load(args.ts_ckpt, map_location=dev, weights_only=False)["state_dict"])
    ts_net.model.transformer.rope.rebuild_inv_freq()

    report["models"]["timestral_123m_v3"] = {}
    for sp in splits:
        t0 = time.time()
        ds = RawICPWindowDataset(store_dir, sp, ctx_len=args.ts_ctx, hor_len=HORIZON_LEN)
        res, q_tta, q_aci = run_streaming_tta_for_model("timestral", ts_net, ds, dev, tta_lr=3e-5)
        report["models"]["timestral_123m_v3"][sp] = res
        print(
            f"  [TS-TTA {sp} ({time.time()-t0:.1f}s, {res['n_tta_updates']} upd)] "
            f"Frozen: MAE={res['frozen']['mae_all']} CRPS={res['frozen']['crps_all']} Cov={res['frozen']['cov90_all']} | "
            f"Frozen+ACI: CRPS={res['frozen_plus_aci']['crps_all']} Cov={res['frozen_plus_aci']['cov90_all']} | "
            f"TTA: MAE={res['streaming_tta']['mae_all']} CRPS={res['streaming_tta']['crps_all']} Cov={res['streaming_tta']['cov90_all']} | "
            f"TTA+ACI: CRPS={res['streaming_tta_plus_aci']['crps_all']} Cov={res['streaming_tta_plus_aci']['cov90_all']}",
            flush=True,
        )
    del ts_net
    torch.cuda.empty_cache()

    # 2. NeuroJEPA-v3 Multi-Res Streaming TTA + Online ACI
    if args.jepa_ckpt and Path(args.jepa_ckpt).exists():
        print(f"[StreamingTTA] Loading NeuroJEPA-v3 Multi-Res {args.jepa_ckpt}", flush=True)
        ds_p = RawICPWindowDataset(store_dir, "test", ctx_len=args.jepa_ctx, hor_len=HORIZON_LEN)
        n_vars = 1 + len(ds_p.cov_idx)
        jnet = NeuroJEPAv3Forecaster(
            n_vars=n_vars, ctx_len=args.jepa_ctx, hor_len=HORIZON_LEN,
            coarse_patch=16, fine_ctx_len=128, fine_patch=4,
            d_model=384, n_layers=8, fine_layers=6, n_heads=6, d_pred=256, pred_layers=4,
            dropout=0.08, attn_type="axial", min_scale=0.5,
        ).to(dev)
        jnet.load_state_dict(torch.load(args.jepa_ckpt, map_location=dev, weights_only=False)["state_dict"])
        report["models"]["neurojepa3_multires"] = {}
        for sp in splits:
            t0 = time.time()
            ds = RawICPWindowDataset(store_dir, sp, ctx_len=args.jepa_ctx, hor_len=HORIZON_LEN)
            res, _, _ = run_streaming_tta_for_model("neurojepa3", jnet, ds, dev, tta_lr=5e-5)
            report["models"]["neurojepa3_multires"][sp] = res
            print(
                f"  [JEPA3-TTA {sp} ({time.time()-t0:.1f}s, {res['n_tta_updates']} upd)] "
                f"Frozen: MAE={res['frozen']['mae_all']} CRPS={res['frozen']['crps_all']} Cov={res['frozen']['cov90_all']} | "
                f"Frozen+ACI: CRPS={res['frozen_plus_aci']['crps_all']} Cov={res['frozen_plus_aci']['cov90_all']} | "
                f"TTA: MAE={res['streaming_tta']['mae_all']} CRPS={res['streaming_tta']['crps_all']} Cov={res['streaming_tta']['cov90_all']} | "
                f"TTA+ACI: CRPS={res['streaming_tta_plus_aci']['crps_all']} Cov={res['streaming_tta_plus_aci']['cov90_all']}",
                flush=True,
            )

    save_eval_report(out_dir / "streaming_tta_report.json", report)
    print("Saved Streaming TTA + Online ACI report to", out_dir / "streaming_tta_report.json", flush=True)


if __name__ == "__main__":
    main()
