"""Unified probabilistic, point, and clinical intracranial hypertension (IH) evaluation metrics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .schema import EVAL_HORIZONS, IH_HORIZONS, IH_THRESHOLDS, Q_HIGH_IDX, Q_LOW_IDX, Q_MEDIAN_IDX, QUANTILES


def pinball_loss(y_true: np.ndarray, y_q: np.ndarray, quantiles: np.ndarray = QUANTILES) -> np.ndarray:
    """Elementwise pinball loss for y_true [N, H] and y_q [N, H, Q] -> [N, H, Q] (NaN where y_true is NaN)."""
    err = y_true[..., None] - y_q
    q = quantiles[None, None, :]
    return np.maximum(q * err, (q - 1.0) * err)


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> tuple[float | None, float | None]:
    ok = np.isfinite(y_bin) & np.isfinite(score)
    if ok.sum() < 20:
        return None, None
    yb = y_bin[ok].astype(np.int32)
    sc = score[ok]
    pos = int(yb.sum())
    if pos == 0 or pos == len(yb):
        return None, None
    return float(roc_auc_score(yb, sc)), float(average_precision_score(yb, sc))


def ih_prob_from_quantiles(y_q: np.ndarray, threshold: float, quantiles: np.ndarray = QUANTILES) -> np.ndarray:
    """Estimate P(ICP >= threshold) at each [N, H] step from predicted quantiles [N, H, Q] via linear interpolation."""
    # P(Y >= thr) = 1 - F(thr), where F(y_q[..., k]) = quantiles[k]
    n, h, nq = y_q.shape
    # Count how many quantiles are below threshold and linearly interpolate
    below = y_q < threshold  # [N, H, Q]
    # Fraction below gives approximate CDF; refine with linear interpolation
    cdf = np.zeros((n, h), dtype=np.float32)
    # Below lowest quantile
    cdf = np.where(threshold <= y_q[..., 0], quantiles[0] * 0.5, cdf)
    # Above highest quantile
    cdf = np.where(threshold >= y_q[..., -1], 1.0 - (1.0 - quantiles[-1]) * 0.5, cdf)
    for k in range(nq - 1):
        q0, q1 = y_q[..., k], y_q[..., k + 1]
        in_bin = (threshold >= q0) & (threshold < q1)
        denom = np.maximum(q1 - q0, 1e-4)
        frac = np.clip((threshold - q0) / denom, 0.0, 1.0)
        val = quantiles[k] + frac * (quantiles[k + 1] - quantiles[k])
        cdf = np.where(in_bin, val, cdf)
    return np.clip(1.0 - cdf, 0.0, 1.0)


def evaluate_forecasts(
    y_true: np.ndarray,
    y_q: np.ndarray,
    last_icp: np.ndarray,
    patient_ids: np.ndarray,
    ih_probs: dict[str, np.ndarray] | None = None,
    quantiles: np.ndarray = QUANTILES,
) -> dict[str, Any]:
    """Compute comprehensive point, probabilistic, patient-macro, and clinical IH early-warning metrics.

    Args:
        y_true: [N, H] true future ICP (mmHg), NaN where missing.
        y_q: [N, H, Q] predicted quantiles (mmHg) aligned with `quantiles`.
        last_icp: [N] last observed ICP at anchor t_0 (mmHg), used for persistence skill & new-onset IH.
        patient_ids: [N] integer or string patient identifier for patient-macro averaging.
        ih_probs: optional dict of direct clinical IH probabilities, e.g. {"ih15_30m": [N], ...}.
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_q = np.asarray(y_q, dtype=np.float32)
    # Enforce non-crossing quantiles cleanly
    y_q = np.sort(y_q, axis=-1)
    y_med = y_q[..., Q_MEDIAN_IDX]
    last_icp = np.asarray(last_icp, dtype=np.float32)
    ok = np.isfinite(y_true)

    res: dict[str, Any] = {
        "n_windows": int(len(y_true)),
        "n_patients": int(len(np.unique(patient_ids))),
    }

    # 1. Overall & per-horizon point + probabilistic metrics
    abs_err = np.abs(y_true - y_med)
    sq_err = (y_true - y_med) ** 2
    pers_err = np.abs(y_true - last_icp[:, None])
    pin = pinball_loss(y_true, y_q, quantiles)  # [N, H, Q]
    crps_elem = 2.0 * np.mean(pin, axis=-1)     # 2 * mean pinball approximates CRPS (mmHg)
    cov90_elem = ((y_true >= y_q[..., Q_LOW_IDX]) & (y_true <= y_q[..., Q_HIGH_IDX])).astype(np.float32)
    wid90_elem = y_q[..., Q_HIGH_IDX] - y_q[..., Q_LOW_IDX]

    def _agg_slice(sl: slice, tag: str) -> None:
        m = ok[:, sl]
        if m.sum() == 0:
            return
        mae = float(abs_err[:, sl][m].mean())
        rmse = float(np.sqrt(sq_err[:, sl][m].mean()))
        pers_mae = float(pers_err[:, sl][m].mean())
        skill = float(1.0 - mae / max(pers_mae, 1e-6))
        crps = float(crps_elem[:, sl][m].mean())
        cov90 = float(cov90_elem[:, sl][m].mean())
        wid90 = float(wid90_elem[:, sl][m].mean())
        res[f"mae_{tag}"] = round(mae, 4)
        res[f"rmse_{tag}"] = round(rmse, 4)
        res[f"pers_mae_{tag}"] = round(pers_mae, 4)
        res[f"skill_{tag}"] = round(skill, 4)
        res[f"crps_{tag}"] = round(crps, 4)
        res[f"cov90_{tag}"] = round(cov90, 4)
        res[f"wid90_{tag}"] = round(wid90, 4)

    _agg_slice(slice(0, y_true.shape[1]), "all")
    for h in EVAL_HORIZONS:
        if h <= y_true.shape[1]:
            _agg_slice(slice(0, h), f"1_{h}m")
            # Point horizon around h (last 3 mins ending at h for robustness against single-min NaNs)
            _agg_slice(slice(max(0, h - 3), h), f"at_{h}m")

    # 2. Patient-macro MAE & CRPS (each patient weighted equally)
    uniq_p = np.unique(patient_ids)
    p_maes, p_crps, p_skills = [], [], []
    for p in uniq_p:
        pm = (patient_ids == p)[:, None] & ok
        if pm.sum() < 10:
            continue
        pm_mae = float(abs_err[pm].mean())
        pm_pers = float(pers_err[pm].mean())
        p_maes.append(pm_mae)
        p_crps.append(float(crps_elem[pm].mean()))
        p_skills.append(1.0 - pm_mae / max(pm_pers, 1e-6))
    if p_maes:
        res["patient_macro_mae"] = round(float(np.mean(p_maes)), 4)
        res["patient_median_mae"] = round(float(np.median(p_maes)), 4)
        res["patient_macro_crps"] = round(float(np.mean(p_crps)), 4)
        res["patient_macro_skill"] = round(float(np.mean(p_skills)), 4)

    # 3. Clinical Intracranial Hypertension (IH) early-warning forecasting
    # Sustained IH in window [0:h]: >= 5 minutes (or >= 3 min for 15m) with ICP >= thr
    ext_ih_h = list(IH_HORIZONS) + ([120, 240] if y_true.shape[1] >= 240 else [])
    for thr in IH_THRESHOLDS:
        t_int = int(thr)
        p_step = ih_prob_from_quantiles(y_q, thr, quantiles)  # [N, H]
        for h in ext_ih_h:
            if h > y_true.shape[1]:
                continue
            yw = y_true[:, :h]
            okw = ok[:, :h]
            valid_win = okw.sum(axis=1) >= max(3, h // 3)
            # Ground truth sustained IH: mean ICP over window >= thr OR >= 5 mins >= thr
            # Use mean >= thr as clean, standard continuous IH burden definition + peak-sustained (>=5m)
            min_sust = 3 if h <= 15 else 5
            gt_sust = ((yw >= thr) & okw).sum(axis=1) >= min_sust
            # Predicted risk score: use direct head if provided, else max/mean probability from quantiles
            key = f"ih{t_int}_{h}m"
            if ih_probs is not None and key in ih_probs:
                score = np.asarray(ih_probs[key], dtype=np.float32)
            else:
                # Smooth top-k probability matches sustained IH very accurately
                ps = np.sort(p_step[:, :h], axis=1)
                score = ps[:, -min_sust:].mean(axis=1)
            auroc, auprc = _safe_auc(gt_sust[valid_win], score[valid_win])
            if auroc is not None:
                res[f"auroc_{key}"] = round(auroc, 4)
                res[f"auprc_{key}"] = round(auprc, 4)
                res[f"prev_{key}"] = round(float(gt_sust[valid_win].mean()), 4)

            # New-onset IH crisis: patient is currently BELOW threshold (last_icp < thr - 1.0)
            onset_mask = valid_win & (last_icp < (thr - 1.0))
            o_auroc, o_auprc = _safe_auc(gt_sust[onset_mask], score[onset_mask])
            if o_auroc is not None:
                res[f"onset_auroc_{key}"] = round(o_auroc, 4)
                res[f"onset_auprc_{key}"] = round(o_auprc, 4)
                res[f"onset_prev_{key}"] = round(float(gt_sust[onset_mask].mean()), 4)

    return res


def save_eval_report(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))
