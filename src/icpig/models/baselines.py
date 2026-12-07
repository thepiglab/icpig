"""Non-neural baselines (Persistence, DampedTrend, Ridge) and GBDTs (LightGBM, CatBoost, XGBoost)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..dataset import ICPWindowDataset
from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, N_QUANTILES, QUANTILES


def extract_tabular_features(ds: ICPWindowDataset, n_jobs: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract rich causal neuro-ICU tabular features for all windows in ds.

    Returns: X [N, F], y_true [N, H], last_icp [N], pids [N]
    """
    n = len(ds)
    series = ds.series
    offsets = ds.offsets
    windows = ds.windows
    ctx_len = ds.ctx_len
    hor_len = ds.hor_len
    ch_idx = ds.ch_idx
    n_ch = len(ch_idx)

    # Precompute feature count:
    # For ICP (ch0): exact lags [1,2,3,5,10,15,30,60,90,120], plus multi-scale stats over [5,15,30,60,120]
    #   (mean, std, min, max, p90, p10, slope, frac>=15, frac>=20, obs_frac)
    # For each other channel: last, mean_15, mean_60, std_30, slope_30, obs_frac_30 (6 feats/ch)
    # Plus cross-channel interactions: last_cpp, min_cpp_30, mean_prx_30, max_prx_30, icp_accel
    lags = [1, 2, 3, 5, 10, 15, 30, 60, 90, 120]
    scales = [5, 15, 30, 60, 120]
    n_feats = len(lags) + len(scales) * 10 + (n_ch - 1) * 6 + 6

    X = np.full((n, n_feats), np.nan, dtype=np.float32)
    Y = np.full((n, hor_len), np.nan, dtype=np.float32)
    last_icp = np.zeros(n, dtype=np.float32)
    pids = windows[:, 2].copy()

    def _fill_chunk(sl: tuple[int, int]) -> None:
        s0, s1 = sl
        for i in range(s0, s1):
            r_idx, anc, _ = int(windows[i, 0]), int(windows[i, 1]), int(windows[i, 2])
            off = int(offsets[r_idx])
            c_start = anc - ctx_len
            if c_start >= 0:
                ctx = series[off + c_start : off + anc, :][:, ch_idx]
            else:
                ctx = np.full((ctx_len, n_ch), np.nan, dtype=np.float32)
                ctx[-c_start:] = series[off : off + anc, :][:, ch_idx]
            Y[i] = series[off + anc : off + anc + hor_len, 0]
            licp = float(series[off + anc - 1, 0])
            last_icp[i] = licp

            f = X[i]
            p = 0
            icp = ctx[:, 0]
            # 1. Exact ICP lags (relative to licp for lag>1)
            for lg in lags:
                if lg <= ctx_len:
                    v = icp[-lg]
                    f[p] = v if lg == 1 else (v - licp if np.isfinite(v) else np.nan)
                p += 1
            # 2. Multi-scale ICP stats
            for sc in scales:
                w = icp[-min(sc, ctx_len) :]
                ok = np.isfinite(w)
                cnt = ok.sum()
                f[p + 9] = cnt / len(w)
                if cnt >= 1:
                    wv = w[ok]
                    f[p] = np.mean(wv) - licp
                    f[p + 1] = np.std(wv)
                    f[p + 2] = np.min(wv) - licp
                    f[p + 3] = np.max(wv) - licp
                    f[p + 4] = np.percentile(wv, 90) - licp
                    f[p + 5] = np.percentile(wv, 10) - licp
                    f[p + 7] = float((wv >= 15.0).mean())
                    f[p + 8] = float((wv >= 20.0).mean())
                    if cnt >= 2:
                        idx_ok = np.where(ok)[0].astype(np.float32)
                        t_c = idx_ok - idx_ok.mean()
                        denom = float((t_c * t_c).sum())
                        if denom > 1e-3:
                            f[p + 6] = float(((t_c * (wv - wv.mean())).sum()) / denom)
                p += 10
            # 3. Other channels
            for c in range(1, n_ch):
                col = ctx[:, c]
                w30 = col[-min(30, ctx_len) :]
                ok30 = np.isfinite(w30)
                f[p + 5] = ok30.mean()
                if ok30.any():
                    wv = w30[ok30]
                    f[p] = wv[-1]
                    f[p + 3] = np.std(wv)
                    if ok30.sum() >= 2:
                        idx_ok = np.where(ok30)[0].astype(np.float32)
                        t_c = idx_ok - idx_ok.mean()
                        denom = float((t_c * t_c).sum())
                        if denom > 1e-3:
                            f[p + 4] = float(((t_c * (wv - wv.mean())).sum()) / denom)
                w15 = col[-min(15, ctx_len) :]
                ok15 = np.isfinite(w15)
                if ok15.any():
                    f[p + 1] = np.mean(w15[ok15])
                w60 = col[-min(60, ctx_len) :]
                ok60 = np.isfinite(w60)
                if ok60.any():
                    f[p + 2] = np.mean(w60[ok60])
                p += 6
            # 4. Extra global clinical anchors
            f[p] = licp
            f[p + 1] = float(licp >= 15.0)
            f[p + 2] = float(licp >= 20.0)
            # Acceleration: short slope - medium slope
            if np.isfinite(f[len(lags) + 6]) and np.isfinite(f[len(lags) + 26]):
                f[p + 3] = f[len(lags) + 6] - f[len(lags) + 26]
            # Deviation from 2-hour mean
            if np.isfinite(f[len(lags) + 40]):
                f[p + 4] = -f[len(lags) + 40]  # licp - mean_120
            # Distance to 20 mmHg threshold
            f[p + 5] = licp - 20.0

    # ThreadPool works nicely with numpy slices and avoids huge pickle overhead
    chunk = max(500, n // max(1, n_jobs))
    slices = [(i, min(n, i + chunk)) for i in range(0, n, chunk)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_jobs, len(slices))) as ex:
        list(ex.map(_fill_chunk, slices))
    return X, Y, last_icp, pids


def run_statistical_baselines(store_dir: Path, out_dir: Path) -> None:
    """Evaluate Persistence + empirical quantiles, DampedTrend/EWMA, and Multivariate Ridge."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_tr = ICPWindowDataset(store_dir, "train", mode="multivar", max_windows=120_000)
    X_tr, Y_tr, l_tr, _ = extract_tabular_features(ds_tr, n_jobs=16)

    # Empirical residual quantiles for Persistence across horizon [H, Q]
    res_tr = Y_tr - l_tr[:, None]
    emp_q = np.zeros((Y_tr.shape[1], N_QUANTILES), dtype=np.float32)
    for h in range(Y_tr.shape[1]):
        ok = np.isfinite(res_tr[:, h])
        emp_q[h] = np.percentile(res_tr[ok, h], QUANTILES * 100.0) if ok.sum() > 20 else 0.0

    # Ridge on mean-imputed standardized tabular features (predicting horizon deltas)
    from sklearn.linear_model import Ridge
    med_f = np.nanmedian(X_tr, axis=0)
    med_f = np.where(np.isfinite(med_f), med_f, 0.0)
    sd_f = np.nanstd(X_tr, axis=0)
    sd_f = np.where(np.isfinite(sd_f) & (sd_f > 1e-4), sd_f, 1.0)

    def _imp(X: np.ndarray) -> np.ndarray:
        return np.clip(np.where(np.isfinite(X), (X - med_f) / sd_f, 0.0), -10.0, 10.0)

    X_tr_i = _imp(X_tr)
    # Fit Ridge at horizon knots and linearly interpolate to all H steps
    H_tr = Y_tr.shape[1]
    knots = [0, 2, 4, 9, 14, 19, 29, 44, 59] if H_tr == 60 else [0, 5, 11, 29, 59, 89, 119, 149, H_tr - 1]
    ridge_models = []
    ridge_res_q = np.zeros((len(knots), N_QUANTILES), dtype=np.float32)
    for ki, h in enumerate(knots):
        ok = np.isfinite(res_tr[:, h])
        m = Ridge(alpha=500.0)
        m.fit(X_tr_i[ok], res_tr[ok, h])
        pred_tr = m.predict(X_tr_i[ok])
        ridge_res_q[ki] = np.percentile(res_tr[ok, h] - pred_tr, QUANTILES * 100.0)
        ridge_models.append(m)

    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    all_metrics: dict[str, dict[str, Any]] = {"persistence": {}, "damped_trend": {}, "multivar_ridge": {}}

    for sp in eval_splits:
        ds = ICPWindowDataset(store_dir, sp, mode="multivar")
        if len(ds) == 0:
            continue
        X, Y, licp, pids = extract_tabular_features(ds, n_jobs=16)
        N, H = Y.shape

        # 1. Persistence + train empirical residual quantiles
        q_pers = licp[:, None, None] + emp_q[None, :, :]
        all_metrics["persistence"][sp] = evaluate_forecasts(Y, q_pers, licp, pids)
        np.savez_compressed(out_dir / f"preds_persistence_{sp}.npz", y_q=q_pers.astype(np.float32))

        # 2. Damped local linear trend (15-min slope damped exponentially tau=12 min + mean reversion toward 2h mean)
        slope15 = np.where(np.isfinite(X[:, 10 + 16]), X[:, 10 + 16], 0.0)  # slope of 15-min window
        mean120_diff = np.where(np.isfinite(X[:, 10 + 40]), X[:, 10 + 40], 0.0)  # mean_120 - licp
        t_arr = np.arange(1, H + 1, dtype=np.float32)[None, :]
        # Damped drift + slow mean reversion
        trend = np.clip(slope15, -0.5, 0.5)[:, None] * 10.0 * (1.0 - np.exp(-t_arr / 10.0))
        rev = 0.25 * mean120_diff[:, None] * (1.0 - np.exp(-t_arr / 45.0))
        med_dt = licp[:, None] + trend + rev
        q_dt = med_dt[:, :, None] + (emp_q - emp_q[:, 3:4])[None, :, :]
        all_metrics["damped_trend"][sp] = evaluate_forecasts(Y, q_dt, licp, pids)
        np.savez_compressed(out_dir / f"preds_damped_trend_{sp}.npz", y_q=q_dt.astype(np.float32))

        # 3. Multivariate Ridge
        Xi = _imp(X)
        knot_q = np.zeros((N, len(knots), N_QUANTILES), dtype=np.float32)
        for ki, m in enumerate(ridge_models):
            pm = m.predict(Xi).astype(np.float32)
            knot_q[:, ki, :] = licp[:, None] + pm[:, None] + ridge_res_q[ki][None, :]
        # Linearly interpolate knots -> H
        h_grid = np.arange(H, dtype=np.float32)
        k_grid = np.array(knots, dtype=np.float32)
        q_ridge = np.zeros((N, H, N_QUANTILES), dtype=np.float32)
        for q_i in range(N_QUANTILES):
            for n_i in range(N):
                q_ridge[n_i, :, q_i] = np.interp(h_grid, k_grid, knot_q[n_i, :, q_i])
        all_metrics["multivar_ridge"][sp] = evaluate_forecasts(Y, q_ridge, licp, pids)
        np.savez_compressed(out_dir / f"preds_multivar_ridge_{sp}.npz", y_q=q_ridge.astype(np.float32))

    for name, m in all_metrics.items():
        save_eval_report(out_dir / f"metrics_{name}.json", m)
        print(f"=== {name} ===", flush=True)
        for sp, d in m.items():
            print(f"  {sp}: MAE={d.get('mae_all')} CRPS={d.get('crps_all')} Skill={d.get('skill_all')} IH20_30m_AUC={d.get('auroc_ih20_30m')} OnsetIH20_30m={d.get('onset_auroc_ih20_30m')}", flush=True)


def run_gbdt(store_dir: Path, out_dir: Path, family: str = "lightgbm", n_threads: int = 32, max_train: int = 180_000) -> None:
    """Train Multi-Horizon Quantile + Clinical IH GBDT (LightGBM, CatBoost, or XGBoost)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds_tr = ICPWindowDataset(store_dir, "train", mode="multivar", max_windows=max_train, seed=42)
    ds_va = ICPWindowDataset(store_dir, "val", mode="multivar")
    X_tr, Y_tr, l_tr, _ = extract_tabular_features(ds_tr, n_jobs=min(32, n_threads))
    X_va, Y_va, l_va, _ = extract_tabular_features(ds_va, n_jobs=min(32, n_threads))

    res_tr = Y_tr - l_tr[:, None]
    res_va = Y_va - l_va[:, None]

    # Train quantile models at 9 strategic horizon knots and interpolate smoothly to all H steps
    H_tr = Y_tr.shape[1]
    knots = [0, 2, 4, 9, 14, 19, 29, 44, 59] if H_tr == 60 else [0, 5, 11, 29, 59, 89, 119, 149, H_tr - 1]
    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    eval_data = {}
    for sp in eval_splits:
        ds = ICPWindowDataset(store_dir, sp, mode="multivar")
        if len(ds) > 0:
            eval_data[sp] = extract_tabular_features(ds, n_jobs=min(32, n_threads))

    knot_preds = {sp: np.zeros((len(eval_data[sp][0]), len(knots), N_QUANTILES), dtype=np.float32) for sp in eval_data}
    ih_preds = {sp: {} for sp in eval_data}

    print(f"[{family}] X_tr={X_tr.shape} X_va={X_va.shape} fitting {len(knots)} knots x {N_QUANTILES} quantiles...", flush=True)

    if family == "lightgbm":
        import lightgbm as lgb

        for ki, h in enumerate(knots):
            ok_tr = np.isfinite(res_tr[:, h])
            ok_va = np.isfinite(res_va[:, h])
            for qi, q_alpha in enumerate(QUANTILES):
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=float(q_alpha),
                    n_estimators=900,
                    learning_rate=0.04,
                    num_leaves=63,
                    min_child_samples=80,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    n_jobs=n_threads,
                    random_state=42 + ki * 10 + qi,
                    verbose=-1,
                )
                model.fit(
                    X_tr[ok_tr],
                    res_tr[ok_tr, h],
                    eval_set=[(X_va[ok_va], res_va[ok_va, h])],
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
                for sp, (Xs, _, ls, _) in eval_data.items():
                    knot_preds[sp][:, ki, qi] = ls + model.predict(Xs).astype(np.float32)
            print(f"  [lgb] knot h={h+1}m done ({time.time()-t0:.1f}s)", flush=True)

        # Dedicated IH crisis classifiers (IH>=15 and IH>=20 at 15/30/60m)
        for thr in IH_THRESHOLDS:
            t_int = int(thr)
            for h in IH_HORIZONS:
                min_s = 3 if h <= 15 else 5
                ok_tr = np.isfinite(Y_tr[:, :h]).sum(axis=1) >= max(3, h // 3)
                y_tr_b = ((Y_tr[ok_tr, :h] >= thr) & np.isfinite(Y_tr[ok_tr, :h])).sum(axis=1) >= min_s
                ok_va = np.isfinite(Y_va[:, :h]).sum(axis=1) >= max(3, h // 3)
                y_va_b = ((Y_va[ok_va, :h] >= thr) & np.isfinite(Y_va[ok_va, :h])).sum(axis=1) >= min_s
                clf = lgb.LGBMClassifier(
                    n_estimators=800,
                    learning_rate=0.03,
                    num_leaves=63,
                    min_child_samples=80,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    n_jobs=n_threads,
                    random_state=100 + t_int + h,
                    verbose=-1,
                )
                clf.fit(
                    X_tr[ok_tr], y_tr_b.astype(np.int32),
                    eval_set=[(X_va[ok_va], y_va_b.astype(np.int32))],
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
                key = f"ih{t_int}_{h}m"
                for sp, (Xs, _, _, _) in eval_data.items():
                    ih_preds[sp][key] = clf.predict_proba(Xs)[:, 1].astype(np.float32)

    elif family == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        q_str = ",".join(f"{q:.2f}" for q in QUANTILES)
        for ki, h in enumerate(knots):
            ok_tr = np.isfinite(res_tr[:, h])
            ok_va = np.isfinite(res_va[:, h])
            model = CatBoostRegressor(
                loss_function=f"MultiQuantile:alpha={q_str}",
                iterations=1400,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=5.0,
                random_seed=42 + ki,
                thread_count=n_threads,
                verbose=False,
            )
            model.fit(X_tr[ok_tr], res_tr[ok_tr, h], eval_set=(X_va[ok_va], res_va[ok_va, h]), early_stopping_rounds=50)
            for sp, (Xs, _, ls, _) in eval_data.items():
                p = model.predict(Xs).astype(np.float32)  # [N, Q]
                knot_preds[sp][:, ki, :] = ls[:, None] + p
            print(f"  [catboost] knot h={h+1}m done ({time.time()-t0:.1f}s)", flush=True)

        for thr in IH_THRESHOLDS:
            t_int = int(thr)
            for h in IH_HORIZONS:
                min_s = 3 if h <= 15 else 5
                ok_tr = np.isfinite(Y_tr[:, :h]).sum(axis=1) >= max(3, h // 3)
                y_tr_b = ((Y_tr[ok_tr, :h] >= thr) & np.isfinite(Y_tr[ok_tr, :h])).sum(axis=1) >= min_s
                ok_va = np.isfinite(Y_va[:, :h]).sum(axis=1) >= max(3, h // 3)
                y_va_b = ((Y_va[ok_va, :h] >= thr) & np.isfinite(Y_va[ok_va, :h])).sum(axis=1) >= min_s
                clf = CatBoostClassifier(
                    iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
                    random_seed=100 + t_int + h, thread_count=n_threads, verbose=False,
                )
                clf.fit(X_tr[ok_tr], y_tr_b.astype(np.int32), eval_set=(X_va[ok_va], y_va_b.astype(np.int32)), early_stopping_rounds=50)
                key = f"ih{t_int}_{h}m"
                for sp, (Xs, _, _, _) in eval_data.items():
                    ih_preds[sp][key] = clf.predict_proba(Xs)[:, 1].astype(np.float32)

    elif family == "xgboost":
        import xgboost as xgb
        import torch
        use_gpu = torch.cuda.is_available()
        dev = "cuda" if use_gpu else "cpu"
        for ki, h in enumerate(knots):
            ok_tr = np.isfinite(res_tr[:, h])
            ok_va = np.isfinite(res_va[:, h])
            model = xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=QUANTILES.tolist(),
                n_estimators=1000,
                learning_rate=0.04,
                max_depth=6,
                min_child_weight=50,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                tree_method="hist",
                device=dev,
                n_jobs=n_threads,
                early_stopping_rounds=40,
                random_state=42 + ki,
            )
            model.fit(X_tr[ok_tr], res_tr[ok_tr, h], eval_set=[(X_va[ok_va], res_va[ok_va, h])], verbose=False)
            for sp, (Xs, _, ls, _) in eval_data.items():
                p = model.predict(Xs).astype(np.float32)
                knot_preds[sp][:, ki, :] = ls[:, None] + p
            print(f"  [xgboost] knot h={h+1}m done ({time.time()-t0:.1f}s)", flush=True)

        for thr in IH_THRESHOLDS:
            t_int = int(thr)
            for h in IH_HORIZONS:
                min_s = 3 if h <= 15 else 5
                ok_tr = np.isfinite(Y_tr[:, :h]).sum(axis=1) >= max(3, h // 3)
                y_tr_b = ((Y_tr[ok_tr, :h] >= thr) & np.isfinite(Y_tr[ok_tr, :h])).sum(axis=1) >= min_s
                ok_va = np.isfinite(Y_va[:, :h]).sum(axis=1) >= max(3, h // 3)
                y_va_b = ((Y_va[ok_va, :h] >= thr) & np.isfinite(Y_va[ok_va, :h])).sum(axis=1) >= min_s
                clf = xgb.XGBClassifier(
                    n_estimators=800, learning_rate=0.03, max_depth=6, min_child_weight=50,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                    tree_method="hist", device=dev, n_jobs=n_threads, early_stopping_rounds=40,
                    eval_metric="logloss", random_state=100 + t_int + h,
                )
                clf.fit(X_tr[ok_tr], y_tr_b.astype(np.int32), eval_set=[(X_va[ok_va], y_va_b.astype(np.int32))], verbose=False)
                key = f"ih{t_int}_{h}m"
                for sp, (Xs, _, _, _) in eval_data.items():
                    ih_preds[sp][key] = clf.predict_proba(Xs)[:, 1].astype(np.float32)
    else:
        raise ValueError(f"Unknown GBDT family: {family}")

    # Interpolate knots -> full H_tr horizon and evaluate
    h_grid = np.arange(H_tr, dtype=np.float32)
    k_grid = np.array(knots, dtype=np.float32)
    metrics = {}
    for sp, (_, Ys, ls, pids) in eval_data.items():
        N = len(Ys)
        q_full = np.zeros((N, H_tr, N_QUANTILES), dtype=np.float32)
        kp = np.sort(knot_preds[sp], axis=-1)
        for q_i in range(N_QUANTILES):
            # Vectorized piecewise linear interpolation along knot axis
            for k in range(len(knots) - 1):
                h0, h1 = knots[k], knots[k + 1]
                w = (np.arange(h0, h1 + 1, dtype=np.float32) - h0) / max(1, h1 - h0)
                q_full[:, h0 : h1 + 1, q_i] = kp[:, k : k + 1, q_i] * (1.0 - w[None, :]) + kp[:, k + 1 : k + 2, q_i] * w[None, :]
        q_full = np.sort(q_full, axis=-1)
        ih_p = ih_preds[sp] if H_tr == 60 else None
        metrics[sp] = evaluate_forecasts(Ys, q_full, ls, pids, ih_probs=ih_p)
        save_dict = {"y_q": q_full}
        if ih_p:
            save_dict.update({f"ih_{k}": v for k, v in ih_p.items()})
        np.savez_compressed(out_dir / f"preds_{family}_{sp}.npz", **save_dict)
        d = metrics[sp]
        print(f"  [{family}] {sp}: MAE={d.get('mae_all')} CRPS={d.get('crps_all')} Skill={d.get('skill_all')} IH20_30m={d.get('auroc_ih20_30m')} OnsetIH20_30m={d.get('onset_auroc_ih20_30m')}", flush=True)

    save_eval_report(out_dir / f"metrics_{family}.json", metrics)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=["stat", "lightgbm", "catboost", "xgboost"], required=True)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    ap.add_argument("--max-train", type=int, default=180000)
    args = ap.parse_args()
    if args.kind == "stat":
        run_statistical_baselines(Path(args.store), Path(args.out))
    else:
        run_gbdt(Path(args.store), Path(args.out), family=args.kind, n_threads=args.threads, max_train=args.max_train)


if __name__ == "__main__":
    main()
