"""Track C v3: Trans-Atlantic Cross-Continent Non-Invasive 62.5 Hz Raw-Waveform aICP (EU Barcelona <-> US MIMIC-III).

STRICTLY ZERO-ICP INPUT ([ABP, ECG, PLETH, RESP] @ 62.5 Hz = 625 samples per 10s window)!
Evaluates 5 rigorous clinical cross-continent regimes using our Physio-Morphology+PTT GBDT Stack
(LightGBM + CatBoost + XGBoost) + Deep Multi-Scale SE-ResNet1D + Hybrid Multimodal Fusion:
  1. eu_5fold_cv          : EU Barcelona SICU 5-fold session-grouped CV
  2. us_5fold_cv          : US MIMIC-III 5-fold session-grouped CV
  3. zeroshot_us_to_eu    : Trained STRICTLY on US MIMIC-III -> Blind Zero-Shot on EU Barcelona!
  4. zeroshot_eu_to_us    : Trained STRICTLY on EU Barcelona -> Blind Zero-Shot on US MIMIC-III!
  5. joint_transatlantic  : Joint US+EU multi-continent training (strict session-grouped OOF on EU & US!)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .barcelona_waveform_aicp_v2 import WaveformAICPNetV2, _eval_oof, extract_physio_features


def _fit_predict_gbdt(
    F_tr: np.ndarray,
    yn_tr: np.ndarray,
    yf_tr: np.ndarray,
    F_te: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Fit LGBM+CatBoost+XGBoost ensemble on train and predict [N_te, 5] = [now, fut, p15_now, p15_fut, p20_now]."""
    out = np.zeros((len(F_te), 5), dtype=np.float32)
    for col, y_tgt in ((0, yn_tr), (1, yf_tr)):
        m_lgb = lgb.LGBMRegressor(objective="mae", n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.7, min_child_samples=25, reg_alpha=1.0, reg_lambda=2.0, random_state=seed, n_jobs=-1, verbose=-1)
        m_lgb.fit(F_tr, y_tgt)
        m_cat = CatBoostRegressor(loss_function="MAE", iterations=600, learning_rate=0.035, depth=5, l2_leaf_reg=5.0, random_seed=seed, verbose=0)
        m_cat.fit(F_tr, y_tgt)
        m_xgb = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=2.0, random_state=seed, n_jobs=-1)
        m_xgb.fit(F_tr, y_tgt)
        out[:, col] = (m_lgb.predict(F_te) + m_cat.predict(F_te) + m_xgb.predict(F_te)) / 3.0

    for col, y_bin in ((2, (yn_tr >= 15.0).astype(int)), (3, (yf_tr >= 15.0).astype(int)), (4, (yn_tr >= 20.0).astype(int))):
        n_pos = int(y_bin.sum())
        if n_pos < 3 or n_pos > len(y_bin) - 3:
            out[:, col] = float(y_bin.mean())
            continue
        spw = min(max(float(((y_bin == 0).sum() + 1) / (n_pos + 1)), 1.0), 8.0)
        c_lgb = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.025, num_leaves=23, subsample=0.8, colsample_bytree=0.65, min_child_samples=25, reg_alpha=1.5, reg_lambda=3.0, scale_pos_weight=spw, random_state=seed, n_jobs=-1, verbose=-1)
        c_lgb.fit(F_tr, y_bin)
        c_cat = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=6.0, auto_class_weights="Balanced", random_seed=seed, verbose=0)
        c_cat.fit(F_tr, y_bin)
        c_xgb = xgb.XGBClassifier(n_estimators=500, learning_rate=0.025, max_depth=4, subsample=0.8, colsample_bytree=0.65, reg_alpha=1.5, reg_lambda=3.0, scale_pos_weight=spw, random_state=seed, n_jobs=-1, eval_metric="logloss")
        c_xgb.fit(F_tr, y_bin)
        out[:, col] = (c_lgb.predict_proba(F_te)[:, 1] + c_cat.predict_proba(F_te)[:, 1] + c_xgb.predict_proba(F_te)[:, 1]) / 3.0
    return out


def _fit_predict_cnn(
    X_tr: np.ndarray,
    F_tr: np.ndarray,
    yn_tr: np.ndarray,
    yf_tr: np.ndarray,
    X_te: np.ndarray,
    F_te: np.ndarray,
    dev: torch.device,
    epochs: int = 45,
    batch_size: int = 128,
    seed: int = 100,
) -> np.ndarray:
    mu_f = F_tr.mean(axis=0, keepdims=True)
    sd_f = F_tr.std(axis=0, keepdims=True) + 1e-5
    Ftr = np.clip((F_tr - mu_f) / sd_f, -6.0, 6.0).astype(np.float32)
    Fte = np.clip((F_te - mu_f) / sd_f, -6.0, 6.0).astype(np.float32)

    torch.manual_seed(seed)
    model = WaveformAICPNetV2(in_ch=4, n_phys=F_tr.shape[1], d=192).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-2)
    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Ftr), torch.from_numpy(yn_tr), torch.from_numpy(yf_tr))
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, len(loader)))
    pw15 = torch.tensor(float(((yn_tr < 15.0).sum() + 1) / ((yn_tr >= 15.0).sum() + 1)), device=dev).clamp(1.0, 6.0)
    pw20 = torch.tensor(float(((yn_tr < 20.0).sum() + 1) / ((yn_tr >= 20.0).sum() + 1)), device=dev).clamp(1.0, 10.0)

    model.train()
    for _ in range(epochs):
        for xb, fb, yn, yf in loader:
            xb, fb, yn, yf = xb.to(dev), fb.to(dev), yn.to(dev), yf.to(dev)
            scale = 1.0 + 0.05 * torch.randn((xb.shape[0], xb.shape[1], 1), device=dev)
            xb = xb * scale + 0.02 * torch.randn_like(xb)
            out = model(xb, fb)
            loss = (
                F.smooth_l1_loss(out[:, 0], yn, beta=2.0)
                + F.smooth_l1_loss(out[:, 1], yf, beta=2.0)
                + 2.5 * F.binary_cross_entropy_with_logits(out[:, 2], (yn >= 15.0).float(), pos_weight=pw15)
                + 2.5 * F.binary_cross_entropy_with_logits(out[:, 3], (yf >= 15.0).float(), pos_weight=pw15)
                + 3.0 * F.binary_cross_entropy_with_logits(out[:, 4], (yn >= 20.0).float(), pos_weight=pw20)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    model.eval()
    preds = np.zeros((len(X_te), 5), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(X_te), 512):
            e = min(len(X_te), s + 512)
            out = model(torch.from_numpy(X_te[s:e]).to(dev), torch.from_numpy(Fte[s:e]).to(dev)).cpu().numpy()
            preds[s:e, :2] = out[:, :2]
            preds[s:e, 2:] = 1.0 / (1.0 + np.exp(-np.clip(out[:, 2:], -20, 20)))
    return preds


def _bundle_eval(y_now: np.ndarray, y_fut: np.ndarray, sids: np.ndarray, p_gbdt: np.ndarray, p_nn: np.ndarray) -> dict[str, Any]:
    p_hyb = 0.60 * p_gbdt + 0.40 * p_nn
    p_sm = p_hyb.copy()
    for s in np.unique(sids):
        idx = np.where(sids == s)[0]
        ema = p_hyb[idx[0]].copy()
        for k, row in enumerate(idx):
            ema = 0.65 * ema + 0.35 * p_hyb[row] if k > 0 else p_hyb[row].copy()
            p_sm[row] = ema
    return {
        "gbdt": _eval_oof(y_now, y_fut, sids, p_gbdt[:, 0], p_gbdt[:, 1], p_gbdt[:, 2], p_gbdt[:, 3], p_gbdt[:, 4]),
        "cnn": _eval_oof(y_now, y_fut, sids, p_nn[:, 0], p_nn[:, 1], p_nn[:, 2], p_nn[:, 3], p_nn[:, 4]),
        "hybrid": _eval_oof(y_now, y_fut, sids, p_hyb[:, 0], p_hyb[:, 1], p_hyb[:, 2], p_hyb[:, 3], p_hyb[:, 4]),
        "hybrid_smoothed": _eval_oof(y_now, y_fut, sids, p_sm[:, 0], p_sm[:, 1], p_sm[:, 2], p_sm[:, 3], p_sm[:, 4]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcn-dir", type=Path, required=True)
    ap.add_argument("--us-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    # 1. Load EU Barcelona 62.5 Hz raw waveforms
    Xs, yns, yfs, sids = [], [], [], []
    for sid, npz_p in enumerate(sorted(args.bcn_dir.glob("*.npz"))):
        z = np.load(npz_p)
        if "wf_X" not in z.files or len(z["wf_y"]) == 0:
            continue
        Xs.append(z["wf_X"].astype(np.float32))
        yns.append(z["wf_y"].astype(np.float32))
        yfs.append(z["wf_y15"].astype(np.float32))
        sids.append(np.full(len(z["wf_y"]), sid, dtype=np.int64))
    X_eu = np.concatenate(Xs, axis=0)
    yn_eu = np.concatenate(yns, axis=0)
    yf_eu = np.concatenate(yfs, axis=0)
    sid_eu = np.concatenate(sids, axis=0)

    # 2. Load US MIMIC-III 62.5 Hz raw waveforms
    zu = np.load(args.us_npz, allow_pickle=True)
    X_us = zu["X"].astype(np.float32)
    yn_us = zu["y_now"].astype(np.float32)
    yf_us = zu["y_fut15m"].astype(np.float32)
    _, sid_us = np.unique(zu["session_id"].astype(str), return_inverse=True)
    sid_us = sid_us.astype(np.int64) + 100000  # disjoint session namespace!

    print(
        f"[TrackC-v3 Trans-Atlantic] EU Barcelona: {X_eu.shape[0]} win / {len(np.unique(sid_eu))} sessions (IH15={(yn_eu>=15).mean():.2%}, IH20={(yn_eu>=20).mean():.2%}) | "
        f"US MIMIC-III: {X_us.shape[0]} win / {len(np.unique(sid_us))} sessions (IH15={(yn_us>=15).mean():.2%}, IH20={(yn_us>=20).mean():.2%})",
        flush=True,
    )

    F_eu = extract_physio_features(X_eu, sid_eu, fs=62.5)
    F_us = extract_physio_features(X_us, sid_us, fs=62.5)
    print(f"[TrackC-v3] Extracted {F_eu.shape[1]} physio/PTT/spectral features for EU & US in {time.time()-t0:.1f}s", flush=True)

    # Helper for 5-fold session-grouped splits
    def _make_folds(s_arr: np.ndarray, seed: int = 42) -> np.ndarray:
        uniq = np.unique(s_arr)
        perm = np.random.default_rng(seed).permutation(uniq)
        mp = {s: i % 5 for i, s in enumerate(perm)}
        return np.array([mp[s] for s in s_arr])

    folds_eu = _make_folds(sid_eu, seed=42)
    folds_us = _make_folds(sid_us, seed=42)

    report: dict[str, Any] = {
        "cohort": "transatlantic_62.5hz_zero_icp_aICP_v3",
        "modalities": ["ABP", "ECG", "PLETH", "RESP"],
        "eu_windows": int(len(X_eu)),
        "eu_sessions": int(len(np.unique(sid_eu))),
        "us_windows": int(len(X_us)),
        "us_sessions": int(len(np.unique(sid_us))),
        "n_physio_features": int(F_eu.shape[1]),
    }

    # Regime 1: EU-only 5-fold CV
    oof_eu_g, oof_eu_n = np.zeros((len(X_eu), 5), np.float32), np.zeros((len(X_eu), 5), np.float32)
    for f in range(5):
        tr, te = folds_eu != f, folds_eu == f
        oof_eu_g[te] = _fit_predict_gbdt(F_eu[tr], yn_eu[tr], yf_eu[tr], F_eu[te], seed=42 + f)
        oof_eu_n[te] = _fit_predict_cnn(X_eu[tr], F_eu[tr], yn_eu[tr], yf_eu[tr], X_eu[te], F_eu[te], dev, args.epochs, args.batch_size, seed=100 + f)
    report["eu_only_5fold_cv"] = _bundle_eval(yn_eu, yf_eu, sid_eu, oof_eu_g, oof_eu_n)
    print("[Regime 1: EU-only 5-fold CV]", json.dumps(report["eu_only_5fold_cv"]["hybrid"], indent=2), flush=True)

    # Regime 2: US-only 5-fold CV
    oof_us_g, oof_us_n = np.zeros((len(X_us), 5), np.float32), np.zeros((len(X_us), 5), np.float32)
    for f in range(5):
        tr, te = folds_us != f, folds_us == f
        oof_us_g[te] = _fit_predict_gbdt(F_us[tr], yn_us[tr], yf_us[tr], F_us[te], seed=42 + f)
        oof_us_n[te] = _fit_predict_cnn(X_us[tr], F_us[tr], yn_us[tr], yf_us[tr], X_us[te], F_us[te], dev, args.epochs, args.batch_size, seed=200 + f)
    report["us_only_5fold_cv"] = _bundle_eval(yn_us, yf_us, sid_us, oof_us_g, oof_us_n)
    print("[Regime 2: US-only 5-fold CV]", json.dumps(report["us_only_5fold_cv"]["hybrid"], indent=2), flush=True)

    # Regime 3: Zero-Shot Trans-Atlantic US -> EU Barcelona!
    zs_u2e_g = _fit_predict_gbdt(F_us, yn_us, yf_us, F_eu, seed=77)
    zs_u2e_n = _fit_predict_cnn(X_us, F_us, yn_us, yf_us, X_eu, F_eu, dev, args.epochs, args.batch_size, seed=300)
    report["zeroshot_us_to_eu"] = _bundle_eval(yn_eu, yf_eu, sid_eu, zs_u2e_g, zs_u2e_n)
    print("[Regime 3: ZERO-SHOT US -> EU]", json.dumps(report["zeroshot_us_to_eu"]["hybrid"], indent=2), flush=True)

    # Regime 4: Zero-Shot Trans-Atlantic EU -> US MIMIC-III!
    zs_e2u_g = _fit_predict_gbdt(F_eu, yn_eu, yf_eu, F_us, seed=88)
    zs_e2u_n = _fit_predict_cnn(X_eu, F_eu, yn_eu, yf_eu, X_us, F_us, dev, args.epochs, args.batch_size, seed=400)
    report["zeroshot_eu_to_us"] = _bundle_eval(yn_us, yf_us, sid_us, zs_e2u_g, zs_e2u_n)
    print("[Regime 4: ZERO-SHOT EU -> US]", json.dumps(report["zeroshot_eu_to_us"]["hybrid"], indent=2), flush=True)

    # Regime 5: Joint Trans-Atlantic Multi-Continent Training (strict 5-fold OOF on EU & US!)
    j_eu_g, j_eu_n = np.zeros((len(X_eu), 5), np.float32), np.zeros((len(X_eu), 5), np.float32)
    j_us_g, j_us_n = np.zeros((len(X_us), 5), np.float32), np.zeros((len(X_us), 5), np.float32)
    for f in range(5):
        tr_eu, te_eu = folds_eu != f, folds_eu == f
        tr_us, te_us = folds_us != f, folds_us == f
        X_tr = np.concatenate([X_eu[tr_eu], X_us[tr_us]], axis=0)
        F_tr = np.concatenate([F_eu[tr_eu], F_us[tr_us]], axis=0)
        yn_tr = np.concatenate([yn_eu[tr_eu], yn_us[tr_us]], axis=0)
        yf_tr = np.concatenate([yf_eu[tr_eu], yf_us[tr_us]], axis=0)
        X_te = np.concatenate([X_eu[te_eu], X_us[te_us]], axis=0)
        F_te = np.concatenate([F_eu[te_eu], F_us[te_us]], axis=0)
        pg = _fit_predict_gbdt(F_tr, yn_tr, yf_tr, F_te, seed=500 + f)
        pn = _fit_predict_cnn(X_tr, F_tr, yn_tr, yf_tr, X_te, F_te, dev, args.epochs, args.batch_size, seed=600 + f)
        n_te_eu = int(te_eu.sum())
        j_eu_g[te_eu], j_us_g[te_us] = pg[:n_te_eu], pg[n_te_eu:]
        j_eu_n[te_eu], j_us_n[te_us] = pn[:n_te_eu], pn[n_te_eu:]
    report["joint_transatlantic_eval_eu"] = _bundle_eval(yn_eu, yf_eu, sid_eu, j_eu_g, j_eu_n)
    report["joint_transatlantic_eval_us"] = _bundle_eval(yn_us, yf_us, sid_us, j_us_g, j_us_n)
    print("[Regime 5a: JOINT -> EU]", json.dumps(report["joint_transatlantic_eval_eu"]["hybrid"], indent=2), flush=True)
    print("[Regime 5b: JOINT -> US]", json.dumps(report["joint_transatlantic_eval_us"]["hybrid"], indent=2), flush=True)

    (args.out / "metrics_transatlantic_aicp_v3.json").write_text(json.dumps(report, indent=2))
    print(f"[TrackC-v3] DONE in {time.time()-t0:.1f}s -> {args.out / 'metrics_transatlantic_aicp_v3.json'}", flush=True)


if __name__ == "__main__":
    main()
