"""Track C v2: Non-Invasive 62.5 Hz Raw-Waveform aICP Breakthrough (Barcelona SICU, 150 sessions / 2,866 windows).

Combines TWO complementary non-invasive paradigms (strictly ZERO ICP input, strict 5-fold session-grouped CV):
  1. Physiological Pulse-Wave Morphology + Cross-Modal Electro-Mechanical Coupling GBDT Ensemble:
       - Arterial blood pressure (BP_WAV) systolic/diastolic/MAP/pulse-pressure, +dP/dt & -dP/dt stiffness ratios,
         cardiac/harmonic spectral ratios (P2/P1 compliance proxy), respiratory PPV modulation
       - ECG-to-ABP & ECG-to-PLETH Pulse Transit Time (PTT) & correlation via QRS energy cross-correlation
       - PPG perfusion index, respiratory rate & ABP-RESP cross-spectral coherence
       - Strictly causal session-running context (running mean & delta from session start — zero future leakage!)
       - Multi-family GBDT Stack (LightGBM + CatBoost + XGBoost)
  2. Upgraded Deep Multi-Scale SE-ConvNeXt1D + Explicit 1st/2nd Derivative Channels + Spectral Branch (GPU)
  3. Out-of-Fold Hybrid Multimodal Fusion (Physio-GBDT + Deep SE-ConvNeXt1D)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


def _band_power(psd: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float) -> float:
    m = (freqs >= f_lo) & (freqs < f_hi)
    return float(psd[m].sum()) if m.any() else 0.0


def _ptt_xcorr(sig_ref: np.ndarray, sig_dst: np.ndarray, fs: float = 62.5, max_ms: float = 400.0) -> tuple[float, float]:
    """Cross-correlation lag (ms) and peak correlation between reference (e.g. ECG QRS) and arterial/PPG upstroke."""
    a = sig_ref - sig_ref.mean()
    b = sig_dst - sig_dst.mean()
    sa, sb = float(a.std()), float(b.std())
    if sa < 1e-6 or sb < 1e-6:
        return 0.0, 0.0
    a = a / sa
    b = b / sb
    max_lag = min(int(round(max_ms * 1e-3 * fs)), len(a) // 4)
    best_lag = 0
    best_c = -1.0
    n = len(a)
    for lag in range(0, max_lag + 1):
        c = float(np.dot(a[: n - lag], b[lag:]) / max(1, n - lag))
        if c > best_c:
            best_c = c
            best_lag = lag
    return float(best_lag * 1000.0 / fs), float(best_c)


def extract_physio_features(X: np.ndarray, sid_arr: np.ndarray, fs: float = 62.5) -> np.ndarray:
    """Extract rich cardiovascular morphology, PTT, spectral harmonic, and causal session features.

    X: [N, 4, L] corresponding to [BP_WAV, ECG_WAV, PLETH, RESP] @ 62.5 Hz.
    """
    N, C, L = X.shape
    freqs = np.fft.rfftfreq(L, d=1.0 / fs)
    feats_list = []

    for i in range(N):
        bp, ecg, ppg, resp = X[i, 0], X[i, 1], X[i, 2], X[i, 3]
        f: list[float] = []

        # Per-channel time-domain, quantile, derivative, and spectral features
        for ch_idx, sig in enumerate((bp, ecg, ppg, resp)):
            s = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
            mu = float(np.mean(s))
            sd = float(np.std(s)) + 1e-6
            qs = np.quantile(s, [0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98])
            iqr = float(qs[5] - qs[3])
            pp = float(qs[7] - qs[1])
            skew = float(np.mean(((s - mu) / sd) ** 3))
            kurt = float(np.mean(((s - mu) / sd) ** 4))
            ds = np.diff(s) * fs
            d2s = np.diff(ds) * fs
            dp_max = float(np.quantile(ds, 0.97))
            dp_min = float(np.quantile(ds, 0.03))
            dp_ratio = float(dp_max / (abs(dp_min) + 1e-4))
            d2_std = float(np.std(d2s))
            # Fraction of samples above median (systolic/diastolic duty cycle proxy!)
            duty = float((s > (qs[1] + 0.5 * pp)).mean()) if pp > 1e-4 else 0.5

            # Spectral features
            fft_c = np.fft.rfft(s - mu)
            psd = (np.abs(fft_c) ** 2) / max(1, L)
            tot_p = float(psd[1:].sum()) + 1e-8
            p_vlf = _band_power(psd, freqs, 0.05, 0.15)
            p_resp = _band_power(psd, freqs, 0.15, 0.55)
            p_hr = _band_power(psd, freqs, 0.70, 2.50)
            p_h2 = _band_power(psd, freqs, 2.50, 5.50)
            p_h3 = _band_power(psd, freqs, 5.50, 12.0)
            hr_mask = (freqs >= 0.70) & (freqs <= 3.0)
            dom_f = float(freqs[hr_mask][np.argmax(psd[hr_mask])]) if hr_mask.any() else 1.2
            p_norm = psd[1:] / tot_p
            spec_ent = float(-(p_norm * np.log(p_norm + 1e-12)).sum())
            f.extend([
                mu, sd, float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4]),
                float(qs[5]), float(qs[6]), float(qs[7]), float(qs[8]),
                iqr, pp, skew, kurt, dp_max, dp_min, dp_ratio, d2_std, duty,
                float(np.log1p(p_vlf)), float(np.log1p(p_resp)), float(np.log1p(p_hr)),
                float(np.log1p(p_h2)), float(np.log1p(p_h3)),
                float(p_h2 / (p_hr + 1e-6)), float(p_h3 / (p_hr + 1e-6)),
                float(p_resp / (p_hr + 1e-6)), dom_f, spec_ent,
            ])

        # Cross-Modal Cardiovascular Mechanics (PTT & Cardiorespiratory Coupling!)
        ecg_qrs = np.abs(np.diff(np.nan_to_num(ecg)))
        bp_up = np.maximum(np.diff(np.nan_to_num(bp)), 0.0)
        ppg_up = np.maximum(np.diff(np.nan_to_num(ppg)), 0.0)
        ptt_ecg_bp, c_ecg_bp = _ptt_xcorr(ecg_qrs, bp_up, fs=fs, max_ms=350.0)
        ptt_ecg_ppg, c_ecg_ppg = _ptt_xcorr(ecg_qrs, ppg_up, fs=fs, max_ms=450.0)
        ptt_bp_ppg, c_bp_ppg = _ptt_xcorr(bp_up, ppg_up, fs=fs, max_ms=300.0)

        # ABP-PPG and ABP-RESP zero-lag correlation + cross-spectral respiratory coherence
        def _corr(a: np.ndarray, b: np.ndarray) -> float:
            sa, sb = float(np.std(a)), float(np.std(b))
            if sa < 1e-6 or sb < 1e-6:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        corr_bp_ppg = _corr(np.nan_to_num(bp), np.nan_to_num(ppg))
        corr_bp_resp = _corr(np.nan_to_num(bp), np.nan_to_num(resp))
        corr_ppg_resp = _corr(np.nan_to_num(ppg), np.nan_to_num(resp))

        # ABP-RESP cross-spectral power in respiratory band 0.15-0.55 Hz
        fbp = np.fft.rfft(np.nan_to_num(bp) - np.mean(np.nan_to_num(bp)))
        fresp = np.fft.rfft(np.nan_to_num(resp) - np.mean(np.nan_to_num(resp)))
        rm = (freqs >= 0.15) & (freqs <= 0.55)
        coh_bp_resp = float(np.abs(np.sum(fbp[rm] * np.conj(fresp[rm]))) / (np.sqrt(np.sum(np.abs(fbp[rm])**2) * np.sum(np.abs(fresp[rm])**2)) + 1e-8))

        # Pulse pressure / MAP ratio (arterial compliance / stiffness proxy)
        bp_clean = np.nan_to_num(bp)
        bp_map = float(np.mean(bp_clean))
        bp_pp = float(np.quantile(bp_clean, 0.95) - np.quantile(bp_clean, 0.05))
        pp_map_ratio = float(bp_pp / (abs(bp_map) + 1.0))

        f.extend([
            ptt_ecg_bp, c_ecg_bp, ptt_ecg_ppg, c_ecg_ppg, ptt_bp_ppg, c_bp_ppg,
            corr_bp_ppg, corr_bp_resp, corr_ppg_resp, coh_bp_resp, pp_map_ratio,
        ])
        feats_list.append(f)

    F_raw = np.nan_to_num(np.asarray(feats_list, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Add strictly causal within-session running statistics (running mean + delta from running mean)
    # Zero future leakage: window k in session s ONLY sees windows 0..k!
    F_run_mean = np.zeros_like(F_raw)
    F_run_delta = np.zeros_like(F_raw)
    win_pos = np.zeros((N, 1), dtype=np.float32)
    for s in np.unique(sid_arr):
        idx = np.where(sid_arr == s)[0]
        acc = np.zeros(F_raw.shape[1], dtype=np.float64)
        for k, row in enumerate(idx):
            acc += F_raw[row]
            rm_k = (acc / float(k + 1)).astype(np.float32)
            F_run_mean[row] = rm_k
            F_run_delta[row] = F_raw[row] - rm_k
            win_pos[row, 0] = float(k) / 20.0

    # Keep full raw features + key causal summary (running mean of top BP/PTT/spectral indices + deltas)
    return np.concatenate([F_raw, F_run_mean, F_run_delta, win_pos], axis=1).astype(np.float32)


class SEBlock1D(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(8, c // r)), nn.GELU(), nn.Linear(max(8, c // r), c), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class MultiScaleSEResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2, drop: float = 0.20):
        super().__init__()
        c_mid = c_out // 2
        self.b_short = nn.Sequential(nn.Conv1d(c_in, c_mid, 5, stride=stride, padding=2, bias=False), nn.BatchNorm1d(c_mid), nn.GELU())
        self.b_long = nn.Sequential(nn.Conv1d(c_in, c_out - c_mid, 15, stride=stride, padding=7, bias=False), nn.BatchNorm1d(c_out - c_mid), nn.GELU())
        self.conv2 = nn.Conv1d(c_out, c_out, 7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.se = SEBlock1D(c_out)
        self.drop = nn.Dropout(drop)
        self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)) if (c_in != c_out or stride != 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b_short(x), self.b_long(x)], dim=1)
        y = self.se(self.drop(self.bn2(self.conv2(y))))
        return F.gelu(y + self.skip(x))


class WaveformAICPNetV2(nn.Module):
    """Multi-Scale SE-ResNet + Explicit 1st/2nd Derivative Inputs + Spectral + Physio Feature Fusion."""

    def __init__(self, in_ch: int = 4, n_phys: int = 0, d: int = 192):
        super().__init__()
        # Appends 1st and 2nd temporal derivatives -> 3 * in_ch = 12 input channels!
        self.stem = nn.Sequential(nn.Conv1d(in_ch * 3, 64, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(64), nn.GELU())
        self.b1 = MultiScaleSEResBlock1D(64, 96, stride=2)
        self.b2 = MultiScaleSEResBlock1D(96, 128, stride=2)
        self.b3 = MultiScaleSEResBlock1D(128, 192, stride=2)
        self.b4 = MultiScaleSEResBlock1D(192, d, stride=2)
        self.spec = nn.Sequential(nn.Linear(in_ch * 80, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.20), nn.Linear(160, 80), nn.GELU())
        self.n_phys = n_phys
        if n_phys > 0:
            self.phys_mlp = nn.Sequential(nn.LayerNorm(n_phys), nn.Linear(n_phys, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 64), nn.GELU())
            d_head = d * 2 + 80 + 64
        else:
            self.phys_mlp = None
            d_head = d * 2 + 80
        # Outputs 5 heads: [icp_now, icp_fut15m, ih15_now_logit, ih15_fut15m_logit, ih20_now_logit]
        self.head = nn.Sequential(nn.LayerNorm(d_head), nn.Linear(d_head, 160), nn.GELU(), nn.Dropout(0.20), nn.Linear(160, 5))

    def forward(self, x: torch.Tensor, f_phys: torch.Tensor | None = None) -> torch.Tensor:
        dx = F.pad(x[..., 1:] - x[..., :-1], (1, 0))
        d2x = F.pad(dx[..., 1:] - dx[..., :-1], (1, 0))
        x_in = torch.cat([x, dx * 5.0, d2x * 15.0], dim=1)
        h = self.b4(self.b3(self.b2(self.b1(self.stem(x_in)))))
        f_time = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        fft_mag = torch.log1p(torch.abs(torch.fft.rfft(x, dim=-1))[..., :80]).reshape(x.shape[0], -1)
        f_spec = self.spec(fft_mag)
        parts = [f_time, f_spec]
        if self.phys_mlp is not None and f_phys is not None:
            parts.append(self.phys_mlp(f_phys))
        return self.head(torch.cat(parts, dim=-1))


def _eval_oof(y_now: np.ndarray, y_fut: np.ndarray, sid_arr: np.ndarray, pred_now: np.ndarray, pred_fut: np.ndarray, p15_now: np.ndarray, p15_fut: np.ndarray, p20_now: np.ndarray) -> dict[str, Any]:
    uniq = np.unique(sid_arr)
    s15_gt, s15_sc, s20_gt, s20_sc = [], [], [], []
    for s in uniq:
        m = sid_arr == s
        s15_gt.append(int((y_now[m] >= 15.0).mean() >= 0.5))
        s15_sc.append(float(p15_now[m].mean()))
        s20_gt.append(int((y_now[m] >= 20.0).mean() >= 0.5))
        s20_sc.append(float(p20_now[m].mean()))
    return {
        "n_windows": int(len(y_now)),
        "n_sessions": int(len(uniq)),
        "mae_now_mmHg": round(float(np.abs(pred_now - y_now).mean()), 4),
        "mae_fut15m_mmHg": round(float(np.abs(pred_fut - y_fut).mean()), 4),
        "ih15_now_auroc": round(float(roc_auc_score((y_now >= 15.0).astype(int), p15_now)), 4),
        "ih15_now_auprc": round(float(average_precision_score((y_now >= 15.0).astype(int), p15_now)), 4),
        "ih15_fut15m_auroc": round(float(roc_auc_score((y_fut >= 15.0).astype(int), p15_fut)), 4),
        "ih15_fut15m_auprc": round(float(average_precision_score((y_fut >= 15.0).astype(int), p15_fut)), 4),
        "ih20_now_auroc": round(float(roc_auc_score((y_now >= 20.0).astype(int), p20_now)), 4),
        "ih20_now_auprc": round(float(average_precision_score((y_now >= 20.0).astype(int), p20_now)), 4),
        "session_level_ih15_auroc": round(float(roc_auc_score(s15_gt, s15_sc)), 4) if 0 < sum(s15_gt) < len(s15_gt) else None,
        "session_level_ih20_auroc": round(float(roc_auc_score(s20_gt, s20_sc)), 4) if 0 < sum(s20_gt) < len(s20_gt) else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcn-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bcn_dir = Path(args.bcn_dir)

    Xs, yns, yfs, sids = [], [], [], []
    for sid, npz_p in enumerate(sorted(bcn_dir.glob("*.npz"))):
        z = np.load(npz_p)
        if "wf_X" not in z.files or len(z["wf_y"]) == 0:
            continue
        Xs.append(z["wf_X"].astype(np.float32))
        yns.append(z["wf_y"].astype(np.float32))
        yfs.append(z["wf_y15"].astype(np.float32))
        sids.append(np.full(len(z["wf_y"]), sid, dtype=np.int64))

    X = np.concatenate(Xs, axis=0)
    y_now = np.concatenate(yns, axis=0)
    y_fut = np.concatenate(yfs, axis=0)
    sid_arr = np.concatenate(sids, axis=0)
    uniq = np.unique(sid_arr)
    print(f"[TrackC-v2] X={X.shape}, sessions={len(uniq)}, IH15={(y_now>=15).mean():.2%}, IH20={(y_now>=20).mean():.2%}", flush=True)

    # Identical 5-fold session-grouped CV split (seed=42) for apples-to-apples comparison with v1!
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    s_fold = {s: i % 5 for i, s in enumerate(perm)}
    folds = np.array([s_fold[s] for s in sid_arr])

    t0 = time.time()
    F_phys = extract_physio_features(X, sid_arr, fs=62.5)
    print(f"[TrackC-v2] Extracted {F_phys.shape[1]} physiological pulse-wave/PTT/spectral/causal features in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # 1. PHYSIOLOGICAL MORPHOLOGY + PTT GBDT STACK (LightGBM + CatBoost + XGBoost)
    # =========================================================================
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier, CatBoostRegressor

    oof_gbdt = np.zeros((len(X), 5), dtype=np.float32)  # [now, fut, p15_now, p15_fut, p20_now]
    for f in range(5):
        tr = folds != f
        te = folds == f
        Xtr, Xte = F_phys[tr], F_phys[te]
        # Regression targets (MAE objective)
        for col, y_tgt in ((0, y_now), (1, y_fut)):
            m_lgb = lgb.LGBMRegressor(objective="mae", n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.7, min_child_samples=25, reg_alpha=1.0, reg_lambda=2.0, random_state=42 + f, n_jobs=-1, verbose=-1)
            m_lgb.fit(Xtr, y_tgt[tr])
            m_cat = CatBoostRegressor(loss_function="MAE", iterations=600, learning_rate=0.035, depth=5, l2_leaf_reg=5.0, random_seed=42 + f, verbose=0)
            m_cat.fit(Xtr, y_tgt[tr])
            m_xgb = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=2.0, random_state=42 + f, n_jobs=-1)
            m_xgb.fit(Xtr, y_tgt[tr])
            oof_gbdt[te, col] = (m_lgb.predict(Xte) + m_cat.predict(Xte) + m_xgb.predict(Xte)) / 3.0

        # Binary classification targets (IH15_now, IH15_fut15m, IH20_now)
        for col, y_bin in ((2, (y_now >= 15.0).astype(int)), (3, (y_fut >= 15.0).astype(int)), (4, (y_now >= 20.0).astype(int))):
            spw = float(((y_bin[tr] == 0).sum() + 1) / ((y_bin[tr] == 1).sum() + 1))
            spw = min(max(spw, 1.0), 8.0)
            c_lgb = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.025, num_leaves=23, subsample=0.8, colsample_bytree=0.65, min_child_samples=25, reg_alpha=1.5, reg_lambda=3.0, scale_pos_weight=spw, random_state=42 + f, n_jobs=-1, verbose=-1)
            c_lgb.fit(Xtr, y_bin[tr])
            c_cat = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=6.0, auto_class_weights="Balanced", random_seed=42 + f, verbose=0)
            c_cat.fit(Xtr, y_bin[tr])
            c_xgb = xgb.XGBClassifier(n_estimators=500, learning_rate=0.025, max_depth=4, subsample=0.8, colsample_bytree=0.65, reg_alpha=1.5, reg_lambda=3.0, scale_pos_weight=spw, random_state=42 + f, n_jobs=-1, eval_metric="logloss")
            c_xgb.fit(Xtr, y_bin[tr])
            oof_gbdt[te, col] = (c_lgb.predict_proba(Xte)[:, 1] + c_cat.predict_proba(Xte)[:, 1] + c_xgb.predict_proba(Xte)[:, 1]) / 3.0
        print(f"  [GBDT] Finished fold {f+1}/5", flush=True)

    res_gbdt = _eval_oof(y_now, y_fut, sid_arr, oof_gbdt[:, 0], oof_gbdt[:, 1], oof_gbdt[:, 2], oof_gbdt[:, 3], oof_gbdt[:, 4])
    print("[TrackC-v2] Physio-Morphology+PTT GBDT Stack:", json.dumps(res_gbdt, indent=2), flush=True)

    # =========================================================================
    # 2. DEEP MULTI-SCALE SE-RESNET + 1ST/2ND DERIVATIVES + PHYSIO FUSION (GPU)
    # =========================================================================
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof_nn = np.zeros((len(X), 5), dtype=np.float32)
    for f in range(5):
        tr = folds != f
        te = folds == f
        mu_f = F_phys[tr].mean(axis=0, keepdims=True)
        sd_f = F_phys[tr].std(axis=0, keepdims=True) + 1e-5
        Ftr = np.clip((F_phys[tr] - mu_f) / sd_f, -6.0, 6.0)
        Fte = np.clip((F_phys[te] - mu_f) / sd_f, -6.0, 6.0)

        torch.manual_seed(100 + f)
        model = WaveformAICPNetV2(in_ch=4, n_phys=F_phys.shape[1], d=192).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-2)
        ds_tr = TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(Ftr), torch.from_numpy(y_now[tr]), torch.from_numpy(y_fut[tr]))
        loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * max(1, len(loader)))
        pw15 = torch.tensor(float(((y_now[tr] < 15.0).sum() + 1) / ((y_now[tr] >= 15.0).sum() + 1)), device=dev).clamp(1.0, 6.0)
        pw20 = torch.tensor(float(((y_now[tr] < 20.0).sum() + 1) / ((y_now[tr] >= 20.0).sum() + 1)), device=dev).clamp(1.0, 10.0)

        model.train()
        for _ in range(args.epochs):
            for xb, fb, yn, yf in loader:
                xb, fb, yn, yf = xb.to(dev), fb.to(dev), yn.to(dev), yf.to(dev)
                # Light Gaussian waveform jitter + random amplitude scaling for generalization across sessions
                if model.training:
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
        with torch.inference_mode():
            te_idx = np.where(te)[0]
            for s in range(0, len(te_idx), 512):
                j = te_idx[s : s + 512]
                out = model(torch.from_numpy(X[j]).to(dev), torch.from_numpy(Fte[s : s + 512]).to(dev)).cpu().numpy()
                oof_nn[j, :2] = out[:, :2]
                oof_nn[j, 2:] = 1.0 / (1.0 + np.exp(-np.clip(out[:, 2:], -20, 20)))
        print(f"  [SE-ResNetV2] Finished fold {f+1}/5", flush=True)

    res_nn = _eval_oof(y_now, y_fut, sid_arr, oof_nn[:, 0], oof_nn[:, 1], oof_nn[:, 2], oof_nn[:, 3], oof_nn[:, 4])
    print("[TrackC-v2] Deep MultiScale SE-ResNetV2 + Physio:", json.dumps(res_nn, indent=2), flush=True)

    # =========================================================================
    # 3. HYBRID MULTIMODAL STACK (Physio-GBDT + Deep SE-ResNetV2 — Strictly OOF!)
    # =========================================================================
    oof_hyb = 0.60 * oof_gbdt + 0.40 * oof_nn
    res_hyb = _eval_oof(y_now, y_fut, sid_arr, oof_hyb[:, 0], oof_hyb[:, 1], oof_hyb[:, 2], oof_hyb[:, 3], oof_hyb[:, 4])
    print("[TrackC-v2] Hybrid Physio-GBDT + SE-ResNetV2:", json.dumps(res_hyb, indent=2), flush=True)

    # Also test causal session-smoothed probabilities (exponential moving average over past windows in session)
    oof_smooth = oof_hyb.copy()
    for s in uniq:
        idx = np.where(sid_arr == s)[0]
        ema = oof_hyb[idx[0]].copy()
        for k, row in enumerate(idx):
            ema = 0.65 * ema + 0.35 * oof_hyb[row] if k > 0 else oof_hyb[row].copy()
            oof_smooth[row] = ema
    res_smooth = _eval_oof(y_now, y_fut, sid_arr, oof_smooth[:, 0], oof_smooth[:, 1], oof_smooth[:, 2], oof_smooth[:, 3], oof_smooth[:, 4])
    print("[TrackC-v2] Hybrid + Causal Session Smoothing:", json.dumps(res_smooth, indent=2), flush=True)

    report = {
        "cohort": "barcelona_sicu_62.5hz_extracranial_aICP_v2",
        "modalities": ["BP_WAV", "ECG_WAV", "PLETH", "RESP"],
        "n_physio_features": int(F_phys.shape[1]),
        "physio_gbdt_stack": res_gbdt,
        "deep_multiscale_se_resnet_v2": res_nn,
        "hybrid_gbdt_cnn_v2": res_hyb,
        "hybrid_causal_smoothed_v2": res_smooth,
    }
    (out_dir / "metrics_barcelona_waveform_aicp_v2.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out_dir / "oof_aicp_v2.npz", y_now=y_now, y_fut=y_fut, sid=sid_arr, gbdt=oof_gbdt, nn=oof_nn, hybrid=oof_hyb, smooth=oof_smooth)
    print("Saved Track C v2 report to", out_dir / "metrics_barcelona_waveform_aicp_v2.json", flush=True)


if __name__ == "__main__":
    main()
