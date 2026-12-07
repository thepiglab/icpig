"""Track C v3.5: Transducer-Invariant Cross-Continent Non-Invasive 62.5 Hz Raw-Waveform aICP (EU Barcelona <-> US MIMIC-III).

Scientific fix for the vendor ADC hardware domain shift discovered in aICP-v3:
  In v3, raw uncalibrated ECG/PLETH/RESP ADC offsets & gains differed wildly between EU Barcelona (Philips/Drager 62.5 Hz)
  and US MIMIC-III (GE/Philips 125 Hz -> 62.5 Hz), causing zero-shot EU->US MAE to blow up (14.0 mmHg).
  In v3.5, we enforce STRICT TRANSDUCER-INVARIANCE:
    1. Per-window z-normalization of non-calibrated channels (ECG, PLETH, RESP) BEFORE feature extraction & CNN input!
    2. Retain ONLY true calibrated physical units on arterial blood pressure (ABP in mmHg: MAP, Systolic, Diastolic,
       Pulse Pressure, PP/MAP compliance ratio) + dimensionless normalized morphological ratios across all 4 channels
       (skewness, kurtosis, +dP/dt / -dP/dt stiffness ratio, duty cycle, harmonic power ratios H2/H1 & H3/H1,
       spectral entropy, ECG->ABP & ECG->PPG Pulse Transit Time [PTT], and ABP-RESP coherence!).
    3. Deep Multi-Scale InstanceNorm SE-ResNet1D (per-window scale-invariant waveform embeddings + calibrated ABP head).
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

from .barcelona_waveform_aicp_v2 import _band_power, _eval_oof, _ptt_xcorr
from .barcelona_waveform_aicp_v3 import _bundle_eval, _fit_predict_cnn, _fit_predict_gbdt


def _transducer_invariant_preprocess(X: np.ndarray) -> np.ndarray:
    """Keep ABP [ch 0] in calibrated mmHg (clipped to [20, 240]); per-window z-normalize ECG/PLETH/RESP [ch 1..3]."""
    out = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    out[:, 0, :] = np.clip(out[:, 0, :], 20.0, 240.0)
    for c in (1, 2, 3):
        mu = out[:, c, :].mean(axis=-1, keepdims=True)
        sd = out[:, c, :].std(axis=-1, keepdims=True) + 1e-5
        # Keep zero channels zero (e.g. missing RESP/PLETH)
        has_sig = (out[:, c, :].std(axis=-1, keepdims=True) > 1e-4)
        out[:, c, :] = np.where(has_sig, np.clip((out[:, c, :] - mu) / sd, -6.0, 6.0), 0.0)
    return out


def extract_transducer_invariant_features(X_clean: np.ndarray, sid_arr: np.ndarray, fs: float = 62.5) -> np.ndarray:
    """Strictly transducer-invariant morphological, PTT, and spectral harmonic features (ZERO raw ADC leak!)."""
    N, C, L = X_clean.shape
    freqs = np.fft.rfftfreq(L, d=1.0 / fs)
    feats_list = []

    for i in range(N):
        bp, ecg, ppg, resp = X_clean[i, 0], X_clean[i, 1], X_clean[i, 2], X_clean[i, 3]
        f: list[float] = []

        # 1. Calibrated Arterial Blood Pressure physical mmHg stats (universal clinical units across hospitals!)
        bp_qs = np.quantile(bp, [0.05, 0.25, 0.50, 0.75, 0.95])
        bp_map = float(np.mean(bp))
        bp_sd = float(np.std(bp)) + 1e-5
        bp_pp = float(bp_qs[4] - bp_qs[0])
        bp_sys = float(bp_qs[4])
        bp_dia = float(bp_qs[0])
        f.extend([bp_map, bp_sd, bp_sys, bp_dia, bp_pp, float(bp_pp / max(bp_map, 20.0)), float((bp_map - bp_dia) / max(bp_pp, 5.0))])

        # 2. Strictly dimensionless morphological + spectral shape features across ALL 4 channels (after z-norm!)
        for sig in (bp, ecg, ppg, resp):
            sd = float(np.std(sig))
            if sd < 1e-4:
                f.extend([0.0] * 18)
                continue
            s = (sig - float(np.mean(sig))) / sd
            qs = np.quantile(s, [0.05, 0.25, 0.50, 0.75, 0.95])
            skew = float(np.mean(s ** 3))
            kurt = float(np.mean(s ** 4))
            ds = np.diff(s) * fs
            d2s = np.diff(ds) * fs
            dp_max = float(np.quantile(ds, 0.97))
            dp_min = float(np.quantile(ds, 0.03))
            dp_ratio = float(dp_max / (abs(dp_min) + 1e-3))
            d2_std = float(np.std(d2s))
            duty = float((s > (qs[0] + 0.5 * (qs[4] - qs[0]))).mean())

            psd = (np.abs(np.fft.rfft(s)) ** 2) / max(1, L)
            tot_p = float(psd[1:].sum()) + 1e-8
            p_vlf = _band_power(psd, freqs, 0.05, 0.15) / tot_p
            p_resp = _band_power(psd, freqs, 0.15, 0.55) / tot_p
            p_hr = _band_power(psd, freqs, 0.70, 2.50) / tot_p
            p_h2 = _band_power(psd, freqs, 2.50, 5.50) / tot_p
            p_h3 = _band_power(psd, freqs, 5.50, 12.0) / tot_p
            hr_m = (freqs >= 0.70) & (freqs <= 3.0)
            dom_f = float(freqs[hr_m][np.argmax(psd[hr_m])]) if hr_m.any() else 1.2
            pn = psd[1:] / tot_p
            spec_ent = float(-(pn * np.log(pn + 1e-12)).sum())
            f.extend([
                float(qs[0]), float(qs[2]), float(qs[4]), skew, kurt,
                dp_max, dp_min, dp_ratio, d2_std, duty,
                p_vlf, p_resp, p_hr, p_h2, p_h3,
                float(p_h2 / (p_hr + 1e-4)), float(p_h3 / (p_hr + 1e-4)),
                dom_f, spec_ent,
            ][:18])

        # 3. Transducer-Invariant Cross-Modal Mechanics: PTT & Cross-Spectral Coherence!
        ecg_qrs = np.abs(np.diff(ecg))
        bp_up = np.maximum(np.diff(bp), 0.0)
        ppg_up = np.maximum(np.diff(ppg), 0.0)
        ptt_eb, c_eb = _ptt_xcorr(ecg_qrs, bp_up, fs=fs, max_ms=350.0)
        ptt_ep, c_ep = _ptt_xcorr(ecg_qrs, ppg_up, fs=fs, max_ms=450.0)
        ptt_bp, c_bp = _ptt_xcorr(bp_up, ppg_up, fs=fs, max_ms=300.0)

        def _corr(a: np.ndarray, b: np.ndarray) -> float:
            sa, sb = float(np.std(a)), float(np.std(b))
            return float(np.corrcoef(a, b)[0, 1]) if (sa > 1e-5 and sb > 1e-5) else 0.0

        fbp = np.fft.rfft(bp - np.mean(bp))
        fresp = np.fft.rfft(resp - np.mean(resp))
        rm = (freqs >= 0.15) & (freqs <= 0.55)
        coh_br = float(np.abs(np.sum(fbp[rm] * np.conj(fresp[rm]))) / (np.sqrt(np.sum(np.abs(fbp[rm]) ** 2) * np.sum(np.abs(fresp[rm]) ** 2)) + 1e-8))
        f.extend([ptt_eb, c_eb, ptt_ep, c_ep, ptt_bp, c_bp, _corr(bp, ppg), _corr(bp, resp), _corr(ppg, resp), coh_br])
        feats_list.append(f)

    F_raw = np.nan_to_num(np.asarray(feats_list, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Causal within-session delta (strictly zero future leakage!)
    F_run_delta = np.zeros_like(F_raw)
    for s in np.unique(sid_arr):
        idx = np.where(sid_arr == s)[0]
        acc = np.zeros(F_raw.shape[1], dtype=np.float64)
        for k, row in enumerate(idx):
            acc += F_raw[row]
            F_run_delta[row] = F_raw[row] - (acc / float(k + 1)).astype(np.float32)
    return np.concatenate([F_raw, F_run_delta], axis=1).astype(np.float32)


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

    Xs, yns, yfs, sids = [], [], [], []
    for sid, npz_p in enumerate(sorted(args.bcn_dir.glob("*.npz"))):
        z = np.load(npz_p)
        if "wf_X" not in z.files or len(z["wf_y"]) == 0:
            continue
        Xs.append(z["wf_X"].astype(np.float32))
        yns.append(z["wf_y"].astype(np.float32))
        yfs.append(z["wf_y15"].astype(np.float32))
        sids.append(np.full(len(z["wf_y"]), sid, dtype=np.int64))
    X_eu_raw = np.concatenate(Xs, axis=0)
    yn_eu, yf_eu, sid_eu = np.concatenate(yns), np.concatenate(yfs), np.concatenate(sids)

    zu = np.load(args.us_npz, allow_pickle=True)
    X_us_raw = zu["X"].astype(np.float32)
    yn_us, yf_us = zu["y_now"].astype(np.float32), zu["y_fut15m"].astype(np.float32)
    _, sid_us = np.unique(zu["session_id"].astype(str), return_inverse=True)
    sid_us = sid_us.astype(np.int64) + 100000

    # Transducer-invariant preprocessing!
    X_eu = _transducer_invariant_preprocess(X_eu_raw)
    X_us = _transducer_invariant_preprocess(X_us_raw)
    F_eu = extract_transducer_invariant_features(X_eu, sid_eu, fs=62.5)
    F_us = extract_transducer_invariant_features(X_us, sid_us, fs=62.5)
    print(f"[TrackC-v3.5 Transducer-Invariant] EU={len(X_eu)} win | US={len(X_us)} win | feats={F_eu.shape[1]} ({time.time()-t0:.1f}s)", flush=True)

    # Also scale ABP for CNN cleanly ((ABP - 80)/25) while ECG/PPG/RESP are already z-normalized!
    X_eu_nn = X_eu.copy()
    X_us_nn = X_us.copy()
    X_eu_nn[:, 0, :] = (X_eu_nn[:, 0, :] - 80.0) / 25.0
    X_us_nn[:, 0, :] = (X_us_nn[:, 0, :] - 80.0) / 25.0

    def _make_folds(s_arr: np.ndarray, seed: int = 42) -> np.ndarray:
        uniq = np.unique(s_arr)
        perm = np.random.default_rng(seed).permutation(uniq)
        mp = {s: i % 5 for i, s in enumerate(perm)}
        return np.array([mp[s] for s in s_arr])

    folds_eu, folds_us = _make_folds(sid_eu, 42), _make_folds(sid_us, 42)
    report: dict[str, Any] = {
        "cohort": "transducer_invariant_transatlantic_62.5hz_aICP_v35",
        "eu_windows": int(len(X_eu)),
        "eu_sessions": int(len(np.unique(sid_eu))),
        "us_windows": int(len(X_us)),
        "us_sessions": int(len(np.unique(sid_us))),
        "n_features": int(F_eu.shape[1]),
    }

    # 1. EU 5-fold CV
    og, on = np.zeros((len(X_eu), 5), np.float32), np.zeros((len(X_eu), 5), np.float32)
    for f in range(5):
        tr, te = folds_eu != f, folds_eu == f
        og[te] = _fit_predict_gbdt(F_eu[tr], yn_eu[tr], yf_eu[tr], F_eu[te], seed=42 + f)
        on[te] = _fit_predict_cnn(X_eu_nn[tr], F_eu[tr], yn_eu[tr], yf_eu[tr], X_eu_nn[te], F_eu[te], dev, args.epochs, args.batch_size, seed=100 + f)
    report["eu_only_5fold_cv"] = _bundle_eval(yn_eu, yf_eu, sid_eu, og, on)
    print("[v3.5 EU-only CV]", json.dumps(report["eu_only_5fold_cv"]["hybrid"], indent=2), flush=True)

    # 2. US 5-fold CV
    ug, un = np.zeros((len(X_us), 5), np.float32), np.zeros((len(X_us), 5), np.float32)
    for f in range(5):
        tr, te = folds_us != f, folds_us == f
        ug[te] = _fit_predict_gbdt(F_us[tr], yn_us[tr], yf_us[tr], F_us[te], seed=42 + f)
        un[te] = _fit_predict_cnn(X_us_nn[tr], F_us[tr], yn_us[tr], yf_us[tr], X_us_nn[te], F_us[te], dev, args.epochs, args.batch_size, seed=200 + f)
    report["us_only_5fold_cv"] = _bundle_eval(yn_us, yf_us, sid_us, ug, un)
    print("[v3.5 US-only CV]", json.dumps(report["us_only_5fold_cv"]["hybrid"], indent=2), flush=True)

    # 3. Zero-Shot US -> EU
    z_u2e_g = _fit_predict_gbdt(F_us, yn_us, yf_us, F_eu, seed=77)
    z_u2e_n = _fit_predict_cnn(X_us_nn, F_us, yn_us, yf_us, X_eu_nn, F_eu, dev, args.epochs, args.batch_size, seed=300)
    report["zeroshot_us_to_eu"] = _bundle_eval(yn_eu, yf_eu, sid_eu, z_u2e_g, z_u2e_n)
    print("[v3.5 ZERO-SHOT US -> EU]", json.dumps(report["zeroshot_us_to_eu"]["hybrid"], indent=2), flush=True)

    # 4. Zero-Shot EU -> US
    z_e2u_g = _fit_predict_gbdt(F_eu, yn_eu, yf_eu, F_us, seed=88)
    z_e2u_n = _fit_predict_cnn(X_eu_nn, F_eu, yn_eu, yf_eu, X_us_nn, F_us, dev, args.epochs, args.batch_size, seed=400)
    report["zeroshot_eu_to_us"] = _bundle_eval(yn_us, yf_us, sid_us, z_e2u_g, z_e2u_n)
    print("[v3.5 ZERO-SHOT EU -> US]", json.dumps(report["zeroshot_eu_to_us"]["hybrid"], indent=2), flush=True)

    # 5. Joint Trans-Atlantic CV
    jeg, jen = np.zeros((len(X_eu), 5), np.float32), np.zeros((len(X_eu), 5), np.float32)
    jug, jun = np.zeros((len(X_us), 5), np.float32), np.zeros((len(X_us), 5), np.float32)
    for f in range(5):
        tr_eu, te_eu = folds_eu != f, folds_eu == f
        tr_us, te_us = folds_us != f, folds_us == f
        X_tr = np.concatenate([X_eu_nn[tr_eu], X_us_nn[tr_us]], axis=0)
        F_tr = np.concatenate([F_eu[tr_eu], F_us[tr_us]], axis=0)
        yn_tr, yf_tr = np.concatenate([yn_eu[tr_eu], yn_us[tr_us]]), np.concatenate([yf_eu[tr_eu], yf_us[tr_us]])
        X_te = np.concatenate([X_eu_nn[te_eu], X_us_nn[te_us]], axis=0)
        F_te = np.concatenate([F_eu[te_eu], F_us[te_us]], axis=0)
        pg = _fit_predict_gbdt(F_tr, yn_tr, yf_tr, F_te, seed=500 + f)
        pn = _fit_predict_cnn(X_tr, F_tr, yn_tr, yf_tr, X_te, F_te, dev, args.epochs, args.batch_size, seed=600 + f)
        n_e = int(te_eu.sum())
        jeg[te_eu], jug[te_us] = pg[:n_e], pg[n_e:]
        jen[te_eu], jun[te_us] = pn[:n_e], pn[n_e:]
    report["joint_transatlantic_eval_eu"] = _bundle_eval(yn_eu, yf_eu, sid_eu, jeg, jen)
    report["joint_transatlantic_eval_us"] = _bundle_eval(yn_us, yf_us, sid_us, jug, jun)
    print("[v3.5 JOINT -> EU]", json.dumps(report["joint_transatlantic_eval_eu"]["hybrid"], indent=2), flush=True)
    print("[v3.5 JOINT -> US]", json.dumps(report["joint_transatlantic_eval_us"]["hybrid"], indent=2), flush=True)

    (args.out / "metrics_transatlantic_aicp_v35.json").write_text(json.dumps(report, indent=2))
    print(f"[TrackC-v3.5] DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
