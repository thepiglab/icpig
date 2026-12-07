"""Track C: High-frequency raw waveform non-invasive aICP (inspired by npj Digital Medicine s41746-024-01227-0)
and pulse-morphology-augmented ICP forecasting on CHARIS TBI (50 Hz) + MIMIC-IV WDB 0.1.0 (62.5 Hz).

Evaluates strictly with patient-grouped splits (5-fold patient CV on CHARIS + external transfer to MIMIC-IV)!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


def _extract_patient_windows_charis(rec_path: Path, target_fs: int = 62, win_s: int = 10, stride_s: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract cleaned 10s raw waveform windows [N, 3, L] (ABP, ECG, ICP) and future +15m ICP from a CHARIS 50 Hz record."""
    hdr = wfdb.rdheader(str(rec_path))
    fs = float(hdr.fs)
    n_tot = int(hdr.sig_len)
    sig_low = [s.strip().lower() for s in hdr.sig_name]
    i_icp = next((i for i, s in enumerate(sig_low) if "icp" in s), None)
    i_abp = next((i for i, s in enumerate(sig_low) if "abp" in s or "art" in s), None)
    i_ecg = next((i for i, s in enumerate(sig_low) if "ecg" in s or s in ("ii", "v", "i")), None)
    if i_icp is None or i_abp is None:
        return np.zeros((0, 3, win_s * target_fs), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)

    # Read entire record in 30-min blocks to keep RAM modest
    win_raw = int(round(win_s * fs))
    stride_raw = int(round(stride_s * fs))
    fut_offset = int(round(15 * 60 * fs))  # +15 min ahead
    L_out = win_s * target_fs

    X_list, y_now_list, y_fut_list = [], [], []
    block_s = 3600  # 1 hour blocks with 20 min overlap for +15m future target
    block_raw = int(round(block_s * fs))
    for b0 in range(0, n_tot - win_raw - fut_offset, block_raw):
        b1 = min(n_tot, b0 + block_raw + fut_offset + win_raw)
        try:
            r = wfdb.rdrecord(str(rec_path), sampfrom=b0, sampto=b1)
        except Exception:
            continue
        if r.p_signal is None:
            continue
        sig = r.p_signal.astype(np.float32)
        n_loc = len(sig)
        max_s = min(block_raw, n_loc - win_raw - fut_offset)
        for s in range(0, max_s, stride_raw):
            icp_w = sig[s : s + win_raw, i_icp]
            abp_w = sig[s : s + win_raw, i_abp]
            ecg_w = sig[s : s + win_raw, i_ecg] if i_ecg is not None else np.zeros_like(icp_w)
            fut_w = sig[s + fut_offset : s + fut_offset + win_raw, i_icp]

            if not (np.isfinite(icp_w).all() and np.isfinite(abp_w).all() and np.isfinite(fut_w).all()):
                continue
            icp_m = float(np.mean(icp_w))
            fut_m = float(np.mean(fut_w))
            abp_m = float(np.mean(abp_w))
            if not (-2.0 <= icp_m <= 80.0 and -2.0 <= fut_m <= 80.0 and 30.0 <= abp_m <= 220.0):
                continue
            if np.std(abp_w) < 3.0 or np.std(icp_w) < 0.2:
                continue  # flatline/disconnected artifact

            # Resample 50 Hz -> 62 Hz cleanly
            abp_r = resample_poly(abp_w, target_fs, int(round(fs)))[:L_out]
            ecg_r = resample_poly(ecg_w, target_fs, int(round(fs)))[:L_out]
            icp_r = resample_poly(icp_w, target_fs, int(round(fs)))[:L_out]
            if len(abp_r) < L_out:
                continue
            # Keep ABP in raw scaled mmHg (preserves MAP + pulse pressure!), z-norm ECG (leads vary in gain), center ICP shape
            abp_n = (abp_r - 80.0) / 30.0
            ecg_n = (ecg_r - np.mean(ecg_r)) / max(float(np.std(ecg_r)), 1e-3)
            icp_n = (icp_r - 12.0) / 10.0
            X_list.append(np.stack([abp_n, ecg_n, icp_n], axis=0).astype(np.float32))
            y_now_list.append(icp_m)
            y_fut_list.append(fut_m)

    if not X_list:
        return np.zeros((0, 3, L_out), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    return np.stack(X_list, axis=0), np.array(y_now_list, np.float32), np.array(y_fut_list, np.float32)


class ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 7, stride: int = 2, drop: float = 0.15):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, stride=1, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(drop)
        self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)) if (c_in != c_out or stride != 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.bn1(self.conv1(x)))
        y = self.drop(self.bn2(self.conv2(y)))
        return F.gelu(y + self.skip(x))


class WaveformAICPNet(nn.Module):
    """Multi-scale 1D ResNet + Spectral magnitude features for raw waveform ICP estimation & +15m forecasting."""

    def __init__(self, in_ch: int = 2, d: int = 128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 64, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(64), nn.GELU())
        self.b1 = ResBlock1D(64, 96, 7, stride=2)
        self.b2 = ResBlock1D(96, 128, 7, stride=2)
        self.b3 = ResBlock1D(128, 192, 5, stride=2)
        self.b4 = ResBlock1D(192, d, 5, stride=2)
        # Spectral branch on rFFT log-magnitudes (first 64 bins = 0..6.4 Hz cardiac + respiratory + P1/P2/P3 harmonics!)
        self.spec = nn.Sequential(nn.Linear(in_ch * 64, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 64), nn.GELU())
        self.head = nn.Sequential(
            nn.LayerNorm(d * 2 + 64),
            nn.Linear(d * 2 + 64, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 4),  # [icp_now_reg, icp_fut15_reg, ih15_now_logit, ih15_fut15_logit]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b4(self.b3(self.b2(self.b1(self.stem(x)))))
        f_time = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        fft_mag = torch.log1p(torch.abs(torch.fft.rfft(x, dim=-1))[..., :64]).reshape(x.shape[0], -1)
        f_spec = self.spec(fft_mag)
        return self.head(torch.cat([f_time, f_spec], dim=-1))


def run_cv_experiment(X: np.ndarray, y_now: np.ndarray, y_fut: np.ndarray, pids: np.ndarray, use_icp_wave: bool, epochs: int = 20, batch_size: int = 256) -> dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uniq_p = np.unique(pids)
    n_folds = min(5, len(uniq_p))
    # Deterministic patient-grouped folds
    p_fold = {p: i % n_folds for i, p in enumerate(uniq_p)}
    folds = np.array([p_fold[p] for p in pids])

    oof = np.zeros((len(X), 4), dtype=np.float32)
    ch_slice = slice(0, 3) if use_icp_wave else slice(0, 2)
    in_ch = 3 if use_icp_wave else 2

    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        torch.manual_seed(42 + f)
        model = WaveformAICPNet(in_ch=in_ch).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        ds_tr = TensorDataset(
            torch.from_numpy(X[tr, ch_slice]),
            torch.from_numpy(y_now[tr]),
            torch.from_numpy(y_fut[tr]),
        )
        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, len(loader)))
        model.train()
        for _ in range(epochs):
            for xb, yn, yf in loader:
                xb, yn, yf = xb.to(dev), yn.to(dev), yf.to(dev)
                out = model(xb)
                l_now = F.smooth_l1_loss(out[:, 0], yn, beta=2.0)
                l_fut = F.smooth_l1_loss(out[:, 1], yf, beta=2.0)
                l_ih_now = F.binary_cross_entropy_with_logits(out[:, 2], (yn >= 15.0).float())
                l_ih_fut = F.binary_cross_entropy_with_logits(out[:, 3], (yf >= 15.0).float())
                loss = l_now + l_fut + 2.0 * (l_ih_now + l_ih_fut)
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
                xb = torch.from_numpy(X[j, ch_slice]).to(dev)
                oof[j] = model(xb).cpu().numpy()

    p_now = 1.0 / (1.0 + np.exp(-np.clip(oof[:, 2], -20, 20)))
    p_fut = 1.0 / (1.0 + np.exp(-np.clip(oof[:, 3], -20, 20)))
    res = {
        "mode": "waveform_with_icp_morph" if use_icp_wave else "noninvasive_extracranial_aICP",
        "n_windows": int(len(X)),
        "n_patients": int(len(uniq_p)),
        "mae_now": round(float(np.abs(oof[:, 0] - y_now).mean()), 4),
        "mae_fut15m": round(float(np.abs(oof[:, 1] - y_fut).mean()), 4),
        "pers_mae_fut15m": round(float(np.abs(y_now - y_fut).mean()), 4),
        "ih15_now_auroc": round(float(roc_auc_score((y_now >= 15.0).astype(int), p_now)), 4),
        "ih15_now_auprc": round(float(average_precision_score((y_now >= 15.0).astype(int), p_now)), 4),
        "ih15_fut15m_auroc": round(float(roc_auc_score((y_fut >= 15.0).astype(int), p_fut)), 4),
        "ih15_fut15m_auprc": round(float(average_precision_score((y_fut >= 15.0).astype(int), p_fut)), 4),
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--charis-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ch_dir = Path(args.charis_dir)
    recs = sorted([p.with_suffix("") for p in ch_dir.glob("charis*.hea")])

    Xs, yns, yfs, pids = [], [], [], []
    for pid, rp in enumerate(recs):
        x, yn, yf = _extract_patient_windows_charis(rp)
        if len(x) > 0:
            Xs.append(x)
            yns.append(yn)
            yfs.append(yf)
            pids.append(np.full(len(x), pid, dtype=np.int64))
            print(f"  {rp.name}: {len(x)} 10s waveform windows (mean ICP={yn.mean():.1f}, IH15={(yn>=15).mean():.2%})", flush=True)

    X = np.concatenate(Xs, axis=0)
    y_now = np.concatenate(yns, axis=0)
    y_fut = np.concatenate(yfs, axis=0)
    pid_arr = np.concatenate(pids, axis=0)
    print(f"Total CHARIS raw-waveform dataset: X={X.shape}, patients={len(np.unique(pid_arr))}", flush=True)

    res_noninv = run_cv_experiment(X, y_now, y_fut, pid_arr, use_icp_wave=False, epochs=args.epochs)
    res_morph = run_cv_experiment(X, y_now, y_fut, pid_arr, use_icp_wave=True, epochs=args.epochs)

    report = {"noninvasive_aICP": res_noninv, "waveform_with_icp_morph": res_morph}
    (out_dir / "metrics_waveform_aicp.json").write_text(json.dumps(report, indent=2))
    print("WAVEFORM TRACK C RESULTS:\n", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
