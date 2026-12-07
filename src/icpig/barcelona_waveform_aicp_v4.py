"""Track C v4 (Paradigm #13): NeuroWave-TransAtlantic-v4 — Self-Supervised Masked Cross-Modal Waveform
Pretraining + Beat-Aligned Arterial Pulse Morphology + Causal Session-Context Transformer + Deep CORAL
Alignment for Strictly Zero-ICP Non-Invasive Intracranial Pressure (aICP) across EU Barcelona & US MIMIC-III!

Why v4 leaps past v3.5 (which already slashed EU->US MAE -66% from 13.77 -> 4.62 mmHg via transducer-invariance):
  1. Beat-Aligned Arterial Compliance Morphology (Windkessel Physics):
       Extracts beat-averaged ABP & PPG pulse templates (ensemble average aligned to peak +dP/dt), measuring
       systolic upstroke time, P1/P2/dicrotic augmentation ratios, diastolic decay tau (cerebral vascular
       resistance proxy!), pulse pressure variability (PPV), heart-rate variability (RMSSD / SDNN), and
       multi-band ABP-ECG-PPG-RESP spectral coherence — strictly dimensionless & transducer-invariant!
  2. Self-Supervised Masked Cross-Modal Pretraining (Zero ICP Labels!):
       Pretrains a Multi-Scale Spectral-Dilated ResNet-Conformer encoder on masked temporal blocks of
       [ABP, ECG, PLETH, RESP] + cross-channel ECG->ABP/PPG waveform reconstruction. Evaluated under TWO
       strict regimes for EU->US transfer:
         (a) STRICT ZERO-SHOT (pretrain + train strictly on EU only; zero US waveforms ever seen!)
         (b) UNSUPERVISED TRANS-ATLANTIC DOMAIN ADAPTATION (pretrain + Deep CORAL alignment using
             unlabeled US [ABP, ECG, PLETH, RESP] ONLY — ZERO US ICP labels!)
  3. Causal Session-Context Transformer (Zero Future Leakage!):
       In real ICU monitoring, bedside non-invasive waveforms arrive as a causal stream across a patient's
       stay. A causal Transformer over the patient's chronological 10-second window embeddings tracks
       evolving Cushing reflex / compliance drift across the session without ever peeking at future windows!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .barcelona_waveform_aicp_v3 import _bundle_eval, _fit_predict_gbdt
from .barcelona_waveform_aicp_v35 import _transducer_invariant_preprocess, extract_transducer_invariant_features


def extract_beat_compliance_features(X_clean: np.ndarray, fs: float = 62.5) -> np.ndarray:
    """Beat-aligned arterial pulse Windkessel morphology + HRV + PPV (strictly transducer-invariant!)."""
    N, C, L = X_clean.shape
    out = np.zeros((N, 24), dtype=np.float32)
    win_pre = int(0.18 * fs)   # 180 ms before +dP/dt peak
    win_post = int(0.54 * fs)  # 540 ms after +dP/dt peak
    tpl_len = win_pre + win_post

    for i in range(N):
        bp, ecg, ppg = X_clean[i, 0], X_clean[i, 1], X_clean[i, 2]
        dbp = np.diff(bp) * fs
        thr = float(np.quantile(dbp, 0.90))
        min_dist = int(0.32 * fs)  # max ~187 bpm
        peaks: list[int] = []
        last_p = -min_dist
        for k in range(win_pre + 1, L - win_post - 2):
            if dbp[k] > thr and dbp[k] >= dbp[k - 1] and dbp[k] >= dbp[k + 1] and (k - last_p) >= min_dist:
                peaks.append(k)
                last_p = k

        if len(peaks) < 3:
            continue

        # 1. Beat-to-beat timing (HR, SDNN, RMSSD, Cushing bradycardia / autonomic tone)
        rr_s = np.diff(peaks) / fs
        rr_ok = rr_s[(rr_s >= 0.30) & (rr_s <= 1.80)]
        if len(rr_ok) >= 2:
            hr_bpm = float(60.0 / max(np.mean(rr_ok), 0.3))
            sdnn = float(np.std(rr_ok))
            rmssd = float(np.sqrt(np.mean(np.diff(rr_ok) ** 2))) if len(rr_ok) >= 3 else 0.0
            rr_cv = float(sdnn / max(np.mean(rr_ok), 0.3))
        else:
            hr_bpm, sdnn, rmssd, rr_cv = 75.0, 0.0, 0.0, 0.0

        # 2. Ensemble-averaged ABP beat template + beat-to-beat PPV (respiratory modulation!)
        beats = np.stack([bp[p - win_pre : p + win_post] for p in peaks], axis=0)  # [B_cnt, tpl_len]
        beat_pp = beats.max(axis=1) - beats.min(axis=1)
        pp_med = float(np.median(beat_pp)) + 1e-4
        ppv = float((np.quantile(beat_pp, 0.90) - np.quantile(beat_pp, 0.10)) / pp_med)
        spv = float((np.quantile(beats.max(axis=1), 0.90) - np.quantile(beats.max(axis=1), 0.10)) / (float(np.mean(bp)) + 1e-4))

        tpl = np.median(beats, axis=0)
        t_min = float(np.min(tpl[:win_pre + 4]))
        t_max = float(np.max(tpl))
        t_rng = max(t_max - t_min, 1.0)
        tpl_n = (tpl - t_min) / t_rng  # normalized [0, 1] pulse shape (100% transducer gain/offset invariant!)

        idx_sys = int(np.argmax(tpl_n[: win_pre + int(0.25 * fs)]))
        upstroke_ms = float((idx_sys - win_pre) * 1000.0 / fs)
        # Early systolic (P1), late systolic/tidal (P2 ~150-240ms), dicrotic (P3 ~260-380ms), late diastolic
        p1 = float(np.mean(tpl_n[max(0, idx_sys - 1) : min(tpl_len, idx_sys + 2)]))
        p2_s = min(tpl_len - 2, idx_sys + int(0.10 * fs))
        p2_e = min(tpl_len, idx_sys + int(0.22 * fs))
        p2 = float(np.mean(tpl_n[p2_s:p2_e])) if p2_e > p2_s else 0.5
        p3_s = min(tpl_len - 2, idx_sys + int(0.24 * fs))
        p3_e = min(tpl_len, idx_sys + int(0.38 * fs))
        p3 = float(np.mean(tpl_n[p3_s:p3_e])) if p3_e > p3_s else 0.3
        late_dia = float(np.mean(tpl_n[-int(0.12 * fs):]))

        # Windkessel diastolic decay slope (log(P_dia) / dt -> inversely related to R*C!)
        d_start = min(tpl_len - 4, idx_sys + int(0.20 * fs))
        d_seg = tpl_n[d_start:]
        if len(d_seg) >= 4:
            x_t = np.arange(len(d_seg), dtype=np.float32) / fs
            log_d = np.log(np.clip(d_seg, 0.05, 1.5))
            wk_slope = float(np.polyfit(x_t, log_d, 1)[0])
        else:
            wk_slope = 0.0

        # Pulse area (MAP-dia)/PP equivalent + width at 50% amplitude (systolic ejection fraction proxy)
        area_n = float(np.mean(tpl_n))
        width50 = float(np.mean(tpl_n >= 0.5))
        width80 = float(np.mean(tpl_n >= 0.8))

        # 3. Beat-aligned PPG pulse template & ABP-PPG waveform correlation (peripheral vs central compliance!)
        if float(np.std(ppg)) > 1e-4:
            ppg_beats = np.stack([ppg[p - win_pre : p + win_post] for p in peaks], axis=0)
            ppg_tpl = np.median(ppg_beats, axis=0)
            ppg_rng = max(float(ppg_tpl.max() - ppg_tpl.min()), 1e-4)
            ppg_n = (ppg_tpl - float(ppg_tpl.min())) / ppg_rng
            ppg_sys_idx = int(np.argmax(ppg_n))
            ppg_lag_ms = float((ppg_sys_idx - idx_sys) * 1000.0 / fs)
            ppg_area = float(np.mean(ppg_n))
            ppg_w50 = float(np.mean(ppg_n >= 0.5))
            abp_ppg_shape_r = float(np.corrcoef(tpl_n, ppg_n)[0, 1]) if (np.std(tpl_n) > 1e-4 and np.std(ppg_n) > 1e-4) else 0.0
        else:
            ppg_lag_ms, ppg_area, ppg_w50, abp_ppg_shape_r = 0.0, 0.0, 0.0, 0.0

        # Cushing Index proxy: MAP / HR (high MAP + bradycardia = classic Cushing triad!)
        cushing_idx = float(np.mean(bp) / max(hr_bpm, 30.0))
        shock_idx = float(hr_bpm / max(float(np.quantile(bp, 0.95)), 40.0))
        n_beats_norm = float(len(peaks) / max(L / fs, 1.0))

        out[i] = np.nan_to_num([
            hr_bpm, sdnn, rmssd, rr_cv, ppv, spv, upstroke_ms,
            p1, p2, p3, p2 / (p1 + 1e-4), p3 / (p1 + 1e-4), late_dia,
            wk_slope, area_n, width50, width80,
            ppg_lag_ms, ppg_area, ppg_w50, abp_ppg_shape_r,
            cushing_idx, shock_idx, n_beats_norm,
        ], nan=0.0, posinf=0.0, neginf=0.0)
    return out


class MultiScaleResBlock1D(nn.Module):
    """Multi-scale dilated residual conv block with InstanceNorm (hardware-gain invariant!)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 2, dropout: float = 0.1):
        super().__init__()
        c_mid = c_out // 2
        self.b1 = nn.Conv1d(c_in, c_mid, kernel_size=5, stride=stride, padding=2, bias=False)
        self.b2 = nn.Conv1d(c_in, c_out - c_mid, kernel_size=11, stride=stride, padding=5, bias=False)
        self.in1 = nn.InstanceNorm1d(c_out, affine=True)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=5, padding=2, bias=False)
        self.in2 = nn.InstanceNorm1d(c_out, affine=True)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(c_out, max(16, c_out // 4), 1),
            nn.GELU(),
            nn.Conv1d(max(16, c_out // 4), c_out, 1),
            nn.Sigmoid(),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False) if (c_in != c_out or stride != 1) else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.cat([self.b1(x), self.b2(x)], dim=1)
        h = F.gelu(self.in1(h))
        h = self.drop(self.in2(self.conv2(h)))
        h = h * self.se(h)
        return F.gelu(h + self.skip(x))


class NeuroWaveSessionNet(nn.Module):
    """Multi-Scale Waveform Encoder + Spectral Branch + Windkessel Fusion + Causal Session Transformer."""

    def __init__(self, n_feat: int, d_emb: int = 192, n_heads: int = 4, n_sess_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, 48, kernel_size=15, stride=2, padding=7, bias=False),
            nn.InstanceNorm1d(48, affine=True),
            nn.GELU(),
        )
        self.enc = nn.Sequential(
            MultiScaleResBlock1D(48, 96, stride=2, dropout=dropout),
            MultiScaleResBlock1D(96, 144, stride=2, dropout=dropout),
            MultiScaleResBlock1D(144, 192, stride=2, dropout=dropout),
            MultiScaleResBlock1D(192, d_emb, stride=2, dropout=dropout),
        )
        # Lightweight spectral (log-FFT magnitude) branch for harmonic compliance signature
        self.spec_mlp = nn.Sequential(
            nn.Linear(4 * 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
        )
        self.feat_mlp = nn.Sequential(
            nn.Linear(n_feat, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * d_emb + 64 + 128, d_emb),
            nn.LayerNorm(d_emb),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Self-supervised masked reconstruction decoder (predicts downsampled 4-ch waveform from unmasked context)
        self.ssl_dec = nn.Sequential(
            nn.ConvTranspose1d(d_emb, 96, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.ConvTranspose1d(96, 48, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 4, kernel_size=3, padding=1),
        )
        # Causal Session-Context Transformer across chronological windows of a patient stay!
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_emb, nhead=n_heads, dim_feedforward=2 * d_emb,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.sess_tf = nn.TransformerEncoder(enc_layer, num_layers=n_sess_layers)
        self.sess_norm = nn.LayerNorm(d_emb)
        # Predict [icp_now, icp_fut15m, logit_ih15_now, logit_ih20_now, logit_ih20_fut15m]
        self.head = nn.Linear(d_emb, 5)

    def encode_waveform_seq(self, x: Tensor) -> Tensor:
        return self.enc(self.stem(x))  # [N, d_emb, L']

    def encode_window(self, x: Tensor, feat: Tensor) -> Tensor:
        h_seq = self.encode_waveform_seq(x)  # [N, d_emb, L']
        h_avg = h_seq.mean(dim=-1)
        h_std = h_seq.std(dim=-1)
        # Low-frequency harmonic log-spectrum (0..12 Hz -> first 64 bins)
        spec = torch.log1p(torch.abs(torch.fft.rfft(x.float(), dim=-1))[..., 1:65]).reshape(x.shape[0], -1)
        h_sp = self.spec_mlp(spec.to(x.dtype))
        h_ft = self.feat_mlp(feat)
        return self.fuse(torch.cat([h_avg, h_std, h_sp, h_ft], dim=-1))

    def ssl_loss(self, x: Tensor) -> Tensor:
        """Masked temporal block + cross-channel reconstruction SSL loss (100% zero ICP labels!)."""
        B, C, L = x.shape
        x_in = x.clone()
        mask = torch.zeros((B, 1, L), device=x.device, dtype=torch.bool)
        # Mask 2 contiguous 1.5s blocks per window + randomly drop 1 non-ABP channel 30% of the time
        blk = int(L * 0.16)
        for _ in range(2):
            s = torch.randint(0, max(1, L - blk), (B,), device=x.device)
            for bi in range(B):
                mask[bi, :, s[bi] : s[bi] + blk] = True
        x_in = x_in.masked_fill(mask, 0.0)
        drop_ch = (torch.rand(B, device=x.device) < 0.30)
        if drop_ch.any():
            ch_id = torch.randint(1, 4, (B,), device=x.device)
            for bi in torch.where(drop_ch)[0]:
                x_in[bi, ch_id[bi], :] = 0.0

        h_seq = self.encode_waveform_seq(x_in)
        rec = self.ssl_dec(h_seq)
        tgt = F.interpolate(x, size=rec.shape[-1], mode="linear", align_corners=False)
        m_ds = F.interpolate(mask.float(), size=rec.shape[-1], mode="nearest")
        # Emphasize masked regions + cross-channel reconstruction
        w = 1.0 + 3.0 * m_ds
        return (F.smooth_l1_loss(rec, tgt, reduction="none") * w).mean()

    def forward_sessions(self, x_seq: Tensor, f_seq: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Causal session forward. x_seq: [S, T, 4, L], f_seq: [S, T, F], pad_mask: [S, T] bool (True=pad)."""
        S, T, C, L = x_seq.shape
        emb = self.encode_window(x_seq.reshape(S * T, C, L), f_seq.reshape(S * T, -1)).reshape(S, T, -1)
        causal_mask = torch.triu(torch.ones((T, T), device=x_seq.device, dtype=torch.bool), diagonal=1)
        h = self.sess_norm(self.sess_tf(emb, mask=causal_mask, src_key_padding_mask=pad_mask))
        out = self.head(h)
        return out, h


def _coral_loss(src: Tensor, tgt: Tensor) -> Tensor:
    """Deep CORAL (Sun & Saenko) second-order covariance + mean alignment across continents (zero target labels!)."""
    if src.shape[0] < 4 or tgt.shape[0] < 4:
        return src.new_tensor(0.0)
    ms, mt = src.mean(dim=0), tgt.mean(dim=0)
    cs = ((src - ms).T @ (src - ms)) / max(1, src.shape[0] - 1)
    ct = ((tgt - mt).T @ (tgt - mt)) / max(1, tgt.shape[0] - 1)
    d = float(src.shape[1])
    return F.mse_loss(ms, mt) + ((cs - ct) ** 2).sum() / (4.0 * d * d)


def _pack_sessions(X: np.ndarray, F_in: np.ndarray, sid: np.ndarray, yn: np.ndarray | None = None, yf: np.ndarray | None = None):
    """Pack chronological windows per session for zero-leakage causal session modeling."""
    uniq = np.unique(sid)
    seqs = []
    for s in uniq:
        idx = np.where(sid == s)[0]
        # Chunk very long sessions into causal blocks of <=64 windows
        for st in range(0, len(idx), 64):
            sl = idx[st : st + 64]
            item = {"idx": sl, "X": X[sl], "F": F_in[sl]}
            if yn is not None and yf is not None:
                item["yn"] = yn[sl]
                item["yf"] = yf[sl]
            seqs.append(item)
    return seqs


def _collate_sessions(batch: list[dict[str, np.ndarray]], dev: torch.device):
    S = len(batch)
    T_max = max(len(b["X"]) for b in batch)
    C, L = batch[0]["X"].shape[1], batch[0]["X"].shape[2]
    Fd = batch[0]["F"].shape[1]
    X_pad = np.zeros((S, T_max, C, L), dtype=np.float32)
    F_pad = np.zeros((S, T_max, Fd), dtype=np.float32)
    pad_m = np.ones((S, T_max), dtype=bool)
    yn_pad = np.zeros((S, T_max), dtype=np.float32)
    yf_pad = np.zeros((S, T_max), dtype=np.float32)
    has_y = "yn" in batch[0]
    for i, b in enumerate(batch):
        t = len(b["X"])
        X_pad[i, :t] = b["X"]
        F_pad[i, :t] = b["F"]
        pad_m[i, :t] = False
        if has_y:
            yn_pad[i, :t] = b["yn"]
            yf_pad[i, :t] = b["yf"]
    out = {
        "X": torch.from_numpy(X_pad).to(dev),
        "F": torch.from_numpy(F_pad).to(dev),
        "pad": torch.from_numpy(pad_m).to(dev),
    }
    if has_y:
        out["yn"] = torch.from_numpy(yn_pad).to(dev)
        out["yf"] = torch.from_numpy(yf_pad).to(dev)
    return out


def _fit_predict_neurowave_v4(
    X_tr: np.ndarray,
    F_tr: np.ndarray,
    sid_tr: np.ndarray,
    yn_tr: np.ndarray,
    yf_tr: np.ndarray,
    X_te: np.ndarray,
    F_te: np.ndarray,
    sid_te: np.ndarray,
    dev: torch.device,
    ssl_epochs: int = 20,
    sup_epochs: int = 45,
    seed: int = 42,
    X_unlab_tgt: np.ndarray | None = None,
    F_unlab_tgt: np.ndarray | None = None,
    sid_unlab_tgt: np.ndarray | None = None,
) -> np.ndarray:
    """Train NeuroWave-v4 (SSL pretrain + Causal Session Transformer + optional Unsupervised Deep CORAL)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fit robust feature scaler strictly on training (+ unlabeled target if UDA mode!)
    F_stat = np.concatenate([F_tr, F_unlab_tgt], axis=0) if F_unlab_tgt is not None else F_tr
    mu_f = np.median(F_stat, axis=0, keepdims=True).astype(np.float32)
    iqr_f = (np.quantile(F_stat, 0.75, axis=0, keepdims=True) - np.quantile(F_stat, 0.25, axis=0, keepdims=True)).astype(np.float32)
    sd_f = np.where(iqr_f > 1e-4, iqr_f / 1.349, np.std(F_stat, axis=0, keepdims=True) + 1e-4).astype(np.float32)

    F_tr_s = np.clip((F_tr - mu_f) / sd_f, -6.0, 6.0)
    F_te_s = np.clip((F_te - mu_f) / sd_f, -6.0, 6.0)

    model = NeuroWaveSessionNet(n_feat=F_tr.shape[1], d_emb=192, n_heads=4, n_sess_layers=2, dropout=0.18).to(dev)

    # Stage 1: Self-Supervised Masked Waveform Pretraining (zero ICP labels!)
    X_ssl = np.concatenate([X_tr, X_unlab_tgt], axis=0) if X_unlab_tgt is not None else X_tr
    opt_ssl = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    bs_ssl = 128
    model.train()
    for ep in range(ssl_epochs):
        perm = rng.permutation(len(X_ssl))
        for st in range(0, len(X_ssl), bs_ssl):
            xb = torch.from_numpy(X_ssl[perm[st : st + bs_ssl]]).to(dev)
            if len(xb) < 8:
                continue
            opt_ssl.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.ssl_loss(xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt_ssl.step()

    # Stage 2: Supervised Causal Session Training (+ optional Deep CORAL on unlabeled target continent!)
    tr_seqs = _pack_sessions(X_tr, F_tr_s, sid_tr, yn_tr, yf_tr)
    tgt_seqs = None
    if X_unlab_tgt is not None and F_unlab_tgt is not None and sid_unlab_tgt is not None:
        F_u_s = np.clip((F_unlab_tgt - mu_f) / sd_f, -6.0, 6.0)
        tgt_seqs = _pack_sessions(X_unlab_tgt, F_u_s, sid_unlab_tgt)

    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sup_epochs, eta_min=2e-5)

    for ep in range(sup_epochs):
        model.train()
        perm = rng.permutation(len(tr_seqs))
        for st in range(0, len(tr_seqs), 12):
            sub = [tr_seqs[k] for k in perm[st : st + 12]]
            b = _collate_sessions(sub, dev)
            valid = ~b["pad"]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, h_src = model.forward_sessions(b["X"], b["F"], b["pad"])
            pf = pred.float()
            yn_v, yf_v = b["yn"][valid], b["yf"][valid]
            p_v = pf[valid]

            ok_n = torch.isfinite(yn_v)
            ok_f = torch.isfinite(yf_v)
            l_reg_n = F.smooth_l1_loss(p_v[ok_n, 0], yn_v[ok_n], beta=2.0) if ok_n.any() else pf.new_tensor(0.0)
            l_reg_f = F.smooth_l1_loss(p_v[ok_f, 1], yf_v[ok_f], beta=2.0) if ok_f.any() else pf.new_tensor(0.0)
            l_c15 = F.binary_cross_entropy_with_logits(p_v[ok_n, 2], (yn_v[ok_n] >= 15.0).float()) if ok_n.any() else pf.new_tensor(0.0)
            l_c20 = F.binary_cross_entropy_with_logits(p_v[ok_n, 3], (yn_v[ok_n] >= 20.0).float()) if ok_n.any() else pf.new_tensor(0.0)
            l_f20 = F.binary_cross_entropy_with_logits(p_v[ok_f, 4], (yf_v[ok_f] >= 20.0).float()) if ok_f.any() else pf.new_tensor(0.0)
            loss = l_reg_n + 0.85 * l_reg_f + 1.4 * (l_c15 + l_c20 + l_f20)

            # Optional Unsupervised Trans-Atlantic Deep CORAL alignment (zero target ICP labels!)
            if tgt_seqs is not None:
                ti = rng.choice(len(tgt_seqs), size=min(8, len(tgt_seqs)), replace=False)
                bt = _collate_sessions([tgt_seqs[k] for k in ti], dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, h_tgt = model.forward_sessions(bt["X"], bt["F"], bt["pad"])
                loss = loss + 0.65 * _coral_loss(h_src[valid].float(), h_tgt[~bt["pad"]].float())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()

    # Deterministic causal evaluation on test sessions
    model.eval()
    te_seqs = _pack_sessions(X_te, F_te_s, sid_te)
    preds = np.zeros((len(X_te), 5), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(te_seqs), 16):
            sub = te_seqs[st : st + 16]
            b = _collate_sessions(sub, dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, _ = model.forward_sessions(b["X"], b["F"], b["pad"])
            of = out.float().cpu().numpy()
            for i, item in enumerate(sub):
                t = len(item["idx"])
                pr = of[i, :t].copy()
                pr[:, 2:] = 1.0 / (1.0 + np.exp(-np.clip(pr[:, 2:], -15.0, 15.0)))
                preds[item["idx"]] = pr
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcn-dir", type=Path, required=True)
    ap.add_argument("--us-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ssl-epochs", type=int, default=22)
    ap.add_argument("--sup-epochs", type=int, default=48)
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

    # Strict transducer-invariant preprocessing + Windkessel beat-aligned compliance morphology!
    X_eu = _transducer_invariant_preprocess(X_eu_raw)
    X_us = _transducer_invariant_preprocess(X_us_raw)
    F_eu_base = extract_transducer_invariant_features(X_eu, sid_eu, fs=62.5)
    F_us_base = extract_transducer_invariant_features(X_us, sid_us, fs=62.5)
    B_eu = extract_beat_compliance_features(X_eu, fs=62.5)
    B_us = extract_beat_compliance_features(X_us, fs=62.5)
    F_eu = np.concatenate([F_eu_base, B_eu], axis=1).astype(np.float32)
    F_us = np.concatenate([F_us_base, B_us], axis=1).astype(np.float32)

    X_eu_nn, X_us_nn = X_eu.copy(), X_us.copy()
    X_eu_nn[:, 0, :] = (X_eu_nn[:, 0, :] - 80.0) / 25.0
    X_us_nn[:, 0, :] = (X_us_nn[:, 0, :] - 80.0) / 25.0
    print(f"[TrackC-v4 NeuroWave-Session] EU={len(X_eu)} win | US={len(X_us)} win | feats={F_eu.shape[1]} (incl. 24 Windkessel beat feats!) ({time.time()-t0:.1f}s)", flush=True)

    def _make_folds(s_arr: np.ndarray, seed: int = 42) -> np.ndarray:
        uniq = np.unique(s_arr)
        perm = np.random.default_rng(seed).permutation(uniq)
        mp = {s: i % 5 for i, s in enumerate(perm)}
        return np.array([mp[s] for s in s_arr])

    folds_eu, folds_us = _make_folds(sid_eu, 42), _make_folds(sid_us, 42)
    report: dict[str, Any] = {
        "cohort": "neurowave_v4_ssl_windkessel_causal_session_62.5hz_aICP",
        "eu_windows": int(len(X_eu)),
        "eu_sessions": int(len(np.unique(sid_eu))),
        "us_windows": int(len(X_us)),
        "us_sessions": int(len(np.unique(sid_us))),
        "n_features": int(F_eu.shape[1]),
    }

    # 1. EU 5-fold patient-grouped CV
    og, on = np.zeros((len(X_eu), 5), np.float32), np.zeros((len(X_eu), 5), np.float32)
    for f in range(5):
        tr, te = folds_eu != f, folds_eu == f
        og[te] = _fit_predict_gbdt(F_eu[tr], yn_eu[tr], yf_eu[tr], F_eu[te], seed=42 + f)
        on[te] = _fit_predict_neurowave_v4(
            X_eu_nn[tr], F_eu[tr], sid_eu[tr], yn_eu[tr], yf_eu[tr],
            X_eu_nn[te], F_eu[te], sid_eu[te], dev, args.ssl_epochs, args.sup_epochs, seed=100 + f,
        )
    report["eu_only_5fold_cv"] = _bundle_eval(yn_eu, yf_eu, sid_eu, og, on)
    print("[v4 EU-only 5-fold CV]", json.dumps(report["eu_only_5fold_cv"]["hybrid"], indent=2), flush=True)

    # 2. US 5-fold patient-grouped CV
    ug, un = np.zeros((len(X_us), 5), np.float32), np.zeros((len(X_us), 5), np.float32)
    for f in range(5):
        tr, te = folds_us != f, folds_us == f
        ug[te] = _fit_predict_gbdt(F_us[tr], yn_us[tr], yf_us[tr], F_us[te], seed=42 + f)
        un[te] = _fit_predict_neurowave_v4(
            X_us_nn[tr], F_us[tr], sid_us[tr], yn_us[tr], yf_us[tr],
            X_us_nn[te], F_us[te], sid_us[te], dev, args.ssl_epochs, args.sup_epochs, seed=200 + f,
        )
    report["us_only_5fold_cv"] = _bundle_eval(yn_us, yf_us, sid_us, ug, un)
    print("[v4 US-only 5-fold CV]", json.dumps(report["us_only_5fold_cv"]["hybrid"], indent=2), flush=True)

    # 3. STRICT ZERO-SHOT EU -> US (ZERO US waveforms seen anywhere!)
    z_e2u_g = _fit_predict_gbdt(F_eu, yn_eu, yf_eu, F_us, seed=88)
    z_e2u_n = _fit_predict_neurowave_v4(
        X_eu_nn, F_eu, sid_eu, yn_eu, yf_eu, X_us_nn, F_us, sid_us,
        dev, args.ssl_epochs, args.sup_epochs, seed=400,
    )
    report["zeroshot_eu_to_us"] = _bundle_eval(yn_us, yf_us, sid_us, z_e2u_g, z_e2u_n)
    print("[v4 STRICT ZERO-SHOT EU -> US]", json.dumps(report["zeroshot_eu_to_us"]["hybrid"], indent=2), flush=True)

    # 4. UNSUPERVISED TRANS-ATLANTIC UDA EU -> US (SSL + Deep CORAL on unlabeled US waveforms; ZERO US ICP labels!)
    u_e2u_n = _fit_predict_neurowave_v4(
        X_eu_nn, F_eu, sid_eu, yn_eu, yf_eu, X_us_nn, F_us, sid_us,
        dev, args.ssl_epochs, args.sup_epochs, seed=450,
        X_unlab_tgt=X_us_nn, F_unlab_tgt=F_us, sid_unlab_tgt=sid_us,
    )
    report["unsupervised_uda_eu_to_us"] = _bundle_eval(yn_us, yf_us, sid_us, z_e2u_g, u_e2u_n)
    print("[v4 UNSUPERVISED UDA EU -> US (0 US ICP labels!)]", json.dumps(report["unsupervised_uda_eu_to_us"]["hybrid"], indent=2), flush=True)

    # 5. STRICT ZERO-SHOT US -> EU & UNSUPERVISED UDA US -> EU
    z_u2e_g = _fit_predict_gbdt(F_us, yn_us, yf_us, F_eu, seed=77)
    z_u2e_n = _fit_predict_neurowave_v4(
        X_us_nn, F_us, sid_us, yn_us, yf_us, X_eu_nn, F_eu, sid_eu,
        dev, args.ssl_epochs, args.sup_epochs, seed=300,
    )
    report["zeroshot_us_to_eu"] = _bundle_eval(yn_eu, yf_eu, sid_eu, z_u2e_g, z_u2e_n)
    u_u2e_n = _fit_predict_neurowave_v4(
        X_us_nn, F_us, sid_us, yn_us, yf_us, X_eu_nn, F_eu, sid_eu,
        dev, args.ssl_epochs, args.sup_epochs, seed=350,
        X_unlab_tgt=X_eu_nn, F_unlab_tgt=F_eu, sid_unlab_tgt=sid_eu,
    )
    report["unsupervised_uda_us_to_eu"] = _bundle_eval(yn_eu, yf_eu, sid_eu, z_u2e_g, u_u2e_n)
    print("[v4 STRICT ZERO-SHOT US -> EU]", json.dumps(report["zeroshot_us_to_eu"]["hybrid"], indent=2), flush=True)
    print("[v4 UNSUPERVISED UDA US -> EU]", json.dumps(report["unsupervised_uda_us_to_eu"]["hybrid"], indent=2), flush=True)

    # 6. Joint Trans-Atlantic 5-fold patient-grouped CV
    jeg, jen = np.zeros((len(X_eu), 5), np.float32), np.zeros((len(X_eu), 5), np.float32)
    jug, jun = np.zeros((len(X_us), 5), np.float32), np.zeros((len(X_us), 5), np.float32)
    for f in range(5):
        tr_eu, te_eu = folds_eu != f, folds_eu == f
        tr_us, te_us = folds_us != f, folds_us == f
        X_tr = np.concatenate([X_eu_nn[tr_eu], X_us_nn[tr_us]], axis=0)
        F_tr = np.concatenate([F_eu[tr_eu], F_us[tr_us]], axis=0)
        sid_tr = np.concatenate([sid_eu[tr_eu], sid_us[tr_us]], axis=0)
        yn_tr, yf_tr = np.concatenate([yn_eu[tr_eu], yn_us[tr_us]]), np.concatenate([yf_eu[tr_eu], yf_us[tr_us]])
        X_te = np.concatenate([X_eu_nn[te_eu], X_us_nn[te_us]], axis=0)
        F_te = np.concatenate([F_eu[te_eu], F_us[te_us]], axis=0)
        sid_te = np.concatenate([sid_eu[te_eu], sid_us[te_us]], axis=0)
        pg = _fit_predict_gbdt(F_tr, yn_tr, yf_tr, F_te, seed=500 + f)
        pn = _fit_predict_neurowave_v4(
            X_tr, F_tr, sid_tr, yn_tr, yf_tr, X_te, F_te, sid_te,
            dev, args.ssl_epochs, args.sup_epochs, seed=600 + f,
        )
        n_e = int(te_eu.sum())
        jeg[te_eu], jug[te_us] = pg[:n_e], pg[n_e:]
        jen[te_eu], jun[te_us] = pn[:n_e], pn[n_e:]
    report["joint_transatlantic_eval_eu"] = _bundle_eval(yn_eu, yf_eu, sid_eu, jeg, jen)
    report["joint_transatlantic_eval_us"] = _bundle_eval(yn_us, yf_us, sid_us, jug, jun)
    print("[v4 JOINT -> EU]", json.dumps(report["joint_transatlantic_eval_eu"]["hybrid"], indent=2), flush=True)
    print("[v4 JOINT -> US]", json.dumps(report["joint_transatlantic_eval_us"]["hybrid"], indent=2), flush=True)

    (args.out / "metrics_transatlantic_aicp_v4.json").write_text(json.dumps(report, indent=2))
    print(f"[TrackC-v4] DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
