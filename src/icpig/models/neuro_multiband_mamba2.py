"""NeuroWavelet-Mamba2-48h (Paradigm #14): Causal Multi-Band Physiological Frequency Decomposition
(Artifact <3m | Lundberg B-Wave 3-15m | Lundberg A-Plateau 15-60m | Circadian/Edema >60m) +
Exact 48-Hour Chunkwise Mamba-2 SSD + Spectral-Consistent K=16 Analytical Laplace-Mixture CRPS!

Mechanistic neurocritical-care motivation:
  Intracranial pressure is a physical superposition of four orthogonal frequency regimes:
    - Band 0 (High-Freq / Bedside Artifact, <3 min): coughing, suctioning, transducer flush spikes
    - Band 1 (Lundberg B-Wave / Vasogenic, 3-15 min): cerebral autoregulation oscillations
    - Band 2 (Lundberg A-Wave / Plateau, 15-60 min): acute intracranial hypertension crisis eruptions
    - Band 3 (Ultra-Slow Circadian & Edema Trend, >60 min): 24-48h diurnal & mass-effect baseline drift
  We build a STRICTLY CAUSAL exact-reconstruction multi-scale EMA filterbank (zero future leakage,
  implemented via exact parallel FFT/conv1d causal exponential kernels!) decomposing EVERY normalized
  ICP and hemodynamic channel into 4 exact additive bands (b0 + b1 + b2 + b3 == x), fused via a
  learnable Spectral-Band Gate before our 48-hour exact Mamba-2 SSD stack + K=16 Laplace MCL +
  1D rFFT spectral amplitude consistency loss (preventing over-smoothed trajectories!).
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neuro_deltanet_mcl import laplace_mixture_survival
from .neuro_mamba2_ssd import HemodynamicMamba2SSDBlock
from .neurojepa import RMSNorm, SwiGLU
from .neurojepa_ttt_mcl import (
    annealed_wta_loss,
    exact_laplace_mixture_crps,
    laplace_mixture_quantiles,
)
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


class CausalPhysioFilterbank(nn.Module):
    """Strictly causal 4-band physiological filterbank (exact additive decomposition: sum(bands) == x).

    Uses causal exponential smoothing kernels at tau = (3, 15, 60) steps via fast depthwise conv1d:
      e_3  = CausalEMA(x, tau=3)
      e_15 = CausalEMA(x, tau=15)
      e_60 = CausalEMA(x, tau=60)
      Band 0 (Artifact / High-Freq <3m):   x - e_3
      Band 1 (Lundberg B-Wave 3-15m):      e_3 - e_15
      Band 2 (Lundberg A-Plateau 15-60m):  e_15 - e_60
      Band 3 (Circadian/Edema >60m):       e_60
    Zero future leakage guaranteed by left-only causal padding!
    """

    def __init__(self, taus: tuple[float, float, float] = (3.0, 15.0, 60.0), max_k: int = 180):
        super().__init__()
        self.taus = taus
        self.max_k = max_k
        kernels = []
        for tau in taus:
            k_len = min(max_k, max(8, int(round(4.0 * tau))))
            # Lag l = 0 is present (rightmost element of conv1d kernel!), lag k_len-1 is oldest (leftmost)
            lags = torch.arange(k_len - 1, -1, -1, dtype=torch.float32)
            w = torch.exp(-lags / float(tau))
            w = w / w.sum()
            kernels.append(w)
        # Pad all 3 kernels on the LEFT to max_k so a single grouped conv1d computes all 3 EMAs at once!
        k_stack = torch.stack([F.pad(w, (max_k - len(w), 0)) for w in kernels], dim=0).unsqueeze(1)  # [3, 1, max_k]
        self.register_buffer("ema_kernels", k_stack)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """x, mask: [B, V, L] -> bands [B, V, 4, L] strictly causal & missing-value normalized."""
        B, V, L = x.shape
        xf = (x * mask).float().reshape(B * V, 1, L)
        mf = mask.float().reshape(B * V, 1, L)

        # Left-only causal padding of length (max_k - 1) -> strictly zero future leakage!
        pad = self.max_k - 1
        num = F.conv1d(F.pad(xf, (pad, 0)), self.ema_kernels)  # [B*V, 3, L]
        den = F.conv1d(F.pad(mf, (pad, 0)), self.ema_kernels).clamp_min(1e-4)  # [B*V, 3, L]
        emas = (num / den).view(B, V, 3, L)
        e3, e15, e60 = emas[:, :, 0], emas[:, :, 1], emas[:, :, 2]

        x_clean = (x * mask).float()
        b0 = x_clean - e3          # Artifact / High-Freq (<3m)
        b1 = e3 - e15              # Lundberg B-Wave (3-15m)
        b2 = e15 - e60             # Lundberg A-Plateau (15-60m)
        b3 = e60                   # Circadian / Edema Trend (>60m)
        return torch.stack([b0, b1, b2, b3], dim=2).to(x.dtype)  # [B, V, 4, L]


class NeuroWaveletMamba2Forecaster(nn.Module):
    """48-Hour Causal 4-Band Physiological Filterbank + Exact Mamba-2 SSD + K=16 Analytical Laplace MCL."""

    def __init__(
        self,
        n_vars: int = 11,
        ctx_len: int = 2880,
        patch_len: int = 6,
        hor_len: int = HORIZON_LEN,
        d_model: int = 512,
        n_layers: int = 10,
        n_heads: int = 8,
        d_state: int = 64,
        chunk_size: int = 16,
        n_hypotheses: int = 16,
        recent_len: int = 128,
        min_scale: float = 0.85,
        dropout: float = 0.12,
        n_aux_cov: int = 2,
    ):
        super().__init__()
        assert ctx_len % (patch_len * chunk_size) == 0
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.patch_len = patch_len
        self.n_tokens = ctx_len // patch_len
        self.hor_len = hor_len
        self.d_model = d_model
        self.n_hypotheses = n_hypotheses
        self.min_scale = min_scale
        self.n_aux_cov = n_aux_cov

        self.filterbank = CausalPhysioFilterbank(taus=(3.0, 15.0, 60.0), max_k=180)

        # Per-band patch encoders + dynamic data-dependent Spectral-Band Gate [B, V, T, 4]!
        # Each band contributes [patch_len vals + mean + std + slope] = patch_len + 3 -> 4*(patch_len+3) + patch_len mask
        in_band = patch_len + 3
        self.band_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(in_band, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            for _ in range(4)
        ])
        self.mask_proj = nn.Linear(patch_len + 1, d_model)
        # Dynamic per-token, per-variable spectral band gate (lets model suppress Band 0 artifact spikes!)
        self.band_gate = nn.Sequential(
            nn.Linear(4 * 3 + 1, 64),  # [band_mean, band_std, band_energy] x 4 + obs_frac
            nn.GELU(),
            nn.Linear(64, 4),
        )
        self.var_embed = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.time_embed = nn.Linear(4, d_model)

        self.blocks = nn.ModuleList([
            HemodynamicMamba2SSDBlock(d_model, n_heads=n_heads, d_state=d_state, chunk_size=chunk_size, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)

        # Readout K=16 hypothesis prototypes from final 48h Mamba-2 SSD state S_last
        self.hyp_state_queries = nn.Parameter(torch.randn(n_hypotheses, n_heads, d_state) * 0.02)
        self.hyp_state_proj = nn.Linear(d_model, d_model)

        self.hyp_queries = nn.Parameter(torch.randn(1, n_hypotheses, d_model) * 0.02)
        self.hyp_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.hyp_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.hyp_norm1 = RMSNorm(d_model)
        self.hyp_norm2 = RMSNorm(d_model)
        self.hyp_norm3 = RMSNorm(d_model)
        self.hyp_ffn = SwiGLU(d_model, mult=2.67, dropout=dropout)

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_model)

        # Multi-band additive trajectory head: predicts slow-trend + fast-oscillation delta per hypothesis!
        self.mu_slow_head = nn.Linear(d_model, max(12, hor_len // 5))
        self.mu_fast_head = nn.Linear(d_model, hor_len)
        self.b_head = nn.Linear(d_model, hor_len)
        self.pi_head = nn.Linear(d_model, 1)

        self.bnd_mu_shift = nn.Linear(d_model, hor_len)
        nn.init.zeros_(self.bnd_mu_shift.weight)
        nn.init.zeros_(self.bnd_mu_shift.bias)

        self.aux_cov_head = nn.Linear(d_model, hor_len * n_aux_cov) if n_aux_cov > 0 else None
        self.ih_head = nn.Sequential(
            nn.Linear(2 * d_model + 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 6),
        )

        t_min = torch.linspace(-float(ctx_len), 0.0, self.n_tokens)
        t_feat = torch.stack([
            t_min / 2880.0,
            torch.exp(t_min / 120.0),
            torch.sin(2.0 * math.pi * t_min / 1440.0),
            torch.cos(2.0 * math.pi * t_min / 1440.0),
        ], dim=-1)[None, None, :, :]
        self.register_buffer("time_feat", t_feat)

    def _normalize_inputs(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor, cov_drop_p: float = 0.0):
        B, L = icp_ctx.shape
        ok_i = torch.isfinite(icp_ctx)
        icp_s = icp_ctx[:, -min(360, L):]
        ok_s = torch.isfinite(icp_s)
        d_s = torch.where(ok_s, icp_s - last_icp[:, None], torch.zeros_like(icp_s))
        cnt = ok_s.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        scale = torch.sqrt((d_s ** 2).sum(dim=1, keepdim=True) / cnt + 1e-4).clamp(min=self.min_scale, max=25.0)
        icp_norm = torch.where(ok_i, (icp_ctx - last_icp[:, None]) / scale, torch.zeros_like(icp_ctx)).clamp(-12.0, 12.0)

        ch_vals = [icp_norm.unsqueeze(1)]
        ch_masks = [ok_i.unsqueeze(1)]
        anc_list = [last_icp[:, None]]
        sc_list = [scale]
        cov_masked = cov_ctx

        if cov_ctx is not None and cov_ctx.shape[1] > 0:
            ok_c = torch.isfinite(cov_ctx)
            if self.training and cov_drop_p > 0.0:
                drop = torch.rand(B, cov_ctx.shape[1], 1, device=icp_ctx.device) < cov_drop_p
                ok_c = ok_c & (~drop)
                cov_masked = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)
            c_clean = torch.where(ok_c, cov_ctx, torch.zeros_like(cov_ctx))
            c_cnt = ok_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            c_mean = c_clean.sum(dim=-1, keepdim=True) / c_cnt
            c_var = ((torch.where(ok_c, cov_ctx - c_mean, torch.zeros_like(cov_ctx))) ** 2).sum(dim=-1, keepdim=True) / c_cnt
            c_std = torch.sqrt(c_var + 1e-4).clamp(min=1.0, max=100.0)
            cov_norm = torch.where(ok_c, (cov_ctx - c_mean) / c_std, torch.zeros_like(cov_ctx)).clamp(-10.0, 10.0)
            ch_vals.append(cov_norm)
            ch_masks.append(ok_c)
            anc_list.append(c_mean.squeeze(-1))
            sc_list.append(c_std.squeeze(-1))

        return (
            torch.cat(ch_vals, dim=1),
            torch.cat(ch_masks, dim=1),
            cov_masked,
            torch.cat(anc_list, dim=1),
            torch.cat(sc_list, dim=1),
            scale,
        )

    def forward(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor, cov_drop_p: float = 0.0) -> dict[str, Tensor]:
        B, L = icp_ctx.shape
        vals, masks, cov_masked, anchor_all, scale_all, scale = self._normalize_inputs(icp_ctx, cov_ctx, last_icp, cov_drop_p)
        V, P, T = vals.shape[1], self.patch_len, self.n_tokens

        # 1. Strictly Causal 4-Band Physiological Decomposition: [B, V, 4, L] -> [B, V, 4, T, P]
        bands = self.filterbank(vals, masks.float()).view(B, V, 4, T, P)
        mp = masks.float().view(B, V, T, P)
        obs_frac = mp.mean(dim=-1, keepdim=True)  # [B, V, T, 1]
        mp_cnt = mp.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, V, T, 1]

        band_embs = []
        gate_stats = []
        for bi in range(4):
            bp = bands[:, :, bi]  # [B, V, T, P]
            bm = (bp * mp).sum(dim=-1, keepdim=True) / mp_cnt
            bs = torch.sqrt(((bp - bm) ** 2 * mp).sum(dim=-1, keepdim=True) / mp_cnt + 1e-4)
            bslope = bp[..., -1:] - bp[..., :1]
            b_rms = torch.sqrt((bp ** 2 * mp).sum(dim=-1, keepdim=True) / mp_cnt + 1e-4)
            bf = torch.cat([bp, bm, bs, bslope], dim=-1)
            band_embs.append(self.band_projs[bi](bf))
            gate_stats.extend([bm, bs, b_rms])

        gate_in = torch.cat(gate_stats + [obs_frac], dim=-1)  # [B, V, T, 13]
        band_w = F.softmax(self.band_gate(gate_in), dim=-1)   # [B, V, T, 4] interpretable spectral attention!
        h_band = sum(band_w[..., bi : bi + 1] * band_embs[bi] for bi in range(4))
        h = h_band + self.mask_proj(torch.cat([mp, obs_frac], dim=-1)) + self.var_embed[:, :V, :, :] + self.time_embed(self.time_feat)

        forget_list = []
        S_last = None
        for blk in self.blocks:
            h, S_icp, fg = blk(h)
            forget_list.append(fg)
            S_last = S_icp
        h = self.final_norm(h)
        forget_mean = torch.stack(forget_list, dim=0).mean(dim=0)  # [B, T]

        q_st = F.normalize(self.hyp_state_queries, dim=-1)
        st_read = torch.einsum("khn,bhpn->bkhp", q_st.float(), S_last.float()).reshape(B, self.n_hypotheses, self.d_model).to(h.dtype)
        st_read = self.hyp_state_proj(st_read)

        bnd_tok, _ = self.boundary_net(icp_ctx, cov_masked, anchor_all, scale_all)
        bnd_glob = bnd_tok.mean(dim=1)

        mem = torch.cat([h[:, 0, -24:, :], h[:, 1:, -1, :], bnd_tok], dim=1)
        q = self.hyp_queries.expand(B, -1, -1) + st_read
        q_n = self.hyp_norm1(q)
        sa, _ = self.hyp_self_attn(q_n, q_n, q_n, need_weights=False)
        q = q + sa
        q_n2 = self.hyp_norm2(q)
        ca, _ = self.hyp_cross_attn(q_n2, mem, mem, need_weights=False)
        q = q + ca
        q = q + self.hyp_ffn(self.hyp_norm3(q))

        # Dual-scale trajectory synthesis: smooth low-freq spline trend + sharp high-freq Lundberg residual!
        mu_slow_c = self.mu_slow_head(q).float()  # [B, K, H_c]
        mu_slow = F.interpolate(mu_slow_c, size=self.hor_len, mode="linear", align_corners=True)
        mu_fast = self.mu_fast_head(q).float()
        bnd_shift = self.bnd_mu_shift(bnd_glob).unsqueeze(1).float()
        mu_rel = mu_slow + 0.5 * mu_fast + bnd_shift

        t_ramp = torch.linspace(0.35, 1.35, self.hor_len, device=icp_ctx.device).view(1, 1, self.hor_len)
        b_rel = (F.softplus(self.b_head(q).float()) * 0.45 + 0.08) * t_ramp
        pi_logits = self.pi_head(q).squeeze(-1).float()
        pi = F.softmax(pi_logits, dim=-1)

        mu = last_icp[:, None, None] + scale[:, :, None] * mu_rel
        b = scale[:, :, None] * b_rel

        h_glob = h[:, 0, -1, :].float()
        anc_f = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (mu.mean(dim=1).amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([h_glob, bnd_glob.float(), anc_f], dim=-1))

        out: dict[str, Tensor] = {
            "mu": mu,
            "b": b,
            "pi": pi,
            "ih_logits": ih_logits,
            "forget_icp": forget_mean,
            "icp_band_w": band_w[:, 0, :, :],  # [B, T, 4] for physiological interpretability!
        }
        if self.aux_cov_head is not None and self.n_aux_cov > 0:
            out["aux_cov_pred"] = self.aux_cov_head(h_glob).view(B, self.n_aux_cov, self.hor_len)
        return out


@torch.no_grad()
def _eval_split(model: NeuroWaveletMamba2Forecaster, store_dir: Path, split: str, ctx_len: int, batch_size: int, device: torch.device):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=model.hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    all_q, all_ih, ys, licps, pids = [], [], [], [], []
    all_ent, all_fg_r, all_b0_r, all_bw = [], [], [], []
    all_p10_p, all_p10_y, all_on20, all_dp, all_dt = [], [], [], [], []

    for batch in loader:
        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True) > 0.5

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=0.0)
        mu, b, pi = out["mu"].float(), out["b"].float(), out["pi"].float()
        yq = laplace_mixture_quantiles(mu, b, pi, QUANTILES)
        all_q.append(yq.cpu().numpy())

        ih_head_p = torch.sigmoid(out["ih_logits"].float())
        B, K, H = mu.shape
        surv_list = []
        for thr in IH_THRESHOLDS:
            p_step = laplace_mixture_survival(mu, b, pi, float(thr))  # [B, H]
            for h in (IH_HORIZONS if model.hor_len != 180 else (5, 15, 30)):
                hh = min(h, H)
                ps = torch.sort(p_step[:, :hh], dim=1, descending=True).values
                k_top = min(3 if hh <= 15 else 5, hh)
                surv_list.append(ps[:, :k_top].mean(dim=1))
        ih_mix = torch.stack(surv_list, dim=-1)
        ih_blend = torch.clamp(0.60 * ih_head_p + 0.40 * ih_mix, 0.0, 1.0)
        all_ih.append(ih_blend.cpu().numpy())

        ent = -(pi * torch.log(pi.clamp_min(1e-8))).sum(dim=1)
        all_ent.append(ent.cpu().numpy())

        y_z = torch.where(ym, y, torch.zeros_like(y))
        mf = ym.float()
        cnt = mf.sum(dim=-1).clamp_min(1.0)
        above_p = (mu >= 20.0).float().view(B * K, 1, H)
        hit10_p = (pi * (F.avg_pool1d(above_p, 10, stride=1) >= 0.999).any(dim=-1).view(B, K).float()).sum(dim=1)
        above_y = ((y_z >= 20.0) & ym).float().unsqueeze(1)
        hit10_y = (F.avg_pool1d(above_y, 10, stride=1) >= 0.999).any(dim=-1).squeeze(1).float()
        all_p10_p.append(hit10_p.cpu().numpy())
        all_p10_y.append(hit10_y.cpu().numpy())
        all_on20.append((last_icp < 19.0).cpu().numpy())

        dp = (pi * F.relu(mu - 20.0).sum(dim=-1)).sum(dim=1)
        dt = (F.relu(y_z - 20.0) * mf).sum(dim=-1) * (float(H) / cnt)
        all_dp.append(dp.cpu().numpy())
        all_dt.append(dt.cpu().numpy())

        fg = out["forget_icp"].float().cpu().numpy()
        bw = out["icp_band_w"].float().cpu().numpy()  # [B, T, 4]
        all_bw.append(bw.mean(axis=1))
        icp_np = icp.cpu().numpy().reshape(B, model.n_tokens, model.patch_len)
        with np.errstate(all="ignore"):
            p_rng = np.nanmax(icp_np, axis=-1) - np.nanmin(icp_np, axis=-1)
        for bi in range(B):
            ok_t = np.isfinite(p_rng[bi]) & np.isfinite(fg[bi])
            if ok_t.sum() >= 20 and np.std(p_rng[bi, ok_t]) > 1e-4:
                if np.std(fg[bi, ok_t]) > 1e-6:
                    all_fg_r.append(float(np.corrcoef(fg[bi, ok_t], p_rng[bi, ok_t])[0, 1]))
                if np.std(bw[bi, ok_t, 0]) > 1e-6:
                    all_b0_r.append(float(np.corrcoef(bw[bi, ok_t, 0], p_rng[bi, ok_t])[0, 1]))

        ym_np = batch["y_mask"].numpy().astype(bool)
        ys.append(np.where(ym_np, batch["y"].numpy(), np.nan))
        licps.append(batch["last_icp"].numpy())
        pids.append(batch["pid"].numpy())

    y_q_np = np.concatenate(all_q, axis=0).astype(np.float32)
    ih_np = np.concatenate(all_ih, axis=0).astype(np.float32)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if model.hor_len != 180 else (5, 15, 30))]
    ih_dict = {k: ih_np[:, i] for i, k in enumerate(ih_keys)}
    m = evaluate_forecasts(np.concatenate(ys), y_q_np, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict)

    p10p, p10y, on20 = np.concatenate(all_p10_p), np.concatenate(all_p10_y), np.concatenate(all_on20)
    dp_all, dt_all = np.concatenate(all_dp), np.concatenate(all_dt)
    bw_m = np.concatenate(all_bw, axis=0).mean(axis=0).tolist()
    wm: dict[str, Any] = {
        "effective_modes": round(float(math.exp(float(np.mean(np.concatenate(all_ent))))), 2),
        "forget_spike_corr": round(float(np.mean(all_fg_r)), 4) if all_fg_r else float("nan"),
        "artifact_band_spike_corr": round(float(np.mean(all_b0_r)), 4) if all_b0_r else float("nan"),
        "band_weights_art_B_A_circ": [round(float(x), 4) for x in bw_m],
        "dose20_mae_mmhg_min": round(float(np.mean(np.abs(dp_all - dt_all))), 3),
        "dose20_spearman": round(float(spearmanr(dp_all, dt_all).statistic), 4) if np.std(dt_all) > 0 else float("nan"),
    }
    if p10y.sum() >= 3 and (1 - p10y).sum() >= 3:
        wm["plateau10m_ih20_auroc"] = round(float(roc_auc_score(p10y, p10p)), 4)
    if p10y[on20].sum() >= 3 and (1 - p10y[on20]).sum() >= 3:
        wm["onset_plateau10m_ih20_auroc"] = round(float(roc_auc_score(p10y[on20], p10p[on20])), 4)
    m["wavelet_mamba2"] = wm
    return m, y_q_np, ih_dict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--ctx-len", type=int, default=2880)
    ap.add_argument("--patch-len", type=int, default=6)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--n-hypotheses", type=int, default=16)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--cov-drop-p", type=float, default=0.16)
    ap.add_argument("--aux-cov-w", type=float, default=0.08)
    ap.add_argument("--spec-w", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ds_tr = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
    n_vars = 1 + int(ds_tr[0]["cov_ctx"].shape[0])
    aux_pos = list(ds_tr.aux_cov_pos)

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
        all_ds = ConcatDataset([ds_tr, ds_ex])
        w1 = ds_tr.base.patient_sample_weights(0.5)
        w2 = ds_ex.base.patient_sample_weights(0.5)
        w_all = np.concatenate([0.52 * w1 / max(w1.sum(), 1e-8), 0.48 * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded NeuroWavelet-Mamba2-48h: {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = ds_tr.base.patient_sample_weights(0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroWaveletMamba2Forecaster(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=args.hor_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_state=args.d_state,
        chunk_size=args.chunk_size,
        n_hypotheses=args.n_hypotheses,
        n_aux_cov=len(aux_pos),
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] NeuroWavelet-Mamba2-48h params={n_p:.2f}M (L={args.ctx_len}, H={args.hor_len})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95), fused=torch.cuda.is_available())
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)
    ih_pw = torch.full((6,), 2.0, device=device)

    best_crps = float("inf")
    best_path = args.out_dir / f"best_{args.run_name}.pt"
    eval_every = max(650, args.steps // 10)
    it = iter(loader)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        prog = step / float(args.steps)
        lr_m = (step / 400.0) if step <= 400 else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - 400) / max(1, args.steps - 400))))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_m

        eps_relax = 0.45 * (1.0 - prog) + 0.12 * prog
        temp_wta = max(0.35, 2.0 * ((0.35 / 2.0) ** prog))

        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True)
        ok_y = ym > 0.5
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

        mu_f, b_f, pi_f = out["mu"].float(), out["b"].float(), out["pi"].float()
        y_z = torch.where(ok_y, y, torch.zeros_like(y))

        l_crps = exact_laplace_mixture_crps(mu_f, b_f, pi_f, y_z, ok_y)
        l_wta, l_nll = annealed_wta_loss(mu_f, b_f, pi_f, y_z, ok_y, eps_relax=eps_relax, temp=temp_wta)

        # 1D rFFT spectral amplitude consistency on complete-horizon samples (preserves Lundberg wave dynamics!)
        full_ok = ok_y.all(dim=1)
        if args.spec_w > 0 and full_ok.any():
            mu_mean = (pi_f.unsqueeze(-1) * mu_f).sum(dim=1)
            dp_s = mu_mean[full_ok] - last_icp[full_ok, None]
            dy_s = y_z[full_ok] - last_icp[full_ok, None]
            f_p = torch.abs(torch.fft.rfft(dp_s, dim=-1)) / math.sqrt(float(args.hor_len))
            f_y = torch.abs(torch.fft.rfft(dy_s, dim=-1)) / math.sqrt(float(args.hor_len))
            l_spec = F.smooth_l1_loss(f_p, f_y, beta=1.0)
        else:
            l_spec = l_crps.new_tensor(0.0)

        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        l_ih = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        l_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp)

        loss = l_crps + 0.22 * l_wta + 0.18 * l_nll + args.spec_w * l_spec + 0.22 * l_ih + 0.12 * l_rank

        if args.aux_cov_w > 0 and "cov_y" in batch and "aux_cov_pred" in out and aux_pos:
            cy = batch["cov_y"][:, aux_pos, :].to(device, non_blocking=True)
            cm = batch["cov_y_mask"][:, aux_pos, :].to(device, non_blocking=True)
            l_aux = (F.smooth_l1_loss(out["aux_cov_pred"].float(), torch.where(cm > 0.5, cy, torch.zeros_like(cy)), beta=2.0, reduction="none") * cm).sum() / cm.sum().clamp_min(1.0)
            loss = loss + args.aux_cov_w * l_aux

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
        if torch.isfinite(gn):
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.996).add_(pm, alpha=0.004)

        if step % 250 == 0 or step == 1:
            bw = out["icp_band_w"].detach().float().mean(dim=(0, 1)).cpu().numpy()
            ent = float(-(pi_f.detach() * torch.log(pi_f.detach().clamp_min(1e-8))).sum(dim=1).mean())
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={float(loss.detach()):.4f} "
                f"crps={float(l_crps.detach()):.4f} spec={float(l_spec.detach()):.3f} effK={math.exp(ent):.1f} "
                f"bw=[{bw[0]:.2f},{bw[1]:.2f},{bw[2]:.2f},{bw[3]:.2f}] elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % eval_every == 0 or step == args.steps:
            val_m, _, _ = _eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.eval_batch_size, device)
            wm = val_m["wavelet_mamba2"]
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={val_m['mae_all']:.4f} CRPS={val_m['crps_all']:.4f} "
                f"Skill={val_m['skill_all']:+.4f} Cov90={val_m['cov90_all']:.4f} r(fg)={wm['forget_spike_corr']} "
                f"r(b0)={wm['artifact_band_spike_corr']} bw={wm['band_weights_art_B_A_circ']} "
                f"IH20={val_m.get('auroc_ih20_30m')} Ons20={val_m.get('onset_auroc_ih20_30m')}",
                flush=True,
            )
            if val_m["crps_all"] < best_crps:
                best_crps = val_m["crps_all"]
                torch.save({"model": ema_model.state_dict(), "val_crps": best_crps, "args": vars(args)}, best_path)

    ck = torch.load(best_path, map_location=device, weights_only=False)
    ema_model.load_state_dict(ck["model"])
    report: dict[str, Any] = {}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, yq, ih_d = _eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.eval_batch_size, device)
        report[sp] = m
        sd = {"y_q": yq}
        sd.update({f"ih_{k}": v for k, v in ih_d.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **sd)
        wm = m["wavelet_mamba2"]
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} r(fg)={wm['forget_spike_corr']} "
            f"bw={wm['band_weights_art_B_A_circ']} IH20={m.get('auroc_ih20_30m')} Ons20={m.get('onset_auroc_ih20_30m')} "
            f"Plat10m={wm.get('plateau10m_ih20_auroc')} OnsPlat={wm.get('onset_plateau10m_ih20_auroc')}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"[{args.run_name}] DONE! Best Val CRPS={best_crps:.4f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
