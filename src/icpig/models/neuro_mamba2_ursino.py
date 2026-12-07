"""NeuroMamba2-UrsinoPhysics-MCL: 48-Hour Exact Mamba-2 SSD + Differentiable Ursino-Marmarou Cerebral Autoregulation ODE + K=16 Laplace CRPS.

Brand-New Frontier Paradigm #11:
  Unites our two sharpest mechanistic discoveries in a single end-to-end 48-hour differentiable physics architecture:
    1. 48-Hour Exact ICML'24 Mamba-2 SSD Encoder (L=2880, T=480): filters two full circadian cycles of coupled
       ABP/CPP/ICP/PRx physiology while spontaneously rejecting transient ICU suction/cough artifacts via its forget gate.
    2. Differentiable Ursino-Marmarou Coupled (ICP, ABP) ODE Integrator: infers patient-specific biophysical parameters
       (elastance k_E, CSF outflow g_csf, autoregulation gain g_auto, equilibrium u_eq, elastance volatility alpha_E)
       and rolls out the exact coupled Monro-Kellie trajectory mu_phys(t) + elastance-amplified volatility envelope sig_phys(t).
    3. K=16 Analytical Laplace-Mixture MCL Residual Branches: models multi-modal clinical bifurcations (plateau waves,
       treatment response, rebound spikes) around mu_phys(t) with zero Monte-Carlo sampling noise!
  Simultaneously audits THREE zero-supervision mechanistic signals across all 4 hospitals:
    - Spearman r(forget_gate, |dICP|)       [artifact spike rejection]
    - Spearman r(g_auto, PRx_10m)           [cerebrovascular autoregulation recovery]
    - Spearman r(k_E, recent_ICP_vol)       [Monro-Kellie intracranial elastance recovery]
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
from .neurojepa import RMSNorm
from .neurojepa_ttt_mcl import (
    annealed_wta_loss,
    exact_laplace_mixture_crps,
    laplace_mixture_quantiles,
)
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


class NeuroMamba2UrsinoPhysicsMCL(nn.Module):
    """48-Hour Mamba-2 SSD -> Differentiable Ursino-Marmarou Cerebral Autoregulation ODE -> K=16 Laplace MCL."""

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

        self.patch_embed = nn.Sequential(
            nn.Linear(2 * patch_len + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_embed = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.time_embed = nn.Linear(4, d_model)

        self.blocks = nn.ModuleList([
            HemodynamicMamba2SSDBlock(d_model, n_heads=n_heads, d_state=d_state, chunk_size=chunk_size, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.state_fuse = nn.Sequential(
            nn.Linear(d_model * 3 + n_heads, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_model)

        # Shift-invariant Biophysical Ursino-Marmarou Parameter Estimator
        self.phys_head = nn.Sequential(
            RMSNorm(d_model * 2 + 4),
            nn.Linear(d_model * 2 + 4, 256),
            nn.SiLU(),
            nn.Linear(256, 7),  # [k_E, g_csf, u_eq, g_auto, g_abp, uA_eq, alpha_E]
        )

        # K=16 Laplace-Mixture Residual Bifurcation Head (around differentiable physics trajectory!)
        self.hyp_embed = nn.Parameter(torch.randn(1, n_hypotheses, d_model) * 0.04)
        self.hyp_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + 7, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.mu_res_head = nn.Linear(d_model, hor_len)
        self.b_head = nn.Linear(d_model, hor_len)
        self.pi_head = nn.Linear(d_model, 1)

        self.ih_head = nn.Sequential(
            nn.Linear(d_model * 2 + 12, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 6),
        )

    def _patchify_48h(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        B, L = icp_ctx.shape
        raw = torch.cat([icp_ctx.unsqueeze(1), cov_ctx], dim=1)
        V = raw.shape[1]
        ok = torch.isfinite(raw)

        icp_s = icp_ctx[:, -min(360, L):]
        ok_i = torch.isfinite(icp_s)
        di = torch.where(ok_i, icp_s - last_icp[:, None], torch.zeros_like(icp_s))
        sc_i = torch.sqrt((di ** 2).sum(dim=1, keepdim=True) / ok_i.float().sum(dim=1, keepdim=True).clamp_min(1.0) + 1e-4).clamp(min=self.min_scale, max=25.0)
        anc_list = [last_icp[:, None]]
        sc_list = [sc_i]
        if cov_ctx.shape[1] > 0:
            ok_c = torch.isfinite(cov_ctx)
            cc = torch.where(ok_c, cov_ctx, torch.zeros_like(cov_ctx))
            cnt = ok_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            cm = cc.sum(dim=-1, keepdim=True) / cnt
            cv = (torch.where(ok_c, cov_ctx - cm, torch.zeros_like(cov_ctx)) ** 2).sum(dim=-1, keepdim=True) / cnt
            cs = torch.sqrt(cv + 1e-4).clamp(min=1.0, max=100.0)
            # Last observed value for ABP anchor (cov index 0)
            t_idx = torch.arange(L, device=icp_ctx.device).view(1, 1, L)
            lp = torch.where(ok_c, t_idx, torch.full_like(t_idx, -1)).amax(dim=-1).clamp_min(0)
            last_c = torch.gather(cc, dim=-1, index=lp.unsqueeze(-1)).squeeze(-1)
            has_c = ok_c.any(dim=-1)
            anc_c = torch.where(has_c, last_c, cm.squeeze(-1))
            anc_list.append(anc_c)
            sc_list.append(cs.squeeze(-1))
        anchor = torch.cat(anc_list, dim=1)
        scale = torch.cat(sc_list, dim=1)

        normed = torch.where(ok, (raw - anchor.unsqueeze(-1)) / scale.unsqueeze(-1), torch.zeros_like(raw)).clamp(-10.0, 10.0)
        T, P = self.n_tokens, self.patch_len
        p_val = normed.view(B, V, T, P)
        p_obs = ok.float().view(B, V, T, P)
        p_cnt = p_obs.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_mean = (p_val * p_obs).sum(dim=-1, keepdim=True) / p_cnt
        p_std = torch.sqrt((((p_val - p_mean) ** 2) * p_obs).sum(dim=-1, keepdim=True) / p_cnt + 1e-4)
        p_frac = p_obs.mean(dim=-1, keepdim=True)
        tok_in = torch.cat([p_val, p_obs, p_mean, p_std, p_frac], dim=-1)
        return tok_in, anchor, scale, ok.float().mean(dim=-1)

    def _integrate_ursino_ode(
        self,
        k_E: Tensor,
        g_csf: Tensor,
        u_eq: Tensor,
        g_auto: Tensor,
        g_abp: Tensor,
        uA_eq: Tensor,
        alpha_E: Tensor,
        sc_icp: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Integrate coupled dimensionless Ursino-Marmarou (u_P, u_A) ODE over hor_len steps in fp32!
        Returns:
          u_P_traj: [B, H] relative ICP trajectory in units of sc_icp
          u_A_traj: [B, H] relative ABP trajectory in units of sc_abp
          el_vol:   [B, H] Monro-Kellie exponential elastance volatility multiplier >= 1.0
        """
        B = k_E.shape[0]
        uP = torch.zeros(B, device=k_E.device, dtype=torch.float32)
        uA = torch.zeros(B, device=k_E.device, dtype=torch.float32)
        uP_list, uA_list, el_list = [], [], []
        # 2 substeps per minute for rock-solid RK2 midpoint stability!
        dt = 0.5
        sc_f = sc_icp.squeeze(-1).float()
        for _ in range(self.hor_len):
            for _sub in range(2):
                # Monro-Kellie exponential compliance factor exp(k_E * dICP)
                el_fac = torch.exp((k_E * uP * sc_f).clamp(-1.5, 1.5))
                duA = -g_abp * (uA - uA_eq)
                duP = el_fac * (-g_csf * (uP - u_eq) + g_auto * uA)
                uP_mid = (uP + 0.5 * dt * duP).clamp(-8.0, 8.0)
                uA_mid = (uA + 0.5 * dt * duA).clamp(-8.0, 8.0)
                el_mid = torch.exp((k_E * uP_mid * sc_f).clamp(-1.5, 1.5))
                duA2 = -g_abp * (uA_mid - uA_eq)
                duP2 = el_mid * (-g_csf * (uP_mid - u_eq) + g_auto * uA_mid)
                uP = (uP + dt * duP2).clamp(-8.0, 8.0)
                uA = (uA + dt * duA2).clamp(-8.0, 8.0)
            el_now = 1.0 + alpha_E * (torch.exp((k_E * uP * sc_f).clamp(-1.5, 1.5)) - 1.0).clamp(-0.35, 1.5)
            uP_list.append(uP)
            uA_list.append(uA)
            el_list.append(el_now)
        return torch.stack(uP_list, dim=1), torch.stack(uA_list, dim=1), torch.stack(el_list, dim=1)

    def forward(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor, cov_drop_p: float = 0.0) -> dict[str, Tensor]:
        B = icp_ctx.shape[0]
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=icp_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)
        cov_kept = torch.isfinite(cov_in).any(dim=-1)

        tok_in, anchor, scale, obs_rate = self._patchify_48h(icp_ctx, cov_in, last_icp)
        h = self.patch_embed(tok_in) + self.var_embed
        t_pos = torch.linspace(0.0, 1.0, self.n_tokens, device=icp_ctx.device)
        t_feat = torch.stack([t_pos, torch.sin(2.0 * math.pi * t_pos * 2.0), torch.cos(2.0 * math.pi * t_pos * 2.0), torch.log1p(t_pos * 48.0) / 4.0], dim=-1)
        h = h + self.time_embed(t_feat).view(1, 1, self.n_tokens, -1)

        fg_list = []
        S_last = None
        for blk in self.blocks:
            h, S_last, fg_icp = blk(h)
            fg_list.append(fg_icp)
        h = self.final_norm(h)

        h_icp = h[:, 0]
        s_norm = torch.log1p(S_last.float().norm(dim=(-1, -2))).to(h.dtype)
        h_glob = self.state_fuse(torch.cat([h_icp[:, -1], h_icp[:, -16:].mean(dim=1), h_icp.mean(dim=1), s_norm], dim=-1))

        mem_tok, _ = self.boundary_net(icp_ctx, cov_in, anchor, scale)
        b_glob = mem_tok.mean(dim=1)

        # Shift-invariant biophysical parameter estimation (NO absolute anchor levels!)
        sc_icp = scale[:, :1]
        sc_abp = scale[:, 1:2] if scale.shape[1] > 1 else sc_icp
        abp_obs = obs_rate[:, 1] if obs_rate.shape[1] > 1 else torch.zeros(B, device=icp_ctx.device)
        sc_feat = torch.stack([
            torch.log(sc_icp.squeeze(-1).clamp_min(0.1)),
            torch.log(sc_abp.squeeze(-1).clamp_min(0.1)),
            abp_obs,
            obs_rate[:, 0],
        ], dim=-1).to(h.dtype)
        phys_raw = self.phys_head(torch.cat([h_glob, b_glob, sc_feat], dim=-1)).float()

        k_E = 0.005 + 0.145 * torch.sigmoid(phys_raw[:, 0])
        g_csf = 0.003 + 0.077 * torch.sigmoid(phys_raw[:, 1])
        u_eq = 2.0 * torch.tanh(phys_raw[:, 2])
        g_auto = 0.35 * torch.tanh(phys_raw[:, 3])
        g_abp = 0.005 + 0.095 * torch.sigmoid(phys_raw[:, 4])
        uA_eq = 2.0 * torch.tanh(phys_raw[:, 5])
        alpha_E = 0.60 * torch.sigmoid(phys_raw[:, 6])

        with torch.amp.autocast("cuda", enabled=False):
            uP_phys, uA_phys, el_vol = self._integrate_ursino_ode(k_E, g_csf, u_eq, g_auto, g_abp, uA_eq, alpha_E, sc_icp)

        phys_vec = torch.stack([k_E * 10.0, g_csf * 15.0, u_eq, g_auto * 3.0, g_abp * 15.0, uA_eq, alpha_E], dim=-1).to(h.dtype)
        K = self.n_hypotheses
        cond = torch.cat([h_glob + 0.5 * b_glob, phys_vec], dim=-1).unsqueeze(1).expand(B, K, -1)
        hyp_h = self.hyp_mlp(torch.cat([cond, self.hyp_embed.expand(B, -1, -1)], dim=-1))

        mu_rel = uP_phys.unsqueeze(1) + self.mu_res_head(hyp_h).float()
        t_ramp = torch.linspace(0.35, 1.35, self.hor_len, device=icp_ctx.device).view(1, 1, self.hor_len)
        b_rel = (F.softplus(self.b_head(hyp_h).float() - 0.5) * t_ramp + 0.08) * el_vol.unsqueeze(1)
        pi = F.softmax(self.pi_head(hyp_h).float().squeeze(-1), dim=-1)

        mu = last_icp[:, None, None].float() + sc_icp[:, :, None].float() * mu_rel.clamp(-12.0, 12.0)
        b = (sc_icp[:, :, None].float() * b_rel).clamp(min=0.12, max=25.0)
        abp_phys_pred = anchor[:, 1:2].float() + sc_abp.float() * uA_phys if anchor.shape[1] > 1 else None

        mean_traj = (pi.unsqueeze(-1) * mu).sum(dim=1)
        spread = (pi.unsqueeze(-1) * b).sum(dim=1)
        h1, h2 = min(15, self.hor_len), min(30, self.hor_len)
        anc_f = torch.stack([
            (last_icp.float() - 15.0) / 5.0,
            (last_icp.float() - 20.0) / 5.0,
            sc_icp.squeeze(-1).float() / 5.0,
            (mean_traj[:, :h1].amax(dim=1) - 20.0) / 5.0,
            (mean_traj[:, :h2].amax(dim=1) - 20.0) / 5.0,
            (mean_traj.amax(dim=1) - 20.0) / 5.0,
            (mean_traj.amax(dim=1) - last_icp.float()) / 5.0,
            spread.mean(dim=1) / 5.0,
            k_E * 10.0,
            g_auto * 3.0,
            g_csf * 15.0,
            uP_phys.amax(dim=1),
        ], dim=-1).to(h.dtype)
        ih_logits = self.ih_head(torch.cat([h_glob, b_glob, anc_f], dim=-1))

        return {
            "mu": mu,
            "b": b,
            "pi": pi,
            "mu_phys": last_icp[:, None].float() + sc_icp.float() * uP_phys,
            "abp_phys_pred": abp_phys_pred,
            "ih_logits": ih_logits,
            "forget_icp": torch.stack(fg_list, dim=0).mean(dim=0),
            "k_E": k_E,
            "g_auto": g_auto,
            "g_csf": g_csf,
            "cov_kept": cov_kept,
        }


@torch.no_grad()
def _eval_split(model: NeuroMamba2UrsinoPhysicsMCL, store_dir: Path, split: str, ctx_len: int, batch_size: int, device: torch.device, hor_len: int = HORIZON_LEN):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    all_q7, all_ih, all_p10, all_ent, all_orac = [], [], [], [], []
    all_fg, all_di = [], []
    all_ke, all_vol, all_gauto, all_prx = [], [], [], []
    all_ys, all_licps, all_pids = [], [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(device)
        cov = batch["cov_ctx"].to(device)
        last_icp = batch["last_icp"].to(device)
        y_gt = batch["y"].to(device)
        y_m = batch["y_mask"].to(device) > 0.5
        ym_np = batch["y_mask"].numpy().astype(bool)
        all_ys.append(np.where(ym_np, batch["y"].numpy(), np.nan))
        all_licps.append(batch["last_icp"].numpy())
        all_pids.append(batch["pid"].numpy())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=0.0)
        mu, b, pi = out["mu"].float(), out["b"].float(), out["pi"].float()
        all_q7.append(laplace_mixture_quantiles(mu, b, pi, list(QUANTILES)).cpu().numpy())

        p_head = torch.sigmoid(out["ih_logits"].float())
        surv15 = laplace_mixture_survival(mu, b, pi, 15.0)
        surv20 = laplace_mixture_survival(mu, b, pi, 20.0)
        h1, h2 = min(15, hor_len), min(30, hor_len)
        p_traj = torch.stack([
            surv15[:, :h1].topk(min(3, h1), dim=1).values.mean(dim=1),
            surv15[:, :h2].topk(min(5, h2), dim=1).values.mean(dim=1),
            surv15.topk(min(5, hor_len), dim=1).values.mean(dim=1),
            surv20[:, :h1].topk(min(3, h1), dim=1).values.mean(dim=1),
            surv20[:, :h2].topk(min(5, h2), dim=1).values.mean(dim=1),
            surv20.topk(min(5, hor_len), dim=1).values.mean(dim=1),
        ], dim=-1)
        all_ih.append((0.60 * p_head + 0.40 * p_traj).cpu().numpy())

        mu_roll = mu.unfold(2, 10, 1).amin(dim=-1)
        all_p10.append((pi * (mu_roll.amax(dim=-1) >= 20.0).float()).sum(dim=-1).cpu().numpy())
        all_ent.append((-(pi * torch.log(pi.clamp_min(1e-8))).sum(dim=-1)).cpu().numpy())
        err_k = ((mu - y_gt.unsqueeze(1)).abs() * y_m.unsqueeze(1).float()).sum(dim=-1) / y_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        all_orac.append(err_k.amin(dim=-1).cpu().numpy())

        # Audit 1: Mamba-2 forget gate vs patch |dICP|
        icp_p = icp.view(icp.shape[0], model.n_tokens, model.patch_len)
        ok_p = torch.isfinite(icp_p).all(dim=-1)
        dicp_p = icp_p.amax(dim=-1) - icp_p.amin(dim=-1)
        if ok_p.any():
            all_fg.append(out["forget_icp"].float()[ok_p].cpu().numpy()[::16])
            all_di.append(dicp_p[ok_p].cpu().numpy()[::16])

        # Audit 2 & 3: Ursino k_E vs recent ICP volatility, g_auto vs PRx_10m (cov index 8)
        all_ke.append(out["k_E"].float().cpu().numpy())
        all_gauto.append(out["g_auto"].float().cpu().numpy())
        icp_rec = icp[:, -60:].float().cpu().numpy()
        all_vol.append(np.nanstd(icp_rec, axis=1))
        if cov.shape[1] > 8:
            prx_rec = cov[:, 8, -60:].float().cpu().numpy()
            all_prx.append(np.nanmean(prx_rec, axis=1))

    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_arr = np.clip(np.concatenate(all_ih, axis=0).astype(np.float32), 0.0, 1.0)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in IH_HORIZONS]
    ih_dict = {k: ih_arr[:, i] for i, k in enumerate(ih_keys)}

    yt = np.concatenate(all_ys, axis=0)
    licp_np = np.concatenate(all_licps, axis=0)
    pid_np = np.concatenate(all_pids, axis=0)
    m = evaluate_forecasts(yt, y_q, licp_np, pid_np, ih_probs=ih_dict)

    p10_p = np.concatenate(all_p10, axis=0)
    yt_f = np.nan_to_num(yt, nan=-999.0)
    roll10 = np.lib.stride_tricks.sliding_window_view(yt_f, 10, axis=1).min(axis=-1)
    y_plat10 = (roll10.max(axis=1) >= 20.0).astype(np.int32)
    on20 = licp_np < 19.0

    r_fg = r_ke = r_ga = float("nan")
    if all_fg:
        fga, dia = np.concatenate(all_fg), np.concatenate(all_di)
        if len(fga) > 50 and np.std(fga) > 1e-6 and np.std(dia) > 1e-6:
            r_fg = float(spearmanr(fga, dia).statistic)
    ke_a, vol_a = np.concatenate(all_ke), np.concatenate(all_vol)
    ok_kv = np.isfinite(ke_a) & np.isfinite(vol_a)
    if ok_kv.sum() > 50 and np.std(ke_a[ok_kv]) > 1e-6 and np.std(vol_a[ok_kv]) > 1e-6:
        r_ke = float(spearmanr(ke_a[ok_kv], vol_a[ok_kv]).statistic)
    if all_prx:
        ga_a, prx_a = np.concatenate(all_gauto), np.concatenate(all_prx)
        ok_gp = np.isfinite(ga_a) & np.isfinite(prx_a)
        if ok_gp.sum() > 50 and np.std(ga_a[ok_gp]) > 1e-6 and np.std(prx_a[ok_gp]) > 1e-6:
            r_ga = float(spearmanr(ga_a[ok_gp], prx_a[ok_gp]).statistic)

    m["mamba2_ursino"] = {
        "effective_modes": round(float(math.exp(float(np.mean(np.concatenate(all_ent))))), 2),
        "oracle_top16_mae": round(float(np.mean(np.concatenate(all_orac))), 4),
        "spearman_forget_vs_dICP": round(r_fg, 4) if math.isfinite(r_fg) else None,
        "spearman_kE_vs_vol": round(r_ke, 4) if math.isfinite(r_ke) else None,
        "spearman_gauto_vs_PRx": round(r_ga, 4) if math.isfinite(r_ga) else None,
        "onset_plateau10m_ih20_auroc": round(float(roc_auc_score(y_plat10[on20], p10_p[on20])), 4) if 3 <= y_plat10[on20].sum() <= on20.sum() - 3 else None,
    }
    return m, y_q, ih_dict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--primary-frac", type=float, default=0.55)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--ctx-len", type=int, default=2880)
    ap.add_argument("--patch-len", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--n-hypotheses", type=int, default=16)
    ap.add_argument("--wta-min-temp", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=48)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--eval-every", type=int, default=650)
    ap.add_argument("--lr", type=float, default=2.6e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--phys-w", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ds_tr = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=HORIZON_LEN, return_cov_future=True)
    n_vars = 1 + int(ds_tr[0]["cov_ctx"].shape[0])

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=HORIZON_LEN, return_cov_future=True)
        all_ds = ConcatDataset([ds_tr, ds_ex])
        w1 = ds_tr.base.patient_sample_weights(0.5)
        w2 = ds_ex.base.patient_sample_weights(0.5)
        pf = float(args.primary_frac)
        w_all = np.concatenate([pf * w1 / max(w1.sum(), 1e-8), (1.0 - pf) * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x NeuroMamba2-UrsinoPhysics-MCL: {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = ds_tr.base.patient_sample_weights(0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroMamba2UrsinoPhysicsMCL(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=HORIZON_LEN,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_state=args.d_state,
        chunk_size=args.chunk_size,
        n_hypotheses=args.n_hypotheses,
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] NeuroMamba2-UrsinoPhysics-MCL params={n_p:.2f}M (L={args.ctx_len}, T={model.n_tokens}, K={args.n_hypotheses})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95), fused=torch.cuda.is_available())
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)
    ih_pw = torch.full((6,), 2.0, device=device)

    best_crps = float("inf")
    best_path = args.out_dir / f"best_{args.run_name}.pt"
    it = iter(loader)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        prog = step / float(args.steps)
        lr_cur = args.lr * (step / 250.0) if step <= 250 else args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - 250) / max(1, args.steps - 250))))
        for g in opt.param_groups:
            g["lr"] = lr_cur

        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        y_m = batch["y_mask"].to(device, non_blocking=True) > 0.5
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

        mu, b, pi = out["mu"].float(), out["b"].float(), out["pi"].float()
        y_z = torch.where(y_m, y, torch.zeros_like(y))
        crps_loss = exact_laplace_mixture_crps(mu, b, pi, y_z, y_m)
        wta_temp = max(args.wta_min_temp, 2.0 * (args.wta_min_temp / 2.0) ** prog)
        eps_relax = max(0.05, 0.30 * (1.0 - prog))
        wta_loss, nll_loss = annealed_wta_loss(mu, b, pi, y_z, y_m, eps_relax=eps_relax, temp=wta_temp)

        # Direct physics trajectory supervision (ensures ODE drift learns real physiology!)
        l_phys_icp = (F.smooth_l1_loss(out["mu_phys"].float(), y_z, reduction="none") * y_m.float()).sum() / y_m.float().sum().clamp_min(1.0)
        l_phys_abp = torch.zeros((), device=device)
        if out["abp_phys_pred"] is not None and "cov_y" in batch:
            abp_y = batch["cov_y"][:, 0, :].to(device, non_blocking=True)
            abp_m = batch["cov_y_mask"][:, 0, :].to(device, non_blocking=True) * out["cov_kept"][:, 0:1].float()
            if abp_m.sum() > 10:
                abp_z = torch.where(abp_m > 0.5, abp_y, torch.zeros_like(abp_y))
                l_phys_abp = (F.smooth_l1_loss((out["abp_phys_pred"].float() - abp_z) / 10.0, torch.zeros_like(abp_z), reduction="none") * abp_m).sum() / abp_m.sum().clamp_min(1.0)

        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        ih_bce = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        ih_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp)

        loss = crps_loss + 0.25 * wta_loss + 0.15 * nll_loss + args.phys_w * (l_phys_icp + 0.5 * l_phys_abp) + 0.25 * ih_bce + 0.12 * ih_rank

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            continue
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        dec = args.ema if step > 100 else 0.94
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        if step % 250 == 0 or step == 1:
            ent_b = float(-(pi.detach() * torch.log(pi.detach().clamp_min(1e-8))).sum(dim=-1).mean())
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={float(loss.detach()):.4f} crps={float(crps_loss.detach()):.4f} "
                f"phys={float(l_phys_icp.detach()):.3f} effK={math.exp(ent_b):.1f} kE={float(out['k_E'].detach().mean()):.3f} "
                f"gA={float(out['g_auto'].detach().mean()):.3f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = _eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.eval_batch_size, device)
            mu_m = vm["mamba2_ursino"]
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} r(fg)={mu_m['spearman_forget_vs_dICP']} "
                f"r(kE)={mu_m['spearman_kE_vs_vol']} r(gA)={mu_m['spearman_gauto_vs_PRx']}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                torch.save({"state_dict": ema_model.state_dict(), "step": step, "val": vm}, best_path)

    if best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        ema_model.load_state_dict(ck["state_dict"])

    report: dict[str, Any] = {"tag": args.run_name, "arch": "neuro_mamba2_ursino_mcl", "params": int(n_p * 1e6), "ctx_len": args.ctx_len}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = _eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.eval_batch_size, device)
        report[sp] = m
        save_d = {"y_q": y_q}
        save_d.update({f"ih_{k}": v for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        mu_m = m["mamba2_ursino"]
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} Plat10m={mu_m['onset_plateau10m_ih20_auroc']} "
            f"r(fg)={mu_m['spearman_forget_vs_dICP']} r(kE)={mu_m['spearman_kE_vs_vol']} r(gA)={mu_m['spearman_gauto_vs_PRx']}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


if __name__ == "__main__":
    main()
