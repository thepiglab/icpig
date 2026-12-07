"""Paradigm #17: NeuroHybrid-DeltaMamba2-MoE-72h — Interleaved Mamba-2 SSD + Chunkwise WY Gated DeltaNet
+ ICLR 2025 Differential Cross-Variate Attention + DeepSeek-V3 Clinical MoE + Dual-State Hypothesis Readout
+ 2nd-Order SOAP + ICLR 2025 FreDF.

Fuses our two highest-performing pure-scratch non-Transformer paradigms into a single 72-hour hybrid architecture:
  1. Even layers (0, 2, 4, 6, 8): Exact Mamba-2 SSD (continuous-time exponential-decay ODE matching CSF drainage
     & Monroe-Kellie compliance physics across 72 hours) + Differential Cross-Variate Attention + Dense SwiGLU.
  2. Odd layers (1, 3, 5, 7, 9): Exact Chunkwise WY Gated DeltaNet (S_t = alpha_t (I - beta_t k_t k_t^T) S_{t-1}
     + beta_t k_t v_t^T — online error-correcting associative fast-weight memory recalling patient-specific
     hemodynamic reactivity from earlier in the 72-hour stay!) + Differential Cross-Variate Attention
     + DeepSeek-V3 1+8 Top-2 Auxiliary-Loss-Free Clinical MoE.
  3. Dual-State Hypothesis Readout: Probes BOTH the final Mamba-2 physical state `S_ssd` AND the final Gated
     DeltaNet associative memory matrix `S_delta` to condition the K=16 Laplace-Mixture trajectory decoder,
     fused with a lossless 1-minute CausalDilatedBoundaryNet over the most recent 128 minutes.
  4. Optimized end-to-end with 2nd-Order SOAP (ICLR 2025) + exact closed-form K=16 Laplace-Mixture CRPS
     + ICLR 2025 FreDF Complex Fourier Loss + Velocity Smoothness Loss.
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
from ..optim.muon import OPTIMIZER_CHOICES, build_optimizer
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .chronos3_eval import _apply_icu_augmentations, _compute_train_importance_weights, _fredf_and_deriv_loss
from .neuro_deltanet import GatedDeltaNetLayer
from .neuro_deltanet_mcl import laplace_mixture_survival
from .neuro_diff_mamba2_moe import DifferentialVarAttention, HemodynamicDiffMamba2MoEBlock
from .neuro_mamba2_moe import DeepSeekClinicalMoE, _js_divergence
from .neurojepa import RMSNorm, SwiGLU
from .neurojepa_ttt_mcl import (
    annealed_wta_loss,
    exact_laplace_mixture_crps,
    laplace_mixture_quantiles,
)
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


class HemodynamicDiffDeltaMoEBlock(nn.Module):
    """Exact Chunkwise WY Gated DeltaNet + ICLR 2025 Differential Cross-Variate Attention + DeepSeek Clinical MoE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        chunk_size: int = 16,
        layer_idx: int = 1,
        use_moe: bool = True,
        n_experts: int = 8,
        top_k: int = 2,
        bias_gamma: float = 2e-3,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_moe = use_moe

        self.delta_layer = GatedDeltaNetLayer(d_model, n_heads=n_heads, chunk_size=chunk_size, conv_k=4, dropout=dropout)
        self.norm_v = RMSNorm(d_model)
        self.var_diff_attn = DifferentialVarAttention(d_model, n_heads=n_heads, layer_idx=layer_idx, dropout=dropout)

        self.norm_f = RMSNorm(d_model)
        if use_moe:
            self.ffn = DeepSeekClinicalMoE(
                d_model=d_model,
                n_experts=n_experts,
                top_k=top_k,
                d_shared=d_model,
                d_expert=d_model,
                bias_gamma=bias_gamma,
                dropout=dropout,
            )
        else:
            self.ffn = SwiGLU(d_model, mult=2.67, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor]:
        B, V, T, D = h.shape
        x = h.reshape(B * V, T, D)
        y_delta, state_all, _alpha_all, beta_all = self.delta_layer(x)
        h = h + y_delta.view(B, V, T, D)

        # Extract ICP-channel final associative state S_delta [B, H, d_head, d_head] & erasure gate beta [B, T]
        S_icp = state_all.view(B, V, self.n_heads, self.d_head, self.d_head)[:, 0]
        beta_icp = beta_all.view(B, V, self.n_heads, T)[:, 0].mean(dim=1)  # [B, T]

        hv = self.norm_v(h).permute(0, 2, 1, 3).reshape(B * T, V, D)
        va_out, lam_val = self.var_diff_attn(hv)
        h = h + self.drop(va_out.view(B, T, V, D).permute(0, 2, 1, 3))

        moe_probs = None
        if self.use_moe:
            ff_out, moe_probs = self.ffn(self.norm_f(h))
            h = h + self.drop(ff_out)
        else:
            h = h + self.drop(self.ffn(self.norm_f(h)))
        return h, S_icp, beta_icp, moe_probs, lam_val


class NeuroHybridDeltaMamba2MoEForecaster(nn.Module):
    """Paradigm #17: 72-Hour Interleaved Mamba-2 SSD + Gated DeltaNet + DiffAttn + DeepSeek Clinical MoE + K=16 MCL."""

    def __init__(
        self,
        n_vars: int = 11,
        ctx_len: int = 4320,
        patch_len: int = 6,
        hor_len: int = HORIZON_LEN,
        d_model: int = 512,
        n_layers: int = 10,
        n_heads: int = 8,
        d_state: int = 64,
        chunk_size: int = 16,
        n_experts: int = 8,
        top_k: int = 2,
        bias_gamma: float = 2e-3,
        n_hypotheses: int = 16,
        recent_len: int = 128,
        min_scale: float = 0.85,
        dropout: float = 0.12,
        n_aux_cov: int = 2,
    ):
        super().__init__()
        assert ctx_len % (patch_len * chunk_size) == 0, f"ctx_len={ctx_len} must be divisible by patch_len*chunk_size={patch_len*chunk_size}"
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.patch_len = patch_len
        self.n_tokens = ctx_len // patch_len
        self.hor_len = hor_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_experts = n_experts
        self.n_hypotheses = n_hypotheses
        self.recent_len = recent_len
        self.min_scale = min_scale

        self.patch_embed = nn.Sequential(
            nn.Linear(2 * patch_len + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_embed = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.time_embed = nn.Linear(4, d_model)

        # Interleaved Hybrid Backbone: Even=Mamba-2 SSD + DiffAttn, Odd=Gated DeltaNet + DiffAttn + DeepSeek Clinical MoE
        blocks = []
        self.block_types: list[str] = []
        for idx in range(n_layers):
            if idx % 2 == 0:
                blocks.append(
                    HemodynamicDiffMamba2MoEBlock(
                        d_model,
                        n_heads=n_heads,
                        d_state=d_state,
                        chunk_size=chunk_size,
                        layer_idx=idx,
                        use_moe=False,
                        dropout=dropout,
                    )
                )
                self.block_types.append("ssd")
            else:
                blocks.append(
                    HemodynamicDiffDeltaMoEBlock(
                        d_model,
                        n_heads=n_heads,
                        chunk_size=chunk_size,
                        layer_idx=idx,
                        use_moe=True,
                        n_experts=n_experts,
                        top_k=top_k,
                        bias_gamma=bias_gamma,
                        dropout=dropout,
                    )
                )
                self.block_types.append("delta")
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(d_model)

        # Dual-State Hypothesis Probing: queries BOTH Mamba-2 continuous-ODE state S_ssd AND DeltaNet associative memory S_delta!
        self.hyp_ssd_queries = nn.Parameter(torch.randn(n_hypotheses, n_heads, d_state) * 0.02)
        self.hyp_delta_queries = nn.Parameter(torch.randn(n_hypotheses, n_heads, self.d_head) * 0.02)
        self.hyp_state_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.hyp_queries = nn.Parameter(torch.randn(1, n_hypotheses, d_model) * 0.02)
        self.hyp_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.hyp_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.hyp_norm1 = RMSNorm(d_model)
        self.hyp_norm2 = RMSNorm(d_model)
        self.hyp_norm3 = RMSNorm(d_model)
        self.hyp_ffn = SwiGLU(d_model, mult=2.67, dropout=dropout)

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_model)

        self.mu_head = nn.Linear(d_model, hor_len)
        self.b_head = nn.Linear(d_model, hor_len)
        self.pi_head = nn.Linear(d_model, 1)

        self.bnd_mu_shift = nn.Linear(d_model, hor_len)
        nn.init.zeros_(self.bnd_mu_shift.weight)
        nn.init.zeros_(self.bnd_mu_shift.bias)

        self.aux_cov_head = nn.Linear(d_model, hor_len * n_aux_cov) if n_aux_cov > 0 else None
        self.n_aux_cov = n_aux_cov

        self.ih_head = nn.Sequential(
            nn.Linear(2 * d_model + 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 6),
        )

        t_min = torch.linspace(-float(ctx_len), 0.0, self.n_tokens)
        t_feat = torch.stack([
            t_min / float(max(2880, ctx_len)),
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
        x_all, m_all, cov_masked, anchor, scale_loc, scale = self._normalize_inputs(icp_ctx, cov_ctx, last_icp, cov_drop_p=cov_drop_p)
        V, P, T = x_all.shape[1], self.patch_len, self.n_tokens

        xp = x_all.reshape(B, V, T, P)
        mp = m_all.float().reshape(B, V, T, P)
        cnt = mp.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_mean = (xp * mp).sum(dim=-1, keepdim=True) / cnt
        p_std = torch.sqrt((((xp - p_mean) ** 2) * mp).sum(dim=-1, keepdim=True) / cnt + 1e-4)
        p_slope = xp[..., -1:] - xp[..., :1]
        h = self.patch_embed(torch.cat([xp, mp, p_mean, p_std, p_slope], dim=-1)) + self.var_embed[:, :V] + self.time_embed(self.time_feat)

        last_ssd_state = None
        last_delta_state = None
        forgets_icp, betas_icp, moe_probs_all, lams = [], [], [], []
        for btype, blk in zip(self.block_types, self.blocks):
            h, S_icp, gate_icp, moe_p, lam_v = blk(h)
            if btype == "ssd":
                last_ssd_state = S_icp
                forgets_icp.append(gate_icp)
            else:
                last_delta_state = S_icp
                betas_icp.append(gate_icp)
            lams.append(lam_v)
            if moe_p is not None:
                moe_probs_all.append(moe_p)

        h = self.final_norm(h)
        h_icp = h[:, 0, :, :]

        # Dual-State Hypothesis Readout: fuse continuous Mamba-2 ODE state + DeltaNet associative memory!
        q_ssd = F.normalize(self.hyp_ssd_queries.float(), p=2, dim=-1).to(h.dtype)
        st_ssd = torch.einsum("khn,bhdn->bkhd", q_ssd, last_ssd_state.to(h.dtype)).reshape(B, self.n_hypotheses, self.d_model)
        q_del = F.normalize(self.hyp_delta_queries.float(), p=2, dim=-1).to(h.dtype)
        st_del = torch.einsum("khd,bhde->bkhe", q_del, last_delta_state.to(h.dtype)).reshape(B, self.n_hypotheses, self.d_model)
        state_hyp = self.hyp_state_fuse(torch.cat([st_ssd, st_del], dim=-1))

        b_mem, b_q_delta = self.boundary_net(icp_ctx, cov_masked, anchor, scale_loc)
        b_glob = b_mem.mean(dim=1)
        b_med_shift = b_q_delta[:, :, 10] + self.bnd_mu_shift(b_glob)

        mem = torch.cat([h_icp[:, -48:, :], h[:, :, -1, :], b_mem], dim=1)
        hq = self.hyp_queries.expand(B, -1, -1) + state_hyp
        hq = hq + self.hyp_self_attn(self.hyp_norm1(hq), self.hyp_norm1(hq), self.hyp_norm1(hq), need_weights=False)[0]
        hq = hq + self.hyp_cross_attn(self.hyp_norm2(hq), mem, mem, need_weights=False)[0]
        hq = hq + self.hyp_ffn(self.hyp_norm3(hq))

        mu_rel = self.mu_head(hq) + b_med_shift.unsqueeze(1)
        b_rel = F.softplus(self.b_head(hq)) + 0.08
        pi = F.softmax(self.pi_head(hq).squeeze(-1).float(), dim=-1)

        mu = last_icp[:, None, None] + scale[:, :, None] * mu_rel.float()
        b = (scale[:, :, None] * b_rel.float()).clamp(0.15, 25.0)

        h_glob = h_icp[:, -1, :]
        aux_cov_pred = self.aux_cov_head(h_glob).reshape(B, self.hor_len, self.n_aux_cov) if self.aux_cov_head is not None else None

        mix_mean = (pi.unsqueeze(-1) * mu).sum(dim=1)
        anc_feats = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (mix_mean.amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([h_glob, b_glob, anc_feats], dim=-1))

        return {
            "mu": mu,
            "b": b,
            "pi": pi,
            "scale": scale,
            "ih_logits": ih_logits,
            "aux_cov_pred": aux_cov_pred,
            "mean_forget_t": torch.stack(forgets_icp, dim=0).mean(dim=0),
            "mean_beta_t": torch.stack(betas_icp, dim=0).mean(dim=0),
            "moe_probs": torch.stack(moe_probs_all, dim=0).mean(dim=0),
            "diff_lambda": torch.stack(lams).mean(),
        }


@torch.no_grad()
def eval_split(model: NeuroHybridDeltaMamba2MoEForecaster, store_dir: Path, split: str, ctx_len: int, hor_len: int, batch_size: int, device: torch.device):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    q_t = torch.tensor(QUANTILES, device=device, dtype=torch.float32)

    all_q7, all_ih, all_ys, all_licps, all_pids = [], [], [], [], []
    all_ent, all_orac, all_p10 = [], [], []
    all_fg_vals, all_beta_vals, all_dicp_vals, all_moe = [], [], [], []
    diff_lam_val = 0.0

    for batch in loader:
        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        y_m = batch["y_mask"].to(device, non_blocking=True) > 0.5

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=0.0)

        mu, b, pi = out["mu"].float(), out["b"].float(), out["pi"].float()
        q7 = laplace_mixture_quantiles(mu, b, pi, q_t)
        all_q7.append(q7.cpu().numpy())

        ih_p = torch.sigmoid(out["ih_logits"].float())
        if hor_len == 60:
            hs_ih = IH_HORIZONS
        elif hor_len == 180:
            hs_ih = (30, 90, 180)
        else:
            hs_ih = (60, 120, hor_len)
        traj_p_list = []
        for thr in IH_THRESHOLDS:
            surv = laplace_mixture_survival(mu, b, pi, float(thr))
            for h_i in hs_ih:
                traj_p_list.append(surv[:, :h_i].amax(dim=1))
        ih_traj = torch.stack(traj_p_list, dim=-1)
        all_ih.append((0.65 * ih_p + 0.35 * ih_traj).cpu().numpy())

        surv20 = laplace_mixture_survival(mu, b, pi, 20.0)
        p10 = surv20.unfold(1, min(10, hor_len), 1).amin(dim=-1).amax(dim=1)
        all_p10.append(p10.cpu().numpy())

        all_ent.append((-(pi * torch.log(pi.clamp_min(1e-7))).sum(dim=-1)).cpu().numpy())
        err_k = (mu - y.unsqueeze(1)).abs() * y_m.unsqueeze(1).float()
        orac = (err_k.sum(dim=-1) / y_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)).amin(dim=-1)
        all_orac.append(orac.cpu().numpy())

        icp_p = icp.reshape(icp.shape[0], model.n_tokens, model.patch_len)
        pm = torch.nanmean(icp_p, dim=-1)
        dicp = (pm[:, 1:] - pm[:, :-1]).abs()
        fg = out["mean_forget_t"][:, 1:]
        bt = out["mean_beta_t"][:, 1:]
        ok_d = torch.isfinite(dicp) & torch.isfinite(fg) & torch.isfinite(bt)
        if ok_d.any():
            all_fg_vals.append(fg[ok_d].float().cpu().numpy()[::12])
            all_beta_vals.append(bt[ok_d].float().cpu().numpy()[::12])
            all_dicp_vals.append(dicp[ok_d].float().cpu().numpy()[::12])
        all_moe.append(out["moe_probs"].float().cpu().numpy())
        diff_lam_val = float(out["diff_lambda"].item())

        all_ys.append(np.where(y_m.cpu().numpy(), y.cpu().numpy(), np.nan))
        all_licps.append(last_icp.cpu().numpy())
        all_pids.append(batch["pid"].numpy())

    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_arr = np.concatenate(all_ih, axis=0).astype(np.float32)
    ih_dict: dict[str, np.ndarray] = {}
    if hor_len in (60, 180):
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if hor_len == 60 else (5, 15, 30))]
        ih_dict = {k: ih_arr[:, i] for i, k in enumerate(ih_keys)}

    yt = np.concatenate(all_ys, axis=0)
    licp_np = np.concatenate(all_licps, axis=0)
    pid_np = np.concatenate(all_pids, axis=0)
    m = evaluate_forecasts(yt, y_q, licp_np, pid_np, ih_probs=ih_dict or None)

    p10_p = np.concatenate(all_p10, axis=0)
    yt_f = np.nan_to_num(yt, nan=-999.0)
    roll10 = np.lib.stride_tricks.sliding_window_view(yt_f, 10, axis=1).min(axis=-1)
    y_plat10 = (roll10.max(axis=1) >= 20.0).astype(np.int32)
    on20 = licp_np < 19.0
    r_fg, r_bt = float("nan"), float("nan")
    if all_fg_vals:
        fga = np.concatenate(all_fg_vals)
        bta = np.concatenate(all_beta_vals)
        dia = np.concatenate(all_dicp_vals)
        if len(fga) > 50 and np.std(dia) > 1e-6:
            if np.std(fga) > 1e-6:
                r_fg = float(spearmanr(fga, dia).statistic)
            if np.std(bta) > 1e-6:
                r_bt = float(spearmanr(bta, dia).statistic)

    moe_np = np.concatenate(all_moe, axis=0)
    p_glob = moe_np.mean(axis=0)
    eff_e = float(math.exp(-float(np.sum(p_glob * np.log(np.clip(p_glob, 1e-8, 1.0))))))
    m_norm = licp_np < 15.0
    m_cris = licp_np >= 20.0
    js_nc = _js_divergence(moe_np[m_norm].mean(axis=0), moe_np[m_cris].mean(axis=0)) if (m_norm.sum() >= 10 and m_cris.sum() >= 10) else None

    m["hybrid_deltamamba2_moe"] = {
        "effective_modes": round(float(math.exp(float(np.mean(np.concatenate(all_ent))))), 2),
        "oracle_top16_mae": round(float(np.mean(np.concatenate(all_orac))), 4),
        "spearman_forget_vs_dICP": round(r_fg, 4) if math.isfinite(r_fg) else None,
        "spearman_beta_vs_dICP": round(r_bt, 4) if math.isfinite(r_bt) else None,
        "diff_lambda_mean": round(diff_lam_val, 4),
        "moe_effective_experts": round(eff_e, 2),
        "moe_js_normal_vs_crisis": round(js_nc, 4) if js_nc is not None else None,
        "plateau10m_ih20_auroc": round(float(roc_auc_score(y_plat10, p10_p)), 4) if 3 <= y_plat10.sum() <= len(y_plat10) - 3 else None,
        "onset_plateau10m_ih20_auroc": round(float(roc_auc_score(y_plat10[on20], p10_p[on20])), 4) if 3 <= y_plat10[on20].sum() <= on20.sum() - 3 else None,
    }
    return m, y_q, ih_dict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--primary-frac", type=float, default=0.55)
    ap.add_argument("--patient-alpha", type=float, default=0.45)
    ap.add_argument("--vol-boost", type=float, default=0.0)
    ap.add_argument("--onset-boost", type=float, default=0.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--ctx-len", type=int, default=4320)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--patch-len", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--bias-gamma", type=float, default=2e-3)
    ap.add_argument("--n-hypotheses", type=int, default=16)
    ap.add_argument("--wta-min-temp", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--eval-every", type=int, default=650)
    ap.add_argument("--lr", type=float, default=2.4e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--aux-cov-w", type=float, default=0.12)
    ap.add_argument("--fredf-w", type=float, default=0.08)
    ap.add_argument("--deriv-w", type=float, default=0.08)
    ap.add_argument("--ctx-jitter", type=float, default=0.15)
    ap.add_argument("--sensor-block-drop", type=float, default=0.15)
    ap.add_argument("--optimizer", type=str, default="soap", choices=OPTIMIZER_CHOICES)
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ds_tr = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
    n_vars = 1 + int(ds_tr[0]["cov_ctx"].shape[0])
    aux_pos = list(ds_tr.aux_cov_pos)

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
        all_ds = ConcatDataset([ds_tr, ds_ex])
        w1 = _compute_train_importance_weights(ds_tr, args.patient_alpha, args.vol_boost, args.onset_boost)
        w2 = _compute_train_importance_weights(ds_ex, args.patient_alpha, args.vol_boost, args.onset_boost)
        pf = float(args.primary_frac)
        w_all = np.concatenate([pf * w1 / max(w1.sum(), 1e-8), (1.0 - pf) * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] Paradigm #17 NeuroHybrid-DeltaMamba2-MoE ({pf:.2f}/{1-pf:.2f}, alpha={args.patient_alpha}, vol={args.vol_boost}, onset={args.onset_boost}): {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = _compute_train_importance_weights(ds_tr, args.patient_alpha, args.vol_boost, args.onset_boost)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroHybridDeltaMamba2MoEForecaster(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=args.hor_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_state=args.d_state,
        chunk_size=args.chunk_size,
        n_experts=args.n_experts,
        top_k=args.top_k,
        bias_gamma=args.bias_gamma,
        n_hypotheses=args.n_hypotheses,
        n_aux_cov=len(aux_pos),
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] Paradigm #17 Hybrid-DeltaMamba2-MoE params={n_p:.2f}M (L={args.ctx_len}, T={model.n_tokens}, H={args.hor_len}, E=1+{args.n_experts} Top-{args.top_k}, K={args.n_hypotheses}, fredf={args.fredf_w}, deriv={args.deriv_w})", flush=True)

    opt = build_optimizer(
        [{"named_params": list(model.named_parameters()), "lr": args.lr, "group_tag": "main"}],
        optimizer_name=args.optimizer,
        weight_decay=0.02,
        betas=(0.9, 0.95),
        muon_lr_mult=args.muon_lr_mult,
        tag=args.run_name,
    )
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
        y_m_f = batch["y_mask"].to(device, non_blocking=True)
        y_m = y_m_f > 0.5
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        if args.ctx_jitter > 0.0 or args.sensor_block_drop > 0.0:
            icp, cov = _apply_icu_augmentations(icp, cov, ctx_jitter=args.ctx_jitter, sensor_block_drop=args.sensor_block_drop)

        eps_relax = 0.45 * (1.0 - prog) + 0.12 * prog
        temp_wta = max(args.wta_min_temp, 2.0 * ((args.wta_min_temp / 2.0) ** prog))

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

        mu_f, b_f, pi_f = out["mu"].float(), out["b"].float(), out["pi"].float()
        y_z = torch.where(y_m, y, torch.zeros_like(y))
        loss_crps = exact_laplace_mixture_crps(mu_f, b_f, pi_f, y_z, y_m)
        loss_wta, loss_nll = annealed_wta_loss(mu_f, b_f, pi_f, y_z, y_m, eps_relax=eps_relax, temp=temp_wta)

        mu_mean = (pi_f.unsqueeze(-1) * mu_f).sum(dim=1)
        loss_freq = _fredf_and_deriv_loss(mu_mean, y_z, y_m_f, last_icp, out["scale"].float(), fredf_w=args.fredf_w, deriv_w=args.deriv_w)

        loss_aux = y.new_zeros(())
        if args.aux_cov_w > 0.0 and aux_pos and out["aux_cov_pred"] is not None and "cov_y" in batch:
            cov_y = batch["cov_y"].to(device, non_blocking=True)
            cov_ym = batch["cov_y_mask"].to(device, non_blocking=True)
            aux_l = []
            for j, ap_i in enumerate(aux_pos):
                c_ctx = cov[:, ap_i, -60:]
                ok_c = torch.isfinite(c_ctx)
                c_anc = torch.where(ok_c, c_ctx, torch.zeros_like(c_ctx)).sum(dim=-1) / ok_c.float().sum(dim=-1).clamp_min(1.0)
                c_ok_w = (ok_c.any(dim=-1).float().unsqueeze(-1)) * cov_ym[:, ap_i, :]
                if c_ok_w.sum() > 10:
                    tgt = ((cov_y[:, ap_i, :] - c_anc[:, None]) / 10.0).clamp(-8.0, 8.0)
                    aux_l.append((F.smooth_l1_loss(out["aux_cov_pred"][:, :, j].float(), tgt, reduction="none") * c_ok_w).sum() / c_ok_w.sum().clamp_min(1.0))
            if aux_l:
                loss_aux = torch.stack(aux_l).mean()

        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        loss_ih = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        loss_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp) if args.hor_len <= 180 else y.new_zeros(())

        loss = loss_crps + 0.25 * loss_wta + 0.15 * loss_nll + loss_freq + args.aux_cov_w * loss_aux + 0.25 * loss_ih + 0.25 * loss_rank
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        ema_d = args.ema if step > 500 else 0.98
        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.lerp_(mp, 1.0 - ema_d)
            for b_e, b_m in zip(ema_model.blocks, model.blocks):
                if getattr(b_m, "use_moe", False) and hasattr(b_m.ffn, "expert_bias"):
                    b_e.ffn.expert_bias.copy_(b_m.ffn.expert_bias)

        if step % 250 == 0 or step == 1:
            eff_k = torch.exp(-(pi_f * torch.log(pi_f.clamp_min(1e-7))).sum(dim=-1)).mean().item()
            p_g = out["moe_probs"].float().mean(dim=0)
            eff_e = torch.exp(-(p_g * torch.log(p_g.clamp_min(1e-7))).sum()).item()
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} crps={loss_crps.item():.4f} "
                f"wta={loss_wta.item():.4f} effK={eff_k:.1f} effE={eff_e:.2f}/{args.n_experts} "
                f"fg={out['mean_forget_t'].mean().item():.3f} beta={out['mean_beta_t'].mean().item():.3f} "
                f"lam={out['diff_lambda'].item():.3f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.hor_len, args.eval_batch_size, device)
            tm = vm["hybrid_deltamamba2_moe"]
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} effK={tm['effective_modes']} "
                f"effE={tm['moe_effective_experts']}/{args.n_experts} lam={tm['diff_lambda_mean']} "
                f"r(fg)={tm['spearman_forget_vs_dICP']} r(bt)={tm['spearman_beta_vs_dICP']}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                sd_bf16 = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in ema_model.state_dict().items()}
                tmp_path = best_path.with_suffix(".pt.tmp")
                torch.save({"state_dict": sd_bf16, "step": step, "val": vm, "args": vars(args)}, tmp_path)
                tmp_path.replace(best_path)

    if best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        cur_sd = ema_model.state_dict()
        ema_model.load_state_dict({k: v.to(device=device, dtype=cur_sd[k].dtype) for k, v in ck["state_dict"].items() if k in cur_sd})

    report: dict[str, Any] = {
        "tag": args.run_name,
        "arch": "neuro_hybrid_deltamamba2_moe",
        "params": int(n_p * 1e6),
        "ctx_len": args.ctx_len,
        "hor_len": args.hor_len,
        "optimizer": args.optimizer,
        "muon_lr_mult": args.muon_lr_mult,
        "fredf_w": args.fredf_w,
        "deriv_w": args.deriv_w,
        "vol_boost": args.vol_boost,
        "onset_boost": args.onset_boost,
    }
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.hor_len, args.eval_batch_size, device)
        report[sp] = m
        if args.save_preds:
            save_d = {"y_q": y_q}
            save_d.update({f"ih_{k}": v for k, v in ih_dict.items()})
            np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        tm = m["hybrid_deltamamba2_moe"]
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} effE={tm['moe_effective_experts']}/{args.n_experts} "
            f"lam={tm['diff_lambda_mean']} OnsetPlat10m={tm['onset_plateau10m_ih20_auroc']} "
            f"r(fg)={tm['spearman_forget_vs_dICP']} r(bt)={tm['spearman_beta_vs_dICP']}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


if __name__ == "__main__":
    main()
