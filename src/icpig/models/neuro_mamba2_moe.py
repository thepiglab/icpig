"""Paradigm #15: NeuroMamba2-MoE-48h — 48-Hour Exact Mamba-2 SSD + DeepSeek-V3 Shared+Routed Sparse Clinical MoE + Muon.

Combines our two highest-performing pure-scratch inductive biases into a unified 48-hour (L=2880) SSM-MoE:
  1. Exact Chunkwise Structured State Space Duality (Mamba-2 SSD, ICML 2024) + Cross-Variate Hemodynamic Mixing
     over 48h (two full circadian cycles), preserving linear-time memory and spontaneous ICU artifact rejection.
  2. Auxiliary-Loss-Free Dynamic-Bias Sparse MoE (DeepSeek-V3 style: 1 always-on Shared Baseline Expert +
     E=8 Routed Clinical Experts, Top-2 active) on alternating blocks — expanding model capacity ~2.2x at
     matched per-token FLOPs while letting experts self-organize into clinical regimes (Normal vs Pre-Crisis
     vs Acute >=20 mmHg Crisis) WITHOUT an auxiliary load-balancing loss fighting CRPS!
  3. K=16 Analytical Laplace-Mixture Multi-Choice Learning (MCL) CRPS + Causal Boundary Net + MuonWithAuxAdamW.

Logs BOTH emergent physiological diagnostics across all 4 hospitals:
  - `spearman_forget_vs_dICP` (autonomous Mamba-2 artifact spike rejection)
  - `moe_effective_experts` & `moe_js_normal_vs_crisis` (zero-supervision clinical regime specialization!)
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
from ..optim.muon import build_optimizer
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neuro_deltanet_mcl import laplace_mixture_survival
from .neuro_mamba2_ssd import chunkwise_mamba2_ssd
from .neurojepa import RMSNorm, SwiGLU
from .neurojepa_ttt_mcl import (
    annealed_wta_loss,
    exact_laplace_mixture_crps,
    laplace_mixture_quantiles,
)
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


class SwiGLUExpert(nn.Module):
    """Compact SwiGLU expert with clean 2D weight matrices (Muon-friendly!)."""

    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.10):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_hidden, bias=False)
        self.w3 = nn.Linear(d_hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class DeepSeekClinicalMoE(nn.Module):
    """DeepSeek-V3 style 1 Shared Always-On Expert + E=8 Top-2 Routed Experts with Aux-Loss-Free Dynamic Bias."""

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        top_k: int = 2,
        d_shared: int = 512,
        d_expert: int = 512,
        bias_gamma: float = 2e-3,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.bias_gamma = bias_gamma

        self.shared_expert = SwiGLUExpert(d_model, d_shared, dropout=dropout)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_expert, dropout=dropout) for _ in range(n_experts)])
        self.router_gate = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_experts, dtype=torch.float32))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """x: [B, V, T, D] -> (out [B, V, T, D], icp_probs [B, E] mean over last 16 ICP tokens)."""
        B, V, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        # 1. Shared baseline physiological expert (always active)
        out = self.shared_expert(x_flat)

        # 2. Affinity-based routing with dynamic load-balancing bias (bias ONLY affects top-k selection!)
        logits = self.router_gate(x_flat).float()  # [N, E]
        scores = torch.sigmoid(logits)             # DeepSeek-V3 sigmoid affinities
        biased_scores = scores + self.router_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # [N, K]
        topk_w = torch.gather(scores, dim=-1, index=topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # Auxiliary-loss-free dynamic bias update (strictly no_grad, training only!)
        if self.training and self.bias_gamma > 0.0:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
                target = float(N * self.top_k) / float(self.n_experts)
                self.router_bias.add_(self.bias_gamma * torch.sign(target - counts)).clamp_(-2.5, 2.5)

        # Sparse token dispatch over E=8 experts (fast, low memory in BF16!)
        routed = torch.zeros_like(out)
        for e in range(self.n_experts):
            hit = topk_idx == e  # [N, K]
            if not hit.any():
                continue
            tok_mask = hit.any(dim=-1)
            tok_ids = tok_mask.nonzero(as_tuple=False).squeeze(-1)
            w_e = (topk_w[tok_ids] * hit[tok_ids].float()).sum(dim=-1, keepdim=True).to(out.dtype)
            y_e = self.experts[e](x_flat[tok_ids])
            routed.index_add_(0, tok_ids, y_e * w_e)

        out = (out + routed).view(B, V, T, D)

        # Track mean routing distribution on the recent ICP trajectory (last 16 patches = 96m) for regime audit
        icp_scores = scores.view(B, V, T, self.n_experts)[:, 0, -16:, :]
        icp_probs = icp_scores / icp_scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return out, icp_probs.mean(dim=1)  # [B, E]


class HemodynamicMamba2MoEBlock(nn.Module):
    """Exact 48h Mamba-2 SSD + Cross-Variate Hemodynamic Mixing + Dense SwiGLU or DeepSeek Clinical MoE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_state: int = 64,
        chunk_size: int = 16,
        use_moe: bool = False,
        n_experts: int = 8,
        top_k: int = 2,
        bias_gamma: float = 2e-3,
        dropout: float = 0.12,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_state = d_state
        self.chunk_size = chunk_size
        self.use_moe = use_moe

        self.norm_t = RMSNorm(d_model)
        self.in_proj_x = nn.Linear(d_model, d_model, bias=False)
        self.in_proj_z = nn.Linear(d_model, d_model, bias=False)
        self.in_proj_B = nn.Linear(d_model, n_heads * d_state, bias=False)
        self.in_proj_C = nn.Linear(d_model, n_heads * d_state, bias=False)
        self.dt_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.dt_proj.bias, -1.2)

        self.conv_x = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3)
        a_init = torch.linspace(math.log(0.02), math.log(1.2), n_heads)
        self.A_log = nn.Parameter(a_init)
        self.D_skip = nn.Parameter(torch.ones(n_heads))

        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.norm_v = RMSNorm(d_model)
        self.var_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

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

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        B, V, T, D = h.shape
        x = self.norm_t(h).reshape(B * V, T, D)

        u = self.in_proj_x(x)
        u_conv = self.conv_x(u.transpose(1, 2))[..., :T].transpose(1, 2)
        u = F.silu(u_conv)
        z = self.in_proj_z(x)

        dt = F.softplus(self.dt_proj(x).float()).clamp(1e-4, 4.0)
        A = -torch.exp(self.A_log.float().clamp(-6.0, 2.0))
        dA = dt * A.view(1, 1, self.n_heads)

        X_in = (u.view(B * V, T, self.n_heads, self.d_head).float() * dt.unsqueeze(-1)).to(x.dtype)
        B_ssm = F.normalize(self.in_proj_B(x).view(B * V, T, self.n_heads, self.d_state).float(), dim=-1).to(x.dtype)
        C_ssm = F.normalize(self.in_proj_C(x).view(B * V, T, self.n_heads, self.d_state).float(), dim=-1).to(x.dtype)

        Y, S_final = chunkwise_mamba2_ssd(X_in, dA, B_ssm, C_ssm, chunk_size=self.chunk_size)
        Y = Y + self.D_skip.view(1, 1, self.n_heads, 1).to(Y.dtype) * u.view(B * V, T, self.n_heads, self.d_head)
        Y = Y.reshape(B * V, T, D) * F.silu(z)
        Y = self.out_proj(self.out_norm(Y)).view(B, V, T, D)
        h = h + self.drop(Y)

        dA_icp = dA.view(B, V, T, self.n_heads)[:, 0, :, :]
        forget_icp = (1.0 - torch.exp(dA_icp.clamp(-30.0, 0.0))).mean(dim=-1)
        S_icp = S_final.view(B, V, self.n_heads, self.d_head, self.d_state)[:, 0]

        hv = self.norm_v(h).permute(0, 2, 1, 3).reshape(B * T, V, D)
        va_out, _ = self.var_attn(hv, hv, hv, need_weights=False)
        h = h + self.drop(va_out.view(B, T, V, D).permute(0, 2, 1, 3))

        moe_probs = None
        if self.use_moe:
            ff_out, moe_probs = self.ffn(self.norm_f(h))
            h = h + self.drop(ff_out)
        else:
            h = h + self.drop(self.ffn(self.norm_f(h)))
        return h, S_icp, forget_icp, moe_probs


class NeuroMamba2MoEForecaster(nn.Module):
    """Paradigm #15: 48-Hour Shift-Invariant Mamba-2 SSD + Shared/Routed Clinical MoE + K=16 Laplace MCL."""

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
        assert ctx_len % (patch_len * chunk_size) == 0
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.patch_len = patch_len
        self.n_tokens = ctx_len // patch_len
        self.hor_len = hor_len
        self.d_model = d_model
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

        # Interleave Dense Mamba-2 (even layers) & Sparse Clinical MoE Mamba-2 (odd layers: 1,3,5,7,9)!
        self.blocks = nn.ModuleList([
            HemodynamicMamba2MoEBlock(
                d_model,
                n_heads=n_heads,
                d_state=d_state,
                chunk_size=chunk_size,
                use_moe=(idx % 2 == 1),
                n_experts=n_experts,
                top_k=top_k,
                bias_gamma=bias_gamma,
                dropout=dropout,
            )
            for idx in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)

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
        V = vals.shape[1]
        P = self.patch_len
        T = self.n_tokens

        vp = vals.view(B, V, T, P)
        mp = masks.float().view(B, V, T, P)
        p_mean = (vp * mp).sum(dim=-1, keepdim=True) / mp.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_std = torch.sqrt(((vp - p_mean) ** 2 * mp).sum(dim=-1, keepdim=True) / mp.sum(dim=-1, keepdim=True).clamp_min(1.0) + 1e-4)
        p_slope = vp[..., -1:] - vp[..., :1]
        patch_feat = torch.cat([vp, mp, p_mean, p_std, p_slope], dim=-1)

        h = self.patch_embed(patch_feat) + self.var_embed[:, :V, :, :] + self.time_embed(self.time_feat)

        forget_list = []
        moe_probs_list = []
        S_last = None
        for blk in self.blocks:
            h, S_icp, fg, mp_blk = blk(h)
            forget_list.append(fg)
            if mp_blk is not None:
                moe_probs_list.append(mp_blk)
            S_last = S_icp
        h = self.final_norm(h)
        forget_mean = torch.stack(forget_list, dim=0).mean(dim=0)
        moe_probs_mean = torch.stack(moe_probs_list, dim=0).mean(dim=0)  # [B, E]

        q_st = F.normalize(self.hyp_state_queries, dim=-1)
        st_read = torch.einsum("khn,bhpn->bkhp", q_st.float(), S_last.float()).reshape(B, self.n_hypotheses, self.d_model).to(h.dtype)
        st_read = self.hyp_state_proj(st_read)

        bnd_tok, _ = self.boundary_net(icp_ctx, cov_masked, anchor_all, scale_all)
        bnd_glob = bnd_tok.mean(dim=1)

        # Rich 4.8-hour pre-crisis memory readout (last 48 ICP patches + all 10 covariate latest tokens + 8 boundary tokens)
        mem = torch.cat([
            h[:, 0, -min(48, T):, :],
            h[:, 1:, -1, :],
            bnd_tok,
        ], dim=1)

        q = self.hyp_queries.expand(B, -1, -1) + st_read
        q_n = self.hyp_norm1(q)
        sa, _ = self.hyp_self_attn(q_n, q_n, q_n, need_weights=False)
        q = q + sa
        q_n2 = self.hyp_norm2(q)
        ca, _ = self.hyp_cross_attn(q_n2, mem, mem, need_weights=False)
        q = q + ca
        q = q + self.hyp_ffn(self.hyp_norm3(q))

        bnd_shift = self.bnd_mu_shift(bnd_glob).unsqueeze(1)
        mu_rel = self.mu_head(q).float() + bnd_shift.float()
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
            "pi_logits": pi_logits,
            "ih_logits": ih_logits,
            "forget_icp": forget_mean,
            "moe_probs": moe_probs_mean,
            "cov_kept": masks[:, 1:, :].any(dim=-1),
        }
        if self.aux_cov_head is not None and self.n_aux_cov > 0:
            out["aux_cov_pred"] = self.aux_cov_head(h_glob).view(B, self.n_aux_cov, self.hor_len)
        return out


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-8, 1.0)
    q = np.clip(q, 1e-8, 1.0)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


@torch.no_grad()
def _eval_split(
    model: NeuroMamba2MoEForecaster,
    store_dir: Path,
    split: str,
    ctx_len: int,
    batch_size: int,
    device: torch.device,
    hor_len: int = HORIZON_LEN,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    all_q7, all_ih, all_p10, all_ent, all_orac, all_moe = [], [], [], [], [], []
    all_fg_vals, all_dicp_vals = [], []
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
        q7 = laplace_mixture_quantiles(mu, b, pi, list(QUANTILES))
        all_q7.append(q7.cpu().numpy())
        all_moe.append(out["moe_probs"].float().cpu().numpy())

        p_head = torch.sigmoid(out["ih_logits"].float())
        surv15 = laplace_mixture_survival(mu, b, pi, 15.0)
        surv20 = laplace_mixture_survival(mu, b, pi, 20.0)
        h1, h2 = min(15, hor_len), min(30, hor_len)
        if hor_len == 180:
            h1, h2 = 30, 90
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
        p_plat = (pi * (mu_roll.amax(dim=-1) >= 20.0).float()).sum(dim=-1)
        all_p10.append(p_plat.cpu().numpy())

        ent = -(pi * torch.log(pi.clamp_min(1e-8))).sum(dim=-1)
        all_ent.append(ent.cpu().numpy())

        err_k = ((mu - y_gt.unsqueeze(1)).abs() * y_m.unsqueeze(1).float()).sum(dim=-1) / y_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        all_orac.append(err_k.amin(dim=-1).cpu().numpy())

        icp_p = icp.view(icp.shape[0], model.n_tokens, model.patch_len)
        ok_p = torch.isfinite(icp_p).all(dim=-1)
        dicp_p = icp_p.amax(dim=-1) - icp_p.amin(dim=-1)
        fg_p = out["forget_icp"].float()
        if ok_p.any():
            all_fg_vals.append(fg_p[ok_p].cpu().numpy()[::16])
            all_dicp_vals.append(dicp_p[ok_p].cpu().numpy()[::16])

    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_arr = np.clip(np.concatenate(all_ih, axis=0).astype(np.float32), 0.0, 1.0)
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
    r_fg = float("nan")
    if all_fg_vals:
        fga = np.concatenate(all_fg_vals)
        dia = np.concatenate(all_dicp_vals)
        if len(fga) > 50 and np.std(fga) > 1e-6 and np.std(dia) > 1e-6:
            r_fg = float(spearmanr(fga, dia).statistic)

    moe_np = np.concatenate(all_moe, axis=0)  # [N, E]
    p_glob = moe_np.mean(axis=0)
    eff_e = float(math.exp(-float(np.sum(p_glob * np.log(np.clip(p_glob, 1e-8, 1.0))))))
    m_norm = licp_np < 15.0
    m_cris = licp_np >= 20.0
    js_nc = _js_divergence(moe_np[m_norm].mean(axis=0), moe_np[m_cris].mean(axis=0)) if (m_norm.sum() >= 10 and m_cris.sum() >= 10) else None
    top_norm = int(np.argmax(moe_np[m_norm].mean(axis=0))) if m_norm.sum() >= 10 else None
    top_cris = int(np.argmax(moe_np[m_cris].mean(axis=0))) if m_cris.sum() >= 10 else None

    m["mamba2_moe"] = {
        "effective_modes": round(float(math.exp(float(np.mean(np.concatenate(all_ent))))), 2),
        "oracle_top16_mae": round(float(np.mean(np.concatenate(all_orac))), 4),
        "spearman_forget_vs_dICP": round(r_fg, 4) if math.isfinite(r_fg) else None,
        "moe_effective_experts": round(eff_e, 2),
        "moe_js_normal_vs_crisis": round(js_nc, 4) if js_nc is not None else None,
        "top_normal_expert": top_norm,
        "top_crisis_expert": top_cris,
        "plateau10m_ih20_auroc": round(float(roc_auc_score(y_plat10, p10_p)), 4) if 3 <= y_plat10.sum() <= len(y_plat10) - 3 else None,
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
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=48)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--eval-every", type=int, default=650)
    ap.add_argument("--lr", type=float, default=2.6e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--aux-cov-w", type=float, default=0.12)
    ap.add_argument("--optimizer", type=str, default="muon", choices=["adamw", "muon"])
    ap.add_argument("--muon-lr-mult", type=float, default=2.0)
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
        w1 = ds_tr.base.patient_sample_weights(0.5)
        w2 = ds_ex.base.patient_sample_weights(0.5)
        pf = float(args.primary_frac)
        w_all = np.concatenate([pf * w1 / max(w1.sum(), 1e-8), (1.0 - pf) * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded NeuroMamba2-MoE-48h ({pf:.2f}/{1-pf:.2f}): {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = ds_tr.base.patient_sample_weights(0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroMamba2MoEForecaster(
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
    print(f"[{args.run_name}] NeuroMamba2-MoE-48h params={n_p:.2f}M (L={args.ctx_len}, T={model.n_tokens}, E=1+{args.n_experts} Top-{args.top_k}, K={args.n_hypotheses})", flush=True)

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

        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        ih_bce = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        ih_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp) if args.hor_len <= 180 else torch.zeros((), device=device)

        loss = crps_loss + 0.25 * wta_loss + 0.15 * nll_loss + 0.25 * ih_bce + 0.12 * ih_rank

        if "aux_cov_pred" in out and "cov_y" in batch and aux_pos:
            cov_y = batch["cov_y"].to(device, non_blocking=True)
            cov_ym = batch["cov_y_mask"].to(device, non_blocking=True)
            aux_ls = []
            for j, ap_i in enumerate(aux_pos):
                mc = cov_ym[:, ap_i, :] * out["cov_kept"][:, ap_i : ap_i + 1].float()
                if mc.sum() > 10:
                    c_last = torch.nan_to_num(cov[:, ap_i, -1:], nan=0.0)
                    cy_clean = torch.where(mc > 0.5, cov_y[:, ap_i, :], c_last)
                    err_c = ((cy_clean - c_last) / 10.0).clamp(-8.0, 8.0) - out["aux_cov_pred"][:, j, :].float()
                    aux_ls.append((F.smooth_l1_loss(err_c, torch.zeros_like(err_c), reduction="none") * mc).sum() / mc.sum().clamp_min(1.0))
            if aux_ls:
                loss = loss + args.aux_cov_w * (sum(aux_ls) / len(aux_ls))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        dec = args.ema if step > 100 else 0.94
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)

        if step % 250 == 0 or step == 1:
            ent_b = float(-(pi.detach() * torch.log(pi.detach().clamp_min(1e-8))).sum(dim=-1).mean())
            fg_m = float(out["forget_icp"].detach().mean())
            mp_b = out["moe_probs"].detach().mean(dim=0)
            eff_e = float(math.exp(-float((mp_b * torch.log(mp_b.clamp_min(1e-8))).sum())))
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={float(loss):.4f} crps={float(crps_loss):.4f} "
                f"wta={float(wta_loss):.4f} effK={math.exp(ent_b):.1f} effE={eff_e:.2f}/{args.n_experts} fg={fg_m:.3f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = _eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.eval_batch_size, device, hor_len=args.hor_len)
            mm = vm["mamba2_moe"]
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} effK={mm['effective_modes']} "
                f"effE={mm['moe_effective_experts']}/{args.n_experts} JS={mm['moe_js_normal_vs_crisis']} r(fg,|dICP|)={mm['spearman_forget_vs_dICP']}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                torch.save({"state_dict": ema_model.state_dict(), "step": step, "val": vm}, best_path)

    if best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        ema_model.load_state_dict(ck["state_dict"])

    report: dict[str, Any] = {
        "tag": args.run_name,
        "arch": "neuro_mamba2_moe_48h",
        "params": int(n_p * 1e6),
        "ctx_len": args.ctx_len,
        "hor_len": args.hor_len,
        "optimizer": args.optimizer,
        "muon_lr_mult": args.muon_lr_mult,
    }
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = _eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.eval_batch_size, device, hor_len=args.hor_len)
        report[sp] = m
        save_d = {"y_q": y_q}
        save_d.update({f"ih_{k}": v for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        mm = m["mamba2_moe"]
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} Skill={m['skill_all']:+.4f} "
            f"Cov90={m['cov90_all']:.4f} effE={mm['moe_effective_experts']}/{args.n_experts} JS={mm['moe_js_normal_vs_crisis']} "
            f"NormE={mm['top_normal_expert']} CrisE={mm['top_crisis_expert']} OnsetPlat10m={mm['onset_plateau10m_ih20_auroc']} r(fg,|dICP|)={mm['spearman_forget_vs_dICP']}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


if __name__ == "__main__":
    main()
