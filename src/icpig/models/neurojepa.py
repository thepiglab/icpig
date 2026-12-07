"""NeuroJEPA: Multivariate Physiological Joint-Embedding Predictive Architecture for ICP Forecasting.

Our own from-scratch foundation model trained on multi-center neuro-ICU time series:
  - Causal Dual-Scale Patch Tokenizer (shift-invariant local asinh-RevIN + dropout-regularized regime scale token)
  - Factored 2D Axial (Temporal + Cross-Variate) or Full 2D Pre-Norm Transformer (RMSNorm + QK-Norm + SwiGLU + Flash SDPA)
  - Stage 1 Self-Supervised JEPA Pretraining:
      * Online Context Encoder E_theta + EMA Target Encoder E_bar (cosine momentum 0.994 -> 0.999)
      * Lightweight Transformer Latent Predictor P_phi predicting LayerNormed masked target patch latents
      * 3-regime Physiological Masking: Causal Future Block + V-JEPA Multi-Block + Cross-Modal Extracranial->ICP Masking
      * Anti-Collapse Regularization: LeJEPA SIGReg (Epps-Pulley characteristic-function isotropy) or VICReg
  - Stage 2 Probabilistic ICP Forecasting + Clinical IH Early Warning:
      * Reuses BOTH E_theta AND pretrained latent predictor P_phi to predict future ICP latent patches z_hat_fut
      * Monotonic 21-Quantile Patch Decoder + Auxiliary ABP/CPP decoding + Analytical Exceedance Residual IH Head
      * Evaluates both Frozen-Encoder JEPA Probe and End-to-End Fine-Tuning, plus identical-backbone Scratch Control
"""
from __future__ import annotations

import argparse
import copy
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
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .timestral_models import RawICPWindowDataset

# 21 smooth quantile levels matching Timestral so analytical exceedance & pinball are apples-to-apples
Q21_LEVELS = tuple(round(0.025 + 0.0475 * i, 4) for i in range(21))
# Exact canonical 7 quantiles: [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95] -> map cleanly inside 21 levels
Q21_EXACT = (
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.50,
    0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99,
)
Q7_IDX = [2, 3, 6, 10, 14, 17, 18]  # exact [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class MultiHeadAttentionQK(nn.Module):
    """Flash-SDPA Multi-Head Attention with QK-RMSNorm for rock-solid BF16 stability."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.dropout = dropout

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        # x: [B_eff, T, D], key_padding_mask: [B_eff, T] bool (True = keep, False = mask out)
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, T, Dh]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None:
            # Broadcast [B, 1, 1, T] bool mask (True = attend)
            attn_mask = key_padding_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.67, dropout: float = 0.0):
        super().__init__()
        d_ff = int(round(d_model * mult / 64.0) * 64)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        u, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(u) * v))


class AxialSpatioTemporalBlock(nn.Module):
    """Factored 2D Axial Attention: Temporal Attention per variate + Cross-Variate Attention per patch + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        self.norm_t = RMSNorm(d_model)
        self.attn_t = MultiHeadAttentionQK(d_model, n_heads, dropout)
        self.norm_v = RMSNorm(d_model)
        self.attn_v = MultiHeadAttentionQK(d_model, n_heads, dropout)
        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        # x: [B, V, N, D], valid_mask: [B, V, N] bool (True = visible token)
        B, V, N, D = x.shape

        # 1. Temporal attention within each variate
        xt = self.norm_t(x).reshape(B * V, N, D)
        mt = valid_mask.reshape(B * V, N) if valid_mask is not None else None
        if mt is not None:
            # Guard rows where all tokens are masked so SDPA never produces NaN
            all_bad = ~mt.any(dim=-1, keepdim=True)
            mt = mt | all_bad
        xt = self.attn_t(xt, key_padding_mask=mt).reshape(B, V, N, D)
        x = x + self.drop(xt)

        # 2. Cross-variate attention across channels at each time patch
        xv = self.norm_v(x).transpose(1, 2).reshape(B * N, V, D)
        mv = valid_mask.transpose(1, 2).reshape(B * N, V) if valid_mask is not None else None
        if mv is not None:
            all_bad = ~mv.any(dim=-1, keepdim=True)
            mv = mv | all_bad
        xv = self.attn_v(xv, key_padding_mask=mv).reshape(B, N, V, D).transpose(1, 2)
        x = x + self.drop(xv)

        # 3. SwiGLU FFN
        x = x + self.drop(self.ffn(self.norm_f(x)))
        return x


class Full2DBlock(nn.Module):
    """Full 2D Joint Spatiotemporal Attention over all V*N tokens simultaneously (like Timestral!)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttentionQK(d_model, n_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        B, V, N, D = x.shape
        xf = self.norm1(x).reshape(B, V * N, D)
        mf = valid_mask.reshape(B, V * N) if valid_mask is not None else None
        if mf is not None:
            all_bad = ~mf.any(dim=-1, keepdim=True)
            mf = mf | all_bad
        xf = self.attn(xf, key_padding_mask=mf).reshape(B, V, N, D)
        x = x + self.drop(xf)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class CrossAttentionBlock(nn.Module):
    """Pre-Norm Cross-Attention + SwiGLU block for NeuroJEPA v2 Horizon Decoder."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.dropout = dropout

    def forward(self, q_in: Tensor, kv_in: Tensor) -> Tensor:
        B, Tq, D = q_in.shape
        Tk = kv_in.shape[1]
        q = self.q_proj(self.norm_q(q_in)).view(B, Tq, self.n_heads, self.head_dim)
        kv = self.kv_proj(self.norm_kv(kv_in)).view(B, Tk, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, Tq, D)
        x = q_in + self.drop(self.out_proj(out))
        x = x + self.drop(self.ffn(self.norm_f(x)))
        return x


def _causal_patchify(
    icp_ctx: Tensor,
    cov_ctx: Tensor,
    icp_fut: Tensor | None,
    cov_fut: Tensor | None,
    patch_size: int,
    n_fut_patches: int,
    local_win: int = 60,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Strictly causal Dual-Resolution (local + global) normalization + velocity patchification.

    Returns:
      u_patches:  [B, V, N_tot, P]  local-scaled asinh causal patches
      du_patches: [B, V, N_tot, P]  local-scaled 1-step causal velocity patches
      m_patches:  [B, V, N_tot, P]  observation indicator (1=observed, 0=missing/padded)
      anchor:     [B, V]            last observed context value per variate
      scale_loc:  [B, V]            recent local-window causal std per variate
      scale_glob: [B, V]            full-context causal std per variate
      mean_loc:   [B, V]            recent local-window causal mean per variate
      obs_rate:   [B, V]            context observation fraction per variate
    """
    B, L_ctx = icp_ctx.shape
    dev = icp_ctx.device
    raw_ctx = torch.cat([icp_ctx[:, None, :], cov_ctx], dim=1)  # [B, V, L_ctx]
    V = raw_ctx.shape[1]

    # Causal stats computed STRICTLY from raw_ctx (<= t_0)
    obs_c = torch.isfinite(raw_ctx)  # [B, V, L_ctx]
    obs_rate = obs_c.float().mean(dim=-1)  # [B, V]

    # Last finite value per (b, v)
    t_idx = torch.arange(L_ctx, device=dev).view(1, 1, L_ctx)
    last_pos = torch.where(obs_c, t_idx, torch.full_like(t_idx, -1)).amax(dim=-1)  # [B, V]
    has_any = last_pos >= 0
    safe_pos = last_pos.clamp_min(0)
    raw_zero = torch.where(obs_c, raw_ctx, torch.zeros_like(raw_ctx))
    anchor = torch.gather(raw_zero, dim=-1, index=safe_pos.unsqueeze(-1)).squeeze(-1)
    anchor = torch.where(has_any, anchor, torch.zeros_like(anchor))

    # Full-context causal std
    cnt_g = obs_c.float().sum(dim=-1).clamp_min(1.0)
    mean_g = raw_zero.sum(dim=-1) / cnt_g
    var_g = (torch.where(obs_c, (raw_ctx - mean_g.unsqueeze(-1)).pow(2), torch.zeros_like(raw_ctx)).sum(dim=-1)) / cnt_g
    scale_glob = torch.sqrt(var_g.clamp_min(0.0)).clamp(min=1.0, max=40.0)

    # Local recent-window causal mean & std (crisp sub-mmHg precision near t_0!)
    loc_len = min(L_ctx, local_win)
    raw_loc = raw_ctx[:, :, -loc_len:]
    obs_loc = obs_c[:, :, -loc_len:]
    raw_loc_z = torch.where(obs_loc, raw_loc, torch.zeros_like(raw_loc))
    cnt_l = obs_loc.float().sum(dim=-1)
    has_loc = cnt_l >= 3.0
    mean_loc = torch.where(has_loc, raw_loc_z.sum(dim=-1) / cnt_l.clamp_min(1.0), anchor)
    var_l = (torch.where(obs_loc, (raw_loc - mean_loc.unsqueeze(-1)).pow(2), torch.zeros_like(raw_loc)).sum(dim=-1)) / cnt_l.clamp_min(1.0)
    scale_loc = torch.where(has_loc, torch.sqrt(var_l.clamp_min(0.0)), scale_glob).clamp(min=1.2, max=20.0)

    # Pad context on the left to multiple of patch_size
    rem_c = L_ctx % patch_size
    pad_l = (patch_size - rem_c) % patch_size
    if pad_l > 0:
        raw_ctx = F.pad(raw_ctx, (pad_l, 0), value=float("nan"))
        obs_c = F.pad(obs_c, (pad_l, 0), value=False)

    # Build future block [B, V, n_fut_patches * P]
    L_fut_pad = n_fut_patches * patch_size
    if icp_fut is not None:
        H = icp_fut.shape[1]
        if cov_fut is not None and cov_fut.shape[1] == V - 1:
            raw_fut = torch.cat([icp_fut[:, None, :], cov_fut], dim=1)  # [B, V, H]
        else:
            raw_fut = torch.full((B, V, H), float("nan"), device=dev, dtype=raw_ctx.dtype)
            raw_fut[:, 0, :] = icp_fut
        if H < L_fut_pad:
            raw_fut = F.pad(raw_fut, (0, L_fut_pad - H), value=float("nan"))
        else:
            raw_fut = raw_fut[:, :, :L_fut_pad]
        obs_f = torch.isfinite(raw_fut)
        raw_all = torch.cat([raw_ctx, raw_fut], dim=-1)
        obs_all = torch.cat([obs_c, obs_f], dim=-1)
    else:
        raw_all = raw_ctx
        obs_all = obs_c

    # Local-scaled causal residuals + 1-step velocity
    norm_raw = torch.arcsinh((torch.where(obs_all, raw_all, anchor.unsqueeze(-1)) - anchor.unsqueeze(-1)) / scale_loc.unsqueeze(-1))
    norm_raw = torch.where(obs_all, norm_raw, torch.zeros_like(norm_raw)).clamp(-6.0, 6.0)

    # Causal 1-step velocity (0 where either step is missing)
    diff_raw = torch.zeros_like(norm_raw)
    obs_pair = obs_all[:, :, 1:] & obs_all[:, :, :-1]
    diff_raw[:, :, 1:] = torch.where(obs_pair, norm_raw[:, :, 1:] - norm_raw[:, :, :-1], torch.zeros_like(norm_raw[:, :, 1:])).clamp(-4.0, 4.0)

    N_tot = raw_all.shape[-1] // patch_size
    u_patches = norm_raw.view(B, V, N_tot, patch_size)
    du_patches = diff_raw.view(B, V, N_tot, patch_size)
    m_patches = obs_all.float().view(B, V, N_tot, patch_size)
    return u_patches, du_patches, m_patches, anchor, scale_loc, scale_glob, mean_loc, obs_rate


class NeuroJEPAEncoder(nn.Module):
    """Multivariate Physiological Patch Transformer Encoder (used for both E_theta and EMA E_bar)."""

    def __init__(
        self,
        n_vars: int,
        patch_size: int,
        max_patches: int,
        d_model: int = 384,
        n_layers: int = 10,
        n_heads: int = 6,
        dropout: float = 0.08,
        attn_type: str = "axial",
    ):
        super().__init__()
        self.n_vars = n_vars
        self.patch_size = patch_size
        self.d_model = d_model
        self.patch_proj = nn.Sequential(
            nn.Linear(patch_size * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.scale_proj = nn.Sequential(
            nn.Linear(5, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.var_emb = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 1, max_patches, d_model) * 0.02)
        BlockCls = AxialSpatioTemporalBlock if attn_type == "axial" else Full2DBlock
        self.blocks = nn.ModuleList([BlockCls(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)

    def forward(
        self,
        u_patches: Tensor,
        du_patches: Tensor,
        m_patches: Tensor,
        anchor: Tensor,
        scale_loc: Tensor,
        scale_glob: Tensor,
        mean_loc: Tensor,
        obs_rate: Tensor,
        visible_mask: Tensor | None = None,
        scale_drop_p: float = 0.0,
    ) -> Tensor:
        B, V, N, _ = u_patches.shape
        x = self.patch_proj(torch.cat([u_patches, du_patches, m_patches], dim=-1))  # [B, V, N, D]

        # Regularized Dual-Scale regime conditioning (dropout forces shift-invariant dynamics first!)
        sc_feat = torch.stack([
            torch.log(scale_loc.clamp_min(0.5)),
            torch.log(scale_glob.clamp_min(0.5)),
            ((anchor - 12.0) / 10.0).clamp(-3.0, 3.0),
            ((anchor - mean_loc) / scale_loc.clamp_min(1.0)).clamp(-3.0, 3.0),
            obs_rate,
        ], dim=-1)  # [B, V, 5]
        sc_emb = self.scale_proj(sc_feat).unsqueeze(2)  # [B, V, 1, D]
        if scale_drop_p >= 1.0:
            sc_emb = torch.zeros_like(sc_emb)
        elif self.training and scale_drop_p > 0.0:
            keep = (torch.rand(B, 1, 1, 1, device=x.device) >= scale_drop_p).to(x.dtype)
            sc_emb = sc_emb * keep

        x = x + sc_emb + self.var_emb[:, :V, :, :] + self.time_emb[:, :, :N, :]
        if visible_mask is not None:
            x = x * visible_mask.unsqueeze(-1).to(x.dtype)

        for blk in self.blocks:
            x = blk(x, valid_mask=visible_mask)
        return self.out_norm(x)  # [B, V, N, D]


class NeuroJEPAPredictor(nn.Module):
    """Lightweight JEPA Latent Predictor mapping visible context latents + [MASK] queries -> predicted target latents."""

    def __init__(
        self,
        n_vars: int,
        max_patches: int,
        d_enc: int = 384,
        d_pred: int = 256,
        n_layers: int = 5,
        n_heads: int = 4,
        dropout: float = 0.05,
        attn_type: str = "axial",
    ):
        super().__init__()
        self.in_proj = nn.Linear(d_enc, d_pred)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, d_pred) * 0.02)
        self.var_emb = nn.Parameter(torch.randn(1, n_vars, 1, d_pred) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 1, max_patches, d_pred) * 0.02)
        BlockCls = AxialSpatioTemporalBlock if attn_type == "axial" else Full2DBlock
        self.blocks = nn.ModuleList([BlockCls(d_pred, n_heads, dropout) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_pred)
        self.out_proj = nn.Linear(d_pred, d_enc)

    def forward(self, z_ctx: Tensor, visible_mask: Tensor) -> Tensor:
        # z_ctx: [B, V, N_tot, D_enc], visible_mask: [B, V, N_tot] bool (True = context, False = predict target)
        B, V, N, _ = z_ctx.shape
        h_vis = self.in_proj(z_ctx)
        h_msk = self.mask_token.expand(B, V, N, -1)
        h = torch.where(visible_mask.unsqueeze(-1), h_vis, h_msk)
        h = h + self.var_emb[:, :V, :, :] + self.time_emb[:, :, :N, :]
        for blk in self.blocks:
            h = blk(h, valid_mask=None)  # predictor attends globally from visible latents -> masked queries
        return self.out_proj(self.out_norm(h))  # [B, V, N_tot, D_enc]


def sigreg_loss(z: Tensor, n_proj: int = 64, n_knots: int = 17) -> Tensor:
    """LeJEPA SIGReg: Sketched Isotropic Gaussian Regularization via Epps-Pulley characteristic function test.

    z: [N_tokens, D] latent embeddings (fp32).
    Encourages z to be isotropic N(0, I) along random 1D unit projections -> zero dimensional collapse!
    """
    zf = z.float()
    if zf.shape[0] < 16:
        return torch.zeros((), device=z.device)
    # Standardize per-sample/token batch lightly only via centering? No — SIGReg directly matches N(0, I)!
    D = zf.shape[-1]
    proj = torch.randn(D, n_proj, device=z.device, dtype=torch.float32)
    proj = F.normalize(proj, dim=0)
    x = zf @ proj  # [N_tokens, n_proj]

    # Quadrature knots t in [-4, 4] weighted by Gaussian exp(-t^2/2)
    t = torch.linspace(-4.0, 4.0, n_knots, device=z.device, dtype=torch.float32)
    w = torch.exp(-0.5 * t * t)
    w = w / w.sum()
    phi_tgt = torch.exp(-0.5 * t * t)  # exact CF of N(0, 1)

    tx = x.unsqueeze(-1) * t.view(1, 1, -1)  # [N_tokens, n_proj, K]
    cf_real = torch.cos(tx).mean(dim=0)      # [n_proj, K]
    cf_imag = torch.sin(tx).mean(dim=0)      # [n_proj, K]
    diff = (cf_real - phi_tgt.view(1, -1)).pow(2) + cf_imag.pow(2)
    return (diff * w.view(1, -1)).sum(dim=-1).mean()


def vicreg_loss(z: Tensor) -> Tensor:
    """VICReg Variance + Covariance anti-collapse penalty on flattened latents [N_tokens, D]."""
    zf = z.float()
    if zf.shape[0] < 16:
        return torch.zeros((), device=z.device)
    zf = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (zf.T @ zf) / max(1, zf.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / zf.shape[-1]
    return var_loss + 0.04 * cov_loss


class NeuroJEPAForecaster(nn.Module):
    """Complete NeuroJEPA: Self-Supervised Pretraining + Native Latent-Predicted Probabilistic Forecaster."""

    def __init__(
        self,
        n_vars: int,
        ctx_len: int,
        hor_len: int,
        patch_size: int = 8,
        d_model: int = 384,
        n_layers: int = 10,
        n_heads: int = 6,
        d_pred: int = 256,
        pred_layers: int = 5,
        dropout: float = 0.08,
        attn_type: str = "axial",
    ):
        super().__init__()
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_size = patch_size
        self.n_ctx_patches = math.ceil(ctx_len / patch_size)
        self.n_fut_patches = math.ceil(hor_len / patch_size)
        self.n_tot_patches = self.n_ctx_patches + self.n_fut_patches
        self.d_model = d_model

        self.local_win = 180 if hor_len > 60 else 60
        self.recent_k_patches = min(12, self.n_ctx_patches)
        self.recent_raw_steps = min(48 if hor_len > 60 else 32, ctx_len)

        self.encoder = NeuroJEPAEncoder(
            n_vars, patch_size, self.n_tot_patches + 4, d_model, n_layers, n_heads, dropout, attn_type
        )
        self.predictor = NeuroJEPAPredictor(
            n_vars, self.n_tot_patches + 4, d_model, d_pred, pred_layers, max(4, n_heads // 2), dropout, attn_type
        )

        # NeuroJEPA v2 Horizon Cross-Attention Decoder: fuses predicted future ICP latents with
        # ALL multivariate predicted future latents + recent high-res context boundary tokens!
        self.fut_pos_emb = nn.Parameter(torch.randn(1, self.n_fut_patches, d_model) * 0.02)
        self.dec_blocks = nn.ModuleList([
            CrossAttentionBlock(d_model, n_heads, dropout=dropout) for _ in range(2)
        ])

        # Shift-invariant recent-trajectory causal residual skip (zero-initialized -> pure additive refinement)
        self.trend_skip = nn.Sequential(
            nn.Linear(self.recent_raw_steps * 2, 96),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(96, hor_len),
        )
        nn.init.zeros_(self.trend_skip[-1].weight)
        nn.init.zeros_(self.trend_skip[-1].bias)

        # Native Latent-to-Monotonic-21-Quantile Patch Decoder (maps refined future latent patch -> P x 21 quantiles!)
        self.q_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, patch_size * 21),
        )
        self.log_spread = nn.Parameter(torch.linspace(-0.45, 0.55, self.n_fut_patches * patch_size).view(1, -1))
        self.register_buffer("q21_levels", torch.tensor(Q21_EXACT, dtype=torch.float32))
        self.q7_idx = Q7_IDX

        # Calibrated Clinical IH Head fusing: refined future ICP latents + context end latent + analytical exceedance + q21 summaries + anchor
        in_ih = 3 * d_model + 6 + 126 + 3
        self.ih_head = nn.Sequential(
            nn.LayerNorm(in_ih),
            nn.Linear(in_ih, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 6),
        )
        self.ih_alpha = nn.Parameter(torch.ones(6))
        self.ih_beta = nn.Parameter(torch.zeros(6))

    def _decode_quantiles(self, z_fut: Tensor, anchor: Tensor, scale: Tensor, med_skip: Tensor | None = None) -> Tensor:
        """Decode latent patch tensor [..., N_fut, D] -> monotonic physical quantiles [..., H, 21]."""
        raw = self.q_head(z_fut)  # [..., N_fut, P*21]
        shape_pre = raw.shape[:-2]
        raw = raw.view(*shape_pre, self.n_fut_patches * self.patch_size, 21)[..., : self.hor_len, :]
        spread = torch.exp(self.log_spread[:, : self.hor_len].clamp(-2.0, 2.5))  # [1, H]
        sc = scale.clamp(min=1.2, max=14.0)[..., None]  # [..., 1]

        med = anchor[..., None] + raw[..., 10] * (sc * 0.45)
        if med_skip is not None:
            med = med + med_skip * (sc * 0.35)
        dn = (F.softplus(raw[..., :10]) * (sc[..., None] * 0.11) * spread[..., None] + 0.015)
        up = (F.softplus(raw[..., 11:]) * (sc[..., None] * 0.11) * spread[..., None] + 0.015)
        q_lo = med[..., None] - torch.flip(torch.cumsum(torch.flip(dn, dims=[-1]), dim=-1), dims=[-1])
        q_hi = med[..., None] + torch.cumsum(up, dim=-1)
        return torch.cat([q_lo, med[..., None], q_hi], dim=-1)  # [..., H, 21]

    def sample_jepa_mask(self, B: int, V: int, dev: torch.device, mask_mode: str = "forecast_multi") -> tuple[Tensor, Tensor]:
        """Vectorized GPU generation of (visible_mask, target_mask) bool tensors [B, V, N_tot]."""
        Nc, Nt = self.n_ctx_patches, self.n_tot_patches
        vis = torch.ones((B, V, Nt), dtype=torch.bool, device=dev)
        tgt = torch.zeros((B, V, Nt), dtype=torch.bool, device=dev)

        r = torch.rand(B, device=dev)
        if mask_mode == "causal_only":
            m_causal = torch.ones(B, dtype=torch.bool, device=dev)
            m_cross = torch.zeros(B, dtype=torch.bool, device=dev)
            m_vjepa = torch.zeros(B, dtype=torch.bool, device=dev)
        elif mask_mode == "vjepa_multiblock":
            m_causal = torch.zeros(B, dtype=torch.bool, device=dev)
            m_cross = torch.zeros(B, dtype=torch.bool, device=dev)
            m_vjepa = torch.ones(B, dtype=torch.bool, device=dev)
        else:
            m_causal = r < 0.50
            m_cross = (r >= 0.50) & (r < 0.75)
            m_vjepa = r >= 0.75

        # Regime 1: Pure Causal Future-Horizon Forecasting + light 15% covariate context drop
        if m_causal.any():
            idx = m_causal.nonzero(as_tuple=True)[0]
            vis[idx, :, Nc:] = False
            tgt[idx, :, Nc:] = True
            if V > 1:
                c_drop = torch.rand((idx.numel(), V - 1, Nc), device=dev) < 0.15
                vis[idx, 1:, :Nc] &= ~c_drop

        # Regime 2: Cross-Modal Extracranial -> ICP Coupling Mask
        if m_cross.any():
            idx = m_cross.nonzero(as_tuple=True)[0]
            icp_cut = max(2, int(Nc * 0.75))
            vis[idx, 0, icp_cut:] = False
            tgt[idx, 0, icp_cut:] = True
            if V > 1:
                vis[idx, 1:, Nc:] = False
                tgt[idx, 1:, Nc:] = True

        # Regime 3: Vectorized V-JEPA Multi-Block Spatiotemporal Masking (3 spans)
        if m_vjepa.any():
            idx = m_vjepa.nonzero(as_tuple=True)[0]
            nv = idx.numel()
            t_grid = torch.arange(Nt, device=dev).view(1, 1, Nt)
            lo_sp = max(2, Nt // 10)
            hi_sp = max(lo_sp + 1, Nt // 4)
            mask_blk = torch.zeros((nv, V, Nt), dtype=torch.bool, device=dev)
            for _ in range(3):
                span = torch.randint(lo_sp, hi_sp + 1, (nv, 1, 1), device=dev)
                s0 = torch.randint(1, max(2, Nt - lo_sp), (nv, 1, 1), device=dev)
                t_in = (t_grid >= s0) & (t_grid < (s0 + span).clamp_max(Nt))
                v_sel = torch.rand((nv, V, 1), device=dev) < 0.60
                v_sel[:, 0, 0] |= (torch.rand(nv, device=dev) < 0.65)
                mask_blk |= (t_in & v_sel)
            # Keep first Nc//3 context patches visible whenever context visibility drops below 25%
            ctx_vis_frac = (~mask_blk[:, :, :Nc]).float().mean(dim=(1, 2))
            too_masked = ctx_vis_frac < 0.25
            if too_masked.any():
                mask_blk[too_masked, :, : max(2, Nc // 3)] = False
            vis[idx] = ~mask_blk
            tgt[idx] = mask_blk

        return vis, tgt

    def forward_jepa_pretrain(
        self,
        target_encoder: NeuroJEPAEncoder,
        icp_ctx: Tensor,
        cov_ctx: Tensor,
        icp_fut: Tensor,
        cov_fut: Tensor,
        mask_mode: str = "forecast_multi",
        reg_type: str = "sigreg",
        reg_w: float = 0.08,
        scale_drop_p: float = 0.50,
    ) -> dict[str, Tensor]:
        u_p, du_p, m_p, anchor, sc_loc, sc_glob, mean_loc, obs_rate = _causal_patchify(
            icp_ctx, cov_ctx, icp_fut, cov_fut, self.patch_size, self.n_fut_patches, local_win=self.local_win
        )
        B, V, Nt, _ = u_p.shape
        vis_mask, tgt_mask = self.sample_jepa_mask(B, V, u_p.device, mask_mode)

        patch_has_obs = m_p.sum(dim=-1) > 0.5  # [B, V, Nt]
        eff_tgt = tgt_mask & patch_has_obs

        # Target Encoder E_bar (stop-grad, full unmasked window, zero scale-drop)
        with torch.no_grad():
            z_tgt_raw = target_encoder(
                u_p, du_p, m_p, anchor, sc_loc, sc_glob, mean_loc, obs_rate, visible_mask=None, scale_drop_p=0.0
            )
            z_tgt = F.layer_norm(z_tgt_raw.float(), (self.d_model,))

        # Online Context Encoder E_theta (visible patches ONLY)
        z_ctx = self.encoder(
            u_p, du_p, m_p, anchor, sc_loc, sc_glob, mean_loc, obs_rate, visible_mask=vis_mask, scale_drop_p=scale_drop_p
        )
        # Latent Predictor P_phi -> predict masked target latents
        z_pred = self.predictor(z_ctx, vis_mask).float()

        ch_w = torch.ones((1, V, 1), device=u_p.device, dtype=torch.float32)
        ch_w[:, 0, :] = 2.5
        w_tok = eff_tgt.float() * ch_w
        denom = w_tok.sum().clamp_min(1.0)

        l1_tok = F.smooth_l1_loss(z_pred, z_tgt, beta=1.0, reduction="none").mean(dim=-1)
        cos_tok = 1.0 - F.cosine_similarity(z_pred, z_tgt, dim=-1)
        pred_loss = ((l1_tok + 0.5 * cos_tok) * w_tok).sum() / denom

        vis_toks = z_ctx[vis_mask & patch_has_obs]
        if vis_toks.shape[0] > 2048:
            perm = torch.randperm(vis_toks.shape[0], device=z_ctx.device)[:2048]
            vis_toks = vis_toks[perm]
        if reg_type == "sigreg":
            reg_loss = sigreg_loss(vis_toks)
        elif reg_type == "vicreg":
            reg_loss = vicreg_loss(vis_toks)
        else:
            reg_loss = torch.zeros((), device=z_ctx.device)

        total = pred_loss + reg_w * reg_loss
        return {
            "loss": total,
            "pred": pred_loss.detach(),
            "reg": reg_loss.detach(),
            "std_z": vis_toks.float().std(dim=0).mean().detach() if vis_toks.shape[0] > 8 else torch.zeros((), device=z_ctx.device),
        }

    def forward_forecast(
        self,
        icp_ctx: Tensor,
        cov_ctx: Tensor,
        last_icp: Tensor,
        scale_drop_p: float = 0.0,
        return_all_q: bool = False,
    ) -> tuple[Tensor, ...]:
        # Strictly causal: pass ONLY past context (icp_fut=None, cov_fut=None)!
        u_ctx, du_ctx, m_ctx, anchor, sc_loc, sc_glob, mean_loc, obs_rate = _causal_patchify(
            icp_ctx, cov_ctx, None, None, self.patch_size, self.n_fut_patches, local_win=self.local_win
        )
        B, V, Nc, _ = u_ctx.shape
        Nf = self.n_fut_patches
        dev = u_ctx.device

        # Encode past context with E_theta
        z_ctx = self.encoder(
            u_ctx, du_ctx, m_ctx, anchor, sc_loc, sc_glob, mean_loc, obs_rate, visible_mask=None, scale_drop_p=scale_drop_p
        )  # [B, V, Nc, D]

        # Run pretrained JEPA Predictor P_phi to predict future multivariate latent states!
        z_pad = torch.zeros((B, V, Nf, self.d_model), device=dev, dtype=z_ctx.dtype)
        z_in = torch.cat([z_ctx, z_pad], dim=2)
        vis_mask = torch.zeros((B, V, Nc + Nf), dtype=torch.bool, device=dev)
        vis_mask[:, :, :Nc] = True
        z_pred_all = self.predictor(z_in, vis_mask)  # [B, V, Nc+Nf, D]
        z_fut_all = z_pred_all[:, :, Nc:, :]         # [B, V, Nf, D]

        # NeuroJEPA v2 Horizon Cross-Attention Decoder: refine future ICP queries using
        # BOTH all multivariate future predicted latents AND recent boundary context latents!
        k_rec = min(self.recent_k_patches, Nc)
        mem = torch.cat([
            z_fut_all.reshape(B, V * Nf, self.d_model),
            z_ctx[:, :, -k_rec:, :].reshape(B, V * k_rec, self.d_model),
        ], dim=1)
        q_icp = z_fut_all[:, 0] + self.fut_pos_emb[:, :Nf, :]
        for dec_blk in self.dec_blocks:
            q_icp = dec_blk(q_icp, mem)

        # Shift-invariant recent-trajectory causal residual skip
        rec_raw = icp_ctx[:, -self.recent_raw_steps :]
        rec_obs = torch.isfinite(rec_raw)
        rec_norm = torch.arcsinh((torch.where(rec_obs, rec_raw, anchor[:, 0:1]) - anchor[:, 0:1]) / sc_loc[:, 0:1])
        rec_norm = torch.where(rec_obs, rec_norm, torch.zeros_like(rec_norm)).clamp(-6.0, 6.0)
        med_skip = self.trend_skip(torch.cat([rec_norm, rec_obs.float()], dim=-1))

        # Decode ICP future quantiles [B, H, 21]
        q21 = self._decode_quantiles(q_icp, anchor[:, 0], sc_loc[:, 0], med_skip=med_skip)
        q7 = q21[..., self.q7_idx]

        # Clinical IH head combining refined future ICP latents + end-context ICP latent + analytical 21-quantile exceedance
        z_f0 = q_icp.float()
        z_c0 = z_ctx[:, 0].float()
        h_feat = torch.cat([z_f0.mean(dim=1), z_f0[:, -1], z_c0[:, -1]], dim=-1)  # [B, 3*D]

        q21_f = q21.float()
        b1 = max(1, self.hor_len // 4)
        b2 = max(b1 + 1, self.hor_len // 2)
        h_slices = (b1, b2, self.hor_len)
        k_tops = (max(1, b1 // 5), max(1, b2 // 6), max(1, self.hor_len // 12))
        an_probs = []
        for thr in IH_THRESHOLDS:
            p_step = torch.sigmoid((q21_f - thr) / 1.5).mean(dim=-1)
            for hs, kt in zip(h_slices, k_tops):
                an_probs.append(torch.topk(p_step[:, :hs], k=min(kt, hs), dim=1).values.mean(dim=1))
        an_p = torch.stack(an_probs, dim=-1).clamp(1e-4, 1.0 - 1e-4)
        an_logit = torch.logit(an_p)

        q_norm = (q21_f - 15.0) / 10.0
        feats = []
        for s, e in ((0, b1), (b1, b2), (b2, self.hor_len)):
            seg = q_norm[:, s:e, :]
            feats.append(seg.mean(dim=1))
            feats.append(seg.amax(dim=1))
        anc = torch.stack([(last_icp - 15.0) / 10.0, (last_icp >= 15.0).float(), (last_icp >= 20.0).float()], dim=-1)
        ih_res = self.ih_head(torch.cat([h_feat, an_p, *feats, anc], dim=-1))
        ih_logits = self.ih_alpha * an_logit + self.ih_beta + ih_res

        if return_all_q:
            q_bv = self._decode_quantiles(z_fut_all, anchor, sc_loc)  # [B, V, H, 21]
            return q21, q7, ih_logits, q_bv
        return q21, q7, ih_logits


def run_neurojepa(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    store_dir = Path(args.store)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.name or f"neurojepa_{args.attn}_{args.reg}_L{args.ctx_len}_s{args.seed}"

    ds_tr = RawICPWindowDataset(
        store_dir, "train", ctx_len=args.ctx_len, hor_len=args.hor_len,
        return_cov_future=True, seed=args.seed,
    )
    ds_va = RawICPWindowDataset(store_dir, "val", ctx_len=args.ctx_len, hor_len=args.hor_len)
    n_vars = 1 + len(ds_tr.cov_idx)
    aux_pos = ds_tr.aux_cov_pos if args.aux_cov_w > 0.0 else []

    net = NeuroJEPAForecaster(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        hor_len=args.hor_len,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_pred=args.d_pred,
        pred_layers=args.pred_layers,
        dropout=args.dropout,
        attn_type=args.attn,
    ).to(dev)

    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[{tag}] NeuroJEPA stage={args.stage} attn={args.attn} reg={args.reg} mask={args.mask_mode} "
        f"V={n_vars} ctx={args.ctx_len} hor={args.hor_len} P={args.patch_size} D={args.d_model} L={args.n_layers} "
        f"params={n_params/1e6:.2f}M tr={len(ds_tr)} va={len(ds_va)} aux_pos={aux_pos} dev={dev}",
        flush=True,
    )

    if args.patient_balanced:
        w_samp = torch.from_numpy(ds_tr.base.patient_sample_weights(0.5))
        sampler = WeightedRandomSampler(w_samp, num_samples=len(ds_tr), replacement=True)
        tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    else:
        tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    # =========================================================================
    # STAGE 1: SELF-SUPERVISED NEURO-JEPA PRETRAINING
    # =========================================================================
    pretrain_history = []
    if args.stage in ("pretrain_and_finetune", "pretrain_and_probe"):
        if args.init_ckpt and Path(args.init_ckpt).exists():
            print(f"[{tag}] Loading pretrained JEPA backbone from {args.init_ckpt}", flush=True)
            ck = torch.load(args.init_ckpt, map_location=dev, weights_only=False)
            net.encoder.load_state_dict(ck["encoder"])
            net.predictor.load_state_dict(ck["predictor"])
        elif args.pretrain_steps > 0:
            target_enc = copy.deepcopy(net.encoder).to(dev)
            target_enc.requires_grad_(False)

            p_params = list(net.encoder.parameters()) + list(net.predictor.parameters())
            decay_p = [p for p in p_params if p.ndim >= 2]
            plain_p = [p for p in p_params if p.ndim < 2]
            opt_pt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.04}, {"params": plain_p, "weight_decay": 0.0}],
                lr=args.pretrain_lr, betas=(0.9, 0.95), fused=torch.cuda.is_available(),
            )
            pt_warm = max(100, int(0.08 * args.pretrain_steps))
            net.train()
            tr_iter = iter(tr_loader)
            t0 = time.time()
            acc_l, acc_p, acc_r, acc_s, acc_n = 0.0, 0.0, 0.0, 0.0, 0

            for step in range(1, args.pretrain_steps + 1):
                try:
                    batch = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    batch = next(tr_iter)

                if step <= pt_warm:
                    cur_lr = args.pretrain_lr * step / pt_warm
                else:
                    prog = (step - pt_warm) / max(1, args.pretrain_steps - pt_warm)
                    cur_lr = args.pretrain_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for g in opt_pt.param_groups:
                    g["lr"] = cur_lr

                icp_ctx = batch["icp_ctx"].to(dev, non_blocking=True)
                cov_ctx = batch["cov_ctx"].to(dev, non_blocking=True)
                y_raw = torch.where(batch["y_mask"].to(dev, non_blocking=True) > 0.5, batch["y"].to(dev, non_blocking=True), torch.full_like(batch["y"].to(dev, non_blocking=True), float("nan")))
                cov_y = torch.where(batch["cov_y_mask"].to(dev, non_blocking=True) > 0.5, batch["cov_y"].to(dev, non_blocking=True), torch.full_like(batch["cov_y"].to(dev, non_blocking=True), float("nan")))

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    out = net.forward_jepa_pretrain(
                        target_enc, icp_ctx, cov_ctx, y_raw, cov_y,
                        mask_mode=args.mask_mode, reg_type=args.reg, reg_w=args.reg_w, scale_drop_p=0.50,
                    )
                loss = out["loss"]
                opt_pt.zero_grad(set_to_none=True)
                loss.backward()
                if not torch.isfinite(loss):
                    continue
                torch.nn.utils.clip_grad_norm_(p_params, 1.0)
                opt_pt.step()

                # Cosine EMA update of target encoder E_bar (0.994 -> 0.999)
                prog_all = step / max(1, args.pretrain_steps)
                m_ema = 0.994 + 0.005 * (1.0 - math.cos(math.pi * prog_all)) * 0.5
                with torch.no_grad():
                    for pt, po in zip(target_enc.parameters(), net.encoder.parameters()):
                        pt.data.mul_(m_ema).add_(po.data, alpha=1.0 - m_ema)

                acc_l += float(loss.detach())
                acc_p += float(out["pred"])
                acc_r += float(out["reg"])
                acc_s += float(out["std_z"])
                acc_n += 1

                if step % 250 == 0 or step == args.pretrain_steps:
                    rec = {
                        "step": step,
                        "loss": round(acc_l / max(1, acc_n), 4),
                        "pred": round(acc_p / max(1, acc_n), 4),
                        "reg": round(acc_r / max(1, acc_n), 4),
                        "std_z": round(acc_s / max(1, acc_n), 4),
                    }
                    pretrain_history.append(rec)
                    print(
                        f"  [{tag} JEPA-PT] step {step}/{args.pretrain_steps} loss={rec['loss']:.4f} "
                        f"pred={rec['pred']:.4f} reg={rec['reg']:.4f} std_z={rec['std_z']:.3f} "
                        f"lr={cur_lr:.2e} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
                    acc_l = acc_p = acc_r = acc_s = 0.0
                    acc_n = 0

            # Initialize encoder from EMA target encoder (standard I-JEPA / V-JEPA practice: cleaner representations!)
            net.encoder.load_state_dict(target_enc.state_dict())
            torch.save({"encoder": net.encoder.state_dict(), "predictor": net.predictor.state_dict(), "history": pretrain_history}, out_dir / f"jepa_pretrained_{tag}.pt")
            print(f"  [{tag}] Saved pretrained JEPA backbone ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # EVALUATION HELPER
    # =========================================================================
    @torch.inference_mode()
    def eval_split(eval_mod: NeuroJEPAForecaster, ds: RawICPWindowDataset, bs: int) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
        eval_mod.eval()
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
        q7s, ihs, ys, licps, pids = [], [], [], [], []
        if args.ft_scale_drop >= 1.0:
            # Pure shift-invariant evaluation: keep scale_drop_p=1.0 at test time too!
            eval_sd = 1.0
        else:
            eval_sd = 0.0
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                _, q7, ih_log = eval_mod.forward_forecast(
                    batch["icp_ctx"].to(dev), batch["cov_ctx"].to(dev), batch["last_icp"].to(dev), scale_drop_p=eval_sd
                )
            q7s.append(np.sort(q7.float().cpu().numpy(), axis=-1))
            ihs.append(torch.sigmoid(ih_log.float()).cpu().numpy())
            ym = batch["y_mask"].numpy().astype(bool)
            ys.append(np.where(ym, batch["y"].numpy(), np.nan))
            licps.append(batch["last_icp"].numpy())
            pids.append(batch["pid"].numpy())
        y_q = np.concatenate(q7s, axis=0)
        ih_arr = np.concatenate(ihs, axis=0)
        ih_dict = {}
        if args.hor_len == 60:
            pos = 0
            for thr in IH_THRESHOLDS:
                for h in IH_HORIZONS:
                    ih_dict[f"ih{int(thr)}_{h}m"] = ih_arr[:, pos]
                    pos += 1
        m = evaluate_forecasts(np.concatenate(ys), y_q, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict or None)
        return m, y_q, ih_dict

    h_w = torch.linspace(1.25, 0.85, args.hor_len, device=dev).view(1, args.hor_len, 1)
    ih_pw = torch.full((6,), 2.0, device=dev)

    def _run_supervised_phase(phase_name: str, freeze_backbone: bool, n_steps: int, base_lr: float, scale_drop: float) -> tuple[dict[str, Any], int]:
        if freeze_backbone:
            net.encoder.requires_grad_(False)
            net.predictor.requires_grad_(False)
        else:
            net.requires_grad_(True)

        # Layer-Wise Learning Rate Decay (LLRD) for smooth JEPA fine-tuning without forgetting!
        head_p, pred_d, pred_p = [], [], []
        enc_block_d: dict[int, list[nn.Parameter]] = {}
        enc_block_p: dict[int, list[nn.Parameter]] = {}
        enc_stem_d, enc_stem_p = [], []
        n_enc_l = len(net.encoder.blocks)
        llrd = 0.85 if (not freeze_backbone and args.stage == "pretrain_and_finetune") else 1.0

        for n, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if (
                n.startswith("q_head.") or n.startswith("ih_head.") or n.startswith("dec_blocks.")
                or n.startswith("trend_skip.") or n in ("log_spread", "ih_alpha", "ih_beta", "fut_pos_emb")
            ):
                head_p.append(p)
            elif n.startswith("predictor."):
                (pred_d if p.ndim >= 2 else pred_p).append(p)
            elif n.startswith("encoder.blocks."):
                bi = int(n.split(".")[2])
                (enc_block_d if p.ndim >= 2 else enc_block_p).setdefault(bi, []).append(p)
            else:
                (enc_stem_d if p.ndim >= 2 else enc_stem_p).append(p)

        head_mult = 1.0 if freeze_backbone else 4.5
        groups = [
            {"params": head_p, "lr": base_lr * head_mult, "weight_decay": 0.02, "mult": head_mult},
            {"params": pred_d, "lr": base_lr * 1.2, "weight_decay": 0.04, "mult": 1.2},
            {"params": pred_p, "lr": base_lr * 1.2, "weight_decay": 0.0, "mult": 1.2},
            {"params": enc_stem_d, "lr": base_lr * (llrd ** n_enc_l), "weight_decay": 0.04, "mult": llrd ** n_enc_l},
            {"params": enc_stem_p, "lr": base_lr * (llrd ** n_enc_l), "weight_decay": 0.0, "mult": llrd ** n_enc_l},
        ]
        for bi in range(n_enc_l):
            m_bi = llrd ** (n_enc_l - 1 - bi)
            if bi in enc_block_d:
                groups.append({"params": enc_block_d[bi], "lr": base_lr * m_bi, "weight_decay": 0.04, "mult": m_bi})
            if bi in enc_block_p:
                groups.append({"params": enc_block_p[bi], "lr": base_lr * m_bi, "weight_decay": 0.0, "mult": m_bi})
        opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=base_lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())
        ema_net = copy.deepcopy(net).to(dev)
        ema_net.requires_grad_(False)
        warm = max(40, int(0.06 * n_steps))
        eval_every = max(200, n_steps // 10)

        best_score = float("inf")
        best_val = {}
        best_step = 0
        best_path = out_dir / f"best_{tag}_{phase_name}.pt"

        net.train()
        tr_iter = iter(tr_loader)
        t0 = time.time()
        acc = 0.0
        acc_n = 0

        for step in range(1, n_steps + 1):
            try:
                batch = next(tr_iter)
            except StopIteration:
                tr_iter = iter(tr_loader)
                batch = next(tr_iter)

            if step <= warm:
                cur_lr = base_lr * step / warm
            else:
                prog = (step - warm) / max(1, n_steps - warm)
                cur_lr = base_lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = cur_lr * g["mult"]

            icp_ctx = batch["icp_ctx"].to(dev, non_blocking=True)
            cov_ctx = batch["cov_ctx"].to(dev, non_blocking=True)
            last_icp = batch["last_icp"].to(dev, non_blocking=True)
            y = batch["y"].to(dev, non_blocking=True)
            y_mask = batch["y_mask"].to(dev, non_blocking=True)
            ih_y = batch["ih_y"].to(dev, non_blocking=True)
            ih_mask = batch["ih_mask"].to(dev, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                if aux_pos and not freeze_backbone:
                    q21, q7, ih_logits, q_bv = net.forward_forecast(icp_ctx, cov_ctx, last_icp, scale_drop_p=scale_drop, return_all_q=True)
                else:
                    q21, q7, ih_logits = net.forward_forecast(icp_ctx, cov_ctx, last_icp, scale_drop_p=scale_drop)
                    q_bv = None

            q21_f = q21.float()
            err = y[..., None] - q21_f
            ql = net.q21_levels.view(1, 1, -1)
            pin = torch.maximum(ql * err, (ql - 1.0) * err)
            m = y_mask[..., None]
            pin_loss = (pin * h_w * m).sum() / (m.sum() * ql.shape[-1]).clamp_min(1.0)

            med = q7[..., 3].float()
            hub_loss = (F.smooth_l1_loss(med, y, beta=2.0, reduction="none") * y_mask).sum() / y_mask.sum().clamp_min(1.0)
            ih_loss = (F.binary_cross_entropy_with_logits(ih_logits.float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_mask).sum() / ih_mask.sum().clamp_min(1.0)
            loss = pin_loss + 0.25 * hub_loss + 0.35 * ih_loss

            if q_bv is not None and "cov_y" in batch:
                cov_y = batch["cov_y"].to(dev, non_blocking=True)
                cov_ym = batch["cov_y_mask"].to(dev, non_blocking=True)
                aux_ls = []
                for ap_i in aux_pos:
                    q_c = q_bv[:, 1 + ap_i, :, :].float()
                    yc = cov_y[:, ap_i, :]
                    mc = cov_ym[:, ap_i, :]
                    if mc.sum() > 10:
                        ec = (yc[..., None] - q_c) / 2.5
                        pc = torch.maximum(ql * ec, (ql - 1.0) * ec)
                        aux_ls.append((pc * mc[..., None]).sum() / (mc.sum() * ql.shape[-1]).clamp_min(1.0))
                if aux_ls:
                    loss = loss + args.aux_cov_w * (sum(aux_ls) / len(aux_ls))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss):
                continue
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            opt.step()

            dec = args.ema if step > 100 else 0.94
            with torch.no_grad():
                for pe, p in zip(ema_net.parameters(), net.parameters()):
                    pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

            acc += float(loss.detach())
            acc_n += 1
            if step % 250 == 0:
                print(f"  [{tag} {phase_name}] step {step}/{n_steps} loss={acc/max(1,acc_n):.4f} lr={cur_lr:.2e} elapsed={time.time()-t0:.1f}s", flush=True)
                acc = 0.0
                acc_n = 0

            if step % eval_every == 0 or step == n_steps:
                vm, _, _ = eval_split(ema_net, ds_va, max(args.batch_size, 128))
                net.train()
                score = vm["crps_all"] + 0.5 * vm["mae_all"]
                print(
                    f"  [{tag} {phase_name}] VAL step={step}: MAE={vm['mae_all']} CRPS={vm['crps_all']} "
                    f"Skill={vm['skill_all']} Cov90={vm['cov90_all']} IH20_30m={vm.get('auroc_ih20_30m')} "
                    f"OnsetIH20={vm.get('onset_auroc_ih20_30m')}",
                    flush=True,
                )
                if score < best_score:
                    best_score = score
                    best_val = vm
                    best_step = step
                    torch.save({"state_dict": ema_net.state_dict(), "step": step, "val": vm}, best_path)

        if best_path.exists():
            ck = torch.load(best_path, map_location=dev, weights_only=False)
            net.load_state_dict(ck["state_dict"])
        return best_val, best_step

    # =========================================================================
    # STAGE 2A (Optional): FROZEN-ENCODER JEPA PROBE (quantifies pure JEPA repr quality!)
    # =========================================================================
    probe_val = None
    if args.stage in ("pretrain_and_finetune", "pretrain_and_probe") and args.probe_steps > 0:
        probe_val, _ = _run_supervised_phase("probe", freeze_backbone=True, n_steps=args.probe_steps, base_lr=1.5e-3, scale_drop=0.0)

    # =========================================================================
    # STAGE 2B: END-TO-END FINE-TUNING (or From-Scratch Supervised Control)
    # =========================================================================
    best_step = 0
    if args.stage != "pretrain_and_probe":
        ft_lr = args.ft_lr if args.stage == "pretrain_and_finetune" else args.scratch_lr
        _, best_step = _run_supervised_phase("ft", freeze_backbone=False, n_steps=args.ft_steps, base_lr=ft_lr, scale_drop=args.ft_scale_drop)

    # Final evaluation on all splits
    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    metrics: dict[str, Any] = {
        "tag": tag, "stage": args.stage, "attn": args.attn, "reg": args.reg, "mask_mode": args.mask_mode,
        "ctx_len": args.ctx_len, "hor_len": args.hor_len, "patch_size": args.patch_size,
        "d_model": args.d_model, "n_layers": args.n_layers, "params": n_params,
        "pretrain_steps": args.pretrain_steps if args.stage != "scratch_control" else 0,
        "ft_steps": args.ft_steps, "best_step": best_step,
        "probe_val_crps": probe_val.get("crps_all") if probe_val else None,
        "probe_val_mae": probe_val.get("mae_all") if probe_val else None,
        "pretrain_history": pretrain_history,
    }
    for sp in eval_splits:
        ds = RawICPWindowDataset(store_dir, sp, ctx_len=args.ctx_len, hor_len=args.hor_len)
        if len(ds) == 0:
            continue
        m, y_q, ih_dict = eval_split(net, ds, max(args.batch_size, 128))
        metrics[sp] = m
        save_dict = {"y_q": y_q}
        save_dict.update({f"ih_{k}": v for k, v in ih_dict.items()})
        np.savez_compressed(out_dir / f"preds_{tag}_{sp}.npz", **save_dict)
        print(
            f"  [FINAL {tag}] {sp}: MAE={m.get('mae_all')} CRPS={m.get('crps_all')} "
            f"Skill={m.get('skill_all')} Cov90={m.get('cov90_all')} IH20_30m={m.get('auroc_ih20_30m')} "
            f"OnsetIH20={m.get('onset_auroc_ih20_30m')}",
            flush=True,
        )
    save_eval_report(out_dir / f"metrics_{tag}.json", metrics)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["pretrain_and_finetune", "pretrain_and_probe", "scratch_control"], default="pretrain_and_finetune")
    ap.add_argument("--attn", choices=["axial", "full"], default="axial")
    ap.add_argument("--reg", choices=["sigreg", "vicreg", "none"], default="sigreg")
    ap.add_argument("--reg-w", type=float, default=0.08)
    ap.add_argument("--mask-mode", choices=["forecast_multi", "causal_only", "vjepa_multiblock"], default="forecast_multi")
    ap.add_argument("--ctx-len", type=int, default=256)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--patch-size", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-pred", type=int, default=256)
    ap.add_argument("--pred-layers", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pretrain-steps", type=int, default=6000)
    ap.add_argument("--pretrain-lr", type=float, default=5e-4)
    ap.add_argument("--probe-steps", type=int, default=800)
    ap.add_argument("--ft-steps", type=int, default=3500)
    ap.add_argument("--ft-lr", type=float, default=1.5e-4)
    ap.add_argument("--scratch-lr", type=float, default=4e-4)
    ap.add_argument("--ft-scale-drop", type=float, default=0.20)
    ap.add_argument("--aux-cov-w", type=float, default=0.15)
    ap.add_argument("--ema", type=float, default=0.994)
    ap.add_argument("--patient-balanced", action="store_true")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    run_neurojepa(args)


if __name__ == "__main__":
    main()
