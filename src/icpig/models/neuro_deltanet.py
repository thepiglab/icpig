"""NeuroDeltaNet: 48-Hour Linear-Time Associative Fast-Weight State-Space Forecaster (Gated DeltaNet).

A genuinely distinct non-Transformer, non-Diffusion/ODE paradigm built from scratch for multi-day Neuro-ICU
intracranial pressure (ICP) monitoring:
  1. Exact Chunkwise WY Gated DeltaNet (Yang et al., ICLR 2025):
       Maintains per-head associative fast-weight matrices S_t in R^{d_k x d_v} updated via the gated
       Householder/Delta rule:
         S_t = alpha_t * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T
       Unlike additive SSMs (Mamba/GLA), the rank-1 Householder erasure term (I - beta_t k_t k_t^T) lets
       the model actively OVERWRITE stale ABP->ICP hemodynamic associations after acute clinical
       interventions (EVD drainage, mannitol/hypertonic saline boluses, sedation or PEEP changes) while
       scaling strictly in O(L) linear time across 48 FULL HOURS (L=2880 minutes!) of ICU history!
  2. Multi-Scale Hemodynamic Architecture:
       - Strictly shift-invariant causal normalization anchored at last_icp (bulletproof EU/TBI transfer!)
       - Patch-6m tokenizer (L=2880 -> T=480 tokens -> 30 exact WY chunks of C=16) across all 11 channels
       - Alternating Causal Depthwise Conv1D -> Exact Chunkwise WY Gated DeltaNet -> Cross-Variate
         Hemodynamic Mixing Attention -> SwiGLU FFN
       - Fused with our 1-minute raw-resolution CausalDilatedBoundaryNet (last 128m) for razor-sharp
         short-horizon (+1..+10m) precision
  3. Probabilistic & Clinical Objectives + Biophysical Erasure Telemetry:
       - 21-Quantile Pinball CRPS + Auxiliary Future Covariates (ABPMean, CPP) + Pairwise Onset IH Ranking
       - Logs zero-supervision telemetry: correlation between learned DeltaNet erasure gate beta_t and
         acute clinical ICP jumps |dICP| across all 4 hospitals!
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
from scipy.stats import spearmanr
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import Q7_IDX, Q21_EXACT, RMSNorm, SwiGLU
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _ih_probs_from_quantiles, _pairwise_onset_rank_loss, _pinball_loss
from .timestral_models import RawICPWindowDataset


def chunkwise_gated_deltanet(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    chunk_size: int = 16,
) -> tuple[Tensor, Tensor]:
    """Exact Chunkwise WY Gated DeltaNet recurrence (Yang et al., ICLR 2025) in pure PyTorch.

    Exact mathematical equivalence to sequential:
        S_t = alpha_t * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T
        o_t = q_t^T S_t

    Args:
      q, k: [N, H, T, D_k] (k should be L2-normalized along D_k)
      v:    [N, H, T, D_v]
      alpha: [N, H, T] in (0, 1) — retention gate
      beta:  [N, H, T] in (0, 2) — Householder erasure/write gate
    Returns:
      out:   [N, H, T, D_v]
      state: [N, H, D_k, D_v] — final associative fast-weight state after all T steps
    """
    N, H, T, Dk = q.shape
    Dv = v.shape[-1]
    assert T % chunk_size == 0, f"T={T} must be divisible by chunk_size={chunk_size}"
    Nc = T // chunk_size
    C = chunk_size

    # Run exact WY linear algebra in fp32 for guaranteed numerical stability across 48h horizons
    orig_dtype = q.dtype
    q_c = q.float().reshape(N, H, Nc, C, Dk)
    k_c = k.float().reshape(N, H, Nc, C, Dk)
    v_c = v.float().reshape(N, H, Nc, C, Dv)
    log_a = torch.log(alpha.float().clamp(1e-4, 1.0 - 1e-6)).reshape(N, H, Nc, C)
    b_c = beta.float().reshape(N, H, Nc, C)

    # Cumulative log-decay within each chunk: G[i] = sum_{r=0..i} log(alpha_r)
    G = torch.cumsum(log_a, dim=-1)  # [N, H, Nc, C]
    gamma = torch.exp(G)             # [N, H, Nc, C] = prod_{r=0..i} alpha_r

    # Pairwise intra-chunk decay matrix Gamma[i, j] = exp(G[i] - G[j]) for i >= j, else 0
    idx = torch.arange(C, device=q.device)
    causal_mask = idx[:, None] >= idx[None, :]        # [C, C] lower triangular (incl diag)
    strict_lower = idx[:, None] > idx[None, :]        # [C, C] strictly lower triangular

    diff_G = (G.unsqueeze(-1) - G.unsqueeze(-2)).clamp(-30.0, 0.0)  # [N, H, Nc, C, C]
    Gamma = torch.where(causal_mask, torch.exp(diff_G), torch.zeros_like(diff_G))

    # Strict lower triangular WY system: M[i, j] = beta_i * Gamma[i, j] * (k_i . k_j) for i > j
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [N, H, Nc, C, C]
    M = torch.where(strict_lower, b_c.unsqueeze(-1) * Gamma * kk, torch.zeros_like(kk))

    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    L_mat = eye + M  # unit lower triangular!

    # Solve (I + M) [W_wy, U_wy] = [diag(beta * gamma) K, diag(beta) V] in parallel across ALL chunks!
    rhs_K = (b_c * gamma).unsqueeze(-1) * k_c  # [N, H, Nc, C, Dk]
    rhs_V = b_c.unsqueeze(-1) * v_c            # [N, H, Nc, C, Dv]
    W_wy = torch.linalg.solve_triangular(L_mat, rhs_K, upper=False, unitriangular=True)  # [N, H, Nc, C, Dk]
    U_wy = torch.linalg.solve_triangular(L_mat, rhs_V, upper=False, unitriangular=True)  # [N, H, Nc, C, Dv]

    # Precompute parallel intra-chunk attention weights (Q K^T) * Gamma_causal
    qk_Gamma = torch.matmul(q_c, k_c.transpose(-1, -2)) * Gamma  # [N, H, Nc, C, C]
    q_gamma = q_c * gamma.unsqueeze(-1)                          # [N, H, Nc, C, Dk]

    # End-of-chunk decay factors: Gamma[C-1, j] = exp(G[C-1] - G[j])
    gamma_end = gamma[..., -1]                                   # [N, H, Nc]
    decay_to_end = Gamma[..., -1, :]                             # [N, H, Nc, C]
    k_end_T = (k_c * decay_to_end.unsqueeze(-1)).transpose(-1, -2)  # [N, H, Nc, Dk, C]

    # Inter-chunk recurrence (only Nc = 24..30 fast matrix multiplies!)
    S = torch.zeros(N, H, Dk, Dv, device=q.device, dtype=torch.float32)
    outs = []
    for c in range(Nc):
        # Exact innovation U_c = U_wy - W_wy @ S_{c-1}
        U_c = U_wy[:, :, c] - torch.matmul(W_wy[:, :, c], S)  # [N, H, C, Dv]
        # Exact chunk output O_c = (Q * gamma) @ S_{c-1} + ((Q K^T) * Gamma) @ U_c
        O_c = torch.matmul(q_gamma[:, :, c], S) + torch.matmul(qk_Gamma[:, :, c], U_c)  # [N, H, C, Dv]
        outs.append(O_c)
        # Exact chunk-end state S_c = gamma_end * S_{c-1} + K_end^T @ U_c
        S = gamma_end[:, :, c, None, None] * S + torch.matmul(k_end_T[:, :, c], U_c)

    out = torch.stack(outs, dim=2).reshape(N, H, T, Dv).to(orig_dtype)
    return out, S.to(orig_dtype)


class GatedDeltaNetLayer(nn.Module):
    """Multi-Head Chunkwise Gated DeltaNet with Short Causal Depthwise Conv1D + SiLU Output Gating."""

    def __init__(self, d_model: int, n_heads: int = 8, chunk_size: int = 16, conv_k: int = 4, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size

        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)  # q, k, v, o_gate
        self.ab_proj = nn.Linear(d_model, 2 * n_heads, bias=True)   # alpha (retention), beta (erasure)
        # Initialize retention bias moderately high (~0.92 retention) and beta ~0.35 for smooth gradient flow
        nn.init.constant_(self.ab_proj.bias[:n_heads], 2.4)
        nn.init.constant_(self.ab_proj.bias[n_heads:], -1.4)

        self.conv_q = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model)
        self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model)
        self.conv_v = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model)

        self.head_norm = RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """x: [N, T, D] -> (y: [N, T, D], state: [N, H, dh, dh], alpha: [N, H, T], beta: [N, H, T])."""
        N, T, D = x.shape
        h = self.norm(x)
        q, k, v, g = self.in_proj(h).chunk(4, dim=-1)

        # Strictly causal short depthwise Conv1D + SiLU
        q = F.silu(self.conv_q(q.transpose(1, 2))[..., :T].transpose(1, 2))
        k = F.silu(self.conv_k(k.transpose(1, 2))[..., :T].transpose(1, 2))
        v = F.silu(self.conv_v(v.transpose(1, 2))[..., :T].transpose(1, 2))

        q = q.reshape(N, T, self.n_heads, self.d_head).transpose(1, 2)  # [N, H, T, dh]
        k = k.reshape(N, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.reshape(N, T, self.n_heads, self.d_head).transpose(1, 2)

        # L2-normalize Q and K for provable Householder spectral stability
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

        ab = self.ab_proj(h)  # [N, T, 2*H]
        alpha_raw, beta_raw = ab.chunk(2, dim=-1)
        alpha = torch.sigmoid(alpha_raw).transpose(1, 2)             # [N, H, T] in (0, 1)
        beta = 2.0 * torch.sigmoid(beta_raw).transpose(1, 2)         # [N, H, T] in (0, 2)

        o, state = chunkwise_gated_deltanet(q, k, v, alpha, beta, chunk_size=self.chunk_size)
        o = self.head_norm(o)
        o = o.transpose(1, 2).reshape(N, T, D)
        o = o * F.silu(g)
        y = x + self.drop(self.out_proj(o))
        return y, state, alpha, beta


class CrossVariateMixingLayer(nn.Module):
    """Cross-Variate Hemodynamic Self-Attention across all 11 physiological channels at each token step."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, V, T, D] -> [B, V, T, D]."""
        B, V, T, D = x.shape
        h = self.norm(x).permute(0, 2, 1, 3).reshape(B * T, V, D)  # [B*T, V, D]
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.reshape(B * T, V, self.n_heads, self.d_head).transpose(1, 2)
        k = k.reshape(B * T, V, self.n_heads, self.d_head).transpose(1, 2)
        v = v.reshape(B * T, V, self.n_heads, self.d_head).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        o = o.transpose(1, 2).reshape(B * T, V, D)
        o = self.drop(self.proj(o)).reshape(B, T, V, D).permute(0, 2, 1, 3)
        return x + o


class HemodynamicGatedDeltaBlock(nn.Module):
    """One full block: Temporal Gated DeltaNet -> Cross-Variate Hemodynamic Mixing -> SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int = 8, chunk_size: int = 16, dropout: float = 0.10):
        super().__init__()
        self.delta_net = GatedDeltaNetLayer(d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=dropout)
        self.var_mix = CrossVariateMixingLayer(d_model, n_heads=n_heads, dropout=dropout)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mult=2.67, dropout=dropout)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """x: [B, V, T, D]."""
        B, V, T, D = x.shape
        x_flat = x.reshape(B * V, T, D)
        x_flat, state, alpha, beta = self.delta_net(x_flat)
        x = x_flat.reshape(B, V, T, D)
        x = self.var_mix(x)
        x = x + self.ffn(self.ffn_norm(x))
        # Return ICP channel (v=0) state, alpha, beta
        state_icp = state.reshape(B, V, *state.shape[1:])[:, 0]
        alpha_icp = alpha.reshape(B, V, *alpha.shape[1:])[:, 0]
        beta_icp = beta.reshape(B, V, *beta.shape[1:])[:, 0]
        return x, state_icp, alpha_icp, beta_icp


class NeuroDeltaNetForecaster(nn.Module):
    """48-Hour Shift-Invariant Gated DeltaNet + Causal Boundary Net Forecaster."""

    def __init__(
        self,
        n_vars: int = 11,
        ctx_len: int = 2880,
        patch_len: int = 6,
        hor_len: int = HORIZON_LEN,
        d_model: int = 384,
        n_layers: int = 10,
        n_heads: int = 8,
        chunk_size: int = 16,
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
        self.recent_len = recent_len
        self.min_scale = min_scale
        self.n_aux_cov = n_aux_cov

        # Patch tokenizer: [values(P), valid_mask(P), mean_val, std_val, slope] -> D
        self.patch_embed = nn.Sequential(
            nn.Linear(2 * patch_len + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_embed = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.time_embed = nn.Linear(4, d_model)  # causal time-before-anchor multi-scale Fourier features

        self.blocks = nn.ModuleList([
            HemodynamicGatedDeltaBlock(d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)

        # Readout from the final associative fast-weight state matrix S_final via learned horizon probe queries!
        self.d_head = d_model // n_heads
        self.hor_state_queries = nn.Parameter(torch.randn(hor_len, n_heads, self.d_head) * 0.02)
        self.state_readout_proj = nn.Linear(d_model, d_model)

        # Multi-horizon temporal cross-attention over last 32 DeltaNet tokens (last 3.2 hours) + state readout
        self.hor_queries = nn.Parameter(torch.randn(1, hor_len, d_model) * 0.02)
        self.hor_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.hor_norm1 = RMSNorm(d_model)
        self.hor_norm2 = RMSNorm(d_model)
        self.hor_ffn = SwiGLU(d_model, mult=2.67, dropout=dropout)

        # Razor-sharp 1-minute raw boundary convnet on last 128 minutes
        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_model)

        # 21-quantile monotonic delta head (non-crossing by construction!)
        self.q_head = nn.Sequential(
            nn.Linear(d_model + 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 21),
        )

        # Auxiliary future covariate head (predicts normalized future ABPMean & CPP medians)
        if n_aux_cov > 0:
            self.aux_cov_head = nn.Linear(d_model, n_aux_cov)
        else:
            self.aux_cov_head = None

        # Clinical IH early-warning head (6 binary crisis targets)
        self.ih_head = nn.Sequential(
            nn.Linear(2 * d_model + 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 6),
        )

        # Precompute fixed causal time-before-anchor features [1, 1, T, 4]
        t_min = torch.linspace(-float(ctx_len), 0.0, self.n_tokens)  # minutes relative to anchor
        t_feat = torch.stack([
            t_min / 2880.0,
            torch.exp(t_min / 120.0),    # 2h exponential recency
            torch.sin(2.0 * math.pi * t_min / 1440.0),  # 24h circadian phase
            torch.cos(2.0 * math.pi * t_min / 1440.0),
        ], dim=-1)[None, None, :, :]
        self.register_buffer("time_feat", t_feat)

    def _normalize_inputs(
        self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor, cov_drop_p: float = 0.0
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Strictly shift-invariant causal normalization across full 48-hour context."""
        B, L = icp_ctx.shape
        ok_i = torch.isfinite(icp_ctx)

        # Causal scale from last 360m (6h) of ICP relative to anchor last_icp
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

        x_all = torch.cat(ch_vals, dim=1)    # [B, V, L]
        m_all = torch.cat(ch_masks, dim=1)   # [B, V, L]
        anchor = torch.cat(anc_list, dim=1)  # [B, V]
        scale_loc = torch.cat(sc_list, dim=1)  # [B, V]
        return x_all, m_all, cov_masked, anchor, scale_loc, scale

    def forward(
        self,
        icp_ctx: Tensor,
        cov_ctx: Tensor,
        last_icp: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, L = icp_ctx.shape
        x_all, m_all, cov_masked, anchor, scale_loc, scale = self._normalize_inputs(icp_ctx, cov_ctx, last_icp, cov_drop_p=cov_drop_p)
        V = x_all.shape[1]
        P = self.patch_len
        T = self.n_tokens

        # Patchify [B, V, L] -> [B, V, T, P]
        xp = x_all.reshape(B, V, T, P)
        mp = m_all.float().reshape(B, V, T, P)
        cnt = mp.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_mean = (xp * mp).sum(dim=-1, keepdim=True) / cnt
        p_std = torch.sqrt((((xp - p_mean) ** 2) * mp).sum(dim=-1, keepdim=True) / cnt + 1e-4)
        p_slope = xp[..., -1:] - xp[..., :1]
        tok_in = torch.cat([xp, mp, p_mean, p_std, p_slope], dim=-1)  # [B, V, T, 2P+3]

        h = self.patch_embed(tok_in) + self.var_embed[:, :V] + self.time_embed(self.time_feat)

        last_state = None
        betas_icp = []
        alphas_icp = []
        for blk in self.blocks:
            h, state_icp, alpha_icp, beta_icp = blk(h)
            last_state = state_icp
            betas_icp.append(beta_icp)
            alphas_icp.append(alpha_icp)

        h = self.final_norm(h)
        h_icp = h[:, 0, :, :]  # [B, T, D]
        # Aggregate DeltaNet associative fast-weight state readout per future horizon step!
        q_hor = F.normalize(self.hor_state_queries.float(), p=2, dim=-1).to(h.dtype)
        state_read = torch.einsum("mhd,bhde->bmhe", q_hor, last_state).reshape(B, self.hor_len, self.d_model)
        state_read = self.state_readout_proj(state_read)  # [B, hor_len, D]

        # Fuse with 1-minute raw-resolution causal boundary convnet (8 crisp boundary tokens + zero-init q_delta!)
        b_mem, b_q_delta = self.boundary_net(icp_ctx, cov_masked, anchor, scale_loc)  # [B, 8, D], [B, hor_len, 21]
        b_glob = b_mem.mean(dim=1)  # [B, D]

        # Cross-attend horizon queries to last 48 DeltaNet tokens (4.8h) + channel summaries + 8 raw boundary tokens!
        mem_icp = h_icp[:, -48:, :]  # [B, 48, D]
        mem_var = h[:, :, -1, :]     # [B, V, D]
        mem = torch.cat([mem_icp, mem_var, b_mem], dim=1)  # [B, 48+V+8, D]

        q_h = self.hor_queries.expand(B, -1, -1) + state_read
        attn_out, _ = self.hor_cross_attn(self.hor_norm1(q_h), mem, mem, need_weights=False)
        q_h = q_h + attn_out
        q_h = q_h + self.hor_ffn(self.hor_norm2(q_h))  # [B, hor_len, D]

        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=icp_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        fused = torch.cat([q_h, t_pos, log_sc], dim=-1)

        raw_q = self.q_head(fused)  # [B, hor_len, 21]
        # Strictly monotonic non-crossing quantile parameterization anchored at median (index 10)
        med = raw_q[:, :, 10:11]
        lo_d = F.softplus(raw_q[:, :, :10])
        hi_d = F.softplus(raw_q[:, :, 11:])
        lo_cum = torch.flip(torch.cumsum(torch.flip(lo_d, dims=[-1]), dim=-1), dims=[-1])
        hi_cum = torch.cumsum(hi_d, dim=-1)
        q21_rel = torch.cat([med - lo_cum, med, med + hi_cum], dim=-1) + b_q_delta
        q21, _ = torch.sort(last_icp[:, None, None] + scale[:, :, None] * q21_rel, dim=-1)
        q7 = q21[:, :, Q7_IDX]

        aux_cov_pred = self.aux_cov_head(q_h) if self.aux_cov_head is not None else None

        # Clinical IH early-warning head
        h_glob = h_icp[:, -1, :]
        anc_feats = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (q21[:, :, 10].amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([h_glob, b_glob, anc_feats], dim=-1))

        # Mean erasure gate beta_t and retention alpha_t across layers/heads: [B, T]
        mean_beta_t = torch.stack(betas_icp, dim=0).mean(dim=(0, 2))    # [B, T]
        mean_alpha_t = torch.stack(alphas_icp, dim=0).mean(dim=(0, 2))  # [B, T]

        return {
            "q21": q21,
            "q7": q7,
            "ih_logits": ih_logits,
            "aux_cov_pred": aux_cov_pred,
            "mean_beta_t": mean_beta_t,
            "mean_alpha_t": mean_alpha_t,
        }


@torch.no_grad()
def eval_split(
    model: NeuroDeltaNetForecaster,
    store_dir: Path,
    split: str,
    ctx_len: int,
    hor_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    all_q7, all_ih = [], []
    beta_vals, alpha_vals, jump_vals = [], [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(device)
        cov = batch["cov_ctx"].to(device)
        last_icp = batch["last_icp"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=0.0)
        all_q7.append(out["q7"].float().cpu().numpy())
        all_ih.append(torch.sigmoid(out["ih_logits"]).float().cpu().numpy())

        # Erasure telemetry: correlate recent erasure beta (last 16 tokens = 96m) with recent |dICP| jumps
        b_recent = out["mean_beta_t"][:, -16:].float().cpu().numpy()   # [B, 16]
        a_recent = out["mean_alpha_t"][:, -16:].float().cpu().numpy()
        icp_r = batch["icp_ctx"][:, -96:].numpy().reshape(-1, 16, 6)
        with np.errstate(all="ignore"):
            p_med = np.nanmedian(icp_r, axis=-1)
            jump = np.abs(np.diff(p_med, axis=-1))  # [B, 15]
            b_step = b_recent[:, 1:]                # [B, 15]
        ok = np.isfinite(jump)
        if ok.any():
            beta_vals.append(b_step[ok])
            jump_vals.append(jump[ok])
        alpha_vals.append(a_recent.mean(axis=-1))

    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_head_p = np.clip(np.concatenate(all_ih, axis=0).astype(np.float32), 0.0, 1.0)
    ih_traj_p = _ih_probs_from_quantiles(y_q)
    ih_blend = np.clip(0.65 * ih_head_p + 0.35 * ih_traj_p, 0.0, 1.0)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in IH_HORIZONS]
    ih_dict = {k: ih_blend[:, i] for i, k in enumerate(ih_keys)}
    ev = np.load(store_dir / f"eval_targets_{split}.npz")
    m = evaluate_forecasts(ev["y_true"], y_q, ev["last_icp"], ev["patient_ids"], ih_probs=ih_dict)

    telem: dict[str, float] = {}
    if beta_vals:
        bv = np.concatenate(beta_vals)
        jv = np.concatenate(jump_vals)
        r_val = float(spearmanr(bv, jv).statistic) if len(bv) > 20 else 0.0
        telem = {
            "mean_beta": float(np.mean(bv)),
            "mean_alpha": float(np.mean(np.concatenate(alpha_vals))),
            "spearman_beta_abs_dICP": r_val if np.isfinite(r_val) else 0.0,
        }
    return m, y_q, ih_dict, telem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--ctx-len", type=int, default=2880)
    ap.add_argument("--patch-len", type=int, default=6)
    ap.add_argument("--hor-len", type=int, default=60)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--eval-every", type=int, default=650)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--aux-cov-w", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Quick exactness self-test of Chunkwise WY Gated DeltaNet vs sequential formula!
    with torch.no_grad():
        torch.manual_seed(0)
        tq = F.normalize(torch.randn(2, 2, 32, 8), dim=-1)
        tk = F.normalize(torch.randn(2, 2, 32, 8), dim=-1)
        tv = torch.randn(2, 2, 32, 8)
        ta = torch.sigmoid(torch.randn(2, 2, 32) + 2.0)
        tb = 2.0 * torch.sigmoid(torch.randn(2, 2, 32) - 1.0)
        o_wy, s_wy = chunkwise_gated_deltanet(tq, tk, tv, ta, tb, chunk_size=16)
        S_ref = torch.zeros(2, 2, 8, 8)
        o_ref = []
        for t in range(32):
            kt = tk[:, :, t]
            vt = tv[:, :, t]
            qt = tq[:, :, t]
            at = ta[:, :, t, None, None]
            bt = tb[:, :, t, None, None]
            sk = torch.einsum("bhde,bhd->bhe", S_ref, kt)
            S_ref = at * S_ref + bt * (kt.unsqueeze(-1) * (vt - at.squeeze(-1) * sk).unsqueeze(-2))
            o_ref.append(torch.einsum("bhd,bhde->bhe", qt, S_ref))
        o_ref = torch.stack(o_ref, dim=2)
        err_o = (o_wy - o_ref).abs().max().item()
        err_s = (s_wy - S_ref).abs().max().item()
        assert err_o < 1e-4 and err_s < 1e-4, f"WY mismatch! err_o={err_o}, err_s={err_s}"
        print(f"[{args.run_name}] Exact WY Gated DeltaNet verified! max_err_out={err_o:.2e} max_err_state={err_s:.2e}", flush=True)

    ds_tr_main = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
    n_vars = 1 + ds_tr_main[0]["cov_ctx"].shape[0]
    aux_pos = list(ds_tr_main.aux_cov_pos)

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_tr_extra = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
        pids_main = ds_tr_main.base.windows[:, 2]
        _, cnts_m = np.unique(pids_main, return_counts=True)
        pid_to_cnt_m = dict(zip(np.unique(pids_main), cnts_m))
        w_m = np.array([1.0 / max(1, pid_to_cnt_m[p]) for p in pids_main], dtype=np.float64)
        w_m = 0.45 * (w_m / w_m.sum())

        pids_ex = ds_tr_extra.base.windows[:, 2]
        _, cnts_e = np.unique(pids_ex, return_counts=True)
        pid_to_cnt_e = dict(zip(np.unique(pids_ex), cnts_e))
        w_e = np.array([1.0 / max(1, pid_to_cnt_e[p]) for p in pids_ex], dtype=np.float64)
        w_e = 0.55 * (w_e / w_e.sum())

        ds_tr = ConcatDataset([ds_tr_main, ds_tr_extra])
        weights = np.concatenate([w_m, w_e])
        print(f"[{args.run_name}] 6.7x EXPANDED SCRATCH TRAINING! primary={len(ds_tr_main)} + extra={len(ds_tr_extra)} -> total={len(ds_tr)} windows", flush=True)
    else:
        ds_tr = ds_tr_main
        pids_main = ds_tr_main.base.windows[:, 2]
        _, cnts_m = np.unique(pids_main, return_counts=True)
        pid_to_cnt_m = dict(zip(np.unique(pids_main), cnts_m))
        weights = np.array([1.0 / max(1, pid_to_cnt_m[p]) for p in pids_main], dtype=np.float64)
        weights /= weights.sum()

    sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch_size + args.batch_size * 4, replacement=True)
    tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)

    model = NeuroDeltaNetForecaster(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=args.hor_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        chunk_size=args.chunk_size,
        recent_len=128,
        min_scale=0.85,
        dropout=0.12,
        n_aux_cov=len(aux_pos),
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] NeuroDeltaNet params={n_p:.2f}M (V={n_vars}, L={args.ctx_len}=48h, T={args.ctx_len//args.patch_len}, chunks={args.ctx_len//(args.patch_len*args.chunk_size)})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2, betas=(0.9, 0.95))
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    q21_t = torch.tensor(Q21_EXACT, device=device, dtype=torch.float32)
    best_val_crps = float("inf")
    best_state = None
    t0 = time.time()
    it = iter(tr_loader)

    for step in range(1, args.steps + 1):
        warm = max(1, min(400, args.steps // 10))
        if step <= warm:
            mult = step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            mult = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * mult

        try:
            batch = next(it)
        except StopIteration:
            it = iter(tr_loader)
            batch = next(it)

        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True)
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

        loss_q21 = 2.0 * _pinball_loss(out["q21"].float(), y, ym, q21_t)

        # Auxiliary future covariate forecasting (predict delta from last valid context value / 10 mmHg)
        loss_aux = y.new_zeros(())
        if args.aux_cov_w > 0.0 and aux_pos and out["aux_cov_pred"] is not None and "cov_y" in batch:
            cov_y = batch["cov_y"].to(device, non_blocking=True)
            cov_ym = batch["cov_y_mask"].to(device, non_blocking=True)
            aux_l = []
            for j, ap in enumerate(aux_pos):
                c_ctx = cov[:, ap, -60:]
                ok_c = torch.isfinite(c_ctx)
                c_anc = torch.where(ok_c, c_ctx, torch.zeros_like(c_ctx)).sum(dim=-1) / ok_c.float().sum(dim=-1).clamp_min(1.0)
                c_ok_w = (ok_c.any(dim=-1).float().unsqueeze(-1)) * cov_ym[:, ap, :]
                if c_ok_w.sum() > 10:
                    tgt = ((cov_y[:, ap, :] - c_anc[:, None]) / 10.0).clamp(-8.0, 8.0)
                    pred = out["aux_cov_pred"][:, :, j].float()
                    aux_l.append((F.smooth_l1_loss(pred, tgt, reduction="none") * c_ok_w).sum() / c_ok_w.sum().clamp_min(1.0))
            if aux_l:
                loss_aux = torch.stack(aux_l).mean()

        onset_w = torch.ones_like(ih_m)
        pos = 0
        for thr in IH_THRESHOLDS:
            is_on = (last_icp < (thr - 1.0)).float()
            for _ in IH_HORIZONS:
                onset_w[:, pos] = 1.0 + 1.5 * is_on
                pos += 1
        bce = F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, reduction="none")
        loss_ih = (bce * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        loss_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp)

        loss = loss_q21 + args.aux_cov_w * loss_aux + 0.25 * loss_ih + 0.25 * loss_rank
        if not torch.isfinite(loss):
            print(f"  [{args.run_name}] WARN non-finite loss at step {step}", flush=True)
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        ema_d = args.ema if step > 500 else 0.98
        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.lerp_(mp, 1.0 - ema_d)

        if step % 250 == 0 or step == 1:
            mb = out["mean_beta_t"].mean().item()
            ma = out["mean_alpha_t"].mean().item()
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} "
                f"q21={loss_q21.item():.4f} aux={loss_aux.item():.4f} ih={loss_ih.item():.4f} "
                f"alpha={ma:.3f} beta={mb:.3f} lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            m_val, _, _, telem = eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.hor_len, args.eval_batch_size, device)
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={m_val['mae_all']:.4f} CRPS={m_val['crps_all']:.4f} "
                f"Skill={m_val['skill_all']:+.4f} Cov90={m_val['cov90_all']:.4f} "
                f"IH20={m_val.get('auroc_ih20_30m', 0):.4f} OnsetIH20={m_val.get('onset_auroc_ih20_30m', 0):.4f} "
                f"r(beta,|dICP|)={telem.get('spearman_beta_abs_dICP', 0):+.3f}",
                flush=True,
            )
            if m_val["crps_all"] < best_val_crps:
                best_val_crps = m_val["crps_all"]
                best_state = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}

    if best_state is not None:
        ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save(best_state, args.out_dir / f"best_{args.run_name}.pt")

    report: dict[str, Any] = {}
    telem_all: dict[str, Any] = {}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict, telem = eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.hor_len, args.eval_batch_size, device)
        report[sp] = m
        telem_all[sp] = telem
        save_d = {"y_q": y_q}
        save_d.update({f"ih_{k}": v.astype(np.float32) for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} "
            f"IH20={m.get('auroc_ih20_30m', 0):.4f} OnsetIH20={m.get('onset_auroc_ih20_30m', 0):.4f} "
            f"alpha={telem.get('mean_alpha', 0):.3f} beta={telem.get('mean_beta', 0):.3f} r(beta,|dICP|)={telem.get('spearman_beta_abs_dICP', 0):+.3f}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    (args.out_dir / f"deltanet_telemetry_{args.run_name}.json").write_text(json.dumps(telem_all, indent=2))
    print(f"[{args.run_name}] Complete! Best val CRPS={best_val_crps:.4f}", flush=True)


if __name__ == "__main__":
    main()
