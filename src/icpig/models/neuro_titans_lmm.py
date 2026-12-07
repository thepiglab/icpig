"""NeuroTitans-LMM-MCL: 48-Hour Surprise-Gated Nonlinear Deep Neural Long-Term Memory (Titans) + K=16 Analytical Laplace-Mixture CRPS.

Completes our controlled 3-way 48-hour (L=2880) linear-time memory showdown on 793,846 Neuro-ICU windows
(identical L=2880, patch_len=6, T=480, chunk_size=16, d_model=512, K=16 analytical Laplace-Mixture CRPS!):
  1. NeuroMamba2-SSD-MCL  (ICML 2024): linear scalar decay state S_t = exp(dt*A) S_{t-1} + dt*X B^T
  2. NeuroDeltaNet-v2-MCL (ICLR 2025): linear matrix state with Householder erasure S_t = a(I - b k k^T) S + b k v^T
  3. NeuroTitans-LMM-MCL  (Titans 2025): NONLINEAR 2-layer MLP fast-weight neural memory M_t(k) = W_2(t) SiLU(W_1(t) k)
       updated online per patient across 48 hours via surprise-gated momentum gradient descent:
         g_c = grad_M (1/2 ||M(K_c) - V_c||_F^2)          [exact analytical backprop through 2-layer MLP — 100% vectorized!]
         U_c = eta_c * U_{c-1} - theta_c * norm(g_c)      [surprise momentum accumulator]
         M_c = (1 - alpha_c) * M_{c-1} + U_c              [adaptive forgetting + surprise memorization]

Bonus Clinical Discovery Metric:
  Measures the correlation between Titans' unsupervised chunk-level Surprise Norm ||g_c|| and:
    (a) realized local |dICP| (artifact / transition sensitivity), and
    (b) impending future New-Onset Intracranial Hypertension (does elevated memory surprise precede ICP>=20?!)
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
from .neurojepa import RMSNorm, SwiGLU
from .neurojepa_ttt_mcl import (
    annealed_wta_loss,
    exact_laplace_mixture_crps,
    laplace_mixture_quantiles,
)
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


class TitansLMMTemporalLayer(nn.Module):
    """Chunkwise Nonlinear 2-Layer MLP Neural Long-Term Memory with Surprise Momentum (Titans MAC/MAG hybrid).

    Processes [B*V, T, D] across C = T // chunk_size chunks (C=30 for 48h L=2880).
    Each head h in 0..H-1 maintains its own per-sequence nonlinear 2-layer MLP memory:
        M(k) = W2 @ SiLU(W1 @ k),   W1 in R^{Dm x Dh}, W2 in R^{Dh x Dm}
    plus momentum buffers (U1, U2) updated via exact analytical surprise gradients on each chunk!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_mem: int = 32,
        chunk_size: int = 16,
        dropout: float = 0.12,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_mem = d_mem
        self.chunk_size = chunk_size

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        # Surprise-gated per-chunk hyperparameters: alpha (forget), eta (momentum), theta (step size)
        self.gate_proj = nn.Linear(d_model, 3 * n_heads, bias=True)
        with torch.no_grad():
            # Initial alpha ~ 0.08 (long memory), eta ~ 0.65 (smooth momentum), theta ~ 0.08 (stable updates)
            self.gate_proj.bias[:n_heads].fill_(-2.4)
            self.gate_proj.bias[n_heads : 2 * n_heads].fill_(0.6)
            self.gate_proj.bias[2 * n_heads :].fill_(-2.4)

        # Short-term local causal depthwise conv (Titans pairs short-term local context with LMM!)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, groups=d_model, padding=4)

        # Meta-learned initial 2-layer MLP memory weights per head (shared init, adapted per patient at test time!)
        self.W1_init = nn.Parameter(torch.randn(1, n_heads, d_mem, self.d_head) * (1.0 / math.sqrt(self.d_head)))
        self.W2_init = nn.Parameter(torch.randn(1, n_heads, self.d_head, d_mem) * (1.0 / math.sqrt(d_mem)))

        self.mem_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """x: [BV, T, D] -> (out [BV, T, D], W1_final, W2_final, chunk_surprise [BV, C])."""
        BV, T, D = x.shape
        H, Dh, Dm, L = self.n_heads, self.d_head, self.d_mem, self.chunk_size
        C = T // L

        # Short-term causal local branch
        x_loc = F.silu(self.local_conv(x.transpose(1, 2))[..., :T].transpose(1, 2))

        qkv = self.qkv_proj(x).view(BV, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = F.normalize(q.float(), dim=-1).view(BV, C, L, H, Dh)
        k = F.normalize(k.float(), dim=-1).view(BV, C, L, H, Dh)
        v = v.float().view(BV, C, L, H, Dh)

        # Chunk-level adaptive forget/momentum/surprise gates
        x_c = x.view(BV, C, L, D).mean(dim=2)  # [BV, C, D]
        g_raw = self.gate_proj(x_c).float().view(BV, C, 3, H)
        alpha = torch.sigmoid(g_raw[:, :, 0, :]).clamp(0.01, 0.50)  # [BV, C, H]
        eta = torch.sigmoid(g_raw[:, :, 1, :]).clamp(0.05, 0.90)    # [BV, C, H]
        theta = (torch.sigmoid(g_raw[:, :, 2, :]) * 0.25)           # [BV, C, H]

        # Initialize per-sequence nonlinear 2-layer MLP memory & momentum buffers
        W1 = self.W1_init.float().expand(BV, -1, -1, -1).clone()  # [BV, H, Dm, Dh]
        W2 = self.W2_init.float().expand(BV, -1, -1, -1).clone()  # [BV, H, Dh, Dm]
        U1 = torch.zeros_like(W1)
        U2 = torch.zeros_like(W2)

        y_chunks = []
        surp_list = []
        inv_L = 1.0 / float(L)

        for c in range(C):
            qc = q[:, c]  # [BV, L, H, Dh]
            kc = k[:, c]  # [BV, L, H, Dh]
            vc = v[:, c]  # [BV, L, H, Dh]

            # 1. Retrieve from current nonlinear memory M_{c-1}(q_c)
            z1_q = torch.einsum("bhmd,blhd->blhm", W1, qc)
            a1_q = F.silu(z1_q)
            y_c = torch.einsum("bhdm,blhm->blhd", W2, a1_q)
            y_chunks.append(y_c)

            # 2. Compute exact analytical gradient of associative surprise loss 0.5/L ||M(k_c) - v_c||^2 w.r.t. (W1, W2)!
            z1 = torch.einsum("bhmd,blhd->blhm", W1, kc)
            sig1 = torch.sigmoid(z1)
            a1 = z1 * sig1
            pred_v = torch.einsum("bhdm,blhm->blhd", W2, a1)
            err = (pred_v - vc) * inv_L  # [BV, L, H, Dh]

            # Analytical backprop through W2 and SiLU(W1 k)
            gW2 = torch.einsum("blhd,blhm->bhdm", err, a1)
            d_a1 = torch.einsum("bhdm,blhd->blhm", W2, err)
            silu_prime = sig1 * (1.0 + z1 * (1.0 - sig1))
            d_z1 = d_a1 * silu_prime
            gW1 = torch.einsum("blhm,blhd->bhmd", d_z1, kc)

            # Surprise magnitude (before norm clipping!) for clinical interpretability!
            g_norm1 = gW1.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
            g_norm2 = gW2.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
            surp_c = (g_norm1 + g_norm2).squeeze(-1).squeeze(-1).mean(dim=-1)  # [BV]
            surp_list.append(surp_c)

            # Stabilize gradient norm for rock-solid BF16/FP32 long-horizon training
            gW1_s = gW1 / (g_norm1 + 1.0)
            gW2_s = gW2 / (g_norm2 + 1.0)

            a_c = alpha[:, c, :, None, None]
            e_c = eta[:, c, :, None, None]
            t_c = theta[:, c, :, None, None]

            U1 = e_c * U1 - t_c * gW1_s
            U2 = e_c * U2 - t_c * gW2_s
            W1 = (1.0 - a_c) * W1 + U1
            W2 = (1.0 - a_c) * W2 + U2

        y_mem = torch.cat(y_chunks, dim=1).reshape(BV, T, D).to(x.dtype)
        # Titans MAG gating: combine nonlinear long-term memory retrieval with short-term local conv!
        gate = torch.sigmoid(self.mem_gate(x))
        y_fused = gate * y_mem + (1.0 - gate) * x_loc
        out = self.out_proj(self.out_norm(y_fused))
        surp = torch.stack(surp_list, dim=1)  # [BV, C]
        return out, W1, W2, surp


class HemodynamicTitansBlock(nn.Module):
    """Titans Nonlinear LMM Temporal Block + Cross-Variate Hemodynamic Mixing + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int = 8, d_mem: int = 32, chunk_size: int = 16, dropout: float = 0.12):
        super().__init__()
        self.norm_t = RMSNorm(d_model)
        self.titans = TitansLMMTemporalLayer(d_model, n_heads=n_heads, d_mem=d_mem, chunk_size=chunk_size, dropout=dropout)
        self.drop = nn.Dropout(dropout)

        self.norm_v = RMSNorm(d_model)
        self.var_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mult=2.67, dropout=dropout)

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        B, V, T, D = h.shape
        x = self.norm_t(h).reshape(B * V, T, D)
        y, W1, W2, surp = self.titans(x)
        h = h + self.drop(y.view(B, V, T, D))

        W1_icp = W1.view(B, V, self.titans.n_heads, self.titans.d_mem, self.titans.d_head)[:, 0]
        W2_icp = W2.view(B, V, self.titans.n_heads, self.titans.d_head, self.titans.d_mem)[:, 0]
        surp_icp = surp.view(B, V, -1)[:, 0, :]  # [B, C]

        hv = self.norm_v(h).permute(0, 2, 1, 3).reshape(B * T, V, D)
        va, _ = self.var_attn(hv, hv, hv, need_weights=False)
        h = h + self.drop(va.view(B, T, V, D).permute(0, 2, 1, 3))

        h = h + self.drop(self.ffn(self.norm_f(h)))
        return h, W1_icp, W2_icp, surp_icp


class NeuroTitansLMMMCLForecaster(nn.Module):
    """48-Hour Shift-Invariant Titans Nonlinear Neural Long-Term Memory + K=16 Analytical Laplace-Mixture Forecaster."""

    def __init__(
        self,
        n_vars: int = 11,
        ctx_len: int = 2880,
        patch_len: int = 6,
        hor_len: int = HORIZON_LEN,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        d_mem: int = 32,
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
        self.chunk_size = chunk_size
        self.n_chunks = self.n_tokens // chunk_size
        self.hor_len = hor_len
        self.d_model = d_model
        self.n_hypotheses = n_hypotheses
        self.min_scale = min_scale
        self.d_head = d_model // n_heads

        self.patch_embed = nn.Sequential(
            nn.Linear(2 * patch_len + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_embed = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.time_embed = nn.Linear(4, d_model)

        self.blocks = nn.ModuleList([
            HemodynamicTitansBlock(d_model, n_heads=n_heads, d_mem=d_mem, chunk_size=chunk_size, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)

        # Probe the patient's adapted nonlinear 2-layer MLP memory M_final(q_k) for K=16 hypothesis prototypes!
        self.hyp_mem_queries = nn.Parameter(torch.randn(n_hypotheses, n_heads, self.d_head) * 0.02)
        self.hyp_mem_proj = nn.Linear(d_model, d_model)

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
            nn.Linear(2 * d_model + 5, d_model),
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

        surp_list = []
        W1_last, W2_last = None, None
        for blk in self.blocks:
            h, W1_icp, W2_icp, sp_c = blk(h)
            surp_list.append(sp_c)
            W1_last, W2_last = W1_icp, W2_icp
        h = self.final_norm(h)
        surp_mean = torch.stack(surp_list, dim=0).mean(dim=0)  # [B, C]

        # Probe final adapted nonlinear MLP memory M_final(q_k) for K=16 prototypes!
        qm = F.normalize(self.hyp_mem_queries.float(), dim=-1)  # [K, H, Dh]
        z1 = torch.einsum("bhmd,khd->bkhm", W1_last.float(), qm)
        mem_read = torch.einsum("bhdm,bkhm->bkhd", W2_last.float(), F.silu(z1)).reshape(B, self.n_hypotheses, self.d_model).to(h.dtype)
        mem_read = self.hyp_mem_proj(mem_read)

        bnd_tok, _ = self.boundary_net(icp_ctx, cov_masked, anchor_all, scale_all)
        bnd_glob = bnd_tok.mean(dim=1)

        mem = torch.cat([h[:, 0, -24:, :], h[:, 1:, -1, :], bnd_tok], dim=1)
        q = self.hyp_queries.expand(B, -1, -1) + mem_read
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
        rec_surp = surp_mean[:, -1].float()  # most recent 96-min chunk memory surprise!
        anc_f = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (mu.mean(dim=1).amax(dim=1) - last_icp) / 5.0,
            torch.log1p(rec_surp.clamp_min(0.0)),
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([h_glob, bnd_glob.float(), anc_f], dim=-1))

        out: dict[str, Tensor] = {
            "mu": mu,
            "b": b,
            "pi": pi,
            "pi_logits": pi_logits,
            "ih_logits": ih_logits,
            "surprise": surp_mean,
            "cov_kept": masks[:, 1:, :].any(dim=-1),
        }
        if self.aux_cov_head is not None and self.n_aux_cov > 0:
            out["aux_cov_pred"] = self.aux_cov_head(h_glob).view(B, self.n_aux_cov, self.hor_len)
        return out


@torch.no_grad()
def _eval_split(
    model: NeuroTitansLMMMCLForecaster,
    store_dir: Path,
    split: str,
    ctx_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=HORIZON_LEN, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    all_q7, all_ih, all_p10, all_ent, all_orac, all_rec_surp = [], [], [], [], [], []
    all_sp_vals, all_dicp_vals = [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(device)
        cov = batch["cov_ctx"].to(device)
        last_icp = batch["last_icp"].to(device)
        y_gt = batch["y"].to(device)
        y_m = batch["y_mask"].to(device) > 0.5
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=0.0)
        mu, b, pi = out["mu"].float(), out["b"].float(), out["pi"].float()
        all_q7.append(laplace_mixture_quantiles(mu, b, pi, list(QUANTILES)).cpu().numpy())

        p_head = torch.sigmoid(out["ih_logits"].float())
        surv15 = laplace_mixture_survival(mu, b, pi, 15.0)
        surv20 = laplace_mixture_survival(mu, b, pi, 20.0)
        p_traj = torch.stack([
            surv15[:, :15].topk(3, dim=1).values.mean(dim=1),
            surv15[:, :30].topk(5, dim=1).values.mean(dim=1),
            surv15.topk(5, dim=1).values.mean(dim=1),
            surv20[:, :15].topk(3, dim=1).values.mean(dim=1),
            surv20[:, :30].topk(5, dim=1).values.mean(dim=1),
            surv20.topk(5, dim=1).values.mean(dim=1),
        ], dim=-1)
        all_ih.append((0.60 * p_head + 0.40 * p_traj).cpu().numpy())

        mu_roll = mu.unfold(2, 10, 1).amin(dim=-1)
        all_p10.append((pi * (mu_roll.amax(dim=-1) >= 20.0).float()).sum(dim=-1).cpu().numpy())
        all_ent.append((-(pi * torch.log(pi.clamp_min(1e-8))).sum(dim=-1)).cpu().numpy())
        err_k = ((mu - y_gt.unsqueeze(1)).abs() * y_m.unsqueeze(1).float()).sum(dim=-1) / y_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        all_orac.append(err_k.amin(dim=-1).cpu().numpy())

        sp_c = out["surprise"].float()  # [B, C]
        all_rec_surp.append(sp_c[:, -1].cpu().numpy())
        icp_c = icp.view(icp.shape[0], model.n_chunks, model.chunk_size * model.patch_len)
        ok_c = torch.isfinite(icp_c).float().mean(dim=-1) > 0.7
        dicp_c = torch.nan_to_num(icp_c, nan=0.0).std(dim=-1)
        if ok_c.any():
            all_sp_vals.append(sp_c[ok_c].cpu().numpy()[::4])
            all_dicp_vals.append(dicp_c[ok_c].cpu().numpy()[::4])

    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_arr = np.clip(np.concatenate(all_ih, axis=0).astype(np.float32), 0.0, 1.0)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in IH_HORIZONS]
    ih_dict = {k: ih_arr[:, i] for i, k in enumerate(ih_keys)}
    ev = np.load(store_dir / f"eval_targets_{split}.npz")
    m = evaluate_forecasts(ev["y_true"], y_q, ev["last_icp"], ev["patient_ids"], ih_probs=ih_dict)

    yt = ev["y_true"]
    p10_p = np.concatenate(all_p10, axis=0)
    rec_sp = np.concatenate(all_rec_surp, axis=0)
    yt_f = np.nan_to_num(yt, nan=-999.0)
    roll10 = np.lib.stride_tricks.sliding_window_view(yt_f, 10, axis=1).min(axis=-1)
    y_plat10 = (roll10.max(axis=1) >= 20.0).astype(np.int32)
    y_ih20_60 = (np.nanmax(np.where(np.isfinite(yt), yt, -999.0), axis=1) >= 20.0).astype(np.int32)
    on20 = ev["last_icp"] < 19.0

    r_sp = float("nan")
    if all_sp_vals:
        sa, da = np.concatenate(all_sp_vals), np.concatenate(all_dicp_vals)
        if len(sa) > 50 and np.std(sa) > 1e-6 and np.std(da) > 1e-6:
            r_sp = float(spearmanr(sa, da).statistic)

    m["titans_lmm"] = {
        "effective_modes": round(float(math.exp(float(np.mean(np.concatenate(all_ent))))), 2),
        "oracle_top16_mae": round(float(np.mean(np.concatenate(all_orac))), 4),
        "spearman_surprise_vs_chunk_std": round(r_sp, 4) if math.isfinite(r_sp) else None,
        "unsupervised_surprise_onset_ih20_auroc": round(float(roc_auc_score(y_ih20_60[on20], rec_sp[on20])), 4) if 3 <= y_ih20_60[on20].sum() <= on20.sum() - 3 else None,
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
    ap.add_argument("--patch-len", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-mem", type=int, default=32)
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
    ap.add_argument("--aux-cov-w", type=float, default=0.12)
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
    aux_pos = list(ds_tr.aux_cov_pos)

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=HORIZON_LEN, return_cov_future=True)
        all_ds = ConcatDataset([ds_tr, ds_ex])
        w1 = ds_tr.base.patient_sample_weights(0.5)
        w2 = ds_ex.base.patient_sample_weights(0.5)
        pf = float(args.primary_frac)
        w_all = np.concatenate([pf * w1 / max(w1.sum(), 1e-8), (1.0 - pf) * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded NeuroTitans-LMM-MCL ({pf:.2f}/{1-pf:.2f}): {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = ds_tr.base.patient_sample_weights(0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroTitansLMMMCLForecaster(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=HORIZON_LEN,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_mem=args.d_mem,
        chunk_size=args.chunk_size,
        n_hypotheses=args.n_hypotheses,
        n_aux_cov=len(aux_pos),
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] NeuroTitans-LMM-MCL params={n_p:.2f}M (L={args.ctx_len}, T={model.n_tokens}, d_mem={args.d_mem}, K={args.n_hypotheses})", flush=True)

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

        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        ih_bce = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        ih_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp)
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

        if step % 250 == 0:
            ent_b = float(-(pi.detach() * torch.log(pi.detach().clamp_min(1e-8))).sum(dim=-1).mean())
            sp_m = float(out["surprise"].detach().mean())
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={float(loss):.4f} crps={float(crps_loss):.4f} "
                f"wta={float(wta_loss):.4f} effK={math.exp(ent_b):.1f} surp={sp_m:.3f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = _eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.eval_batch_size, device)
            tm = vm["titans_lmm"]
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} effK={tm['effective_modes']} "
                f"Or16={tm['oracle_top16_mae']} r(surp,std)={tm['spearman_surprise_vs_chunk_std']} "
                f"unsupSurpAUC={tm['unsupervised_surprise_onset_ih20_auroc']}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                torch.save({"state_dict": ema_model.state_dict(), "step": step, "val": vm}, best_path)

    if best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        ema_model.load_state_dict(ck["state_dict"])

    report: dict[str, Any] = {"tag": args.run_name, "arch": "neuro_titans_lmm_mcl", "params": int(n_p * 1e6), "ctx_len": args.ctx_len}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = _eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.eval_batch_size, device)
        report[sp] = m
        save_d = {"y_q": y_q}
        save_d.update({f"ih_{k}": v for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        tm = m["titans_lmm"]
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} Skill={m['skill_all']:+.4f} "
            f"Cov90={m['cov90_all']:.4f} effK={tm['effective_modes']} Or16={tm['oracle_top16_mae']} "
            f"OnsetPlat10m={tm['onset_plateau10m_ih20_auroc']} r(surp,std)={tm['spearman_surprise_vs_chunk_std']} "
            f"unsupSurpAUC={tm['unsupervised_surprise_onset_ih20_auroc']}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


if __name__ == "__main__":
    main()
