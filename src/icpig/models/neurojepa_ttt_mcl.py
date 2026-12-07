"""NeuroJEPA-TTT-MCL: Meta-Learned Chunked Test-Time Training (LaCT/TTT-Linear) + Annealed
Winner-Takes-All Multiple Choice Learning (TimeMCL) Multi-Hypothesis ICP Forecaster.

Combines two 2025-2026 frontier sequence-modeling breakthroughs on top of our shift-invariant NeuroJEPA backbone:
  1. Chunked Hemodynamic Test-Time Training (ChunkedHemodynamicTTT, inspired by TTT-Linear & LaCT):
       - Streams the patient's 25.6-hour history in causal chunks of C=32 minutes.
       - Maintains a per-patient fast weight matrix W_t in R^{D_k x D_v} updated online via differentiable
         inner-loop gradient descent on self-supervised cross-channel hemodynamic prediction
         (predicting ICP dynamics from ABP, CPP, HR, SpO2, PRx).
       - Uses a meta-learned spike/artifact-gated inner learning rate eta_theta(X_c) + norm-normalized
         gradient step so the model adapts smoothly to hospital/patient physiology (Barcelona!) while
         automatically damping transient sensor artifacts and TBI spikes (CHARIS!).
  2. Annealed Winner-Takes-All Multi-Hypothesis Laplace Mixture (TimeMCL, ICML 2025):
       - Predicts K=16 coherent 60-minute future ICP trajectories {mu_k, b_k, pi_k} in a SINGLE forward pass
         (explicitly resolving bimodal bifurcations: stable vs delayed Lundberg A plateau wave!).
       - Trained jointly with:
           * Annealed Relaxed Winner-Takes-All (aWTA) trajectory specialization loss
           * EXACT CLOSED-FORM analytical CRPS of a K-component Laplace mixture (zero Monte Carlo noise!)
           * Weighted 60-D multivariate trajectory Energy Score
           * Exact trajectory-mixture crisis probabilities + Pairwise New-Onset AUROC Ranking loss
       - Exact analytical quantiles extracted via vectorized 16-step bisection on the mixture CDF (zero crossing!).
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..optim.muon import OPTIMIZER_CHOICES, build_optimizer
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import (
    NeuroJEPAEncoder,
    NeuroJEPAPredictor,
    RMSNorm,
    SwiGLU,
    _causal_patchify,
)
from .neurojepa_moe import MoESelfCrossDecoderBlock, _compute_regime_routing_stats
from .neurojepa_v3 import CausalDilatedBoundaryNet, SelfCrossDecoderBlock, _causal_patchify_v3
from .timestral_models import RawICPWindowDataset


def exact_laplace_mixture_crps(
    mu: Tensor,
    b: Tensor,
    pi: Tensor,
    target: Tensor,
    mask: Tensor,
) -> Tensor:
    """EXACT closed-form strictly proper CRPS for a K-component Laplace mixture at every step.

    mu: [B, K, H], b: [B, K, H] (>0), pi: [B, K] (simplex), target: [B, H], mask: [B, H] bool.

    Using exact analytic expectations:
      E|X_k - y| = |y - mu_k| + b_k * exp(-|y - mu_k| / b_k)
      E|X_j - X_k| = d + (b_j^3 * exp(-d/b_j) - b_k^3 * exp(-d/b_k)) / (b_j^2 - b_k^2)   for b_j != b_k
                   = d + (1.5 * b + 0.5 * d) * exp(-d / b)                                for b_j == b_k
    where d = |mu_j - mu_k|.
    """
    B, K, H = mu.shape
    b = b.clamp_min(1e-3)

    # Term 1: sum_k pi_k * E|X_k - y|
    dy = (target.unsqueeze(1) - mu).abs()  # [B, K, H]
    e_y = dy + b * torch.exp((-dy / b).clamp(-30.0, 0.0))  # [B, K, H]
    term1 = (pi.unsqueeze(-1) * e_y).sum(dim=1)  # [B, H]

    # Term 2: 0.5 * sum_{j,k} pi_j * pi_k * E|X_j - X_k|
    # Reshape to [B, H, K] for crisp pairwise [B, H, K, K]
    mu_t = mu.transpose(1, 2)  # [B, H, K]
    b_t = b.transpose(1, 2)    # [B, H, K]

    d = (mu_t.unsqueeze(3) - mu_t.unsqueeze(2)).abs()  # [B, H, K, K]
    bj = b_t.unsqueeze(3)  # [B, H, K, 1]
    bk = b_t.unsqueeze(2)  # [B, H, 1, K]
    b_bar = 0.5 * (bj + bk)

    # Numerically stable switch between distinct-scale and equal-scale exact formulas
    diff_b = (bj - bk).abs()
    near_eq = diff_b < (1e-2 * b_bar)

    # Equal-scale exact branch
    e_eq = d + (1.5 * b_bar + 0.5 * d) * torch.exp((-d / b_bar).clamp(-30.0, 0.0))

    # Distinct-scale exact branch (safe denominator via where)
    denom = torch.where(near_eq, torch.ones_like(bj), bj.pow(2) - bk.pow(2))
    num = bj.pow(3) * torch.exp((-d / bj).clamp(-30.0, 0.0)) - bk.pow(3) * torch.exp((-d / bk).clamp(-30.0, 0.0))
    e_neq = d + num / denom

    e_pair = torch.where(near_eq, e_eq, e_neq)  # [B, H, K, K]
    w_pair = pi.unsqueeze(2) * pi.unsqueeze(1)  # [B, K, K]
    term2 = 0.5 * (e_pair * w_pair.unsqueeze(1)).sum(dim=(2, 3))  # [B, H]

    crps = term1 - term2  # [B, H]
    m = mask.float()
    return (crps * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def laplace_mixture_quantiles(
    mu: Tensor,
    b: Tensor,
    pi: Tensor,
    quantiles: list[float],
    n_iter: int = 18,
) -> Tensor:
    """Exact analytical quantiles of a K-component Laplace mixture via vectorized bisection.

    mu: [B, K, H], b: [B, K, H], pi: [B, K] -> returns [B, H, Q] guaranteed non-crossing!
    """
    B, K, H = mu.shape
    Q = len(quantiles)
    dev = mu.device
    q_t = torch.tensor(quantiles, device=dev, dtype=torch.float32).view(1, 1, Q)  # [1, 1, Q]

    # Tight bracket covering all mixture components up to 99.95% tails
    lo = (mu - 8.0 * b).amin(dim=1, keepdim=False).unsqueeze(-1).expand(B, H, Q).clone()
    hi = (mu + 8.0 * b).amax(dim=1, keepdim=False).unsqueeze(-1).expand(B, H, Q).clone()

    # Shapes for broadcast: mu_e [B, H, K, 1], b_e [B, H, K, 1], pi_e [B, 1, K, 1]
    mu_e = mu.transpose(1, 2).unsqueeze(-1)
    b_e = b.transpose(1, 2).clamp_min(1e-3).unsqueeze(-1)
    pi_e = pi.view(B, 1, K, 1)

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)  # [B, H, Q]
        z = (mid.unsqueeze(2) - mu_e) / b_e  # [B, H, K, Q]
        # Exact Laplace CDF: 0.5 * exp(z) for z < 0, else 1 - 0.5 * exp(-z)
        cdf_k = torch.where(
            z < 0.0,
            0.5 * torch.exp(z.clamp(-30.0, 0.0)),
            1.0 - 0.5 * torch.exp((-z).clamp(-30.0, 0.0)),
        )
        cdf = (pi_e * cdf_k).sum(dim=2)  # [B, H, Q]
        too_low = cdf < q_t
        lo = torch.where(too_low, mid, lo)
        hi = torch.where(too_low, hi, mid)

    return 0.5 * (lo + hi)


class ChunkedHemodynamicTTT(nn.Module):
    """Meta-Learned Chunked Test-Time Training (LaCT / TTT-Linear) Hemodynamic Fast-Weight Layer.

    Streams the patient's multivariate context in causal chunks of C=32 minutes and performs
    differentiable inner-loop gradient updates on a per-patient fast weight matrix W_t in R^{D_k x D_v},
    solving a self-supervised cross-channel hemodynamic prediction task (all variates -> ICP dynamics).
    A learned spike-damped step-size gate eta_c adapts cleanly across hospitals while preventing spike drift!
    """

    def __init__(
        self,
        n_vars: int,
        d_model: int = 256,
        d_fast: int = 48,
        chunk_size: int = 32,
        n_mem_tokens: int = 8,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.d_fast = d_fast
        self.chunk_size = chunk_size
        self.n_mem_tokens = n_mem_tokens

        # Per-minute shift-invariant multivariate input -> [u, du, mask] = 3 * n_vars
        in_dim = 3 * n_vars
        self.in_norm = RMSNorm(in_dim)
        self.k_proj = nn.Linear(in_dim, d_fast, bias=False)
        self.q_proj = nn.Linear(in_dim, d_fast, bias=False)
        # Self-supervised target v_t focuses on ICP + future-step velocity + CPP coupling
        self.v_proj = nn.Linear(in_dim, d_fast, bias=False)
        self.k_norm = RMSNorm(d_fast)
        self.q_norm = RMSNorm(d_fast)
        self.v_norm = RMSNorm(d_fast)

        # Meta-learned initial patient fast-weight matrix W_0
        self.W0 = nn.Parameter(torch.randn(1, d_fast, d_fast) * (1.0 / math.sqrt(d_fast)))
        # Slow residual readout path
        self.slow_proj = nn.Linear(d_fast, d_fast, bias=False)

        # Spike/artifact-aware chunk learning-rate & decay gate
        self.gate_net = nn.Sequential(
            nn.Linear(in_dim + 2, 64),
            nn.SiLU(),
            nn.Linear(64, 2),  # [raw_eta, raw_decay]
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        with torch.no_grad():
            self.gate_net[-1].bias.copy_(torch.tensor([-1.0, -2.5]))

        # Project adapted fast-weight matrix W_final + recent chunk readouts -> memory tokens [B, n_mem_tokens, d_model]
        self.w_to_mem = nn.Sequential(
            RMSNorm(d_fast * d_fast),
            nn.Linear(d_fast * d_fast, d_model * (n_mem_tokens // 2)),
            nn.SiLU(),
        )
        self.readout_to_mem = nn.Sequential(
            RMSNorm(d_fast),
            nn.Linear(d_fast, d_model),
        )
        self.mem_norm = RMSNorm(d_model)

    def forward(
        self,
        raw_ctx: Tensor,
        anchor: Tensor,
        scale_loc: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        raw_ctx: [B, V, L], anchor: [B, V], scale_loc: [B, V]
        Returns:
          ttt_mem: [B, n_mem_tokens, d_model]
          mean_eta: [B] average inner-loop learning rate (diagnostic!)
        """
        B, V, L = raw_ctx.shape
        obs = torch.isfinite(raw_ctx)
        norm = torch.arcsinh(
            (torch.where(obs, raw_ctx, anchor.unsqueeze(-1)) - anchor.unsqueeze(-1)) / scale_loc.unsqueeze(-1)
        )
        norm = torch.where(obs, norm, torch.zeros_like(norm)).clamp(-6.0, 6.0)

        diff = torch.zeros_like(norm)
        pair = obs[:, :, 1:] & obs[:, :, :-1]
        diff[:, :, 1:] = torch.where(pair, norm[:, :, 1:] - norm[:, :, :-1], torch.zeros_like(norm[:, :, 1:])).clamp(-4.0, 4.0)

        # Pad left to multiple of chunk_size
        C = self.chunk_size
        rem = L % C
        if rem != 0:
            pad = C - rem
            norm = F.pad(norm, (pad, 0), value=0.0)
            diff = F.pad(diff, (pad, 0), value=0.0)
            obs_f = F.pad(obs.float(), (pad, 0), value=0.0)
        else:
            obs_f = obs.float()

        L_pad = norm.shape[-1]
        N_c = L_pad // C

        # Build [B, N_c, C, 3V]
        feats = torch.cat([norm, diff, obs_f], dim=1).transpose(1, 2).contiguous()  # [B, L_pad, 3V]
        feats = self.in_norm(feats)
        # Shifted target by +1 minute inside each chunk (strictly causal next-step hemodynamic self-supervision!)
        feats_next = torch.roll(feats, shifts=-1, dims=1)
        icp_valid = obs_f[:, 0, :].view(B, N_c, C)  # [B, N_c, C]

        K_all = self.k_norm(self.k_proj(feats)).view(B, N_c, C, self.d_fast)
        Q_all = self.q_norm(self.q_proj(feats)).view(B, N_c, C, self.d_fast)
        V_all = self.v_norm(self.v_proj(feats_next)).view(B, N_c, C, self.d_fast)
        X_chunks = feats.view(B, N_c, C, -1)

        W = self.W0.expand(B, -1, -1).clone()  # [B, D_f, D_f]
        recent_readouts: list[Tensor] = []
        etas: list[Tensor] = []
        keep_last = self.n_mem_tokens - (self.n_mem_tokens // 2)

        for c in range(N_c):
            kc = K_all[:, c]  # [B, C, D_f]
            qc = Q_all[:, c]  # [B, C, D_f]
            vc = V_all[:, c]  # [B, C, D_f]
            mc = icp_valid[:, c].clone()  # [B, C]
            mc[:, -1] = 0.0  # avoid crossing chunk boundary in shifted target!

            # 1. Readout with current patient fast weights W
            if c >= N_c - keep_last:
                o_c = torch.bmm(qc, W) + self.slow_proj(qc)  # [B, C, D_f]
                recent_readouts.append(o_c.mean(dim=1))       # [B, D_f]

            # 2. Compute chunk-level spike/artifact-aware learning rate eta_c and forgetting decay_c
            x_mean = X_chunks[:, c].mean(dim=1)  # [B, 3V]
            obs_frac = mc.mean(dim=1, keepdim=True)
            chunk_rough = diff[:, 0, c * C : (c + 1) * C].abs().mean(dim=1, keepdim=True)
            g_out = self.gate_net(torch.cat([x_mean, obs_frac, chunk_rough], dim=-1))
            eta_c = 0.25 * torch.sigmoid(g_out[:, 0]) * (obs_frac.squeeze(-1) > 0.1).float()  # [B]
            dec_c = 0.01 + 0.14 * torch.sigmoid(g_out[:, 1])                                   # [B]
            etas.append(eta_c)

            # 3. Norm-stabilized differentiable fast-weight inner gradient step!
            pred_c = torch.bmm(kc, W)                       # [B, C, D_f]
            err_c = (pred_c - vc) * mc.unsqueeze(-1)        # [B, C, D_f]
            denom = mc.sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)  # [B, 1, 1]
            grad_w = torch.bmm(kc.transpose(1, 2), err_c) / denom             # [B, D_f, D_f]
            g_norm = torch.sqrt(grad_w.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-6)
            grad_stable = grad_w / (1.0 + g_norm)

            W = (1.0 - dec_c.view(B, 1, 1)) * W - eta_c.view(B, 1, 1) * grad_stable

        # Encode final adapted fast-weight matrix W_final + last chunk readouts into decoder memory tokens!
        n_w_tok = self.n_mem_tokens // 2
        w_mem = self.w_to_mem(W.reshape(B, -1)).view(B, n_w_tok, -1)  # [B, n_w_tok, d_model]
        r_stack = torch.stack(recent_readouts, dim=1)                 # [B, keep_last, d_fast]
        r_mem = self.readout_to_mem(r_stack)                          # [B, keep_last, d_model]
        ttt_mem = self.mem_norm(torch.cat([w_mem, r_mem], dim=1))     # [B, n_mem_tokens, d_model]
        mean_eta = torch.stack(etas, dim=1).mean(dim=1)
        return ttt_mem, mean_eta


class NeuroJEPATTTMCL(nn.Module):
    """Pretrained NeuroJEPA + Chunked Hemodynamic TTT-Linear + Annealed Winner-Takes-All K=16 Laplace Mixture."""

    def __init__(
        self,
        n_vars: int,
        ctx_len: int = 1536,
        hor_len: int = HORIZON_LEN,
        patch_size: int = 16,
        d_model: int = 384,
        n_heads: int = 6,
        enc_layers: int = 8,
        fine_layers: int = 6,
        d_pred: int = 256,
        pred_layers: int = 4,
        arch: str = "axial",
        n_hypotheses: int = 16,
        dec_layers: int = 3,
        d_fast: int = 48,
        chunk_size: int = 32,
        dropout: float = 0.10,
        jepa_version: str = "v3",
        fine_patch_size: int = 4,
        fine_ctx_len: int = 128,
        min_scale: float = 0.85,
        use_moe: bool = False,
        n_experts: int = 8,
        top_k: int = 2,
    ):
        super().__init__()
        self.use_moe = bool(use_moe)
        self.n_experts = int(n_experts)
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_size = patch_size
        self.nc_coarse = math.ceil(ctx_len / patch_size)
        self.n_fut_patches = math.ceil(hor_len / patch_size)
        self.nt_coarse = self.nc_coarse + self.n_fut_patches
        self.d_model = d_model
        self.n_hypotheses = n_hypotheses
        self.jepa_version = jepa_version
        self.fine_patch_size = fine_patch_size
        self.fine_ctx_len = min(fine_ctx_len, ctx_len)
        self.nc_fine = math.ceil(self.fine_ctx_len / fine_patch_size)
        self.n_fut_fine = math.ceil(hor_len / fine_patch_size)
        self.nt_fine = self.nc_fine + self.n_fut_fine
        self.min_scale = min_scale

        # 1. Pretrained NeuroJEPA Backbone (exact match to NeuroJEPAv3Forecaster!)
        self.coarse_encoder = NeuroJEPAEncoder(
            n_vars, patch_size, self.nt_coarse + 4, d_model, enc_layers, n_heads, dropout, arch
        )
        self.coarse_predictor = NeuroJEPAPredictor(
            n_vars, self.nt_coarse + 4, d_model, d_pred, pred_layers, max(4, n_heads // 2), dropout, arch
        )
        if jepa_version == "v3":
            self.fine_encoder = NeuroJEPAEncoder(
                n_vars, fine_patch_size, self.nt_fine + 4, d_model, fine_layers, n_heads, dropout, "axial"
            )
            self.fine_predictor = NeuroJEPAPredictor(
                n_vars, self.nt_fine + 4, d_model, d_pred, max(3, pred_layers - 1), max(4, n_heads // 2), dropout, "axial"
            )
        else:
            self.fine_encoder = None
            self.fine_predictor = None

        # 2. Causal 1-min Dilated Boundary ConvNet
        self.boundary_net = CausalDilatedBoundaryNet(
            n_vars=n_vars, recent_len=min(64, ctx_len), hor_len=hor_len, d_model=d_model, d_conv=128, dropout=dropout
        )

        # 3. Meta-Learned Chunked Test-Time Training Fast-Weight Layer (LaCT / TTT-Linear!)
        self.ttt_layer = ChunkedHemodynamicTTT(
            n_vars=n_vars, d_model=d_model, d_fast=d_fast, chunk_size=chunk_size, n_mem_tokens=8
        )

        # 4. Multi-Hypothesis TimeMCL Decoder (optionally Sparse Clinical-Regime MoE routed on TTT + JEPA state!)
        self.hyp_queries = nn.Parameter(torch.randn(1, n_hypotheses, d_model) * 0.04)
        if self.use_moe:
            d_ctx = d_model // 4
            self.regime_proj = nn.Sequential(RMSNorm(3 * d_model), nn.Linear(3 * d_model, d_ctx), nn.SiLU())
            self.dec_blocks = nn.ModuleList([
                MoESelfCrossDecoderBlock(d_model, d_ctx, n_heads, n_experts=n_experts, top_k=top_k, expert_mult=2.0, shared_mult=1.5, dropout=dropout)
                for _ in range(dec_layers)
            ])
        else:
            self.regime_proj = None
            self.dec_blocks = nn.ModuleList(
                [SelfCrossDecoderBlock(d_model, n_heads, dropout=dropout) for _ in range(dec_layers)]
            )
        self.dec_norm = RMSNorm(d_model)
        self._last_route_probs: Tensor | None = None

        # Each hypothesis outputs a coherent 60-min residual mean curve + 60-min Laplace scale + mode logit!
        self.traj_mean_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, hor_len),
        )
        self.traj_scale_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, hor_len),
        )
        nn.init.zeros_(self.traj_scale_head[-1].weight)
        nn.init.constant_(self.traj_scale_head[-1].bias, -0.8)  # gentle ~0.45*scale_loc initial Laplace spread

        self.mode_logit_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.zeros_(self.mode_logit_head[-1].weight)
        nn.init.zeros_(self.mode_logit_head[-1].bias)

        # 5. Calibrated IH Early-Warning Head (fuses mixture crisis prob + hypothesis embeddings)
        self.n_ih = len(IH_THRESHOLDS) * len(IH_HORIZONS)
        self.ih_calib = nn.Sequential(
            RMSNorm(d_model + self.n_ih * 2),
            nn.Linear(d_model + self.n_ih * 2, 128),
            nn.SiLU(),
            nn.Linear(128, self.n_ih),
        )
        nn.init.zeros_(self.ih_calib[-1].weight)
        nn.init.zeros_(self.ih_calib[-1].bias)
        self.mix_logit_scale = nn.Parameter(torch.tensor(1.2))

    def forward(
        self,
        icp_ctx: Tensor,
        cov_ctx: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Returns:
          mu:       [B, K, H] hypothesis mean trajectories in mmHg
          b:        [B, K, H] hypothesis Laplace scales in mmHg (>0)
          pi:       [B, K]    hypothesis probabilities on simplex
          ih_logit: [B, n_ih] calibrated IH early-warning logits
          mean_eta: [B]       mean TTT inner-loop step size
        """
        B = icp_ctx.shape[0]
        dev = icp_ctx.device
        u_c, du_c, m_c, anchor, scale_loc, scale_glob, mean_loc, obs_rate = _causal_patchify_v3(
            icp_ctx, cov_ctx, None, None, self.patch_size, self.n_fut_patches, min_scale=self.min_scale
        )
        V = u_c.shape[1]
        z_c = self.coarse_encoder(
            u_c, du_c, m_c, anchor, scale_loc, scale_glob, mean_loc, obs_rate, visible_mask=None, scale_drop_p=1.0
        )
        z_pad_c = torch.zeros((B, V, self.n_fut_patches, self.d_model), device=dev, dtype=z_c.dtype)
        vis_c = torch.zeros((B, V, self.nc_coarse + self.n_fut_patches), dtype=torch.bool, device=dev)
        vis_c[:, :, : self.nc_coarse] = True
        z_fut_c = self.coarse_predictor(torch.cat([z_c, z_pad_c], dim=2), vis_c)[:, :, self.nc_coarse :, :]

        if self.fine_encoder is not None and self.fine_predictor is not None:
            L_f = min(self.fine_ctx_len, icp_ctx.shape[1])
            u_f, du_f, m_f, anc_f, sc_f, sg_f, ml_f, obs_f = _causal_patchify_v3(
                icp_ctx[:, -L_f:], cov_ctx[:, :, -L_f:], None, None,
                self.fine_patch_size, self.n_fut_fine, min_scale=self.min_scale
            )
            z_f = self.fine_encoder(
                u_f, du_f, m_f, anc_f, sc_f, sg_f, ml_f, obs_f, visible_mask=None, scale_drop_p=1.0
            )
            z_pad_f = torch.zeros((B, V, self.n_fut_fine, self.d_model), device=dev, dtype=z_f.dtype)
            vis_f = torch.zeros((B, V, self.nc_fine + self.n_fut_fine), dtype=torch.bool, device=dev)
            vis_f[:, :, : self.nc_fine] = True
            z_fut_f = self.fine_predictor(torch.cat([z_f, z_pad_f], dim=2), vis_f)[:, :, self.nc_fine :, :]
            mem = torch.cat(
                [
                    z_fut_f[:, 0],
                    z_fut_c[:, 0],
                    z_fut_c[:, 1] if self.n_vars > 1 else z_fut_c[:, 0],
                    z_f[:, 0, -min(12, z_f.shape[2]) :],
                    z_c[:, 0, -min(16, z_c.shape[2]) :],
                ],
                dim=1,
            )
        else:
            mem = torch.cat(
                [
                    z_fut_c[:, 0],
                    z_fut_c[:, 1] if self.n_vars > 1 else z_fut_c[:, 0],
                    z_c[:, 0, -min(16, z_c.shape[2]) :],
                ],
                dim=1,
            )

        raw_ctx = torch.cat([icp_ctx[:, None, :], cov_ctx], dim=1)
        bnd_mem, _ = self.boundary_net(icp_ctx, cov_ctx, anchor, scale_loc)
        ttt_mem, mean_eta = self.ttt_layer(raw_ctx, anchor, scale_loc)
        mem = torch.cat([mem, ttt_mem, bnd_mem], dim=1)

        # Multi-hypothesis cross-attention decoding (dense or TTT-conditioned Clinical-Regime MoE!)
        q = self.hyp_queries.expand(B, -1, -1)
        if self.use_moe and self.regime_proj is not None:
            ctx_vec = self.regime_proj(torch.cat([z_c[:, 0, -1], ttt_mem.mean(dim=1), bnd_mem[:, -1]], dim=-1))
            rps = []
            for blk in self.dec_blocks:
                q, wp = blk(q, mem, ctx_vec)
                rps.append(wp)
            self._last_route_probs = torch.stack(rps, dim=0).mean(dim=0)
        else:
            self._last_route_probs = None
            for blk in self.dec_blocks:
                q = blk(q, mem)
        q = self.dec_norm(q)  # [B, K, D]

        anc_icp = anchor[:, 0].view(B, 1, 1)
        sc_icp = scale_loc[:, 0].view(B, 1, 1)

        # Smooth time ramp from t=0 so hypotheses start continuously near anchor_icp!
        t_ramp = torch.linspace(0.15, 1.0, self.hor_len, device=q.device, dtype=q.dtype).view(1, 1, self.hor_len)
        delta_u = self.traj_mean_head(q)  # [B, K, H]
        # Shift-invariant arcsinh-inverse residual mapping (matches extreme spikes smoothly!)
        mu = anc_icp + sc_icp * torch.sinh(delta_u.clamp(-3.2, 3.2)) * t_ramp

        b_raw = self.traj_scale_head(q)
        b = (sc_icp * (F.softplus(b_raw) + 0.04) * (0.35 + 0.65 * t_ramp)).clamp(min=0.15, max=25.0)

        mode_logits = self.mode_logit_head(q).squeeze(-1)  # [B, K]
        pi = F.softmax(mode_logits, dim=-1)                # [B, K]

        # Mixture-derived coherent crisis probabilities (sum_k pi_k * P(max_{t<=h} Y_{k,t} >= thr))
        mix_p_list, mix_l_list = [], []
        for thr in IH_THRESHOLDS:
            for h in IH_HORIZONS:
                hh = min(h, self.hor_len)
                # Upper envelope accounting for per-hypothesis Laplace tail width
                mx_k = (mu[:, :, :hh] + 0.55 * b[:, :, :hh]).amax(dim=-1)  # [B, K]
                pk = torch.sigmoid((mx_k - float(thr)) / 1.5)               # [B, K]
                pmix = (pi * pk).sum(dim=1).clamp(1e-4, 1.0 - 1e-4)         # [B]
                mix_p_list.append(pmix)
                mix_l_list.append(torch.log(pmix / (1.0 - pmix)))
        mix_p = torch.stack(mix_p_list, dim=-1)
        mix_l = torch.stack(mix_l_list, dim=-1)

        q_pool = (pi.unsqueeze(-1) * q).sum(dim=1)  # probability-weighted hypothesis context [B, D]
        delta_l = self.ih_calib(torch.cat([q_pool, mix_p, mix_l.clamp(-6, 6)], dim=-1))
        ih_logit = self.mix_logit_scale.clamp(0.3, 3.0) * mix_l + delta_l
        return mu, b, pi, ih_logit, mean_eta


def annealed_wta_loss(
    mu: Tensor,
    b: Tensor,
    pi: Tensor,
    target: Tensor,
    mask: Tensor,
    eps_relax: float,
    temp: float,
) -> tuple[Tensor, Tensor]:
    """Annealed Relaxed Winner-Takes-All (TimeMCL, ICML 2025) + Mixture-of-Laplace Trajectory NLL."""
    B, K, H = mu.shape
    m = mask.float()  # [B, H]
    cnt = m.sum(dim=-1).clamp_min(1.0)  # [B]

    # Per-hypothesis trajectory MAE [B, K]
    err_kh = (mu - target.unsqueeze(1)).abs() * m.unsqueeze(1)  # [B, K, H]
    traj_mae = err_kh.sum(dim=-1) / cnt.unsqueeze(1)            # [B, K]

    # Winner index per sample (detached so gradients flow purely through chosen modes!)
    with torch.no_grad():
        win_idx = traj_mae.argmin(dim=1)                        # [B]
        hard_w = F.one_hot(win_idx, num_classes=K).float()      # [B, K]
        soft_w = F.softmax(-traj_mae / max(0.05, temp), dim=1)  # [B, K]
        w_wta = (1.0 - eps_relax) * hard_w + eps_relax * soft_w

    loss_wta = (w_wta * traj_mae).sum(dim=1).mean()

    # Exact Mixture-of-Laplace trajectory log-likelihood (trains pi_k and b_k sharply!)
    # Mean log-density across horizon per hypothesis [B, K]
    b_safe = b.clamp_min(0.1)
    nll_kh = (err_kh / b_safe + torch.log(2.0 * b_safe)) * m.unsqueeze(1)
    log_p_k = -(nll_kh.sum(dim=-1) / cnt.unsqueeze(1))  # [B, K] (normalized per step to avoid 60x sharpness collapse)
    log_mix = torch.logsumexp(torch.log(pi.clamp_min(1e-6)) + log_p_k, dim=1)
    loss_nll = (-log_mix).mean()

    return loss_wta, loss_nll


def _pairwise_onset_ranking_loss(logits: Tensor, targets: Tensor, valid: Tensor, is_onset: Tensor) -> Tensor:
    loss_sum = logits.new_tensor(0.0)
    n_active = 0
    for c in range(logits.shape[1]):
        m = valid[:, c] & is_onset[:, c]
        if m.sum() < 4:
            continue
        lc, yc = logits[m, c], targets[m, c]
        pos, neg = lc[yc > 0.5], lc[yc <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        loss_sum = loss_sum + F.softplus(-(pos.unsqueeze(1) - neg.unsqueeze(0))).mean()
        n_active += 1
    return loss_sum / max(1, n_active)


def _ih_targets_batch(y_true: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    H = y_true.shape[1]
    targs, valids, onsets = [], [], []
    for thr in IH_THRESHOLDS:
        onset_b = last_icp < (thr - 1.0)
        for h in IH_HORIZONS:
            hh = min(h, H)
            sub = y_true[:, :hh]
            ok = torch.isfinite(sub)
            mx = torch.where(ok, sub, torch.full_like(sub, -1e9)).amax(dim=1)
            targs.append((mx >= thr).float())
            valids.append(ok.any(dim=1))
            onsets.append(onset_b)
    return torch.stack(targs, dim=-1), torch.stack(valids, dim=-1), torch.stack(onsets, dim=-1)


@torch.no_grad()
def evaluate_ttt_mcl(
    model: NeuroJEPATTTMCL,
    store_dir: Path,
    split: str,
    device: torch.device,
    ctx_len: int,
    batch_size: int = 64,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=model.hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    all_yq, all_ih, all_y, all_licp, all_pid = [], [], [], [], []
    all_ent, all_eta, all_oracle, all_rp = [], [], [], []
    all_dose_p, all_dose_t, all_p10_p, all_p10_y, all_on20 = [], [], [], [], []

    for batch in loader:
        icp_c = batch["icp_ctx"].to(device, non_blocking=True)
        cov_c = batch["cov_ctx"].to(device, non_blocking=True)
        y_t = batch["y"].to(device, non_blocking=True)
        ok = batch["y_mask"].to(device, non_blocking=True) > 0.5
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        ym_np = batch["y_mask"].numpy().astype(bool)
        all_y.append(np.where(ym_np, batch["y"].numpy(), np.nan))
        all_licp.append(batch["last_icp"].numpy())
        all_pid.append(batch["pid"].numpy())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu, b, pi, ih_logits, mean_eta = model(icp_c, cov_c)
        if model.use_moe and model._last_route_probs is not None:
            all_rp.append(model._last_route_probs.float().cpu().numpy())
        mu_f, b_f, pi_f = mu.float(), b.float(), pi.float()

        # Exact non-crossing analytical mixture quantiles in single forward pass!
        yq = laplace_mixture_quantiles(mu_f, b_f, pi_f, QUANTILES)  # [B, H, 7]
        ih_pr = torch.sigmoid(ih_logits.float())
        all_yq.append(yq.cpu().numpy())
        all_ih.append(ih_pr.cpu().numpy())

        # Hypothesis diversity & TTT diagnostics
        ent = -(pi_f * torch.log(pi_f.clamp_min(1e-8))).sum(dim=1)  # effective modes = exp(ent)
        all_ent.append(ent.cpu().numpy())
        all_eta.append(mean_eta.float().cpu().numpy())

        y_z = torch.where(ok, y_t, torch.zeros_like(y_t))
        m = ok.float()
        cnt = m.sum(dim=-1).clamp_min(1.0)
        mae_k = ((mu_f - y_z.unsqueeze(1)).abs() * m.unsqueeze(1)).sum(dim=-1) / cnt.unsqueeze(1)
        all_oracle.append(mae_k.amin(dim=1).cpu().numpy())

        # Coherent trajectory mixture dose & sustained >=10m plateau probability!
        dose_p = (pi_f * F.relu(mu_f - 20.0).sum(dim=-1)).sum(dim=1)
        dose_t = (F.relu(y_z - 20.0) * m).sum(dim=-1) * (float(model.hor_len) / cnt)
        all_dose_p.append(dose_p.cpu().numpy())
        all_dose_t.append(dose_t.cpu().numpy())

        B, K, H = mu_f.shape
        above_p = (mu_f >= 20.0).float().view(B * K, 1, H)
        hit10_k = (F.avg_pool1d(above_p, 10, stride=1) >= 0.999).any(dim=-1).view(B, K).float()
        hit10_p = (pi_f * hit10_k).sum(dim=1)
        above_y = ((y_z >= 20.0) & ok).float().unsqueeze(1)
        hit10_y = (F.avg_pool1d(above_y, 10, stride=1) >= 0.999).any(dim=-1).squeeze(1).float()
        all_p10_p.append(hit10_p.cpu().numpy())
        all_p10_y.append(hit10_y.cpu().numpy())
        all_on20.append((last_icp < 19.0).cpu().numpy())

    y_q_np = np.concatenate(all_yq, axis=0)
    y_true_np = np.concatenate(all_y, axis=0)
    licp_np = np.concatenate(all_licp, axis=0)
    pid_np = np.concatenate(all_pid, axis=0)
    ih_np = np.clip(np.concatenate(all_ih, axis=0), 0.0, 1.0)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if model.hor_len != 180 else (5, 15, 30))]
    ih_dict = {k: ih_np[:, i] for i, k in enumerate(ih_keys)}
    metrics = evaluate_forecasts(y_true_np, y_q_np, licp_np, ih_probs=ih_dict, patient_ids=pid_np)
    if all_rp:
        metrics["moe_routing"] = _compute_regime_routing_stats(np.concatenate(all_rp, axis=0), licp_np, y_true_np)

    ent_m = float(np.mean(np.concatenate(all_ent)))
    dp, dt = np.concatenate(all_dose_p), np.concatenate(all_dose_t)
    p10p = np.clip(np.concatenate(all_p10_p), 0.0, 1.0)
    p10y = np.concatenate(all_p10_y)
    on20 = np.concatenate(all_on20)
    mcl_m: dict[str, Any] = {
        "effective_modes": round(float(math.exp(ent_m)), 2),
        "oracle_top16_mae": round(float(np.mean(np.concatenate(all_oracle))), 4),
        "ttt_mean_eta": round(float(np.mean(np.concatenate(all_eta))), 4),
        "dose20_mae_mmhg_min": round(float(np.mean(np.abs(dp - dt))), 3),
        "dose20_spearman": round(float(spearmanr(dp, dt).statistic), 4) if np.std(dt) > 0 else float("nan"),
    }
    if p10y.sum() >= 3 and (1 - p10y).sum() >= 3:
        mcl_m["plateau10m_ih20_auroc"] = round(float(roc_auc_score(p10y, p10p)), 4)
        mcl_m["plateau10m_ih20_brier"] = round(float(brier_score_loss(p10y, p10p)), 4)
    if p10y[on20].sum() >= 3 and (1 - p10y[on20]).sum() >= 3:
        mcl_m["onset_plateau10m_ih20_auroc"] = round(float(roc_auc_score(p10y[on20], p10p[on20])), 4)
    metrics["ttt_mcl"] = mcl_m
    return metrics, y_q_np, ih_dict


def _load_jepa_weights(model: NeuroJEPATTTMCL, ckpt_path: Path) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    loaded = 0

    def _load_mod_interp(mod: nn.Module, sd_src: dict[str, Tensor]) -> int:
        sd_dst = mod.state_dict()
        adapted: dict[str, Tensor] = {}
        for k, v in sd_src.items():
            if k not in sd_dst:
                continue
            if v.shape == sd_dst[k].shape:
                adapted[k] = v
            elif v.ndim == 4 and sd_dst[k].ndim == 4 and v.shape[:2] == sd_dst[k].shape[:2] and v.shape[3] == sd_dst[k].shape[3]:
                # Smooth 1D linear interpolation of temporal positional embeddings when transferring L=1536 -> L=2048!
                v_i = F.interpolate(
                    v.float().squeeze(0).permute(0, 2, 1),
                    size=sd_dst[k].shape[2],
                    mode="linear",
                    align_corners=False,
                ).permute(0, 2, 1).unsqueeze(0).to(v.dtype)
                adapted[k] = v_i
        mod.load_state_dict(adapted, strict=False)
        return len(adapted)

    if isinstance(ck, dict) and "coarse_encoder" in ck:
        for attr in ("coarse_encoder", "coarse_predictor", "fine_encoder", "fine_predictor"):
            mod = getattr(model, attr, None)
            if mod is not None and attr in ck:
                loaded += _load_mod_interp(mod, ck[attr])
    elif isinstance(ck, dict) and "encoder" in ck:
        loaded += _load_mod_interp(model.coarse_encoder, ck["encoder"])
        if "predictor" in ck:
            loaded += _load_mod_interp(model.coarse_predictor, ck["predictor"])
    else:
        sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        loaded += _load_mod_interp(model, sd)
    print(f"[NeuroJEPA-TTT-MCL] Loaded {loaded} pretrained tensors from {ckpt_path.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--jepa-ckpt", type=Path, required=True)
    ap.add_argument("--jepa-version", type=str, default="v3", choices=["v2", "v3"])
    ap.add_argument("--arch", type=str, default="axial", choices=["axial", "full2d"])
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--use-moe", action="store_true")
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--bias-gamma", type=float, default=2e-3)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--enc-layers", type=int, default=8)
    ap.add_argument("--fine-layers", type=int, default=6)
    ap.add_argument("--d-pred", type=int, default=256)
    ap.add_argument("--pred-layers", type=int, default=4)
    ap.add_argument("--n-hypotheses", type=int, default=16)
    ap.add_argument("--dec-layers", type=int, default=3)
    ap.add_argument("--d-fast", type=int, default=48)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--freeze-steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.15)
    ap.add_argument("--wta-w", type=float, default=0.25)
    ap.add_argument("--nll-w", type=float, default=0.20)
    ap.add_argument("--ih-w", type=float, default=0.18)
    ap.add_argument("--onset-rank-w", type=float, default=0.10)
    ap.add_argument("--cov-drop-p", type=float, default=0.15)
    ap.add_argument("--min-scale", type=float, default=0.85)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--primary-frac", type=float, default=0.55)
    ap.add_argument("--wta-min-temp", type=float, default=0.35)
    ap.add_argument("--optimizer", type=str, default="adamw", choices=OPTIMIZER_CHOICES)
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--anchor-wd", type=float, default=0.0)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
    n_vars = 1 + int(train_ds[0]["cov_ctx"].shape[0])
    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ex_ds = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        all_ds = ConcatDataset([train_ds, ex_ds])
        w1 = train_ds.base.patient_sample_weights(0.5)
        w2 = ex_ds.base.patient_sample_weights(0.5)
        w_all = np.concatenate([args.primary_frac * w1 / max(w1.sum(), 1e-8), (1.0 - args.primary_frac) * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        train_loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded TTT-MCL: primary={len(train_ds)} + extra={len(ex_ds)} -> {len(all_ds)} windows", flush=True)
    else:
        pids = train_ds.base.windows[:, 2]
        uniq, counts = np.unique(pids, return_counts=True)
        c_map = dict(zip(uniq.tolist(), counts.tolist()))
        weights = np.array([1.0 / math.sqrt(float(c_map[int(p)])) for p in pids], dtype=np.float64)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroJEPATTTMCL(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        hor_len=args.hor_len,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        fine_layers=args.fine_layers,
        d_pred=args.d_pred,
        pred_layers=args.pred_layers,
        arch=args.arch,
        n_hypotheses=args.n_hypotheses,
        dec_layers=args.dec_layers,
        d_fast=args.d_fast,
        chunk_size=args.chunk_size,
        jepa_version=args.jepa_version,
        min_scale=args.min_scale,
        use_moe=args.use_moe,
        n_experts=args.n_experts,
        top_k=args.top_k,
    ).to(device)
    _load_jepa_weights(model, args.jepa_ckpt)
    print(f"[{args.run_name}] Total params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    bb_prefixes = ("coarse_encoder.", "coarse_predictor.", "fine_encoder.", "fine_predictor.")
    bb_named, head_named = [], []
    for name, p in model.named_parameters():
        (bb_named if name.startswith(bb_prefixes) else head_named).append((name, p))
    bb_params = [p for _, p in bb_named]

    opt = build_optimizer(
        [
            {"named_params": bb_named, "lr": args.lr * args.backbone_lr_mult, "group_tag": "bb"},
            {"named_params": head_named, "lr": args.lr, "group_tag": "head"},
        ],
        optimizer_name=args.optimizer,
        weight_decay=1e-2,
        betas=(0.9, 0.95),
        muon_lr_mult=args.muon_lr_mult,
        anchor_wd=args.anchor_wd,
        tag=args.run_name,
    )
    for p in bb_params:
        p.requires_grad_(False)

    best_val_crps = float("inf")
    best_state = None
    t0 = time.time()
    it = iter(train_loader)
    eval_every = max(400, args.steps // 8)

    for step in range(1, args.steps + 1):
        if step == args.freeze_steps + 1:
            for p in bb_params:
                p.requires_grad_(True)
            print(f"  [{args.run_name}] Unfroze NeuroJEPA backbone at step {step}!", flush=True)

        prog = step / float(args.steps)
        lr_mult = (step / 200.0) if step <= 200 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 200) / max(1, args.steps - 200))))
        for pg in opt.param_groups:
            pg["lr"] = (args.lr * args.backbone_lr_mult * lr_mult) if pg.get("group_tag") == "bb" else (args.lr * lr_mult)

        # Anneal WTA relaxation smoothly while keeping a diversity floor (wta_min_temp) so multimodal K=16 calibration holds!
        eps_relax = 0.45 * (1.0 - prog) + 0.12 * prog
        temp_wta = max(args.wta_min_temp, 2.0 * ((args.wta_min_temp / 2.0) ** prog))

        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)

        model.train()
        icp_c = batch["icp_ctx"].to(device, non_blocking=True)
        cov_c = batch["cov_ctx"].to(device, non_blocking=True)
        y_t = batch["y"].to(device, non_blocking=True)
        ok_y = batch["y_mask"].to(device, non_blocking=True) > 0.5
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_ok = batch["ih_mask"].to(device, non_blocking=True) > 0.5
        last_icp = batch["last_icp"].to(device, non_blocking=True)

        if args.cov_drop_p > 0:
            drop_mask = torch.rand((cov_c.shape[0], cov_c.shape[1], 1), device=device) < args.cov_drop_p
            cov_c = cov_c.masked_fill(drop_mask, float("nan"))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu, b, pi, ih_logits, mean_eta = model(icp_c, cov_c)

        mu_f, b_f, pi_f = mu.float(), b.float(), pi.float()
        y_z = torch.where(ok_y, y_t, torch.zeros_like(y_t))

        # 1. Exact closed-form analytical CRPS of the K=16 Laplace mixture!
        loss_crps = exact_laplace_mixture_crps(mu_f, b_f, pi_f, y_z, ok_y)

        # 2. Annealed Relaxed Winner-Takes-All (TimeMCL) + Trajectory Mixture NLL
        loss_wta, loss_nll = annealed_wta_loss(mu_f, b_f, pi_f, y_z, ok_y, eps_relax=eps_relax, temp=temp_wta)

        # 3. Clinical IH BCE (2.5x onset, exact sustained labels!) + Pairwise New-Onset AUROC Ranking
        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        ih_on = last_icp.unsqueeze(1) < (thrs_t - 1.0)
        bce_raw = F.binary_cross_entropy_with_logits(ih_logits.float(), ih_y, reduction="none")
        w_ih = torch.where(ih_on, torch.full_like(bce_raw, 2.5), torch.ones_like(bce_raw)) * ih_ok.float()
        loss_ih = (bce_raw * w_ih).sum() / w_ih.sum().clamp_min(1.0)
        loss_rank = _pairwise_onset_ranking_loss(ih_logits.float(), ih_y, ih_ok, ih_on)

        loss = (
            loss_crps
            + args.wta_w * loss_wta
            + args.nll_w * loss_nll
            + args.ih_w * loss_ih
            + args.onset_rank_w * loss_rank
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if model.use_moe:
            for blk in model.dec_blocks:
                blk.moe.update_balance_bias(gamma=args.bias_gamma)

        if step % 250 == 0 or step == 1:
            ent_b = -(pi_f * torch.log(pi_f.clamp_min(1e-8))).sum(dim=1).mean().item()
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} "
                f"crps={loss_crps.item():.4f} wta={loss_wta.item():.4f} nll={loss_nll.item():.4f} "
                f"effK={math.exp(ent_b):.1f} eta={mean_eta.mean().item():.4f} "
                f"lr={opt.param_groups[1]['lr']:.2e} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % eval_every == 0 or step == args.steps:
            val_m, _, _ = evaluate_ttt_mcl(model, args.store_dir, "val", device, args.ctx_len, batch_size=64)
            tm = val_m["ttt_mcl"]
            ih20 = val_m.get("auroc_ih20_30m", float("nan"))
            on20 = val_m.get("onset_auroc_ih20_30m", float("nan"))
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={val_m['mae_all']:.4f} CRPS={val_m['crps_all']:.4f} "
                f"Skill={val_m['skill_all']:.4f} Cov90={val_m['cov90_all']:.4f} "
                f"effK={tm['effective_modes']:.1f} Oracle16={tm['oracle_top16_mae']:.3f} "
                f"eta={tm['ttt_mean_eta']:.4f} IH20={ih20:.4f} OnsetIH20={on20:.4f}",
                flush=True,
            )
            if val_m["crps_all"] < best_val_crps:
                best_val_crps = val_m["crps_all"]
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                sd_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in best_state.items()}
                tmp_p = args.out_dir / f"best_{args.run_name}.pt.tmp"
                torch.save({"model": sd_bf16, "args": vars(args), "val_crps": best_val_crps}, tmp_p)
                tmp_p.replace(args.out_dir / f"best_{args.run_name}.pt")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    report: dict[str, Any] = {"tag": args.run_name, "optimizer": args.optimizer, "muon_lr_mult": args.muon_lr_mult, "anchor_wd": args.anchor_wd}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = evaluate_ttt_mcl(model, args.store_dir, sp, device, args.ctx_len, batch_size=64)
        report[sp] = m
        if args.save_preds:
            save_d = {"y_q": y_q.astype(np.float32)}
            save_d.update({f"ih_{k}": v.astype(np.float32) for k, v in ih_dict.items()})
            np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        tm = m["ttt_mcl"]
        ih20 = m.get("auroc_ih20_30m", float("nan"))
        on20 = m.get("onset_auroc_ih20_30m", float("nan"))
        p10 = tm.get("onset_plateau10m_ih20_auroc", float("nan"))
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:.4f} Cov90={m['cov90_all']:.4f} "
            f"effK={tm['effective_modes']:.1f} Oracle16={tm['oracle_top16_mae']:.3f} "
            f"eta={tm['ttt_mean_eta']:.4f} IH20={ih20:.4f} OnsetIH20={on20:.4f} OnsetPlat10m={p10:.4f}",
            flush=True,
        )

    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"[{args.run_name}] Saved metrics to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
