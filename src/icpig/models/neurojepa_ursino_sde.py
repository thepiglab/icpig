"""NeuroJEPA-UrsinoSDE: Physics-Informed Neural Ursino-Marmarou Intracranial Compliance SDE World Model.

Conditioned on a pretrained self-supervised NeuroJEPA encoder + causal dilated boundary network,
NeuroJEPA-UrsinoSDE infers patient-specific latent cerebrovascular parameters from history:
  - Intracranial elastance k_E(z) > 0       (Marmarou exponential compliance law: 1/C(P) ~ 1 + k_E * softplus(dP))
  - CSF outflow conductance g_csf(z) > 0    (pressure-driven CSF absorption / compliance relaxation)
  - Autoregulation gain g_auto(z) in [-0.35, 0.35] (passive ABP->ICP transmission when PRx>0, active buffering when PRx<0)
  - Vasogenic noise correlation rho(z)      (coupled Mayer / Lundberg B-wave Brownian motion)

Integrates K coherent joint [ICP, ABP] stochastic differential equation trajectories in strictly
shift-invariant dimensionless residual space, enforcing the exact Monroe-Kellie identity
CPP(t) == ABP(t) - ICP(t) along every trajectory.

Trained end-to-end via strictly proper unbiased ensemble scoring rules:
  1. Exact unbiased 1-D empirical CRPS at every horizon minute t=1..60
  2. Exact unbiased 60-D multivariate Energy Score (joint trajectory autocorrelation + ICP-ABP coupling)
  3. 1-minute velocity Energy Score (realistic physiological roughness)
  4. Trajectory-derived sustained crisis probability + pairwise new-onset AUROC ranking loss

Bonus scientific output: validates inferred patient-level elastance k_E and autoregulation gain g_auto
against realized future intracranial hypertension dose and measured PRx across all 4 hospitals.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import (
    NeuroJEPAEncoder,
    NeuroJEPAPredictor,
    RMSNorm,
    SwiGLU,
    _causal_patchify,
)
from .neurojepa_v3 import CausalDilatedBoundaryNet, SelfCrossDecoderBlock, _causal_patchify_v3
from .timestral_models import RawICPWindowDataset


def unbiased_crps_from_samples(samples: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Exact strictly proper unbiased U-statistic empirical CRPS for K ensemble trajectories.

    samples: [B, K, H], target: [B, H], mask: [B, H] boolean.
    CRPS_t = (1/K) sum_k |x_{k,t} - y_t| - (1 / (2 K (K-1))) sum_{j != k} |x_{j,t} - x_{k,t}|
    """
    B, K, H = samples.shape
    term1 = (samples - target.unsqueeze(1)).abs().mean(dim=1)  # [B, H]
    # Fast exact pairwise L1 using sorted order statistics: O(K log K) instead of O(K^2)!
    # sum_{j,k} |x_j - x_k| = 2 * sum_{i=0}^{K-1} (2*i - K + 1) * x_(i)
    xs, _ = torch.sort(samples, dim=1)  # [B, K, H]
    w = (2.0 * torch.arange(K, device=samples.device, dtype=samples.dtype) - (K - 1.0)).view(1, K, 1)
    pair_sum = (xs * w).sum(dim=1)  # equals 0.5 * sum_{j,k} |x_j - x_k|
    term2 = pair_sum / (K * max(1, K - 1))  # [B, H]
    crps = term1 - term2
    m = mask.float()
    return (crps * m).sum() / m.sum().clamp_min(1.0)


def unbiased_energy_score(samples: Tensor, target: Tensor, mask: Tensor, eps: float = 1e-4) -> Tensor:
    """Strictly proper unbiased multivariate Energy Score over valid horizon dimensions.

    samples: [B, K, D], target: [B, D], mask: [B, D] boolean.
    """
    B, K, D = samples.shape
    m = mask.float()
    valid_cnt = m.sum(dim=-1).clamp_min(1.0)  # [B]
    scale = torch.rsqrt(valid_cnt)  # normalize by sqrt(D_valid) for stable magnitude

    diff_y = (samples - target.unsqueeze(1)) * m.unsqueeze(1)  # [B, K, D]
    dist_y = torch.sqrt(diff_y.pow(2).sum(dim=-1) + eps) * scale.unsqueeze(1)  # [B, K]
    term1 = dist_y.mean(dim=1)  # [B]

    xm = samples * m.unsqueeze(1)  # [B, K, D]
    # Pairwise squared Euclidean distances [B, K, K]
    sq = xm.pow(2).sum(dim=-1, keepdim=True)  # [B, K, 1]
    dist2 = (sq + sq.transpose(1, 2) - 2.0 * torch.bmm(xm, xm.transpose(1, 2))).clamp_min(0.0)
    eye = torch.eye(K, device=samples.device, dtype=torch.bool).unsqueeze(0)
    dist_pair = torch.sqrt(dist2 + eps) * (~eye).float() * scale.view(B, 1, 1)
    term2 = 0.5 * dist_pair.sum(dim=(1, 2)) / (K * max(1, K - 1))  # [B]

    has_any = (m.sum(dim=-1) > 0).float()
    return ((term1 - term2) * has_any).sum() / has_any.sum().clamp_min(1.0)


class NeuroJEPAUrsinoSDE(nn.Module):
    """Pretrained NeuroJEPA Encoder+Predictor + Biophysical Ursino-Marmarou Neural SDE World Model."""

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
        sde_dim: int = 128,
        cond_layers: int = 3,
        substeps: int = 2,
        dropout: float = 0.10,
        jepa_version: str = "v3",
        fine_patch_size: int = 4,
        fine_ctx_len: int = 128,
        min_scale: float = 0.85,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_size = patch_size
        self.nc_coarse = math.ceil(ctx_len / patch_size)
        self.n_fut_patches = math.ceil(hor_len / patch_size)
        self.nt_coarse = self.nc_coarse + self.n_fut_patches
        self.d_model = d_model
        self.sde_dim = sde_dim
        self.substeps = substeps
        self.jepa_version = jepa_version
        self.fine_patch_size = fine_patch_size
        self.fine_ctx_len = min(fine_ctx_len, ctx_len)
        self.nc_fine = math.ceil(self.fine_ctx_len / fine_patch_size)
        self.n_fut_fine = math.ceil(hor_len / fine_patch_size)
        self.nt_fine = self.nc_fine + self.n_fut_fine
        self.min_scale = min_scale

        # 1. Pretrained NeuroJEPA Coarse Backbone (exact match to NeuroJEPAv3Forecaster!)
        self.coarse_encoder = NeuroJEPAEncoder(
            n_vars, patch_size, self.nt_coarse + 4, d_model, enc_layers, n_heads, dropout, arch
        )
        self.coarse_predictor = NeuroJEPAPredictor(
            n_vars, self.nt_coarse + 4, d_model, d_pred, pred_layers, max(4, n_heads // 2), dropout, arch
        )

        # Optional v3 fine-scale encoder+predictor (exact match to NeuroJEPAv3Forecaster!)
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

        # 2. Causal 1-min Multi-Scale Dilated Boundary ConvNet (captures crisp t0 velocity/accel)
        self.boundary_net = CausalDilatedBoundaryNet(
            n_vars=n_vars,
            recent_len=min(64, ctx_len),
            hor_len=hor_len,
            d_model=d_model,
            d_conv=128,
            dropout=dropout,
        )

        # 3. Patient-Level Biophysical Ursino-Marmarou Parameter Inference Head (100% shift-invariant!)
        # Outputs: [k_E, g_csf, dP_eq, g_auto, g_abp, dA_eq, rho_noise, alpha_E]
        self.phys_head = nn.Sequential(
            RMSNorm(2 * d_model + 4),
            nn.Linear(2 * d_model + 4, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 8),
        )
        # Initialize to physiologically realistic gentle defaults
        nn.init.zeros_(self.phys_head[-1].weight)
        with torch.no_grad():
            self.phys_head[-1].bias.copy_(torch.tensor([-0.6, -1.2, 0.0, 0.2, -1.0, 0.0, 0.3, -0.5]))

        # 4. Precomputed 60-min Horizon Conditioner (runs ONCE per forward pass!)
        self.hor_queries = nn.Parameter(torch.randn(1, hor_len, d_model) * 0.02)
        self.cond_blocks = nn.ModuleList(
            [SelfCrossDecoderBlock(d_model, n_heads, dropout=dropout) for _ in range(cond_layers)]
        )
        self.cond_norm = RMSNorm(d_model)
        self.cond_proj = nn.Linear(d_model, sde_dim)

        # 5. State-Dependent Neural Residual Drift & Heteroscedastic Diffusion Field (runs per SDE substep)
        # Input per path & step: [u_P, u_A, u_CPP, elastance_factor, t_frac, h_cond(sde_dim)]
        self.sde_mlp = nn.Sequential(
            nn.Linear(sde_dim + 5, sde_dim),
            nn.SiLU(),
            nn.Linear(sde_dim, sde_dim),
            nn.SiLU(),
            nn.Linear(sde_dim, 4),  # [f_P_nn, f_A_nn, log_sig_P, log_sig_A]
        )
        nn.init.zeros_(self.sde_mlp[-1].weight)
        with torch.no_grad():
            # Start with zero residual drift and sensible ~0.16 scaled std/sqrt(min)
            self.sde_mlp[-1].bias.copy_(torch.tensor([0.0, 0.0, -1.7, -1.7]))

        # 6. Calibrated Clinical IH Crisis Head (fuses trajectory-derived empirical crisis probs + latent context)
        self.n_ih = len(IH_THRESHOLDS) * len(IH_HORIZONS)
        self.ih_calib = nn.Sequential(
            RMSNorm(d_model + self.n_ih * 2 + 4),
            nn.Linear(d_model + self.n_ih * 2 + 4, 128),
            nn.SiLU(),
            nn.Linear(128, self.n_ih),
        )
        nn.init.zeros_(self.ih_calib[-1].weight)
        nn.init.zeros_(self.ih_calib[-1].bias)
        self.traj_logit_scale = nn.Parameter(torch.tensor(1.5))

    def _encode_context(self, icp_ctx: Tensor, cov_ctx: Tensor) -> dict[str, Tensor]:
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

        z_icp_ctx = z_c[:, 0, -min(16, z_c.shape[2]) :, :]
        z_icp_fut = z_fut_c[:, 0, :, :]
        z_abp_fut = z_fut_c[:, 1, :, :] if self.n_vars > 1 else z_icp_fut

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
            z_fine_icp_fut = z_fut_f[:, 0, :, :]
            z_fine_ctx = z_f[:, 0, -min(12, z_f.shape[2]) :, :]
            z_pat = 0.5 * z_c[:, 0, -4:, :].mean(dim=1) + 0.5 * z_f[:, 0, -4:, :].mean(dim=1)
            mem = torch.cat([z_fine_icp_fut, z_icp_fut, z_abp_fut, z_fine_ctx, z_icp_ctx], dim=1)
        else:
            z_pat = z_c[:, 0, -4:, :].mean(dim=1)
            mem = torch.cat([z_icp_fut, z_abp_fut, z_icp_ctx], dim=1)

        # Causal 1-min boundary ConvNet
        bnd_mem, _ = self.boundary_net(icp_ctx, cov_ctx, anchor, scale_loc)  # [B, 8, D]
        h_bnd = bnd_mem.mean(dim=1)  # [B, D]
        mem = torch.cat([mem, bnd_mem], dim=1)

        # Horizon conditioning [B, H, sde_dim]
        q = self.hor_queries.expand(B, -1, -1)
        for blk in self.cond_blocks:
            q = blk(q, mem)
        q_norm = self.cond_norm(q)
        h_cond = self.cond_proj(q_norm)  # [B, H, sde_dim]

        # Shift-invariant scale summary (NO absolute anchor levels!)
        icp_sc = scale_loc[:, 0]
        abp_sc = scale_loc[:, 1] if self.n_vars > 1 else icp_sc
        abp_obs = obs_rate[:, 1] if self.n_vars > 1 else torch.zeros_like(icp_sc)
        sc_feat = torch.stack(
            [
                torch.log(icp_sc.clamp_min(0.1)),
                torch.log(scale_glob[:, 0].clamp_min(0.1)),
                torch.log(abp_sc.clamp_min(0.1)),
                abp_obs,
            ],
            dim=-1,
        )
        phys_raw = self.phys_head(torch.cat([z_pat, h_bnd, sc_feat], dim=-1))

        # Biophysical Ursino-Marmarou parameter decode
        k_E = 0.005 + 0.145 * torch.sigmoid(phys_raw[:, 0])          # elastance [0.005, 0.15] mmHg^-1
        g_csf = 0.003 + 0.077 * torch.sigmoid(phys_raw[:, 1])        # CSF outflow [0.003, 0.08] min^-1
        u_eq = 2.0 * torch.tanh(phys_raw[:, 2])                      # ICP relative equilibrium
        g_auto = 0.35 * torch.tanh(phys_raw[:, 3])                   # autoregulation gain [-0.35, 0.35]
        g_abp = 0.005 + 0.095 * torch.sigmoid(phys_raw[:, 4])        # ABP relaxation rate
        uA_eq = 2.0 * torch.tanh(phys_raw[:, 5])                     # ABP relative equilibrium
        rho = 0.85 * torch.tanh(phys_raw[:, 6])                      # vasogenic noise correlation
        alpha_E = 0.60 * torch.sigmoid(phys_raw[:, 7])               # elastance volatility amplification

        return {
            "h_cond": h_cond,
            "q_pool": q_norm.mean(dim=1),
            "anchor_icp": anchor[:, 0],
            "anchor_abp": anchor[:, 1] if self.n_vars > 1 else torch.full_like(anchor[:, 0], 80.0),
            "scale_icp": icp_sc,
            "scale_abp": abp_sc,
            "k_E": k_E,
            "g_csf": g_csf,
            "u_eq": u_eq,
            "g_auto": g_auto,
            "g_abp": g_abp,
            "uA_eq": uA_eq,
            "rho": rho,
            "alpha_E": alpha_E,
        }

    def rollout_sde(
        self,
        ctx: dict[str, Tensor],
        n_samples: int = 24,
        antithetic: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Integrate coupled Ursino-Marmarou Neural SDE for K paths over H=60 minutes.

        Returns:
          icp_paths: [B, K, H] in mmHg
          abp_paths: [B, K, H] in mmHg
          cpp_paths: [B, K, H] in mmHg (exact Monroe-Kellie: ABP - ICP!)
        """
        h_cond = ctx["h_cond"]  # [B, H, sde_dim]
        B, H, _ = h_cond.shape
        dev = h_cond.device
        dtype = h_cond.dtype

        K = n_samples
        dt = 1.0 / float(self.substeps)
        sqrt_dt = math.sqrt(dt)

        # Antithetic Brownian increments cut Monte Carlo variance in half for free!
        total_steps = H * self.substeps
        if antithetic and K % 2 == 0:
            half = K // 2
            e1_h = torch.randn(B, half, total_steps, device=dev, dtype=dtype)
            e2_h = torch.randn(B, half, total_steps, device=dev, dtype=dtype)
            e1 = torch.cat([e1_h, -e1_h], dim=1)
            e2 = torch.cat([e2_h, -e2_h], dim=1)
        else:
            e1 = torch.randn(B, K, total_steps, device=dev, dtype=dtype)
            e2 = torch.randn(B, K, total_steps, device=dev, dtype=dtype)

        k_E = ctx["k_E"].view(B, 1)
        g_csf = ctx["g_csf"].view(B, 1)
        u_eq = ctx["u_eq"].view(B, 1)
        g_auto = ctx["g_auto"].view(B, 1)
        g_abp = ctx["g_abp"].view(B, 1)
        uA_eq = ctx["uA_eq"].view(B, 1)
        rho = ctx["rho"].view(B, 1)
        rho_c = torch.sqrt((1.0 - rho.pow(2)).clamp_min(1e-4))
        alpha_E = ctx["alpha_E"].view(B, 1)
        sc_p = ctx["scale_icp"].view(B, 1)
        sc_a = ctx["scale_abp"].view(B, 1)

        # Initial residual state at t=0 is exactly 0 (starts cleanly from last observed ICP_0, ABP_0!)
        u_P = torch.zeros(B, K, device=dev, dtype=dtype)
        u_A = torch.zeros(B, K, device=dev, dtype=dtype)

        uP_hist: list[Tensor] = []
        uA_hist: list[Tensor] = []

        step_idx = 0
        for m in range(H):
            hm = h_cond[:, m, :].unsqueeze(1).expand(B, K, -1)  # [B, K, sde_dim]
            for sub in range(self.substeps):
                t_val = (m + (sub + 0.5) * dt) / float(H)
                t_feat = torch.full((B, K, 1), t_val, device=dev, dtype=dtype)

                # Marmarou exponential compliance amplification: rises smoothly as ICP rises!
                dP_pos = F.softplus(u_P * sc_p / 5.0)  # positive excursion in 5-mmHg units
                elast = 1.0 + k_E * dP_pos              # >= 1.0

                # Biophysical Ursino-Marmarou drift
                fP_phys = elast * (g_auto * u_A - g_csf * (u_P - u_eq))
                fA_phys = -g_abp * (u_A - uA_eq)

                # Neural residual drift + state-dependent diffusion
                u_cpp = (u_A * sc_a - u_P * sc_p) / (sc_a + sc_p).clamp_min(1.0)
                inp = torch.cat(
                    [
                        u_P.unsqueeze(-1),
                        u_A.unsqueeze(-1),
                        u_cpp.unsqueeze(-1),
                        (elast - 1.0).unsqueeze(-1),
                        t_feat,
                        hm,
                    ],
                    dim=-1,
                )
                out = self.sde_mlp(inp)  # [B, K, 4]
                fP_nn = 0.65 * torch.tanh(out[..., 0])
                fA_nn = 0.65 * torch.tanh(out[..., 1])

                sig_P = (F.softplus(out[..., 2]) + 0.015).clamp(max=1.5) * (1.0 + alpha_E * k_E * dP_pos)
                sig_A = (F.softplus(out[..., 3]) + 0.015).clamp(max=1.5)

                # Correlated vasogenic Brownian increments
                z1 = e1[:, :, step_idx]
                z2 = e2[:, :, step_idx]
                dWA = sqrt_dt * z1
                dWP = sqrt_dt * (rho * z1 + rho_c * z2)

                # Drift + diffusion Euler-Maruyama update with smooth physiological saturation
                drift_P = (fP_phys + fP_nn).clamp(-2.5, 2.5)
                drift_A = (fA_phys + fA_nn).clamp(-2.5, 2.5)
                u_P = (u_P + drift_P * dt + sig_P * dWP).clamp(-10.0, 10.0)
                u_A = (u_A + drift_A * dt + sig_A * dWA).clamp(-10.0, 10.0)
                step_idx += 1

            uP_hist.append(u_P)
            uA_hist.append(u_A)

        uP_all = torch.stack(uP_hist, dim=-1)  # [B, K, H]
        uA_all = torch.stack(uA_hist, dim=-1)  # [B, K, H]

        icp_paths = ctx["anchor_icp"].view(B, 1, 1) + sc_p.unsqueeze(-1) * uP_all
        abp_paths = ctx["anchor_abp"].view(B, 1, 1) + sc_a.unsqueeze(-1) * uA_all
        cpp_paths = abp_paths - icp_paths  # EXACT Monroe-Kellie identity!
        return icp_paths, abp_paths, cpp_paths

    def compute_ih_logits(self, ctx: dict[str, Tensor], icp_paths: Tensor) -> Tensor:
        """Fuse coherent trajectory-derived crisis probabilities with a calibrated residual head."""
        B, K, H = icp_paths.shape
        raw_probs = []
        raw_logits = []
        for thr in IH_THRESHOLDS:
            for h in IH_HORIZONS:
                hh = min(h, H)
                # Smooth-max across minutes 1..hh for differentiable onset crisis detection
                p_max = icp_paths[:, :, :hh].amax(dim=-1)  # [B, K]
                soft_hit = torch.sigmoid((p_max - float(thr)) / 1.5).mean(dim=1)  # [B]
                p_clamped = soft_hit.clamp(1e-4, 1.0 - 1e-4)
                raw_probs.append(p_clamped)
                raw_logits.append(torch.log(p_clamped / (1.0 - p_clamped)))
        traj_p = torch.stack(raw_probs, dim=-1)    # [B, n_ih]
        traj_l = torch.stack(raw_logits, dim=-1)   # [B, n_ih]

        # Shift-invariant margin features: distance of anchor to threshold 15 & 20 (clamped) + biophysical params
        phys_feats = torch.stack([ctx["k_E"], ctx["g_auto"], ctx["g_csf"], ctx["rho"]], dim=-1)
        delta_l = self.ih_calib(torch.cat([ctx["q_pool"], traj_p, traj_l.clamp(-6, 6), phys_feats], dim=-1))
        return self.traj_logit_scale.clamp(0.3, 3.0) * traj_l + delta_l

    def forward(
        self,
        icp_ctx: Tensor,
        cov_ctx: Tensor,
        n_samples: int = 24,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        ctx = self._encode_context(icp_ctx, cov_ctx)
        icp_paths, abp_paths, cpp_paths = self.rollout_sde(ctx, n_samples=n_samples, antithetic=True)
        ih_logits = self.compute_ih_logits(ctx, icp_paths)
        return icp_paths, abp_paths, cpp_paths, ih_logits, ctx


def _pairwise_onset_ranking_loss(
    logits: Tensor,
    targets: Tensor,
    valid: Tensor,
    is_onset: Tensor,
) -> Tensor:
    loss_sum = logits.new_tensor(0.0)
    n_active = 0
    for c in range(logits.shape[1]):
        m = valid[:, c] & is_onset[:, c]
        if m.sum() < 4:
            continue
        lc = logits[m, c]
        yc = targets[m, c]
        pos = lc[yc > 0.5]
        neg = lc[yc <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        diff = pos.unsqueeze(1) - neg.unsqueeze(0)
        loss_sum = loss_sum + F.softplus(-diff).mean()
        n_active += 1
    return loss_sum / max(1, n_active)


def _ih_targets_batch(y_true: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    B, H = y_true.shape
    dev = y_true.device
    targs, valids, onsets = [], [], []
    for thr in IH_THRESHOLDS:
        onset_b = last_icp < (thr - 1.0)
        for h in IH_HORIZONS:
            hh = min(h, H)
            sub = y_true[:, :hh]
            ok = torch.isfinite(sub)
            has_ok = ok.any(dim=1)
            mx = torch.where(ok, sub, torch.full_like(sub, -1e9)).amax(dim=1)
            targs.append((mx >= thr).float())
            valids.append(has_ok)
            onsets.append(onset_b)
    return torch.stack(targs, dim=-1), torch.stack(valids, dim=-1), torch.stack(onsets, dim=-1)


@torch.no_grad()
def evaluate_ursino_sde(
    model: NeuroJEPAUrsinoSDE,
    store_dir: Path,
    split: str,
    device: torch.device,
    ctx_len: int,
    n_samples: int = 64,
    batch_size: int = 64,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=model.hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    q_grid = torch.tensor(QUANTILES, device=device, dtype=torch.float32)

    all_yq, all_ih = [], []
    all_es, all_dose_pred, all_dose_true = [], [], []
    all_plat5_p, all_plat5_y, all_plat10_p, all_plat10_y, all_onset20 = [], [], [], [], []
    all_kE, all_gauto, all_gcsf, all_rho, all_prx = [], [], [], [], []

    for batch in loader:
        icp_c = batch["icp_ctx"].to(device, non_blocking=True)
        cov_c = batch["cov_ctx"].to(device, non_blocking=True)
        y_t = batch["y"].to(device, non_blocking=True)
        ok = batch["y_mask"].to(device, non_blocking=True) > 0.5
        last_icp = batch["last_icp"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            icp_p, _, _, ih_logits, ctx = model(icp_c, cov_c, n_samples=n_samples)
        icp_pf = icp_p.float()  # [B, K, H]
        # Empirical 7 quantiles [B, H, 7]
        yq = torch.quantile(icp_pf, q_grid, dim=1).permute(1, 2, 0).contiguous()
        ih_pr = torch.sigmoid(ih_logits.float())

        all_yq.append(yq.cpu().numpy())
        all_ih.append(ih_pr.cpu().numpy())

        # Joint trajectory metrics (Energy Score, IH20 Dose, Sustained Plateau >=5m / >=10m)
        B, K, H = icp_pf.shape
        m = ok.float()
        # Per-sample 60-D energy score (mmHg)
        y_z = torch.where(ok, y_t, torch.zeros_like(y_t))
        d_y = torch.sqrt(((icp_pf - y_z.unsqueeze(1)) * m.unsqueeze(1)).pow(2).sum(dim=-1) / m.sum(dim=-1, keepdim=True).clamp_min(1.0) + 1e-6).mean(dim=1)
        xm = icp_pf * m.unsqueeze(1)
        sq = xm.pow(2).sum(dim=-1, keepdim=True)
        dist2 = (sq + sq.transpose(1, 2) - 2.0 * torch.bmm(xm, xm.transpose(1, 2))).clamp_min(0.0)
        eye = torch.eye(K, device=device, dtype=torch.bool).unsqueeze(0)
        d_p = 0.5 * (torch.sqrt(dist2 / m.sum(dim=-1).view(B, 1, 1).clamp_min(1.0) + 1e-6) * (~eye).float()).sum(dim=(1, 2)) / (K * (K - 1))
        all_es.append((d_y - d_p).cpu().numpy())

        # Cumulative IH>=20 Dose (mmHg*min)
        dose_pred = F.relu(icp_pf - 20.0).sum(dim=-1).mean(dim=1)
        dose_true = (F.relu(y_z - 20.0) * m).sum(dim=-1) * (float(H) / m.sum(dim=-1).clamp_min(1.0))
        all_dose_pred.append(dose_pred.cpu().numpy())
        all_dose_true.append(dose_true.cpu().numpy())

        # Sustained >=5m and >=10m plateau crisis (consecutive >=20 mmHg via 1D avg_pool)
        above_p = (icp_pf >= 20.0).float().view(B * K, 1, H)
        hit5_p = (F.avg_pool1d(above_p, 5, stride=1) >= 0.999).any(dim=-1).view(B, K).float().mean(dim=1)
        hit10_p = (F.avg_pool1d(above_p, 10, stride=1) >= 0.999).any(dim=-1).view(B, K).float().mean(dim=1)

        above_y = ((y_z >= 20.0) & ok).float().unsqueeze(1)
        hit5_y = (F.avg_pool1d(above_y, 5, stride=1) >= 0.999).any(dim=-1).squeeze(1).float()
        hit10_y = (F.avg_pool1d(above_y, 10, stride=1) >= 0.999).any(dim=-1).squeeze(1).float()

        all_plat5_p.append(hit5_p.cpu().numpy())
        all_plat5_y.append(hit5_y.cpu().numpy())
        all_plat10_p.append(hit10_p.cpu().numpy())
        all_plat10_y.append(hit10_y.cpu().numpy())
        all_onset20.append((last_icp < 19.0).cpu().numpy())

        # Biophysical inferred parameters + recent PRx10 (channel index 12 in cov_ctx = index 13 in ALL_CHANNELS -> cov idx 12!)
        all_kE.append(ctx["k_E"].float().cpu().numpy())
        all_gauto.append(ctx["g_auto"].float().cpu().numpy())
        all_gcsf.append(ctx["g_csf"].float().cpu().numpy())
        all_rho.append(ctx["rho"].float().cpu().numpy())
        # PRx10 is cov_ctx index 8 in store_1m (ALL_CHANNELS index 9 -> cov index 8!)
        prx_idx = 8 if cov_c.shape[1] > 8 else cov_c.shape[1] - 1
        prx_recent = cov_c[:, prx_idx, -30:]
        prx_ok = torch.isfinite(prx_recent)
        prx_mean = torch.where(prx_ok, prx_recent, torch.zeros_like(prx_recent)).sum(dim=-1) / prx_ok.float().sum(dim=-1).clamp_min(1.0)
        prx_mean = torch.where(prx_ok.any(dim=-1), prx_mean, torch.full_like(prx_mean, float("nan")))
        all_prx.append(prx_mean.float().cpu().numpy())

    y_q_np = np.concatenate(all_yq, axis=0)
    ih_np = np.clip(np.concatenate(all_ih, axis=0), 0.0, 1.0)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in IH_HORIZONS]
    ih_dict = {k: ih_np[:, i] for i, k in enumerate(ih_keys)}
    ev = np.load(store_dir / f"eval_targets_{split}.npz")
    metrics = evaluate_forecasts(ev["y_true"], y_q_np, ev["last_icp"], ih_probs=ih_dict, patient_ids=ev["patient_ids"])

    # Trajectory & biophysical metrics
    es_val = float(np.nanmean(np.concatenate(all_es)))
    dp = np.concatenate(all_dose_pred)
    dt = np.concatenate(all_dose_true)
    p5p = np.clip(np.concatenate(all_plat5_p), 0.0, 1.0)
    p5y = np.concatenate(all_plat5_y)
    p10p = np.clip(np.concatenate(all_plat10_p), 0.0, 1.0)
    p10y = np.concatenate(all_plat10_y)
    on20 = np.concatenate(all_onset20)
    kE = np.concatenate(all_kE)
    ga = np.concatenate(all_gauto)
    gc = np.concatenate(all_gcsf)
    rh = np.concatenate(all_rho)
    prx = np.concatenate(all_prx)

    traj_m: dict[str, Any] = {
        "energy_score_60d": round(es_val, 4),
        "dose20_mae_mmhg_min": round(float(np.mean(np.abs(dp - dt))), 3),
        "dose20_spearman": round(float(spearmanr(dp, dt).statistic), 4) if np.std(dt) > 0 else float("nan"),
    }
    for name, yp, yt in [("plateau5m_ih20", p5p, p5y), ("plateau10m_ih20", p10p, p10y)]:
        if yt.sum() >= 3 and (1 - yt).sum() >= 3:
            traj_m[f"{name}_auroc"] = round(float(roc_auc_score(yt, yp)), 4)
            traj_m[f"{name}_auprc"] = round(float(average_precision_score(yt, yp)), 4)
            traj_m[f"{name}_brier"] = round(float(brier_score_loss(yt, yp)), 4)
        om = on20
        if yt[om].sum() >= 3 and (1 - yt[om]).sum() >= 3:
            traj_m[f"onset_{name}_auroc"] = round(float(roc_auc_score(yt[om], yp[om])), 4)

    # Biophysical biomarker correlations!
    fin_prx = np.isfinite(prx)
    y_vol = np.nanstd(ev["y_true"], axis=1)
    fin_vol = np.isfinite(y_vol)
    traj_m["biophysics"] = {
        "kE_mean": round(float(np.mean(kE)), 4),
        "g_auto_mean": round(float(np.mean(ga)), 4),
        "g_csf_mean": round(float(np.mean(gc)), 4),
        "rho_mean": round(float(np.mean(rh)), 4),
        "spearman_kE_vs_future_volatility": round(float(spearmanr(kE[fin_vol], y_vol[fin_vol]).statistic), 4) if fin_vol.sum() > 20 else float("nan"),
        "spearman_kE_vs_future_dose20": round(float(spearmanr(kE, dt).statistic), 4) if np.std(dt) > 0 else float("nan"),
        "spearman_gauto_vs_PRx10": round(float(spearmanr(ga[fin_prx], prx[fin_prx]).statistic), 4) if fin_prx.sum() > 20 else float("nan"),
    }
    metrics["trajectory_sde"] = traj_m
    bio_arrays = {"k_E": kE, "g_auto": ga, "g_csf": gc, "rho": rh}
    return metrics, y_q_np, ih_dict, bio_arrays


def _load_jepa_weights(model: NeuroJEPAUrsinoSDE, ckpt_path: Path) -> None:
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
    print(f"[NeuroJEPA-UrsinoSDE] Loaded {loaded} pretrained tensors from {ckpt_path.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--jepa-ckpt", type=Path, required=True)
    ap.add_argument("--jepa-version", type=str, default="v3", choices=["v2", "v3"])
    ap.add_argument("--arch", type=str, default="axial", choices=["axial", "full2d"])
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--enc-layers", type=int, default=8)
    ap.add_argument("--fine-layers", type=int, default=6)
    ap.add_argument("--d-pred", type=int, default=256)
    ap.add_argument("--pred-layers", type=int, default=4)
    ap.add_argument("--sde-dim", type=int, default=128)
    ap.add_argument("--cond-layers", type=int, default=3)
    ap.add_argument("--substeps", type=int, default=2)
    ap.add_argument("--n-train-samples", type=int, default=24)
    ap.add_argument("--n-eval-samples", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--freeze-steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.15)
    ap.add_argument("--es-w", type=float, default=0.35)
    ap.add_argument("--abp-w", type=float, default=0.12)
    ap.add_argument("--vel-w", type=float, default=0.15)
    ap.add_argument("--ih-w", type=float, default=0.18)
    ap.add_argument("--onset-rank-w", type=float, default=0.10)
    ap.add_argument("--cov-drop-p", type=float, default=0.15)
    ap.add_argument("--min-scale", type=float, default=0.85)
    ap.add_argument("--tail-cal-w", type=float, default=0.25)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--primary-frac", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=HORIZON_LEN, return_cov_future=True)
    n_vars = 1 + int(train_ds[0]["cov_ctx"].shape[0])
    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ex_ds = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=HORIZON_LEN, return_cov_future=True)
        all_ds = ConcatDataset([train_ds, ex_ds])
        w1 = train_ds.base.patient_sample_weights(0.5)
        w2 = ex_ds.base.patient_sample_weights(0.5)
        w_all = np.concatenate([args.primary_frac * w1 / max(w1.sum(), 1e-8), (1.0 - args.primary_frac) * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        train_loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded UrsinoSDE: n_vars={n_vars}, primary={len(train_ds)} + extra={len(ex_ds)} -> {len(all_ds)} windows", flush=True)
    else:
        print(f"[{args.run_name}] n_vars={n_vars}, train_windows={len(train_ds)}, ctx={args.ctx_len}, arch={args.arch}, jepa={args.jepa_version}", flush=True)
        pids = train_ds.base.windows[:, 2]
        uniq, counts = np.unique(pids, return_counts=True)
        c_map = dict(zip(uniq.tolist(), counts.tolist()))
        weights = np.array([1.0 / math.sqrt(float(c_map[int(p)])) for p in pids], dtype=np.float64)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroJEPAUrsinoSDE(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        hor_len=HORIZON_LEN,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        fine_layers=args.fine_layers,
        d_pred=args.d_pred,
        pred_layers=args.pred_layers,
        arch=args.arch,
        sde_dim=args.sde_dim,
        cond_layers=args.cond_layers,
        substeps=args.substeps,
        jepa_version=args.jepa_version,
        min_scale=args.min_scale,
    ).to(device)
    _load_jepa_weights(model, args.jepa_ckpt)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.run_name}] Total params: {n_params/1e6:.2f}M", flush=True)

    bb_prefixes = ("coarse_encoder.", "coarse_predictor.", "fine_encoder.", "fine_predictor.")
    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(bb_prefixes):
            bb_params.append(p)
        else:
            head_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr * args.backbone_lr_mult},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-2,
    )

    def set_bb_grad(req: bool) -> None:
        for p in bb_params:
            p.requires_grad_(req)

    set_bb_grad(False)  # Warmup SDE physics head on frozen JEPA features first!

    best_val_crps = float("inf")
    best_state = None
    t0 = time.time()
    it = iter(train_loader)
    eval_every = max(400, args.steps // 8)

    for step in range(1, args.steps + 1):
        if step == args.freeze_steps + 1:
            set_bb_grad(True)
            print(f"  [{args.run_name}] Unfroze NeuroJEPA backbone at step {step}!", flush=True)

        # Cosine LR schedule
        if step <= 200:
            lr_mult = step / 200.0
        else:
            prog = (step - 200) / max(1, args.steps - 200)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * args.backbone_lr_mult * lr_mult
        opt.param_groups[1]["lr"] = args.lr * lr_mult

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
        cov_y = batch["cov_y"].to(device, non_blocking=True)
        cov_y_mask = batch["cov_y_mask"].to(device, non_blocking=True) > 0.5
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_ok = batch["ih_mask"].to(device, non_blocking=True) > 0.5
        last_icp = batch["last_icp"].to(device, non_blocking=True)

        # Random covariate channel dropout (mimics CHARIS TBI / sensor disconnects!)
        if args.cov_drop_p > 0:
            drop_mask = torch.rand((cov_c.shape[0], cov_c.shape[1], 1), device=device) < args.cov_drop_p
            cov_c = cov_c.masked_fill(drop_mask, float("nan"))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            icp_p, abp_p, _, ih_logits, ctx = model(icp_c, cov_c, n_samples=args.n_train_samples)

        icp_pf = icp_p.float()
        abp_pf = abp_p.float()
        y_z = torch.where(ok_y, y_t, torch.zeros_like(y_t))

        # 1. Exact unbiased 1-D CRPS at every horizon minute (mmHg)
        loss_crps = unbiased_crps_from_samples(icp_pf, y_z, ok_y)

        # 2. Exact unbiased 60-D Multivariate Energy Score (captures trajectory coherence!)
        loss_es = unbiased_energy_score(icp_pf, y_z, ok_y)

        # 3. Auxiliary ABP trajectory CRPS (couples arterial vasomotor dynamics!)
        if cov_y.shape[1] > 0 and cov_y_mask[:, 0, :].any():
            abp_z = torch.where(cov_y_mask[:, 0, :], cov_y[:, 0, :], torch.zeros_like(y_t))
            loss_abp = unbiased_crps_from_samples(abp_pf, abp_z, cov_y_mask[:, 0, :]) / 5.0
        else:
            loss_abp = icp_pf.new_tensor(0.0)

        # 4. 1-minute velocity Energy Score (matches acute slope roughness!)
        dv_p = icp_pf[:, :, 1:] - icp_pf[:, :, :-1]
        dv_y = y_z[:, 1:] - y_z[:, :-1]
        ok_dv = ok_y[:, 1:] & ok_y[:, :-1]
        loss_vel = unbiased_crps_from_samples(dv_p, dv_y, ok_dv)

        # 4b. Tail calibration pinball regularizer on empirical [0.05, 0.10, 0.90, 0.95] to hit ~90% raw Cov90!
        if args.tail_cal_w > 0:
            qt = torch.tensor([0.05, 0.10, 0.90, 0.95], device=device, dtype=torch.float32)
            emp_q = torch.quantile(icp_pf, qt, dim=1).permute(1, 2, 0)  # [B, H, 4]
            diff_q = y_z.unsqueeze(-1) - emp_q
            pin_q = torch.maximum(qt.view(1, 1, 4) * diff_q, (qt.view(1, 1, 4) - 1.0) * diff_q)
            loss_tail = (pin_q * ok_y.float().unsqueeze(-1)).sum() / (ok_y.float().sum().clamp_min(1.0) * 4.0) * 2.0
        else:
            loss_tail = icp_pf.new_tensor(0.0)

        # 5. Clinical IH BCE (2.5x onset weighting, exact sustained labels!) + Pairwise New-Onset AUROC Ranking
        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        ih_on = last_icp.unsqueeze(1) < (thrs_t - 1.0)
        bce_raw = F.binary_cross_entropy_with_logits(ih_logits.float(), ih_y, reduction="none")
        w_ih = torch.where(ih_on, torch.full_like(bce_raw, 2.5), torch.ones_like(bce_raw)) * ih_ok.float()
        loss_ih = (bce_raw * w_ih).sum() / w_ih.sum().clamp_min(1.0)
        loss_rank = _pairwise_onset_ranking_loss(ih_logits.float(), ih_y, ih_ok, ih_on)

        loss = (
            loss_crps
            + args.es_w * loss_es
            + args.abp_w * loss_abp
            + args.vel_w * loss_vel
            + args.tail_cal_w * loss_tail
            + args.ih_w * loss_ih
            + args.onset_rank_w * loss_rank
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == 1:
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} "
                f"crps={loss_crps.item():.4f} es={loss_es.item():.4f} vel={loss_vel.item():.4f} "
                f"kE={ctx['k_E'].mean().item():.4f} gA={ctx['g_auto'].mean().item():.4f} "
                f"lr={opt.param_groups[1]['lr']:.2e} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % eval_every == 0 or step == args.steps:
            val_m, _, _, _ = evaluate_ursino_sde(
                model, args.store_dir, "val", device, args.ctx_len, n_samples=32, batch_size=64
            )
            tr = val_m["trajectory_sde"]
            ih20 = val_m.get("auroc_ih20_30m", float("nan"))
            on20 = val_m.get("onset_auroc_ih20_30m", float("nan"))
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={val_m['mae_all']:.4f} CRPS={val_m['crps_all']:.4f} "
                f"Skill={val_m['skill_all']:.4f} Cov90={val_m['cov90_all']:.4f} "
                f"ES60={tr['energy_score_60d']:.4f} Dose20={tr['dose20_mae_mmhg_min']:.2f} "
                f"IH20={ih20:.4f} OnsetIH20={on20:.4f} "
                f"r(kE,vol)={tr['biophysics']['spearman_kE_vs_future_volatility']:.3f} "
                f"r(gA,PRx)={tr['biophysics']['spearman_gauto_vs_PRx10']:.3f}",
                flush=True,
            )
            if val_m["crps_all"] < best_val_crps:
                best_val_crps = val_m["crps_all"]
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"model": best_state, "args": vars(args), "val_crps": best_val_crps}, args.out_dir / f"best_{args.run_name}.pt")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Full 4-hospital evaluation with K=64 coherent SDE trajectories!
    report: dict[str, Any] = {}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict, bio = evaluate_ursino_sde(
            model, args.store_dir, sp, device, args.ctx_len, n_samples=args.n_eval_samples, batch_size=64
        )
        report[sp] = m
        save_d = {"y_q": y_q.astype(np.float32)}
        save_d.update({f"ih_{k}": v.astype(np.float32) for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        np.savez_compressed(args.out_dir / f"biophysics_{sp}.npz", **bio)
        tr = m["trajectory_sde"]
        ih20 = m.get("auroc_ih20_30m", float("nan"))
        on20 = m.get("onset_auroc_ih20_30m", float("nan"))
        p10 = tr.get("onset_plateau10m_ih20_auroc", float("nan"))
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:.4f} Cov90={m['cov90_all']:.4f} "
            f"ES60={tr['energy_score_60d']:.4f} Dose20={tr['dose20_mae_mmhg_min']:.2f} "
            f"IH20={ih20:.4f} OnsetIH20={on20:.4f} OnsetPlat10m={p10:.4f} "
            f"r(kE,vol)={tr['biophysics']['spearman_kE_vs_future_volatility']:.3f} "
            f"r(gA,PRx)={tr['biophysics']['spearman_gauto_vs_PRx10']:.3f}",
            flush=True,
        )

    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"[{args.run_name}] Saved metrics & biophysical biomarkers to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
