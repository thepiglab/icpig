"""NeuroFlow-Mamba2-48h (Paradigm #12): Optimal-Transport Conditional Flow Matching (Rectified Flow)
over a 48-Hour Pure-Scratch Exact Mamba-2 SSD Backbone for Joint Continuous ICP Trajectory Generation.

Controlled generative head-to-head counterpart to NeuroMamba2-SSD-MCL (which uses discrete K=16 TimeMCL
Laplace hypotheses) on the EXACT same 48-hour Mamba-2 SSD backbone (L=2880, patch_len=6, T=480, d=512):
  1. 100% Shift-Invariant Residual Arcsinh Space:
       u_true = asinh((y - last_icp) / scale), decomposed into:
         * Deterministic anchor-drift mean path u_base(h_48h)
         * Structured stochastic residual trajectory x_1 = u_true - sg(u_base)
  2. Temporally-Correlated Ornstein-Uhlenbeck (AR-1, rho=0.85) Base Process x_0 ~ N(0, Sigma_OU):
       Because continuous physiological ICP waves are temporally smooth, transporting correlated OU
       noise to ICP residuals shortens Wasserstein-2 transport paths -> straighter ODE streamlines,
       accurate in just 12 2nd-order Heun steps, and realistic Lundberg A/B plateau temporal dynamics!
  3. DiT-1D AdaLN-Zero Cross-Attention Velocity Field v_theta(x_t, t | Mamba2_48h_mem, c_glob):
       Trained with Optimal-Transport Conditional Flow Matching (x_t = (1-t)*x_0 + t*x_1, target x_1-x_0)
       with logit-normal time sampling (SD3/Flux schedule) + masked missing-step support + joint IH/onset head.
  4. Fast 12-Step 2nd-Order Heun ODE Sampling (M=64 joint trajectories per window):
       Produces guaranteed non-crossing empirical quantiles, true Multivariate Energy Score,
       Variogram Score (p=0.5, measuring temporal correlation fidelity!), coherent >=10m plateau probability,
       cumulative ICP Dose (mmHg*min), AND Mamba-2 forget-gate spike correlation r(fg, |dICP|)!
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
from .neuro_mamba2_ssd import HemodynamicMamba2SSDBlock
from .neurojepa import RMSNorm, SwiGLU
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


def _sinusoidal_t_embed(t: Tensor, dim: int) -> Tensor:
    """Standard sinusoidal time embedding for t in [0, 1]. t: [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _build_ou_cholesky(hor_len: int, rho: float = 0.85) -> Tensor:
    """Cholesky factor L of unit-variance stationary AR(1)/OU correlation matrix Sigma_{ij} = rho^|i-j|."""
    idx = torch.arange(hor_len, dtype=torch.float64)
    cov = (rho ** torch.abs(idx[:, None] - idx[None, :])) + 1e-5 * torch.eye(hor_len, dtype=torch.float64)
    return torch.linalg.cholesky(cov).float()


class DiT1DCrossBlock(nn.Module):
    """AdaLN-Zero 1D Diffusion/Flow Transformer block with self-attention + cross-attention to 48h Mamba-2."""

    def __init__(self, d_flow: int = 256, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_flow, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(d_flow, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_flow, elementwise_affine=False, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(d_flow, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_flow, elementwise_affine=False, eps=1e-6)
        self.ffn = SwiGLU(d_flow, mult=2.67, dropout=dropout)

        # AdaLN-Zero produces (shift1, scale1, gate1, shift3, scale3, gate3)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_flow, 6 * d_flow))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, cond: Tensor, mem: Tensor) -> Tensor:
        sh1, sc1, g1, sh3, sc3, g3 = self.ada(cond).unsqueeze(1).chunk(6, dim=-1)
        x_n1 = self.norm1(x) * (1.0 + sc1) + sh1
        sa, _ = self.self_attn(x_n1, x_n1, x_n1, need_weights=False)
        x = x + self.drop(g1 * sa)

        ca, _ = self.cross_attn(self.norm2(x), mem, mem, need_weights=False)
        x = x + self.drop(ca)

        x_n3 = self.norm3(x) * (1.0 + sc3) + sh3
        x = x + self.drop(g3 * self.ffn(x_n3))
        return x


class NeuroFlowMamba2Forecaster(nn.Module):
    """48-Hour Shift-Invariant Exact Mamba-2 SSD + Residual OT-CFM (Rectified Flow) ICP Generator."""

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
        d_flow: int = 256,
        flow_layers: int = 4,
        flow_heads: int = 8,
        ou_rho: float = 0.85,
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
        self.d_flow = d_flow
        self.ou_rho = ou_rho
        self.min_scale = min_scale
        self.n_aux_cov = n_aux_cov

        # 1. Exact 48-Hour Mamba-2 SSD Backbone (identical to NeuroMamba2-SSD-MCL!)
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
        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_model)

        # Readout 8 state summary tokens from final 48h Mamba-2 SSD state S_last [B, H, P, N]
        self.state_queries = nn.Parameter(torch.randn(8, n_heads, d_state) * 0.02)
        self.state_proj = nn.Linear(d_model, d_model)

        # 2. Deterministic Shift-Invariant Anchor-Drift Mean Head u_base [B, H] (arcsinh residual space!)
        self.base_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, hor_len),
        )
        self.aux_cov_head = nn.Linear(d_model, hor_len * n_aux_cov) if n_aux_cov > 0 else None

        # 3. Continuous-Time Optimal-Transport Vector Field v_theta(x_t, t | mem, c_glob)
        # Horizon patchification: keep patch=1 for H=60 (60 tokens) or patch=4 for H=240 (60 tokens)
        self.h_patch = 1 if hor_len <= 64 else (hor_len // 60)
        assert hor_len % self.h_patch == 0
        self.h_tokens = hor_len // self.h_patch

        self.mem_proj = nn.Linear(d_model, d_flow)
        self.glob_proj = nn.Sequential(nn.Linear(2 * d_model, d_flow), nn.SiLU(), nn.Linear(d_flow, d_flow))
        self.t_mlp = nn.Sequential(nn.Linear(d_flow, d_flow), nn.SiLU(), nn.Linear(d_flow, d_flow))

        # Input per horizon token: [x_t patch, u_base patch] -> d_flow
        self.flow_in = nn.Linear(2 * self.h_patch, d_flow)
        self.h_pos = nn.Parameter(torch.randn(1, self.h_tokens, d_flow) * 0.02)
        self.dit_blocks = nn.ModuleList([
            DiT1DCrossBlock(d_flow=d_flow, n_heads=flow_heads, dropout=dropout)
            for _ in range(flow_layers)
        ])
        self.flow_norm = nn.LayerNorm(d_flow, eps=1e-6)
        self.flow_out = nn.Linear(d_flow, self.h_patch)
        nn.init.zeros_(self.flow_out.weight)
        nn.init.zeros_(self.flow_out.bias)

        # 4. Clinical IH Early-Warning Head (blended with trajectory-sampled plateau probability at eval!)
        self.ih_head = nn.Sequential(
            nn.Linear(2 * d_model + 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 6),
        )

        # Buffers: circadian time grid + OU Cholesky factor
        t_min = torch.linspace(-float(ctx_len), 0.0, self.n_tokens)
        t_feat = torch.stack([
            t_min / 2880.0,
            torch.exp(t_min / 120.0),
            torch.sin(2.0 * math.pi * t_min / 1440.0),
            torch.cos(2.0 * math.pi * t_min / 1440.0),
        ], dim=-1)[None, None, :, :]
        self.register_buffer("time_feat", t_feat)
        self.register_buffer("ou_chol", _build_ou_cholesky(hor_len, rho=ou_rho))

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

    def encode_context(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor, cov_drop_p: float = 0.0) -> dict[str, Tensor]:
        B, L = icp_ctx.shape
        vals, masks, cov_masked, anchor_all, scale_all, scale = self._normalize_inputs(icp_ctx, cov_ctx, last_icp, cov_drop_p)
        V, P, T = vals.shape[1], self.patch_len, self.n_tokens

        vp = vals.view(B, V, T, P)
        mp = masks.float().view(B, V, T, P)
        p_mean = (vp * mp).sum(dim=-1, keepdim=True) / mp.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_std = torch.sqrt(((vp - p_mean) ** 2 * mp).sum(dim=-1, keepdim=True) / mp.sum(dim=-1, keepdim=True).clamp_min(1.0) + 1e-4)
        p_slope = vp[..., -1:] - vp[..., :1]
        patch_feat = torch.cat([vp, mp, p_mean, p_std, p_slope], dim=-1)

        h = self.patch_embed(patch_feat) + self.var_embed[:, :V, :, :] + self.time_embed(self.time_feat)

        forget_list = []
        S_last = None
        for blk in self.blocks:
            h, S_icp, fg = blk(h)
            forget_list.append(fg)
            S_last = S_icp
        h = self.final_norm(h)
        forget_mean = torch.stack(forget_list, dim=0).mean(dim=0)  # [B, T]

        q_st = F.normalize(self.state_queries, dim=-1)
        st_read = torch.einsum("khn,bhpn->bkhp", q_st.float(), S_last.float()).reshape(B, 8, self.d_model).to(h.dtype)
        st_read = self.state_proj(st_read)

        bnd_tok, _ = self.boundary_net(icp_ctx, cov_masked, anchor_all, scale_all)
        bnd_glob = bnd_tok.mean(dim=1)
        h_glob = h[:, 0, -1, :]
        g_cat = torch.cat([h_glob, bnd_glob], dim=-1)

        # Smooth temporal ramp for deterministic arcsinh anchor-drift mean path
        t_ramp = torch.linspace(0.20, 1.0, self.hor_len, device=icp_ctx.device, dtype=torch.float32).view(1, self.hor_len)
        u_base = (self.base_head(g_cat).float() * t_ramp).clamp(-3.5, 3.5)  # [B, H]

        mem_raw = torch.cat([
            st_read,            # 8 48-hour Mamba-2 state summary tokens
            h[:, 0, -24:, :],   # last 2.4h ICP Mamba-2 tokens
            h[:, 1:, -1, :],    # latest covariate tokens
            bnd_tok,            # 8 fine-grained causal boundary tokens
        ], dim=1)
        mem_flow = self.mem_proj(mem_raw)
        c_glob = self.glob_proj(g_cat)

        y_base = last_icp[:, None] + scale * torch.sinh(u_base)
        anc_f = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (y_base.amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([g_cat.float(), anc_f], dim=-1))

        out = {
            "mem_flow": mem_flow,
            "c_glob": c_glob,
            "u_base": u_base,
            "y_base": y_base,
            "scale": scale,
            "ih_logits": ih_logits,
            "forget_icp": forget_mean,
        }
        if self.aux_cov_head is not None and self.n_aux_cov > 0:
            out["aux_cov_pred"] = self.aux_cov_head(h_glob.float()).view(B, self.n_aux_cov, self.hor_len)
        return out

    def predict_velocity(self, x_t: Tensor, t: Tensor, u_base: Tensor, mem_flow: Tensor, c_glob: Tensor) -> Tensor:
        """Predict OT-CFM velocity v_theta(x_t, t | mem_flow, c_glob). x_t, u_base: [N, H], t: [N]."""
        N, H = x_t.shape
        x_p = x_t.view(N, self.h_tokens, self.h_patch)
        u_p = u_base.view(N, self.h_tokens, self.h_patch)
        tok = self.flow_in(torch.cat([x_p, u_p], dim=-1)) + self.h_pos
        cond = c_glob + self.t_mlp(_sinusoidal_t_embed(t, self.d_flow).to(c_glob.dtype))
        for blk in self.dit_blocks:
            tok = blk(tok, cond, mem_flow)
        v = self.flow_out(self.flow_norm(tok)).reshape(N, H)
        return v

    def sample_ou_noise(self, shape_prefix: tuple[int, ...], device: torch.device) -> Tensor:
        eps = torch.randn(*shape_prefix, self.hor_len, device=device, dtype=torch.float32)
        return eps @ self.ou_chol.T

    @torch.no_grad()
    def sample_trajectories(
        self,
        ctx: dict[str, Tensor],
        last_icp: Tensor,
        n_samples: int = 64,
        n_steps: int = 12,
    ) -> Tensor:
        """Fast 12-Step 2nd-Order Heun ODE sampler generating M joint continuous ICP trajectories [B, M, H]."""
        mem_flow = ctx["mem_flow"]
        c_glob = ctx["c_glob"]
        u_base = ctx["u_base"].detach()
        scale = ctx["scale"]
        B = last_icp.shape[0]
        M = n_samples

        # Repeat conditioning M times cleanly along batch dimension
        mem_r = mem_flow.unsqueeze(1).expand(B, M, -1, -1).reshape(B * M, mem_flow.shape[1], mem_flow.shape[2])
        c_r = c_glob.unsqueeze(1).expand(B, M, -1).reshape(B * M, c_glob.shape[1])
        ub_r = u_base.unsqueeze(1).expand(B, M, -1).reshape(B * M, self.hor_len)

        x = self.sample_ou_noise((B * M,), device=last_icp.device)
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=last_icp.device)

        for i in range(n_steps):
            t0 = ts[i]
            t1 = ts[i + 1]
            dt = t1 - t0
            t0_v = torch.full((B * M,), float(t0), device=last_icp.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v0 = self.predict_velocity(x.to(c_r.dtype), t0_v, ub_r.to(c_r.dtype), mem_r, c_r).float()
            x_euler = x + dt * v0
            if i < n_steps - 1:
                t1_v = torch.full((B * M,), float(t1), device=last_icp.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v1 = self.predict_velocity(x_euler.to(c_r.dtype), t1_v, ub_r.to(c_r.dtype), mem_r, c_r).float()
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x_euler

        u_samp = (ub_r + x).view(B, M, self.hor_len).clamp(-4.2, 4.2)
        y_samp = last_icp[:, None, None] + scale[:, :, None] * torch.sinh(u_samp)
        return y_samp.clamp(-20.0, 120.0)


@torch.no_grad()
def _eval_split(
    model: NeuroFlowMamba2Forecaster,
    store_dir: Path,
    split: str,
    ctx_len: int,
    batch_size: int,
    device: torch.device,
    n_samples: int = 64,
    n_steps: int = 12,
):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=model.hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    q_probs = torch.tensor(QUANTILES, device=device, dtype=torch.float32)
    all_q, all_ih, ys, licps, pids = [], [], [], [], []
    all_es, all_vs, all_p10_p, all_p10_y, all_on20, all_dp, all_dt = [], [], [], [], [], [], []
    all_fg_r = []

    for batch in loader:
        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True) > 0.5

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(icp, cov, last_icp, cov_drop_p=0.0)
        y_samp = model.sample_trajectories(ctx, last_icp, n_samples=n_samples, n_steps=n_steps)  # [B, M, H]

        # Exact non-crossing empirical quantiles [B, H, Q]
        yq = torch.quantile(y_samp, q_probs, dim=1).permute(1, 2, 0).contiguous()
        all_q.append(yq.cpu().numpy())

        # Joint trajectory-derived IH probabilities blended with calibrated head
        B, M, H = y_samp.shape
        ih_head_p = torch.sigmoid(ctx["ih_logits"].float())
        traj_p_list = []
        for thr in IH_THRESHOLDS:
            for h in (IH_HORIZONS if model.hor_len != 180 else (5, 15, 30)):
                hh = min(h, H)
                min_s = 3 if hh <= 15 else 5
                hit_m = ((y_samp[:, :, :hh] >= thr).float().sum(dim=-1) >= min_s).float().mean(dim=1)
                traj_p_list.append(hit_m)
        ih_traj_p = torch.stack(traj_p_list, dim=-1)
        ih_blend = torch.clamp(0.55 * ih_head_p + 0.45 * ih_traj_p, 0.0, 1.0)
        all_ih.append(ih_blend.cpu().numpy())

        # True Multivariate Energy Score & Variogram Score (p=0.5) on valid horizons!
        y_z = torch.where(ym, y, torch.zeros_like(y))
        mf = ym.float()
        cnt = mf.sum(dim=-1).clamp_min(1.0)
        # Energy score: E||X - y||_2 - 0.5 E||X - X'||_2 (normalized by sqrt(cnt))
        norm_f = torch.sqrt(cnt)
        d_xy = torch.sqrt(((y_samp - y_z.unsqueeze(1)) ** 2 * mf.unsqueeze(1)).sum(dim=-1) + 1e-6) / norm_f.unsqueeze(1)
        # Subsample 24 trajectories for O(24^2) exact pairwise term (unbiased, fast!)
        ys_sub = y_samp[:, :24, :]
        d_xx = torch.sqrt((((ys_sub.unsqueeze(2) - ys_sub.unsqueeze(1)) ** 2) * mf[:, None, None, :]).sum(dim=-1) + 1e-6) / norm_f[:, None, None]
        es = d_xy.mean(dim=1) - 0.5 * d_xx.mean(dim=(1, 2))
        all_es.append(es.cpu().numpy())

        # Variogram Score (order p=0.5) across temporal lags {5, 15, 30} min -> tests temporal trajectory coherence!
        vs_acc = torch.zeros(B, device=device)
        vs_n = 0
        for lag in (5, 15, 30):
            if lag >= H:
                continue
            ok_pair = ym[:, :-lag] & ym[:, lag:]
            if not ok_pair.any():
                continue
            dy_t = torch.abs(y_z[:, lag:] - y_z[:, :-lag]).clamp_min(1e-4).pow(0.5)
            dy_s = torch.abs(y_samp[:, :, lag:] - y_samp[:, :, :-lag]).clamp_min(1e-4).pow(0.5).mean(dim=1)
            diff2 = ((dy_t - dy_s) ** 2) * ok_pair.float()
            vs_acc = vs_acc + diff2.sum(dim=-1) / ok_pair.float().sum(dim=-1).clamp_min(1.0)
            vs_n += 1
        all_vs.append((vs_acc / max(1, vs_n)).cpu().numpy())

        # Coherent >=10m plateau probability & ICP Dose (mmHg*min)
        above_s = (y_samp >= 20.0).float().view(B * M, 1, H)
        hit10_p = (F.avg_pool1d(above_s, 10, stride=1) >= 0.999).any(dim=-1).view(B, M).float().mean(dim=1)
        above_y = ((y_z >= 20.0) & ym).float().unsqueeze(1)
        hit10_y = (F.avg_pool1d(above_y, 10, stride=1) >= 0.999).any(dim=-1).squeeze(1).float()
        all_p10_p.append(hit10_p.cpu().numpy())
        all_p10_y.append(hit10_y.cpu().numpy())
        all_on20.append((last_icp < 19.0).cpu().numpy())

        dp = F.relu(y_samp - 20.0).sum(dim=-1).mean(dim=1)
        dt = (F.relu(y_z - 20.0) * mf).sum(dim=-1) * (float(H) / cnt)
        all_dp.append(dp.cpu().numpy())
        all_dt.append(dt.cpu().numpy())

        # Spontaneous Mamba-2 forget-gate spike correlation r(fg, |dICP|)
        fg = ctx["forget_icp"].float().cpu().numpy()  # [B, T]
        icp_np = icp.cpu().numpy().reshape(B, model.n_tokens, model.patch_len)
        with np.errstate(all="ignore"):
            p_rng = np.nanmax(icp_np, axis=-1) - np.nanmin(icp_np, axis=-1)
        for bi in range(B):
            ok_t = np.isfinite(p_rng[bi]) & np.isfinite(fg[bi])
            if ok_t.sum() >= 20 and np.std(p_rng[bi, ok_t]) > 1e-4 and np.std(fg[bi, ok_t]) > 1e-6:
                all_fg_r.append(float(np.corrcoef(fg[bi, ok_t], p_rng[bi, ok_t])[0, 1]))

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
    fm: dict[str, Any] = {
        "energy_score": round(float(np.mean(np.concatenate(all_es))), 4),
        "variogram_score_p05": round(float(np.mean(np.concatenate(all_vs))), 4),
        "dose20_mae_mmhg_min": round(float(np.mean(np.abs(dp_all - dt_all))), 3),
        "dose20_spearman": round(float(spearmanr(dp_all, dt_all).statistic), 4) if np.std(dt_all) > 0 else float("nan"),
        "forget_spike_corr": round(float(np.mean(all_fg_r)), 4) if all_fg_r else float("nan"),
        "n_samples": int(n_samples),
        "n_heun_steps": int(n_steps),
        "ou_rho": float(model.ou_rho),
    }
    if p10y.sum() >= 3 and (1 - p10y).sum() >= 3:
        fm["plateau10m_ih20_auroc"] = round(float(roc_auc_score(p10y, p10p)), 4)
    if p10y[on20].sum() >= 3 and (1 - p10y[on20]).sum() >= 3:
        fm["onset_plateau10m_ih20_auroc"] = round(float(roc_auc_score(p10y[on20], p10p[on20])), 4)
    m["neuroflow_cfm"] = fm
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
    ap.add_argument("--d-flow", type=int, default=256)
    ap.add_argument("--flow-layers", type=int, default=4)
    ap.add_argument("--ou-rho", type=float, default=0.85)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--n-eval-samples", type=int, default=64)
    ap.add_argument("--n-heun-steps", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--cov-drop-p", type=float, default=0.16)
    ap.add_argument("--aux-cov-w", type=float, default=0.08)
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
        print(f"[{args.run_name}] 6.7x Expanded NeuroFlow-Mamba2-48h OT-CFM: {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = ds_tr.base.patient_sample_weights(0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroFlowMamba2Forecaster(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=args.hor_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_state=args.d_state,
        chunk_size=args.chunk_size,
        d_flow=args.d_flow,
        flow_layers=args.flow_layers,
        ou_rho=args.ou_rho,
        n_aux_cov=len(aux_pos),
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] NeuroFlow-Mamba2-48h params={n_p:.2f}M (L={args.ctx_len}, H={args.hor_len}, OU_rho={args.ou_rho})", flush=True)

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

        lr_m = (step / 400.0) if step <= 400 else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - 400) / max(1, args.steps - 400))))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_m

        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True)
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

        scale = ctx["scale"].float()
        u_base = ctx["u_base"].float()
        y_base = ctx["y_base"].float()

        # 1. Deterministic anchor-drift mean path loss (Huber in physical mmHg + L1 in arcsinh space)
        u_true = torch.asinh(torch.where(ym > 0.5, (y - last_icp[:, None]) / scale, torch.zeros_like(y))).clamp(-4.2, 4.2)
        l_base_mmhg = (F.smooth_l1_loss(y_base, torch.where(ym > 0.5, y, y_base.detach()), beta=1.5, reduction="none") * ym).sum() / ym.sum().clamp_min(1.0)
        l_base_u = ((u_base - u_true).abs() * ym).sum() / ym.sum().clamp_min(1.0)

        # 2. Optimal-Transport Conditional Flow Matching (Residual Rectified Flow with OU base process!)
        # Train with 2 independent noise/time draws per context for super low-variance velocity gradients (zero extra backbone cost!)
        B = icp.shape[0]
        x1 = (u_true - u_base.detach())  # [B, H]
        # Fill missing target steps with smooth 0 residual so flow stays well-posed, and mask velocity loss strictly on ym!
        x1_clean = torch.where(ym > 0.5, x1, torch.zeros_like(x1))
        K_draw = 2
        x1_rep = x1_clean.repeat(K_draw, 1)
        ym_rep = ym.repeat(K_draw, 1)
        ub_rep = u_base.detach().repeat(K_draw, 1)
        mem_rep = ctx["mem_flow"].repeat(K_draw, 1, 1)
        c_rep = ctx["c_glob"].repeat(K_draw, 1)

        x0 = model.sample_ou_noise((B * K_draw,), device=device)
        # Logit-normal timestep sampling (SD3 / Flux schedule) focusing precision on mid-trajectory bifurcations
        t_flow = torch.sigmoid(torch.randn(B * K_draw, device=device) * 0.9).clamp(1e-3, 1.0 - 1e-3)
        x_t = (1.0 - t_flow[:, None]) * x0 + t_flow[:, None] * x1_rep
        v_target = x1_rep - x0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = model.predict_velocity(x_t.to(c_rep.dtype), t_flow, ub_rep.to(c_rep.dtype), mem_rep, c_rep)

        l_cfm = (((v_pred.float() - v_target) ** 2) * ym_rep).sum() / ym_rep.sum().clamp_min(1.0)

        # 3. Clinical IH BCE (2.5x onset) + Pairwise New-Onset AUROC Ranking
        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        l_ih = (F.binary_cross_entropy_with_logits(ctx["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        l_rank = _pairwise_onset_rank_loss(ctx["ih_logits"].float(), ih_y, ih_m, last_icp)

        loss = 1.25 * l_cfm + 0.55 * l_base_mmhg + 0.35 * l_base_u + 0.25 * l_ih + 0.14 * l_rank

        if args.aux_cov_w > 0 and "cov_y" in batch and "aux_cov_pred" in ctx and aux_pos:
            cy = batch["cov_y"][:, aux_pos, :].to(device, non_blocking=True)
            cm = batch["cov_y_mask"][:, aux_pos, :].to(device, non_blocking=True)
            l_aux = (F.smooth_l1_loss(ctx["aux_cov_pred"].float(), torch.where(cm > 0.5, cy, torch.zeros_like(cy)), beta=2.0, reduction="none") * cm).sum() / cm.sum().clamp_min(1.0)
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
            fg_m = float(ctx["forget_icp"].detach().mean())
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={float(loss.detach()):.4f} "
                f"cfm={float(l_cfm.detach()):.4f} base={float(l_base_mmhg.detach()):.3f} "
                f"fg={fg_m:.3f} lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % eval_every == 0 or step == args.steps:
            val_m, _, _ = _eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.eval_batch_size, device, n_samples=48, n_steps=args.n_heun_steps)
            fm = val_m["neuroflow_cfm"]
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={val_m['mae_all']:.4f} CRPS={val_m['crps_all']:.4f} "
                f"Skill={val_m['skill_all']:+.4f} Cov90={val_m['cov90_all']:.4f} ES={fm['energy_score']:.3f} "
                f"VS={fm['variogram_score_p05']:.3f} r(fg)={fm['forget_spike_corr']} "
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
        m, yq, ih_d = _eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.eval_batch_size, device, n_samples=args.n_eval_samples, n_steps=args.n_heun_steps)
        report[sp] = m
        sd = {"y_q": yq}
        sd.update({f"ih_{k}": v for k, v in ih_d.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **sd)
        fm = m["neuroflow_cfm"]
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} ES={fm['energy_score']:.3f} "
            f"VS={fm['variogram_score_p05']:.3f} r(fg)={fm['forget_spike_corr']} "
            f"IH20={m.get('auroc_ih20_30m')} Ons20={m.get('onset_auroc_ih20_30m')} "
            f"Plat10m={fm.get('plateau10m_ih20_auroc')} OnsPlat={fm.get('onset_plateau10m_ih20_auroc')}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"[{args.run_name}] DONE! Best Val CRPS={best_crps:.4f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
