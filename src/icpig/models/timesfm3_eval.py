"""Google Research TimesFM-3.0 (331M, google/timesfm-3.0-pytorch) Native Multivariate Zero-Shot & 6.7x Fine-Tuning.

Unlike TimesFM-2.5 (univariate), Google's TimesFM-3.0 is a 20-layer (d=1280, 16 heads) Stacked Mixing
Transformer with NATIVE Cross-Variate Attention, Linear Detrending, and CPM Iterative RevIN (output_patch_len=64,
covering our entire 60-minute clinical ICP horizon in a single non-autoregressive pass!).

Supports:
  1. --mode zeroshot : Pure zero-shot evaluation across all 4 hospitals (MIMIC-III, Barcelona EU, MIMIC-IV,
                       CHARIS Severe TBI) with either --cov-mode multivar (all 11 physiological channels!)
                       or --cov-mode univar (ICP only).
  2. --mode finetune : Full end-to-end differentiable Multivariate Joint Fine-Tuning on 6.7x expanded ICU data
                       (793,846 windows, balanced primary + extra sampling) with:
                       - Exact 9-quantile Pinball CRPS loss directly on TimesFM-3.0 native quantiles
                       - Lightweight Shift-Invariant Boundary + Tail Calibration head (exact q05..q95 & 6 IH heads)
                       - Pairwise New-Onset IH AUROC Ranking + Weighted BCE loss
                       - Auxiliary Future Hemodynamic Forecasting loss (ABPMean, CPP)
                       - Stochastic Covariate Dropout (cov_drop_p=0.18) for cross-hospital missing-sensor robustness
                       - Exponential Moving Average (EMA 0.994)
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import Q7_IDX, Q21_EXACT, RMSNorm
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timestral_models import RawICPWindowDataset

Q9_TENSOR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _add_timesfm_path(third_party_dir: str) -> None:
    p = str(Path(third_party_dir) / "timesfm" / "src")
    if p not in sys.path:
        sys.path.insert(0, p)


def _q9_to_q7(q9: Tensor) -> Tensor:
    """Convert TimesFM-3.0 9 quantiles [0.1..0.9] -> canonical 7 quantiles [0.05,0.10,0.25,0.50,0.75,0.90,0.95]."""
    q10 = q9[..., 0]
    q20 = q9[..., 1]
    q30 = q9[..., 2]
    q50 = q9[..., 4]
    q70 = q9[..., 6]
    q80 = q9[..., 7]
    q90 = q9[..., 8]
    q25 = 0.5 * (q20 + q30)
    q75 = 0.5 * (q70 + q80)
    # Gaussian tail extrapolation: (1.645 - 1.282) / (1.282 - 0.842) ≈ 0.825
    q05 = q10 - 0.825 * F.relu(q20 - q10)
    q95 = q90 + 0.825 * F.relu(q90 - q80)
    yq = torch.stack([q05, q10, q25, q50, q75, q90, q95], dim=-1)
    yq, _ = torch.sort(yq, dim=-1)
    return yq


def _ih_probs_from_quantiles(y_q: np.ndarray) -> np.ndarray:
    """Derive monotonic IH exceedance probabilities directly from 7-quantile trajectories [N, H, 7]."""
    N, H, _ = y_q.shape
    qs = np.array(QUANTILES, dtype=np.float32)
    out = []
    h_list = IH_HORIZONS if H == 60 else (30, 90, min(180, H))
    k_list = (3, 5, 5) if H == 60 else (6, 12, 18)
    for thr in IH_THRESHOLDS:
        for h, k_min in zip(h_list, k_list):
            hh = min(h, H)
            q_sub = y_q[:, :hh, :]
            p_step = np.zeros((N, hh), dtype=np.float32)
            p_step[thr <= q_sub[:, :, 0]] = 0.975
            p_step[thr >= q_sub[:, :, -1]] = 0.025
            for k in range(6):
                lo, hi = q_sub[:, :, k], q_sub[:, :, k + 1]
                in_bin = (thr > lo) & (thr < hi)
                if in_bin.any():
                    frac = (thr - lo[in_bin]) / np.maximum(hi[in_bin] - lo[in_bin], 1e-4)
                    cdf = qs[k] + frac * (qs[k + 1] - qs[k])
                    p_step[in_bin] = 1.0 - cdf
            km = min(k_min, hh)
            ps = np.sort(p_step, axis=1)
            out.append(ps[:, -km:].mean(axis=1))
    return np.clip(np.stack(out, axis=-1).astype(np.float32), 0.0, 1.0)


def _differentiable_timesfm3_decode(
    model: nn.Module,
    target: Tensor,
    horizon: int,
    past_only_covariates: Tensor | None = None,
    target_mask: Tensor | None = None,
    past_only_mask: Tensor | None = None,
) -> Tensor:
    """Exact differentiable version of TimesFM3Torch.decode (preserving gradients through the entire 331M stack!).

    Args:
      target: [B, 1, L] float32 (NaN allowed; masked via target_mask)
      past_only_covariates: [B, C, L] float32 or None
      target_mask: [B, 1, L] bool (True = MISSING/MASKED!)
      past_only_mask: [B, C, L] bool (True = MISSING/MASKED!)
    Returns:
      horizon_logits: [B, 1+C, horizon, 9] float32 in raw physical units!
    """
    from timesfm3.torch import util as tfm3_util

    device = target.device
    batch_size, num_target, context = target.shape

    ctx_padding = (model.input_patch_len - (context % model.input_patch_len)) % model.input_patch_len
    if ctx_padding > 0:
        target = F.pad(target, (ctx_padding, 0))
        if target_mask is not None:
            target_mask = F.pad(target_mask, (ctx_padding, 0), value=True)
        if past_only_covariates is not None:
            past_only_covariates = F.pad(past_only_covariates, (ctx_padding, 0))
        if past_only_mask is not None:
            past_only_mask = F.pad(past_only_mask, (ctx_padding, 0), value=True)
        context = context + ctx_padding

    mask = torch.zeros(batch_size, context, dtype=torch.bool, device=device)
    if ctx_padding > 0:
        mask[:, :ctx_padding] = True

    if model.use_stitching:
        extract_len = model._stitching_extract_len
        overlap = extract_len - model.input_patch_len
        num_forecast_patches = max(math.ceil((horizon - overlap) / model.input_patch_len), 1)
        num_horizon_patches = num_forecast_patches + model.rolls - 1
        padded_horizon = num_horizon_patches * model.input_patch_len
    else:
        hor_padding = (-horizon) % model.output_patch_len
        padded_horizon = horizon + hor_padding
        num_horizon_patches = padded_horizon // model.input_patch_len
    num_context_patches = context // model.input_patch_len

    if target_mask is None:
        target_mask = ~torch.isfinite(target)
    target_mask = target_mask | mask.unsqueeze(1)
    target_clean = torch.where(target_mask, torch.zeros_like(target), torch.nan_to_num(target, nan=0.0))

    all_ctx_vals = [target_clean]
    all_ctx_masks = [target_mask]
    num_past_only = 0
    if past_only_covariates is not None and past_only_covariates.shape[1] > 0:
        num_past_only = past_only_covariates.shape[1]
        if past_only_mask is None:
            past_only_mask = ~torch.isfinite(past_only_covariates)
        pm = past_only_mask | mask.unsqueeze(1)
        pc = torch.where(pm, torch.zeros_like(past_only_covariates), torch.nan_to_num(past_only_covariates, nan=0.0))
        all_ctx_vals.append(pc)
        all_ctx_masks.append(pm)

    ctx_vals = torch.cat(all_ctx_vals, dim=1)   # [B, V, L]
    ctx_masks = torch.cat(all_ctx_masks, dim=1) # [B, V, L]

    # Exact linear detrending in fp32 (matches TimesFM3Torch.decode exactly)
    if model.use_linear_detrending:
        with torch.amp.autocast("cuda", enabled=False):
            cv32 = ctx_vals.float()
            t_ctx = torch.arange(-(context - 1), 1, dtype=torch.float32, device=device)
            t_norm = (t_ctx / float(context))[None, None, :]
            valid = ~ctx_masks
            n_v = valid.float().sum(dim=-1, keepdim=True)
            sum_t = torch.where(valid, t_norm, 0.0).sum(dim=-1, keepdim=True)
            sum_t2 = torch.where(valid, t_norm ** 2, 0.0).sum(dim=-1, keepdim=True)
            sum_y = torch.where(valid, cv32, 0.0).sum(dim=-1, keepdim=True)
            sum_ty = torch.where(valid, t_norm * cv32, 0.0).sum(dim=-1, keepdim=True)
            det = n_v * sum_t2 - sum_t ** 2
            safe_det = torch.where(det.abs() < 1e-8, 1.0, det)
            m_trend = torch.where(det.abs() < 1e-8, 0.0, (n_v * sum_ty - sum_t * sum_y) / safe_det)
            c_trend = torch.where(
                det.abs() < 1e-8,
                torch.where(n_v > 0, sum_y / torch.clamp_min(n_v, 1.0), 0.0),
                (sum_y - m_trend * sum_t) / torch.clamp_min(n_v, 1.0),
            )
            cv_det = cv32 - (m_trend * t_norm + c_trend)
            mean_y = sum_y / torch.clamp_min(n_v, 1.0)
            sum_y2 = torch.where(valid, cv32 ** 2, 0.0).sum(dim=-1, keepdim=True)
            std_orig = torch.sqrt(torch.clamp_min(sum_y2 / torch.clamp_min(n_v, 1.0) - mean_y ** 2, 0.0))
            sum_yd = torch.where(valid, cv_det, 0.0).sum(dim=-1, keepdim=True)
            mean_yd = sum_yd / torch.clamp_min(n_v, 1.0)
            sum_yd2 = torch.where(valid, cv_det ** 2, 0.0).sum(dim=-1, keepdim=True)
            std_det = torch.sqrt(torch.clamp_min(sum_yd2 / torch.clamp_min(n_v, 1.0) - mean_yd ** 2, 0.0))
            apply_detrend = (std_det < model.linear_detrending_threshold * std_orig) & (n_v >= 16)
            ctx_vals = torch.where(apply_detrend, cv_det, cv32).to(ctx_vals.dtype)
    else:
        num_v = ctx_vals.shape[1]
        m_trend = torch.zeros((batch_size, num_v, 1), dtype=torch.float32, device=device)
        c_trend = torch.zeros((batch_size, num_v, 1), dtype=torch.float32, device=device)
        apply_detrend = torch.zeros((batch_size, num_v, 1), dtype=torch.bool, device=device)

    ctx_vals = torch.where(ctx_masks, torch.zeros_like(ctx_vals), ctx_vals)

    num_variates = ctx_vals.shape[1]
    hor_vals = torch.zeros(batch_size, num_variates, padded_horizon, device=device, dtype=ctx_vals.dtype)
    hor_masks = torch.ones(batch_size, num_variates, padded_horizon, dtype=torch.bool, device=device)

    all_vals = torch.cat([ctx_vals, hor_vals], dim=-1)
    all_masks = torch.cat([ctx_masks, hor_masks], dim=-1)

    patch_is_target = torch.ones(
        (batch_size, num_variates, num_context_patches + num_horizon_patches),
        dtype=torch.bool,
        device=device,
    )
    values_bvnp = all_vals.reshape(batch_size, num_variates, -1, model.input_patch_len)
    masks_bvnp = all_masks.reshape(batch_size, num_variates, -1, model.input_patch_len)

    horizon_cpm_mask = torch.zeros(batch_size, num_context_patches + num_horizon_patches, dtype=torch.bool, device=device)
    horizon_cpm_mask[:, num_context_patches:] = True
    freeze_after = num_context_patches - 1 if model.use_frozen_running_stats else None

    forward_out = model.forward(
        {"values": values_bvnp, "masks": masks_bvnp, "patch_is_target": patch_is_target},
        freeze_after=freeze_after,
        patch_cpm_mask=horizon_cpm_mask,
        return_aux_outputs=False,
    )
    logits = forward_out["logits"]  # [B, V, N_p, out_p, 9]

    if model.use_stitching:
        extract_len = model._stitching_extract_len
        overlap = extract_len - model.input_patch_len
        num_forecast_patches = max(math.ceil((horizon - overlap) / model.input_patch_len), 1)
        forecast_indices = torch.arange(num_forecast_patches, device=device) + (num_context_patches - 1)
        patch_preds = logits[:, :, forecast_indices, :extract_len, :]
        horizon_logits = tfm3_util.stitch_patches(patch_preds, model.input_patch_len)[:, :, :horizon, :]
    else:
        num_forecast_chunks = padded_horizon // model.output_patch_len
        forecast_indices = torch.arange(num_forecast_chunks, device=device) * model.rolls + (num_context_patches - 1)
        forecast_logits = logits[:, :, forecast_indices, :, :]
        horizon_logits = forecast_logits.reshape(batch_size, num_variates, -1, model.num_quantiles)[:, :, :horizon, :]

    horizon_logits = horizon_logits.float()
    if model.use_linear_detrending:
        t_forecast = torch.arange(1, horizon + 1, dtype=torch.float32, device=device)
        t_f_norm = t_forecast / float(context)
        trend_f = m_trend[:, :, 0, None] * t_f_norm[None, None, :] + c_trend[:, :, 0, None]
        trend_f = torch.where(apply_detrend[:, :, 0, None], trend_f, 0.0)
        horizon_logits = horizon_logits + trend_f[:, :, :, None]

    return horizon_logits  # [B, V, H, 9]


class TimesFM3MultivarForecaster(nn.Module):
    """End-to-end differentiable Google TimesFM-3.0 (331M) + Shift-Invariant Boundary & Calibration Refinement."""

    def __init__(
        self,
        backbone: nn.Module,
        n_vars: int,
        hor_len: int = HORIZON_LEN,
        recent_len: int = 128,
        d_refine: int = 256,
        min_scale: float = 0.85,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_vars = n_vars
        self.hor_len = hor_len
        self.recent_len = recent_len
        self.min_scale = min_scale

        # Strictly shift-invariant causal boundary convnet on last 128m at 1m raw resolution
        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)

        # Refine TimesFM-3.0's 9 native quantiles (normalized relative to last_icp/scale) into 21 exact quantiles!
        self.step_fuse = nn.Sequential(
            nn.Linear(d_refine + 9 + 2, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.step_fuse[-1].weight)
        nn.init.zeros_(self.step_fuse[-1].bias)

        # Clinical IH early-warning head (6 binary crisis targets) using both TimesFM-3.0 trajectory features & boundary
        self.ih_head = nn.Sequential(
            nn.Linear(d_refine + 9 * 3 + 4, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 6),
        )
        self.register_buffer("q21_base_idx", torch.tensor([0, 2, 5, 10, 15, 18, 20], dtype=torch.long))
        # Linear interpolation matrix from 9 TimesFM quantiles [0.1..0.9] -> 21 exact quantiles [0.05..0.95]
        q9 = np.array(Q9_TENSOR, dtype=np.float32)
        q21 = np.array(Q21_EXACT, dtype=np.float32)
        W = np.zeros((9, 21), dtype=np.float32)
        for j, q in enumerate(q21):
            if q <= q9[0]:
                # extrapolate q05 from q10 - 0.825*(q20-q10)
                slope = (q9[0] - q) / (q9[1] - q9[0]) * 0.825
                W[0, j] = 1.0 + slope
                W[1, j] = -slope
            elif q >= q9[-1]:
                slope = (q - q9[-1]) / (q9[-1] - q9[-2]) * 0.825
                W[-1, j] = 1.0 + slope
                W[-2, j] = -slope
            else:
                k = int(np.searchsorted(q9, q) - 1)
                k = max(0, min(7, k))
                frac = (q - q9[k]) / (q9[k + 1] - q9[k])
                W[k, j] = 1.0 - frac
                W[k + 1, j] = frac
        self.register_buffer("W_q9_to_q21", torch.from_numpy(W))

    def _compute_anchor_scale(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        """Compute strictly causal per-channel anchor [B, V] and robust scale [B, V]."""
        B, L = icp_ctx.shape
        S = min(256, L)
        icp_s = icp_ctx[:, -S:]
        ok_s = torch.isfinite(icp_s)
        d_s = torch.where(ok_s, icp_s - last_icp[:, None], torch.zeros_like(icp_s))
        cnt = ok_s.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        icp_scale = torch.sqrt((d_s ** 2).sum(dim=1, keepdim=True) / cnt + 1e-4).clamp(min=self.min_scale, max=25.0)

        anc_list = [last_icp[:, None]]
        sc_list = [icp_scale]
        if cov_ctx is not None and cov_ctx.shape[1] > 0:
            cov_s = cov_ctx[:, :, -S:]
            ok_c = torch.isfinite(cov_s)
            c_clean = torch.where(ok_c, cov_s, torch.zeros_like(cov_s))
            c_cnt = ok_c.float().sum(dim=-1).clamp_min(1.0)
            c_mean = c_clean.sum(dim=-1) / c_cnt
            c_var = ((torch.where(ok_c, cov_s - c_mean.unsqueeze(-1), torch.zeros_like(cov_s))) ** 2).sum(dim=-1) / c_cnt
            c_std = torch.sqrt(c_var + 1e-4).clamp(min=1.0, max=100.0)
            anc_list.append(c_mean)
            sc_list.append(c_std)
        return torch.cat(anc_list, dim=1), torch.cat(sc_list, dim=1)

    def forward(
        self,
        icp_ctx: Tensor,
        cov_ctx: Tensor,
        last_icp: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, L = icp_ctx.shape
        target = icp_ctx.unsqueeze(1)  # [B, 1, L]
        t_mask = ~torch.isfinite(target)

        c_mask = ~torch.isfinite(cov_ctx)
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=icp_ctx.device) < cov_drop_p
            c_mask = c_mask | drop

        # 1. Native 331M TimesFM-3.0 multivariate forward (all 11 channels!)
        tfm_q9_all = _differentiable_timesfm3_decode(
            self.backbone,
            target=target,
            horizon=self.hor_len,
            past_only_covariates=cov_ctx,
            target_mask=t_mask,
            past_only_mask=c_mask,
        )  # [B, 1+C, H, 9]
        tfm_icp_q9 = tfm_q9_all[:, 0, :, :]  # [B, H, 9] in mmHg

        # 2. Shift-invariant causal boundary refinement
        anchor, scale_loc = self._compute_anchor_scale(icp_ctx, cov_ctx, last_icp)
        scale = scale_loc[:, :1]  # [B, 1] ICP causal scale
        cov_masked = torch.where(c_mask, torch.full_like(cov_ctx, float("nan")), cov_ctx)
        mem_tok, b_q_delta = self.boundary_net(icp_ctx, cov_masked, anchor, scale_loc)  # [B, 8, d_ref], [B, H, 21]
        b_glob = mem_tok.mean(dim=1)  # [B, d_ref]

        # Normalize TimesFM-3.0 q9 relative to last_icp & scale (strictly shift-invariant!)
        tfm_rel_q9 = ((tfm_icp_q9 - last_icp[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        base_q21_rel = torch.matmul(tfm_rel_q9, self.W_q9_to_q21)  # [B, H, 21]

        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=icp_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)
        delta_q21 = self.step_fuse(torch.cat([b_step, tfm_rel_q9, t_pos, log_sc], dim=-1)) + b_q_delta

        q21_rel = base_q21_rel + delta_q21
        q21 = last_icp[:, None, None] + scale[:, :, None] * q21_rel
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, Q7_IDX]

        # 3. Clinical IH Early-Warning Head (uses raw mmHg distance to 15/20 thresholds + trajectory summaries)
        h_s = min(15, self.hor_len)
        h_m = min(30, self.hor_len)
        s1 = tfm_icp_q9[:, :h_s, :].amax(dim=1) - 20.0
        s2 = tfm_icp_q9[:, :h_m, :].amax(dim=1) - 20.0
        s3 = tfm_icp_q9.amax(dim=1) - 20.0
        anc_feats = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (tfm_icp_q9[:, :, 4].amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([b_glob, s1 / 5.0, s2 / 5.0, s3 / 5.0, anc_feats], dim=-1))

        return {
            "q21": q21_sorted,
            "q7": q7,
            "tfm_icp_q9": tfm_icp_q9,
            "tfm_cov_q9": tfm_q9_all[:, 1:, :, :],
            "cov_kept": (~c_mask).any(dim=-1),  # [B, C] True iff channel not dropped/all-missing
            "ih_logits": ih_logits,
        }


def _pinball_loss(pred: Tensor, target: Tensor, mask: Tensor, qs: Tensor) -> Tensor:
    # pred: [B, H, Q], target: [B, H], mask: [B, H], qs: [Q]
    err = target.unsqueeze(-1) - pred
    loss = torch.maximum(qs * err, (qs - 1.0) * err)
    w = mask.unsqueeze(-1)
    return (loss * w).sum() / w.sum().clamp_min(1.0) / pred.shape[-1]


def _pairwise_onset_rank_loss(logits: Tensor, targets: Tensor, mask: Tensor, last_icp: Tensor) -> Tensor:
    """Pairwise soft-AUC margin ranking loss focused on new-onset IH windows (last_icp < thr - 1)."""
    losses = []
    pos = 0
    for thr in IH_THRESHOLDS:
        onset_gate = last_icp < (thr - 1.0)
        for _ in IH_HORIZONS:
            ok = (mask[:, pos] > 0.5) & onset_gate
            if ok.sum() >= 4:
                y = targets[ok, pos]
                s = logits[ok, pos]
                pos_s = s[y > 0.5]
                neg_s = s[y <= 0.5]
                if len(pos_s) > 0 and len(neg_s) > 0:
                    diff = pos_s[:, None] - neg_s[None, :]
                    losses.append(F.softplus(-diff + 0.5).mean())
            pos += 1
    if not losses:
        return logits.new_zeros(())
    return torch.stack(losses).mean()


@torch.no_grad()
def run_zeroshot(args: argparse.Namespace, device: torch.device) -> None:
    _add_timesfm_path(args.third_party_dir)
    import timesfm

    print(f"[{args.run_name}] Loading Google TimesFM-3.0 from {args.hf_repo} (cov_mode={args.cov_mode})...", flush=True)
    model = timesfm.TimesFM3Torch.from_pretrained(args.hf_repo).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] Loaded TimesFM-3.0 ({n_params:.2f}M params)!", flush=True)

    report: dict[str, Any] = {"tag": args.run_name, "arch": "timesfm3_zs", "ctx_len": args.ctx_len}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        t0 = time.time()
        ds = RawICPWindowDataset(args.store_dir, split=sp, ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        all_yq = []
        for batch in loader:
            icp = batch["icp_ctx"].to(device=device, dtype=torch.float32)  # [B, L]
            t_mask = ~torch.isfinite(icp).unsqueeze(1)
            target = torch.nan_to_num(icp, nan=0.0).unsqueeze(1)
            if args.cov_mode == "multivar":
                cov = batch["cov_ctx"].to(device=device, dtype=torch.float32)
                c_mask = ~torch.isfinite(cov)
                cov_clean = torch.nan_to_num(cov, nan=0.0)
            else:
                cov_clean, c_mask = None, None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.decode(
                    target=target,
                    horizon=args.hor_len,
                    past_only_covariates=cov_clean,
                    target_mask=t_mask,
                    past_only_mask=c_mask,
                )  # [B, V, H, 9]
            q7 = _q9_to_q7(out[:, 0, :args.hor_len, :].float())
            all_yq.append(q7.cpu().numpy())

        y_q_np = np.concatenate(all_yq, axis=0).astype(np.float32)
        ih_np = _ih_probs_from_quantiles(y_q_np)
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if y_q.shape[1] == 60 else (5, 15, 30))]
        ih_dict = {k: ih_np[:, i] for i, k in enumerate(ih_keys)}
        ev = np.load(args.store_dir / f"eval_targets_{sp}.npz")
        m = evaluate_forecasts(ev["y_true"], y_q_np, ev["last_icp"], ev["patient_ids"], ih_probs=ih_dict)
        report[sp] = m
        save_d = {"y_q": y_q_np}
        save_d.update({f"ih_{k}": v.astype(np.float32) for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        print(
            f"  [ZS {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} "
            f"IH20={m.get('auroc_ih20_30m', 0):.4f} OnsetIH20={m.get('onset_auroc_ih20_30m', 0):.4f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"[{args.run_name}] Saved metrics to {args.out_dir}", flush=True)


@torch.no_grad()
def _eval_ft_split(
    model: TimesFM3MultivarForecaster,
    store_dir: Path,
    split: str,
    ctx_len: int,
    hor_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    all_q7, all_ih, ys, licps, pids = [], [], [], [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(device)
        cov = batch["cov_ctx"].to(device)
        last_icp = batch["last_icp"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=0.0)
        all_q7.append(out["q7"].float().cpu().numpy())
        all_ih.append(torch.sigmoid(out["ih_logits"]).float().cpu().numpy())
        ym = batch["y_mask"].numpy().astype(bool)
        ys.append(np.where(ym, batch["y"].numpy(), np.nan))
        licps.append(batch["last_icp"].numpy())
        pids.append(batch["pid"].numpy())
    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    y_true = np.concatenate(ys, axis=0).astype(np.float32)
    last_icp_np = np.concatenate(licps, axis=0).astype(np.float32)
    pids_np = np.concatenate(pids, axis=0)
    ih_dict: dict[str, np.ndarray] = {}
    if y_q.shape[1] in (60, 180):
        ih_head_p = np.clip(np.concatenate(all_ih, axis=0).astype(np.float32), 0.0, 1.0)
        ih_traj_p = _ih_probs_from_quantiles(y_q)
        ih_blend = np.clip(0.65 * ih_head_p + 0.35 * ih_traj_p, 0.0, 1.0)
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if y_q.shape[1] == 60 else (5, 15, 30))]
        ih_dict = {k: ih_blend[:, i] for i, k in enumerate(ih_keys)}
    m = evaluate_forecasts(y_true, y_q, last_icp_np, pids_np, ih_probs=ih_dict or None)
    return m, y_q, ih_dict


def run_finetune(args: argparse.Namespace, device: torch.device) -> None:
    _add_timesfm_path(args.third_party_dir)
    import timesfm

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ds_tr_main = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
    n_vars = 1 + ds_tr_main[0]["cov_ctx"].shape[0]
    aux_pos = list(ds_tr_main.aux_cov_pos)

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_tr_extra = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
        # 45% primary (preserves EU Barcelona + MIMIC-III balance) / 55% extra (837 new MIMIC-III stays)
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
        print(f"[{args.run_name}] 6.7x EXPANDED FT! primary={len(ds_tr_main)} + extra={len(ds_tr_extra)} -> total={len(ds_tr)} windows, aux_pos={aux_pos}", flush=True)
    else:
        ds_tr = ds_tr_main
        pids_main = ds_tr_main.base.windows[:, 2]
        _, cnts_m = np.unique(pids_main, return_counts=True)
        pid_to_cnt_m = dict(zip(np.unique(pids_main), cnts_m))
        weights = np.array([1.0 / max(1, pid_to_cnt_m[p]) for p in pids_main], dtype=np.float64)
        weights /= weights.sum()
        print(f"[{args.run_name}] Standard FT! n_train={len(ds_tr)}, aux_pos={aux_pos}", flush=True)

    sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch_size + args.batch_size * 4, replacement=True)
    tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    backbone = timesfm.TimesFM3Torch.from_pretrained(args.hf_repo)
    model = TimesFM3MultivarForecaster(
        backbone=backbone,
        n_vars=n_vars,
        hor_len=args.hor_len,
        recent_len=128,
        d_refine=256,
        min_scale=0.85,
    ).to(device)
    total_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] TimesFM-3.0 Multivar Forecaster params={total_p:.2f}M (V={n_vars}, L={args.ctx_len}, H={args.hor_len})", flush=True)

    # Start with backbone frozen for warmup steps to align refinement & IH heads cleanly
    for p in model.backbone.parameters():
        p.requires_grad = False

    from ..optim.muon import build_optimizer

    head_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")]
    bb_named = [(n, p) for n, p in model.named_parameters() if n.startswith("backbone.")]
    opt = build_optimizer(
        [
            {"named_params": head_named, "lr": args.head_lr, "weight_decay": 1e-2, "group_tag": "head"},
            {"named_params": bb_named, "lr": args.lr, "weight_decay": 1e-2, "group_tag": "bb"},
        ],
        optimizer_name=args.optimizer,
        weight_decay=1e-2,
        betas=(0.9, 0.95),
        muon_lr_mult=args.muon_lr_mult,
        tag=args.run_name,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    q21_t = torch.tensor(Q21_EXACT, device=device, dtype=torch.float32)
    q9_t = torch.tensor(Q9_TENSOR, device=device, dtype=torch.float32)

    best_val_crps = float("inf")
    best_state = None
    t0 = time.time()
    it = iter(tr_loader)

    for step in range(1, args.steps + 1):
        if step == args.freeze_steps + 1:
            if args.train_last_layers > 0:
                n_tot = len(model.backbone.transformer_stack.layers)
                for idx, layer in enumerate(model.backbone.transformer_stack.layers):
                    if idx >= n_tot - args.train_last_layers:
                        for p in layer.parameters():
                            p.requires_grad = True
                for p in model.backbone.output_head.parameters():
                    p.requires_grad = True
                print(f"  [{args.run_name}] Unfroze last {args.train_last_layers}/{n_tot} TimesFM-3.0 layers + output_head at step {step}!", flush=True)
            else:
                for p in model.backbone.parameters():
                    p.requires_grad = True
                print(f"  [{args.run_name}] Unfroze ALL 331M TimesFM-3.0 backbone params at step {step}!", flush=True)

        # Cosine LR schedule with warmup
        warm = max(1, min(300, args.steps // 10))
        if step <= warm:
            mult = step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = (args.lr * mult) if pg.get("group_tag") == "bb" else (args.head_lr * mult)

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

        # Exact Pinball CRPS losses in fp32
        loss_q21 = 2.0 * _pinball_loss(out["q21"].float(), y, ym, q21_t)
        loss_tfm9 = 2.0 * _pinball_loss(out["tfm_icp_q9"].float(), y, ym, q9_t)

        # Auxiliary hemodynamic covariate forecasting (ABPMean & CPP)
        loss_aux = y.new_zeros(())
        if args.aux_cov_w > 0.0 and aux_pos and "cov_y" in batch:
            cov_y = batch["cov_y"].to(device, non_blocking=True)
            cov_ym = batch["cov_y_mask"].to(device, non_blocking=True)
            aux_losses = []
            for ap in aux_pos:
                if ap < out["tfm_cov_q9"].shape[1]:
                    # Scale-normalized pinball ONLY on windows where channel ap was observed & not dropped!
                    c_pred = out["tfm_cov_q9"][:, ap, :, :].float() / 5.0
                    c_true = cov_y[:, ap, :] / 5.0
                    c_mask = cov_ym[:, ap, :] * out["cov_kept"][:, ap:ap+1].float()
                    if c_mask.sum() > 10:
                        aux_losses.append(2.0 * _pinball_loss(c_pred, c_true, c_mask, q9_t))
            if aux_losses:
                loss_aux = torch.stack(aux_losses).mean()

        # Weighted BCE + Pairwise New-Onset IH AUROC Ranking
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

        loss = loss_q21 + 0.35 * loss_tfm9 + args.aux_cov_w * loss_aux + 0.25 * loss_ih + 0.25 * loss_rank
        if not torch.isfinite(loss):
            print(f"  [{args.run_name}] WARN non-finite loss at step {step}, skipping!", flush=True)
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # EMA update
        ema_d = args.ema if step > args.freeze_steps else 0.98
        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.lerp_(mp, 1.0 - ema_d)

        if step % 200 == 0 or step == 1:
            bb_lr = next((pg["lr"] for pg in opt.param_groups if pg.get("group_tag") == "bb"), opt.param_groups[0]["lr"])
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} "
                f"q21={loss_q21.item():.4f} tfm9={loss_tfm9.item():.4f} aux={loss_aux.item():.4f} "
                f"ih={loss_ih.item():.4f} lr={bb_lr:.2e} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            m_val, _, _ = _eval_ft_split(ema_model, args.store_dir, "val", args.ctx_len, args.hor_len, args.eval_batch_size, device)
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={m_val['mae_all']:.4f} CRPS={m_val['crps_all']:.4f} "
                f"Skill={m_val['skill_all']:+.4f} Cov90={m_val['cov90_all']:.4f} "
                f"IH20={m_val.get('auroc_ih20_30m', 0):.4f} OnsetIH20={m_val.get('onset_auroc_ih20_30m', 0):.4f}",
                flush=True,
            )
            if m_val["crps_all"] < best_val_crps:
                best_val_crps = m_val["crps_all"]
                best_state = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}

    if best_state is not None:
        ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save(best_state, args.out_dir / f"best_{args.run_name}.pt")

    report: dict[str, Any] = {
        "tag": args.run_name,
        "arch": "timesfm3_mvft",
        "ctx_len": args.ctx_len,
        "optimizer": args.optimizer,
        "muon_lr_mult": args.muon_lr_mult,
    }
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = _eval_ft_split(ema_model, args.store_dir, sp, args.ctx_len, args.hor_len, args.eval_batch_size, device)
        report[sp] = m
        save_d = {"y_q": y_q}
        save_d.update({f"ih_{k}": v.astype(np.float32) for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} "
            f"IH20={m.get('auroc_ih20_30m', 0):.4f} OnsetIH20={m.get('onset_auroc_ih20_30m', 0):.4f}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"[{args.run_name}] Complete! Best val CRPS={best_val_crps:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--hf-repo", type=str, default="google/timesfm-3.0-pytorch")
    ap.add_argument(
        "--third-party-dir",
        type=str,
        default=os.environ.get("ICPIG_THIRD_PARTY_DIR", "./third_party"),
    )
    ap.add_argument("--mode", choices=["zeroshot", "finetune"], required=True)
    ap.add_argument("--cov-mode", choices=["multivar", "univar"], default="multivar")
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--hor-len", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--freeze-steps", type=int, default=300)
    ap.add_argument("--train-last-layers", type=int, default=0, help="0 = full 331M FT; >0 = last K transformer layers")
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=2.0e-4)
    ap.add_argument("--ema", type=float, default=0.994)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--aux-cov-w", type=float, default=0.15)
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--muon-lr-mult", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "zeroshot":
        run_zeroshot(args, device)
    else:
        run_finetune(args, device)


if __name__ == "__main__":
    main()
