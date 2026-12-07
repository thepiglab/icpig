"""Datadog Toto-2.0-313M (Datadog/Toto-2.0-313m, Apache-2.0) Native Multivariate Zero-Shot & 6.7x Fine-Tuning.

Datadog's Toto-2.0-313M is a 24-layer (d_model=1024, 16 heads) u-μP-scaled VariateTime Transformer Decoder
with alternating Temporal + Cross-Variate Factorized Attention, PatchedCausalStdScaler + asinh compression,
and a QuantileKnotsOutputHead — currently #1 SOTA on BOOM, GIFT-Eval, and TIME!

Supports:
  1. --mode zeroshot : Pure zero-shot evaluation of all 11 physiological channels (ICP + ABP, CPP, HR, SpO2, PRx...)
                       across all 4 hospitals (MIMIC-III, Barcelona EU, MIMIC-IV, CHARIS Severe TBI).
  2. --mode finetune : Full end-to-end differentiable single-pass Multivariate Joint Fine-Tuning of Toto-2.0-313M
                       on our 6.7x expanded Neuro-ICU corpus (793,846 windows, balanced primary + extra) with:
                       - Exact 9-quantile Pinball CRPS loss on Toto-2.0's native quantile knots
                       - Lightweight Shift-Invariant Boundary + 21-Quantile Calibration Head + Clinical IH Onset Head
                       - Auxiliary Future Hemodynamic Forecasting (ABPMean, CPP)
                       - Stochastic Covariate Dropout (cov_drop_p=0.18) + EMA (0.994)
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import Q7_IDX, Q21_EXACT
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import Q9_TENSOR, _ih_probs_from_quantiles, _pairwise_onset_rank_loss, _pinball_loss, _q9_to_q7
from .timestral_models import RawICPWindowDataset


def _import_toto2(third_party_dir: str):
    """Import Toto2Model cleanly without requiring heavy GluonTS optional wrapper deps."""
    tp = Path(third_party_dir) / "toto"
    for sub in (tp / "toto2", tp / "dd_unit_scaling"):
        s = str(sub)
        if s not in sys.path:
            sys.path.insert(0, s)

    # Stub unused gluonts imports referenced only by Toto2GluonTSModel
    for mod_name in (
        "gluonts",
        "gluonts.model",
        "gluonts.model.forecast_generator",
        "gluonts.torch",
        "gluonts.transform",
        "gluonts.transform.feature",
        "gluonts.transform.split",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            for attr in (
                "QuantileForecastGenerator",
                "PyTorchPredictor",
                "AddObservedValuesIndicator",
                "AsNumpyArray",
                "ExpandDimArray",
                "TestSplitSampler",
                "Transformation",
                "DummyValueImputation",
                "MissingValueImputation",
                "InstanceSplitter",
                "TFTInstanceSplitter",
            ):
                setattr(m, attr, type(attr, (object,), {}))
            sys.modules[mod_name] = m

    from toto2 import Toto2Model  # type: ignore

    return Toto2Model


def _ffill_batch_2d(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal forward-fill along time axis for [B, V, L]. Leading NaNs become 0 (masked False)."""
    obs = np.isfinite(vals)
    out = np.zeros_like(vals, dtype=np.float32)
    B, V, L = vals.shape
    t_idx = np.arange(L, dtype=np.int32)
    for b in range(B):
        for v in range(V):
            ok = obs[b, v]
            if not ok.any():
                continue
            row = vals[b, v]
            first = int(np.argmax(ok))
            idx = np.where(ok, t_idx, 0)
            np.maximum.accumulate(idx, out=idx)
            filled = row[idx]
            if first > 0:
                filled[:first] = 0.0
            out[b, v] = filled
    return out, obs


def _differentiable_toto2_forecast(
    model: nn.Module,
    target: Tensor,
    target_mask: Tensor,
    series_ids: Tensor,
    horizon: int,
) -> Tensor:
    """Single-pass end-to-end differentiable forward matching Toto2Model.forecast (when decode_block_size=0).

    Args:
      target: [B, V, L] float32 (forward-filled, leading NaNs=0)
      target_mask: [B, V, L] bool (True = OBSERVED!)
      series_ids: [B, V] long (same group id -> cross-variate attention; -1 -> excluded!)
    Returns:
      quantiles_real: [B, V, horizon, 9] float32 in raw physical units!
    """
    patch_size = model.config.patch_size
    num_patches = math.ceil(horizon / patch_size)  # 2 patches = 64 min for H=60
    nop = model.config.num_output_patches
    initial_len = target.shape[-1]
    initial_patches = initial_len // patch_size
    pred_len = num_patches * patch_size
    device = target.device

    # Build full_target and full_mask cleanly: only mark final ctx patch True for channels with >=1 observed point
    has_obs = target_mask.any(dim=-1, keepdim=True)  # [B, V, 1]
    last_patch_mask = torch.where(
        has_obs.expand(-1, -1, patch_size),
        torch.ones(target_mask.shape[:-1] + (patch_size,), device=device, dtype=torch.bool),
        torch.zeros(target_mask.shape[:-1] + (patch_size,), device=device, dtype=torch.bool),
    )
    full_target = torch.cat(
        [target, torch.zeros(target.shape[:-1] + (pred_len,), device=device, dtype=target.dtype)],
        dim=-1,
    )
    full_mask = torch.cat(
        [
            target_mask[..., :-patch_size],
            last_patch_mask,
            torch.zeros(target_mask.shape[:-1] + (pred_len,), device=device, dtype=torch.bool),
        ],
        dim=-1,
    )

    # Causal scaler (fp32 for numeric stability)
    with torch.amp.autocast("cuda", enabled=False):
        _, static_loc, static_scale = model.scaler(full_target.float(), full_mask)
        static_scale = static_scale.clamp_min(1e-4)

        raw_ctx = (full_target[..., :initial_len].float() - static_loc[..., :initial_len]) / static_scale[..., :initial_len]
        scaled_ctx = torch.where(full_mask[..., :initial_len], raw_ctx, torch.zeros_like(raw_ctx)).asinh()

        raw_pred = (full_target[..., initial_len:].float() - static_loc[..., initial_len:]) / static_scale[..., initial_len:]
        scaled_pred = torch.where(full_mask[..., initial_len:], raw_pred, torch.zeros_like(raw_pred)).asinh()

    ctx_x = model._embed_patches(scaled_ctx.to(target.dtype), full_mask[..., :initial_len], patch_size)
    pred_x = model._embed_patches(scaled_pred.to(target.dtype), full_mask[..., initial_len:], patch_size)
    combined_x = torch.cat([ctx_x, pred_x], dim=-2)  # [B, V, initial_patches + num_patches, D]

    # Group IDs for cross-variate attention (completely unobserved patches/channels get -1)
    gids = repeat(series_ids, "b v -> b v s", s=initial_patches + num_patches).clone()
    ctx_patch_obs = reduce(full_mask[..., :initial_len], "b v (s p) -> b v s", "sum", p=patch_size)
    gids[..., :initial_patches][ctx_patch_obs == 0] = -1
    gids[~has_obs.expand(-1, -1, initial_patches + num_patches)] = -1

    x_out = model.transformer(combined_x, group_ids=gids, has_missing_values=True)
    pred_out = x_out[..., -(num_patches + 1) : -1, :]  # [B, V, num_patches, D]
    block_q = model.output_head(pred_out, q=None)[..., ::nop, :]  # [9, B, V, num_patches, patch_size]

    with torch.amp.autocast("cuda", enabled=False):
        loc = rearrange(static_loc[..., initial_len:], "b v (s p) -> b v s p", p=patch_size)
        scale = rearrange(static_scale[..., initial_len:], "b v (s p) -> b v s p", p=patch_size)
        block_q_real = block_q.float().clamp(-12.0, 12.0).sinh() * scale + loc
        q_flat = rearrange(block_q_real, "q b v s p -> b v (s p) q")[:, :, :horizon, :]
        q_flat, _ = torch.sort(q_flat, dim=-1)
    return q_flat  # [B, V, H, 9]


class Toto2MultivarForecaster(nn.Module):
    """End-to-end differentiable Datadog Toto-2.0-313M + Shift-Invariant Boundary & Calibration Refinement."""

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

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.step_fuse = nn.Sequential(
            nn.Linear(d_refine + 9 + 2, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.step_fuse[-1].weight)
        nn.init.zeros_(self.step_fuse[-1].bias)

        self.ih_head = nn.Sequential(
            nn.Linear(d_refine + 9 * 3 + 4, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 6),
        )

        # Linear mapping from 9 Toto quantiles [0.1..0.9] -> 21 exact quantiles [0.05..0.95]
        q9 = np.array(Q9_TENSOR, dtype=np.float32)
        q21 = np.array(Q21_EXACT, dtype=np.float32)
        W = np.zeros((9, 21), dtype=np.float32)
        for j, q in enumerate(q21):
            if q <= q9[0]:
                slope = (q9[0] - q) / (q9[1] - q9[0]) * 0.825
                W[0, j] = 1.0 + slope
                W[1, j] = -slope
            elif q >= q9[-1]:
                slope = (q - q9[-1]) / (q9[-1] - q9[-2]) * 0.825
                W[-1, j] = 1.0 + slope
                W[-2, j] = -slope
            else:
                k = max(0, min(7, int(np.searchsorted(q9, q) - 1)))
                frac = (q - q9[k]) / (q9[k + 1] - q9[k])
                W[k, j] = 1.0 - frac
                W[k + 1, j] = frac
        self.register_buffer("W_q9_to_q21", torch.from_numpy(W))

    def _compute_anchor_scale(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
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
        vals_ffill: Tensor,
        obs_mask: Tensor,
        last_icp: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, V, L = vals_ffill.shape
        om = obs_mask
        vf = vals_ffill
        cov_for_b = cov_ctx
        if self.training and cov_drop_p > 0.0 and V > 1:
            drop = torch.rand(B, V - 1, 1, device=vals_ffill.device) < cov_drop_p
            keep_cov = ~drop
            om = torch.cat([om[:, :1, :], om[:, 1:, :] & keep_cov], dim=1)
            vf = torch.cat([vf[:, :1, :], torch.where(keep_cov, vf[:, 1:, :], torch.zeros_like(vf[:, 1:, :]))], dim=1)
            cov_for_b = torch.where(keep_cov, cov_ctx, torch.full_like(cov_ctx, float("nan")))

        sids = torch.zeros(B, V, dtype=torch.long, device=vals_ffill.device)
        toto_q9_all = _differentiable_toto2_forecast(self.backbone, vf, om, sids, horizon=self.hor_len)  # [B, V, H, 9]
        toto_icp_q9 = toto_q9_all[:, 0, :, :]

        anchor, scale_loc = self._compute_anchor_scale(icp_ctx, cov_for_b, last_icp)
        scale = scale_loc[:, :1]
        mem_tok, b_q_delta = self.boundary_net(icp_ctx, cov_for_b, anchor, scale_loc)
        b_glob = mem_tok.mean(dim=1)

        toto_rel_q9 = ((toto_icp_q9 - last_icp[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        base_q21_rel = torch.matmul(toto_rel_q9, self.W_q9_to_q21)
        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=icp_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)
        delta_q21 = self.step_fuse(torch.cat([b_step, toto_rel_q9, t_pos, log_sc], dim=-1)) + b_q_delta

        q21 = last_icp[:, None, None] + scale[:, :, None] * (base_q21_rel + delta_q21)
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, Q7_IDX]

        h_s, h_m = min(15, self.hor_len), min(30, self.hor_len)
        s1 = toto_icp_q9[:, :h_s, :].amax(dim=1) - 20.0
        s2 = toto_icp_q9[:, :h_m, :].amax(dim=1) - 20.0
        s3 = toto_icp_q9.amax(dim=1) - 20.0
        anc_feats = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (toto_icp_q9[:, :, 4].amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([b_glob, s1 / 5.0, s2 / 5.0, s3 / 5.0, anc_feats], dim=-1))

        return {
            "q21": q21_sorted,
            "q7": q7,
            "toto_icp_q9": toto_icp_q9,
            "toto_cov_q9": toto_q9_all[:, 1:, :, :],
            "cov_kept": om[:, 1:, :].any(dim=-1),  # [B, C]
            "ih_logits": ih_logits,
        }


@torch.no_grad()
def run_zeroshot(args: argparse.Namespace, device: torch.device) -> None:
    Toto2Model = _import_toto2(args.third_party_dir)
    print(f"[{args.run_name}] Loading Datadog Toto-2.0 from {args.hf_repo} (cov_mode={args.cov_mode})...", flush=True)
    model = Toto2Model.from_pretrained(args.hf_repo).to(device).eval()
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] Loaded Toto-2.0 ({n_p:.2f}M params)!", flush=True)

    report: dict[str, Any] = {"tag": args.run_name, "arch": "toto2_zs", "ctx_len": args.ctx_len}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        t0 = time.time()
        ds = RawICPWindowDataset(args.store_dir, split=sp, ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        all_yq = []
        for batch in loader:
            icp_np = batch["icp_ctx"].numpy()[:, None, :]  # [B, 1, L]
            if args.cov_mode == "multivar":
                cov_np = batch["cov_ctx"].numpy()  # [B, C, L]
                raw = np.concatenate([icp_np, cov_np], axis=1)
            else:
                raw = icp_np
            ff, obs = _ffill_batch_2d(raw)
            B, V, _ = ff.shape
            inp = {
                "target": torch.from_numpy(ff).to(device=device, dtype=torch.float32),
                "target_mask": torch.from_numpy(obs).to(device=device, dtype=torch.bool),
                "series_ids": torch.zeros(B, V, dtype=torch.long, device=device),
            }
            # Mask completely unobserved covariate channels with series_id=-1
            has_obs = inp["target_mask"].any(dim=-1)
            inp["series_ids"][~has_obs] = -1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forecast(inp, horizon=args.hor_len)  # [9, B, V, H]
            q9_icp = out[:, :, 0, :args.hor_len].permute(1, 2, 0).float()  # [B, H, 9]
            q7 = _q9_to_q7(q9_icp)
            all_yq.append(q7.cpu().numpy())

        y_q_np = np.concatenate(all_yq, axis=0).astype(np.float32)
        ih_np = _ih_probs_from_quantiles(y_q_np)
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if y_q_np.shape[1] == 60 else (5, 15, 30))]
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


def _collate_toto(batch_list: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Collate batch + fast causal forward-fill on worker processes so GPU stays 100% saturated."""
    out = {}
    for k in batch_list[0].keys():
        out[k] = torch.stack([b[k] for b in batch_list], dim=0)
    icp_np = out["icp_ctx"].numpy()[:, None, :]
    cov_np = out["cov_ctx"].numpy()
    raw = np.concatenate([icp_np, cov_np], axis=1)
    ff, obs = _ffill_batch_2d(raw)
    out["vals_ffill"] = torch.from_numpy(ff)
    out["obs_mask"] = torch.from_numpy(obs)
    return out


@torch.no_grad()
def _eval_ft_split(
    model: Toto2MultivarForecaster,
    store_dir: Path,
    split: str,
    ctx_len: int,
    hor_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=_collate_toto)
    all_q7, all_ih, ys, licps, pids = [], [], [], [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(device)
        cov = batch["cov_ctx"].to(device)
        vf = batch["vals_ffill"].to(device)
        om = batch["obs_mask"].to(device)
        last_icp = batch["last_icp"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, vf, om, last_icp, cov_drop_p=0.0)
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
    Toto2Model = _import_toto2(args.third_party_dir)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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
        print(f"[{args.run_name}] 6.7x EXPANDED FT! primary={len(ds_tr_main)} + extra={len(ds_tr_extra)} -> total={len(ds_tr)} windows, aux_pos={aux_pos}", flush=True)
    else:
        ds_tr = ds_tr_main
        pids_main = ds_tr_main.base.windows[:, 2]
        _, cnts_m = np.unique(pids_main, return_counts=True)
        pid_to_cnt_m = dict(zip(np.unique(pids_main), cnts_m))
        weights = np.array([1.0 / max(1, pid_to_cnt_m[p]) for p in pids_main], dtype=np.float64)
        weights /= weights.sum()

    sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch_size * args.grad_accum + args.batch_size * 8, replacement=True)
    tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True, collate_fn=_collate_toto)

    backbone = Toto2Model.from_pretrained(args.hf_repo)
    model = Toto2MultivarForecaster(backbone=backbone, n_vars=n_vars, hor_len=args.hor_len, recent_len=128, d_refine=256).to(device)
    total_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] Datadog Toto-2.0 Multivar Forecaster params={total_p:.2f}M (V={n_vars}, L={args.ctx_len}, H={args.hor_len}, train_last={args.train_last_layers}, accum={args.grad_accum})", flush=True)

    for p in model.backbone.parameters():
        p.requires_grad = False

    from ..optim.muon import build_optimizer

    head_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")]
    if args.train_last_layers > 0:
        n_tot_l = len(model.backbone.transformer.layers)
        bb_named = []
        for idx, layer in enumerate(model.backbone.transformer.layers):
            if idx >= n_tot_l - args.train_last_layers:
                for pn, p in layer.named_parameters():
                    bb_named.append((f"backbone.transformer.layers.{idx}.{pn}", p))
        for pn, p in model.backbone.output_head.named_parameters():
            bb_named.append((f"backbone.output_head.{pn}", p))
    else:
        bb_named = [(n, p) for n, p in model.named_parameters() if n.startswith("backbone.")]
    bb_params = [p for _, p in bb_named]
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
            for p in bb_params:
                p.requires_grad = True
            n_tr_bb = sum(p.numel() for p in bb_params) / 1e6
            print(f"  [{args.run_name}] Unfroze {n_tr_bb:.2f}M Datadog Toto-2.0 backbone params at step {step}!", flush=True)

        warm = max(1, min(300, args.steps // 10))
        if step <= warm:
            mult = step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = (args.lr * mult) if pg.get("group_tag") == "bb" else (args.head_lr * mult)

        model.train()
        opt.zero_grad(set_to_none=True)
        bad_step = False
        loss_val = q21_val = toto9_val = aux_val = ih_val = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(tr_loader)
                batch = next(it)

            icp = batch["icp_ctx"].to(device, non_blocking=True)
            cov = batch["cov_ctx"].to(device, non_blocking=True)
            vf = batch["vals_ffill"].to(device, non_blocking=True)
            om = batch["obs_mask"].to(device, non_blocking=True)
            last_icp = batch["last_icp"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            ym = batch["y_mask"].to(device, non_blocking=True)
            ih_y = batch["ih_y"].to(device, non_blocking=True)
            ih_m = batch["ih_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(icp, cov, vf, om, last_icp, cov_drop_p=args.cov_drop_p)

            loss_q21 = 2.0 * _pinball_loss(out["q21"].float(), y, ym, q21_t)
            loss_toto9 = 2.0 * _pinball_loss(out["toto_icp_q9"].float(), y, ym, q9_t)

            loss_aux = y.new_zeros(())
            if args.aux_cov_w > 0.0 and aux_pos and "cov_y" in batch:
                cov_y = batch["cov_y"].to(device, non_blocking=True)
                cov_ym = batch["cov_y_mask"].to(device, non_blocking=True)
                aux_losses = []
                for ap in aux_pos:
                    if ap < out["toto_cov_q9"].shape[1]:
                        c_pred = out["toto_cov_q9"][:, ap, :, :].float() / 5.0
                        c_true = cov_y[:, ap, :] / 5.0
                        c_mask = cov_ym[:, ap, :] * out["cov_kept"][:, ap:ap+1].float()
                        if c_mask.sum() > 10:
                            aux_losses.append(2.0 * _pinball_loss(c_pred, c_true, c_mask, q9_t))
                if aux_losses:
                    loss_aux = torch.stack(aux_losses).mean()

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

            loss = (loss_q21 + 0.35 * loss_toto9 + args.aux_cov_w * loss_aux + 0.25 * loss_ih + 0.25 * loss_rank) / args.grad_accum
            if not torch.isfinite(loss):
                bad_step = True
                break
            loss.backward()
            loss_val += loss.item()
            q21_val += loss_q21.item() / args.grad_accum
            toto9_val += loss_toto9.item() / args.grad_accum
            aux_val += loss_aux.item() / args.grad_accum
            ih_val += loss_ih.item() / args.grad_accum

        if bad_step:
            print(f"  [{args.run_name}] WARN non-finite loss at step {step}, skipping!", flush=True)
            opt.zero_grad(set_to_none=True)
            continue

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        ema_d = args.ema if step > args.freeze_steps else 0.98
        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                if mp.requires_grad:
                    ep.lerp_(mp, 1.0 - ema_d)

        if step % 200 == 0 or step == 1:
            bb_lr = next((pg["lr"] for pg in opt.param_groups if pg.get("group_tag") == "bb"), opt.param_groups[0]["lr"])
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss_val:.4f} "
                f"q21={q21_val:.4f} toto9={toto9_val:.4f} aux={aux_val:.4f} "
                f"ih={ih_val:.4f} lr={bb_lr:.2e} elapsed={time.time()-t0:.1f}s",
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
        "arch": "toto2_mvft",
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
    ap.add_argument("--hf-repo", type=str, default="Datadog/Toto-2.0-313m")
    ap.add_argument(
        "--third-party-dir",
        type=str,
        default=os.environ.get("ICPIG_THIRD_PARTY_DIR", "./third_party"),
    )
    ap.add_argument("--mode", choices=["zeroshot", "finetune"], required=True)
    ap.add_argument("--cov-mode", choices=["multivar", "univar"], default="multivar")
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--hor-len", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--train-last-layers", type=int, default=0)
    ap.add_argument("--eval-batch-size", type=int, default=24)
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--freeze-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2.0e-5)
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
