"""Google TimesFM-2.5-200M (google/timesfm-2.5-200m-transformers) Zero-Shot & Multivariate Fine-Tuned Forecaster.

Supports two modes:
  1. --mode zeroshot : Pure zero-shot evaluation of Google's pretrained 200M TimesFM-2.5 foundation model
                       across all 4 hospitals (MIMIC-III, Barcelona EU, MIMIC-IV, CHARIS Severe TBI),
                       evaluating exact 7-quantile CRPS/MAE/Cov90 + trajectory-derived IH early warning!
  2. --mode finetune : Multivariate Fine-Tuned TimesFM-2.5-200M: fuses TimesFM-2.5's pretrained temporal
                       representations (last_hidden_state) with our strictly shift-invariant Causal Dilated
                       Multivariate Boundary ConvNet (ABP, CPP, HR, SpO2, PRx) + 21-quantile Pinball CRPS
                       + Pairwise New-Onset AUROC Ranking head!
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
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from transformers import TimesFm2_5ModelForPrediction

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import Q7_IDX, Q21_EXACT, RMSNorm, SwiGLU
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timestral_models import RawICPWindowDataset


def _ffill_icp_1d(x: np.ndarray) -> np.ndarray:
    """Strictly causal forward-fill (+ backward-fill leading NaNs) for a 1D ICP context series."""
    out = x.astype(np.float32, copy=True)
    ok = np.isfinite(out)
    if not ok.any():
        return np.zeros_like(out)
    first_ok = int(np.argmax(ok))
    if first_ok > 0:
        out[:first_ok] = out[first_ok]
    idx = np.where(np.isfinite(out), np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    return out[idx]


def _timesfm_full_to_q7(full_pred: Tensor, mean_pred: Tensor, hor_len: int) -> Tensor:
    """Map TimesFM-2.5 output quantiles (0.1..0.9) to canonical 7 quantiles [0.05,0.10,0.25,0.50,0.75,0.90,0.95]."""
    fp = full_pred[:, :hor_len, :].float()  # [B, H, 10] or [B, H, 9]
    if fp.shape[-1] == 10:
        # index 0 is mean, indices 1..9 are q10..q90
        q9 = fp[:, :, 1:10]
    elif fp.shape[-1] == 9:
        q9 = fp
    else:
        # Fallback: replicate mean
        mp = mean_pred[:, :hor_len].float().unsqueeze(-1)
        return mp.expand(-1, -1, 7)

    # q9 indices: 0->0.1, 1->0.2, 2->0.3, 3->0.4, 4->0.5, 5->0.6, 6->0.7, 7->0.8, 8->0.9
    q10 = q9[:, :, 0]
    q20 = q9[:, :, 1]
    q30 = q9[:, :, 2]
    q50 = q9[:, :, 4]
    q70 = q9[:, :, 6]
    q80 = q9[:, :, 7]
    q90 = q9[:, :, 8]
    q25 = 0.5 * (q20 + q30)
    q75 = 0.5 * (q70 + q80)
    # Tail extrapolation preserving monotonicity (Gaussian tail ratio (1.645-1.282)/(1.282-0.842) ≈ 0.825)
    q05 = q10 - 0.825 * F.relu(q20 - q10)
    q95 = q90 + 0.825 * F.relu(q90 - q80)
    yq = torch.stack([q05, q10, q25, q50, q75, q90, q95], dim=-1)
    yq, _ = torch.sort(yq, dim=-1)
    return yq


def _ih_probs_from_quantiles(y_q: np.ndarray) -> np.ndarray:
    """Derive monotonic IH event probabilities directly from predicted 7-quantile trajectories."""
    # y_q: [N, H, 7], QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    N, H, _ = y_q.shape
    qs = np.array(QUANTILES, dtype=np.float32)
    out = []
    for thr in IH_THRESHOLDS:
        for h in IH_HORIZONS:
            hh = min(h, H)
            # For each step t, P(Y_t >= thr) via linear interpolation of 1 - CDF(thr), then max over horizon
            # Approximate per-step exceedance prob vectorized
            q_sub = y_q[:, :hh, :]  # [N, hh, 7]
            # Vectorized CDF interpolation: count how many quantiles < thr
            p_step = np.zeros((N, hh), dtype=np.float32)
            # Below q05 -> prob ~0.975, above q95 -> prob ~0.025
            p_step[thr <= q_sub[:, :, 0]] = 0.975
            p_step[thr >= q_sub[:, :, -1]] = 0.025
            for k in range(6):
                lo, hi = q_sub[:, :, k], q_sub[:, :, k + 1]
                in_bin = (thr > lo) & (thr < hi)
                if in_bin.any():
                    frac = (thr - lo[in_bin]) / np.maximum(hi[in_bin] - lo[in_bin], 1e-4)
                    cdf = qs[k] + frac * (qs[k + 1] - qs[k])
                    p_step[in_bin] = 1.0 - cdf
            out.append(p_step.max(axis=1))
    return np.stack(out, axis=-1).astype(np.float32)


@torch.no_grad()
def run_zeroshot(args: argparse.Namespace, device: torch.device) -> None:
    print(f"[{args.run_name}] Loading TimesFM-2.5-200M from {args.hf_repo}...", flush=True)
    model = TimesFm2_5ModelForPrediction.from_pretrained(args.hf_repo, torch_dtype=torch.bfloat16).to(device).eval()

    report: dict[str, Any] = {}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        t0 = time.time()
        ds = RawICPWindowDataset(args.store_dir, split=sp, ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        all_yq = []
        for batch in loader:
            icp_np = batch["icp_ctx"].numpy()
            past_list = [torch.from_numpy(_ffill_icp_1d(row)).to(device=device, dtype=torch.bfloat16) for row in icp_np]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(past_values=past_list, forecast_context_len=args.ctx_len)
            yq = _timesfm_full_to_q7(out.full_predictions, out.mean_predictions, args.hor_len)
            all_yq.append(yq.cpu().numpy())

        y_q_np = np.concatenate(all_yq, axis=0).astype(np.float32)
        ih_np = np.clip(_ih_probs_from_quantiles(y_q_np), 0.0, 1.0)
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in IH_HORIZONS]
        ih_dict = {k: ih_np[:, i] for i, k in enumerate(ih_keys)}
        ev = np.load(args.store_dir / f"eval_targets_{sp}.npz")
        m = evaluate_forecasts(ev["y_true"], y_q_np, ev["last_icp"], ih_probs=ih_dict, patient_ids=ev["patient_ids"])
        report[sp] = m
        save_d = {"y_q": y_q_np}
        save_d.update({f"ih_{k}": v.astype(np.float32) for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        ih20 = m.get("auroc_ih20_30m", float("nan"))
        on20 = m.get("onset_auroc_ih20_30m", float("nan"))
        print(
            f"  [ZS {args.run_name} {sp:14s} ({time.time()-t0:.1f}s)] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:.4f} Cov90={m['cov90_all']:.4f} Wid90={m['wid90_all']:.2f} "
            f"IH20={ih20:.4f} OnsetIH20={on20:.4f}",
            flush=True,
        )

    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"[{args.run_name}] Zero-shot complete! Saved to {args.out_dir}", flush=True)


class MultivariateTimesFM25(nn.Module):
    """Shift-Invariant Multivariate Fine-Tuned TimesFM-2.5-200M.

    Feeds strictly shift-invariant ICP residuals (ICP - ICP_0) / scale into Google's pretrained
    TimesFM-2.5-200M backbone, extracts both its pretrained quantile forecast prior AND temporal
    hidden states, and fuses them with our Causal Dilated Multivariate Boundary ConvNet (ABP, CPP,
    HR, SpO2, PRx) to output crisp 21-quantile probabilistic trajectories + calibrated IH onset logits!
    """

    def __init__(
        self,
        hf_repo: str,
        n_vars: int,
        hor_len: int = HORIZON_LEN,
        d_fuse: int = 256,
        dropout: float = 0.12,
        min_scale: float = 0.9,
    ):
        super().__init__()
        self.backbone = TimesFm2_5ModelForPrediction.from_pretrained(hf_repo, torch_dtype=torch.bfloat16)
        self.hor_len = hor_len
        self.n_vars = n_vars
        self.min_scale = min_scale
        d_tfm = int(getattr(self.backbone.config, "hidden_size", 1280))

        self.boundary_net = CausalDilatedBoundaryNet(
            n_vars=n_vars, recent_len=64, hor_len=hor_len, d_model=d_fuse, d_conv=128, dropout=dropout
        )
        self.tfm_proj = nn.Sequential(RMSNorm(d_tfm), nn.Linear(d_tfm, d_fuse), nn.SiLU())

        # Residual 21-quantile refinement head on top of TimesFM-2.5's own zero-shot quantile prior!
        self.q_head = nn.Sequential(
            RMSNorm(d_fuse * 2 + 10),
            nn.Linear(d_fuse * 2 + 10, d_fuse),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fuse, hor_len * 21),
        )
        nn.init.zeros_(self.q_head[-1].weight)
        nn.init.zeros_(self.q_head[-1].bias)

        self.n_ih = len(IH_THRESHOLDS) * len(IH_HORIZONS)
        self.ih_head = nn.Sequential(
            RMSNorm(d_fuse * 2 + 21),
            nn.Linear(d_fuse * 2 + 21, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, self.n_ih),
        )

    def _prep_anchor_scale(self, icp_ctx: Tensor, cov_ctx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, L = icp_ctx.shape
        raw = torch.cat([icp_ctx[:, None, :], cov_ctx], dim=1)  # [B, V, L]
        obs = torch.isfinite(raw)
        t_idx = torch.arange(L, device=raw.device).view(1, 1, L)
        last_pos = torch.where(obs, t_idx, torch.full_like(t_idx, -1)).amax(dim=-1)
        has_any = last_pos >= 0
        raw_z = torch.where(obs, raw, torch.zeros_like(raw))
        anchor = torch.gather(raw_z, -1, last_pos.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        anchor = torch.where(has_any, anchor, torch.zeros_like(anchor))

        loc_len = min(L, 60)
        rl, ol = raw[:, :, -loc_len:], obs[:, :, -loc_len:]
        cnt = ol.float().sum(dim=-1)
        ml = torch.where(cnt >= 3, torch.where(ol, rl, torch.zeros_like(rl)).sum(dim=-1) / cnt.clamp_min(1.0), anchor)
        vl = torch.where(ol, (rl - ml.unsqueeze(-1)).pow(2), torch.zeros_like(rl)).sum(dim=-1) / cnt.clamp_min(1.0)
        sc = torch.sqrt(vl.clamp_min(0.0)).clamp(min=self.min_scale, max=20.0)
        return raw, anchor, sc

    def forward(self, icp_ctx: Tensor, cov_ctx: Tensor) -> tuple[Tensor, Tensor]:
        B, L = icp_ctx.shape
        raw, anchor, sc = self._prep_anchor_scale(icp_ctx, cov_ctx)

        # Strictly shift-invariant causal forward-filled residual ICP into TimesFM-2.5!
        icp_np = icp_ctx.detach().cpu().numpy()
        anc_np = anchor[:, 0].detach().cpu().numpy()
        past_list = [
            torch.from_numpy(_ffill_icp_1d(icp_np[i]) - anc_np[i]).to(device=icp_ctx.device, dtype=torch.bfloat16)
            for i in range(B)
        ]
        out = self.backbone(past_values=past_list, forecast_context_len=L)
        fp = out.full_predictions[:, : self.hor_len, :].float()  # [B, H, 10] (residual mmHg!)
        # Build smooth 21-quantile prior from TimesFM's [q10..q90]
        q9 = fp[:, :, 1:10] if fp.shape[-1] == 10 else fp[:, :, :9]
        # Interpolate 9 quantiles (0.1..0.9) -> 21 quantiles Q21_EXACT
        q_src = torch.linspace(0.1, 0.9, 9, device=icp_ctx.device)
        q_tgt = torch.tensor(Q21_EXACT, device=icp_ctx.device)
        # Piecewise linear interp + tail scaling
        prior_21 = []
        for qv in q_tgt:
            if qv <= 0.1:
                # extrapolate left using q20 - q10
                ext = (0.1 - qv) / 0.1 * 0.825
                prior_21.append(q9[:, :, 0] - ext * F.relu(q9[:, :, 1] - q9[:, :, 0]))
            elif qv >= 0.9:
                ext = (qv - 0.9) / 0.1 * 0.825
                prior_21.append(q9[:, :, 8] + ext * F.relu(q9[:, :, 8] - q9[:, :, 7]))
            else:
                pos = (qv - 0.1) / 0.1
                idx = int(torch.floor(pos).clamp(0, 7).item())
                w = float(pos.item()) - idx
                prior_21.append((1.0 - w) * q9[:, :, idx] + w * q9[:, :, idx + 1])
        prior_q21 = torch.stack(prior_21, dim=-1)  # [B, H, 21] in residual mmHg!

        # Temporal hidden summary from TimesFM-2.5 last_hidden_state (last 4 patch tokens!)
        lhs = out.last_hidden_state  # [B, N_p, d_tfm]
        h_tfm = self.tfm_proj(lhs[:, -min(4, lhs.shape[1]) :, :].mean(dim=1).float())  # [B, d_fuse]

        # Multivariate causal dilated boundary ConvNet (ABP, CPP, HR, SpO2, PRx!)
        bnd_mem, bnd_q21 = self.boundary_net(icp_ctx, cov_ctx, anchor, sc)  # bnd_mem: [B, 8, d_fuse], bnd_q21: [B, H, 21]
        h_bnd = bnd_mem.mean(dim=1)  # [B, d_fuse]

        fp_sum = fp.mean(dim=1)  # [B, 10]
        delta_q21 = self.q_head(torch.cat([h_tfm, h_bnd, fp_sum], dim=-1)).view(B, self.hor_len, 21)
        # Combine TimesFM-2.5 zero-shot quantile prior + multivariate refinement + local boundary skip!
        y_q21 = anchor[:, 0].view(B, 1, 1) + prior_q21 + 0.5 * delta_q21 + bnd_q21 * sc[:, 0].view(B, 1, 1)
        y_q21, _ = torch.sort(y_q21, dim=-1)

        # Crisis head uses shift-aware features: predicted peak quantiles relative to 15/20 mmHg
        q_peak = y_q21.amax(dim=1) - 17.5  # [B, 21]
        ih_logits = self.ih_head(torch.cat([h_tfm, h_bnd, q_peak / 10.0], dim=-1))
        return y_q21, ih_logits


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
def evaluate_ft(
    model: MultivariateTimesFM25,
    store_dir: Path,
    split: str,
    device: torch.device,
    ctx_len: int,
    batch_size: int = 48,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=model.hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    all_yq, all_ih = [], []
    for batch in loader:
        icp_c = batch["icp_ctx"].to(device, non_blocking=True)
        cov_c = batch["cov_ctx"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yq21, ih_l = model(icp_c, cov_c)
        all_yq.append(yq21[:, :, Q7_IDX].float().cpu().numpy())
        all_ih.append(torch.sigmoid(ih_l.float()).cpu().numpy())
    y_q_np = np.concatenate(all_yq, axis=0)
    ih_np = np.clip(np.concatenate(all_ih, axis=0), 0.0, 1.0)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in IH_HORIZONS]
    ih_dict = {k: ih_np[:, i] for i, k in enumerate(ih_keys)}
    ev = np.load(store_dir / f"eval_targets_{split}.npz")
    m = evaluate_forecasts(ev["y_true"], y_q_np, ev["last_icp"], ih_probs=ih_dict, patient_ids=ev["patient_ids"])
    return m, y_q_np, ih_dict


def run_finetune(args: argparse.Namespace, device: torch.device) -> None:
    train_ds = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
    n_vars = 1 + int(train_ds[0]["cov_ctx"].shape[0])
    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ex_ds = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        all_ds = ConcatDataset([train_ds, ex_ds])
        w1 = train_ds.base.patient_sample_weights(0.5)
        w2 = ex_ds.base.patient_sample_weights(0.5)
        w_all = np.concatenate([0.45 * w1 / max(w1.sum(), 1e-8), 0.55 * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        train_loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded TimesFM-2.5 FT: primary={len(train_ds)} + extra={len(ex_ds)} -> {len(all_ds)} windows", flush=True)
    else:
        pids = train_ds.base.windows[:, 2]
        uniq, counts = np.unique(pids, return_counts=True)
        c_map = dict(zip(uniq.tolist(), counts.tolist()))
        weights = np.array([1.0 / math.sqrt(float(c_map[int(p)])) for p in pids], dtype=np.float64)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = MultivariateTimesFM25(args.hf_repo, n_vars=n_vars, hor_len=args.hor_len).to(device)
    print(f"[{args.run_name}] Multivariate TimesFM-2.5-200M params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        (bb_params if name.startswith("backbone.") else head_params).append(p)
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr * 0.1}, {"params": head_params, "lr": args.lr}],
        weight_decay=1e-2,
    )
    for p in bb_params:
        p.requires_grad_(False)

    q21_t = torch.tensor(Q21_EXACT, device=device, dtype=torch.float32).view(1, 1, 21)
    best_val = float("inf")
    best_state = None
    it = iter(train_loader)
    t0 = time.time()
    eval_every = max(350, args.steps // 7)

    for step in range(1, args.steps + 1):
        if step == args.freeze_steps + 1:
            for p in bb_params:
                p.requires_grad_(True)
            print(f"  [{args.run_name}] Unfroze TimesFM-2.5 backbone at step {step}!", flush=True)

        lr_mult = (step / 150.0) if step <= 150 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 150) / max(1, args.steps - 150))))
        opt.param_groups[0]["lr"] = args.lr * 0.1 * lr_mult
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
        ok = batch["y_mask"].to(device, non_blocking=True) > 0.5
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_ok = batch["ih_mask"].to(device, non_blocking=True) > 0.5
        last_icp = batch["last_icp"].to(device, non_blocking=True)

        if args.cov_drop_p > 0:
            dm = torch.rand((cov_c.shape[0], cov_c.shape[1], 1), device=device) < args.cov_drop_p
            cov_c = cov_c.masked_fill(dm, float("nan"))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yq21, ih_l = model(icp_c, cov_c)

        y_z = torch.where(ok, y_t, torch.zeros_like(y_t))
        diff = y_z.unsqueeze(-1) - yq21.float()
        pin = torch.maximum(q21_t * diff, (q21_t - 1.0) * diff)
        loss_q = (pin * ok.float().unsqueeze(-1)).sum() / (ok.float().sum().clamp_min(1.0) * 21.0) * 2.0

        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        ih_on = last_icp.unsqueeze(1) < (thrs_t - 1.0)
        bce = F.binary_cross_entropy_with_logits(ih_l.float(), ih_y, reduction="none")
        w_ih = torch.where(ih_on, torch.full_like(bce, 2.5), torch.ones_like(bce)) * ih_ok.float()
        loss_ih = (bce * w_ih).sum() / w_ih.sum().clamp_min(1.0)
        loss_rank = _pairwise_onset_ranking_loss(ih_l.float(), ih_y, ih_ok, ih_on)

        loss = loss_q + 0.18 * loss_ih + 0.10 * loss_rank
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == 1:
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} q={loss_q.item():.4f} "
                f"ih={loss_ih.item():.4f} lr={opt.param_groups[1]['lr']:.2e} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % eval_every == 0 or step == args.steps:
            val_m, _, _ = evaluate_ft(model, args.store_dir, "val", device, args.ctx_len, batch_size=48)
            ih20 = val_m.get("auroc_ih20_30m", float("nan"))
            on20 = val_m.get("onset_auroc_ih20_30m", float("nan"))
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={val_m['mae_all']:.4f} CRPS={val_m['crps_all']:.4f} "
                f"Skill={val_m['skill_all']:.4f} Cov90={val_m['cov90_all']:.4f} IH20={ih20:.4f} OnsetIH20={on20:.4f}",
                flush=True,
            )
            if val_m["crps_all"] < best_val:
                best_val = val_m["crps_all"]
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"model": best_state, "args": vars(args), "val_crps": best_val}, args.out_dir / f"best_{args.run_name}.pt")

    if best_state is not None:
        model.load_state_dict(best_state)

    report: dict[str, Any] = {}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = evaluate_ft(model, args.store_dir, sp, device, args.ctx_len, batch_size=48)
        report[sp] = m
        save_d = {"y_q": y_q.astype(np.float32)}
        save_d.update({f"ih_{k}": v.astype(np.float32) for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        ih20 = m.get("auroc_ih20_30m", float("nan"))
        on20 = m.get("onset_auroc_ih20_30m", float("nan"))
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:.4f} Cov90={m['cov90_all']:.4f} IH20={ih20:.4f} OnsetIH20={on20:.4f}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--hf-repo", type=str, default="google/timesfm-2.5-200m-transformers")
    ap.add_argument("--mode", type=str, default="zeroshot", choices=["zeroshot", "finetune"])
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=2600)
    ap.add_argument("--freeze-steps", type=int, default=350)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "zeroshot":
        run_zeroshot(args, device)
    else:
        run_finetune(args, device)


if __name__ == "__main__":
    main()
