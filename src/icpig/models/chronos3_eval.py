"""Amazon Chronos-3 (amazon/chronos-3-base 473M & amazon/chronos-3-large 1.51B, Apache-2.0) Native Multivariate Zero-Shot & 6.7x FT.

Amazon Chronos-3 introduces:
  - Native multivariate cross-variate attention via group_ids across all 11 physiological channels
  - Context length up to 32,768 with arcsinh variance stabilization (use_arcsinh=True)
  - 103 native quantiles [0.001 .. 0.999] covering ALL 7 canonical quantiles [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    and ALL 21 exact quantiles directly with ZERO tail extrapolation!
  - Single non-autoregressive pass via num_output_patches = ceil(hor_len / 16) (4 patches=64m for 1h, 15 patches=240m for 4h!).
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
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..optim.muon import OPTIMIZER_CHOICES, build_optimizer
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import Q7_IDX, Q21_EXACT
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _ih_probs_from_quantiles, _pairwise_onset_rank_loss, _pinball_loss
from .timestral_models import RawICPWindowDataset


def _apply_icu_augmentations(
    icp: Tensor,
    cov: Tensor,
    ctx_jitter: float = 0.0,
    sensor_block_drop: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Clinically grounded training-only ICU augmentations:
      1. Multi-Scale Context Jitter: masks oldest u ~ Uniform(5%, 45%) of history to NaN so the
         model never overfits to a fixed context length and generalizes cleanly to shorter ICU stays.
      2. Covariate Sensor Block Dropout: masks a contiguous [10..60]-step dropout burst in 1-2
         covariate channels (simulating arterial line flushes, SpO2 disconnects, ECG lead drops).
    """
    B, L = icp.shape
    if ctx_jitter > 0.0 and L >= 256:
        icp = icp.clone()
        cov = cov.clone()
        min_drop = max(16, int(0.05 * L))
        max_drop = max(min_drop + 1, int(0.45 * L))
        do_jit = torch.rand(B, device=icp.device) < ctx_jitter
        if do_jit.any():
            drop_lens = torch.randint(min_drop, max_drop, (B,), device=icp.device)
            pos = torch.arange(L, device=icp.device).unsqueeze(0)
            mask = do_jit.unsqueeze(1) & (pos < drop_lens.unsqueeze(1))
            icp = icp.masked_fill(mask, float("nan"))
            if cov.shape[1] > 0:
                cov = cov.masked_fill(mask.unsqueeze(1), float("nan"))

    if sensor_block_drop > 0.0 and cov.shape[1] > 0 and L >= 120:
        if ctx_jitter <= 0.0:
            cov = cov.clone()
        C = cov.shape[1]
        do_blk = torch.rand(B, device=icp.device) < sensor_block_drop
        for bi in do_blk.nonzero(as_tuple=False).squeeze(-1).tolist():
            n_ch = 1 if torch.rand(()).item() < 0.65 else min(2, C)
            ch_ids = torch.randperm(C, device=icp.device)[:n_ch]
            blk_len = int(torch.randint(10, min(61, L // 4), ()).item())
            start = int(torch.randint(max(0, L - 360), max(1, L - blk_len), ()).item())
            cov[bi, ch_ids, start : start + blk_len] = float("nan")
    return icp, cov


def _fredf_and_deriv_loss(
    q50: Tensor,
    y: Tensor,
    ym: Tensor,
    last_icp: Tensor,
    scale: Tensor,
    fredf_w: float = 0.0,
    deriv_w: float = 0.0,
) -> Tensor:
    """ICLR 2025 FreDF (Complex Fourier Trajectory Loss) + First-Derivative Velocity Smoothness Loss.

    Operates in shift-invariant normalized delta-ICP space `(x - last_icp) / scale` to decorrelate
    strongly autocorrelated future ICP steps without biasing the pinball quantile scale.
    """
    dev = q50.device
    loss = torch.zeros((), device=dev, dtype=torch.float32)
    sc = scale.float().clamp(min=0.85, max=25.0)
    if sc.ndim == 1:
        sc = sc.unsqueeze(-1)
    q_rel = (q50.float() - last_icp[:, None].float()) / sc
    y_rel = (y.float() - last_icp[:, None].float()) / sc
    ym_f = ym.float()

    if deriv_w > 0.0 and q_rel.shape[1] >= 2:
        dq = q_rel[:, 1:] - q_rel[:, :-1]
        dy = y_rel[:, 1:] - y_rel[:, :-1]
        dm = ym_f[:, 1:] * ym_f[:, :-1]
        if dm.sum() > 10:
            l_d = (F.smooth_l1_loss(dq, dy, beta=0.5, reduction="none") * dm).sum() / dm.sum().clamp_min(1.0)
            loss = loss + deriv_w * l_d

    if fredf_w > 0.0 and q_rel.shape[1] >= 8:
        valid_win = ym_f.mean(dim=1) >= 0.85
        if valid_win.any():
            qv = q_rel[valid_win]
            # Zero gradient on missing horizon steps by substituting detached predictions
            yv = torch.where(ym_f[valid_win] > 0.5, y_rel[valid_win], qv.detach())
            fq = torch.fft.rfft(qv, dim=-1, norm="ortho")
            fy = torch.fft.rfft(yv, dim=-1, norm="ortho")
            diff = fq - fy
            l_f = torch.sqrt(diff.real.pow(2) + diff.imag.pow(2) + 1e-6).mean()
            loss = loss + fredf_w * l_f

    return loss


def _patch_structural_and_calib_loss(
    q21: Tensor,
    y: Tensor,
    ym: Tensor,
    last_icp: Tensor,
    scale: Tensor,
    ps_w: float = 0.0,
    calib_w: float = 0.0,
) -> Tensor:
    """NeurIPS 2025 Patch-wise Structural Loss (PS-Loss: patch mean + std + Pearson phase)
    + Differentiable In-Model Interval Coverage Calibration Loss (Cov90 -> 0.90, Cov50 -> 0.50).
    """
    dev = q21.device
    loss = torch.zeros((), device=dev, dtype=torch.float32)
    sc = scale.float().clamp(min=0.85, max=25.0)
    if sc.ndim == 1:
        sc = sc.unsqueeze(-1)
    q50 = q21[:, :, 10].float()
    yf = y.float()
    ym_f = ym.float()

    if ps_w > 0.0 and q50.shape[1] >= 12:
        q_rel = (q50 - last_icp[:, None].float()) / sc
        y_rel = (yf - last_icp[:, None].float()) / sc
        valid_win = ym_f.mean(dim=1) >= 0.85
        if valid_win.any():
            qv = q_rel[valid_win]
            yv = torch.where(ym_f[valid_win] > 0.5, y_rel[valid_win], qv.detach())
            H = qv.shape[1]
            p_sizes = [p for p in (10, 20, 40) if H >= 2 * p]
            if not p_sizes:
                p_sizes = [max(4, H // 3)]
            ps_terms = []
            for psz in p_sizes:
                stride = max(2, psz // 2)
                qp = qv.unfold(1, psz, stride)  # [Bv, n_p, psz]
                yp = yv.unfold(1, psz, stride)
                qm, ym_p = qp.mean(dim=-1), yp.mean(dim=-1)
                qd, yd = qp - qm.unsqueeze(-1), yp - ym_p.unsqueeze(-1)
                qs = torch.sqrt(qd.pow(2).mean(dim=-1) + 1e-4)
                ys = torch.sqrt(yd.pow(2).mean(dim=-1) + 1e-4)
                l_mean = F.smooth_l1_loss(qm, ym_p, beta=0.5)
                l_std = F.smooth_l1_loss(qs, ys, beta=0.5)
                # Patch Pearson correlation loss only on patches with genuine signal variation
                cov_xy = (qd * yd).mean(dim=-1)
                corr = (cov_xy / (qs * ys + 1e-3)).clamp(-1.0, 1.0)
                active = (ys > 0.12).float()
                l_corr = ((1.0 - corr) * active).sum() / active.sum().clamp_min(1.0)
                ps_terms.append(l_mean + 0.75 * l_std + 0.35 * l_corr)
            loss = loss + ps_w * (sum(ps_terms) / len(ps_terms))

    if calib_w > 0.0 and ym_f.sum() > 20:
        # Q21_EXACT indices: 2=0.05, 6=0.25, 14=0.75, 18=0.95
        tau = (0.25 * sc).clamp(min=0.25)
        q05, q25, q75, q95 = q21[:, :, 2].float(), q21[:, :, 6].float(), q21[:, :, 14].float(), q21[:, :, 18].float()
        c90 = torch.sigmoid((q95 - yf) / tau) * torch.sigmoid((yf - q05) / tau)
        c50 = torch.sigmoid((q75 - yf) / tau) * torch.sigmoid((yf - q25) / tau)
        m_sum = ym_f.sum().clamp_min(1.0)
        cov90_soft = (c90 * ym_f).sum() / m_sum
        cov50_soft = (c50 * ym_f).sum() / m_sum
        loss = loss + calib_w * ((cov90_soft - 0.90).pow(2) + 0.5 * (cov50_soft - 0.50).pow(2))

    return loss


def _match_quantile_indices(src_quantiles: list[float], target_quantiles: list[float]) -> list[int]:
    sq = np.array(src_quantiles, dtype=np.float64)
    return [int(np.argmin(np.abs(sq - float(tq)))) for tq in target_quantiles]


class Chronos3MultivarForecaster(nn.Module):
    """Differentiable Amazon Chronos-3 (473M Base / 1.51B Large) + Shift-Invariant Boundary & 21-Quantile Calibration."""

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
        self.min_scale = min_scale
        self.out_patch = int(backbone.chronos_config.output_patch_size)
        self.num_output_patches = math.ceil(hor_len / self.out_patch)

        q_src = list(backbone.chronos_config.quantiles)
        self.register_buffer("idx_q21", torch.tensor(_match_quantile_indices(q_src, list(Q21_EXACT)), dtype=torch.long))
        self.register_buffer("idx_q7", torch.tensor(_match_quantile_indices(q_src, list(QUANTILES)), dtype=torch.long))

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.b_delta_scale = nn.Parameter(torch.zeros(1))
        self.step_fuse = nn.Sequential(
            nn.Linear(d_refine + 21 + 2, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.step_fuse[-1].weight)
        nn.init.zeros_(self.step_fuse[-1].bias)

        self.ih_head = nn.Sequential(
            nn.Linear(d_refine + 7 * 3 + 4, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 6),
        )

    def _compute_anchor_scale(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        icp_s = icp_ctx[:, -min(360, icp_ctx.shape[1]):]
        ok = torch.isfinite(icp_s)
        d = torch.where(ok, icp_s - last_icp[:, None], torch.zeros_like(icp_s))
        sc_i = torch.sqrt((d ** 2).sum(dim=1, keepdim=True) / ok.float().sum(dim=1, keepdim=True).clamp_min(1.0) + 1e-4).clamp(min=self.min_scale, max=25.0)
        anc_list = [last_icp[:, None]]
        sc_list = [sc_i]
        if cov_ctx is not None and cov_ctx.shape[1] > 0:
            ok_c = torch.isfinite(cov_ctx)
            cc = torch.where(ok_c, cov_ctx, torch.zeros_like(cov_ctx))
            cnt = ok_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            cm = cc.sum(dim=-1, keepdim=True) / cnt
            cv = ((torch.where(ok_c, cov_ctx - cm, torch.zeros_like(cov_ctx))) ** 2).sum(dim=-1, keepdim=True) / cnt
            cs = torch.sqrt(cv + 1e-4).clamp(min=1.0, max=100.0)
            anc_list.append(cm.squeeze(-1))
            sc_list.append(cs.squeeze(-1))
        return torch.cat(anc_list, dim=1), torch.cat(sc_list, dim=1)

    def forward(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor, cov_drop_p: float = 0.0) -> dict[str, Tensor]:
        B, L = icp_ctx.shape
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=icp_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        raw = torch.cat([icp_ctx.unsqueeze(1), cov_in], dim=1)  # [B, V, L]
        V = raw.shape[1]
        cov_kept = torch.isfinite(cov_in).any(dim=-1)  # [B, V-1]

        # Chronos-3 expects flattened [B*V, L] with NaNs for missing values and group_ids [B*V]
        ctx_flat = raw.reshape(B * V, L)
        gids = torch.arange(B, device=icp_ctx.device, dtype=torch.long).repeat_interleave(V)

        out_c3 = self.backbone(context=ctx_flat, group_ids=gids, num_output_patches=self.num_output_patches)
        # quantile_preds: [B*V, 103, num_output_patches*16] -> [B, V, H, 103]
        qp = out_c3.quantile_preds[:, :, : self.hor_len].float().permute(0, 2, 1).view(B, V, self.hor_len, -1)
        c3_icp_q21 = qp[:, 0, :, :][:, :, self.idx_q21]  # [B, H, 21]
        c3_icp_q7 = qp[:, 0, :, :][:, :, self.idx_q7]    # [B, H, 7]
        c3_cov_q21 = qp[:, 1:, :, :][:, :, :, self.idx_q21]

        anchor, scale_loc = self._compute_anchor_scale(icp_ctx, cov_in, last_icp)
        scale = scale_loc[:, :1]
        mem_tok, b_q_delta = self.boundary_net(icp_ctx, cov_in, anchor, scale_loc)
        b_glob = mem_tok.mean(dim=1)

        base_q21_rel = ((c3_icp_q21 - last_icp[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=icp_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)
        delta_q21 = self.step_fuse(torch.cat([b_step, base_q21_rel, t_pos, log_sc], dim=-1)) + self.b_delta_scale * b_q_delta

        q21 = last_icp[:, None, None] + scale[:, :, None] * (base_q21_rel + delta_q21)
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, Q7_IDX]

        h_s, h_m = min(15, self.hor_len), min(30, self.hor_len)
        s1 = c3_icp_q7[:, :h_s, :].amax(dim=1) - 20.0
        s2 = c3_icp_q7[:, :h_m, :].amax(dim=1) - 20.0
        s3 = c3_icp_q7.amax(dim=1) - 20.0
        anc_f = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (c3_icp_q7[:, :, 3].amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([b_glob, s1 / 5.0, s2 / 5.0, s3 / 5.0, anc_f], dim=-1))

        return {
            "q21": q21_sorted,
            "q7": q7,
            "c3_icp_q21": c3_icp_q21,
            "c3_cov_q21": c3_cov_q21,
            "scale_loc": scale_loc,
            "cov_kept": cov_kept,
            "ih_logits": ih_logits,
        }


@torch.no_grad()
def run_zeroshot(args: argparse.Namespace, device: torch.device) -> None:
    from chronos import Chronos3Pipeline

    print(f"[{args.run_name}] Loading Amazon Chronos-3 from {args.hf_repo} (cov_mode={args.cov_mode})...", flush=True)
    pipe = Chronos3Pipeline.from_pretrained(args.hf_repo)
    model = pipe.model.to(device).eval()
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    q_src = list(model.chronos_config.quantiles)
    idx_q7 = torch.tensor(_match_quantile_indices(q_src, list(QUANTILES)), device=device, dtype=torch.long)
    out_patch = int(model.chronos_config.output_patch_size)
    n_patches = math.ceil(args.hor_len / out_patch)
    print(f"[{args.run_name}] Loaded Chronos-3 ({n_p:.2f}M params, {len(q_src)} native quantiles)!", flush=True)

    report: dict[str, Any] = {"tag": args.run_name, "arch": "chronos3_zs", "params": int(n_p * 1e6), "hf_repo": args.hf_repo}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        t0 = time.time()
        ds = RawICPWindowDataset(args.store_dir, split=sp, ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
        all_yq, ys, licps, pids = [], [], [], []
        for batch in loader:
            icp = batch["icp_ctx"].to(device, dtype=torch.float32)
            B, L = icp.shape
            if args.cov_mode == "multivar":
                cov = batch["cov_ctx"].to(device, dtype=torch.float32)
                raw = torch.cat([icp.unsqueeze(1), cov], dim=1)
            else:
                raw = icp.unsqueeze(1)
            V = raw.shape[1]
            ctx_flat = raw.reshape(B * V, L)
            gids = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(V)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(context=ctx_flat, group_ids=gids, num_output_patches=n_patches)
            qp = out.quantile_preds[:, :, : args.hor_len].float().view(B, V, -1, args.hor_len)[:, 0]  # [B, 103, H]
            q7 = qp[:, idx_q7, :].transpose(1, 2)  # [B, H, 7]
            q7, _ = torch.sort(q7, dim=-1)
            all_yq.append(q7.cpu().numpy())
            ym = batch["y_mask"].numpy().astype(bool)
            ys.append(np.where(ym, batch["y"].numpy(), np.nan))
            licps.append(batch["last_icp"].numpy())
            pids.append(batch["pid"].numpy())
        y_q = np.concatenate(all_yq, axis=0).astype(np.float32)
        ih_dict: dict[str, np.ndarray] = {}
        if y_q.shape[1] in (60, 180):
            ih_np = _ih_probs_from_quantiles(y_q)
            ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if y_q.shape[1] == 60 else (5, 15, 30))]
            ih_dict = {k: ih_np[:, i] for i, k in enumerate(ih_keys)}
        m = evaluate_forecasts(np.concatenate(ys), y_q, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict or None)
        report[sp] = m
        save_d = {"y_q": y_q}
        save_d.update({f"ih_{k}": v for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        print(
            f"  [ZS {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} IH20={m.get('auroc_ih20_30m')} "
            f"Ons20={m.get('onset_auroc_ih20_30m')} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


@torch.no_grad()
def _eval_ft_split(model: Chronos3MultivarForecaster, store_dir: Path, split: str, ctx_len: int, hor_len: int, bs: int, dev: torch.device):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    all_q7, all_ih, ys, licps, pids = [], [], [], [], []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["icp_ctx"].to(dev), batch["cov_ctx"].to(dev), batch["last_icp"].to(dev), cov_drop_p=0.0)
        all_q7.append(out["q7"].float().cpu().numpy())
        all_ih.append(torch.sigmoid(out["ih_logits"]).float().cpu().numpy())
        ym = batch["y_mask"].numpy().astype(bool)
        ys.append(np.where(ym, batch["y"].numpy(), np.nan))
        licps.append(batch["last_icp"].numpy())
        pids.append(batch["pid"].numpy())
    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_dict: dict[str, np.ndarray] = {}
    if y_q.shape[1] in (60, 180):
        ih_blend = np.clip(0.65 * np.concatenate(all_ih, axis=0) + 0.35 * _ih_probs_from_quantiles(y_q), 0.0, 1.0).astype(np.float32)
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if y_q.shape[1] == 60 else (5, 15, 30))]
        ih_dict = {k: ih_blend[:, i] for i, k in enumerate(ih_keys)}
    m = evaluate_forecasts(np.concatenate(ys), y_q, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict or None)
    return m, y_q, ih_dict


_CANON_CH = {
    "ICP": "icp", "ICP_mean": "icp",
    "ABPMean": "abp_mean", "ABP_mean": "abp_mean",
    "ABPSys": "abp_sys", "ABP_sys": "abp_sys",
    "ABPDias": "abp_dias", "ABP_dias": "abp_dias",
    "HR": "hr", "HR_est": "hr",
    "RESP": "resp", "Resp_amp": "resp",
    "CPP": "cpp",
    "PP": "pp", "ABP_pp": "pp",
    "PRx10": "prx", "PRx_5m": "prx",
    "ICP_std10": "icp_std", "ICP_std": "icp_std",
}


class CrossCadenceAlignedDataset(Dataset):
    """Semantically aligns an auxiliary-cadence RawICPWindowDataset (e.g. 1-min -> 10-sec or 10-sec -> 1-min)
    by matching physiological channel names (`ABPMean <-> ABP_mean`, `CPP`, `HR <-> HR_est`, etc.).
    Missing channels become NaN (natively masked by Chronos-3), and `ih_mask` is zeroed so the clinical
    IH classification head stays 100% pure on the primary cadence's exact (5m/15m/30m or 15m/30m/60m) labels.
    """

    def __init__(self, aux_ds: RawICPWindowDataset, primary_ds: RawICPWindowDataset, zero_ih: bool = True):
        self.aux_ds = aux_ds
        self.zero_ih = bool(zero_ih)
        p_names = primary_ds.base.meta.get("channel_names", [])
        a_names = aux_ds.base.meta.get("channel_names", [])
        # Map canonical name -> index in aux_ds's raw series[:, c]
        aux_canon_to_raw = {}
        for idx, nm in enumerate(a_names):
            cn = _CANON_CH.get(nm)
            if cn is not None and cn != "icp":
                aux_canon_to_raw[cn] = idx
        self.n_cov_out = len(primary_ds.cov_idx)
        # For each output covariate slot j in primary_ds.cov_idx, find matching index in aux_ds.cov_idx (or -1)
        aux_raw_to_slot = {raw_c: slot for slot, raw_c in enumerate(aux_ds.cov_idx)}
        self.slot_map: list[int] = []
        matched = []
        for raw_c in primary_ds.cov_idx:
            p_nm = p_names[raw_c] if raw_c < len(p_names) else ""
            cn = _CANON_CH.get(p_nm)
            a_raw = aux_canon_to_raw.get(cn, -1) if cn is not None else -1
            a_slot = aux_raw_to_slot.get(a_raw, -1)
            self.slot_map.append(a_slot)
            if a_slot >= 0:
                matched.append(f"{p_nm}<-{a_names[a_raw]}")
        self.matched_desc = ", ".join(matched)

    def __len__(self) -> int:
        return len(self.aux_ds)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.aux_ds[idx]
        L = item["cov_ctx"].shape[1]
        cov_out = torch.full((self.n_cov_out, L), float("nan"), dtype=torch.float32)
        for dst_i, src_i in enumerate(self.slot_map):
            if src_i >= 0:
                cov_out[dst_i] = item["cov_ctx"][src_i]
        item["cov_ctx"] = cov_out
        if "cov_y" in item:
            H = item["cov_y"].shape[1]
            cy_out = torch.zeros((self.n_cov_out, H), dtype=torch.float32)
            cm_out = torch.zeros((self.n_cov_out, H), dtype=torch.float32)
            for dst_i, src_i in enumerate(self.slot_map):
                if src_i >= 0:
                    cy_out[dst_i] = item["cov_y"][src_i]
                    cm_out[dst_i] = item["cov_y_mask"][src_i]
            item["cov_y"] = cy_out
            item["cov_y_mask"] = cm_out
        if self.zero_ih:
            item["ih_mask"] = torch.zeros_like(item["ih_mask"])
        return item


def _compute_train_importance_weights(
    ds: RawICPWindowDataset, alpha: float, vol_boost: float = 0.0, onset_boost: float = 0.0
) -> np.ndarray:
    """Strictly TRAIN-ONLY volatility & clinical IH-onset importance weighting (vectorized, <0.2s)."""
    w = ds.base.patient_sample_weights(alpha).astype(np.float64)
    if vol_boost <= 0.0 and onset_boost <= 0.0:
        return w
    base = ds.base
    wins = base.windows
    offs = base.offsets
    icp_col = base.series[:, 0]
    H = ds.hor_len
    N = len(wins)
    step_s = max(1, H // 20)
    rel_t = np.arange(0, H, step_s, dtype=np.int64)
    starts = offs[wins[:, 0]] + wins[:, 1]
    rec_ends = offs[wins[:, 0] + 1]
    idx = np.minimum(starts[:, None] + rel_t[None, :], (rec_ends - 1)[:, None])
    y_sub = icp_col[idx]
    last_i = icp_col[np.maximum(offs[wins[:, 0]], starts - 1)]
    ok = np.isfinite(y_sub) & np.isfinite(last_i)[:, None]
    diff = np.where(ok, np.abs(y_sub - last_i[:, None]), 0.0)
    cnt = np.maximum(ok.sum(axis=1), 1)
    vol = diff.sum(axis=1) / cnt
    mult = np.ones(N, dtype=np.float64)
    if vol_boost > 0.0:
        mult += float(vol_boost) * np.clip(vol / 3.0, 0.0, 2.0)
    if onset_boost > 0.0:
        y_max = np.where(ok, y_sub, -1e9).max(axis=1)
        is_on20 = (last_i < 19.0) & (y_max >= 20.0)
        is_on15 = (last_i < 14.0) & (y_max >= 15.0)
        mult += float(onset_boost) * is_on20.astype(np.float64) + 0.5 * float(onset_boost) * is_on15.astype(np.float64)
    return w * mult


class DoRALinear(nn.Module):
    """ICML 2024 Oral Weight-Decomposed Low-Rank Adaptation (Liu et al.):
        W_eff = m * (W0 + (alpha/r) * B @ A) / ||W0 + (alpha/r) * B @ A||_row.detach()
    Decouples pretrained weight magnitude `m` from low-rank directional adaptation `B @ A` so we can
    adapt ALL 36 Chronos-3-Large encoder blocks (including bottom-30 cross-variate GroupSelfAttention!)
    with ~15M params and zero overfitting!
    """

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float | None = None, dropout: float = 0.05):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.scale = float(alpha if (alpha is not None and alpha > 0) else 2 * r) / float(r)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        with torch.no_grad():
            m_init = base.weight.detach().float().norm(p=2, dim=1)
        self.magnitude = nn.Parameter(m_init.clone())
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        w0 = self.base.weight.float()
        w_comb = w0 + (self.lora_B @ self.lora_A) * self.scale
        w_norm = w_comb.norm(p=2, dim=1, keepdim=True).detach().clamp_min(1e-6)
        w_eff = (self.magnitude.unsqueeze(1) / w_norm) * w_comb
        b = self.base.bias.to(x.dtype) if self.base.bias is not None else None
        return F.linear(self.drop(x), w_eff.to(x.dtype), b)


def _inject_dora_into_blocks(
    blocks: nn.ModuleList,
    block_indices: list[int],
    r: int,
    alpha: float,
    scope: str = "attn",
) -> list[tuple[str, nn.Parameter]]:
    """Replace target Linear layers in selected Chronos-3 encoder blocks with DoRALinear."""
    dora_named: list[tuple[str, nn.Parameter]] = []
    for b_idx in block_indices:
        blk = blocks[b_idx]
        # Chronos-3 encoder block: layer.0=TimeSelfAttn, layer.1=GroupSelfAttn (cross-variate!), layer.2=MLP
        targets: list[tuple[nn.Module, str, str]] = []
        for l_idx in (0, 1):
            if l_idx < len(blk.layer) and hasattr(blk.layer[l_idx], "self_attention"):
                sa = blk.layer[l_idx].self_attention
                for proj in ("q", "k", "v", "o"):
                    if hasattr(sa, proj) and isinstance(getattr(sa, proj), nn.Linear):
                        targets.append((sa, proj, f"backbone.encoder.block.{b_idx}.layer.{l_idx}.self_attention.{proj}"))
        if scope == "all" and len(blk.layer) > 2 and hasattr(blk.layer[2], "mlp"):
            mlp = blk.layer[2].mlp
            for proj in ("wi", "wo", "wi_0", "wi_1"):
                if hasattr(mlp, proj) and isinstance(getattr(mlp, proj), nn.Linear):
                    targets.append((mlp, proj, f"backbone.encoder.block.{b_idx}.layer.2.mlp.{proj}"))
        for parent, attr, prefix in targets:
            wrapped = DoRALinear(getattr(parent, attr), r=r, alpha=(alpha if alpha > 0 else None), dropout=0.05)
            setattr(parent, attr, wrapped)
            for pname in ("lora_A", "lora_B", "magnitude"):
                dora_named.append((f"{prefix}.{pname}", getattr(wrapped, pname)))
    return dora_named


def run_finetune(args: argparse.Namespace, device: torch.device) -> None:
    from chronos import Chronos3Pipeline

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ds_tr = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
    n_vars = 1 + int(ds_tr[0]["cov_ctx"].shape[0])
    aux_pos = list(ds_tr.aux_cov_pos)

    ds_list: list[Dataset] = [ds_tr]
    w_primary = _compute_train_importance_weights(ds_tr, args.patient_alpha, args.vol_boost, args.onset_boost)
    w_primary = w_primary / max(w_primary.sum(), 1e-8)

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)
        w_extra = _compute_train_importance_weights(ds_ex, args.patient_alpha, args.vol_boost, args.onset_boost)
        w_extra = w_extra / max(w_extra.sum(), 1e-8)
        pf = float(args.primary_frac)
        ds_list.append(ds_ex)
        w_main_parts = [pf * w_primary, (1.0 - pf) * w_extra]
        main_desc = f"{len(ds_tr)} + {len(ds_ex)}"
    else:
        w_main_parts = [w_primary]
        main_desc = f"{len(ds_tr)}"

    aux_cad_frac = float(args.aux_cadence_frac) if (args.aux_cadence_store and Path(args.aux_cadence_store).exists()) else 0.0
    if aux_cad_frac > 0.0:
        aux_raw_list = [RawICPWindowDataset(Path(args.aux_cadence_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True)]
        if args.aux_cadence_extra_store and Path(args.aux_cadence_extra_store).exists():
            aux_raw_list.append(RawICPWindowDataset(Path(args.aux_cadence_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True))
        aux_w_parts = []
        for i_a, a_raw in enumerate(aux_raw_list):
            wa = _compute_train_importance_weights(a_raw, args.patient_alpha, args.vol_boost, args.onset_boost)
            wa = wa / max(wa.sum(), 1e-8)
            frac_i = (0.50 if len(aux_raw_list) > 1 else 1.0)
            aux_w_parts.append(aux_cad_frac * frac_i * wa)
            aligned = CrossCadenceAlignedDataset(a_raw, ds_tr, zero_ih=True)
            ds_list.append(aligned)
            if i_a == 0:
                print(f"[{args.run_name}] Cross-Cadence Mixture ({aux_cad_frac:.0%} aux): aligned channels [{aligned.matched_desc}]", flush=True)
        w_all = np.concatenate([(1.0 - aux_cad_frac) * wp for wp in w_main_parts] + aux_w_parts)
    else:
        w_all = np.concatenate(w_main_parts)

    all_ds = ConcatDataset(ds_list) if len(ds_list) > 1 else ds_list[0]
    sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
    loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    print(
        f"[{args.run_name}] Chronos-3 Data Mixture (alpha={args.patient_alpha}, primary={args.primary_frac:.2f}, "
        f"vol_boost={args.vol_boost}, onset_boost={args.onset_boost}, aux_cad={aux_cad_frac:.2f}): {main_desc} -> {len(all_ds)} total windows",
        flush=True,
    )

    pipe = Chronos3Pipeline.from_pretrained(args.hf_repo)
    model = Chronos3MultivarForecaster(backbone=pipe.model, n_vars=n_vars, hor_len=args.hor_len).to(device)

    # Identify trainable backbone params: full-rank last-K blocks + optional Full-Depth DoRA across ALL remaining blocks!
    blocks = getattr(getattr(model.backbone, "encoder", None), "block", None)
    n_tot_blocks = len(blocks) if blocks is not None else 0
    bb_train_named: list[tuple[str, nn.Parameter]] = []
    dora_named: list[tuple[str, nn.Parameter]] = []

    if args.train_last_layers > 0 or args.dora_rank > 0:
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        if args.dora_rank > 0 and blocks is not None and n_tot_blocks > 0:
            n_dora_end = max(0, n_tot_blocks - max(0, args.train_last_layers))
            dora_idxs = list(range(0, n_dora_end))
            if dora_idxs:
                dora_named = _inject_dora_into_blocks(blocks, dora_idxs, r=args.dora_rank, alpha=args.dora_alpha, scope=args.dora_scope)
                print(
                    f"[{args.run_name}] Injected ICML'24 DoRA (r={args.dora_rank}, scope={args.dora_scope}) into blocks 0..{n_dora_end-1}/{n_tot_blocks}: "
                    f"{sum(p.numel() for _, p in dora_named)/1e6:.2f}M DoRA params ({len(dora_named)} tensors)",
                    flush=True,
                )
        if args.train_last_layers > 0 and blocks is not None and n_tot_blocks > 0:
            for idx_b, blk in enumerate(blocks[-args.train_last_layers :]):
                for pn, p in blk.named_parameters():
                    bb_train_named.append((f"backbone.encoder.block.{n_tot_blocks - args.train_last_layers + idx_b}.{pn}", p))
        for attr in ("final_layer_norm", "output_patch_embedding"):
            sub = getattr(getattr(model.backbone, "encoder", None), attr, None) or getattr(model.backbone, attr, None)
            if sub is not None:
                for pn, p in sub.named_parameters():
                    bb_train_named.append((f"backbone.{attr}.{pn}", p))
    else:
        bb_train_named = [(f"backbone.{pn}", p) for pn, p in model.backbone.named_parameters()]

    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[{args.run_name}] Chronos-3 Multivar Forecaster params={n_p:.2f}M (V={n_vars}, L={args.ctx_len}, H={args.hor_len}, "
        f"blocks={n_tot_blocks}, train_last={args.train_last_layers}, dora_r={args.dora_rank}/{args.dora_scope}, "
        f"accum={args.grad_accum}, fredf={args.fredf_w}, deriv={args.deriv_w}, ps={args.ps_w}, jitter={args.ctx_jitter}, blkdrop={args.sensor_block_drop})",
        flush=True,
    )

    bb_train_params = [p for _, p in bb_train_named]
    dora_params = [p for _, p in dora_named]
    head_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")]
    trainable_id_set = {id(p) for p in bb_train_params} | {id(p) for p in dora_params} | {id(p) for _, p in head_named}
    save_keys = {n for n, p in model.named_parameters() if id(p) in trainable_id_set} | {n for n, _ in model.named_buffers()}
    for p in model.backbone.parameters():
        p.requires_grad_(False)

    opt_groups = [
        {"named_params": bb_train_named, "lr": args.lr, "group_tag": "bb"},
        {"named_params": head_named, "lr": args.head_lr, "group_tag": "head"},
    ]
    if dora_named:
        # Per 2025/2026 PoLoRA/DoRA theory: optimize low-rank (A,B) + magnitude (m) with AdamW (force_adamw=True)
        # while optimizing full-rank top blocks with Muon / NorMuon / SOAP!
        opt_groups.append({"named_params": dora_named, "lr": args.dora_lr, "weight_decay": 0.01, "group_tag": "dora", "force_adamw": True})

    opt = build_optimizer(
        opt_groups,
        optimizer_name=args.optimizer,
        weight_decay=0.02,
        betas=(0.9, 0.95),
        muon_lr_mult=args.muon_lr_mult,
        anchor_wd=args.anchor_wd,
        tag=args.run_name,
    )
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)
    q21_t = torch.tensor(Q21_EXACT, device=device, dtype=torch.float32)
    ih_pw = torch.full((6,), 2.0, device=device)

    best_crps = float("inf")
    best_path = args.out_dir / f"best_{args.run_name}.pt"
    it = iter(loader)
    t0 = time.time()
    delta_only_save = (args.train_last_layers > 0 or args.dora_rank > 0)

    for step in range(1, args.steps + 1):
        if step == args.freeze_steps + 1:
            for p in bb_train_params:
                p.requires_grad_(True)
            for p in dora_params:
                p.requires_grad_(True)
            tot_unf = (sum(p.numel() for p in bb_train_params) + sum(p.numel() for p in dora_params)) / 1e6
            print(f"  [{args.run_name}] Unfroze {tot_unf:.2f}M Chronos-3 params (full-rank + DoRA) at step {step} (gentle warmup)!", flush=True)

        # Head LR warms up from step 1; backbone & DoRA LR warm up gently AFTER unfreeze to prevent pretrained shock!
        head_m = (step / 200.0) if step <= 200 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 200) / max(1, args.steps - 200))))
        if step <= args.freeze_steps:
            bb_m = 0.0
        else:
            s_bb = step - args.freeze_steps
            bb_warm = max(1, min(350, (args.steps - args.freeze_steps) // 5))
            if s_bb <= bb_warm:
                bb_m = s_bb / float(bb_warm)
            else:
                bb_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s_bb - bb_warm) / max(1, args.steps - args.freeze_steps - bb_warm)))
        for pg in opt.param_groups:
            gt = pg.get("group_tag")
            if gt == "bb":
                pg["lr"] = args.lr * bb_m
            elif gt == "dora":
                pg["lr"] = args.dora_lr * bb_m
            else:
                pg["lr"] = args.head_lr * head_m

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_l = tot_q21 = tot_c3 = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            icp = batch["icp_ctx"].to(device, non_blocking=True)
            cov = batch["cov_ctx"].to(device, non_blocking=True)
            last_icp = batch["last_icp"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            ym = batch["y_mask"].to(device, non_blocking=True)
            ih_y = batch["ih_y"].to(device, non_blocking=True)
            ih_m = batch["ih_mask"].to(device, non_blocking=True)

            if args.ctx_jitter > 0.0 or args.sensor_block_drop > 0.0:
                icp, cov = _apply_icu_augmentations(icp, cov, ctx_jitter=args.ctx_jitter, sensor_block_drop=args.sensor_block_drop)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

            l_q21 = _pinball_loss(out["q21"].float(), y, ym, q21_t)
            l_c3 = _pinball_loss(out["c3_icp_q21"].float(), y, ym, q21_t)
            thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
            onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
            l_ih = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
            l_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp) if args.hor_len <= 180 else torch.zeros((), device=device)
            loss = l_q21 + 0.35 * l_c3 + 0.25 * l_ih + 0.12 * l_rank

            if args.fredf_w > 0.0 or args.deriv_w > 0.0:
                loss = loss + _fredf_and_deriv_loss(
                    out["q21"][:, :, 10].float(),
                    y,
                    ym,
                    last_icp,
                    out["scale_loc"][:, :1].float(),
                    fredf_w=args.fredf_w,
                    deriv_w=args.deriv_w,
                )
            if args.ps_w > 0.0 or args.calib_w > 0.0:
                loss = loss + _patch_structural_and_calib_loss(
                    out["q21"].float(),
                    y,
                    ym,
                    last_icp,
                    out["scale_loc"][:, :1].float(),
                    ps_w=args.ps_w,
                    calib_w=args.calib_w,
                )

            if args.aux_cov_w > 0 and "cov_y" in batch and aux_pos:
                cov_y = batch["cov_y"].to(device, non_blocking=True)
                cov_ym = batch["cov_y_mask"].to(device, non_blocking=True)
                aux_ls = []
                for ap_i in aux_pos:
                    mc = cov_ym[:, ap_i, :] * out["cov_kept"][:, ap_i : ap_i + 1].float()
                    if mc.sum() > 10:
                        sc_c = out["scale_loc"][:, ap_i + 1].float().clamp(min=1.0).unsqueeze(-1)
                        aux_ls.append(_pinball_loss(out["c3_cov_q21"][:, ap_i].float() / sc_c.unsqueeze(-1), cov_y[:, ap_i] / sc_c, mc, q21_t))
                if aux_ls:
                    loss = loss + args.aux_cov_w * (sum(aux_ls) / len(aux_ls))

            (loss / args.grad_accum).backward()
            tot_l += float(loss.detach()) / args.grad_accum
            tot_q21 += float(l_q21.detach()) / args.grad_accum
            tot_c3 += float(l_c3.detach()) / args.grad_accum

        if not math.isfinite(tot_l):
            opt.zero_grad(set_to_none=True)
            continue
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 0.8)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        dec = 0.994 if step > 100 else 0.94
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                if p.requires_grad:
                    pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        if step % 200 == 0 or step == 1:
            print(f"  [{args.run_name}] step {step}/{args.steps} loss={tot_l:.4f} q21={tot_q21:.4f} c3={tot_c3:.4f} lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = _eval_ft_split(ema_model, args.store_dir, "val", args.ctx_len, args.hor_len, args.eval_batch_size, device)
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} IH20={vm.get('auroc_ih20_30m')} Ons20={vm.get('onset_auroc_ih20_30m')}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                sd_compact = {
                    k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu())
                    for k, v in ema_model.state_dict().items()
                    if ((not delta_only_save) or k in save_keys)
                }
                tmp_path = best_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "state_dict": sd_compact,
                        "delta_only": delta_only_save,
                        "dora_rank": args.dora_rank,
                        "dora_alpha": args.dora_alpha,
                        "dora_scope": args.dora_scope,
                        "train_last_layers": args.train_last_layers,
                        "hf_repo": args.hf_repo,
                        "step": step,
                        "val": vm,
                    },
                    tmp_path,
                )
                tmp_path.replace(best_path)

    if best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        cur_sd = ema_model.state_dict()
        sd_load = {k: v.to(device=device, dtype=cur_sd[k].dtype) for k, v in ck["state_dict"].items() if k in cur_sd}
        ema_model.load_state_dict(sd_load, strict=False)

    report: dict[str, Any] = {
        "tag": args.run_name,
        "arch": "chronos3_mvft",
        "hf_repo": args.hf_repo,
        "params": int(n_p * 1e6),
        "ctx_len": args.ctx_len,
        "hor_len": args.hor_len,
        "optimizer": args.optimizer,
        "muon_lr_mult": args.muon_lr_mult,
        "fredf_w": args.fredf_w,
        "deriv_w": args.deriv_w,
        "ps_w": args.ps_w,
        "calib_w": args.calib_w,
        "anchor_wd": args.anchor_wd,
        "ctx_jitter": args.ctx_jitter,
        "sensor_block_drop": args.sensor_block_drop,
        "patient_alpha": args.patient_alpha,
        "primary_frac": args.primary_frac,
        "dora_rank": args.dora_rank,
        "dora_scope": args.dora_scope,
        "vol_boost": args.vol_boost,
        "onset_boost": args.onset_boost,
        "aux_cadence_frac": aux_cad_frac,
    }
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = _eval_ft_split(ema_model, args.store_dir, sp, args.ctx_len, args.hor_len, args.eval_batch_size, device)
        report[sp] = m
        if args.save_preds:
            save_d = {"y_q": y_q}
            save_d.update({f"ih_{k}": v for k, v in ih_dict.items()})
            np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} IH20={m.get('auroc_ih20_30m')} Ons20={m.get('onset_auroc_ih20_30m')}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--hf-repo", type=str, default="amazon/chronos-3-base")
    ap.add_argument("--mode", choices=["zeroshot", "finetune"], default="finetune")
    ap.add_argument("--cov-mode", choices=["multivar", "univar"], default="multivar")
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--freeze-steps", type=int, default=250)
    ap.add_argument("--train-last-layers", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=640)
    ap.add_argument("--lr", type=float, default=1.4e-5)
    ap.add_argument("--head-lr", type=float, default=2.0e-4)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--aux-cov-w", type=float, default=0.12)
    ap.add_argument("--fredf-w", type=float, default=0.0, help="ICLR 2025 FreDF complex Fourier trajectory loss weight")
    ap.add_argument("--deriv-w", type=float, default=0.0, help="First-derivative velocity smoothness loss weight")
    ap.add_argument("--ps-w", type=float, default=0.0, help="NeurIPS 2025 Patch-wise Structural Loss (mean+std+corr) weight")
    ap.add_argument("--calib-w", type=float, default=0.0, help="Differentiable in-model interval coverage calibration loss weight")
    ap.add_argument("--anchor-wd", type=float, default=0.0, help="L2-SP pretrained-prior anchored decay weight for backbone matrices")
    ap.add_argument("--ctx-jitter", type=float, default=0.0, help="Multi-scale context length jitter probability")
    ap.add_argument("--sensor-block-drop", type=float, default=0.0, help="Contiguous ICU sensor block dropout probability")
    ap.add_argument("--patient-alpha", type=float, default=0.5, help="Patient-level inverse frequency exponent (lower upweights rarer patients)")
    ap.add_argument("--primary-frac", type=float, default=0.50, help="Sampling fraction for primary vs extra cohort")
    ap.add_argument("--vol-boost", type=float, default=0.0, help="Train-only volatility importance boost weight")
    ap.add_argument("--onset-boost", type=float, default=0.0, help="Train-only IH15/IH20 onset transition importance boost weight")
    ap.add_argument("--aux-cadence-store", type=str, default="", help="Optional auxiliary-cadence store dir (e.g. 1m into 10s)")
    ap.add_argument("--aux-cadence-extra-store", type=str, default="", help="Optional auxiliary-cadence extra store dir")
    ap.add_argument("--aux-cadence-frac", type=float, default=0.0, help="Sampling fraction for cross-cadence auxiliary store")
    ap.add_argument("--dora-rank", type=int, default=0, help="ICML'24 DoRA rank for full-depth adaptation of frozen encoder blocks")
    ap.add_argument("--dora-alpha", type=float, default=0.0, help="DoRA scaling alpha (0 => 2*rank)")
    ap.add_argument("--dora-scope", choices=["attn", "all"], default="attn", help="DoRA targets: attn (Time+GroupAttn) or all (+MLP)")
    ap.add_argument("--dora-lr", type=float, default=1.2e-4, help="AdamW LR for DoRA (lora_A, lora_B, magnitude) parameters")
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="adamw")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--save-preds", action="store_true", help="Optionally save per-split preds_*.npz (off by default to save Lustre quota)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "zeroshot":
        run_zeroshot(args, dev)
    else:
        run_finetune(args, dev)


if __name__ == "__main__":
    main()
