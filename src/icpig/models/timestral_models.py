"""Mistral Timestral (zero-shot & native end-to-end multivariate fine-tuning) and Amazon Chronos zero-shot."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from ..dataset import ICPWindowDataset
from ..metrics import evaluate_forecasts, save_eval_report
from ..optim.muon import OPTIMIZER_CHOICES
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, N_QUANTILES, QUANTILES

# Subset of clean, clinically rich covariates for Timestral multivariate / past_cov modes
# Indices in 14-ch Track A: 0=ICP, 1=ABPMean, 2=ABPSys, 3=ABPDias, 4=HR, 5=RESP, 6=SpO2, 7=CVP, 8=CPP, 10=PRx10, 11=ICP_std10
TIMESTRAL_COV_IDX = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]


def _extract_7_quantiles(q21: np.ndarray, levels: tuple[float, ...]) -> np.ndarray:
    """Select our 7 canonical quantiles [0.05,0.10,0.25,0.50,0.75,0.90,0.95] from Timestral's 21 quantiles."""
    lv = np.asarray(levels, dtype=np.float64)
    idx = [int(np.argmin(np.abs(lv - float(q)))) for q in QUANTILES]
    return np.sort(q21[..., idx], axis=-1).astype(np.float32)


class RawICPWindowDataset(Dataset):
    """Returns RAW physical-unit windows (with NaNs preserved!) for Timestral's built-in causal scaler."""

    def __init__(
        self,
        store_dir: Path,
        split: str,
        ctx_len: int = 120,
        hor_len: int = HORIZON_LEN,
        cov_idx: list[int] | None = None,
        max_windows: int | None = None,
        source_filter: str | None = None,
        return_cov_future: bool = False,
        seed: int = 0,
    ):
        self.base = ICPWindowDataset(
            store_dir, split, ctx_len=ctx_len, hor_len=hor_len, mode="multivar",
            max_windows=max_windows, source_filter=source_filter, seed=seed,
        )
        n_total = self.base.series.shape[1]
        self.cov_idx = [c for c in (cov_idx if cov_idx is not None else TIMESTRAL_COV_IDX) if c < n_total]
        self.hor_len = hor_len
        self.ctx_len = ctx_len
        self.return_cov_future = bool(return_cov_future)
        # Identify auxiliary physiological target channels inside cov_idx (ABPMean & CPP)
        ch_names = self.base.meta.get("channel_names", [])
        self.aux_cov_pos = [
            i for i, c in enumerate(self.cov_idx)
            if c < len(ch_names) and ch_names[c] in ("ABPMean", "ABP_mean", "CPP")
        ]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ctx, y, last_icp, pid = self.base.get_raw_window(idx)
        icp_ctx = ctx[:, 0].copy()  # [L]
        cov_ctx = ctx[:, self.cov_idx].T.copy() if self.cov_idx else np.zeros((0, self.ctx_len), np.float32)  # [C_cov, L]
        y_ok = np.isfinite(y)
        y_clean = np.where(y_ok, y, last_icp).astype(np.float32)

        # IH labels [6] (adapt horizons for 10s store hor_len=180)
        ih_y = np.zeros(6, dtype=np.float32)
        ih_m = np.zeros(6, dtype=np.float32)
        if self.hor_len == 60:
            h_list, k_min = IH_HORIZONS, (3, 5, 5)
        else:
            h_list, k_min = (30, 90, min(180, self.hor_len)), (6, 12, 18)
        pos = 0
        for thr in IH_THRESHOLDS:
            for h, km in zip(h_list, k_min):
                if h <= self.hor_len:
                    okw = y_ok[:h]
                    if okw.sum() >= max(3, h // 3):
                        ih_m[pos] = 1.0
                        ih_y[pos] = float(((y[:h] >= thr) & okw).sum() >= km)
                pos += 1

        out = {
            "icp_ctx": torch.from_numpy(icp_ctx),        # [L] (raw mmHg, NaN where missing)
            "cov_ctx": torch.from_numpy(cov_ctx),        # [C_cov, L] (raw physical, NaN where missing)
            "last_icp": torch.tensor(last_icp, dtype=torch.float32),
            "y": torch.from_numpy(y_clean),              # [H]
            "y_mask": torch.from_numpy(y_ok.astype(np.float32)),
            "ih_y": torch.from_numpy(ih_y),
            "ih_mask": torch.from_numpy(ih_m),
            "pid": torch.tensor(pid, dtype=torch.long),
        }
        if self.return_cov_future and self.cov_idx:
            r_idx, anc, _ = int(self.base.windows[idx, 0]), int(self.base.windows[idx, 1]), int(self.base.windows[idx, 2])
            off = int(self.base.offsets[r_idx])
            rec_end = int(self.base.offsets[r_idx + 1])
            y_end = min(rec_end, off + anc + self.hor_len)
            fc_avail = self.base.series[off + anc : y_end, :][:, self.cov_idx].T.copy()  # [C_cov, H_avail]
            if fc_avail.shape[1] == self.hor_len:
                fut_cov = fc_avail
            else:
                fut_cov = np.full((len(self.cov_idx), self.hor_len), np.nan, dtype=np.float32)
                fut_cov[:, : fc_avail.shape[1]] = fc_avail
            fc_ok = np.isfinite(fut_cov)
            out["cov_y"] = torch.from_numpy(np.where(fc_ok, fut_cov, 0.0).astype(np.float32))
            out["cov_y_mask"] = torch.from_numpy(fc_ok.astype(np.float32))
        return out


# ---------------------------------------------------------------------------
# 1. Zero-shot Timestral (univar | past_cov | joint)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_timestral_zeroshot(
    store_dir: Path,
    out_dir: Path,
    model_id: str = "mistralai/Timestral-28M",
    cov_mode: str = "univar",
    ctx_len: int = 120,
    hor_len: int = HORIZON_LEN,
    batch_size: int = 256,
    symmetric: bool = True,
    run_name: str = "",
) -> None:
    from timestral import TimestralForecaster, load_model

    os.environ["HF_HUB_OFFLINE"] = "1"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Timestral-ZS] loading {model_id} cov_mode={cov_mode} ctx={ctx_len} hor={hor_len} dev={dev}", flush=True)
    try:
        model = load_model(model_id, device=dev, dtype=torch.float32, local_files_only=True)
    except Exception:
        model = load_model(model_id, device=dev, dtype=torch.float32, local_files_only=False)
    fc = TimestralForecaster(model)
    levels = fc.quantile_levels

    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    metrics: dict[str, Any] = {"model_id": model_id, "cov_mode": cov_mode, "ctx_len": ctx_len, "hor_len": hor_len}
    tag = run_name or f"timestral_{model_id.split('-')[-1].lower()}_zs_{cov_mode}_L{ctx_len}"

    for sp in eval_splits:
        ds = RawICPWindowDataset(store_dir, sp, ctx_len=ctx_len, hor_len=hor_len)
        if len(ds) == 0:
            continue
        t0 = time.time()
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        q_preds = []
        y_trues, last_icps, pids = [], [], []
        for batch in loader:
            icp = batch["icp_ctx"].to(dev)  # [B, L]
            cov = batch["cov_ctx"].to(dev)  # [B, C, L]
            if cov_mode == "univar":
                out = fc.forecast(icp[:, None, :], hor_len, symmetric_averaging=symmetric, clip_nonnegative=False)
                q21 = out.quantiles[:, 0].float().cpu().numpy()  # [B, H, 21]
            elif cov_mode == "past_cov":
                # Drop covariates that are 100% NaN across the entire batch to avoid degenerate scaling
                valid_c = torch.isfinite(cov).any(dim=(0, 2))
                if valid_c.any():
                    out = fc.forecast(
                        icp[:, None, :], hor_len,
                        past_covariates=cov[:, valid_c, :],
                        symmetric_averaging=symmetric, clip_nonnegative=False,
                    )
                else:
                    out = fc.forecast(icp[:, None, :], hor_len, symmetric_averaging=symmetric, clip_nonnegative=False)
                q21 = out.quantiles[:, 0].float().cpu().numpy()
            elif cov_mode == "joint":
                valid_c = torch.isfinite(cov).any(dim=(0, 2))
                joint = torch.cat([icp[:, None, :], cov[:, valid_c, :]], dim=1) if valid_c.any() else icp[:, None, :]
                out = fc.forecast(joint, hor_len, symmetric_averaging=symmetric, clip_nonnegative=False)
                q21 = out.quantiles[:, 0].float().cpu().numpy()
            else:
                raise ValueError(f"Unknown cov_mode: {cov_mode}")

            q_preds.append(_extract_7_quantiles(q21, levels))
            y_m = batch["y_mask"].numpy().astype(bool)
            y_raw = np.where(y_m, batch["y"].numpy(), np.nan)
            y_trues.append(y_raw)
            last_icps.append(batch["last_icp"].numpy())
            pids.append(batch["pid"].numpy())

        y_q = np.concatenate(q_preds, axis=0)
        y_true = np.concatenate(y_trues, axis=0)
        last_icp = np.concatenate(last_icps, axis=0)
        pid_arr = np.concatenate(pids, axis=0)
        m = evaluate_forecasts(y_true, y_q, last_icp, pid_arr)
        metrics[sp] = m
        np.savez_compressed(out_dir / f"preds_{tag}_{sp}.npz", y_q=y_q)
        print(
            f"  [{tag}] {sp} ({len(ds)} win, {time.time()-t0:.1f}s): "
            f"MAE={m.get('mae_all')} CRPS={m.get('crps_all')} Skill={m.get('skill_all')} "
            f"Cov90={m.get('cov90_all')} IH20_30m={m.get('auroc_ih20_30m')} OnsetIH20={m.get('onset_auroc_ih20_30m')}",
            flush=True,
        )

    save_eval_report(out_dir / f"metrics_{tag}.json", metrics)


# ---------------------------------------------------------------------------
# 2. Zero-shot Amazon Chronos-Bolt / Chronos-2 comparison (non-Chinese!)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_chronos_zeroshot(
    store_dir: Path,
    out_dir: Path,
    model_id: str = "amazon/chronos-bolt-base",
    cov_mode: str = "univar",
    ctx_len: int = 120,
    hor_len: int = HORIZON_LEN,
    batch_size: int = 256,
) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Chronos-ZS] loading {model_id} cov_mode={cov_mode} ctx={ctx_len} hor={hor_len} dev={dev}", flush=True)
    is_v2 = "chronos-2" in model_id.lower()
    if is_v2:
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained(model_id, device_map=dev, dtype=torch.bfloat16, local_files_only=True)
    else:
        from chronos import BaseChronosPipeline
        pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=dev, torch_dtype=torch.bfloat16, local_files_only=True)

    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    tag = model_id.split("/")[-1].replace("-", "_") + f"_zs_{cov_mode}_L{ctx_len}"
    metrics: dict[str, Any] = {"model_id": model_id, "cov_mode": cov_mode, "ctx_len": ctx_len, "hor_len": hor_len}
    q_levels = QUANTILES.tolist()

    for sp in eval_splits:
        ds = RawICPWindowDataset(store_dir, sp, ctx_len=ctx_len, hor_len=hor_len)
        if len(ds) == 0:
            continue
        t0 = time.time()
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
        q_preds, y_trues, last_icps, pids = [], [], [], []
        for batch in loader:
            icp = batch["icp_ctx"]  # [B, L]
            cov = batch["cov_ctx"]  # [B, C, L]
            if is_v2:
                if cov_mode == "joint":
                    valid_c = torch.isfinite(cov).any(dim=(0, 2))
                    inp = torch.cat([icp[:, None, :], cov[:, valid_c, :]], dim=1) if valid_c.any() else icp[:, None, :]
                else:
                    inp = icp[:, None, :]
                q_list, _ = pipe.predict_quantiles(inp, prediction_length=hor_len, quantile_levels=q_levels)
                qb = torch.stack([t[0] for t in q_list], dim=0).float().cpu().numpy()
            else:
                q_t, _ = pipe.predict_quantiles(icp, prediction_length=hor_len, quantile_levels=q_levels)
                qb = q_t.float().cpu().numpy()  # [B, H, Q]
            q_preds.append(np.sort(qb, axis=-1).astype(np.float32))
            y_m = batch["y_mask"].numpy().astype(bool)
            y_trues.append(np.where(y_m, batch["y"].numpy(), np.nan))
            last_icps.append(batch["last_icp"].numpy())
            pids.append(batch["pid"].numpy())

        y_q = np.concatenate(q_preds, axis=0)
        y_true = np.concatenate(y_trues, axis=0)
        last_icp = np.concatenate(last_icps, axis=0)
        pid_arr = np.concatenate(pids, axis=0)
        m = evaluate_forecasts(y_true, y_q, last_icp, pid_arr)
        metrics[sp] = m
        np.savez_compressed(out_dir / f"preds_{tag}_{sp}.npz", y_q=y_q)
        print(
            f"  [{tag}] {sp} ({len(ds)} win, {time.time()-t0:.1f}s): "
            f"MAE={m.get('mae_all')} CRPS={m.get('crps_all')} Skill={m.get('skill_all')} "
            f"IH20_30m={m.get('auroc_ih20_30m')} OnsetIH20={m.get('onset_auroc_ih20_30m')}",
            flush=True,
        )

    save_eval_report(out_dir / f"metrics_{tag}.json", metrics)


# ---------------------------------------------------------------------------
# 3. End-to-End Native Fine-Tuning of Mistral Timestral (28M / 123M / 209M)
# ---------------------------------------------------------------------------
class TimestralNativeFT(nn.Module):
    """End-to-end differentiable fine-tuning wrapper around TimestralModel.predict_block.

    V2 upgrades:
      - Forward hook captures Timestral's final out_norm decoder hidden states [B, 2*D] for target ICP!
      - Analytical smooth exceedance logits from all 21 quantiles + decoder hidden states + anchor ICP
        power a calibrated residual clinical IH head (fixing Wave 1's weak standalone IH head!).
    """

    def __init__(self, model, cov_mode: str = "past_cov", hor_len: int = HORIZON_LEN):
        super().__init__()
        self.model = model
        self.cov_mode = cov_mode
        self.hor_len = hor_len
        self.ps = model.config.patch_size
        self.horizon_patches = math.ceil(hor_len / self.ps)
        self.d_model = model.config.d_model
        levels = tuple(model.config.quantile_knots)
        self.register_buffer("q21_levels", torch.tensor(levels, dtype=torch.float32))
        lv = np.asarray(levels, dtype=np.float64)
        self.q7_idx = [int(np.argmin(np.abs(lv - float(q)))) for q in QUANTILES]

        # Capture transformer out_norm hidden state via clean forward hook
        self._last_h: torch.Tensor | None = None
        self.model.transformer.out_norm.register_forward_hook(self._save_h)

        # Residual IH head fusing: decoder hidden (2*D) + analytical exceedance probs (6) + q21 summaries (126) + anchor (3)
        in_ih = 2 * self.d_model + 6 + 126 + 3
        self.ih_head = nn.Sequential(
            nn.LayerNorm(in_ih),
            nn.Linear(in_ih, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 6),
        )
        # Learnable calibration scale & bias on analytical exceedance logit so Step 0 starts at ~0.96+ AUROC!
        self.ih_alpha = nn.Parameter(torch.ones(6))
        self.ih_beta = nn.Parameter(torch.zeros(6))

    def _save_h(self, _mod, _inp, out: torch.Tensor) -> None:
        self._last_h = out

    def _assemble_packed(self, icp_ctx: torch.Tensor, cov_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
        from timestral.forecaster import ffill_with_mask, pad_to_patch
        from timestral.model import ROLE_PAST_COV, ROLE_TARGET

        B, L = icp_ctx.shape
        dev = icp_ctx.device
        icp_obs = torch.isfinite(icp_ctx)
        icp_val = torch.where(icp_obs, icp_ctx, torch.zeros_like(icp_ctx))
        icp_ff = ffill_with_mask(icp_val[:, None, :], icp_obs[:, None, :])  # [B, 1, L]

        if self.cov_mode == "univar" or cov_ctx.shape[1] == 0:
            rows = icp_ff
            mask = icp_obs[:, None, :]
            rows, mask = pad_to_patch(rows, mask, self.ps)
            V = 1
            group_ids = torch.arange(B, device=dev)
            return rows.reshape(B, -1), mask.reshape(B, -1), group_ids, None, V

        cov_obs = torch.isfinite(cov_ctx)
        cov_val = torch.where(cov_obs, cov_ctx, torch.zeros_like(cov_ctx))
        rows = torch.cat([icp_ff, cov_val], dim=1)         # [B, 1+C, L]
        mask = torch.cat([icp_obs[:, None, :], cov_obs], dim=1)
        rows, mask = pad_to_patch(rows, mask, self.ps)
        V = rows.shape[1]
        group_ids = torch.arange(B, device=dev).repeat_interleave(V)

        if self.cov_mode == "past_cov":
            roles = [ROLE_TARGET] + [ROLE_PAST_COV] * (V - 1)
            role_ids = torch.tensor(roles, dtype=torch.long, device=dev).repeat(B)
        elif self.cov_mode == "joint":
            role_ids = None  # all rows are ROLE_TARGET (joint forecasting!)
        else:
            raise ValueError(f"Unknown cov_mode: {self.cov_mode}")

        return rows.reshape(B * V, -1), mask.reshape(B * V, -1), group_ids, role_ids, V

    def forward(
        self, icp_ctx: torch.Tensor, cov_ctx: torch.Tensor, last_icp: torch.Tensor, return_all_q: bool = False
    ) -> tuple[torch.Tensor, ...]:
        self._last_h = None
        inputs, obs, group_ids, role_ids, V = self._assemble_packed(icp_ctx, cov_ctx)
        B = icp_ctx.shape[0]
        q_all = self.model.predict_block(inputs, obs, group_ids, self.horizon_patches, role_ids=role_ids)
        # q_all: [B*V, H_pad, 21] -> reshape [B, V, H, 21]
        q_bv = q_all.view(B, V, -1, q_all.shape[-1])[:, :, : self.hor_len, :]
        q21 = q_bv[:, 0, :, :]  # [B, H, 21]
        q7 = q21[..., self.q7_idx]  # [B, H, 7]

        # Extract target ICP decoder tokens from hooked out_norm output [B*V, N_tot, D]
        h_all = self._last_h.view(B, V, -1, self.d_model)[:, 0, :, :].float()  # [B, N_tot, D]
        h_dec = h_all[:, -self.horizon_patches :, :]
        h_feat = torch.cat([h_dec.mean(dim=1), h_dec[:, -1, :]], dim=-1)  # [B, 2*D]

        # Differentiable analytical exceedance probabilities over [b1, b2, H] for thr=15, 20
        q21_f = q21.float()
        b1 = max(1, self.hor_len // 4)
        b2 = max(b1 + 1, self.hor_len // 2)
        h_slices = (b1, b2, self.hor_len)
        k_tops = (max(1, b1 // 5), max(1, b2 // 6), max(1, self.hor_len // 12))
        an_probs = []
        for thr in IH_THRESHOLDS:
            p_step = torch.sigmoid((q21_f - thr) / 1.5).mean(dim=-1)  # [B, H] smooth exceedance prob
            for hs, kt in zip(h_slices, k_tops):
                topv = torch.topk(p_step[:, :hs], k=min(kt, hs), dim=1).values.mean(dim=1)
                an_probs.append(topv)
        an_p = torch.stack(an_probs, dim=-1).clamp(1e-4, 1.0 - 1e-4)  # [B, 6]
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
            return q21, q7, ih_logits, q_bv
        return q21, q7, ih_logits


def _onset_ranking_loss(
    ih_logits: torch.Tensor, ih_y: torch.Tensor, ih_mask: torch.Tensor, last_icp: torch.Tensor
) -> torch.Tensor:
    """Differentiable pairwise AUROC surrogate targeting New-Onset IH (last_icp < thr - 1.0)."""
    thrs = (15.0, 15.0, 15.0, 20.0, 20.0, 20.0)
    losses = []
    for j, thr in enumerate(thrs):
        onset = (ih_mask[:, j] > 0.5) & (last_icp < (thr - 1.0))
        if onset.sum() < 4:
            continue
        yj = ih_y[onset, j]
        lj = ih_logits[onset, j].float()
        pos = lj[yj > 0.5]
        neg = lj[yj <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        w_thr = 1.5 if thr >= 20.0 else 1.0
        losses.append(w_thr * F.softplus(-diff + 0.25).mean())
    if not losses:
        return torch.zeros((), device=ih_logits.device)
    return sum(losses) / len(losses)


def run_timestral_finetune(
    store_dir: Path,
    out_dir: Path,
    model_id: str = "mistralai/Timestral-28M",
    cov_mode: str = "past_cov",
    ctx_len: int = 120,
    hor_len: int = HORIZON_LEN,
    steps: int = 2500,
    batch_size: int = 64,
    lr: float = 3e-5,
    wd: float = 0.02,
    train_scope: str = "full",
    seed: int = 42,
    max_train: int | None = None,
    run_name: str = "",
    patient_balanced: bool = False,
    ema_decay: float = 0.992,
    aux_cov_w: float = 0.0,
    source_filter: str | None = None,
    init_ckpt: str = "",
    cov_drop_p: float = 0.0,
    onset_rank_w: float = 0.0,
    onset_bce_mult: float = 1.0,
    grad_accum: int = 1,
    ft_extra_store: str = "",
    optimizer_name: str = "adamw",
    muon_lr_mult: float = 1.5,
    fredf_w: float = 0.0,
    deriv_w: float = 0.0,
    patient_alpha: float = 0.5,
    vol_boost: float = 0.0,
    onset_boost: float = 0.0,
    anchor_wd: float = 0.0,
    save_preds: bool = False,
) -> None:
    import copy
    from timestral import load_model

    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = run_name or f"timestral_{model_id.split('-')[-1].lower()}_ft_{cov_mode}_{train_scope}_L{ctx_len}"
    print(f"[{tag}] loading {model_id} cov={cov_mode} scope={train_scope} ctx={ctx_len} hor={hor_len} bs={batch_size} lr={lr} steps={steps} aux={aux_cov_w} src={source_filter}", flush=True)

    try:
        base_model = load_model(model_id, device="cpu", dtype=torch.float32, local_files_only=True)
    except Exception:
        base_model = load_model(model_id, device="cpu", dtype=torch.float32, local_files_only=False)
    net = TimestralNativeFT(base_model, cov_mode=cov_mode, hor_len=hor_len).to(dev)
    if init_ckpt and Path(init_ckpt).exists():
        print(f"[{tag}] Warm-starting TimestralNativeFT from {init_ckpt}", flush=True)
        ck0 = torch.load(init_ckpt, map_location=dev, weights_only=False)
        sd_src = ck0["state_dict"]
        sd_dst = net.state_dict()
        matched = {k: v for k, v in sd_src.items() if k in sd_dst and v.shape == sd_dst[k].shape}
        net.load_state_dict(matched, strict=False)
        print(f"[{tag}] Loaded {len(matched)}/{len(sd_dst)} shape-matched tensors from init_ckpt", flush=True)
    # Critical: rebuild RoPE inv_freq on target CUDA device!
    net.model.transformer.rope.rebuild_inv_freq()

    # Select trainable parameters
    if train_scope == "full":
        net.requires_grad_(True)
    elif train_scope.startswith("last"):
        k = int(train_scope[4:])
        net.model.requires_grad_(False)
        layers = net.model.transformer.layers
        for blk in layers[-k:]:
            blk.requires_grad_(True)
        net.model.transformer.out_norm.requires_grad_(True)
        net.model.head.requires_grad_(True)
        net.model.representation.forecast_query.requires_grad_(True)
        net.ih_head.requires_grad_(True)
    else:
        raise ValueError(f"Unknown train_scope: {train_scope}")

    n_total = sum(p.numel() for p in net.parameters())
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[{tag}] params total={n_total/1e6:.2f}M trainable={n_train/1e6:.2f}M", flush=True)

    use_aux = (aux_cov_w > 0.0) and (cov_mode == "joint")
    ds_tr = RawICPWindowDataset(
        store_dir, "train", ctx_len=ctx_len, hor_len=hor_len,
        max_windows=max_train, source_filter=source_filter, return_cov_future=use_aux, seed=seed,
    )
    ds_va = RawICPWindowDataset(store_dir, "val", ctx_len=ctx_len, hor_len=hor_len)
    aux_pos = ds_tr.aux_cov_pos if use_aux else []
    if ft_extra_store and Path(ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(
            Path(ft_extra_store), "train", ctx_len=ctx_len, hor_len=hor_len,
            return_cov_future=use_aux, seed=seed + 13,
        )
        ds_all = ConcatDataset([ds_tr, ds_ex])
        print(f"[{tag}] 6.7x EXPANDED FT! primary={len(ds_tr)} + extra={len(ds_ex)} -> total={len(ds_all)} val={len(ds_va)} aux={aux_pos}", flush=True)
        if patient_balanced:
            from .chronos3_eval import _compute_train_importance_weights
            w1 = _compute_train_importance_weights(ds_tr, patient_alpha, vol_boost, onset_boost)
            w2 = _compute_train_importance_weights(ds_ex, patient_alpha, vol_boost, onset_boost)
            # 45% primary (preserves EU Barcelona mix) / 55% extra (837 new MIMIC-III stays!)
            w_all = np.concatenate([0.45 * w1 / max(w1.sum(), 1e-8), 0.55 * w2 / max(w2.sum(), 1e-8)])
            sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(ds_all), replacement=True)
            tr_loader = DataLoader(ds_all, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        else:
            tr_loader = DataLoader(ds_all, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    else:
        print(f"[{tag}] train_windows={len(ds_tr)} val_windows={len(ds_va)} aux_cov_pos={aux_pos}", flush=True)
        if patient_balanced:
            from .chronos3_eval import _compute_train_importance_weights
            w_samp = torch.from_numpy(_compute_train_importance_weights(ds_tr, patient_alpha, vol_boost, onset_boost))
            sampler = WeightedRandomSampler(w_samp, num_samples=len(ds_tr), replacement=True)
            tr_loader = DataLoader(ds_tr, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        else:
            tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=max(batch_size, 128), shuffle=False, num_workers=4, pin_memory=True)

    # EMA copy for smoother, better-calibrated quantiles (note: re-register hook on ema_net cleanly!)
    ema_net = copy.deepcopy(net).to(dev) if ema_decay > 0.0 else None
    if ema_net is not None:
        ema_net.requires_grad_(False)
        ema_net.model.transformer.rope.rebuild_inv_freq()
        # Ensure hook on ema_net points to ema_net._save_h, not net._save_h!
        ema_net.model.transformer.out_norm._forward_hooks.clear()
        ema_net.model.transformer.out_norm.register_forward_hook(ema_net._save_h)

    # Differential LR: backbone 1x, head/ih_head 5x
    from ..optim.muon import build_optimizer

    head_named, bb_decay_named, bb_plain_named = [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("ih_head.") or n.startswith("model.head."):
            head_named.append((n, p))
        elif p.ndim >= 2:
            bb_decay_named.append((n, p))
        else:
            bb_plain_named.append((n, p))

    opt = build_optimizer(
        [
            {"named_params": head_named, "lr": lr * 5.0, "weight_decay": wd, "group_tag": "head"},
            {"named_params": bb_decay_named, "lr": lr, "weight_decay": wd, "group_tag": "bb"},
            {"named_params": bb_plain_named, "lr": lr, "weight_decay": 0.0, "group_tag": "bb_plain"},
        ],
        optimizer_name=optimizer_name,
        weight_decay=wd,
        betas=(0.9, 0.95),
        muon_lr_mult=muon_lr_mult,
        anchor_wd=anchor_wd,
        tag=tag,
    )
    for pg in opt.param_groups:
        pg["mult"] = 5.0 if pg.get("group_tag") == "head" else 1.0
    warmup = max(20, int(0.06 * steps))
    h_w = torch.linspace(1.25, 0.85, hor_len, device=dev).view(1, hor_len, 1)
    ih_pw = torch.full((6,), 2.0, device=dev)

    def lr_at(s: int) -> float:
        if s < warmup:
            return lr * (s + 1) / warmup
        t = (s - warmup) / max(1, steps - warmup)
        return lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * t)))

    @torch.inference_mode()
    def eval_split(eval_mod: nn.Module, ds: RawICPWindowDataset, bs: int) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
        eval_mod.eval()
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
        q7s, ihs, y_trues, licps, pids = [], [], [], [], []
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                _, q7, ih_log = eval_mod(batch["icp_ctx"].to(dev), batch["cov_ctx"].to(dev), batch["last_icp"].to(dev))
            q7s.append(np.sort(q7.float().cpu().numpy(), axis=-1))
            ihs.append(torch.sigmoid(ih_log.float()).cpu().numpy())
            ym = batch["y_mask"].numpy().astype(bool)
            y_trues.append(np.where(ym, batch["y"].numpy(), np.nan))
            licps.append(batch["last_icp"].numpy())
            pids.append(batch["pid"].numpy())
        y_q = np.concatenate(q7s, axis=0)
        ih_arr = np.concatenate(ihs, axis=0)
        ih_dict = {}
        if hor_len == 60:
            pos = 0
            for thr in IH_THRESHOLDS:
                for h in IH_HORIZONS:
                    ih_dict[f"ih{int(thr)}_{h}m"] = ih_arr[:, pos]
                    pos += 1
        m = evaluate_forecasts(np.concatenate(y_trues), y_q, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict or None)
        if eval_mod is net:
            net.train()
        return m, y_q, ih_dict

    best_score = float("inf")
    best_step = 0
    best_path = out_dir / f"best_{tag}.pt"
    eval_every = max(150, steps // 10)

    net.train()
    tr_iter = iter(tr_loader)
    t0 = time.time()
    loss_acc = 0.0
    loss_n = 0

    for step in range(1, steps + 1):
        cur_lr = lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = cur_lr * g["mult"]

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        bad_step = False
        accum_ih_log, accum_ih_y, accum_ih_m, accum_licp = [], [], [], []
        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=dev).view(1, 6)

        for _ga in range(max(1, grad_accum)):
            try:
                batch = next(tr_iter)
            except StopIteration:
                tr_iter = iter(tr_loader)
                batch = next(tr_iter)

            icp_ctx = batch["icp_ctx"].to(dev, non_blocking=True)
            cov_ctx = batch["cov_ctx"].to(dev, non_blocking=True)
            last_icp = batch["last_icp"].to(dev, non_blocking=True)
            y = batch["y"].to(dev, non_blocking=True)
            y_mask = batch["y_mask"].to(dev, non_blocking=True)
            ih_y = batch["ih_y"].to(dev, non_blocking=True)
            ih_mask = batch["ih_mask"].to(dev, non_blocking=True)

            if cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
                drop_ch = torch.rand((cov_ctx.shape[0], cov_ctx.shape[1], 1), device=dev) < cov_drop_p
                cov_ctx = torch.where(drop_ch, torch.full_like(cov_ctx, float("nan")), cov_ctx)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                if use_aux and aux_pos:
                    q21, q7, ih_logits, q_bv = net(icp_ctx, cov_ctx, last_icp, return_all_q=True)
                else:
                    q21, q7, ih_logits = net(icp_ctx, cov_ctx, last_icp)
                    q_bv = None

            q21_f = q21.float()
            err = y[..., None] - q21_f
            ql = net.q21_levels.view(1, 1, -1)
            pin = torch.maximum(ql * err, (ql - 1.0) * err)
            m = y_mask[..., None]
            pin_loss = (pin * h_w * m).sum() / (m.sum() * ql.shape[-1]).clamp_min(1.0)

            med = q7[..., 3].float()
            hub_loss = (F.smooth_l1_loss(med, y, beta=2.0, reduction="none") * y_mask).sum() / y_mask.sum().clamp_min(1.0)
            ih_el = F.binary_cross_entropy_with_logits(ih_logits.float(), ih_y, pos_weight=ih_pw, reduction="none")
            if onset_bce_mult > 1.0:
                ow = torch.where(last_icp[:, None] < (thrs_t - 1.0), onset_bce_mult, 1.0)
                ih_loss = (ih_el * ih_mask * ow).sum() / (ih_mask * ow).sum().clamp_min(1.0)
            else:
                ih_loss = (ih_el * ih_mask).sum() / ih_mask.sum().clamp_min(1.0)

            loss = pin_loss + 0.25 * hub_loss + 0.35 * ih_loss
            if onset_rank_w > 0.0:
                loss = loss + onset_rank_w * _onset_ranking_loss(ih_logits, ih_y, ih_mask, last_icp)
            if fredf_w > 0.0 or deriv_w > 0.0:
                from .chronos3_eval import _fredf_and_deriv_loss
                icp_s = icp_ctx[:, -min(360, icp_ctx.shape[1]):]
                ok_s = torch.isfinite(icp_s)
                d_s = torch.where(ok_s, icp_s - last_icp[:, None], torch.zeros_like(icp_s))
                sc_i = torch.sqrt((d_s ** 2).sum(dim=1, keepdim=True) / ok_s.float().sum(dim=1, keepdim=True).clamp_min(1.0) + 1e-4).clamp(min=0.85, max=25.0)
                loss = loss + _fredf_and_deriv_loss(med, y, y_mask, last_icp, sc_i, fredf_w=fredf_w, deriv_w=deriv_w)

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
                    loss = loss + aux_cov_w * (sum(aux_ls) / len(aux_ls))

            if not torch.isfinite(loss):
                bad_step = True
                continue
            (loss / max(1, grad_accum)).backward()
            step_loss_val += float(loss.detach()) / max(1, grad_accum)

        if bad_step:
            print(f"  WARN non-finite loss at step {step}, skipping opt.step", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
        opt.step()
        if ema_net is not None:
            dec = ema_decay if step > 100 else 0.92
            with torch.no_grad():
                for pe, p in zip(ema_net.parameters(), net.parameters()):
                    pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        loss_acc += step_loss_val
        loss_n += 1

        if step % 100 == 0:
            print(f"  [{tag}] step {step}/{steps} loss={loss_acc/max(1,loss_n):.4f} lr={cur_lr:.2e} elapsed={time.time()-t0:.1f}s", flush=True)
            loss_acc = 0.0
            loss_n = 0

        if step % eval_every == 0 or step == steps:
            eval_m = ema_net if ema_net is not None else net
            vm, _, _ = eval_split(eval_m, ds_va, max(batch_size, 128))
            score = vm["crps_all"] + 0.5 * vm["mae_all"]
            print(
                f"  [{tag}] VAL step={step}: MAE={vm['mae_all']} CRPS={vm['crps_all']} "
                f"Skill={vm['skill_all']} Cov90={vm['cov90_all']} IH20_30m={vm.get('auroc_ih20_30m')} "
                f"OnsetIH20={vm.get('onset_auroc_ih20_30m')}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_step = step
                sd_bf16 = {
                    k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu())
                    for k, v in eval_m.state_dict().items()
                }
                tmp_path = best_path.with_suffix(".pt.tmp")
                torch.save({"state_dict": sd_bf16, "step": step, "val": vm}, tmp_path)
                tmp_path.replace(best_path)

    # Load best checkpoint and evaluate on all splits
    eval_m = ema_net if ema_net is not None else net
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=dev, weights_only=False)
        cur_sd = eval_m.state_dict()
        sd_load = {k: v.to(device=dev, dtype=cur_sd[k].dtype) for k, v in ckpt["state_dict"].items() if k in cur_sd}
        eval_m.load_state_dict(sd_load, strict=False)

    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    metrics: dict[str, Any] = {
        "tag": tag, "model_id": model_id, "cov_mode": cov_mode, "train_scope": train_scope,
        "ctx_len": ctx_len, "hor_len": hor_len, "steps": steps, "best_step": best_step, "params_total": n_total, "params_trainable": n_train,
        "optimizer": optimizer_name, "muon_lr_mult": muon_lr_mult, "fredf_w": fredf_w, "deriv_w": deriv_w,
    }
    for sp in eval_splits:
        ds = RawICPWindowDataset(store_dir, sp, ctx_len=ctx_len, hor_len=hor_len)
        if len(ds) == 0:
            continue
        m, y_q, ih_dict = eval_split(eval_m, ds, max(batch_size, 128))
        metrics[sp] = m
        if save_preds:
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
    ap.add_argument("--mode", choices=["zeroshot", "finetune", "chronos"], required=True)
    ap.add_argument("--model", default="mistralai/Timestral-28M")
    ap.add_argument("--cov-mode", choices=["univar", "past_cov", "joint"], default="past_cov")
    ap.add_argument("--ctx-len", type=int, default=120)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--train-scope", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patient-balanced", action="store_true")
    ap.add_argument("--ema", type=float, default=0.992)
    ap.add_argument("--aux-cov-w", type=float, default=0.0)
    ap.add_argument("--source-filter", default="")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--cov-drop-p", type=float, default=0.0)
    ap.add_argument("--onset-rank-w", type=float, default=0.0)
    ap.add_argument("--onset-bce-mult", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--ft-extra-store", default="")
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="adamw")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--fredf-w", type=float, default=0.0)
    ap.add_argument("--deriv-w", type=float, default=0.0)
    ap.add_argument("--patient-alpha", type=float, default=0.5)
    ap.add_argument("--vol-boost", type=float, default=0.0)
    ap.add_argument("--onset-boost", type=float, default=0.0)
    ap.add_argument("--anchor-wd", type=float, default=0.0)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    if args.mode == "zeroshot":
        run_timestral_zeroshot(
            Path(args.store), Path(args.out), args.model, args.cov_mode,
            args.ctx_len, args.hor_len, args.batch_size, run_name=args.name,
        )
    elif args.mode == "chronos":
        run_chronos_zeroshot(
            Path(args.store), Path(args.out), args.model, args.cov_mode,
            args.ctx_len, args.hor_len, args.batch_size,
        )
    else:
        run_timestral_finetune(
            Path(args.store), Path(args.out), args.model, args.cov_mode, args.ctx_len,
            args.hor_len, args.steps, args.batch_size, args.lr, train_scope=args.train_scope,
            seed=args.seed, run_name=args.name, patient_balanced=args.patient_balanced,
            ema_decay=args.ema, aux_cov_w=args.aux_cov_w,
            source_filter=args.source_filter or None,
            init_ckpt=args.init_ckpt,
            cov_drop_p=args.cov_drop_p,
            onset_rank_w=args.onset_rank_w,
            onset_bce_mult=args.onset_bce_mult,
            grad_accum=args.grad_accum,
            ft_extra_store=args.ft_extra_store,
            optimizer_name=args.optimizer,
            muon_lr_mult=args.muon_lr_mult,
            fredf_w=args.fredf_w,
            deriv_w=args.deriv_w,
            patient_alpha=args.patient_alpha,
            vol_boost=args.vol_boost,
            onset_boost=args.onset_boost,
            anchor_wd=args.anchor_wd,
            save_preds=args.save_preds,
        )


if __name__ == "__main__":
    main()
