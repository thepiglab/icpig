"""IBM Research Granite-FlowState-r1.1 (18.5M Continuous-Time S5 State-Space Model + HiPPO-LegS Functional Decoder).

Frontier Model Family #6 (ZERO Chinese models):
  IBM's FlowState combines a 6-layer continuous-time S5 State-Space Model (SSM) encoder (8 HiPPO blocks,
  d_state=512) with a continuous Legendre-polynomial (LegS) Functional Basis Decoder, enabling native
  timescale-invariant forecasting via `scale_factor` in only 18.52M parameters (17x smaller than TimesFM-3.0/Toto-2.0!).

Supports:
  1. --mode zeroshot : Pure zero-shot evaluation across all 4 hospitals (MIMIC-III, Barcelona EU, MIMIC-IV,
                       CHARIS Severe TBI) on Track A (1m, H=60) OR Track B (10s, H=180 via timescale scale_factor!).
  2. --mode finetune : 6.7x Multivariate Fine-Tuning fusing FlowState's continuous-time S5 SSM quantile forecasts
                       with our strictly shift-invariant CausalDilatedBoundaryNet (all 11 physiological channels:
                       ICP, ABP, CPP, HR, SpO2, PRx...) + 21-quantile Pinball CRPS + Pairwise Onset IH Ranking!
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
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import Q7_IDX, Q21_EXACT
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import Q9_TENSOR, _ih_probs_from_quantiles, _pairwise_onset_rank_loss, _pinball_loss, _q9_to_q7
from .timestral_models import RawICPWindowDataset


def _import_flowstate(third_party_dir: str):
    p = str(Path(third_party_dir) / "granite-tsfm")
    if p not in sys.path:
        sys.path.insert(0, p)
    if "datasets" not in sys.modules:
        dm = types.ModuleType("datasets")
        dm.Dataset = object
        dm.DatasetDict = object
        sys.modules["datasets"] = dm
    from tsfm_public.models.flowstate.modeling_flowstate import FlowStateForPrediction  # type: ignore

    return FlowStateForPrediction


def _ffill_icp_batch(icp: Tensor, last_icp: Tensor) -> Tensor:
    """Strictly causal forward-fill of [B, L] ICP tensor; leading NaNs backfilled to first observed or last_icp."""
    arr = icp.detach().cpu().numpy().astype(np.float32, copy=True)
    li = last_icp.detach().cpu().numpy().astype(np.float32)
    B, L = arr.shape
    t_idx = np.arange(L, dtype=np.int32)
    for b in range(B):
        ok = np.isfinite(arr[b])
        if not ok.any():
            arr[b] = li[b]
            continue
        first = int(np.argmax(ok))
        idx = np.where(ok, t_idx, 0)
        np.maximum.accumulate(idx, out=idx)
        row = arr[b][idx]
        if first > 0:
            row[:first] = row[first]
        arr[b] = row
    return torch.from_numpy(arr).to(device=icp.device, dtype=torch.float32)


class FlowStateMultivarForecaster(nn.Module):
    """Continuous-Time S5 SSM (IBM Granite FlowState 18.5M) + Shift-Invariant Multivariate Boundary Fusion."""

    def __init__(
        self,
        backbone: nn.Module,
        n_vars: int,
        hor_len: int = HORIZON_LEN,
        recent_len: int = 128,
        d_refine: int = 256,
        scale_factor: float = 1.0,
        min_scale: float = 0.85,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_vars = n_vars
        self.hor_len = hor_len
        self.recent_len = recent_len
        self.scale_factor = scale_factor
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
        icp_ffill: Tensor,
        last_icp: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, L = icp_ctx.shape
        # Run FlowState S5 SSM in fp32 (complex HiPPO / S5 state-space math requires fp32 stability!)
        with torch.amp.autocast("cuda", enabled=False):
            out = self.backbone(
                past_values=icp_ffill.float().unsqueeze(-1),  # [B, L, 1]
                scale_factor=self.scale_factor,
                prediction_length=self.hor_len,
                batch_first=True,
                return_loss=False,
            )
            fs_q9 = out.quantile_outputs.squeeze(-1).transpose(1, 2).float()  # [B, H, 9]
            fs_q9, _ = torch.sort(fs_q9, dim=-1)

        cov_for_b = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=icp_ctx.device) < cov_drop_p
            cov_for_b = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        anchor, scale_loc = self._compute_anchor_scale(icp_ctx, cov_for_b, last_icp)
        scale = scale_loc[:, :1]
        mem_tok, b_q_delta = self.boundary_net(icp_ctx, cov_for_b, anchor, scale_loc)
        b_glob = mem_tok.mean(dim=1)

        fs_rel_q9 = ((fs_q9 - last_icp[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        base_q21_rel = torch.matmul(fs_rel_q9, self.W_q9_to_q21)
        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=icp_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)
        delta_q21 = self.step_fuse(torch.cat([b_step, fs_rel_q9, t_pos, log_sc], dim=-1)) + b_q_delta

        q21 = last_icp[:, None, None] + scale[:, :, None] * (base_q21_rel + delta_q21)
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, Q7_IDX]

        h_s, h_m = min(15, self.hor_len), min(30, self.hor_len)
        s1 = fs_q9[:, :h_s, :].amax(dim=1) - 20.0
        s2 = fs_q9[:, :h_m, :].amax(dim=1) - 20.0
        s3 = fs_q9.amax(dim=1) - 20.0
        anc_feats = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (fs_q9[:, :, 4].amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([b_glob, s1 / 5.0, s2 / 5.0, s3 / 5.0, anc_feats], dim=-1))
        return {"q21": q21_sorted, "q7": q7, "fs_q9": fs_q9, "ih_logits": ih_logits}


@torch.no_grad()
def run_zeroshot(args: argparse.Namespace, device: torch.device) -> None:
    FlowStateForPrediction = _import_flowstate(args.third_party_dir)
    print(f"[{args.run_name}] Loading IBM Granite-FlowState ({args.hf_repo}@{args.revision})...", flush=True)
    model = FlowStateForPrediction.from_pretrained(args.hf_repo, revision=args.revision).to(device).eval()
    print(f"[{args.run_name}] Loaded FlowState S5 SSM ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)!", flush=True)

    report: dict[str, Any] = {}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        t0 = time.time()
        ds = RawICPWindowDataset(args.store_dir, split=sp, ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        all_yq = []
        for batch in loader:
            icp = batch["icp_ctx"].to(device)
            last_icp = batch["last_icp"].to(device)
            icp_ff = _ffill_icp_batch(icp, last_icp)
            out = model(
                past_values=icp_ff.unsqueeze(-1),
                scale_factor=args.scale_factor,
                prediction_length=args.hor_len,
                batch_first=True,
                return_loss=False,
            )
            q9 = out.quantile_outputs.squeeze(-1).transpose(1, 2).float()  # [B, H, 9]
            q7 = _q9_to_q7(q9)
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


@torch.no_grad()
def _eval_ft_split(model: FlowStateMultivarForecaster, store_dir: Path, split: str, ctx_len: int, hor_len: int, bs: int, device: torch.device):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)
    all_q7, all_ih = [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(device)
        cov = batch["cov_ctx"].to(device)
        last_icp = batch["last_icp"].to(device)
        icp_ff = _ffill_icp_batch(icp, last_icp)
        out = model(icp, cov, icp_ff, last_icp, cov_drop_p=0.0)
        all_q7.append(out["q7"].float().cpu().numpy())
        all_ih.append(torch.sigmoid(out["ih_logits"]).float().cpu().numpy())
    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_head_p = np.clip(np.concatenate(all_ih, axis=0).astype(np.float32), 0.0, 1.0)
    ih_traj_p = _ih_probs_from_quantiles(y_q)
    ih_blend = np.clip(0.65 * ih_head_p + 0.35 * ih_traj_p, 0.0, 1.0)
    ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in IH_HORIZONS]
    ih_dict = {k: ih_blend[:, i] for i, k in enumerate(ih_keys)}
    ev = np.load(store_dir / f"eval_targets_{split}.npz")
    m = evaluate_forecasts(ev["y_true"], y_q, ev["last_icp"], ev["patient_ids"], ih_probs=ih_dict)
    return m, y_q, ih_dict


def run_finetune(args: argparse.Namespace, device: torch.device) -> None:
    FlowStateForPrediction = _import_flowstate(args.third_party_dir)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ds_tr_main = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
    n_vars = 1 + ds_tr_main[0]["cov_ctx"].shape[0]
    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_tr_extra = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        w1 = ds_tr_main.base.patient_sample_weights(0.5)
        w2 = ds_tr_extra.base.patient_sample_weights(0.5)
        weights = np.concatenate([0.50 * w1 / w1.sum(), 0.50 * w2 / w2.sum()])
        ds_tr = ConcatDataset([ds_tr_main, ds_tr_extra])
        print(f"[{args.run_name}] 6.7x EXPANDED FlowState SSM FT! total={len(ds_tr)} windows", flush=True)
    else:
        ds_tr = ds_tr_main
        weights = ds_tr_main.base.patient_sample_weights(0.5)
        weights /= weights.sum()

    sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch_size + args.batch_size * 4, replacement=True)
    tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    backbone = FlowStateForPrediction.from_pretrained(args.hf_repo, revision=args.revision)
    model = FlowStateMultivarForecaster(backbone=backbone, n_vars=n_vars, hor_len=args.hor_len, scale_factor=args.scale_factor).to(device)
    print(f"[{args.run_name}] FlowState S5 SSM Multivar params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    from ..optim.muon import build_optimizer

    for p in model.backbone.parameters():
        p.requires_grad = False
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
            for p in model.backbone.parameters():
                p.requires_grad = True
            print(f"  [{args.run_name}] Unfroze IBM FlowState S5 SSM backbone at step {step}!", flush=True)

        warm = max(1, min(300, args.steps // 10))
        mult = (step / warm) if step <= warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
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
        icp_ff = _ffill_icp_batch(icp, last_icp)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True)
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(icp, cov, icp_ff, last_icp, cov_drop_p=args.cov_drop_p)
        loss_q21 = 2.0 * _pinball_loss(out["q21"].float(), y, ym, q21_t)
        loss_fs9 = 2.0 * _pinball_loss(out["fs_q9"].float(), y, ym, q9_t)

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
        loss = loss_q21 + 0.35 * loss_fs9 + 0.25 * loss_ih + 0.25 * loss_rank
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        ema_d = args.ema if step > args.freeze_steps else 0.98
        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.lerp_(mp, 1.0 - ema_d)

        if step % 250 == 0 or step == 1:
            print(f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} q21={loss_q21.item():.4f} fs9={loss_fs9.item():.4f} ih={loss_ih.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            m_val, _, _ = _eval_ft_split(ema_model, args.store_dir, "val", args.ctx_len, args.hor_len, args.eval_batch_size, device)
            print(f"  [{args.run_name}] VAL step={step}: MAE={m_val['mae_all']:.4f} CRPS={m_val['crps_all']:.4f} Skill={m_val['skill_all']:+.4f} Cov90={m_val['cov90_all']:.4f} IH20={m_val.get('auroc_ih20_30m', 0):.4f} OnsetIH20={m_val.get('onset_auroc_ih20_30m', 0):.4f}", flush=True)
            if m_val["crps_all"] < best_val_crps:
                best_val_crps = m_val["crps_all"]
                best_state = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}

    if best_state is not None:
        ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save(best_state, args.out_dir / f"best_{args.run_name}.pt")

    report: dict[str, Any] = {
        "tag": args.run_name,
        "arch": "flowstate_s5_mvft",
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
        print(f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} IH20={m.get('auroc_ih20_30m', 0):.4f} OnsetIH20={m.get('onset_auroc_ih20_30m', 0):.4f}", flush=True)
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--hf-repo", type=str, default="ibm-granite/granite-timeseries-flowstate-r1")
    ap.add_argument("--revision", type=str, default="r1.1")
    ap.add_argument(
        "--third-party-dir",
        type=str,
        default=os.environ.get("ICPIG_THIRD_PARTY_DIR", "./third_party"),
    )
    ap.add_argument("--mode", choices=["zeroshot", "finetune"], required=True)
    ap.add_argument("--ctx-len", type=int, default=2048)
    ap.add_argument("--hor-len", type=int, default=60)
    ap.add_argument("--scale-factor", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--freeze-steps", type=int, default=350)
    ap.add_argument("--eval-every", type=int, default=750)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--head-lr", type=float, default=3.0e-4)
    ap.add_argument("--ema", type=float, default=0.994)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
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
