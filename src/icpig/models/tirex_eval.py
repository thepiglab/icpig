"""NX-AI TiRex (35.3M, 12-Layer Pure sLSTM xLSTM Foundation Model, Sepp Hochreiter / NX-AI Linz Austria, NeurIPS 2025).

8th Western Time-Series Foundation Model family in our benchmark (Apache-2.0, pure-PyTorch sLSTM backend):
  - 12-layer sLSTM architecture (d=512, 4 heads, patch=32, train_ctx_len=2048, native 9 quantiles [0.1..0.9])
  - Single non-autoregressive pass for 60-min horizon via new_patch_count=2 (2 * 32 = 64 min!)
  - Supports:
      1. --mode zeroshot : Pure zero-shot evaluation across all 4 hospitals (MIMIC-III, EU Barcelona, MIMIC-IV, CHARIS TBI)
      2. --mode finetune : Full end-to-end differentiable 6.7x fine-tuning (793,846 windows) fusing TiRex's 12-layer
                           sLSTM backbone with our Shift-Invariant Multivariate Causal Dilated Boundary ConvNet (all 11
                           hemodynamic channels!) + 21-quantile calibration + Clinical IH Onset Ranking!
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
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS
from .neurojepa import Q7_IDX, Q21_EXACT
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import Q9_TENSOR, _ih_probs_from_quantiles, _pairwise_onset_rank_loss, _pinball_loss, _q9_to_q7
from .timestral_models import RawICPWindowDataset


def _load_tirex(third_party_dir: str, hf_repo: str, device: torch.device) -> nn.Module:
    src = str(Path(third_party_dir) / "tirex" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import tirex  # type: ignore

    return tirex.load_model(hf_repo, backend="torch", device=str(device))


class TiRexMultivarForecaster(nn.Module):
    """Differentiable NX-AI TiRex (35.3M sLSTM) + Shift-Invariant 11-Channel Hemodynamic Boundary & 21-Quantile Head."""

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
        self.out_patch = int(backbone.config.output_patch_size)
        self.n_patches = math.ceil(hor_len / self.out_patch)

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.b_delta_scale = nn.Parameter(torch.zeros(1))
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
                t = (q - q9[k]) / (q9[k + 1] - q9[k])
                W[k, j] = 1.0 - t
                W[k + 1, j] = t
        self.register_buffer("W_q9_to_q21", torch.from_numpy(W))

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
        B = icp_ctx.shape[0]
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=icp_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        # Pure-PyTorch differentiable sLSTM forward in fp32 for numeric stability!
        with torch.amp.autocast("cuda", enabled=False):
            q_raw = self.backbone._forecast_single_step(
                icp_ctx.float(), new_patch_count=self.n_patches, dynamic_padding=True
            )  # [B, 9, n_patches * 32]
            trx_q9 = q_raw.transpose(1, 2)[:, : self.hor_len, :].float()  # [B, H, 9]
            trx_q9, _ = torch.sort(trx_q9, dim=-1)

        anchor, scale_loc = self._compute_anchor_scale(icp_ctx, cov_in, last_icp)
        scale = scale_loc[:, :1]
        mem_tok, b_q_delta = self.boundary_net(icp_ctx, cov_in, anchor, scale_loc)
        b_glob = mem_tok.mean(dim=1)

        rel_q9 = ((trx_q9 - last_icp[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        base_q21_rel = torch.matmul(rel_q9, self.W_q9_to_q21)
        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=icp_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)
        delta_q21 = self.step_fuse(torch.cat([b_step, rel_q9, t_pos, log_sc], dim=-1)) + self.b_delta_scale * b_q_delta

        q21 = last_icp[:, None, None] + scale[:, :, None] * (base_q21_rel + delta_q21)
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, Q7_IDX]

        h_s, h_m = min(15, self.hor_len), min(30, self.hor_len)
        s1 = trx_q9[:, :h_s, :].amax(dim=1) - 20.0
        s2 = trx_q9[:, :h_m, :].amax(dim=1) - 20.0
        s3 = trx_q9.amax(dim=1) - 20.0
        anc_f = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            scale.squeeze(-1) / 5.0,
            (trx_q9[:, :, 4].amax(dim=1) - last_icp) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([b_glob, s1 / 5.0, s2 / 5.0, s3 / 5.0, anc_f], dim=-1))

        return {"q21": q21_sorted, "q7": q7, "trx_q9": trx_q9, "ih_logits": ih_logits}


@torch.no_grad()
def run_zeroshot(args: argparse.Namespace, device: torch.device) -> None:
    model = _load_tirex(args.third_party_dir, args.hf_repo, device).eval()
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    n_patches = math.ceil(args.hor_len / int(model.config.output_patch_size))
    print(f"[{args.run_name}] Loaded NX-AI TiRex ({n_p:.2f}M sLSTM params, L={args.ctx_len})", flush=True)

    report: dict[str, Any] = {"tag": args.run_name, "arch": "tirex_xlstm_zs", "params": int(n_p * 1e6)}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        t0 = time.time()
        ds = RawICPWindowDataset(args.store_dir, split=sp, ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
        all_yq, ys, licps, pids = [], [], [], []
        for batch in loader:
            icp = batch["icp_ctx"].to(device, dtype=torch.float32)
            q_raw = model._forecast_single_step(icp, new_patch_count=n_patches, dynamic_padding=True)
            q9 = q_raw.transpose(1, 2)[:, : args.hor_len, :].float()
            q9, _ = torch.sort(q9, dim=-1)
            all_yq.append(_q9_to_q7(q9).cpu().numpy())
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
def _eval_ft_split(model: TiRexMultivarForecaster, store_dir: Path, split: str, ctx_len: int, hor_len: int, bs: int, dev: torch.device):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    all_q7, all_ih, ys, licps, pids = [], [], [], [], []
    for batch in loader:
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


def run_finetune(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ds_tr = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
    n_vars = 1 + int(ds_tr[0]["cov_ctx"].shape[0])

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        all_ds = ConcatDataset([ds_tr, ds_ex])
        w1 = ds_tr.base.patient_sample_weights(0.5)
        w2 = ds_ex.base.patient_sample_weights(0.5)
        w_all = np.concatenate([0.50 * w1 / max(w1.sum(), 1e-8), 0.50 * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded TiRex xLSTM FT: {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = ds_tr.base.patient_sample_weights(0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    backbone = _load_tirex(args.third_party_dir, args.hf_repo, device).float()
    model = TiRexMultivarForecaster(backbone=backbone, n_vars=n_vars, hor_len=args.hor_len).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] NX-AI TiRex xLSTM Multivar Forecaster params={n_p:.2f}M (V={n_vars}, L={args.ctx_len}, H={args.hor_len}, fp32-safe)", flush=True)

    from ..optim.muon import build_optimizer

    bb_named = [(n, p) for n, p in model.named_parameters() if n.startswith("backbone.")]
    head_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")]
    bb_params = [p for _, p in bb_named]
    for p in bb_params:
        p.requires_grad_(False)

    opt = build_optimizer(
        [
            {"named_params": bb_named, "lr": args.lr, "group_tag": "bb"},
            {"named_params": head_named, "lr": args.head_lr, "group_tag": "head"},
        ],
        optimizer_name=args.optimizer,
        weight_decay=0.02,
        betas=(0.9, 0.95),
        muon_lr_mult=args.muon_lr_mult,
        tag=args.run_name,
    )
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)
    q9_t = torch.tensor(Q9_TENSOR, device=device, dtype=torch.float32)
    q21_t = torch.tensor(Q21_EXACT, device=device, dtype=torch.float32)
    ih_pw = torch.full((6,), 2.0, device=device)

    best_crps = float("inf")
    best_path = args.out_dir / f"best_{args.run_name}.pt"
    it = iter(loader)
    t0 = time.time()
    n_nan_skip = 0

    for step in range(1, args.steps + 1):
        if step == args.freeze_steps + 1:
            for p in bb_params:
                p.requires_grad_(True)
            print(f"  [{args.run_name}] Unfroze 35.3M NX-AI TiRex sLSTM backbone at step {step} (gentle post-unfreeze warmup)!", flush=True)
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        head_m = (step / 200.0) if step <= 200 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 200) / max(1, args.steps - 200))))
        if step <= args.freeze_steps:
            bb_m = 0.0
        else:
            s_bb = step - args.freeze_steps
            bb_warm = max(1, min(400, (args.steps - args.freeze_steps) // 5))
            if s_bb <= bb_warm:
                bb_m = s_bb / float(bb_warm)
            else:
                bb_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s_bb - bb_warm) / max(1, args.steps - args.freeze_steps - bb_warm)))
        for pg in opt.param_groups:
            pg["lr"] = (args.lr * bb_m) if pg.get("group_tag") == "bb" else (args.head_lr * head_m)

        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True)
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        model.train()
        out = model(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

        l_q21 = _pinball_loss(out["q21"].float(), y, ym, q21_t)
        l_trx = _pinball_loss(out["trx_q9"].float(), y, ym, q9_t)
        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        l_ih = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        l_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp) if args.hor_len <= 180 else torch.zeros((), device=device)
        loss = l_q21 + 0.35 * l_trx + 0.25 * l_ih + 0.14 * l_rank

        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            n_nan_skip += 1
            continue
        loss.backward()
        # Sanitize any isolated NaN sLSTM gradients caused by missing-value pads before clipping!
        had_bad = False
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                had_bad = True
        if had_bad:
            n_nan_skip += 1
            if n_nan_skip <= 3:
                print(f"  [{args.run_name}] sanitized non-finite sLSTM grad at step {step} (count={n_nan_skip})", flush=True)
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 0.5)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        dec = 0.994 if step > 100 else 0.94
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        if step % 250 == 0 or step == 1:
            print(f"  [{args.run_name}] step {step}/{args.steps} loss={float(loss):.4f} q21={float(l_q21):.4f} trx={float(l_trx):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = _eval_ft_split(ema_model, args.store_dir, "val", args.ctx_len, args.hor_len, args.eval_batch_size, device)
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} IH20={vm.get('auroc_ih20_30m')} Ons20={vm.get('onset_auroc_ih20_30m')}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                torch.save({"state_dict": ema_model.state_dict(), "step": step, "val": vm}, best_path)

    if best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        ema_model.load_state_dict(ck["state_dict"])

    report: dict[str, Any] = {
        "tag": args.run_name,
        "arch": "tirex_xlstm_mvft",
        "params": int(n_p * 1e6),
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
    ap.add_argument("--hf-repo", type=str, default="NX-AI/TiRex")
    ap.add_argument(
        "--third-party-dir",
        type=str,
        default=os.environ.get("ICPIG_THIRD_PARTY_DIR", "./third_party"),
    )
    ap.add_argument("--mode", choices=["zeroshot", "finetune"], default="finetune")
    ap.add_argument("--ctx-len", type=int, default=2048)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4200)
    ap.add_argument("--freeze-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=700)
    ap.add_argument("--lr", type=float, default=5.0e-5)
    ap.add_argument("--head-lr", type=float, default=3.0e-4)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--muon-lr-mult", type=float, default=1.2)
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
