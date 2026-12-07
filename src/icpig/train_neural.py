"""Universal GPU trainer for all deep multivariate ICP forecasting architectures."""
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
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import ICPWindowDataset
from .metrics import evaluate_forecasts, save_eval_report
from .models.neural import ICPForecastLoss, build_model
from .schema import IH_HORIZONS, IH_THRESHOLDS


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


class ShiftInvariantAdapter(nn.Module):
    """Wraps any neural architecture so trajectory deltas are 100% shift-invariant to cohort baseline ICP.

    Passes a constant dummy anchor (12.0) to the backbone so it sees ZERO global absolute ICP level,
    adds +last_icp strictly to the output quantile deltas, and computes calibrated clinical IH logits
    from analytical smooth quantile exceedances + residual backbone IH head + anchor threshold distance.
    """

    def __init__(self, backbone: nn.Module, hor_len: int):
        super().__init__()
        self.backbone = backbone
        self.hor_len = hor_len
        self.ih_alpha = nn.Parameter(torch.ones(6))
        self.ih_beta = nn.Parameter(torch.zeros(6))
        self.ih_anc_mlp = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 6))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, last_icp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dummy_anc = torch.full_like(last_icp, 12.0)
        q_rel12, ih_res = self.backbone(x, mask, dummy_anc)
        q_out = (q_rel12 - 12.0) + last_icp[:, None, None]

        # Differentiable analytical exceedance probabilities over [b1, b2, H] for thr=15, 20
        q_f = q_out.float()
        b1 = max(1, self.hor_len // 4)
        b2 = max(b1 + 1, self.hor_len // 2)
        h_slices = (b1, b2, self.hor_len)
        k_tops = (max(1, b1 // 5), max(1, b2 // 6), max(1, self.hor_len // 12))
        an_probs = []
        for thr in IH_THRESHOLDS:
            p_step = torch.sigmoid((q_f - thr) / 1.5).mean(dim=-1)
            for hs, kt in zip(h_slices, k_tops):
                an_probs.append(torch.topk(p_step[:, :hs], k=min(kt, hs), dim=1).values.mean(dim=1))
        an_p = torch.stack(an_probs, dim=-1).clamp(1e-4, 1.0 - 1e-4)
        an_logit = torch.logit(an_p)
        anc3 = torch.stack([(last_icp - 15.0) / 10.0, (last_icp >= 15.0).float(), (last_icp >= 20.0).float()], dim=-1)
        ih_logits = self.ih_alpha * an_logit + self.ih_beta + 0.5 * ih_res.float() + self.ih_anc_mlp(anc3)
        return q_out, ih_logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", required=True, choices=["patchtst", "itransformer", "moderntcn", "neurogru", "nhits", "dualstream", "hybrid"])
    ap.add_argument("--mode", default="multivar", choices=["multivar", "univar", "extracranial", "all_hr"])
    ap.add_argument("--ctx-len", type=int, default=120)
    ap.add_argument("--hor-len", type=int, default=60)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--ch-drop", type=float, default=0.15)
    ap.add_argument("--revin", action="store_true")
    ap.add_argument("--pure-revin", action="store_true")
    ap.add_argument("--patient-balanced", action="store_true")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    store_dir = Path(args.store)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tag = args.name or f"{args.arch}_{args.mode}_L{args.ctx_len}_s{args.seed}"
    use_anchor = args.mode != "extracranial"

    ds_tr = ICPWindowDataset(
        store_dir, "train", ctx_len=args.ctx_len, hor_len=args.hor_len,
        mode=args.mode, channel_dropout_p=args.ch_drop if args.mode in ("multivar", "all_hr") else 0.0,
        use_revin=args.revin, pure_revin=args.pure_revin, seed=args.seed,
    )
    ds_va = ICPWindowDataset(
        store_dir, "val", ctx_len=args.ctx_len, hor_len=args.hor_len,
        mode=args.mode, use_revin=args.revin, pure_revin=args.pure_revin,
    )

    kwargs: dict[str, Any] = {"dropout": args.dropout}
    if args.arch == "nhits":
        kwargs["d_hidden"] = max(256, args.d_model)
    else:
        kwargs["d_model"] = args.d_model
    model = build_model(args.arch, ds_tr.out_ch, args.ctx_len, args.hor_len, use_anchor=use_anchor, **kwargs)
    if args.pure_revin and use_anchor:
        model = ShiftInvariantAdapter(model, args.hor_len)
    model = model.to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    ema_model.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] arch={args.arch} mode={args.mode} revin={args.revin} pure_revin={args.pure_revin} pbal={args.patient_balanced} out_ch={ds_tr.out_ch} ctx={args.ctx_len} hor={args.hor_len} params={n_params/1e6:.2f}M tr={len(ds_tr)} va={len(ds_va)} dev={dev}", flush=True)

    if args.patient_balanced:
        w = torch.from_numpy(ds_tr.patient_sample_weights(0.5))
        sampler = WeightedRandomSampler(w, num_samples=len(ds_tr), replacement=True)
        tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    else:
        tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    loss_fn = ICPForecastLoss(huber_w=0.25, ih_w=0.35, smooth_w=0.05, ih_pos_weight=2.0).to(dev)

    decay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    plain_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": plain_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=torch.cuda.is_available(),
    )
    warmup = max(50, int(0.06 * args.steps))

    def lr_at(s: int) -> float:
        if s < warmup:
            return args.lr * (s + 1) / warmup
        t = (s - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t)))

    @torch.inference_mode()
    def eval_split(eval_net: nn.Module, ds: ICPWindowDataset) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
        eval_net.eval()
        loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
        qs, ihs, ys, licps, pids = [], [], [], [], []
        for b in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                q_pred, ih_log = eval_net(b["x"].to(dev), b["mask"].to(dev), b["last_icp"].to(dev))
            qs.append(np.sort(q_pred.float().cpu().numpy(), axis=-1))
            ihs.append(torch.sigmoid(ih_log.float()).cpu().numpy())
            ym = b["y_mask"].numpy().astype(bool)
            ys.append(np.where(ym, b["y"].numpy(), np.nan))
            licps.append(b["last_icp"].numpy())
            pids.append(b["pid"].numpy())
        y_q = np.concatenate(qs, axis=0)
        ih_arr = np.concatenate(ihs, axis=0)
        ih_dict = {}
        if args.hor_len == 60:
            pos = 0
            for thr in IH_THRESHOLDS:
                for h in IH_HORIZONS:
                    ih_dict[f"ih{int(thr)}_{h}m"] = ih_arr[:, pos]
                    pos += 1
        m = evaluate_forecasts(np.concatenate(ys), y_q, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict or None)
        return m, y_q, ih_dict

    best_score = float("inf")
    best_step = 0
    best_path = out_dir / f"best_{tag}.pt"
    eval_every = max(250, args.steps // 12)

    model.train()
    tr_iter = iter(tr_loader)
    t0 = time.time()
    acc = 0.0
    acc_n = 0

    for step in range(1, args.steps + 1):
        try:
            b = next(tr_iter)
        except StopIteration:
            tr_iter = iter(tr_loader)
            b = next(tr_iter)

        cur_lr = lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        x = b["x"].to(dev, non_blocking=True)
        mask = b["mask"].to(dev, non_blocking=True)
        last_icp = b["last_icp"].to(dev, non_blocking=True)
        y = b["y"].to(dev, non_blocking=True)
        y_mask = b["y_mask"].to(dev, non_blocking=True)
        ih_y = b["ih_y"].to(dev, non_blocking=True)
        ih_mask = b["ih_mask"].to(dev, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            q_pred, ih_log = model(x, mask, last_icp)
        losses = loss_fn(q_pred.float(), ih_log.float(), y, y_mask, ih_y, ih_mask)
        loss = losses["loss"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema(ema_model, model, decay=0.995 if step > 100 else 0.95)

        acc += float(loss.detach())
        acc_n += 1

        if step % 250 == 0:
            print(f"  [{tag}] step {step}/{args.steps} loss={acc/max(1,acc_n):.4f} lr={cur_lr:.2e} elapsed={time.time()-t0:.1f}s", flush=True)
            acc = 0.0
            acc_n = 0

        if step % eval_every == 0 or step == args.steps:
            vm, _, _ = eval_split(ema_model, ds_va)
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
                torch.save({"state_dict": ema_model.state_dict(), "step": step, "val": vm, "args": vars(args)}, best_path)

    # Evaluate best EMA model on all splits
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=dev, weights_only=False)
        ema_model.load_state_dict(ckpt["state_dict"])

    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    metrics: dict[str, Any] = {
        "tag": tag, "arch": args.arch, "mode": args.mode, "ctx_len": args.ctx_len,
        "hor_len": args.hor_len, "d_model": args.d_model, "params": n_params, "best_step": best_step,
    }
    for sp in eval_splits:
        ds = ICPWindowDataset(store_dir, sp, ctx_len=args.ctx_len, hor_len=args.hor_len, mode=args.mode, use_revin=args.revin, pure_revin=args.pure_revin)
        if len(ds) == 0:
            continue
        m, y_q, ih_dict = eval_split(ema_model, ds)
        metrics[sp] = m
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


if __name__ == "__main__":
    main()
