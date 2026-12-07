"""Waveform-JEPA: Self-Supervised 62.5 Hz Extracranial Raw-Waveform JEPA for Non-Invasive aICP (Track C).

Pretrains a 4-modality spatiotemporal Conv-Patch Transformer strictly WITHOUT any ICP input on
10-second 62.5 Hz raw extracranial waveforms (BP_WAV, ECG_WAV, PLETH, RESP) from Hospital Clinic de Barcelona SICU:
  - Stage 1 (strictly inside each CV training fold — ZERO session leakage!):
      * Online Encoder E_theta + EMA Target Encoder E_bar (cosine 0.994 -> 0.999) + Latent Predictor P_phi
      * Dual Physiological Masking:
          1) Temporal Cardiac-Cycle Multi-Block Masking (masking 35-55% of beat patches)
          2) Cross-Modality Vascular Physics Masking (masking entire BP_WAV or PLETH channel -> forces learning
             ECG-to-ABP pulse transit time, dicrotic notch morphology, & cardiopulmonary coupling!)
      * LeJEPA SIGReg Epps-Pulley isotropic Gaussian anti-collapse regularization
  - Stage 2:
      * Attention-pooling + spectral morphology fusion -> predicts current ICP, +15m ICP, IH>=15 now/+15m, IH>=20 now
      * Evaluated with identical 5-fold session-grouped CV as barcelona_waveform_aicp.py
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from .models.neurojepa import Full2DBlock, RMSNorm, sigreg_loss


class WaveformJEPANet(nn.Module):
    def __init__(self, in_ch: int = 4, d_model: int = 192, n_layers: int = 6, n_heads: int = 6, dropout: float = 0.12):
        super().__init__()
        self.in_ch = in_ch
        self.d_model = d_model
        # Per-channel multi-scale 1D conv patch stem: [B*V, 1, 625] -> [B*V, D, 25] (25 patches x 0.4s = 10s!)
        self.stem = nn.Sequential(
            nn.Conv1d(1, d_model // 2, kernel_size=11, stride=5, padding=5, bias=False),
            nn.GroupNorm(8, d_model // 2),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=7, stride=5, padding=3, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=1, padding=1),
        )
        self.n_patches = 25
        self.var_emb = nn.Parameter(torch.randn(1, in_ch, 1, d_model) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 1, self.n_patches, d_model) * 0.02)
        self.blocks = nn.ModuleList([Full2DBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)

        # JEPA Latent Predictor
        self.pred_in = nn.Linear(d_model, d_model // 2)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, 1, d_model // 2) * 0.02)
        self.pred_var = nn.Parameter(torch.randn(1, in_ch, 1, d_model // 2) * 0.02)
        self.pred_time = nn.Parameter(torch.randn(1, 1, self.n_patches, d_model // 2) * 0.02)
        self.pred_blocks = nn.ModuleList([Full2DBlock(d_model // 2, max(2, n_heads // 2), dropout=dropout) for _ in range(3)])
        self.pred_out = nn.Sequential(RMSNorm(d_model // 2), nn.Linear(d_model // 2, d_model))

        # Stage 2 Attention Pooling + Waveform Morphology Summary Head
        self.attn_pool = nn.Linear(d_model, 1)
        # Per-channel stats (mean, std, p90-p10, max-diff, spectral energy bands x3) = 7 * 4 = 28
        self.morph_proj = nn.Sequential(nn.LayerNorm(28), nn.Linear(28, 64), nn.GELU())
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 64),
            nn.Dropout(0.20),
            nn.Linear(d_model * 2 + 64, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 4),
        )

    def _norm_wave(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # x: [B, V, 625] -> per-channel robust z-norm + raw morphology summary
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-3)
        xn = ((x - mean) / std).clamp(-6.0, 6.0)

        # Extract 7 morphology/spectral features per channel
        q90 = torch.quantile(x, 0.90, dim=-1)
        q10 = torch.quantile(x, 0.10, dim=-1)
        dx_max = (x[:, :, 1:] - x[:, :, :-1]).abs().amax(dim=-1)
        spec = torch.fft.rfft(xn, dim=-1).abs()
        e_low = spec[:, :, 1:8].mean(dim=-1)
        e_mid = spec[:, :, 8:32].mean(dim=-1)
        e_hi = spec[:, :, 32:96].mean(dim=-1)
        morph = torch.stack([
            mean.squeeze(-1) / 50.0,
            torch.log1p(std.squeeze(-1)),
            torch.log1p((q90 - q10).clamp_min(0.0)),
            torch.log1p(dx_max),
            torch.log1p(e_low),
            torch.log1p(e_mid),
            torch.log1p(e_hi),
        ], dim=-1).reshape(x.shape[0], -1)  # [B, 28]
        return xn, morph

    def encode(self, xn: Tensor, vis_mask: Tensor | None = None) -> Tensor:
        B, V, L = xn.shape
        tok = self.stem(xn.reshape(B * V, 1, L)).transpose(1, 2).reshape(B, V, self.n_patches, self.d_model)
        tok = tok + self.var_emb + self.time_emb
        if vis_mask is not None:
            tok = tok * vis_mask.unsqueeze(-1).to(tok.dtype)
        for blk in self.blocks:
            tok = blk(tok, valid_mask=vis_mask)
        return self.out_norm(tok)

    def predict_latents(self, z_ctx: Tensor, vis_mask: Tensor) -> Tensor:
        B, V, N, _ = z_ctx.shape
        h = torch.where(vis_mask.unsqueeze(-1), self.pred_in(z_ctx), self.mask_tok.expand(B, V, N, -1))
        h = h + self.pred_var + self.pred_time
        for blk in self.pred_blocks:
            h = blk(h, valid_mask=None)
        return self.pred_out(h)

    def jepa_step(self, target_enc: WaveformJEPANet, x: Tensor, reg_w: float = 0.08) -> Tensor:
        xn, _ = self._norm_wave(x)
        B, V, _ = xn.shape
        N = self.n_patches
        dev = x.device
        vis = torch.ones((B, V, N), dtype=torch.bool, device=dev)
        r = torch.rand(B, device=dev)
        # 50% cross-modality vascular physics masking (mask whole BP_WAV or PLETH channel)
        m_cm = r < 0.50
        if m_cm.any():
            idx = m_cm.nonzero(as_tuple=True)[0]
            ch_drop = torch.where(torch.rand(idx.numel(), device=dev) < 0.65, torch.zeros(idx.numel(), dtype=torch.long, device=dev), torch.full((idx.numel(),), 2, dtype=torch.long, device=dev))
            vis[idx, ch_drop, :] = False
            # Also lightly mask 20% temporal patches on remaining channels
            vis[idx] &= (torch.rand((idx.numel(), V, N), device=dev) > 0.20)
        # 50% temporal cardiac-cycle multi-block masking
        m_tb = ~m_cm
        if m_tb.any():
            idx = m_tb.nonzero(as_tuple=True)[0]
            t_grid = torch.arange(N, device=dev).view(1, 1, N)
            for _ in range(2):
                span = torch.randint(4, 9, (idx.numel(), 1, 1), device=dev)
                s0 = torch.randint(0, N - 4, (idx.numel(), 1, 1), device=dev)
                v_sel = torch.rand((idx.numel(), V, 1), device=dev) < 0.70
                vis[idx] &= ~((t_grid >= s0) & (t_grid < s0 + span) & v_sel)
        tgt = ~vis

        with torch.no_grad():
            z_tgt = F.layer_norm(target_enc.encode(xn, vis_mask=None).float(), (self.d_model,))
        z_ctx = self.encode(xn, vis_mask=vis)
        z_pred = self.predict_latents(z_ctx, vis).float()

        w = tgt.float()
        l1 = F.smooth_l1_loss(z_pred, z_tgt, beta=1.0, reduction="none").mean(dim=-1)
        cos = 1.0 - F.cosine_similarity(z_pred, z_tgt, dim=-1)
        pred_loss = ((l1 + 0.5 * cos) * w).sum() / w.sum().clamp_min(1.0)
        reg_loss = sigreg_loss(z_ctx[vis])
        return pred_loss + reg_w * reg_loss

    def forward(self, x: Tensor) -> Tensor:
        xn, morph = self._norm_wave(x)
        z = self.encode(xn, vis_mask=None)  # [B, V, N, D]
        B, V, N, D = z.shape
        zf = z.reshape(B, V * N, D)
        att = torch.softmax(self.attn_pool(zf), dim=1)
        z_pool = (zf * att).sum(dim=1)
        z_mean = zf.mean(dim=1)
        m_feat = self.morph_proj(morph)
        return self.head(torch.cat([z_pool, z_mean, m_feat], dim=-1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcn-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pt-epochs", type=int, default=40)
    ap.add_argument("--ft-epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bcn_dir = Path(args.bcn_dir)

    Xs, yns, yfs, sids = [], [], [], []
    for sid, npz_p in enumerate(sorted(bcn_dir.glob("*.npz"))):
        z = np.load(npz_p)
        if "wf_X" not in z.files or len(z["wf_y"]) == 0:
            continue
        Xs.append(z["wf_X"].astype(np.float32))
        yns.append(z["wf_y"].astype(np.float32))
        yfs.append(z["wf_y15"].astype(np.float32))
        sids.append(np.full(len(z["wf_y"]), sid, dtype=np.int64))

    X = np.concatenate(Xs, axis=0)
    y_now = np.concatenate(yns, axis=0)
    y_fut = np.concatenate(yfs, axis=0)
    sid_arr = np.concatenate(sids, axis=0)
    uniq = np.unique(sid_arr)
    print(f"[Waveform-JEPA] X={X.shape}, sessions={len(uniq)}, IH15={(y_now>=15).mean():.2%}, IH20={(y_now>=20).mean():.2%}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(uniq)
    s_fold = {s: i % 5 for i, s in enumerate(perm)}
    folds = np.array([s_fold[s] for s in sid_arr])

    oof = np.zeros((len(X), 4), dtype=np.float32)
    for f in range(5):
        tr = folds != f
        te = folds == f
        torch.manual_seed(args.seed + f)
        model = WaveformJEPANet(in_ch=4, d_model=192, n_layers=6, n_heads=6, dropout=0.12).to(dev)
        ds_tr = TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y_now[tr]), torch.from_numpy(y_fut[tr]))
        loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=False)

        # Stage 1: Per-fold Self-Supervised Waveform-JEPA Pretraining (ZERO session leakage!)
        if args.pt_epochs > 0:
            target = copy.deepcopy(model).to(dev)
            target.requires_grad_(False)
            pt_params = [p for n, p in model.named_parameters() if not (n.startswith("head.") or n.startswith("attn_pool.") or n.startswith("morph_proj."))]
            opt_pt = torch.optim.AdamW(pt_params, lr=6e-4, weight_decay=3e-2)
            tot_pt = args.pt_epochs * max(1, len(loader))
            step = 0
            model.train()
            for _ in range(args.pt_epochs):
                for xb, _, _ in loader:
                    step += 1
                    xb = xb.to(dev)
                    # Light Gaussian + amplitude jitter augmentation during JEPA PT
                    xb_aug = xb * (1.0 + 0.05 * torch.randn(xb.shape[0], xb.shape[1], 1, device=dev))
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                        loss = model.jepa_step(target, xb_aug, reg_w=0.08)
                    opt_pt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pt_params, 1.0)
                    opt_pt.step()
                    prog = step / max(1, tot_pt)
                    m_ema = 0.992 + 0.007 * (1.0 - math.cos(math.pi * prog)) * 0.5
                    with torch.no_grad():
                        for pt, po in zip(target.parameters(), model.parameters()):
                            pt.data.mul_(m_ema).add_(po.data, alpha=1.0 - m_ema)
            # Load cleaner EMA encoder weights
            model.stem.load_state_dict(target.stem.state_dict())
            model.blocks.load_state_dict(target.blocks.state_dict())
            model.out_norm.load_state_dict(target.out_norm.state_dict())
            print(f"  [Waveform-JEPA fold {f}] PT done ({args.pt_epochs} ep, last_loss={float(loss.detach()):.4f})", flush=True)

        # Stage 2: Fine-tuning with lower backbone LR + EMA
        head_p = [p for n, p in model.named_parameters() if n.startswith(("head.", "attn_pool.", "morph_proj."))]
        bb_p = [p for n, p in model.named_parameters() if not n.startswith(("head.", "attn_pool.", "morph_proj.", "pred_", "mask_tok"))]
        opt = torch.optim.AdamW([
            {"params": head_p, "lr": 1.2e-3, "weight_decay": 2e-2},
            {"params": bb_p, "lr": 2.5e-4, "weight_decay": 3e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.ft_epochs * max(1, len(loader)))
        pos_w = torch.tensor(float(((y_now[tr] < 15.0).sum() + 1) / ((y_now[tr] >= 15.0).sum() + 1)), device=dev).clamp(1.0, 6.0)
        ema_m = copy.deepcopy(model).to(dev)
        ema_m.requires_grad_(False)

        model.train()
        for _ in range(args.ft_epochs):
            for xb, yn, yf in loader:
                xb, yn, yf = xb.to(dev), yn.to(dev), yf.to(dev)
                xb = xb * (1.0 + 0.04 * torch.randn(xb.shape[0], xb.shape[1], 1, device=dev))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    out = model(xb).float()
                    loss = (
                        F.smooth_l1_loss(out[:, 0], yn, beta=2.0)
                        + F.smooth_l1_loss(out[:, 1], yf, beta=2.0)
                        + 2.5 * F.binary_cross_entropy_with_logits(out[:, 2], (yn >= 15.0).float(), pos_weight=pos_w)
                        + 2.5 * F.binary_cross_entropy_with_logits(out[:, 3], (yf >= 15.0).float(), pos_weight=pos_w)
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_p + bb_p, 1.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for pe, p in zip(ema_m.parameters(), model.parameters()):
                        pe.data.mul_(0.98).add_(p.data, alpha=0.02)

        ema_m.eval()
        with torch.inference_mode():
            te_idx = np.where(te)[0]
            for s in range(0, len(te_idx), 512):
                j = te_idx[s : s + 512]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    oof[j] = ema_m(torch.from_numpy(X[j]).to(dev)).float().cpu().numpy()
        print(f"  [Waveform-JEPA fold {f}] FT done", flush=True)

    p_now = 1.0 / (1.0 + np.exp(-np.clip(oof[:, 2], -20, 20)))
    p_fut = 1.0 / (1.0 + np.exp(-np.clip(oof[:, 3], -20, 20)))
    s_gt, s_sc = [], []
    for s in uniq:
        m = sid_arr == s
        s_gt.append(int((y_now[m] >= 15.0).mean() >= 0.5))
        s_sc.append(float(p_now[m].mean()))
    sess_auc = float(roc_auc_score(s_gt, s_sc)) if 0 < sum(s_gt) < len(s_gt) else None

    res: dict[str, Any] = {
        "cohort": "barcelona_sicu_62.5hz_extracranial_waveform_jepa",
        "model": "Waveform-JEPA (62.5Hz 4-Modality SIGReg)",
        "modalities": ["BP_WAV", "ECG_WAV", "PLETH", "RESP"],
        "n_windows": int(len(X)),
        "n_sessions": int(len(uniq)),
        "pt_epochs": args.pt_epochs,
        "ft_epochs": args.ft_epochs,
        "ih15_prev": round(float((y_now >= 15.0).mean()), 4),
        "ih20_prev": round(float((y_now >= 20.0).mean()), 4),
        "mae_now_mmHg": round(float(np.abs(oof[:, 0] - y_now).mean()), 4),
        "mae_fut15m_mmHg": round(float(np.abs(oof[:, 1] - y_fut).mean()), 4),
        "ih15_now_auroc": round(float(roc_auc_score((y_now >= 15.0).astype(int), p_now)), 4),
        "ih15_now_auprc": round(float(average_precision_score((y_now >= 15.0).astype(int), p_now)), 4),
        "ih15_fut15m_auroc": round(float(roc_auc_score((y_fut >= 15.0).astype(int), p_fut)), 4),
        "ih15_fut15m_auprc": round(float(average_precision_score((y_fut >= 15.0).astype(int), p_fut)), 4),
        "ih20_now_auroc": round(float(roc_auc_score((y_now >= 20.0).astype(int), p_now)), 4),
        "session_level_ih15_auroc": round(sess_auc, 4) if sess_auc is not None else None,
    }
    (out_dir / "metrics_barcelona_waveform_jepa.json").write_text(json.dumps(res, indent=2))
    print("BARCELONA WAVEFORM-JEPA 62.5Hz aICP 5-FOLD CV RESULTS:\n", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
