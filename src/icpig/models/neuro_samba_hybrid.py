"""NeuroSamba-Hybrid-MCL: 48-Hour Tri-Memory Interleaved (Mamba-2 SSD + WY Gated DeltaNet + Sliding-Window Attention) + K=16 Laplace CRPS.

Brand-New Frontier Paradigm #10 (inspired by Samba / Jamba / Nemotron-H, tailored natively to 48-hour cerebral hemodynamics):
  Interleaves 3 complementary sequence-modeling mechanisms in repeating 3-layer macro-blocks across 48 hours (L=2880, T=480):
    1. Exact ICML'24 Mamba-2 SSD Block: continuous exponential multi-timescale decay (proved EU Barcelona dominance & spike rejection).
    2. Exact WY Gated DeltaNet Block: fast-weight associative matrix overwrite (proved 90.0-90.5% RAW 4-hospital calibration & sustained plateau record).
    3. Causal Sliding-Window Self-Attention (win=32 tokens = 3.2h, QK-Norm): crisp local waveform morphology & rapid trend precision.
  Decoded via K=16 analytical Laplace-Mixture CRPS + Annealed WTA + CausalDilatedBoundaryNet + Clinical IH Onset Ranking!
  Logs BOTH Mamba-2 forget-gate AND DeltaNet beta-gate correlations with |dICP| inside the same unified model!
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
from .neuro_deltanet import CrossVariateMixingLayer, HemodynamicGatedDeltaBlock
from .neuro_deltanet_mcl import laplace_mixture_survival
from .neuro_mamba2_ssd import HemodynamicMamba2SSDBlock
from .neurojepa import RMSNorm, SwiGLU
from .neurojepa_ttt_mcl import (
    annealed_wta_loss,
    exact_laplace_mixture_crps,
    laplace_mixture_quantiles,
)
from .neurojepa_v3 import CausalDilatedBoundaryNet
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


class HemodynamicSlidingAttnBlock(nn.Module):
    """Causal Sliding-Window Temporal Self-Attention (win=32 tokens = 3.2h) -> Cross-Variate Mixing -> SwiGLU."""

    def __init__(self, d_model: int, n_heads: int = 8, window_size: int = 32, dropout: float = 0.12):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.norm_t = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.var_mix = CrossVariateMixingLayer(d_model, n_heads=n_heads, dropout=dropout)
        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mult=2.67, dropout=dropout)

    def forward(self, h: Tensor, band_mask: Tensor) -> Tensor:
        """h: [B, V, T, D], band_mask: bool [T, T] True where allowed."""
        B, V, T, D = h.shape
        x = self.norm_t(h).reshape(B * V, T, D)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B * V, T, self.n_heads, self.d_head)).transpose(1, 2)
        k = self.k_norm(k.view(B * V, T, self.n_heads, self.d_head)).transpose(1, 2)
        v = v.view(B * V, T, self.n_heads, self.d_head).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=band_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        attn_out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B * V, T, D)).view(B, V, T, D)
        h = h + self.drop(attn_out)
        h = self.var_mix(h)
        h = h + self.drop(self.ffn(self.norm_f(h)))
        return h


class NeuroSambaHybridMCLForecaster(nn.Module):
    """48-Hour Tri-Memory Hybrid (Mamba-2 SSD + WY Gated DeltaNet + Sliding-Window Attn) + K=16 Laplace MCL."""

    def __init__(
        self,
        n_vars: int = 11,
        ctx_len: int = 2880,
        patch_len: int = 6,
        hor_len: int = HORIZON_LEN,
        d_model: int = 512,
        n_stages: int = 3,
        n_heads: int = 8,
        d_state: int = 64,
        chunk_size: int = 16,
        window_size: int = 32,
        n_hypotheses: int = 16,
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
        self.n_hypotheses = n_hypotheses
        self.min_scale = min_scale
        self.window_size = window_size

        self.patch_embed = nn.Sequential(
            nn.Linear(2 * patch_len + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_embed = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.time_embed = nn.Linear(4, d_model)

        self.mamba_blocks = nn.ModuleList([
            HemodynamicMamba2SSDBlock(d_model, n_heads=n_heads, d_state=d_state, chunk_size=chunk_size, dropout=dropout)
            for _ in range(n_stages)
        ])
        self.delta_blocks = nn.ModuleList([
            HemodynamicGatedDeltaBlock(d_model, n_heads=n_heads, chunk_size=chunk_size, dropout=dropout)
            for _ in range(n_stages)
        ])
        self.attn_blocks = nn.ModuleList([
            HemodynamicSlidingAttnBlock(d_model, n_heads=n_heads, window_size=window_size, dropout=dropout)
            for _ in range(n_stages)
        ])

        idx = torch.arange(self.n_tokens)
        diff = idx[:, None] - idx[None, :]
        band_mask = (diff >= 0) & (diff < window_size)
        self.register_buffer("band_mask", band_mask, persistent=False)

        self.final_norm = RMSNorm(d_model)
        # Dual-memory summary: Mamba-2 state norm + DeltaNet associative state summary
        self.mem_fuse = nn.Sequential(
            nn.Linear(d_model * 3 + n_heads * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_model)
        self.hyp_embed = nn.Parameter(torch.randn(1, n_hypotheses, d_model) * 0.04)
        self.hyp_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.mu_head = nn.Linear(d_model, hor_len)
        self.b_head = nn.Linear(d_model, hor_len)
        self.pi_head = nn.Linear(d_model, 1)
        self.bnd_mu_shift = nn.Linear(d_model, hor_len)
        nn.init.zeros_(self.bnd_mu_shift.weight)
        nn.init.zeros_(self.bnd_mu_shift.bias)

        self.n_aux_cov = n_aux_cov
        self.aux_cov_head = nn.Linear(d_model, hor_len * n_aux_cov) if n_aux_cov > 0 else None
        self.ih_head = nn.Sequential(
            nn.Linear(d_model * 2 + 8, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 6),
        )

    def _patchify_48h(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, L = icp_ctx.shape
        raw = torch.cat([icp_ctx.unsqueeze(1), cov_ctx], dim=1)  # [B, V, L]
        V = raw.shape[1]
        ok = torch.isfinite(raw)

        icp_s = icp_ctx[:, -min(360, L):]
        ok_i = torch.isfinite(icp_s)
        di = torch.where(ok_i, icp_s - last_icp[:, None], torch.zeros_like(icp_s))
        sc_i = torch.sqrt((di ** 2).sum(dim=1, keepdim=True) / ok_i.float().sum(dim=1, keepdim=True).clamp_min(1.0) + 1e-4).clamp(min=self.min_scale, max=25.0)
        anc_list = [last_icp[:, None]]
        sc_list = [sc_i]
        if cov_ctx.shape[1] > 0:
            ok_c = torch.isfinite(cov_ctx)
            cc = torch.where(ok_c, cov_ctx, torch.zeros_like(cov_ctx))
            cnt = ok_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            cm = cc.sum(dim=-1, keepdim=True) / cnt
            cv = (torch.where(ok_c, cov_ctx - cm, torch.zeros_like(cov_ctx)) ** 2).sum(dim=-1, keepdim=True) / cnt
            cs = torch.sqrt(cv + 1e-4).clamp(min=1.0, max=100.0)
            anc_list.append(cm.squeeze(-1))
            sc_list.append(cs.squeeze(-1))
        anchor = torch.cat(anc_list, dim=1)
        scale = torch.cat(sc_list, dim=1)

        normed = torch.where(ok, (raw - anchor.unsqueeze(-1)) / scale.unsqueeze(-1), torch.zeros_like(raw)).clamp(-10.0, 10.0)
        T, P = self.n_tokens, self.patch_len
        p_val = normed.view(B, V, T, P)
        p_obs = ok.float().view(B, V, T, P)
        p_cnt = p_obs.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_mean = (p_val * p_obs).sum(dim=-1, keepdim=True) / p_cnt
        p_std = torch.sqrt((((p_val - p_mean) ** 2) * p_obs).sum(dim=-1, keepdim=True) / p_cnt + 1e-4)
        p_frac = p_obs.mean(dim=-1, keepdim=True)
        tok_in = torch.cat([p_val, p_obs, p_mean, p_std, p_frac], dim=-1)
        return tok_in, anchor, scale

    def forward(self, icp_ctx: Tensor, cov_ctx: Tensor, last_icp: Tensor, cov_drop_p: float = 0.0) -> dict[str, Tensor]:
        B = icp_ctx.shape[0]
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=icp_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)
        cov_kept = torch.isfinite(cov_in).any(dim=-1)

        tok_in, anchor, scale = self._patchify_48h(icp_ctx, cov_in, last_icp)
        h = self.patch_embed(tok_in) + self.var_embed
        t_pos = torch.linspace(0.0, 1.0, self.n_tokens, device=icp_ctx.device)
        t_feat = torch.stack([t_pos, torch.sin(2.0 * math.pi * t_pos * 2.0), torch.cos(2.0 * math.pi * t_pos * 2.0), torch.log1p(t_pos * 48.0) / 4.0], dim=-1)
        h = h + self.time_embed(t_feat).view(1, 1, self.n_tokens, -1)

        fg_list, beta_list = [], []
        S_mamba, S_delta = None, None
        for mb, db, ab in zip(self.mamba_blocks, self.delta_blocks, self.attn_blocks):
            h, S_mamba, fg_icp = mb(h)
            fg_list.append(fg_icp)
            h, S_delta, _, beta_icp = db(h)
            beta_list.append(beta_icp.mean(dim=1))
            h = ab(h, self.band_mask)

        h = self.final_norm(h)
        h_icp = h[:, 0]  # [B, T, D]
        h_last = h_icp[:, -1]
        h_rec = h_icp[:, -16:].mean(dim=1)
        h_mean = h_icp.mean(dim=1)
        s_m_norm = torch.log1p(S_mamba.float().norm(dim=(-1, -2))).to(h.dtype)  # [B, H]
        s_d_norm = torch.log1p(S_delta.float().norm(dim=(-1, -2))).to(h.dtype)  # [B, H]
        h_glob = self.mem_fuse(torch.cat([h_last, h_rec, h_mean, s_m_norm, s_d_norm], dim=-1))

        mem_tok, _ = self.boundary_net(icp_ctx, cov_in, anchor, scale)
        b_glob = mem_tok.mean(dim=1)

        K = self.n_hypotheses
        cond = (h_glob + 0.5 * b_glob).unsqueeze(1).expand(B, K, -1)
        hyp_h = self.hyp_mlp(torch.cat([cond, self.hyp_embed.expand(B, -1, -1)], dim=-1))

        sc_icp = scale[:, :1]
        mu_rel = self.mu_head(hyp_h) + self.bnd_mu_shift(b_glob).unsqueeze(1)
        t_ramp = torch.linspace(0.35, 1.35, self.hor_len, device=icp_ctx.device).view(1, 1, self.hor_len)
        b_rel = F.softplus(self.b_head(hyp_h) - 0.5) * t_ramp + 0.08
        pi = F.softmax(self.pi_head(hyp_h).squeeze(-1), dim=-1)

        mu = last_icp[:, None, None] + sc_icp[:, :, None] * mu_rel.clamp(-12.0, 12.0)
        b = (sc_icp[:, :, None] * b_rel).clamp(min=0.12, max=25.0)

        mean_traj = (pi.unsqueeze(-1) * mu).sum(dim=1)
        spread = (pi.unsqueeze(-1) * b).sum(dim=1)
        h1, h2 = min(15, self.hor_len), min(30, self.hor_len)
        anc_f = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            sc_icp.squeeze(-1) / 5.0,
            (mean_traj[:, :h1].amax(dim=1) - 20.0) / 5.0,
            (mean_traj[:, :h2].amax(dim=1) - 20.0) / 5.0,
            (mean_traj.amax(dim=1) - 20.0) / 5.0,
            (mean_traj.amax(dim=1) - last_icp) / 5.0,
            spread.mean(dim=1) / 5.0,
        ], dim=-1)
        ih_logits = self.ih_head(torch.cat([h_glob, b_glob, anc_f], dim=-1))

        out: dict[str, Tensor] = {
            "mu": mu,
            "b": b,
            "pi": pi,
            "ih_logits": ih_logits,
            "forget_icp": torch.stack(fg_list, dim=0).mean(dim=0),
            "beta_icp": torch.stack(beta_list, dim=0).mean(dim=0),
            "cov_kept": cov_kept,
        }
        if self.aux_cov_head is not None:
            out["aux_cov_pred"] = self.aux_cov_head(h_glob).view(B, self.n_aux_cov, self.hor_len)
        return out


@torch.no_grad()
def _eval_split(model: NeuroSambaHybridMCLForecaster, store_dir: Path, split: str, ctx_len: int, batch_size: int, device: torch.device, hor_len: int = HORIZON_LEN):
    model.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    all_q7, all_ih, all_p10, all_ent, all_orac = [], [], [], [], []
    all_fg, all_bt, all_di = [], [], []
    all_ys, all_licps, all_pids = [], [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(device)
        cov = batch["cov_ctx"].to(device)
        last_icp = batch["last_icp"].to(device)
        y_gt = batch["y"].to(device)
        y_m = batch["y_mask"].to(device) > 0.5
        ym_np = batch["y_mask"].numpy().astype(bool)
        all_ys.append(np.where(ym_np, batch["y"].numpy(), np.nan))
        all_licps.append(batch["last_icp"].numpy())
        all_pids.append(batch["pid"].numpy())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=0.0)
        mu, b, pi = out["mu"].float(), out["b"].float(), out["pi"].float()
        all_q7.append(laplace_mixture_quantiles(mu, b, pi, list(QUANTILES)).cpu().numpy())

        p_head = torch.sigmoid(out["ih_logits"].float())
        surv15 = laplace_mixture_survival(mu, b, pi, 15.0)
        surv20 = laplace_mixture_survival(mu, b, pi, 20.0)
        h1, h2 = (30, 90) if hor_len == 180 else (min(15, hor_len), min(30, hor_len))
        p_traj = torch.stack([
            surv15[:, :h1].topk(min(3, h1), dim=1).values.mean(dim=1),
            surv15[:, :h2].topk(min(5, h2), dim=1).values.mean(dim=1),
            surv15.topk(min(5, hor_len), dim=1).values.mean(dim=1),
            surv20[:, :h1].topk(min(3, h1), dim=1).values.mean(dim=1),
            surv20[:, :h2].topk(min(5, h2), dim=1).values.mean(dim=1),
            surv20.topk(min(5, hor_len), dim=1).values.mean(dim=1),
        ], dim=-1)
        all_ih.append((0.60 * p_head + 0.40 * p_traj).cpu().numpy())

        mu_roll = mu.unfold(2, 10, 1).amin(dim=-1)
        all_p10.append((pi * (mu_roll.amax(dim=-1) >= 20.0).float()).sum(dim=-1).cpu().numpy())
        all_ent.append((-(pi * torch.log(pi.clamp_min(1e-8))).sum(dim=-1)).cpu().numpy())
        err_k = ((mu - y_gt.unsqueeze(1)).abs() * y_m.unsqueeze(1).float()).sum(dim=-1) / y_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        all_orac.append(err_k.amin(dim=-1).cpu().numpy())

        icp_p = icp.view(icp.shape[0], model.n_tokens, model.patch_len)
        ok_p = torch.isfinite(icp_p).all(dim=-1)
        dicp_p = icp_p.amax(dim=-1) - icp_p.amin(dim=-1)
        if ok_p.any():
            all_fg.append(out["forget_icp"].float()[ok_p].cpu().numpy()[::16])
            all_bt.append(out["beta_icp"].float()[ok_p].cpu().numpy()[::16])
            all_di.append(dicp_p[ok_p].cpu().numpy()[::16])

    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_arr = np.clip(np.concatenate(all_ih, axis=0).astype(np.float32), 0.0, 1.0)
    ih_dict: dict[str, np.ndarray] = {}
    if hor_len in (60, 180):
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if hor_len == 60 else (5, 15, 30))]
        ih_dict = {k: ih_arr[:, i] for i, k in enumerate(ih_keys)}

    yt = np.concatenate(all_ys, axis=0)
    licp_np = np.concatenate(all_licps, axis=0)
    pid_np = np.concatenate(all_pids, axis=0)
    m = evaluate_forecasts(yt, y_q, licp_np, pid_np, ih_probs=ih_dict or None)

    p10_p = np.concatenate(all_p10, axis=0)
    yt_f = np.nan_to_num(yt, nan=-999.0)
    roll10 = np.lib.stride_tricks.sliding_window_view(yt_f, 10, axis=1).min(axis=-1)
    y_plat10 = (roll10.max(axis=1) >= 20.0).astype(np.int32)
    on20 = licp_np < 19.0
    r_fg = r_bt = float("nan")
    if all_fg:
        dia = np.concatenate(all_di)
        fga = np.concatenate(all_fg)
        bta = np.concatenate(all_bt)
        if len(dia) > 50 and np.std(dia) > 1e-6:
            if np.std(fga) > 1e-6:
                r_fg = float(spearmanr(fga, dia).statistic)
            if np.std(bta) > 1e-6:
                r_bt = float(spearmanr(bta, dia).statistic)

    m["samba_mcl"] = {
        "effective_modes": round(float(math.exp(float(np.mean(np.concatenate(all_ent))))), 2),
        "oracle_top16_mae": round(float(np.mean(np.concatenate(all_orac))), 4),
        "spearman_mamba_forget_vs_dICP": round(r_fg, 4) if math.isfinite(r_fg) else None,
        "spearman_delta_beta_vs_dICP": round(r_bt, 4) if math.isfinite(r_bt) else None,
        "plateau10m_ih20_auroc": round(float(roc_auc_score(y_plat10, p10_p)), 4) if 3 <= y_plat10.sum() <= len(y_plat10) - 3 else None,
        "onset_plateau10m_ih20_auroc": round(float(roc_auc_score(y_plat10[on20], p10_p[on20])), 4) if 3 <= y_plat10[on20].sum() <= on20.sum() - 3 else None,
    }
    return m, y_q, ih_dict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--primary-frac", type=float, default=0.55)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--ctx-len", type=int, default=2880)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--patch-len", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-stages", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--window-size", type=int, default=32)
    ap.add_argument("--n-hypotheses", type=int, default=16)
    ap.add_argument("--wta-min-temp", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=48)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--eval-every", type=int, default=650)
    ap.add_argument("--lr", type=float, default=2.6e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--aux-cov-w", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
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
        pf = float(args.primary_frac)
        w_all = np.concatenate([pf * w1 / max(w1.sum(), 1e-8), (1.0 - pf) * w2 / max(w2.sum(), 1e-8)])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
        loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{args.run_name}] 6.7x Expanded NeuroSamba-Hybrid-MCL ({pf:.2f}/{1-pf:.2f}): {len(ds_tr)} + {len(ds_ex)} -> {len(all_ds)} windows", flush=True)
    else:
        w1 = ds_tr.base.patient_sample_weights(0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(w1), num_samples=len(ds_tr), replacement=True)
        loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model = NeuroSambaHybridMCLForecaster(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=args.hor_len,
        d_model=args.d_model,
        n_stages=args.n_stages,
        n_heads=args.n_heads,
        d_state=args.d_state,
        chunk_size=args.chunk_size,
        window_size=args.window_size,
        n_hypotheses=args.n_hypotheses,
        n_aux_cov=len(aux_pos),
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] NeuroSamba-Hybrid-MCL params={n_p:.2f}M (L={args.ctx_len}, T={model.n_tokens}, stages={args.n_stages}x3, win={args.window_size}, K={args.n_hypotheses})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95), fused=torch.cuda.is_available())
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)
    ih_pw = torch.full((6,), 2.0, device=device)

    best_crps = float("inf")
    best_path = args.out_dir / f"best_{args.run_name}.pt"
    it = iter(loader)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        prog = step / float(args.steps)
        lr_cur = args.lr * (step / 250.0) if step <= 250 else args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - 250) / max(1, args.steps - 250))))
        for g in opt.param_groups:
            g["lr"] = lr_cur

        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        y_m = batch["y_mask"].to(device, non_blocking=True) > 0.5
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(icp, cov, last_icp, cov_drop_p=args.cov_drop_p)

        mu, b, pi = out["mu"].float(), out["b"].float(), out["pi"].float()
        y_z = torch.where(y_m, y, torch.zeros_like(y))
        crps_loss = exact_laplace_mixture_crps(mu, b, pi, y_z, y_m)
        wta_temp = max(args.wta_min_temp, 2.0 * (args.wta_min_temp / 2.0) ** prog)
        eps_relax = max(0.05, 0.30 * (1.0 - prog))
        wta_loss, nll_loss = annealed_wta_loss(mu, b, pi, y_z, y_m, eps_relax=eps_relax, temp=wta_temp)

        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        ih_bce = (F.binary_cross_entropy_with_logits(out["ih_logits"].float(), ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        ih_rank = _pairwise_onset_rank_loss(out["ih_logits"].float(), ih_y, ih_m, last_icp) if args.hor_len <= 180 else torch.zeros((), device=device)

        loss = crps_loss + 0.25 * wta_loss + 0.15 * nll_loss + 0.25 * ih_bce + 0.12 * ih_rank

        if "aux_cov_pred" in out and "cov_y" in batch and aux_pos:
            cov_y = batch["cov_y"].to(device, non_blocking=True)
            cov_ym = batch["cov_y_mask"].to(device, non_blocking=True)
            aux_ls = []
            for j, ap_i in enumerate(aux_pos):
                mc = cov_ym[:, ap_i, :] * out["cov_kept"][:, ap_i : ap_i + 1].float()
                if mc.sum() > 10:
                    c_last = torch.nan_to_num(cov[:, ap_i, -1:], nan=0.0)
                    cy_clean = torch.where(mc > 0.5, cov_y[:, ap_i, :], c_last)
                    err_c = ((cy_clean - c_last) / 10.0).clamp(-8.0, 8.0) - out["aux_cov_pred"][:, j, :].float()
                    aux_ls.append((F.smooth_l1_loss(err_c, torch.zeros_like(err_c), reduction="none") * mc).sum() / mc.sum().clamp_min(1.0))
            if aux_ls:
                loss = loss + args.aux_cov_w * (sum(aux_ls) / len(aux_ls))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            continue
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        dec = args.ema if step > 100 else 0.94
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        if step % 250 == 0 or step == 1:
            ent_b = float(-(pi.detach() * torch.log(pi.detach().clamp_min(1e-8))).sum(dim=-1).mean())
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={float(loss):.4f} crps={float(crps_loss):.4f} "
                f"wta={float(wta_loss):.4f} effK={math.exp(ent_b):.1f} fg={float(out['forget_icp'].detach().mean()):.3f} "
                f"beta={float(out['beta_icp'].detach().mean()):.3f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = _eval_split(ema_model, args.store_dir, "val", args.ctx_len, args.eval_batch_size, device, hor_len=args.hor_len)
            sm = vm["samba_mcl"]
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} effK={sm['effective_modes']} "
                f"Or16={sm['oracle_top16_mae']} r(fg)={sm['spearman_mamba_forget_vs_dICP']} r(bt)={sm['spearman_delta_beta_vs_dICP']}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                torch.save({"state_dict": ema_model.state_dict(), "step": step, "val": vm}, best_path)

    if best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        ema_model.load_state_dict(ck["state_dict"])

    report: dict[str, Any] = {"tag": args.run_name, "arch": "neuro_samba_hybrid_mcl", "params": int(n_p * 1e6), "ctx_len": args.ctx_len, "hor_len": args.hor_len}
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, y_q, ih_dict = _eval_split(ema_model, args.store_dir, sp, args.ctx_len, args.eval_batch_size, device, hor_len=args.hor_len)
        report[sp] = m
        save_d = {"y_q": y_q}
        save_d.update({f"ih_{k}": v for k, v in ih_dict.items()})
        np.savez_compressed(args.out_dir / f"preds_{args.run_name}_{sp}.npz", **save_d)
        sm = m["samba_mcl"]
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} effK={sm['effective_modes']} "
            f"Plat10m={sm['onset_plateau10m_ih20_auroc']} r(fg)={sm['spearman_mamba_forget_vs_dICP']} r(bt)={sm['spearman_delta_beta_vs_dICP']}",
            flush=True,
        )
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)


if __name__ == "__main__":
    main()
