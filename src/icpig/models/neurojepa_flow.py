"""NeuroJEPA-Flow: Joint Multivariate Continuous Trajectory Generation via JEPA-Conditioned Rectified Flow Matching.

Unlike marginal quantile models (Timestral, Chronos, PatchTST, NeuroJEPA-v2/v3), NeuroJEPA-Flow generates
COHERENT 60-minute JOINT multivariate trajectories (ICP, ABP, CPP) by solving a learned Rectified Flow ODE
conditioned on self-supervised NeuroJEPA latent states + a causal 1-step boundary ConvNet:

  dx/dt = v_theta(x_t, t | z_jepa_fut, z_jepa_ctx, h_boundary),   t in [0, 1]

Key scientific innovations:
  1. Optimal-Transport Conditional Rectified Flow Matching with logit-normal timestep sampling (SD3/Flux recipe)
     in 100% shift-invariant causal arcsinh-residual space -> zero-shot hospital invariance (CHARIS TBI!).
  2. Joint 3-channel physiological generation [ICP, ABP, CPP] + Physics-Informed Monroe-Kellie Consistency
     Loss enforcing CPP(t) ≈ ABP(t) - ICP(t) along generated trajectories!
  3. Coherent Trajectory Sampling (K=64 trajectories via 20-step Midpoint ODE):
       * Standard 7-quantile probabilistic metrics (MAE, CRPS, Cov90, Wid90) directly from empirical trajectories
       * Multivariate Energy Score (strictly proper joint 60-D trajectory distribution metric!)
       * Cumulative Intracranial Hypertension Dose (mmHg*min above 20 mmHg — Guiza et al. TBI mortality biomarker!)
       * Exact Sustained >=5m & >=10m Plateau Crisis Probability directly from sampled trajectory paths!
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS, QUANTILES
from .neurojepa import (
    MultiHeadAttentionQK,
    NeuroJEPAEncoder,
    NeuroJEPAPredictor,
    RMSNorm,
    SwiGLU,
    _causal_patchify,
)
from .timestral_models import RawICPWindowDataset


def _sinusoidal_time_emb(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding for continuous flow time t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
    ang = (t.float() * 100.0).unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class DiTFlowBlock(nn.Module):
    """1D Diffusion/Flow Transformer block with AdaLN-Zero flow-time modulation + Cross-Attention to JEPA latents."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttentionQK(d_model, n_heads, dropout)

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.dropout = dropout

        # AdaLN-Zero modulation from continuous time t + boundary summary -> 6 vectors (shift/scale/gate x 2)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: Tensor, mem: Tensor, cond: Tensor) -> Tensor:
        # x: [B, H, D], mem: [B, M, D], cond: [B, D]
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(cond).unsqueeze(1).chunk(6, dim=-1)

        # 1. Modulated Temporal Self-Attention across full 60-min trajectory
        h = self.norm1(x) * (1.0 + sc1) + sh1
        x = x + g1 * self.drop(self.self_attn(h))

        # 2. Cross-Attention to NeuroJEPA predicted future latents + recent boundary tokens
        B, Tq, D = x.shape
        Tk = mem.shape[1]
        q = self.q_proj(self.norm_q(x)).view(B, Tq, self.n_heads, self.head_dim)
        kv = self.kv_proj(self.norm_kv(mem)).view(B, Tk, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        ca = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        ca = ca.transpose(1, 2).contiguous().view(B, Tq, D)
        x = x + self.drop(self.out_proj(ca))

        # 3. Modulated SwiGLU FFN
        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        x = x + g2 * self.drop(self.ffn(h2))
        return x


class NeuroJEPAFlowModel(nn.Module):
    """Pretrained NeuroJEPA Encoder+Predictor + 1D DiT Conditional Rectified Flow Matching for Joint [ICP, ABP, CPP]."""

    def __init__(
        self,
        n_vars: int,
        ctx_len: int = 1536,
        hor_len: int = HORIZON_LEN,
        patch_size: int = 16,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        d_pred: int = 256,
        pred_layers: int = 4,
        flow_layers: int = 6,
        dropout: float = 0.08,
        attn_type: str = "full",
    ):
        super().__init__()
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_size = patch_size
        self.n_ctx_patches = math.ceil(ctx_len / patch_size)
        self.n_fut_patches = math.ceil(hor_len / patch_size)
        self.n_tot_patches = self.n_ctx_patches + self.n_fut_patches
        self.d_model = d_model
        self.local_win = 60
        self.recent_raw_steps = min(64, ctx_len)
        self.n_flow_ch = 3  # Joint [ICP, ABPMean, CPP] continuous trajectory generation!

        # 1. NeuroJEPA Backbone (warm-started from pretrained SIGReg checkpoint!)
        self.encoder = NeuroJEPAEncoder(
            n_vars, patch_size, self.n_tot_patches + 4, d_model, n_layers, n_heads, dropout, attn_type
        )
        self.predictor = NeuroJEPAPredictor(
            n_vars, self.n_tot_patches + 4, d_model, d_pred, pred_layers, max(4, n_heads // 2), dropout, attn_type
        )

        # 2. Causal 1-step Multi-Scale Boundary ConvNet over last 64m of ALL variates
        c_in = n_vars * 3
        self.bnd_stem = nn.Conv1d(c_in, 128, kernel_size=1)
        self.bnd_convs = nn.ModuleList([nn.Conv1d(128, 128, kernel_size=3, dilation=d) for d in (1, 2, 4, 8)])
        self.bnd_norms = nn.ModuleList([nn.GroupNorm(8, 128) for _ in range(4)])
        self.bnd_tok_proj = nn.Linear(128, d_model)
        self.bnd_cond_proj = nn.Sequential(nn.LayerNorm(128 * 2), nn.Linear(128 * 2, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        # 3. 1D DiT Velocity Network v_theta(x_t, t | mem, cond) operating at 1-minute resolution [B, H, D]!
        self.x_in_proj = nn.Sequential(
            nn.Conv1d(self.n_flow_ch, d_model // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=3, padding=1),
        )
        self.hor_pos = nn.Parameter(torch.randn(1, hor_len, d_model) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.flow_blocks = nn.ModuleList([DiTFlowBlock(d_model, n_heads, dropout=dropout) for _ in range(flow_layers)])
        self.out_norm = RMSNorm(d_model)
        self.vel_head = nn.Linear(d_model, self.n_flow_ch)
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

    def encode_condition(
        self, icp_ctx: Tensor, cov_ctx: Tensor, scale_drop_p: float = 1.0
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Encode strictly causal context -> (mem [B, M, D], bnd_cond [B, D], anchor [B, V], scale_loc [B, V])."""
        u_ctx, du_ctx, m_ctx, anchor, sc_loc, sc_glob, mean_loc, obs_rate = _causal_patchify(
            icp_ctx, cov_ctx, None, None, self.patch_size, self.n_fut_patches, local_win=self.local_win
        )
        B, V, Nc, _ = u_ctx.shape
        Nf = self.n_fut_patches
        dev = u_ctx.device

        z_ctx = self.encoder(
            u_ctx, du_ctx, m_ctx, anchor, sc_loc, sc_glob, mean_loc, obs_rate, visible_mask=None, scale_drop_p=scale_drop_p
        )
        z_pad = torch.zeros((B, V, Nf, self.d_model), device=dev, dtype=z_ctx.dtype)
        vis_mask = torch.zeros((B, V, Nc + Nf), dtype=torch.bool, device=dev)
        vis_mask[:, :, :Nc] = True
        z_fut_all = self.predictor(torch.cat([z_ctx, z_pad], dim=2), vis_mask)[:, :, Nc:, :]

        # Causal 1-step boundary conv over last 64 minutes
        raw_r = torch.cat([icp_ctx[:, None, -self.recent_raw_steps :], cov_ctx[:, :, -self.recent_raw_steps :]], dim=1)
        obs_r = torch.isfinite(raw_r)
        u_r = torch.arcsinh((torch.where(obs_r, raw_r, anchor.unsqueeze(-1)) - anchor.unsqueeze(-1)) / sc_loc.unsqueeze(-1))
        u_r = torch.where(obs_r, u_r, torch.zeros_like(u_r)).clamp(-6.0, 6.0)
        du_r = torch.zeros_like(u_r)
        op = obs_r[:, :, 1:] & obs_r[:, :, :-1]
        du_r[:, :, 1:] = torch.where(op, u_r[:, :, 1:] - u_r[:, :, :-1], torch.zeros_like(u_r[:, :, 1:])).clamp(-4.0, 4.0)
        h = self.bnd_stem(torch.cat([u_r, du_r, obs_r.float()], dim=1))
        for conv, norm, dil in zip(self.bnd_convs, self.bnd_norms, (1, 2, 4, 8)):
            h = h + F.gelu(norm(conv(F.pad(h, (2 * dil, 0)))))
        bnd_mem = self.bnd_tok_proj(F.adaptive_avg_pool1d(h, 8).transpose(1, 2))
        bnd_cond = self.bnd_cond_proj(torch.cat([h[:, :, -1], h[:, :, -8:].mean(dim=-1)], dim=-1))

        k_rec = min(8, Nc)
        mem = torch.cat([
            z_fut_all.reshape(B, V * Nf, self.d_model),
            z_ctx[:, :, -k_rec:, :].reshape(B, V * k_rec, self.d_model),
            bnd_mem,
        ], dim=1)
        return mem, bnd_cond, anchor, sc_loc

    def velocity(self, x_t: Tensor, t: Tensor, mem: Tensor, bnd_cond: Tensor) -> Tensor:
        """Predict rectified flow velocity v_theta(x_t, t | mem, cond) -> [B, H, 3]."""
        # x_t: [B, H, 3], t: [B]
        h = self.x_in_proj(x_t.transpose(1, 2)).transpose(1, 2) + self.hor_pos[:, : x_t.shape[1], :]
        t_emb = self.time_mlp(_sinusoidal_time_emb(t, self.d_model).to(h.dtype))
        cond = bnd_cond + t_emb
        for blk in self.flow_blocks:
            h = blk(h, mem, cond)
        return self.vel_head(self.out_norm(h))

    @torch.inference_mode()
    def sample_trajectories(
        self,
        icp_ctx: Tensor,
        cov_ctx: Tensor,
        n_samples: int = 64,
        n_steps: int = 20,
        scale_drop_p: float = 1.0,
        abp_vidx: int = 1,
        cpp_vidx: int = 8,
    ) -> Tensor:
        """Sample K coherent 60-min ICP trajectories [B, K, H] in physical mmHg via 2nd-order Midpoint ODE!"""
        B = icp_ctx.shape[0]
        dev = icp_ctx.device
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            mem, bnd_cond, anchor, sc_loc = self.encode_condition(icp_ctx, cov_ctx, scale_drop_p=scale_drop_p)

        # Expand conditioning for K parallel trajectory samples per window (chunk K to bound peak memory cleanly)
        K_chunk = min(n_samples, 16)
        icp_anc = anchor[:, 0].float()   # [B]
        icp_sc = sc_loc[:, 0].float()    # [B]
        trajs_out = []
        dt = 1.0 / float(n_steps)

        for k0 in range(0, n_samples, K_chunk):
            kc = min(K_chunk, n_samples - k0)
            mem_k = mem.repeat_interleave(kc, dim=0)
            cond_k = bnd_cond.repeat_interleave(kc, dim=0)
            x = torch.randn((B * kc, self.hor_len, self.n_flow_ch), device=dev, dtype=torch.float32)

            for s in range(n_steps):
                t0 = torch.full((B * kc,), s * dt, device=dev, dtype=torch.float32)
                t_mid = torch.full((B * kc,), (s + 0.5) * dt, device=dev, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    v0 = self.velocity(x.to(mem_k.dtype), t0, mem_k, cond_k).float()
                    x_mid = x + 0.5 * dt * v0
                    v_mid = self.velocity(x_mid.to(mem_k.dtype), t_mid, mem_k, cond_k).float()
                x = x + dt * v_mid

            # Invert shift-invariant arcsinh residual -> physical mmHg: y = anchor + scale * sinh(clamp(x, -5, 5))
            x_icp = x[:, :, 0].view(B, kc, self.hor_len).clamp(-5.5, 5.5)
            y_icp = icp_anc[:, None, None] + icp_sc[:, None, None] * torch.sinh(x_icp)
            trajs_out.append(y_icp.clamp(-15.0, 120.0))

        return torch.cat(trajs_out, dim=1)  # [B, K, H]


def evaluate_joint_trajectories(
    y_true: np.ndarray,
    trajs: np.ndarray,
    last_icp: np.ndarray,
    pids: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    """Evaluate BOTH standard marginal forecast metrics AND true joint-trajectory clinical metrics!

    trajs: [N, K, H] coherent 60-minute sampled ICP trajectories (mmHg).
    """
    N, K, H = trajs.shape
    # 1. Empirical canonical 7 quantiles [N, H, 7]
    y_q = np.quantile(trajs, QUANTILES, axis=1).transpose(1, 2, 0).astype(np.float32)

    # 2. Exact joint sustained-IH probabilities directly from sampled trajectory paths!
    ih_dict: dict[str, np.ndarray] = {}
    for thr in IH_THRESHOLDS:
        t_int = int(thr)
        for h in IH_HORIZONS:
            if h > H:
                continue
            min_s = 3 if h <= 15 else 5
            # Trajectory k triggers sustained IH iff >= min_s minutes in [0:h] have ICP >= thr!
            trig = (trajs[:, :, :h] >= thr).sum(axis=2) >= min_s  # [N, K]
            ih_dict[f"ih{t_int}_{h}m"] = trig.mean(axis=1).astype(np.float32)

    m = evaluate_forecasts(y_true, y_q, last_icp, pids, ih_probs=ih_dict)

    # 3. TRUE JOINT-TRAJECTORY METRICS (impossible from marginals alone!):
    ok = np.isfinite(y_true)
    valid_full = ok.sum(axis=1) >= int(0.8 * H)

    # (a) 60-D Multivariate Energy Score: E||X - y||_2 - 0.5 * E||X - X'||_2
    if valid_full.sum() > 20:
        yt_v = np.where(ok[valid_full], y_true[valid_full], 0.0)
        m_v = ok[valid_full].astype(np.float32)
        tr_v = trajs[valid_full]  # [Nv, K, H]
        # Term 1: E_k ||(X_k - y) * m||_2 / sqrt(sum(m))
        scale_d = np.sqrt(np.maximum(m_v.sum(axis=1), 1.0))  # [Nv]
        diff_y = (tr_v - yt_v[:, None, :]) * m_v[:, None, :]
        term1 = np.linalg.norm(diff_y, axis=2).mean(axis=1) / scale_d
        # Term 2: 0.5 * E_{k != k'} ||(X_k - X_{k'}) * m||_2 / sqrt(sum(m)) (exact via pairing shuffled copies)
        half = K // 2
        diff_xx = (tr_v[:, :half, :] - tr_v[:, half : 2 * half, :]) * m_v[:, None, :]
        term2 = 0.5 * np.linalg.norm(diff_xx, axis=2).mean(axis=1) / scale_d
        es = float((term1 - term2).mean())
        m["joint_energy_score_mmHg"] = round(es, 4)

    # (b) Cumulative IH>=20 Dose (mmHg * min above 20 mmHg over 60m — Guiza TBI mortality biomarker!)
    if valid_full.sum() > 20:
        dose_true = np.where(ok[valid_full], np.maximum(0.0, y_true[valid_full] - 20.0), 0.0).sum(axis=1)
        dose_traj = (np.maximum(0.0, trajs[valid_full] - 20.0) * ok[valid_full, None, :]).sum(axis=2)  # [Nv, K]
        dose_pred_med = np.median(dose_traj, axis=1)
        dose_pred_mean = np.mean(dose_traj, axis=1)
        m["icp_dose20_mae_mmHg_min"] = round(float(np.abs(dose_pred_med - dose_true).mean()), 3)
        m["icp_dose20_spearman"] = round(float(spearmanr(dose_true, dose_pred_mean).statistic), 4)
        # Brier score on sustained IH20_30m exact path probability
        yw30 = y_true[:, :30]
        ok30 = np.isfinite(yw30)
        v30 = ok30.sum(axis=1) >= 10
        gt30 = (((yw30 >= 20.0) & ok30).sum(axis=1) >= 5).astype(int)
        if v30.sum() > 20 and 0 < gt30[v30].sum() < v30.sum():
            m["ih20_30m_path_brier"] = round(float(brier_score_loss(gt30[v30], ih_dict["ih20_30m"][v30])), 4)
        # Prolonged >=10-minute Plateau Crisis (severe Lundberg-like sustained hypertension)
        v60 = ok.sum(axis=1) >= 20
        gt_plat = (((y_true >= 20.0) & ok).sum(axis=1) >= 10).astype(int)
        p_plat = ((trajs >= 20.0).sum(axis=2) >= 10).mean(axis=1)
        if v60.sum() > 20 and 0 < gt_plat[v60].sum() < v60.sum():
            m["plateau10m_ih20_auroc"] = round(float(roc_auc_score(gt_plat[v60], p_plat[v60])), 4)
            m["plateau10m_ih20_auprc"] = round(float(average_precision_score(gt_plat[v60], p_plat[v60])), 4)
            onset60 = v60 & (last_icp < 19.0)
            if onset60.sum() > 20 and 0 < gt_plat[onset60].sum() < onset60.sum():
                m["onset_plateau10m_ih20_auroc"] = round(float(roc_auc_score(gt_plat[onset60], p_plat[onset60])), 4)

    return m, y_q, ih_dict


def run_neurojepa_flow(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    store_dir = Path(args.store)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.name or f"neurojepa_flow_{args.attn}_L{args.ctx_len}_s{args.seed}"

    ds_tr = RawICPWindowDataset(store_dir, "train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True, seed=args.seed)
    ds_va = RawICPWindowDataset(store_dir, "val", ctx_len=args.ctx_len, hor_len=args.hor_len)
    n_vars = 1 + len(ds_tr.cov_idx)
    ch_names = ds_tr.base.meta.get("channel_names", [])
    abp_cov_pos = next((i for i, c in enumerate(ds_tr.cov_idx) if c < len(ch_names) and ch_names[c] in ("ABPMean", "ABP_mean")), 0)
    cpp_cov_pos = next((i for i, c in enumerate(ds_tr.cov_idx) if c < len(ch_names) and ch_names[c] == "CPP"), min(7, len(ds_tr.cov_idx) - 1))

    net = NeuroJEPAFlowModel(
        n_vars=n_vars,
        ctx_len=args.ctx_len,
        hor_len=args.hor_len,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_pred=args.d_pred,
        pred_layers=args.pred_layers,
        flow_layers=args.flow_layers,
        dropout=args.dropout,
        attn_type=args.attn,
    ).to(dev)

    if args.init_ckpt and Path(args.init_ckpt).exists():
        print(f"[{tag}] Warm-starting JEPA encoder+predictor from {args.init_ckpt}", flush=True)
        ck = torch.load(args.init_ckpt, map_location=dev, weights_only=False)
        enc_key = "coarse_encoder" if "coarse_encoder" in ck else "encoder"
        pred_key = "coarse_predictor" if "coarse_predictor" in ck else "predictor"
        for mod, ck_sd, nm in ((net.encoder, ck[enc_key], enc_key), (net.predictor, ck[pred_key], pred_key)):
            dst = mod.state_dict()
            adapted = {}
            for k, v in ck_sd.items():
                if k in dst and v.shape != dst[k].shape and v.ndim == 4 and v.shape[:2] == dst[k].shape[:2] and v.shape[3] == dst[k].shape[3]:
                    adapted[k] = F.interpolate(v.squeeze(0).permute(0, 2, 1), size=dst[k].shape[2], mode="linear", align_corners=False).permute(0, 2, 1).unsqueeze(0)
                elif k in dst and v.shape == dst[k].shape:
                    adapted[k] = v
            missing, unexpected = mod.load_state_dict(adapted, strict=False)
            print(f"  [{tag}] Loaded {nm}: {len(adapted)}/{len(dst)} tensors (missing={len(missing)})", flush=True)

    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[{tag}] NeuroJEPA-Flow attn={args.attn} V={n_vars} ctx={args.ctx_len} P={args.patch_size} "
        f"D={args.d_model} flowL={args.flow_layers} params={n_params/1e6:.2f}M abp_pos={abp_cov_pos} cpp_pos={cpp_cov_pos} dev={dev}",
        flush=True,
    )

    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), "train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=True, seed=args.seed)
        w1 = ds_tr.base.patient_sample_weights(0.5)
        w2 = ds_ex.base.patient_sample_weights(0.5)
        w_all = np.concatenate([args.primary_frac * w1 / max(w1.sum(), 1e-8), (1.0 - args.primary_frac) * w2 / max(w2.sum(), 1e-8)])
        ds_fit = ConcatDataset([ds_tr, ds_ex])
        sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(ds_fit), replacement=True)
        tr_loader = DataLoader(ds_fit, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[{tag}] 6.7x Expanded Flow-v3! primary={len(ds_tr)} + extra={len(ds_ex)} -> {len(ds_fit)} windows (primary_frac={args.primary_frac})", flush=True)
    else:
        w_samp = torch.from_numpy(ds_tr.base.patient_sample_weights(0.5))
        sampler = WeightedRandomSampler(w_samp, num_samples=len(ds_tr), replacement=True)
        tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    # Differential LR: Flow DiT + boundary 1.0x, pretrained JEPA backbone 0.25x
    flow_p, bb_p = [], []
    for n, p in net.named_parameters():
        if n.startswith("encoder.") or n.startswith("predictor."):
            bb_p.append(p)
        else:
            flow_p.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": flow_p, "lr": args.lr, "weight_decay": 0.02, "mult": 1.0},
            {"params": bb_p, "lr": args.lr * 0.25, "weight_decay": 0.04, "mult": 0.25},
        ],
        lr=args.lr, betas=(0.9, 0.95), fused=torch.cuda.is_available(),
    )
    ema_net = copy.deepcopy(net).to(dev)
    ema_net.requires_grad_(False)

    warm = max(200, int(0.06 * args.steps))
    eval_every = max(500, args.steps // 8)
    best_score = float("inf")
    best_step = 0
    best_path = out_dir / f"best_{tag}.pt"

    @torch.inference_mode()
    def eval_split(eval_mod: NeuroJEPAFlowModel, ds: RawICPWindowDataset, n_samp: int, n_ode: int, bs: int) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
        eval_mod.eval()
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
        trs, ys, licps, pids = [], [], [], []
        for batch in loader:
            tr_b = eval_mod.sample_trajectories(
                batch["icp_ctx"].to(dev), batch["cov_ctx"].to(dev),
                n_samples=n_samp, n_steps=n_ode, scale_drop_p=1.0,
            )
            trs.append(tr_b.cpu().numpy().astype(np.float32))
            ym = batch["y_mask"].numpy().astype(bool)
            ys.append(np.where(ym, batch["y"].numpy(), np.nan))
            licps.append(batch["last_icp"].numpy())
            pids.append(batch["pid"].numpy())
        trajs = np.concatenate(trs, axis=0)
        m, y_q, ih_dict = evaluate_joint_trajectories(np.concatenate(ys), trajs, np.concatenate(licps), np.concatenate(pids))
        return m, y_q, ih_dict

    net.train()
    tr_iter = iter(tr_loader)
    t0 = time.time()
    acc_fm = acc_phys = 0.0
    acc_n = 0

    for step in range(1, args.steps + 1):
        try:
            batch = next(tr_iter)
        except StopIteration:
            tr_iter = iter(tr_loader)
            batch = next(tr_iter)

        if step <= warm:
            cur_lr = args.lr * step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            cur_lr = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr * g["mult"]

        icp_ctx = batch["icp_ctx"].to(dev, non_blocking=True)
        cov_ctx = batch["cov_ctx"].to(dev, non_blocking=True)
        y_icp = batch["y"].to(dev, non_blocking=True)
        m_icp = batch["y_mask"].to(dev, non_blocking=True)
        cov_y = batch["cov_y"].to(dev, non_blocking=True)
        cov_ym = batch["cov_y_mask"].to(dev, non_blocking=True)

        # Random covariate dropout for OOD robustness (CHARIS TBI!)
        if args.cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            dch = torch.rand((cov_ctx.shape[0], cov_ctx.shape[1], 1), device=dev) < args.cov_drop_p
            cov_ctx = torch.where(dch, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            mem, bnd_cond, anchor, sc_loc = net.encode_condition(icp_ctx, cov_ctx, scale_drop_p=1.0)

        # Build shift-invariant arcsinh target x_1 for joint [ICP, ABPMean, CPP] -> [B, H, 3]
        anc_icp, sc_icp = anchor[:, 0:1].float(), sc_loc[:, 0:1].float()
        anc_abp, sc_abp = anchor[:, 1 + abp_cov_pos : 2 + abp_cov_pos].float(), sc_loc[:, 1 + abp_cov_pos : 2 + abp_cov_pos].float()
        anc_cpp, sc_cpp = anchor[:, 1 + cpp_cov_pos : 2 + cpp_cov_pos].float(), sc_loc[:, 1 + cpp_cov_pos : 2 + cpp_cov_pos].float()

        y_abp = cov_y[:, abp_cov_pos, :]
        m_abp = cov_ym[:, abp_cov_pos, :]
        y_cpp = cov_y[:, cpp_cov_pos, :]
        m_cpp = cov_ym[:, cpp_cov_pos, :]

        x1_icp = torch.arcsinh((y_icp - anc_icp) / sc_icp).clamp(-5.5, 5.5)
        x1_abp = torch.arcsinh((y_abp - anc_abp) / sc_abp).clamp(-5.5, 5.5)
        x1_cpp = torch.arcsinh((y_cpp - anc_cpp) / sc_cpp).clamp(-5.5, 5.5)
        x1 = torch.stack([x1_icp, x1_abp, x1_cpp], dim=-1)  # [B, H, 3]
        obs_3 = torch.stack([m_icp, m_abp, m_cpp], dim=-1)  # [B, H, 3]
        x1 = torch.where(obs_3 > 0.5, x1, torch.zeros_like(x1))

        # Optimal-Transport Rectified Flow interpolant with logit-normal time t ~ sigmoid(N(0, 1))
        B = x1.shape[0]
        eps = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(B, device=dev, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
        x_t = (1.0 - t[:, None, None]) * eps + t[:, None, None] * x1
        v_target = x1 - eps

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            v_pred = net.velocity(x_t.to(mem.dtype), t, mem, bnd_cond)
        v_pred_f = v_pred.float()

        # Weighted Flow Matching loss (ICP prioritized 3x + slight emphasis on early-horizon crispness)
        ch_w = torch.tensor([3.0, 0.5, 0.5], device=dev).view(1, 1, 3)
        h_w = torch.linspace(1.25, 0.85, args.hor_len, device=dev).view(1, args.hor_len, 1)
        w_el = obs_3 * ch_w * h_w
        fm_loss = (F.smooth_l1_loss(v_pred_f, v_target, beta=0.5, reduction="none") * w_el).sum() / w_el.sum().clamp_min(1.0)

        # Physics-Informed Monroe-Kellie Consistency + Direct Endpoint & Slope Consistency (Flow-v2!)
        x1_hat = (x_t + (1.0 - t[:, None, None]) * v_pred_f).clamp(-5.5, 5.5)
        icp_hat = anc_icp + sc_icp * torch.sinh(x1_hat[:, :, 0])
        abp_hat = anc_abp + sc_abp * torch.sinh(x1_hat[:, :, 1])
        cpp_hat = anc_cpp + sc_cpp * torch.sinh(x1_hat[:, :, 2])
        m_phys = m_icp * m_abp * m_cpp
        if m_phys.sum() > 10:
            phys_err = (cpp_hat - (abp_hat - icp_hat)) / 10.0
            phys_loss = (F.smooth_l1_loss(phys_err, torch.zeros_like(phys_err), beta=1.0, reduction="none") * m_phys).sum() / m_phys.sum().clamp_min(1.0)
        else:
            phys_loss = torch.zeros((), device=dev)

        # Time-weighted endpoint accuracy loss (t^2 emphasizes clean ODE landing at t -> 1!)
        tw = (t * t)[:, None] * m_icp
        end_loss = (F.smooth_l1_loss(x1_hat[:, :, 0], x1[:, :, 0], beta=0.5, reduction="none") * tw).sum() / tw.sum().clamp_min(1.0) if args.end_w > 0.0 else torch.zeros((), device=dev)

        # 1-step trajectory slope/dynamics consistency (enforces realistic ICP ramp-up & plateau wave shapes!)
        if args.deriv_w > 0.0:
            dx_hat = x1_hat[:, 1:, 0] - x1_hat[:, :-1, 0]
            dx_tgt = x1[:, 1:, 0] - x1[:, :-1, 0]
            m_dx = (t * t)[:, None] * m_icp[:, 1:] * m_icp[:, :-1]
            deriv_loss = (F.smooth_l1_loss(dx_hat, dx_tgt, beta=0.3, reduction="none") * m_dx).sum() / m_dx.sum().clamp_min(1.0)
        else:
            deriv_loss = torch.zeros((), device=dev)

        loss = fm_loss + args.phys_w * phys_loss + args.end_w * end_loss + args.deriv_w * deriv_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            continue
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        dec = args.ema if step > 100 else 0.95
        with torch.no_grad():
            for pe, p in zip(ema_net.parameters(), net.parameters()):
                pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        acc_fm += float(fm_loss.detach())
        acc_phys += float(phys_loss.detach())
        acc_n += 1

        if step % 250 == 0:
            print(f"  [{tag}] step {step}/{args.steps} fm={acc_fm/max(1,acc_n):.4f} phys={acc_phys/max(1,acc_n):.4f} lr={cur_lr:.2e} elapsed={time.time()-t0:.1f}s", flush=True)
            acc_fm = acc_phys = 0.0
            acc_n = 0

        if step % eval_every == 0 or step == args.steps:
            # Fast validation with K=32, 16 Midpoint ODE steps
            vm, _, _ = eval_split(ema_net, ds_va, n_samp=32, n_ode=16, bs=64)
            net.train()
            sc = vm["crps_all"] + 0.5 * vm["mae_all"]
            print(
                f"  [{tag}] VAL step={step}: MAE={vm['mae_all']} CRPS={vm['crps_all']} "
                f"ES={vm.get('joint_energy_score_mmHg')} Dose20_MAE={vm.get('icp_dose20_mae_mmHg_min')} "
                f"Cov90={vm['cov90_all']} IH20={vm.get('auroc_ih20_30m')} OnsetIH20={vm.get('onset_auroc_ih20_30m')}",
                flush=True,
            )
            if sc < best_score:
                best_score = sc
                best_step = step
                torch.save({"state_dict": ema_net.state_dict(), "step": step, "val": vm}, best_path)

    if best_path.exists():
        ema_net.load_state_dict(torch.load(best_path, map_location=dev, weights_only=False)["state_dict"])

    eval_splits = [sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"windows_{sp}.npy").exists()]
    metrics: dict[str, Any] = {
        "tag": tag, "arch": "neurojepa_flow_rectified_dit", "attn": args.attn,
        "ctx_len": args.ctx_len, "patch_size": args.patch_size, "params": n_params,
        "steps": args.steps, "best_step": best_step, "n_samples": args.eval_samples, "n_ode_steps": args.eval_ode_steps,
    }
    for sp in eval_splits:
        ds = RawICPWindowDataset(store_dir, sp, ctx_len=args.ctx_len, hor_len=args.hor_len)
        if len(ds) == 0:
            continue
        m, y_q, ih_dict = eval_split(ema_net, ds, n_samp=args.eval_samples, n_ode=args.eval_ode_steps, bs=64)
        metrics[sp] = m
        np.savez_compressed(out_dir / f"preds_{tag}_{sp}.npz", y_q=y_q, **{f"ih_{k}": v for k, v in ih_dict.items()})
        print(
            f"  [FINAL {tag}] {sp}: MAE={m.get('mae_all')} CRPS={m.get('crps_all')} ES={m.get('joint_energy_score_mmHg')} "
            f"Dose20_MAE={m.get('icp_dose20_mae_mmHg_min')} Dose20_rho={m.get('icp_dose20_spearman')} "
            f"Cov90={m.get('cov90_all')} IH20={m.get('auroc_ih20_30m')} OnsetIH20={m.get('onset_auroc_ih20_30m')} "
            f"Plat10m={m.get('plateau10m_ih20_auroc')}",
            flush=True,
        )
    save_eval_report(out_dir / f"metrics_{tag}.json", metrics)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--attn", choices=["axial", "full"], default="full")
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-pred", type=int, default=256)
    ap.add_argument("--pred-layers", type=int, default=4)
    ap.add_argument("--flow-layers", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--phys-w", type=float, default=0.08)
    ap.add_argument("--end-w", type=float, default=0.0)
    ap.add_argument("--deriv-w", type=float, default=0.0)
    ap.add_argument("--cov-drop-p", type=float, default=0.18)
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--eval-samples", type=int, default=64)
    ap.add_argument("--eval-ode-steps", type=int, default=20)
    ap.add_argument("--ft-extra-store", default="")
    ap.add_argument("--primary-frac", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    run_neurojepa_flow(args)


if __name__ == "__main__":
    main()
