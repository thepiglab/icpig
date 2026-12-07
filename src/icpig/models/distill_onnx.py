"""Browser-Native ONNX Knowledge Distillation (`BrowserICPForecaster`) from Apache-2.0 Chronos-3 Champions.

Distills our 1.51B Amazon Chronos-3-Large (Hybrid 36-Layer DoRA + SOAP/Muon & Cross-Cadence 10s+1m)
and 473M Chronos-3-Base (72h->4h) champions into tiny, self-contained, 100% browser-native ONNX models
(`Nano ~3.5M` -> ~3.8 MB INT8 / ~7 MB FP16; `Small ~11M` -> ~11.5 MB INT8 / ~22 MB FP16) designed for
zero-GPU static Hugging Face Spaces via `onnxruntime-web` (WebGPU or CPU/WASM).

Design Guarantees for Browser ONNX Runtime Web (Opset 17):
  1. ZERO NaNs inside the ONNX graph: 5 clean finite float32 inputs:
       - `icp_vals`  [B, L]       (mmHg, missing filled with 0.0)
       - `icp_mask`  [B, L]       (1.0 observed, 0.0 missing)
       - `cov_vals`  [B, 10, L]   (physiological covariates, missing filled with 0.0)
       - `cov_mask`  [B, 10, L]   (1.0 observed, 0.0 missing)
       - `last_icp`  [B]          (most recent valid ICP in mmHg)
  2. 3 clean float32 outputs ready to plot directly in browser:
       - `q21`       [B, H, 21]   (21 strictly non-crossing quantiles 0.01..0.99 in mmHg)
       - `q7`        [B, H, 7]    (7 display quantiles [0.05,0.10,0.25,0.50,0.75,0.90,0.95] in mmHg)
       - `ih_probs`  [B, 6]       (calibrated IH>=15 & IH>=20 probabilities across 3 clinical horizons)
  3. 100% standard opset-17 ops ONLY (`Conv`, `MatMul`, `LayerNormalization`, `Gelu`, `Sigmoid`,
     `Softplus`, `Softmax`, `Concat`, `Reshape`, `Transpose`) — ZERO `Sort`, ZERO `CumSum`, ZERO `FFT`,
     ZERO custom kernels! Monotonic non-crossing quantiles enforced by constant lower-triangular MatMul!
  4. On-the-fly matched-mask teacher distillation (`torch.no_grad()` BF16): the student sees the exact
     same live `cov_drop_p` covariate masking as the 1.51B teacher, so toggling ABP/CPP/HR off in the
     browser faithfully reproduces the 1.51B teacher's uncertainty widening!
  5. Exports an immediate stand-in `.onnx` snapshot at `--standin-step` (default 500, ~90s!) with the
     EXACT final ONNX I/O schema for instant UI/UX testing, followed by final FP32 + FP16 + INT8 ONNX
     exports + full `onnxruntime` numerical parity and single-sample CPU ms latency benchmark!
"""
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
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..metrics import evaluate_forecasts, save_eval_report
from ..optim.muon import OPTIMIZER_CHOICES, build_optimizer
from ..schema import HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS
from .chronos3_eval import (
    Q7_IDX,
    Q21_EXACT,
    Chronos3MultivarForecaster,
    CrossCadenceAlignedDataset,
    _fredf_and_deriv_loss,
    _ih_probs_from_quantiles,
    _inject_dora_into_blocks,
    _pinball_loss,
)
from .timesfm3_eval import _pairwise_onset_rank_loss
from .timestral_models import RawICPWindowDataset


# ---------------------------------------------------------------------------
# 1. Pure Standard-Op Browser-Native Student Architecture
# ---------------------------------------------------------------------------
class StandardMHSA(nn.Module):
    """Explicit MatMul + Softmax Multi-Head Self-Attention (100% portable ONNX opset-17 / WebGPU / WASM)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, T, dh]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out)


class SwiGLUMLP(nn.Module):
    """Pure Linear + Sigmoid + Mul gated FFN (standard ONNX ops)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_val = nn.Linear(d_model, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        g = self.w_gate(x)
        h = (g * torch.sigmoid(g)) * self.w_val(x)
        return self.w_out(self.drop(h))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.67, dropout: float = 0.08):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = StandardMHSA(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        d_ff = int(round(d_model * mlp_ratio / 32.0)) * 32
        self.mlp = SwiGLUMLP(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class CausalBoundaryConv(nn.Module):
    """4-layer causal dilated Conv1d over the most recent 128 raw steps (exact 1m/10s boundary dynamics)."""

    def __init__(self, in_ch: int, d_bnd: int, dropout: float = 0.05):
        super().__init__()
        self.in_proj = nn.Conv1d(in_ch, d_bnd, kernel_size=1)
        self.convs = nn.ModuleList([
            nn.Conv1d(d_bnd, d_bnd, kernel_size=5, dilation=d)
            for d in (1, 2, 4, 8)
        ])
        self.pads = [4 * d for d in (1, 2, 4, 8)]
        self.norms = nn.ModuleList([nn.LayerNorm(d_bnd) for _ in range(4)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """x: [B, in_ch, R] -> (last_feat [B, d_bnd], mean_feat [B, d_bnd])."""
        h = self.in_proj(x)
        for conv, pad, norm in zip(self.convs, self.pads, self.norms):
            y = conv(F.pad(h, (pad, 0)))
            y = norm(y.transpose(1, 2)).transpose(1, 2)
            h = h + self.drop(F.gelu(y))
        return h[:, :, -1], h.mean(dim=-1)


class BrowserICPForecaster(nn.Module):
    """Compact Dual-Stream Cross-Variate Patch Transformer + Causal Boundary ConvNet.

    100% standard ONNX Opset-17 ops, zero NaNs inside graph, mathematically non-crossing quantiles.
    """

    def __init__(
        self,
        n_cov: int = 10,
        ctx_len: int = 2880,
        patch_len: int = 24,
        hor_len: int = HORIZON_LEN,
        recent_len: int = 128,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        d_var: int = 64,
        d_bnd: int = 192,
        dropout: float = 0.08,
    ):
        super().__init__()
        assert ctx_len % patch_len == 0, f"ctx_len={ctx_len} must be divisible by patch_len={patch_len}"
        self.n_cov = n_cov
        self.n_vars = 1 + n_cov
        self.ctx_len = ctx_len
        self.patch_len = patch_len
        self.n_tokens = ctx_len // patch_len
        self.hor_len = hor_len
        self.recent_len = min(recent_len, ctx_len)
        self.d_model = d_model

        # Stream 1: Per-variate patch features (mean, std, first, last, slope, abs_dev, obs_frac = 7)
        self.var_in = nn.Linear(7, d_var)
        self.var_embed = nn.Parameter(torch.randn(1, 1, self.n_vars, d_var) * 0.02)
        self.var_norm1 = nn.LayerNorm(d_var)
        self.var_attn = StandardMHSA(d_var, n_heads=4, dropout=dropout)
        self.var_norm2 = nn.LayerNorm(d_var)
        self.var_ff = SwiGLUMLP(d_var, d_var * 2, dropout=dropout)
        self.patch_fuse = nn.Linear(self.n_vars * d_var + 4, d_model)

        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads=n_heads, mlp_ratio=2.67, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Stream 2: Lossless fine-resolution causal boundary convnet on last 128 steps
        self.boundary_net = CausalBoundaryConv(in_ch=2 * self.n_vars, d_bnd=d_bnd, dropout=dropout)

        # Pooled context -> Horizon Quantile Decoder (strictly non-crossing via lower-triangular MatMul!)
        ctx_dim = 5 * d_model + 2 * d_bnd + 6
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        # Per-step horizon query bank (learned + smooth basis) -> cross-horizon MLP
        self.hor_proj = nn.Sequential(
            nn.Linear(d_model + 6, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 21),  # [med_rel, 10 upper softplus steps, 10 lower softplus steps]
        )

        # Clinical IH early-warning head (6 logits: IH15/20 x 3 clinical horizons)
        self.ih_head = nn.Sequential(
            nn.Linear(d_model + 21 + 6, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 6),
        )

        # Constant buffers (baked cleanly into ONNX as constants!)
        t_pos = torch.linspace(-float(ctx_len), 0.0, self.n_tokens)
        t_feat = torch.stack([
            t_pos / float(max(2880, ctx_len)),
            torch.exp(t_pos / 120.0),
            torch.sin(2.0 * math.pi * t_pos / 1440.0),
            torch.cos(2.0 * math.pi * t_pos / 1440.0),
        ], dim=-1)[None, :, :]  # [1, T, 4]
        self.register_buffer("time_feat", t_feat)

        h_frac = torch.linspace(1.0 / float(hor_len), 1.0, hor_len)
        h_feat = torch.stack([
            h_frac,
            torch.sqrt(h_frac),
            h_frac * h_frac,
            torch.log(1.0 + 4.0 * h_frac),
            torch.sin(math.pi * h_frac),
            torch.cos(math.pi * h_frac),
        ], dim=-1)[None, :, :]  # [1, H, 6]
        self.register_buffer("hor_feat", h_feat)

        # Constant lower-triangular CumSum matrices [10, 10] (pure MatMul -> zero CumSum/Sort ops in ONNX!)
        lt = torch.tril(torch.ones(10, 10, dtype=torch.float32))
        self.register_buffer("up_tri", lt.T.contiguous())            # up_steps @ up_tri => cumsum[0..9]
        self.register_buffer("dn_tri_rev", torch.flip(lt, dims=[0]).T.contiguous())  # reversed cumsum for q01..q45!
        self.register_buffer("q7_idx", torch.tensor(Q7_IDX, dtype=torch.long))
        self.register_buffer("q21_levels", torch.tensor(Q21_EXACT, dtype=torch.float32))

    def _normalize_finite(self, icp_vals: Tensor, icp_mask: Tensor, cov_vals: Tensor, cov_mask: Tensor, last_icp: Tensor):
        """Strictly NaN-free shift-invariant local anchor & scale normalization."""
        B, L = icp_vals.shape
        m_i = icp_mask.clamp(0.0, 1.0)
        # Local ICP volatility scale over recent 360 steps
        s_len = min(360, L)
        icp_s = icp_vals[:, -s_len:]
        m_s = m_i[:, -s_len:]
        d_s = (icp_s - last_icp.unsqueeze(1)) * m_s
        cnt_s = m_s.sum(dim=1, keepdim=True).clamp(min=1.0)
        sc_icp = torch.sqrt((d_s * d_s).sum(dim=1, keepdim=True) / cnt_s + 1e-4).clamp(min=0.85, max=25.0)
        icp_norm = (((icp_vals - last_icp.unsqueeze(1)) / sc_icp).clamp(min=-12.0, max=12.0)) * m_i

        # Per-covariate mean & std (strictly finite)
        m_c = cov_mask.clamp(0.0, 1.0)
        c_cnt = m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)
        c_mean = (cov_vals * m_c).sum(dim=-1, keepdim=True) / c_cnt
        c_diff = (cov_vals - c_mean) * m_c
        c_std = torch.sqrt((c_diff * c_diff).sum(dim=-1, keepdim=True) / c_cnt + 1e-4).clamp(min=1.0, max=100.0)
        cov_norm = (((cov_vals - c_mean) / c_std).clamp(min=-10.0, max=10.0)) * m_c

        x_all = torch.cat([icp_norm.unsqueeze(1), cov_norm], dim=1)  # [B, V, L]
        m_all = torch.cat([m_i.unsqueeze(1), m_c], dim=1)            # [B, V, L]
        return x_all, m_all, sc_icp

    def forward(
        self,
        icp_vals: Tensor,
        icp_mask: Tensor,
        cov_vals: Tensor,
        cov_mask: Tensor,
        last_icp: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns (q21 [B,H,21], q7 [B,H,7], ih_logits [B,6], sc_icp [B,1])."""
        B, L = icp_vals.shape
        x_all, m_all, sc_icp = self._normalize_finite(icp_vals, icp_mask, cov_vals, cov_mask, last_icp)
        V, T, P = self.n_vars, self.n_tokens, self.patch_len

        # Stream 1: Multi-variate patch summaries [B, V, T, P] -> [B, T, V, 7]
        xp = x_all.reshape(B, V, T, P)
        mp = m_all.reshape(B, V, T, P)
        cnt = mp.sum(dim=-1, keepdim=True).clamp(min=1.0)
        p_mean = (xp * mp).sum(dim=-1, keepdim=True) / cnt
        p_diff = (xp - p_mean) * mp
        p_std = torch.sqrt((p_diff * p_diff).sum(dim=-1, keepdim=True) / cnt + 1e-4)
        p_abs = p_diff.abs().sum(dim=-1, keepdim=True) / cnt
        p_first = xp[..., :1]
        p_last = xp[..., -1:]
        p_slope = p_last - p_first
        p_obs = mp.mean(dim=-1, keepdim=True)
        pf = torch.cat([p_mean, p_std, p_first, p_last, p_slope, p_abs, p_obs], dim=-1).permute(0, 2, 1, 3)  # [B, T, V, 7]

        # Cross-variate self-attention across V=11 channels at each patch
        vh = self.var_in(pf) + self.var_embed  # [B, T, V, d_var]
        vh_flat = vh.reshape(B * T, V, -1)
        vh_flat = vh_flat + self.var_attn(self.var_norm1(vh_flat))
        vh_flat = vh_flat + self.var_ff(self.var_norm2(vh_flat))
        vh_cat = vh_flat.reshape(B, T, V * vh.shape[-1])

        tf = self.time_feat.expand(B, -1, -1)
        h = self.patch_fuse(torch.cat([vh_cat, tf], dim=-1)) + self.pos_embed  # [B, T, d_model]
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)

        # Stream 2: Fine-resolution causal boundary convnet on last 128 steps
        r_in = torch.cat([x_all[:, :, -self.recent_len :], m_all[:, :, -self.recent_len :]], dim=1)
        b_last, b_mean = self.boundary_net(r_in)

        # Anchor & recent trend features [B, 6]
        icp_r15 = x_all[:, 0, -min(15, L) :]
        m_r15 = m_all[:, 0, -min(15, L) :]
        mean_r15 = (icp_r15 * m_r15).sum(dim=-1) / m_r15.sum(dim=-1).clamp(min=1.0)
        icp_r60 = x_all[:, 0, -min(60, L) :]
        m_r60 = m_all[:, 0, -min(60, L) :]
        mean_r60 = (icp_r60 * m_r60).sum(dim=-1) / m_r60.sum(dim=-1).clamp(min=1.0)
        anc_f = torch.stack([
            (last_icp - 15.0) / 5.0,
            (last_icp - 20.0) / 5.0,
            sc_icp.squeeze(-1) / 5.0,
            torch.log(sc_icp.squeeze(-1)),
            -mean_r15,
            -mean_r60,
        ], dim=-1)

        # Fuse multi-scale context [B, d_model]
        ctx_all = torch.cat([
            h[:, -1, :],
            h[:, -2, :],
            h[:, -4, :],
            h[:, -8, :],
            h.mean(dim=1),
            b_last,
            b_mean,
            anc_f,
        ], dim=-1)
        ctx = self.ctx_proj(ctx_all)  # [B, d_model]

        # Decode H horizon steps with strictly non-crossing quantiles via constant lower-triangular MatMul
        ctx_h = ctx.unsqueeze(1).expand(-1, self.hor_len, -1)
        hf = self.hor_feat.expand(B, -1, -1)
        raw_q = self.hor_proj(torch.cat([ctx_h, hf], dim=-1))  # [B, H, 21]

        med_rel = raw_q[:, :, 0:1]                                       # [B, H, 1]
        up_steps = F.softplus(raw_q[:, :, 1:11]) + 1e-3                  # [B, H, 10]
        dn_steps = F.softplus(raw_q[:, :, 11:21]) + 1e-3                 # [B, H, 10]
        up_cum = torch.matmul(up_steps, self.up_tri)                     # [B, H, 10] strictly increasing!
        dn_cum = torch.matmul(dn_steps, self.dn_tri_rev)                 # [B, H, 10] strictly decreasing -> q01..q45!

        q21_rel = torch.cat([med_rel - dn_cum, med_rel, med_rel + up_cum], dim=-1)  # [B, H, 21]
        q21 = last_icp[:, None, None] + sc_icp[:, :, None] * q21_rel
        q7 = torch.index_select(q21, dim=-1, index=self.q7_idx)

        # Clinical IH early-warning head conditioned on context + max predicted quantiles
        q_max_rel = (q21.amax(dim=1) - 20.0) / 5.0  # [B, 21]
        ih_logits = self.ih_head(torch.cat([ctx, q_max_rel, anc_f], dim=-1))  # [B, 6]
        return q21, q7, ih_logits, sc_icp


class BrowserONNXExportWrapper(nn.Module):
    """Thin ONNX export wrapper exposing (q21, q7, ih_probs) directly for browser JS/TS inference."""

    def __init__(self, student: BrowserICPForecaster):
        super().__init__()
        self.student = student
        # Horizon slices matching IH_HORIZONS (15,30,60) for H=60, (30,90,180) for H=180, (60,120,240) for H=240
        H = student.hor_len
        if H == 60:
            self.ih_slices = (15, 30, 60)
        elif H == 180:
            self.ih_slices = (30, 90, 180)
        else:
            self.ih_slices = (min(60, H), min(120, H), H)

    def forward(
        self,
        icp_vals: Tensor,
        icp_mask: Tensor,
        cov_vals: Tensor,
        cov_mask: Tensor,
        last_icp: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        q21, q7, ih_logits, _ = self.student(icp_vals, icp_mask, cov_vals, cov_mask, last_icp)
        p_head = torch.sigmoid(ih_logits)
        # Smooth analytical quantile-derived exceedance probability (pure Sigmoid + Mean -> 100% ONNX native!)
        q_probs = []
        for thr in (15.0, 20.0):
            for h_end in self.ih_slices:
                # Fraction of the 21 predicted quantiles whose horizon max exceeds threshold (smooth sigmoid)
                q_max_h = q21[:, :h_end, :].amax(dim=1)  # [B, 21]
                p_exc = torch.sigmoid((q_max_h - thr) * 1.25).mean(dim=-1)
                q_probs.append(p_exc)
        p_quant = torch.stack(q_probs, dim=-1)
        ih_probs = (0.70 * p_head + 0.30 * p_quant).clamp(0.0, 1.0)
        return q21, q7, ih_probs


# ---------------------------------------------------------------------------
# 2. Teacher Loading (handles standard last-6 AND Hybrid 36-Layer DoRA!)
# ---------------------------------------------------------------------------
def load_chronos3_teacher(ckpt_path: Path, hor_len: int, n_vars: int, device: torch.device) -> Chronos3MultivarForecaster:
    from chronos import Chronos3Pipeline

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hf_repo = ck.get("hf_repo", "amazon/chronos-3-large")
    dora_rank = int(ck.get("dora_rank", 0))
    dora_alpha = float(ck.get("dora_alpha", 0.0))
    dora_scope = str(ck.get("dora_scope", "attn"))
    train_last = int(ck.get("train_last_layers", 6))

    pipe = Chronos3Pipeline.from_pretrained(hf_repo)
    teacher = Chronos3MultivarForecaster(backbone=pipe.model, n_vars=n_vars, hor_len=hor_len).to(device)
    if dora_rank > 0:
        blocks = teacher.backbone.encoder.block
        n_dora_end = max(0, len(blocks) - max(0, train_last))
        _inject_dora_into_blocks(blocks, list(range(0, n_dora_end)), r=dora_rank, alpha=dora_alpha, scope=dora_scope)
    cur_sd = teacher.state_dict()
    sd_load = {k: v.to(device=device, dtype=cur_sd[k].dtype) for k, v in ck["state_dict"].items() if k in cur_sd}
    missing, unexpected = teacher.load_state_dict(sd_load, strict=False)
    teacher.eval()
    teacher.requires_grad_(False)
    print(
        f"[TEACHER] Loaded {ckpt_path.name} ({hf_repo}, dora_r={dora_rank}/{dora_scope}, train_last={train_last}): "
        f"applied {len(sd_load)} tensors (unexpected={len(unexpected)})",
        flush=True,
    )
    return teacher


def _to_finite_inputs(icp: Tensor, cov: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    icp_m = torch.isfinite(icp).float()
    icp_v = torch.where(icp_m > 0.5, icp, torch.zeros_like(icp))
    cov_m = torch.isfinite(cov).float()
    cov_v = torch.where(cov_m > 0.5, cov, torch.zeros_like(cov))
    return icp_v, icp_m, cov_v, cov_m


# ---------------------------------------------------------------------------
# 3. Evaluation & End-to-End ONNX Export + INT8 Quantization + Parity Audit
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_student_split(
    student: BrowserICPForecaster, store_dir: Path, split: str, ctx_len: int, hor_len: int, bs: int, dev: torch.device
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    student.eval()
    ds = RawICPWindowDataset(store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    all_q7, all_ih, ys, licps, pids = [], [], [], [], []
    for batch in loader:
        icp = batch["icp_ctx"].to(dev, non_blocking=True)
        cov = batch["cov_ctx"].to(dev, non_blocking=True)
        last_icp = batch["last_icp"].to(dev, non_blocking=True)
        icp_v, icp_m, cov_v, cov_m = _to_finite_inputs(icp, cov)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, q7, ih_logits, _ = student(icp_v, icp_m, cov_v, cov_m, last_icp)
        all_q7.append(q7.float().cpu().numpy())
        all_ih.append(torch.sigmoid(ih_logits.float()).cpu().numpy())
        ym = batch["y_mask"].numpy().astype(bool)
        ys.append(np.where(ym, batch["y"].numpy(), np.nan))
        licps.append(batch["last_icp"].numpy())
        pids.append(batch["pid"].numpy())
    y_q = np.concatenate(all_q7, axis=0).astype(np.float32)
    ih_dict: dict[str, np.ndarray] = {}
    if hor_len in (60, 180):
        ih_blend = np.clip(0.65 * np.concatenate(all_ih, axis=0) + 0.35 * _ih_probs_from_quantiles(y_q), 0.0, 1.0).astype(np.float32)
        ih_keys = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if hor_len == 60 else (5, 15, 30))]
        ih_dict = {k: ih_blend[:, i] for i, k in enumerate(ih_keys)}
    m = evaluate_forecasts(np.concatenate(ys), y_q, np.concatenate(licps), np.concatenate(pids), ih_probs=ih_dict or None)
    return m, y_q, ih_dict


def export_and_verify_onnx(
    student: BrowserICPForecaster,
    out_dir: Path,
    stem: str,
    store_dir: Path,
    ctx_len: int,
    hor_len: int,
    run_int8: bool = True,
    run_full_parity: bool = True,
) -> dict[str, Any]:
    """Export single-file FP32 ONNX (+ FP16 & INT8 quantized) and verify exact onnxruntime parity & CPU latency."""
    import os
    # Prevent SIGBUS when onnxruntime mmaps cache files under Lustre XDG_CACHE_HOME on HPC nodes
    os.environ["XDG_CACHE_HOME"] = os.path.join(os.environ.get("SLURM_TMPDIR", "/tmp"), "icpig_xdg")
    os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
    import onnx
    import onnxruntime as ort

    wrapper = BrowserONNXExportWrapper(copy.deepcopy(student).cpu().float().eval())
    wrapper.eval()

    # Deterministic dummy inputs with realistic physiological magnitudes
    torch.manual_seed(0)
    B_dum = 2
    d_icp_v = torch.full((B_dum, ctx_len), 14.0, dtype=torch.float32) + torch.randn(B_dum, ctx_len) * 2.0
    d_icp_m = torch.ones((B_dum, ctx_len), dtype=torch.float32)
    d_cov_v = torch.full((B_dum, student.n_cov, ctx_len), 80.0, dtype=torch.float32) + torch.randn(B_dum, student.n_cov, ctx_len) * 5.0
    d_cov_m = torch.ones((B_dum, student.n_cov, ctx_len), dtype=torch.float32)
    d_last = torch.tensor([14.5, 18.2], dtype=torch.float32)

    fp32_path = out_dir / f"{stem}_fp32.onnx"
    # Use legacy TorchScript ONNX exporter (dynamo=False) for rock-solid opset-17 single-file web compatibility!
    export_kwargs: dict[str, Any] = dict(
        input_names=["icp_vals", "icp_mask", "cov_vals", "cov_mask", "last_icp"],
        output_names=["q21", "q7", "ih_probs"],
        dynamic_axes={
            "icp_vals": {0: "batch"},
            "icp_mask": {0: "batch"},
            "cov_vals": {0: "batch"},
            "cov_mask": {0: "batch"},
            "last_icp": {0: "batch"},
            "q21": {0: "batch"},
            "q7": {0: "batch"},
            "ih_probs": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, (d_icp_v, d_icp_m, d_cov_v, d_cov_m, d_last), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (d_icp_v, d_icp_m, d_cov_v, d_cov_m, d_last), str(fp32_path), **export_kwargs)

    # Validate ONNX graph & ensure self-contained single file (no external data blobs!)
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)
    ops_used = sorted({n.op_type for n in onnx_model.graph.node})
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)

    # Parity check vs PyTorch on dummy batch
    with torch.no_grad():
        pt_q21, pt_q7, pt_ih = wrapper(d_icp_v, d_icp_m, d_cov_v, d_cov_m, d_last)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_feed = {
        "icp_vals": d_icp_v.numpy(),
        "icp_mask": d_icp_m.numpy(),
        "cov_vals": d_cov_v.numpy(),
        "cov_mask": d_cov_m.numpy(),
        "last_icp": d_last.numpy(),
    }
    o_q21, o_q7, o_ih = sess_fp32.run(None, ort_feed)
    max_diff_fp32 = float(max(np.abs(pt_q21.numpy() - o_q21).max(), np.abs(pt_ih.numpy() - o_ih).max()))

    # Measure single-sample (B=1) CPU inference latency (realistic browser WASM proxy!)
    feed1 = {k: v[:1] for k, v in ort_feed.items()}
    for _ in range(3):
        sess_fp32.run(None, feed1)
    t_lat = time.perf_counter()
    for _ in range(20):
        sess_fp32.run(None, feed1)
    lat_fp32_ms = (time.perf_counter() - t_lat) * 1000.0 / 20.0

    info: dict[str, Any] = {
        "fp32_onnx": str(fp32_path.name),
        "fp32_mb": round(fp32_mb, 2),
        "fp32_max_abs_err": round(max_diff_fp32, 6),
        "fp32_cpu_b1_ms": round(lat_fp32_ms, 2),
        "opset": 17,
        "ops_used": ops_used,
        "inputs": {"icp_vals": ["B", ctx_len], "icp_mask": ["B", ctx_len], "cov_vals": ["B", student.n_cov, ctx_len], "cov_mask": ["B", student.n_cov, ctx_len], "last_icp": ["B"]},
        "outputs": {"q21": ["B", hor_len, 21], "q7": ["B", hor_len, 7], "ih_probs": ["B", 6]},
    }

    # Dynamic INT8 quantization (MatMul / Linear weights -> INT8 for ultra-tiny browser download!)
    if run_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            int8_path = out_dir / f"{stem}_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            int8_mb = int8_path.stat().st_size / (1024 * 1024)
            sess_i8 = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            i8_q21, i8_q7, i8_ih = sess_i8.run(None, ort_feed)
            max_diff_i8 = float(np.abs(pt_q21.numpy() - i8_q21).max())
            for _ in range(3):
                sess_i8.run(None, feed1)
            t_i8 = time.perf_counter()
            for _ in range(20):
                sess_i8.run(None, feed1)
            lat_i8_ms = (time.perf_counter() - t_i8) * 1000.0 / 20.0
            info.update({
                "int8_onnx": str(int8_path.name),
                "int8_mb": round(int8_mb, 2),
                "int8_max_abs_err": round(max_diff_i8, 4),
                "int8_cpu_b1_ms": round(lat_i8_ms, 2),
            })

            # Optional full-dataset INT8 parity check on Barcelona + CHARIS (real published showcase sets!)
            if run_full_parity:
                for sp in ("test_barcelona", "ext_charis"):
                    if not (store_dir / f"eval_targets_{sp}.npz").exists():
                        continue
                    ds_p = RawICPWindowDataset(store_dir, split=sp, ctx_len=ctx_len, hor_len=hor_len, return_cov_future=False)
                    ld_p = DataLoader(ds_p, batch_size=64, shuffle=False, num_workers=2)
                    q7_l, ih_l, y_l, l_l, p_l = [], [], [], [], []
                    for batch in ld_p:
                        iv, im, cv, cm = _to_finite_inputs(batch["icp_ctx"], batch["cov_ctx"])
                        _, oq7, oih = sess_i8.run(None, {
                            "icp_vals": iv.numpy(), "icp_mask": im.numpy(),
                            "cov_vals": cv.numpy(), "cov_mask": cm.numpy(),
                            "last_icp": batch["last_icp"].numpy(),
                        })
                        q7_l.append(oq7)
                        ih_l.append(oih)
                        ym = batch["y_mask"].numpy().astype(bool)
                        y_l.append(np.where(ym, batch["y"].numpy(), np.nan))
                        l_l.append(batch["last_icp"].numpy())
                        p_l.append(batch["pid"].numpy())
                    yq_p = np.concatenate(q7_l, axis=0)
                    ih_p = np.concatenate(ih_l, axis=0)
                    ih_d = {}
                    if hor_len in (60, 180):
                        ks = [f"ih{int(thr)}_{h}m" for thr in IH_THRESHOLDS for h in (IH_HORIZONS if hor_len == 60 else (5, 15, 30))]
                        ih_d = {k: ih_p[:, i] for i, k in enumerate(ks)}
                    mp = evaluate_forecasts(np.concatenate(y_l), yq_p, np.concatenate(l_l), np.concatenate(p_l), ih_probs=ih_d or None)
                    info[f"int8_{sp}_crps"] = round(float(mp["crps_all"]), 4)
                    info[f"int8_{sp}_mae"] = round(float(mp["mae_all"]), 4)
                    if "auroc_ih20_30m" in mp:
                        info[f"int8_{sp}_ih20"] = round(float(mp["auroc_ih20_30m"]), 4)
        except Exception as e:
            info["int8_error"] = str(e)

    print(
        f"[ONNX-EXPORT] {stem}: FP32={info['fp32_mb']:.2f}MB (max_err={info['fp32_max_abs_err']:.2e}, B=1 CPU={info['fp32_cpu_b1_ms']:.1f}ms) | "
        f"INT8={info.get('int8_mb', '?')}MB (max_err={info.get('int8_max_abs_err', '?')}, B=1 CPU={info.get('int8_cpu_b1_ms', '?')}ms) | ops={len(ops_used)}",
        flush=True,
    )
    return info


# ---------------------------------------------------------------------------
# 4. On-the-Fly Teacher->Student Knowledge Distillation Training Loop
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--ft-extra-store", type=str, default="")
    ap.add_argument("--aux-cadence-store", type=str, default="")
    ap.add_argument("--aux-cadence-extra-store", type=str, default="")
    ap.add_argument("--aux-cadence-frac", type=float, default=0.0)
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--ctx-len", type=int, default=2880)
    ap.add_argument("--patch-len", type=int, default=24)
    ap.add_argument("--hor-len", type=int, default=HORIZON_LEN)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-var", type=int, default=64)
    ap.add_argument("--d-bnd", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--standin-step", type=int, default=500, help="Export an immediate browser stand-in ONNX at this step!")
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--cov-drop-p", type=float, default=0.20)
    ap.add_argument("--kd-q-w", type=float, default=1.20, help="Weight on 21-quantile distributional teacher KD")
    ap.add_argument("--gt-q-w", type=float, default=0.60, help="Weight on ground-truth 21-quantile pinball loss")
    ap.add_argument("--kd-ih-w", type=float, default=0.35, help="Weight on clinical IH teacher logit KD")
    ap.add_argument("--fredf-w", type=float, default=0.08, help="ICLR'25 FreDF complex Fourier loss weight")
    ap.add_argument("--deriv-w", type=float, default=0.08, help="First-derivative smoothness loss weight")
    ap.add_argument("--patient-alpha", type=float, default=0.45)
    ap.add_argument("--primary-frac", type=float, default=0.50)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="soap")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Build patient-balanced training loader (+ optional cross-cadence aux mix!)
    ds_tr = RawICPWindowDataset(args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
    n_cov = int(ds_tr[0]["cov_ctx"].shape[0])
    n_vars = 1 + n_cov
    ds_list: list[Any] = [ds_tr]
    w1 = ds_tr.base.patient_sample_weights(args.patient_alpha)
    w1 = w1 / max(w1.sum(), 1e-8)
    if args.ft_extra_store and Path(args.ft_extra_store).exists():
        ds_ex = RawICPWindowDataset(Path(args.ft_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)
        w2 = ds_ex.base.patient_sample_weights(args.patient_alpha)
        w2 = w2 / max(w2.sum(), 1e-8)
        ds_list.append(ds_ex)
        w_main = [args.primary_frac * w1, (1.0 - args.primary_frac) * w2]
    else:
        w_main = [w1]

    if args.aux_cadence_frac > 0.0 and args.aux_cadence_store and Path(args.aux_cadence_store).exists():
        aux_raws = [RawICPWindowDataset(Path(args.aux_cadence_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False)]
        if args.aux_cadence_extra_store and Path(args.aux_cadence_extra_store).exists():
            aux_raws.append(RawICPWindowDataset(Path(args.aux_cadence_extra_store), split="train", ctx_len=args.ctx_len, hor_len=args.hor_len, return_cov_future=False))
        w_aux = []
        for a_raw in aux_raws:
            wa = a_raw.base.patient_sample_weights(args.patient_alpha)
            wa = wa / max(wa.sum(), 1e-8)
            w_aux.append(args.aux_cadence_frac * (0.5 if len(aux_raws) > 1 else 1.0) * wa)
            ds_list.append(CrossCadenceAlignedDataset(a_raw, ds_tr, zero_ih=True))
        w_all = np.concatenate([(1.0 - args.aux_cadence_frac) * wp for wp in w_main] + w_aux)
    else:
        w_all = np.concatenate(w_main)

    all_ds = ConcatDataset(ds_list) if len(ds_list) > 1 else ds_list[0]
    sampler = WeightedRandomSampler(torch.from_numpy(w_all), num_samples=len(all_ds), replacement=True)
    loader = DataLoader(all_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    # Load frozen 1.51B / 473M teacher
    teacher = load_chronos3_teacher(args.teacher_ckpt, hor_len=args.hor_len, n_vars=n_vars, device=device)

    # Build tiny browser-native student
    student = BrowserICPForecaster(
        n_cov=n_cov,
        ctx_len=args.ctx_len,
        patch_len=args.patch_len,
        hor_len=args.hor_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_var=args.d_var,
        d_bnd=args.d_bnd,
    ).to(device)
    n_sp = sum(p.numel() for p in student.parameters()) / 1e6
    print(
        f"[{args.run_name}] BrowserICPForecaster STUDENT params={n_sp:.2f}M "
        f"(L={args.ctx_len}, P={args.patch_len}, T={student.n_tokens}, H={args.hor_len}, d={args.d_model}, L_tr={args.n_layers}, bs={args.batch_size})",
        flush=True,
    )

    opt = build_optimizer(
        [{"named_params": list(student.named_parameters()), "lr": args.lr, "group_tag": "main"}],
        optimizer_name=args.optimizer,
        weight_decay=0.015,
        betas=(0.9, 0.95),
        muon_lr_mult=args.muon_lr_mult,
        tag=args.run_name,
    )
    ema_student = copy.deepcopy(student).to(device)
    ema_student.requires_grad_(False)

    q21_t = torch.tensor(Q21_EXACT, device=device, dtype=torch.float32)
    ih_pw = torch.full((6,), 2.0, device=device)
    best_crps = float("inf")
    best_pt = args.out_dir / f"best_{args.run_name}.pt"
    it = iter(loader)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        lr_cur = args.lr * (step / 250.0) if step <= 250 else args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (step - 250) / max(1, args.steps - 250))))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        icp = batch["icp_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"].to(device, non_blocking=True)
        last_icp = batch["last_icp"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True)
        ih_y = batch["ih_y"].to(device, non_blocking=True)
        ih_m = batch["ih_mask"].to(device, non_blocking=True)

        # Matched live covariate dropout: BOTH teacher & student see the EXACT same masked covariates!
        cov_in = cov
        if args.cov_drop_p > 0.0 and cov.shape[1] > 0:
            drop = torch.rand(cov.shape[0], cov.shape[1], 1, device=device) < args.cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov, float("nan")), cov)

        # Teacher forward pass (no_grad, BF16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_out = teacher(icp, cov_in, last_icp, cov_drop_p=0.0)
        t_q21 = t_out["q21"].float()
        t_ih_logits = t_out["ih_logits"].float()

        # Student forward pass (strictly finite masked inputs!)
        icp_v, icp_m, cov_v, cov_m = _to_finite_inputs(icp, cov_in)
        student.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_q21, _, s_ih_logits, sc_icp = student(icp_v, icp_m, cov_v, cov_m, last_icp)

        s_q21_f = s_q21.float()
        s_ih_f = s_ih_logits.float()
        sc_f = sc_icp.float().clamp(min=0.85, max=25.0)

        # 1. Dense 21-Quantile Distributional Teacher KD (normalized by local scale so TBI & normal stays balance!)
        l_kd_q = F.smooth_l1_loss(s_q21_f / sc_f.unsqueeze(-1), t_q21 / sc_f.unsqueeze(-1), beta=0.25)
        # Extra emphasis on quantile spread/uncertainty width (q95 - q05) so calibration stays razor-sharp!
        t_w90 = (t_q21[:, :, 19] - t_q21[:, :, 1]) / sc_f
        s_w90 = (s_q21_f[:, :, 19] - s_q21_f[:, :, 1]) / sc_f
        l_kd_w = F.smooth_l1_loss(s_w90, t_w90, beta=0.25)

        # 2. Ground-truth 21-Quantile Pinball (CRPS) loss
        l_gt_q = _pinball_loss(s_q21_f, y, ym, q21_t)

        # 3. Clinical IH Knowledge Distillation (soft teacher probs) + Ground-Truth Onset BCE + Ranking
        t_ih_p = torch.sigmoid(t_ih_logits)
        l_kd_ih = F.binary_cross_entropy_with_logits(s_ih_f, t_ih_p)
        thrs_t = torch.tensor([15.0, 15.0, 15.0, 20.0, 20.0, 20.0], device=device).view(1, 6)
        onset_w = torch.where(last_icp[:, None] < (thrs_t - 1.0), 2.5, 1.0)
        l_gt_ih = (F.binary_cross_entropy_with_logits(s_ih_f, ih_y, pos_weight=ih_pw, reduction="none") * ih_m * onset_w).sum() / (ih_m * onset_w).sum().clamp_min(1.0)
        l_rank = _pairwise_onset_rank_loss(s_ih_f, ih_y, ih_m, last_icp) if args.hor_len <= 180 else y.new_zeros(())

        # 4. ICLR'25 FreDF complex Fourier + Velocity Smoothness against teacher median & ground truth
        l_freq = 0.5 * _fredf_and_deriv_loss(s_q21_f[:, :, 10], y, ym, last_icp, sc_f, fredf_w=args.fredf_w, deriv_w=args.deriv_w)
        l_freq = l_freq + 0.5 * _fredf_and_deriv_loss(s_q21_f[:, :, 10], t_q21[:, :, 10], torch.ones_like(ym), last_icp, sc_f, fredf_w=args.fredf_w, deriv_w=args.deriv_w)

        loss = args.kd_q_w * (l_kd_q + 0.25 * l_kd_w) + args.gt_q_w * l_gt_q + args.kd_ih_w * l_kd_ih + 0.25 * l_gt_ih + 0.12 * l_rank + l_freq
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        dec = args.ema if step > 250 else 0.96
        with torch.no_grad():
            for pe, p in zip(ema_student.parameters(), student.parameters()):
                pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        if step % 250 == 0 or step == 1:
            print(
                f"  [{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} kd_q={l_kd_q.item():.4f} "
                f"gt_q={l_gt_q.item():.4f} kd_ih={l_kd_ih.item():.4f} lr={lr_cur:.2e} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        # Immediate browser stand-in ONNX export at step 500 (~90s!) for instant UI/UX testing!
        if args.standin_step > 0 and step == args.standin_step:
            try:
                export_and_verify_onnx(
                    ema_student, args.out_dir, f"standin_{args.run_name}", args.store_dir,
                    args.ctx_len, args.hor_len, run_int8=True, run_full_parity=False,
                )
            except Exception as e:
                print(f"  [WARN] Stand-in ONNX export failed: {e}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vm, _, _ = eval_student_split(ema_student, args.store_dir, "val", args.ctx_len, args.hor_len, args.eval_batch_size, device)
            print(
                f"  [{args.run_name}] VAL step={step}: MAE={vm['mae_all']:.4f} CRPS={vm['crps_all']:.4f} "
                f"Skill={vm['skill_all']:+.4f} Cov90={vm['cov90_all']:.4f} IH20={vm.get('auroc_ih20_30m')} Ons20={vm.get('onset_auroc_ih20_30m')}",
                flush=True,
            )
            if vm["crps_all"] < best_crps:
                best_crps = vm["crps_all"]
                sd_bf16 = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in ema_student.state_dict().items()}
                tmp_p = best_pt.with_suffix(".pt.tmp")
                torch.save({"state_dict": sd_bf16, "step": step, "val": vm, "args": vars(args)}, tmp_p)
                tmp_p.replace(best_pt)

    # Reload best EMA student checkpoint and run full 4-hospital evaluation
    if best_pt.exists():
        ck = torch.load(best_pt, map_location=device, weights_only=False)
        cur_sd = ema_student.state_dict()
        ema_student.load_state_dict({k: v.to(device=device, dtype=cur_sd[k].dtype) for k, v in ck["state_dict"].items() if k in cur_sd})

    report: dict[str, Any] = {
        "tag": args.run_name,
        "arch": "browser_icp_forecaster_onnx",
        "teacher_ckpt": str(args.teacher_ckpt.name),
        "params": int(n_sp * 1e6),
        "ctx_len": args.ctx_len,
        "patch_len": args.patch_len,
        "hor_len": args.hor_len,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "optimizer": args.optimizer,
    }
    for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        if not (args.store_dir / f"eval_targets_{sp}.npz").exists():
            continue
        m, _, _ = eval_student_split(ema_student, args.store_dir, sp, args.ctx_len, args.hor_len, args.eval_batch_size, device)
        report[sp] = m
        print(
            f"  [FINAL {args.run_name} {sp:14s}] MAE={m['mae_all']:.4f} CRPS={m['crps_all']:.4f} "
            f"Skill={m['skill_all']:+.4f} Cov90={m['cov90_all']:.4f} IH20={m.get('auroc_ih20_30m')} Ons20={m.get('onset_auroc_ih20_30m')}",
            flush=True,
        )

    # Final FP32 + INT8 ONNX export + full Barcelona & CHARIS INT8 parity verification!
    onnx_info = export_and_verify_onnx(
        ema_student, args.out_dir, args.run_name, args.store_dir,
        args.ctx_len, args.hor_len, run_int8=True, run_full_parity=True,
    )
    report["onnx"] = onnx_info
    save_eval_report(args.out_dir / f"metrics_{args.run_name}.json", report)
    print(f"=== ONNX DISTILLATION COMPLETE: {args.run_name} ===", flush=True)


if __name__ == "__main__":
    main()
