"""Diverse deep multivariate ICP forecasting architectures with monotonic quantile + clinical IH heads.

Architectures:
  1. PatchTSTMultivar   — Multi-scale patch transformer with cross-variate mixing + anchor residual
  2. iTransformer       — Inverted variate-attention transformer (attends across physiological channels)
  3. ModernTCN          — Multi-scale dilated depthwise-separable ConvNeXt-1D + Squeeze-Excitation
  4. NeuroGRUAttn       — Multi-layer GRU + multi-head temporal self-attention + missingness gating
  5. NHiTSMultivar      — Hierarchical multi-rate residual decomposition + covariate FiLM gating
  6. DualStreamNeuroNet — Dedicated ICP + Extracranial + Autoregulation cross-attention fusion
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..schema import N_QUANTILES, QUANTILES


class MonotonicQuantileIHHead(nn.Module):
    """Maps representation [B, D] -> non-crossing quantiles [B, H, Q=7] and clinical IH logits [B, 6].

    Parameterizes median q50 directly plus positive softplus increments outward to (q25, q10, q05)
    and (q75, q90, q95), guaranteeing zero quantile crossings by construction.
    """

    def __init__(self, d_in: int, horizon: int, n_quantiles: int = N_QUANTILES, use_anchor_residual: bool = True):
        super().__init__()
        assert n_quantiles == 7, "Expected 7 symmetric quantiles [0.05,0.10,0.25,0.50,0.75,0.90,0.95]"
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.use_anchor_residual = use_anchor_residual

        self.norm = nn.LayerNorm(d_in)
        self.q_proj = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Linear(d_in, horizon * n_quantiles),
        )
        self.ih_proj = nn.Sequential(
            nn.Linear(d_in, d_in // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_in // 2, 6),
        )
        # Learnable horizon-dependent uncertainty scale so intervals widen naturally with horizon
        self.log_spread = nn.Parameter(torch.linspace(-0.5, 0.7, horizon).view(1, horizon, 1))

    def forward(self, h: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        h = self.norm(h)
        raw = self.q_proj(h).view(-1, self.horizon, self.n_quantiles)  # [B, H, 7]
        spread = torch.exp(self.log_spread.clamp(-2.0, 2.5))

        med = raw[..., 3]
        if self.use_anchor_residual:
            med = med + last_icp[:, None]
        else:
            med = med + 12.0  # clinical prior center for non-invasive extracranial mode

        # Positive outward increments (softplus + small floor)
        dl1 = F.softplus(raw[..., 2]) * spread[..., 0] + 0.05
        dl2 = F.softplus(raw[..., 1]) * spread[..., 0] + 0.05
        dl3 = F.softplus(raw[..., 0]) * spread[..., 0] + 0.05
        du1 = F.softplus(raw[..., 4]) * spread[..., 0] + 0.05
        du2 = F.softplus(raw[..., 5]) * spread[..., 0] + 0.05
        du3 = F.softplus(raw[..., 6]) * spread[..., 0] + 0.05

        q25 = med - dl1
        q10 = q25 - dl2
        q05 = q10 - dl3
        q75 = med + du1
        q90 = q75 + du2
        q95 = q90 + du3

        q_out = torch.stack([q05, q10, q25, med, q75, q90, q95], dim=-1)
        ih_logits = self.ih_proj(h)
        return q_out, ih_logits


class ICPForecastLoss(nn.Module):
    """Joint multi-horizon probabilistic pinball + median Huber + clinical IH BCE + smoothness loss."""

    def __init__(
        self,
        huber_w: float = 0.25,
        ih_w: float = 0.35,
        smooth_w: float = 0.05,
        ih_pos_weight: float = 2.0,
    ):
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(QUANTILES, dtype=torch.float32))
        self.huber_w = huber_w
        self.ih_w = ih_w
        self.smooth_w = smooth_w
        self.ih_pos_weight = ih_pos_weight

    def forward(
        self,
        q_pred: Tensor,
        ih_logits: Tensor,
        y: Tensor,
        y_mask: Tensor,
        ih_y: Tensor,
        ih_mask: Tensor,
    ) -> dict[str, Tensor]:
        # 1. Masked multi-quantile pinball loss [B, H, Q]
        err = y[..., None] - q_pred
        q = self.quantiles.view(1, 1, -1)
        pin = torch.maximum(q * err, (q - 1.0) * err)
        # Slightly emphasize critical clinical horizon (first 30m) and upper hypertension tail
        H = y.shape[1]
        h_w = torch.linspace(1.25, 0.85, H, device=y.device).view(1, H, 1)
        m = y_mask[..., None]
        pin_loss = (pin * h_w * m).sum() / (m.sum() * q.shape[-1]).clamp_min(1.0)

        # 2. Masked Huber loss on median
        med = q_pred[..., 3]
        hub = F.smooth_l1_loss(med, y, beta=2.0, reduction="none")
        hub_loss = (hub * y_mask).sum() / y_mask.sum().clamp_min(1.0)

        # 3. Masked clinical IH BCE loss
        pw = torch.full((6,), self.ih_pos_weight, device=y.device)
        bce = F.binary_cross_entropy_with_logits(ih_logits, ih_y, pos_weight=pw, reduction="none")
        ih_loss = (bce * ih_mask).sum() / ih_mask.sum().clamp_min(1.0)

        # 4. Smoothness loss on predicted first-differences vs true first-differences
        if H > 1:
            dm_pred = med[:, 1:] - med[:, :-1]
            dm_true = y[:, 1:] - y[:, :-1]
            dm_mask = y_mask[:, 1:] * y_mask[:, :-1]
            sm_loss = (F.smooth_l1_loss(dm_pred, dm_true, beta=1.0, reduction="none") * dm_mask).sum() / dm_mask.sum().clamp_min(1.0)
        else:
            sm_loss = torch.zeros((), device=y.device)

        total = pin_loss + self.huber_w * hub_loss + self.ih_w * ih_loss + self.smooth_w * sm_loss
        return {"loss": total, "pinball": pin_loss.detach(), "huber": hub_loss.detach(), "ih": ih_loss.detach()}


def _prep_input(x: Tensor, mask: Tensor, last_icp: Tensor, use_anchor: bool) -> Tensor:
    """Concatenate [x, mask, anchor_rel_icp] -> [B, L, 2*C + 1] for rich missingness + anchor awareness."""
    # Add relative ICP (deviation from anchor last_icp) if anchor is available
    parts = [x, mask]
    if use_anchor:
        # Channel 0 is standardized ICP; also append standardized last_icp broadcast
        anc = ((last_icp - 12.0) / 10.0).view(-1, 1, 1).expand(-1, x.shape[1], 1)
        parts.append(anc)
    return torch.cat(parts, dim=-1)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, ff_mult: float = 2.67):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        d_ff = int(d_model * ff_mult)
        self.w12 = nn.Linear(d_model, 2 * d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        y = self.norm1(x)
        a, _ = self.attn(y, y, y, need_weights=False)
        x = x + self.drop1(a)
        y = self.norm2(x)
        u, v = self.w12(y).chunk(2, dim=-1)
        x = x + self.drop2(self.w3(F.silu(u) * v))
        return x


# ---------------------------------------------------------------------------
# 1. PatchTST-Multivariate (Multi-scale patch transformer)
# ---------------------------------------------------------------------------
class PatchTSTMultivar(nn.Module):
    def __init__(
        self,
        n_ch: int,
        ctx_len: int,
        horizon: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        patch_len: int = 8,
        stride: int = 4,
        dropout: float = 0.15,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.use_anchor = use_anchor
        in_dim = 2 * n_ch + (1 if use_anchor else 0)
        self.patch_len = patch_len
        self.stride = stride
        # Multi-scale patch embeddings (fine patch_len and coarse 2*patch_len)
        self.conv_fine = nn.Conv1d(in_dim, d_model // 2, kernel_size=patch_len, stride=stride, padding=patch_len // 2)
        self.conv_coarse = nn.Conv1d(
            in_dim, d_model - d_model // 2, kernel_size=patch_len * 2, stride=stride, padding=patch_len
        )
        n_patches = (ctx_len + stride - 1) // stride + 2
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.pool_q = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)  # learned attention pooling queries
        self.pool_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.head = MonotonicQuantileIHHead(d_model * 3, horizon, use_anchor_residual=use_anchor)

    def forward(self, x: Tensor, mask: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        inp = _prep_input(x, mask, last_icp, self.use_anchor).transpose(1, 2)  # [B, D_in, L]
        pf = self.conv_fine(inp)
        pc = self.conv_coarse(inp)
        n = min(pf.shape[-1], pc.shape[-1])
        h = torch.cat([pf[..., :n], pc[..., :n]], dim=1).transpose(1, 2)  # [B, N, D]
        h = self.in_drop(h + self.pos_emb[:, :n])
        for blk in self.blocks:
            h = blk(h)
        q = self.pool_q.expand(h.shape[0], -1, -1)
        pooled, _ = self.pool_attn(q, h, h, need_weights=False)  # [B, 2, D]
        feat = torch.cat([pooled.reshape(h.shape[0], -1), h[:, -1]], dim=-1)  # [B, 3D]
        return self.head(feat, last_icp)


# ---------------------------------------------------------------------------
# 2. iTransformer (Inverted Variate-Attention Transformer)
# ---------------------------------------------------------------------------
class iTransformer(nn.Module):
    """Each physiological variate's entire context + mask + short-term zoom becomes a token;
    self-attention explicitly learns neuro-hemodynamic interactions across variates!"""

    def __init__(
        self,
        n_ch: int,
        ctx_len: int,
        horizon: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        dropout: float = 0.15,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.n_ch = n_ch
        self.ctx_len = ctx_len
        self.use_anchor = use_anchor
        # Per-variate temporal encoder: [L value + L mask + 30-min recent value] -> d_model
        recent = min(30, ctx_len)
        self.recent = recent
        self.var_enc = nn.Sequential(
            nn.Linear(2 * ctx_len + recent, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        # Learnable identity embedding for each physiological variate + a global CLS/summary token
        self.var_emb = nn.Parameter(torch.randn(1, n_ch + 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.head = MonotonicQuantileIHHead(d_model * 3, horizon, use_anchor_residual=use_anchor)

    def forward(self, x: Tensor, mask: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        # x, mask: [B, L, C] -> [B, C, L]
        xt = x.transpose(1, 2)
        mt = mask.transpose(1, 2)
        rec = xt[:, :, -self.recent :]
        v_in = torch.cat([xt, mt, rec], dim=-1)  # [B, C, 2L + recent]
        tokens = self.var_enc(v_in)  # [B, C, D]
        cls = tokens.mean(dim=1, keepdim=True)
        h = torch.cat([cls, tokens], dim=1) + self.var_emb
        for blk in self.blocks:
            h = blk(h)
        # Concatenate CLS token, primary channel token (ICP if multivar, else ch0), and mean variates
        feat = torch.cat([h[:, 0], h[:, 1], h[:, 1:].mean(dim=1)], dim=-1)
        return self.head(feat, last_icp)


# ---------------------------------------------------------------------------
# 3. ModernTCN (Multi-Scale Dilated ConvNeXt-1D + Squeeze-Excitation)
# ---------------------------------------------------------------------------
class DilatedConvNeXtBlock(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = (kernel_size - 1) * dilation  # causal left padding!
        self.pad = pad
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, dilation=dilation, groups=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 3)
        self.pw2 = nn.Linear(d_model * 3, d_model)
        self.drop = nn.Dropout(dropout)
        # Squeeze-and-Excitation channel recalibration
        self.se = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, D, L]
        y = F.pad(x, (self.pad, 0))
        y = self.dw(y).transpose(1, 2)  # [B, L, D]
        y = self.pw2(self.drop(F.gelu(self.pw1(self.norm(y)))))
        gate = self.se(y.mean(dim=1)).unsqueeze(1)
        return x + (y * gate).transpose(1, 2)


class ModernTCN(nn.Module):
    def __init__(
        self,
        n_ch: int,
        ctx_len: int,
        horizon: int,
        d_model: int = 256,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4, 8),
        dropout: float = 0.15,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.use_anchor = use_anchor
        in_dim = 2 * n_ch + (1 if use_anchor else 0)
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )
        self.blocks = nn.ModuleList([DilatedConvNeXtBlock(d_model, 7, d, dropout) for d in dilations])
        self.head = MonotonicQuantileIHHead(d_model * 3, horizon, use_anchor_residual=use_anchor)

    def forward(self, x: Tensor, mask: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        h = self.stem(_prep_input(x, mask, last_icp, self.use_anchor).transpose(1, 2))  # [B, D, L]
        for blk in self.blocks:
            h = blk(h)
        # Pool last step, last-15-min mean, and full-context mean
        f_last = h[:, :, -1]
        f_rec = h[:, :, -15:].mean(dim=-1)
        f_all = h.mean(dim=-1)
        return self.head(torch.cat([f_last, f_rec, f_all], dim=-1), last_icp)


# ---------------------------------------------------------------------------
# 4. NeuroGRUAttn (Causal Multi-Layer GRU + Multi-Head Attention)
# ---------------------------------------------------------------------------
class NeuroGRUAttn(nn.Module):
    def __init__(
        self,
        n_ch: int,
        ctx_len: int,
        horizon: int,
        d_model: int = 256,
        n_layers: int = 3,
        n_heads: int = 8,
        dropout: float = 0.15,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.use_anchor = use_anchor
        in_dim = 2 * n_ch + (1 if use_anchor else 0)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=dropout)
        self.attn_blk = TransformerBlock(d_model, n_heads, dropout)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = MonotonicQuantileIHHead(d_model * 3, horizon, use_anchor_residual=use_anchor)

    def forward(self, x: Tensor, mask: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        inp = _prep_input(x, mask, last_icp, self.use_anchor)
        h = self.in_proj(inp)
        h, h_n = self.gru(h)
        h = self.attn_blk(h)
        w = torch.softmax(self.attn_pool(h), dim=1)
        f_attn = (h * w).sum(dim=1)
        feat = torch.cat([h[:, -1], h_n[-1], f_attn], dim=-1)
        return self.head(feat, last_icp)


# ---------------------------------------------------------------------------
# 5. NHiTSMultivar (Hierarchical Multi-Rate Residual Stack + Covariate FiLM)
# ---------------------------------------------------------------------------
class NHiTSBlock(nn.Module):
    def __init__(self, in_len: int, d_hidden: int, n_ch_in: int, pool_k: int, out_knots: int, horizon: int, dropout: float):
        super().__init__()
        self.pool_k = pool_k
        self.horizon = horizon
        pooled_len = math.ceil(in_len / pool_k)
        self.mlp = nn.Sequential(
            nn.Linear(pooled_len * n_ch_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.backcast = nn.Linear(d_hidden, in_len * n_ch_in)
        self.forecast_knots = nn.Linear(d_hidden, out_knots * 7)
        self.ih_delta = nn.Linear(d_hidden, 6)
        self.out_knots = out_knots
        self.in_len = in_len
        self.n_ch_in = n_ch_in

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # x: [B, L, C]
        B = x.shape[0]
        xp = F.max_pool1d(x.transpose(1, 2), kernel_size=self.pool_k, stride=self.pool_k, ceil_mode=True)
        h = self.mlp(xp.reshape(B, -1))
        bc = self.backcast(h).view(B, self.in_len, self.n_ch_in)
        knots = self.forecast_knots(h).view(B, 7, self.out_knots)
        fc = F.interpolate(knots, size=self.horizon, mode="linear", align_corners=True).transpose(1, 2)  # [B, H, 7]
        ih = self.ih_delta(h)
        return bc, fc, ih


class NHiTSMultivar(nn.Module):
    def __init__(
        self,
        n_ch: int,
        ctx_len: int,
        horizon: int,
        d_hidden: int = 384,
        dropout: float = 0.15,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.use_anchor = use_anchor
        in_dim = 2 * n_ch + (1 if use_anchor else 0)
        # 4 multi-rate hierarchical blocks: slow trend (pool 16, 4 knots) -> medium (8, 8) -> fast (4, 16) -> fine (1, 30)
        specs = [(16, 4), (8, 8), (4, 16), (2, 24), (1, 30)]
        self.blocks = nn.ModuleList(
            [NHiTSBlock(ctx_len, d_hidden, in_dim, pk, kn, horizon, dropout) for pk, kn in specs]
        )
        self.log_spread = nn.Parameter(torch.linspace(-0.5, 0.7, horizon).view(1, horizon, 1))

    def forward(self, x: Tensor, mask: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        res = _prep_input(x, mask, last_icp, self.use_anchor)
        raw = 0.0
        ih_logits = 0.0
        for blk in self.blocks:
            bc, fc, ih = blk(res)
            res = res - bc
            raw = raw + fc
            ih_logits = ih_logits + ih

        spread = torch.exp(self.log_spread.clamp(-2.0, 2.5))
        med = raw[..., 3] + (last_icp[:, None] if self.use_anchor else 12.0)
        dl1 = F.softplus(raw[..., 2]) * spread[..., 0] + 0.05
        dl2 = F.softplus(raw[..., 1]) * spread[..., 0] + 0.05
        dl3 = F.softplus(raw[..., 0]) * spread[..., 0] + 0.05
        du1 = F.softplus(raw[..., 4]) * spread[..., 0] + 0.05
        du2 = F.softplus(raw[..., 5]) * spread[..., 0] + 0.05
        du3 = F.softplus(raw[..., 6]) * spread[..., 0] + 0.05
        q_out = torch.stack([med - dl1 - dl2 - dl3, med - dl1 - dl2, med - dl1, med, med + du1, med + du1 + du2, med + du1 + du2 + du3], dim=-1)
        return q_out, ih_logits


# ---------------------------------------------------------------------------
# 6. DualStreamNeuroNet (Bespoke Clinical Neuro-Hemodynamic Cross-Attention)
# ---------------------------------------------------------------------------
class DualStreamNeuroNet(nn.Module):
    """Explicitly separates:
      - Stream 1: ICP + ICP volatility/deltas (target autoregressive dynamics) via Multi-Scale TCN + GRU
      - Stream 2: Extracranial hemodynamics & cerebrovascular coupling (ABP, CPP, PRx, HR, RESP, SpO2, CVP)
    Fused via Bidirectional Cross-Attention so extracranial physiology modulates ICP trajectory & crisis risk
    while remaining gracefully robust when arterial/CVP lines are missing!"""

    def __init__(
        self,
        n_ch: int,
        ctx_len: int,
        horizon: int,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.15,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.use_anchor = use_anchor
        self.n_ch = n_ch
        # Stream 1 (ICP dynamics: ch 0 + derived ICP cols 11,12,13 if 14ch store)
        self.icp_cols = [0, 11, 12, 13] if n_ch >= 14 else [0]
        self.cov_cols = [c for c in range(n_ch) if c not in self.icp_cols]
        if not self.cov_cols:
            self.cov_cols = [0]

        icp_in = 2 * len(self.icp_cols) + 1
        cov_in = 2 * len(self.cov_cols)

        # Multi-scale patchify (stride=4 -> 30 tokens for L=120, 60 tokens for L=240)
        self.icp_stem = nn.Sequential(
            nn.Conv1d(icp_in, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
        )
        self.cov_stem = nn.Sequential(
            nn.Conv1d(cov_in, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
        )
        self.icp_gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=dropout)
        self.cov_tcn = nn.ModuleList([DilatedConvNeXtBlock(d_model, 5, d, dropout) for d in (1, 2, 4, 8)])

        # Cross-attention: ICP queries extracranial hemodynamic state & autoregulation (PRx/CPP)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.fusion_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.post_blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(3)])
        self.head = MonotonicQuantileIHHead(d_model * 3, horizon, use_anchor_residual=use_anchor)

    def forward(self, x: Tensor, mask: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        xi = x[:, :, self.icp_cols]
        mi = mask[:, :, self.icp_cols]
        anc = ((last_icp - 12.0) / 10.0).view(-1, 1, 1).expand(-1, x.shape[1], 1)
        icp_in = torch.cat([xi, mi, anc], dim=-1).transpose(1, 2)

        xc = x[:, :, self.cov_cols]
        mc = mask[:, :, self.cov_cols]
        cov_in = torch.cat([xc, mc], dim=-1).transpose(1, 2)

        hi = self.icp_stem(icp_in).transpose(1, 2)  # [B, N, D]
        hi, _ = self.icp_gru(hi)

        hc = self.cov_stem(cov_in)  # [B, D, N]
        for blk in self.cov_tcn:
            hc = blk(hc)
        hc = hc.transpose(1, 2)  # [B, N, D]

        ca, _ = self.cross_attn(self.norm_q(hi), self.norm_kv(hc), self.norm_kv(hc), need_weights=False)
        g = self.fusion_gate(torch.cat([hi, ca], dim=-1))
        h = hi + g * ca
        for blk in self.post_blocks:
            h = blk(h)

        feat = torch.cat([h[:, -1], h[:, -5:].mean(dim=1), h.mean(dim=1)], dim=-1)
        return self.head(feat, last_icp)


# ---------------------------------------------------------------------------
# 7. HybridNeuroFormer (Multi-scale Dilated TCN + Causal GRU + Transformer)
# ---------------------------------------------------------------------------
class HybridNeuroFormer(nn.Module):
    """Combines multi-scale dilated ConvNeXt local waveform/trend extraction, causal GRU state
    tracking, and global Transformer attention over temporal tokens."""

    def __init__(
        self,
        n_ch: int,
        ctx_len: int,
        horizon: int,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.15,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.use_anchor = use_anchor
        in_dim = 2 * n_ch + (1 if use_anchor else 0)
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=5, stride=1, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=1, padding=1),
        )
        self.tcn = nn.ModuleList([DilatedConvNeXtBlock(d_model, 7, d, dropout) for d in (1, 2, 4, 8)])
        # Downsample stride 4 -> compact temporal tokens for GRU + Transformer
        self.down = nn.Conv1d(d_model, d_model, kernel_size=5, stride=4, padding=2)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=dropout)
        self.tr = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(3)])
        self.head = MonotonicQuantileIHHead(d_model * 4, horizon, use_anchor_residual=use_anchor)

    def forward(self, x: Tensor, mask: Tensor, last_icp: Tensor) -> tuple[Tensor, Tensor]:
        h = self.stem(_prep_input(x, mask, last_icp, self.use_anchor).transpose(1, 2))
        for blk in self.tcn:
            h = blk(h)
        f_tcn_last = h[:, :, -1]
        ht = self.down(h).transpose(1, 2)  # [B, L/4, D]
        ht, hn = self.gru(ht)
        for blk in self.tr:
            ht = blk(ht)
        feat = torch.cat([f_tcn_last, ht[:, -1], hn[-1], ht.mean(dim=1)], dim=-1)
        return self.head(feat, last_icp)


def build_model(arch: str, n_ch: int, ctx_len: int, horizon: int, use_anchor: bool = True, **kwargs) -> nn.Module:
    arch = arch.lower()
    if arch == "patchtst":
        return PatchTSTMultivar(n_ch, ctx_len, horizon, use_anchor=use_anchor, **kwargs)
    if arch == "itransformer":
        return iTransformer(n_ch, ctx_len, horizon, use_anchor=use_anchor, **kwargs)
    if arch == "moderntcn":
        return ModernTCN(n_ch, ctx_len, horizon, use_anchor=use_anchor, **kwargs)
    if arch == "neurogru":
        return NeuroGRUAttn(n_ch, ctx_len, horizon, use_anchor=use_anchor, **kwargs)
    if arch == "nhits":
        return NHiTSMultivar(n_ch, ctx_len, horizon, use_anchor=use_anchor, **kwargs)
    if arch == "dualstream":
        return DualStreamNeuroNet(n_ch, ctx_len, horizon, use_anchor=use_anchor, **kwargs)
    if arch == "hybrid":
        return HybridNeuroFormer(n_ch, ctx_len, horizon, use_anchor=use_anchor, **kwargs)
    raise ValueError(f"Unknown arch: {arch}")
