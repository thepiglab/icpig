"""Frontier Spectral-Orthogonal & Second-Order Optimizer Suite for icpig.

Supports 6 single-optimizer families inside one unified `build_optimizer` interface so every
external cosine/warmup LR schedule (`pg["lr"]`) works transparently across all model scripts:
  1. `adamw`           : Standard fused PyTorch AdamW baseline.
  2. `muon`            : Classic Muon (Jordan et al., 2024) — 5-step quintic Newton-Schulz +
                         Moonlight RMS-matched scaling (`0.2 * sqrt(max(m, n))`) + AuxAdamW.
  3. `polar_muon`      : Polar Express Muon (Amsel et al., May 2025) — optimal minimax stage-
                         dependent degree-5 polynomials with BF16 `1.01^d` stability factors!
  4. `normuon`         : NorMuon (Li et al., Late 2025) — Polar Express orthogonalization +
                         per-neuron (row-wise) second-moment adaptive RMS normalization locked
                         to Moonlight 0.2 global RMS!
  5. `cautious_normuon`: Cautious NorMuon (ICLR 2026 Cautious Mask + NorMuon + Cautious AuxAdamW)
                         — masks coordinates where update & gradient signs disagree, rescaled by
                         active fraction to preserve Lyapunov descent!
  6. `soap`            : True Second-Order SOAP (Vyas & Kakade, ICLR 2025) — Shampoo Kronecker
                         eigenbasis preconditioning + AdamW in the rotated eigenbasis!
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from .soap import SOAPWithAuxAdamW


# Optimal 5-step minimax degree-5 coefficients (Amsel et al., May 2025, "The Polar Express")
_POLAR_EXPRESS_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


@torch.no_grad()
def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5) -> Tensor:
    """Classic 5-step quintic Newton-Schulz orthogonal polar factor of 2D matrix G."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


@torch.no_grad()
def zeropower_via_polar_express(G: Tensor, steps: int = 5) -> Tensor:
    """Optimal minimax Polar Express (Amsel et al., May 2025) polar factor in BF16 for ANY 2D shape."""
    assert G.ndim == 2
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.mT
    # Safety factor 1.02 ensures initial singular values <= 1 in BF16 without overflow
    X = X / (X.norm() * 1.02 + 1e-6)
    n_it = min(steps, len(_POLAR_EXPRESS_RAW))
    for i in range(n_it):
        a, b, c = _POLAR_EXPRESS_RAW[i]
        if i < n_it - 1:
            a = a / 1.01
            b = b / (1.01 ** 3)
            c = c / (1.01 ** 5)
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


_AUX_NAME_SUBSTRINGS = (
    "embed",
    "emb",
    "norm",
    "bias",
    "head",
    "lm_head",
    "q_proj_out",
    "mu_head",
    "b_head",
    "pi_head",
    "ih_",
    "aux_cov",
    "bnd_mu_shift",
    "quantile",
    "output_patch",
    "input_patch",
    "patch_in",
    "patch_out",
    "residual_gate",
    "b_delta",
    "mix_logit",
    "D_skip",
    "A_log",
    "dt_bias",
    "queries",
    "pos",
    "cls_token",
    "router_gate",
    "lambda_",
)


def _is_muon_param(name: str, p: Tensor) -> bool:
    if p.ndim != 2:
        return False
    if min(p.shape[0], p.shape[1]) < 16:
        return False
    low = name.lower()
    for pat in _AUX_NAME_SUBSTRINGS:
        if pat in low:
            return False
    return True


class MuonWithAuxAdamW(torch.optim.Optimizer):
    """Unified Muon / Polar Express / NorMuon / Cautious NorMuon (2D hidden) + Aux AdamW (1D/embeds/heads)."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float = 3e-4,
        weight_decay: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms_match: bool = True,
        polar_express: bool = False,
        neuron_norm: bool = False,
        neuron_beta2: float = 0.95,
        cautious: bool = False,
        anchor_wd: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            rms_match=rms_match,
            polar_express=polar_express,
            neuron_norm=neuron_norm,
            neuron_beta2=neuron_beta2,
            cautious=cautious,
            anchor_wd=anchor_wd,
            betas=betas,
            eps=eps,
            use_muon=False,
            lr_scale=1.0,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"]) * float(group.get("lr_scale", 1.0))
            if lr <= 0.0:
                continue
            wd = float(group["weight_decay"])
            anchor_wd = float(group.get("anchor_wd", 0.0))
            cautious = bool(group.get("cautious", False))

            if group.get("use_muon", False):
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                rms_match = bool(group["rms_match"])
                polar_express = bool(group.get("polar_express", False))
                neuron_norm = bool(group.get("neuron_norm", False))
                n_beta2 = float(group.get("neuron_beta2", 0.95))

                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                        state["step"] = 0
                        if neuron_norm:
                            # Row-wise (output-neuron) second-moment vector [rows]
                            state["neuron_v"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
                        if anchor_wd > 0.0:
                            # L2-SP Pretrained-Prior Trust-Region anchor (BF16 to save VRAM!)
                            state["p0"] = p.detach().to(torch.bfloat16).clone()
                    state["step"] = state.get("step", 0) + 1
                    t = state["step"]
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    g_eff = g.add(buf, alpha=mom) if nesterov else buf

                    if polar_express:
                        orth = zeropower_via_polar_express(g_eff, steps=ns_steps).float()
                    else:
                        orth = zeropower_via_newtonschulz5(g_eff, steps=ns_steps).float()

                    rows, cols = p.shape
                    if neuron_norm:
                        # NorMuon (Li et al., 2025): per-neuron row-wise RMS normalization + Moonlight 0.2 RMS lock!
                        row_ms = orth.pow(2).mean(dim=1)  # [rows]
                        nv = state["neuron_v"]
                        nv.mul_(n_beta2).add_(row_ms, alpha=1.0 - n_beta2)
                        v_hat = nv / (1.0 - n_beta2 ** t)
                        u = orth / (v_hat.sqrt().unsqueeze(1) + 1e-8)
                        # Lock global RMS to 0.2 (matching Moonlight Muon & AdamW step scale!)
                        u_rms = u.pow(2).mean().sqrt().clamp_min(1e-8)
                        u = u * (0.2 / u_rms)
                    else:
                        scale = 0.2 * math.sqrt(float(max(rows, cols))) if rms_match else math.sqrt(max(1.0, float(rows) / float(cols)))
                        u = orth * scale

                    if cautious:
                        # Cautious Optimizers (Liang et al., ICLR 2026): Lyapunov-preserving sign-alignment mask
                        mask = (u * g.float() > 0).float()
                        frac = mask.mean().clamp_min(1e-3)
                        u = u * (mask / frac)

                    if anchor_wd > 0.0 and "p0" in state:
                        # L2-SP anchored decay gently pulls fine-tuned weights toward pretrained prior p0 instead of 0!
                        p.add_(state["p0"].to(p.dtype) - p, alpha=lr * anchor_wd)
                    elif wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u.to(p.dtype), alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    u = (exp_avg / bc1) / denom
                    if cautious:
                        mask = (u * g > 0).to(u.dtype)
                        u = u * (mask / mask.mean().clamp_min(1e-3))
                    p.add_(u, alpha=-lr)

        return loss


OPTIMIZER_CHOICES = ["adamw", "muon", "polar_muon", "normuon", "cautious_normuon", "soap"]


def build_optimizer(
    named_groups: list[dict[str, Any]],
    optimizer_name: str = "adamw",
    weight_decay: float = 0.02,
    betas: tuple[float, float] = (0.9, 0.95),
    muon_lr_mult: float = 1.5,
    muon_momentum: float = 0.95,
    ns_steps: int = 5,
    anchor_wd: float = 0.0,
    tag: str = "opt",
) -> torch.optim.Optimizer:
    """Unified builder for AdamW / Muon / Polar-Muon / NorMuon / Cautious-NorMuon / SOAP."""
    opt_key = optimizer_name.lower()
    if opt_key == "adamw":
        pgs = []
        for gi, g in enumerate(named_groups):
            ps = [p for _, p in g["named_params"]]
            if not ps:
                continue
            pg = {"params": ps, "lr": g["lr"], "weight_decay": g.get("weight_decay", weight_decay), "group_id": gi}
            if "group_tag" in g:
                pg["group_tag"] = g["group_tag"]
            pgs.append(pg)
        return torch.optim.AdamW(pgs, weight_decay=weight_decay, betas=betas, fused=torch.cuda.is_available())

    if opt_key == "soap":
        pgs = []
        n_soap_p, n_soap_t, n_aux_p, n_aux_t = 0, 0, 0, 0
        for gi, g in enumerate(named_groups):
            soap_ps, aux_ps = [], []
            force_adamw = bool(g.get("force_adamw", False))
            for name, p in g["named_params"]:
                if (not force_adamw) and _is_muon_param(name, p):
                    soap_ps.append(p)
                    n_soap_p += p.numel()
                    n_soap_t += 1
                else:
                    aux_ps.append(p)
                    n_aux_p += p.numel()
                    n_aux_t += 1
            wd = g.get("weight_decay", weight_decay)
            g_awd = float(g.get("anchor_wd", anchor_wd if g.get("group_tag") == "bb" else 0.0))
            if soap_ps:
                pg = {"params": soap_ps, "lr": g["lr"], "lr_scale": float(muon_lr_mult), "weight_decay": wd, "anchor_wd": g_awd, "use_soap": True, "group_id": gi}
                if "group_tag" in g:
                    pg["group_tag"] = g["group_tag"]
                pgs.append(pg)
            if aux_ps:
                pg = {"params": aux_ps, "lr": g["lr"], "lr_scale": 1.0, "weight_decay": wd, "anchor_wd": 0.0, "use_soap": False, "group_id": gi}
                if "group_tag" in g:
                    pg["group_tag"] = g["group_tag"]
                pgs.append(pg)
        print(
            f"[{tag}] Optimizer=SOAP+AuxAdamW (precond_freq=15, max_dim=2048, lr_mult={muon_lr_mult}, anchor_wd={anchor_wd}): "
            f"SOAP={n_soap_p/1e6:.2f}M ({n_soap_t} 2D matrices) | AuxAdamW={n_aux_p/1e6:.2f}M ({n_aux_t} tensors)",
            flush=True,
        )
        return SOAPWithAuxAdamW(pgs, weight_decay=weight_decay, anchor_wd=anchor_wd, betas=betas, shampoo_beta=0.95, precond_freq=15, max_precond_dim=2048)

    if opt_key not in ("muon", "polar_muon", "normuon", "cautious_normuon"):
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    polar_express = opt_key in ("polar_muon", "normuon", "cautious_normuon")
    neuron_norm = opt_key in ("normuon", "cautious_normuon")
    cautious = opt_key == "cautious_normuon"

    pgs = []
    n_muon_p, n_muon_t, n_aux_p, n_aux_t = 0, 0, 0, 0
    for gi, g in enumerate(named_groups):
        muon_ps, aux_ps = [], []
        force_adamw = bool(g.get("force_adamw", False))
        for name, p in g["named_params"]:
            if (not force_adamw) and _is_muon_param(name, p):
                muon_ps.append(p)
                n_muon_p += p.numel()
                n_muon_t += 1
            else:
                aux_ps.append(p)
                n_aux_p += p.numel()
                n_aux_t += 1
        wd = g.get("weight_decay", weight_decay)
        g_awd = float(g.get("anchor_wd", anchor_wd if g.get("group_tag") == "bb" else 0.0))
        if muon_ps:
            pg = {
                "params": muon_ps,
                "lr": g["lr"],
                "lr_scale": float(muon_lr_mult),
                "weight_decay": wd,
                "anchor_wd": g_awd,
                "use_muon": True,
                "group_id": gi,
            }
            if "group_tag" in g:
                pg["group_tag"] = g["group_tag"]
            pgs.append(pg)
        if aux_ps:
            pg = {
                "params": aux_ps,
                "lr": g["lr"],
                "lr_scale": 1.0,
                "weight_decay": wd,
                "anchor_wd": 0.0,
                "use_muon": False,
                "group_id": gi,
            }
            if "group_tag" in g:
                pg["group_tag"] = g["group_tag"]
            pgs.append(pg)

    print(
        f"[{tag}] Optimizer={opt_key.upper()}+AuxAdamW (polar={polar_express}, neuron_norm={neuron_norm}, cautious={cautious}, "
        f"ns={ns_steps}, mom={muon_momentum}, lr_mult={muon_lr_mult}, anchor_wd={anchor_wd}): "
        f"2D={n_muon_p/1e6:.2f}M ({n_muon_t} matrices) | AuxAdamW={n_aux_p/1e6:.2f}M ({n_aux_t} tensors)",
        flush=True,
    )
    return MuonWithAuxAdamW(
        pgs,
        weight_decay=weight_decay,
        momentum=muon_momentum,
        nesterov=True,
        ns_steps=ns_steps,
        rms_match=True,
        polar_express=polar_express,
        neuron_norm=neuron_norm,
        cautious=cautious,
        anchor_wd=anchor_wd,
        betas=betas,
    )
