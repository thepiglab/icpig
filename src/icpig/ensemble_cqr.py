"""Multi-family Ensemble optimization + Per-Horizon Adaptive Ensembling + Split & Mondrian (Regime-Stratified) CQR."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .metrics import evaluate_forecasts, ih_prob_from_quantiles, pinball_loss, save_eval_report
from .schema import IH_HORIZONS, IH_THRESHOLDS, Q_HIGH_IDX, Q_LOW_IDX, QUANTILES


def load_model_preds(runs_dir: Path, splits: tuple[str, ...]) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Discover all saved preds_<model>_<split>.npz files across runs_dir (excluding prior ensemble outputs)."""
    models: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for npz_path in sorted(runs_dir.rglob("preds_*.npz")):
        # Avoid recursively pulling in old ensemble_final / ensemble_track_b predictions as base models
        if any(p.name.startswith("ensemble_") for p in npz_path.parents):
            continue
        stem = npz_path.stem
        matched_sp = None
        for sp in splits:
            if stem.endswith("_" + sp):
                matched_sp = sp
                tag = stem[len("preds_") : -len("_" + sp)]
                break
        if matched_sp is None:
            continue
        data = np.load(npz_path)
        models.setdefault(tag, {})[matched_sp] = {k: data[k] for k in data.files}
    return models


def apply_cqr(
    y_val_true: np.ndarray,
    q_val: np.ndarray,
    q_target: np.ndarray,
    alpha: float = 0.10,
) -> np.ndarray:
    """Per-horizon Split Conformalized Quantile Regression (Romano et al., NeurIPS 2019) for [q05, q95]."""
    H = y_val_true.shape[1]
    out = np.sort(q_target.copy(), axis=-1)
    q_val_s = np.sort(q_val, axis=-1)
    margins = np.zeros(H, dtype=np.float32)
    for h in range(H):
        ok = np.isfinite(y_val_true[:, h])
        if ok.sum() < 50:
            continue
        lo = q_val_s[ok, h, Q_LOW_IDX]
        hi = q_val_s[ok, h, Q_HIGH_IDX]
        yt = y_val_true[ok, h]
        scores = np.maximum(lo - yt, yt - hi)
        n = len(scores)
        q_level = min(1.0, np.ceil((1.0 - alpha) * (n + 1)) / n)
        margins[h] = float(np.quantile(scores, q_level))
    out[..., Q_LOW_IDX] = out[..., Q_LOW_IDX] - margins[None, :]
    out[..., Q_HIGH_IDX] = out[..., Q_HIGH_IDX] + margins[None, :]
    return np.sort(out, axis=-1)


def apply_mondrian_cqr(
    y_val_true: np.ndarray,
    q_val: np.ndarray,
    last_icp_val: np.ndarray,
    q_target: np.ndarray,
    last_icp_target: np.ndarray,
    alpha: float = 0.10,
    edges: tuple[float, float] = (15.0, 20.0),
) -> np.ndarray:
    """Mondrian (Clinical ICP-Regime Stratified) Split CQR: separate finite-sample coverage guarantees
    for Normal (<15 mmHg), Borderline (15-20 mmHg), and Intracranial Hypertension (>=20 mmHg) regimes!
    """
    H = y_val_true.shape[1]
    out = np.sort(q_target.copy(), axis=-1)
    q_val_s = np.sort(q_val, axis=-1)

    def _bin_id(x: np.ndarray) -> np.ndarray:
        return np.digitize(x, bins=list(edges))  # 0: <15, 1: 15-20, 2: >=20

    b_val = _bin_id(last_icp_val)
    b_tgt = _bin_id(last_icp_target)

    # Global fallback margins
    glob_m = np.zeros(H, dtype=np.float32)
    for h in range(H):
        ok = np.isfinite(y_val_true[:, h])
        if ok.sum() >= 50:
            sc = np.maximum(q_val_s[ok, h, Q_LOW_IDX] - y_val_true[ok, h], y_val_true[ok, h] - q_val_s[ok, h, Q_HIGH_IDX])
            ql = min(1.0, np.ceil((1.0 - alpha) * (len(sc) + 1)) / len(sc))
            glob_m[h] = float(np.quantile(sc, ql))

    for bid in (0, 1, 2):
        mt = b_tgt == bid
        if not mt.any():
            continue
        mv = b_val == bid
        margins = glob_m.copy()
        for h in range(H):
            ok = mv & np.isfinite(y_val_true[:, h])
            if ok.sum() < 40:
                continue
            sc = np.maximum(q_val_s[ok, h, Q_LOW_IDX] - y_val_true[ok, h], y_val_true[ok, h] - q_val_s[ok, h, Q_HIGH_IDX])
            ql = min(1.0, np.ceil((1.0 - alpha) * (len(sc) + 1)) / len(sc))
            margins[h] = float(np.quantile(sc, ql))
        out[mt, :, Q_LOW_IDX] = out[mt, :, Q_LOW_IDX] - margins[None, :]
        out[mt, :, Q_HIGH_IDX] = out[mt, :, Q_HIGH_IDX] + margins[None, :]
    return np.sort(out, axis=-1)


def _is_shift_invariant_model(tag: str) -> bool:
    """True iff model uses strictly shift-invariant scaling (Timestral, TimesFM, Toto-2.0, FlowState, Moirai-2.0, TiRex, Chronos, NeuroDeltaNet, NeuroMamba2, NeuroTitans, NeuroJEPA shiftinv/v3/v4/MoE/Flow/UrsinoSDE/TTT-MCL, Pure-RevIN)."""
    tl = tag.lower()
    if tl.startswith("ts") or any(k in tl for k in ("timestral", "timesfm", "toto2", "flowstate", "moirai2", "tirex", "deltanet", "mamba2", "titans", "samba", "chronos")):
        return True
    if any(k in tl for k in ("pure_revin", "shiftinv", "neurojepa3", "neurojepa4", "neurojepa_moe", "neurojepa_flow", "neurojepa_ursino", "neurojepa_ttt")):
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hor-len", type=int, default=0, help="Optional horizon length override (e.g. 240 for Track D 4-hour ensemble)")
    args = ap.parse_args()

    store_dir = Path(args.store)
    runs_dir = Path(args.runs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = tuple(sp for sp in ("val", "test", "test_barcelona", "ext_mimic4", "ext_charis") if (store_dir / f"eval_targets_{sp}.npz").exists())
    if args.hor_len and args.hor_len > 0:
        from .models.timestral_models import RawICPWindowDataset
        targets = {}
        for sp in splits:
            ds = RawICPWindowDataset(store_dir, split=sp, ctx_len=1536, hor_len=args.hor_len, return_cov_future=False)
            ys, licps, pids = [], [], []
            for i in range(len(ds)):
                b = ds[i]
                ym = b["y_mask"].numpy().astype(bool)
                ys.append(np.where(ym, b["y"].numpy(), np.nan))
                licps.append(float(b["last_icp"]))
                pids.append(int(b["pid"]))
            targets[sp] = {
                "y_true": np.stack(ys, axis=0).astype(np.float32),
                "last_icp": np.array(licps, dtype=np.float32),
                "patient_ids": np.array(pids, dtype=np.int64),
            }
    else:
        targets = {sp: dict(np.load(store_dir / f"eval_targets_{sp}.npz")) for sp in splits}

    models = load_model_preds(runs_dir, splits)
    print(f"Discovered {len(models)} models with predictions:", sorted(models.keys()), flush=True)

    leaderboard: dict[str, dict[str, Any]] = {}
    val_crps: dict[str, float] = {}

    for tag, sp_dict in sorted(models.items()):
        if "val" not in sp_dict:
            continue
        if sp_dict["val"]["y_q"].shape[:2] != targets["val"]["y_true"].shape[:2]:
            continue
        leaderboard[tag] = {}
        for sp in splits:
            if sp not in sp_dict:
                continue
            d = sp_dict[sp]
            ih = {k[3:]: v for k, v in d.items() if k.startswith("ih_")} or None
            m = evaluate_forecasts(targets[sp]["y_true"], d["y_q"], targets[sp]["last_icp"], targets[sp]["patient_ids"], ih_probs=ih)
            leaderboard[tag][sp] = m
        crps_v = float(leaderboard[tag]["val"]["crps_all"])
        if not np.isfinite(crps_v):
            print(f"  [SKIP non-finite val CRPS] {tag}: {crps_v}", flush=True)
            leaderboard.pop(tag, None)
            continue
        val_crps[tag] = crps_v

    def _is_v1_ts(name: str) -> bool:
        return name.startswith("timestral_") and "_ft_" in name

    ranked = [
        t for t, c in sorted(val_crps.items(), key=lambda x: x[1])
        if np.isfinite(c)
        and "extracranial" not in t
        and "mimiconly" not in t
        and "barcelonaonly" not in t
        and t not in ("persistence", "damped_trend", "multivar_ridge")
        and not _is_v1_ts(t)
        and all(sp in models[t] for sp in splits)
    ]

    ts_cands = [t for t in ranked if t.startswith("ts") or "timestral" in t]
    c3_cands = [t for t in ranked if "chronos3" in t]
    tfm_cands = [t for t in ranked if "timesfm" in t]
    toto_cands = [t for t in ranked if "toto2" in t]
    tirex_cands = [t for t in ranked if "tirex" in t]
    compact_fm_cands = [t for t in ranked if any(k in t for k in ("flowstate", "moirai2"))]
    ssm48_cands = [t for t in ranked if any(k in t for k in ("deltanet", "mamba2", "titans", "samba"))]
    jepa_cands = [t for t in ranked if "neurojepa" in t and "scratch_ctrl" not in t and "frozen_probe" not in t]
    jepa3_cands = [t for t in jepa_cands if any(k in t for k in ("neurojepa3", "neurojepa4", "neurojepa_moe", "ttt_mcl", "ttt_moe", "ursino_sde"))]
    gbdt_cands = [t for t in ranked if any(g in t for g in ("xgboost", "lightgbm", "catboost"))]
    muon_si_cands = [t for t in ranked if "muon" in t and _is_shift_invariant_model(t)]
    known_set = set(ts_cands + c3_cands + tfm_cands + toto_cands + tirex_cands + compact_fm_cands + ssm48_cands + jepa_cands + gbdt_cands)
    neural_cands = [t for t in ranked if t not in known_set and "chronos" not in t and "neurojepa" not in t]
    revin_cands = [t for t in neural_cands if "pure_revin" in t]

    # Diverse Grand Super-Ensemble pool (dedicated per-lab + Muon buckets so all 8 Western FMs, Muon variants & all 14 scratch paradigms compete fairly!)
    top_k: list[str] = []
    for lst, cap in (
        (ts_cands, 10), (c3_cands, 10), (muon_si_cands, 10), (tfm_cands, 4), (toto_cands, 4),
        (tirex_cands, 4), (compact_fm_cands, 4), (ssm48_cands, 6),
        (jepa_cands, 10), (neural_cands, 3), (gbdt_cands, 3),
    ):
        for t in lst[:cap]:
            if t not in top_k:
                top_k.append(t)
    if len(top_k) < 2:
        top_k = ranked[:12]

    # 100% Shift-Invariant Cross-Paradigm Pool across ALL 8 Western FMs + ALL 14 Bespoke Scratch Paradigms + Muon Champions
    shiftinv_pool: list[str] = []
    jepa_si = [t for t in jepa_cands if _is_shift_invariant_model(t)]
    for lst, cap in (
        (ts_cands, 10), (c3_cands, 10), (muon_si_cands, 10), (tfm_cands, 4), (toto_cands, 4),
        (tirex_cands, 4), (compact_fm_cands, 4), (ssm48_cands, 6),
        (jepa_si, 10), (revin_cands, 2),
    ):
        for t in lst[:cap]:
            if t not in shiftinv_pool:
                shiftinv_pool.append(t)

    H_store = targets["val"]["y_true"].shape[1]

    def _eval_and_save_ensemble(
        ens_name: str,
        ens_q: dict[str, np.ndarray],
        ens_ih: dict[str, dict[str, np.ndarray]],
        do_mondrian: bool = True,
    ) -> None:
        leaderboard[ens_name] = {}
        leaderboard[f"{ens_name}_cqr"] = {}
        if do_mondrian:
            leaderboard[f"{ens_name}_mcqr"] = {}
        for sp in splits:
            ih_arg = ens_ih[sp] if ens_ih[sp] else None
            m_ens = evaluate_forecasts(targets[sp]["y_true"], ens_q[sp], targets[sp]["last_icp"], targets[sp]["patient_ids"], ih_probs=ih_arg)
            leaderboard[ens_name][sp] = m_ens
            np.savez_compressed(out_dir / f"preds_{ens_name}_{sp}.npz", y_q=ens_q[sp], **{f"ih_{k}": v for k, v in ens_ih[sp].items()})

            q_cqr = apply_cqr(targets["val"]["y_true"], ens_q["val"], ens_q[sp], alpha=0.10)
            m_cqr = evaluate_forecasts(targets[sp]["y_true"], q_cqr, targets[sp]["last_icp"], targets[sp]["patient_ids"], ih_probs=ih_arg)
            leaderboard[f"{ens_name}_cqr"][sp] = m_cqr
            np.savez_compressed(out_dir / f"preds_{ens_name}_cqr_{sp}.npz", y_q=q_cqr, **{f"ih_{k}": v for k, v in ens_ih[sp].items()})

            if do_mondrian:
                q_mcqr = apply_mondrian_cqr(
                    targets["val"]["y_true"], ens_q["val"], targets["val"]["last_icp"],
                    ens_q[sp], targets[sp]["last_icp"], alpha=0.10,
                )
                m_mcqr = evaluate_forecasts(targets[sp]["y_true"], q_mcqr, targets[sp]["last_icp"], targets[sp]["patient_ids"], ih_probs=ih_arg)
                leaderboard[f"{ens_name}_mcqr"][sp] = m_mcqr
                np.savez_compressed(out_dir / f"preds_{ens_name}_mcqr_{sp}.npz", y_q=q_mcqr, **{f"ih_{k}": v for k, v in ens_ih[sp].items()})

    def _fit_weights_slice(cand_list: list[str], h_slice: slice) -> np.ndarray:
        yt_va = targets["val"]["y_true"][:, h_slice]
        ok_va = np.isfinite(yt_va)
        stack_va = np.stack([np.sort(models[t]["val"]["y_q"][:, h_slice, :], axis=-1) for t in cand_list], axis=0)

        def obj(raw_w: np.ndarray) -> float:
            w = np.exp(raw_w - np.max(raw_w))
            w = w / w.sum()
            blend = np.tensordot(w, stack_va, axes=(0, 0))
            pin = pinball_loss(yt_va, blend, QUANTILES)
            return float(2.0 * np.mean(pin[ok_va]))

        res = minimize(obj, np.zeros(len(cand_list)), method="Powell", options={"maxiter": 600})
        w_opt = np.exp(res.x - np.max(res.x))
        return (w_opt / w_opt.sum()).astype(np.float64)

    def _blend_ih(cand_list: list[str], w_opt: np.ndarray, sp: str) -> dict[str, np.ndarray]:
        out_ih: dict[str, np.ndarray] = {}
        if H_store == 60:
            for thr in IH_THRESHOLDS:
                for h in IH_HORIZONS:
                    key = f"ih{int(thr)}_{h}m"
                    min_s = 3 if h <= 15 else 5
                    p_blend = np.zeros(len(targets[sp]["last_icp"]), dtype=np.float32)
                    for t, w in zip(cand_list, w_opt):
                        if f"ih_{key}" in models[t][sp]:
                            pt = models[t][sp][f"ih_{key}"]
                        else:
                            ps = np.sort(ih_prob_from_quantiles(models[t][sp]["y_q"], thr)[:, :h], axis=1)
                            pt = ps[:, -min_s:].mean(axis=1)
                        p_blend += float(w) * pt
                    out_ih[key] = p_blend
        return out_ih

    def _fit_and_eval_blend(cand_list: list[str], ens_name: str, do_mondrian: bool = True) -> dict[str, float]:
        w_opt = _fit_weights_slice(cand_list, slice(0, H_store))
        w_map = {t: round(float(w), 4) for t, w in zip(cand_list, w_opt)}
        print(f"OPTIMIZED WEIGHTS [{ens_name}]:", json.dumps(w_map, indent=2), flush=True)
        ens_q, ens_ih = {}, {}
        for sp in splits:
            st = np.stack([np.sort(models[t][sp]["y_q"], axis=-1) for t in cand_list], axis=0)
            ens_q[sp] = np.tensordot(w_opt, st, axes=(0, 0)).astype(np.float32)
            ens_ih[sp] = _blend_ih(cand_list, w_opt, sp)
        _eval_and_save_ensemble(ens_name, ens_q, ens_ih, do_mondrian=do_mondrian)
        return w_map

    def _fit_and_eval_horizon_adaptive(cand_list: list[str], ens_name: str) -> dict[str, dict[str, float]]:
        b1 = H_store // 4
        b2 = H_store // 2
        bands = [("short", slice(0, b1)), ("mid", slice(b1, b2)), ("long", slice(b2, H_store))]
        w_by_band: dict[str, np.ndarray] = {}
        w_report: dict[str, dict[str, float]] = {}
        for bname, sl in bands:
            wb = _fit_weights_slice(cand_list, sl)
            w_by_band[bname] = wb
            w_report[bname] = {t: round(float(w), 4) for t, w in zip(cand_list, wb)}
        print(f"HORIZON-ADAPTIVE WEIGHTS [{ens_name}]:", json.dumps(w_report, indent=2), flush=True)

        w_mean = (w_by_band["short"] + w_by_band["mid"] + w_by_band["long"]) / 3.0
        ens_q, ens_ih = {}, {}
        for sp in splits:
            N = targets[sp]["y_true"].shape[0]
            Q = len(QUANTILES)
            q_out = np.zeros((N, H_store, Q), dtype=np.float32)
            for bname, sl in bands:
                st = np.stack([np.sort(models[t][sp]["y_q"][:, sl, :], axis=-1) for t in cand_list], axis=0)
                q_out[:, sl, :] = np.tensordot(w_by_band[bname], st, axes=(0, 0)).astype(np.float32)
            ens_q[sp] = q_out
            ens_ih[sp] = _blend_ih(cand_list, w_mean, sp)
        _eval_and_save_ensemble(ens_name, ens_q, ens_ih, do_mondrian=True)
        return w_report

    if len(ts_cands) >= 2:
        w_ts = _fit_and_eval_blend(ts_cands[:12], "timestral_ensemble")
        (out_dir / "timestral_ensemble_weights.json").write_text(json.dumps(w_ts, indent=2))

    if len(jepa_cands) >= 2:
        w_jepa = _fit_and_eval_blend(jepa_cands[:8], "neurojepa_ensemble")
        (out_dir / "neurojepa_ensemble_weights.json").write_text(json.dumps(w_jepa, indent=2))

    if len(jepa3_cands) >= 2:
        w_j3 = _fit_and_eval_blend(jepa3_cands[:6], "neurojepa_v3_ensemble")
        (out_dir / "neurojepa_v3_ensemble_weights.json").write_text(json.dumps(w_j3, indent=2))

    if len(shiftinv_pool) >= 2:
        w_si = _fit_and_eval_blend(shiftinv_pool, "shiftinv_super_ensemble")
        (out_dir / "shiftinv_super_ensemble_weights.json").write_text(json.dumps(w_si, indent=2))
        w_ha = _fit_and_eval_horizon_adaptive(shiftinv_pool, "horizon_shiftinv_ensemble")
        (out_dir / "horizon_shiftinv_weights.json").write_text(json.dumps(w_ha, indent=2))

    if len(top_k) >= 2:
        weights_map = _fit_and_eval_blend(top_k, "super_ensemble")
        (out_dir / "ensemble_weights.json").write_text(json.dumps(weights_map, indent=2))

    save_eval_report(out_dir / "leaderboard.json", leaderboard)

    def sort_key(item: tuple[str, dict[str, Any]]) -> float:
        d = item[1].get("test", item[1].get("val", {}))
        return float(d.get("crps_all", 999.0))

    lines = ["# icpig Multivariate ICP Forecasting Leaderboard\n"]
    for sp in splits:
        lines.append(f"\n## Split: `{sp}` (n={targets[sp]['y_true'].shape[0]} windows, {len(np.unique(targets[sp]['patient_ids']))} patients)\n")
        lines.append("| Model | MAE (all) | RMSE (all) | Skill vs Pers | CRPS | Cov90 | Wid90 | MAE@15m | MAE@30m | MAE@60m | IH15 30m AUC | IH20 30m AUC | Onset IH20 30m AUC | Macro MAE |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag, sp_map in sorted(leaderboard.items(), key=sort_key):
            m = sp_map.get(sp)
            if not m:
                continue
            def fmt(k: str) -> str:
                v = m.get(k)
                return f"{v:.4f}" if isinstance(v, (int, float)) else "-"
            lines.append(
                f"| `{tag}` | {fmt('mae_all')} | {fmt('rmse_all')} | {fmt('skill_all')} | {fmt('crps_all')} | "
                f"{fmt('cov90_all')} | {fmt('wid90_all')} | {fmt('mae_at_15m')} | {fmt('mae_at_30m')} | {fmt('mae_at_60m')} | "
                f"{fmt('auroc_ih15_30m')} | {fmt('auroc_ih20_30m')} | {fmt('onset_auroc_ih20_30m')} | {fmt('patient_macro_mae')} |"
            )
    md = "\n".join(lines) + "\n"
    (out_dir / "LEADERBOARD.md").write_text(md)
    print(f"Wrote leaderboard with {len(leaderboard)} models to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
