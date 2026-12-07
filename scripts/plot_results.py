"""Generate publication-quality evaluation figures from icpig leaderboard and saved predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _is_ts(n: str) -> bool:
    return "timestral" in n or n.startswith("ts209m") or n.startswith("ts123m") or n.startswith("ts28m")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ensemble-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store_dir = Path(args.store)
    runs_dir = Path(args.runs)
    ens_dir = Path(args.ensemble_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    lb = json.loads((ens_dir / "leaderboard.json").read_text())
    test_tgt = dict(np.load(store_dir / "eval_targets_test.npz"))

    # 1. Model Comparison Bar Chart (Test CRPS, MAE, New-Onset IH20 30m AUROC)
    # Pick best representative models across all families + top Timestral V2 + ensembles
    items = [
        (k, v["test"]) for k, v in lb.items()
        if "test" in v and "extracranial" not in k and not (k.startswith("timestral_") and "_ft_" in k)
    ]
    items.sort(key=lambda x: x[1].get("crps_all", 999.0))
    # Keep top 10 + ensure ensembles, NeuroJEPA, persistence, chronos, best GBDT, best scratch neural, best ZS Timestral are shown
    must_show = [
        "super_ensemble_cqr", "super_ensemble", "timestral_ensemble_cqr", "neurojepa_ensemble_cqr", "neurojepa_ensemble",
        "ts123m_v2_joint_aux_L1536_s101", "ts209m_v2_last10_aux_L1536_s42",
        "neurojepa2_full2d_sigreg_L1024", "neurojepa2_full2d_sigreg_L512", "neurojepa2_large_sigreg_L512",
        "xgboost", "catboost", "lightgbm",
        "dualstream_multivar_L240_s42", "pure_revin_moderntcn_L240",
        "timestral_209m_zs_past_cov_L1536", "timestral_209m_zs_past_cov_L512",
        "chronos_2_zs_joint_L240", "chronos_bolt_base_zs_univar_L240",
        "multivar_ridge", "persistence",
    ]
    chosen_keys = [k for k, _ in items[:8]]
    for mk in must_show:
        if mk in lb and "test" in lb[mk] and mk not in chosen_keys:
            chosen_keys.append(mk)
    top_items = sorted([(k, lb[k]["test"]) for k in chosen_keys], key=lambda x: x[1].get("crps_all", 999.0))[:22]

    names = [k for k, _ in top_items][::-1]
    crps = [m.get("crps_all", np.nan) for _, m in top_items][::-1]
    maes = [m.get("mae_all", np.nan) for _, m in top_items][::-1]
    aucs = [m.get("onset_auroc_ih20_30m", np.nan) for _, m in top_items][::-1]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 8.2), sharey=True)
    y_pos = np.arange(len(names))
    colors = [
        "#1b9e77" if ("super_ensemble" in n or "timestral_ensemble" in n) else (
            "#008080" if "neurojepa" in n else (
                "#d95f02" if _is_ts(n) else (
                    "#e7298a" if "chronos" in n else (
                        "#7570b3" if any(g in n for g in ("lightgbm", "catboost", "xgboost")) else (
                            "#666666" if n in ("persistence", "multivar_ridge") else "#386cb0"
                        )
                    )
                )
            )
        )
        for n in names
    ]

    axes[0].barh(y_pos, crps, color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=8.5)
    axes[0].set_xlabel("CRPS (mmHg, lower is better)")
    axes[0].set_title("Probabilistic Calibration (CRPS)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(y_pos, maes, color=colors)
    axes[1].set_xlabel("MAE 1-60m (mmHg, lower is better)")
    axes[1].set_title("Point Accuracy (MAE)")
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(y_pos, aucs, color=colors)
    axes[2].set_xlabel("AUROC (higher is better)")
    axes[2].set_title("New-Onset Severe IH (>=20 mmHg, 30m)")
    axes[2].set_xlim(0.70, 0.92)
    axes[2].grid(axis="x", alpha=0.3)

    fig.suptitle("icpig — Held-Out MIMIC-III Benchmark (Green=Ensemble, Teal=NeuroJEPA Ours, Orange=Timestral, Pink=Chronos, Purple=GBDT, Blue=Neural)", fontsize=11.0)
    plt.tight_layout()
    fig.savefig(out_dir / "fig1_leaderboard_test.png", dpi=160)
    plt.close(fig)

    # 2. Horizon MAE Curves (1..60 min) for representative families
    pick = []
    for cand in [
        "persistence", "multivar_ridge", "xgboost",
        "chronos_2_zs_joint_L240",
        "dualstream_multivar_L240_s42",
        "neurojepa_ensemble",
        "timestral_209m_zs_past_cov_L1536",
        "ts123m_v2_joint_aux_L1536_s101",
        "super_ensemble_cqr",
    ]:
        for p in [ens_dir / f"preds_{cand}_test.npz"] + list(runs_dir.rglob(f"preds_{cand}_test.npz")):
            if p.exists():
                pick.append((cand, p))
                break
    if pick:
        yt = test_tgt["y_true"]
        ok = np.isfinite(yt)
        fig, ax = plt.subplots(figsize=(10.0, 5.8))
        t_min = np.arange(1, yt.shape[1] + 1)
        for nm, p in pick:
            q = np.load(p)["y_q"]
            med = q[..., 3]
            h_mae = [float(np.abs(yt[ok[:, h], h] - med[ok[:, h], h]).mean()) for h in range(yt.shape[1])]
            lw = 2.8 if "ensemble" in nm else (2.1 if _is_ts(nm) else 1.6)
            ls = "--" if nm in ("persistence", "multivar_ridge") or "_zs_" in nm else "-"
            ax.plot(t_min, h_mae, label=nm, linewidth=lw, linestyle=ls)
        ax.set_xlabel("Forecast Horizon (minutes)")
        ax.set_ylabel("MAE (mmHg)")
        ax.set_title("Held-Out Patient Forecast Error vs Horizon (1 to 60 minutes)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        plt.tight_layout()
        fig.savefig(out_dir / "fig2_horizon_mae_curves.png", dpi=160)
        plt.close(fig)

    # 3. Example Held-Out Patient Crisis Forecast Trajectories with 90% CQR bands
    ens_npz = ens_dir / "preds_super_ensemble_cqr_test.npz"
    if ens_npz.exists():
        q_ens = np.load(ens_npz)["y_q"]
        yt = test_tgt["y_true"]
        licp = test_tgt["last_icp"]
        ok_cnt = np.isfinite(yt).mean(axis=1)
        peak = np.nanmax(yt, axis=1)
        crisis_idx = np.where((ok_cnt > 0.92) & (licp < 18.0) & (peak >= 22.0) & (peak <= 50.0))[0]
        if len(crisis_idx) >= 4:
            chosen = crisis_idx[np.linspace(0, len(crisis_idx) - 1, 4, dtype=int)]
            fig, axes = plt.subplots(2, 2, figsize=(13, 8))
            t_f = np.arange(1, yt.shape[1] + 1)
            for ax, idx in zip(axes.flat, chosen):
                ax.fill_between(t_f, q_ens[idx, :, 0], q_ens[idx, :, 6], color="#1b9e77", alpha=0.18, label="90% CQR PI")
                ax.fill_between(t_f, q_ens[idx, :, 2], q_ens[idx, :, 4], color="#1b9e77", alpha=0.35, label="50% PI")
                ax.plot(t_f, q_ens[idx, :, 3], color="#1b9e77", lw=2.2, label="Ensemble Median")
                ax.plot(t_f, yt[idx], color="#111111", lw=1.8, label="Observed ICP")
                ax.axhline(20.0, color="#d62728", ls="--", lw=1.2, alpha=0.7, label="Severe IH (20 mmHg)")
                ax.axhline(15.0, color="#ff7f0e", ls=":", lw=1.1, alpha=0.7, label="IH (15 mmHg)")
                ax.axhline(licp[idx], color="#888888", ls="-.", lw=1.0, alpha=0.6, label=f"Anchor ({licp[idx]:.1f})")
                ax.set_title(f"Held-Out Crisis Window #{idx} (Patient {test_tgt['patient_ids'][idx]})")
                ax.set_xlabel("Minutes Ahead")
                ax.set_ylabel("ICP (mmHg)")
                ax.grid(alpha=0.25)
            axes[0, 0].legend(fontsize=7.5, loc="upper left")
            fig.suptitle("Super-Ensemble + CQR Probabilistic Forecasts on Unseen New-Onset IH Crises", fontsize=12)
            plt.tight_layout()
            fig.savefig(out_dir / "fig3_crisis_trajectories.png", dpi=160)
            plt.close(fig)

    # 4. Timestral Context-Length Scaling + 4-Hospital Cross-Continent Generalization
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Left panel: Context length scaling (ZS vs FT Timestral-209M & 123M + NeuroJEPA-v2 up to 34h!)
    zs_pts = [
        (120, "timestral_209m_zs_past_cov_L120"),
        (240, "timestral_209m_zs_past_cov_L240"),
        (384, "timestral_209m_zs_past_cov_L384"),
        (512, "timestral_209m_zs_past_cov_L512"),
        (768, "timestral_209m_zs_past_cov_L768"),
        (1024, "timestral_209m_zs_past_cov_L1024"),
        (1536, "timestral_209m_zs_past_cov_L1536"),
    ]
    ft209_pts = [
        (120, "timestral_209m_ft_past_cov_full_L120"),
        (240, "ts209m_v2_joint_L240_s42"),
        (384, "ts209m_v2_pastcov_L384_s42"),
        (512, "ts209m_v2_joint_aux_L512_s42"),
        (768, "ts209m_v2_last10_aux_L768_s42"),
        (1024, "ts209m_v2_joint_aux_L1024_s101"),
        (1536, "ts209m_v2_joint_aux_L1536_s42"),
        (2048, "ts209m_v2_last10_aux_L2048_s42"),
    ]
    ft123_pts = [
        (120, "timestral_123m_ft_past_cov_full_L120"),
        (240, "timestral_123m_ft_past_cov_full_L240"),
        (512, "ts123m_v2_pastcov_L512_s77"),
        (768, "ts123m_v2_pastcov_L768_s42"),
        (1024, "ts123m_v2_joint_aux_L1024_s42"),
        (1536, "ts123m_v2_joint_aux_L1536_s101"),
        (2048, "ts123m_v2_joint_aux_L2048_s42"),
    ]
    jepa_pts = [
        (512, "neurojepa2_full2d_sigreg_L512"),
        (1024, "neurojepa2_full2d_sigreg_L1024"),
        (1536, "neurojepa2_full2d_sigreg_L1536"),
    ]
    for label, pts, col, mk, ls in [
        ("Timestral-209M Zero-Shot (past_cov)", zs_pts, "#e66101", "s", "--"),
        ("Timestral-209M V2 Fine-Tuned", ft209_pts, "#d95f02", "o", "-"),
        ("Timestral-123M V2 Fine-Tuned", ft123_pts, "#1b9e77", "^", "-"),
        ("NeuroJEPA-v2 Full-2D (Ours)", jepa_pts, "#008080", "D", "-"),
    ]:
        xs, ys = [], []
        for L, key in pts:
            if key in lb and "test" in lb[key]:
                xs.append(L)
                ys.append(lb[key]["test"]["crps_all"])
        if xs:
            axes[0].plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.2, color=col, label=label)
    if "dualstream_multivar_L240_s42" in lb:
        axes[0].axhline(lb["dualstream_multivar_L240_s42"]["test"]["crps_all"], color="#386cb0", ls=":", lw=1.6, label="Best Scratch Neural (DualStream L240)")
    if "xgboost" in lb:
        axes[0].axhline(lb["xgboost"]["test"]["crps_all"], color="#7570b3", ls="-.", lw=1.5, label="Best GBDT (XGBoost)")
    axes[0].set_xlabel("Context Window Length L (minutes)")
    axes[0].set_ylabel("Held-Out Test CRPS (mmHg, lower is better)")
    axes[0].set_title("Circadian Context-Length Scaling (2h to 34h)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # Right panel: 4-Hospital Cross-Continent MAE comparison
    hosp_splits = [("test", "US MIMIC-III\n(Held-out)"), ("test_barcelona", "EU Barcelona\n(Held-out)"), ("ext_mimic4", "US MIMIC-IV\n(Zero-shot)"), ("ext_charis", "US CHARIS TBI\n(Zero-shot)")]
    comp_models = [
        ("persistence", "Persistence", "#888888"),
        ("xgboost", "XGBoost", "#7570b3"),
        ("dualstream_multivar_L240_s42", "DualStream (Global)", "#386cb0"),
        ("chronos_2_zs_joint_L240", "Chronos-2 ZS", "#e7298a"),
        ("neurojepa_ensemble", "NeuroJEPA Ensemble (Ours)", "#008080"),
        ("timestral_209m_zs_past_cov_L1536", "Timestral-209M ZS L1536", "#fdae6b"),
        ("ts123m_v2_joint_aux_L1536_s101", "Timestral-123M V2 L1536", "#d95f02"),
        ("super_ensemble_cqr", "Super-Ensemble + CQR", "#1b9e77"),
    ]
    avail_m = [(k, lbl, c) for k, lbl, c in comp_models if k in lb and all(sp in lb[k] for sp, _ in hosp_splits)]
    if avail_m:
        x = np.arange(len(hosp_splits))
        w = 0.82 / len(avail_m)
        for i, (k, lbl, c) in enumerate(avail_m):
            vals = [lb[k][sp]["mae_all"] for sp, _ in hosp_splits]
            axes[1].bar(x + (i - (len(avail_m) - 1) / 2.0) * w, vals, width=w, label=lbl, color=c)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([lbl for _, lbl in hosp_splits], fontsize=9)
        axes[1].set_ylabel("MAE 1-60m (mmHg, lower is better)")
        axes[1].set_title("Cross-Hospital & Cross-Continent Generalization")
        axes[1].grid(axis="y", alpha=0.3)
        axes[1].legend(fontsize=7.5, ncol=2, loc="upper left")

    fig.suptitle("Timestral Context Scaling & Multi-Hospital Out-of-Distribution Generalization", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / "fig4_scaling_and_generalization.png", dpi=160)
    plt.close(fig)

    print(f"Saved figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
