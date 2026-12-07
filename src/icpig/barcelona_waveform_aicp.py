"""Large-scale non-invasive raw-waveform aICP (inspired by npj Digital Medicine s41746-024-01227-0).

Trains a multi-scale 1D ResNet + Spectral-Morphology network strictly WITHOUT any ICP input,
using 10-second 62.5 Hz raw extracranial waveforms (BP_WAV, ECG_WAV, PLETH, RESP) across all
extracted Hospital Clinic de Barcelona SICU recordings (~232 recordings, strict session-grouped split)
to estimate current ICP and detect/forecast intracranial hypertension (ICP >= 15 mmHg and >= 20 mmHg,
now and +15 minutes ahead)!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .waveform_aicp import WaveformAICPNet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcn-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=128)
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

    if not Xs:
        print("No waveform windows found in", bcn_dir)
        return

    X = np.concatenate(Xs, axis=0)
    y_now = np.concatenate(yns, axis=0)
    y_fut = np.concatenate(yfs, axis=0)
    sid_arr = np.concatenate(sids, axis=0)
    uniq = np.unique(sid_arr)
    print(f"Barcelona raw-waveform non-invasive aICP dataset: X={X.shape}, sessions={len(uniq)}, IH15={(y_now>=15).mean():.2%}, IH20={(y_now>=20).mean():.2%}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 5-fold session-grouped CV
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    s_fold = {s: i % 5 for i, s in enumerate(perm)}
    folds = np.array([s_fold[s] for s in sid_arr])

    oof = np.zeros((len(X), 4), dtype=np.float32)
    for f in range(5):
        tr = folds != f
        te = folds == f
        torch.manual_seed(42 + f)
        model = WaveformAICPNet(in_ch=4, d=160).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
        ds_tr = TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y_now[tr]), torch.from_numpy(y_fut[tr]))
        loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * max(1, len(loader)))
        pos_w = torch.tensor(float(((y_now[tr] < 15.0).sum() + 1) / ((y_now[tr] >= 15.0).sum() + 1)), device=dev).clamp(1.0, 6.0)
        model.train()
        for _ in range(args.epochs):
            for xb, yn, yf in loader:
                xb, yn, yf = xb.to(dev), yn.to(dev), yf.to(dev)
                out = model(xb)
                loss = (
                    F.smooth_l1_loss(out[:, 0], yn, beta=2.0)
                    + F.smooth_l1_loss(out[:, 1], yf, beta=2.0)
                    + 2.5 * F.binary_cross_entropy_with_logits(out[:, 2], (yn >= 15.0).float(), pos_weight=pos_w)
                    + 2.5 * F.binary_cross_entropy_with_logits(out[:, 3], (yf >= 15.0).float(), pos_weight=pos_w)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
        model.eval()
        with torch.inference_mode():
            te_idx = np.where(te)[0]
            for s in range(0, len(te_idx), 512):
                j = te_idx[s : s + 512]
                oof[j] = model(torch.from_numpy(X[j]).to(dev)).cpu().numpy()

    p_now = 1.0 / (1.0 + np.exp(-np.clip(oof[:, 2], -20, 20)))
    p_fut = 1.0 / (1.0 + np.exp(-np.clip(oof[:, 3], -20, 20)))
    # Also compute session-level aggregated AUROC (as in s41746-024-01227-0!)
    s_gt, s_sc = [], []
    for s in uniq:
        m = sid_arr == s
        s_gt.append(int((y_now[m] >= 15.0).mean() >= 0.5))
        s_sc.append(float(p_now[m].mean()))
    sess_auc = float(roc_auc_score(s_gt, s_sc)) if 0 < sum(s_gt) < len(s_gt) else None

    res: dict[str, Any] = {
        "cohort": "barcelona_sicu_62.5hz_extracranial_aICP",
        "modalities": ["BP_WAV", "ECG_WAV", "PLETH", "RESP"],
        "n_windows": int(len(X)),
        "n_sessions": int(len(uniq)),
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
    (out_dir / "metrics_barcelona_waveform_aicp.json").write_text(json.dumps(res, indent=2))
    print("BARCELONA NON-INVASIVE 62.5Hz aICP 5-FOLD CV RESULTS:\n", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
