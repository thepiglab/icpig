"""Rebuild ext_mimic4 once all 7 MIMIC-IV WDB 0.1.0 ICP records finish downloading, and evaluate all saved checkpoints."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np
import torch

from icpig.metrics import evaluate_forecasts, save_eval_report
from icpig.preprocess import build_window_index, process_mimic4_record
from icpig.schema import ALL_CHANNELS, CONTEXT_LEN, HORIZON_LEN, IH_HORIZONS, IH_THRESHOLDS


def rebuild_ext_mimic4(data_root: Path, store_dir: Path) -> dict:
    """Process all 7 MIMIC-IV WDB 0.1.0 ICP records into standalone ext_mimic4 store matching train normalization."""
    m4_raw = data_root / "raw" / "mimic4wdb" / "waves"
    m4_dirs = sorted({str(p.parent) for p in m4_raw.rglob("*_0000.hea")})
    print(f"Processing {len(m4_dirs)} complete MIMIC-IV WDB 0.1.0 ICP records...", flush=True)
    recs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, max(1, len(m4_dirs)))) as ex:
        for r in ex.map(process_mimic4_record, m4_dirs):
            if r is not None:
                recs.append(r)
                print(f"  {r['record']}: {r['n_min']} min ({r['valid_icp_min']} valid ICP, mean={r['icp_mean']:.1f}, p95={r['icp_p95']:.1f}, ih15={r['has_ih15']}, ih20={r['has_ih20']})", flush=True)

    out_dir = data_root / "store_1m_ext_mimic4"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_meta = json.loads((store_dir / "meta.json").read_text())

    series_list = [r["series_1m"] for r in recs]
    offsets = np.zeros(len(recs) + 1, dtype=np.int64)
    for i, s in enumerate(series_list):
        offsets[i + 1] = offsets[i] + len(s)
    packed = np.concatenate(series_list, axis=0).astype(np.float32) if series_list else np.zeros((0, len(ALL_CHANNELS)), np.float32)

    np.save(out_dir / "series.npy", packed)
    np.save(out_dir / "offsets.npy", offsets)
    rec_splits = ["ext_mimic4"] * len(recs)
    rec_pids = list(range(len(recs)))
    windows = build_window_index(series_list, rec_splits, rec_pids, ctx_len=CONTEXT_LEN, hor_len=HORIZON_LEN, stride_train=5, stride_eval=10)
    w = windows["ext_mimic4"]
    np.save(out_dir / "windows_ext_mimic4.npy", w)

    y_true = np.full((len(w), HORIZON_LEN), np.nan, dtype=np.float32)
    last_icp = np.zeros(len(w), dtype=np.float32)
    for k, (r_idx, anc, _) in enumerate(w):
        off = int(offsets[r_idx])
        y_true[k] = packed[off + anc : off + anc + HORIZON_LEN, 0]
        last_icp[k] = packed[off + anc - 1, 0]
    np.savez_compressed(out_dir / "eval_targets_ext_mimic4.npz", y_true=y_true, last_icp=last_icp, patient_ids=w[:, 2])

    meta = {
        "channel_names": ALL_CHANNELS,
        "ctx_len": CONTEXT_LEN,
        "hor_len": HORIZON_LEN,
        "n_records": len(recs),
        "n_patients": len(recs),
        "ch_mean": base_meta["ch_mean"],
        "ch_std": base_meta["ch_std"],
        "n_windows": int(len(w)),
        "records": [{k: v for k, v in r.items() if k not in ("series_1m", "series_10s")} for r in recs],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Rebuilt ext_mimic4 store: {len(recs)} patients, {len(w)} eval windows", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("ICPIG_DATA", ""))
    ap.add_argument("--store", default="")
    args = ap.parse_args()
    dr = Path(args.data_root)
    st = Path(args.store) if args.store else dr / "store_1m"
    rebuild_ext_mimic4(dr, st)


if __name__ == "__main__":
    main()
