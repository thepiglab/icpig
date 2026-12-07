"""Harvest 125 Hz US MIMIC-III Raw Physiological Waveforms (ABP, ECG, PLETH, RESP + ICP) for Cross-Continent Track C (aICP).

Scans the 265 high-resolution strictly unmatched MIMIC-III records (ZERO overlap with frozen eval splits!)
from PhysioNet `mimic3wdb/1.0`, extracts clean 10-second windows resampled cleanly from 125 Hz -> 62.5 Hz
(exact 625-sample schema matching Barcelona SICU Track C `aICP-v2`!):
  X: [N, 4, 625] float32 -> [ABP, ECG_II, PLETH, RESP] @ 62.5 Hz (ZERO ICP input!)
  y_now: [N] float32     -> mean invasive ICP (mmHg) in that 10s window
  y_fut15m: [N] float32  -> max/mean invasive ICP (mmHg) 15 minutes ahead
  session_id: [N] str    -> MIMIC-III unmatched record ID (for strict session-grouped CV & cross-continent eval!)

Runs strictly on CPU (no GPU required).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import wfdb


def _find_sig_idx(sig_names: list[str], candidates: tuple[str, ...]) -> int:
    up = [s.upper().strip() for s in sig_names]
    for c in candidates:
        cu = c.upper()
        for i, s in enumerate(up):
            if s == cu or s.startswith(cu):
                return i
    return -1


import urllib.request


def _list_long_segments(rec_rel: str, min_samples: int = 20 * 60 * 125) -> list[str]:
    """Fetch master .hea text directly (~50ms) and return child segment names with length >= min_samples."""
    url = f"https://physionet.org/files/mimic3wdb/1.0/{rec_rel}.hea"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "icpig-research/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    if not lines:
        return []
    # Multi-segment master header has '/' in record name on line 0: e.g. "3002645/476 9 125 ..."
    segs: list[tuple[int, str]] = []
    if "/" in lines[0].split()[0]:
        for ln in lines[1:]:
            parts = ln.strip().split()
            if len(parts) >= 2 and not parts[0].startswith(("~", "#")) and not parts[0].endswith("_layout"):
                try:
                    slen = int(parts[1])
                    if slen >= min_samples:
                        segs.append((slen, parts[0]))
                except ValueError:
                    pass
        segs.sort(reverse=True)
        return [s for _, s in segs[:4]]
    return [rec_rel.split("/")[-1]]


def _process_record(rec_rel: str, max_win_per_rec: int = 28) -> dict[str, Any] | None:
    """Fetch 125 Hz waveform segments from PhysioNet mimic3wdb/1.0, QC, and resample 2:1 -> 62.5 Hz."""
    pn_dir = "mimic3wdb/1.0/" + "/".join(rec_rel.split("/")[:-1])
    win_125 = 1250   # 10 seconds @ 125 Hz -> decimate 2:1 -> 625 samples @ 62.5 Hz
    fut_off = 15 * 60 * 125  # +15 minutes ahead

    seg_names = _list_long_segments(rec_rel, min_samples=fut_off + 3 * win_125)
    if not seg_names:
        return None

    X_list, yn_list, yf_list = [], [], []
    for seg_name in seg_names:
        if len(X_list) >= max_win_per_rec:
            break
        try:
            hdr = wfdb.rdheader(seg_name, pn_dir=pn_dir)
        except Exception:
            continue

        fs = float(getattr(hdr, "fs", 0.0) or 0.0)
        if abs(fs - 125.0) > 2.0:
            continue
        sig_names = list(getattr(hdr, "sig_name", []) or [])
        i_icp = _find_sig_idx(sig_names, ("ICP",))
        i_abp = _find_sig_idx(sig_names, ("ABP", "ART"))
        i_ecg = _find_sig_idx(sig_names, ("II", "III", "V", "AVR", "ECG"))
        i_pleth = _find_sig_idx(sig_names, ("PLETH",))
        i_resp = _find_sig_idx(sig_names, ("RESP",))

        if i_icp < 0 or i_abp < 0 or (i_ecg < 0 and i_pleth < 0):
            continue

        sig_len = int(getattr(hdr, "sig_len", 0) or 0)
        if sig_len < win_125 + fut_off + 1250:
            continue

        need = max_win_per_rec - len(X_list)
        stride = max(8 * 60 * 125, (sig_len - fut_off - win_125) // max(1, need))
        anchors = list(range(30 * 125, sig_len - fut_off - win_125, stride))[:need]

        req_ch = [i_icp, i_abp]
        for idx in (i_ecg, i_pleth, i_resp):
            if idx >= 0 and idx not in req_ch:
                req_ch.append(idx)

        for anc in anchors:
            try:
                r_now = wfdb.rdrecord(seg_name, pn_dir=pn_dir, sampfrom=anc, sampto=anc + win_125, channels=req_ch)
                r_fut = wfdb.rdrecord(seg_name, pn_dir=pn_dir, sampfrom=anc + fut_off, sampto=anc + fut_off + win_125, channels=[i_icp])
            except Exception:
                continue
            p_now = r_now.p_signal
            p_fut = r_fut.p_signal
            if p_now is None or p_fut is None or p_now.shape[0] != win_125 or p_fut.shape[0] != win_125:
                continue

            ch_map = {orig_i: local_i for local_i, orig_i in enumerate(req_ch)}
            icp_w = p_now[:, ch_map[i_icp]].astype(np.float32)
            abp_w = p_now[:, ch_map[i_abp]].astype(np.float32)
            icp_f = p_fut[:, 0].astype(np.float32)

            if not (np.isfinite(icp_w).mean() > 0.95 and np.isfinite(abp_w).mean() > 0.95 and np.isfinite(icp_f).mean() > 0.90):
                continue
            y_now = float(np.nanmedian(icp_w))
            y_fut = float(np.nanmedian(icp_f))
            abp_med = float(np.nanmedian(abp_w))
            abp_pp = float(np.nanpercentile(abp_w, 95) - np.nanpercentile(abp_w, 5))
            if not (-5.0 <= y_now <= 80.0 and -5.0 <= y_fut <= 80.0):
                continue
            if not (35.0 <= abp_med <= 180.0 and 15.0 <= abp_pp <= 140.0):
                continue

            def _extract_625(sig_i: int) -> np.ndarray:
                if sig_i < 0:
                    return np.zeros(625, dtype=np.float32)
                arr = p_now[:, ch_map[sig_i]].astype(np.float32)
                ok = np.isfinite(arr)
                if ok.mean() < 0.80:
                    return np.zeros(625, dtype=np.float32)
                med = float(np.nanmedian(arr))
                arr = np.where(ok, arr, med)
                return 0.5 * (arr[0::2] + arr[1::2])

            w4 = np.stack([_extract_625(i_abp), _extract_625(i_ecg), _extract_625(i_pleth), _extract_625(i_resp)], axis=0)
            X_list.append(w4)
            yn_list.append(y_now)
            yf_list.append(y_fut)

    if len(X_list) < 3:
        return None
    return {
        "rec": rec_rel,
        "X": np.stack(X_list, axis=0).astype(np.float32),
        "y_now": np.array(yn_list, dtype=np.float32),
        "y_fut15m": np.array(yf_list, dtype=np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="JSON/JSONL manifest of unmatched MIMIC-III ICP records")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-recs", type=int, default=260)
    ap.add_argument("--max-win-per-rec", type=int, default=28)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    # Discover unmatched waveform paths (strip trailing 'n' from numeric record names -> raw waveform record!)
    raw_recs: list[str] = []
    if args.manifest.suffix == ".jsonl":
        for line in args.manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            r = row.get("rec") or row.get("record") or row.get("path") or ""
            if r.endswith("n"):
                r = r[:-1]
            if r and r not in raw_recs:
                raw_recs.append(r)
    else:
        meta = json.loads(args.manifest.read_text())
        for r in meta.get("records", meta.get("record_ids", [])):
            if isinstance(r, dict):
                r = r.get("record") or r.get("rec") or r.get("record_id") or ""
            if r.endswith("n"):
                r = r[:-1]
            if r and r not in raw_recs:
                raw_recs.append(r)

    raw_recs = raw_recs[: args.max_recs]
    print(f"[TrackC-US] Scanning {len(raw_recs)} unmatched MIMIC-III 125 Hz waveform records with {args.workers} workers...", flush=True)

    Xs, yns, yfs, sids = [], [], [], []
    ok_recs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_record, r, args.max_win_per_rec): r for r in raw_recs}
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                ok_recs += 1
                Xs.append(res["X"])
                yns.append(res["y_now"])
                yfs.append(res["y_fut15m"])
                sids.extend([res["rec"]] * len(res["y_now"]))
            if done_i % 25 == 0 or done_i == len(raw_recs):
                tot_w = sum(len(a) for a in yns)
                print(f"  [TrackC-US] {done_i}/{len(raw_recs)} scanned | valid_recs={ok_recs} | windows={tot_w} | elapsed={time.time()-t0:.1f}s", flush=True)

    if not Xs:
        raise RuntimeError("No valid MIMIC-III waveform windows harvested!")

    X_all = np.concatenate(Xs, axis=0)
    yn_all = np.concatenate(yns, axis=0)
    yf_all = np.concatenate(yfs, axis=0)
    sid_all = np.array(sids)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X_all, y_now=yn_all, y_fut15m=yf_all, session_id=sid_all, fs=np.float32(62.5))
    summary = {
        "n_windows": int(len(yn_all)),
        "n_sessions": int(ok_recs),
        "ih15_rate": float((yn_all >= 15.0).mean()),
        "ih20_rate": float((yn_all >= 20.0).mean()),
        "icp_median": float(np.median(yn_all)),
        "icp_iqr": [float(np.percentile(yn_all, 25)), float(np.percentile(yn_all, 75))],
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print("[TrackC-US] DONE!", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
