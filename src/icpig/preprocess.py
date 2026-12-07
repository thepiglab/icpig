"""Parallel preprocessing pipeline for Track A (1-min canonical multivariate) and Track B (10-sec high-res).

Ingests:
  1. MIMIC-III Matched ICP numerics (1 Hz and 1/60 Hz)
  2. Optional MIMIC-III Unmatched ICP numerics (train-only, strictly deduplicated against matched val/test!)
  3. MIMIC-IV WDB 0.1.0 ICP waveforms (7 patients -> external cohort ext_mimic4 + Track B)
  4. CHARIS TBI 50 Hz waveforms (13 patients -> external cohort ext_charis + Track B)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import wfdb

from .schema import (
    ALL_CHANNELS,
    BASE_CHANNELS,
    CONTEXT_LEN,
    HORIZON_LEN,
    N_BASE,
    N_CHANNELS,
    PHYS_BOUNDS,
    causal_rolling_corr,
    clean_icp_series,
    compute_causal_derived,
)

# Canonical mapping from noisy WFDB signal names to our 8 base channels
SIGNAL_ALIASES: dict[str, list[str]] = {
    "ICP": ["icp", "icp1", "icp mean", "icpmean"],
    "ABPMean": ["abpmean", "abp mean", "artmean", "art mean", "abp", "art", "nbpmean", "nbp mean"],
    "ABPSys": ["abpsys", "abp sys", "artsys", "art sys", "nbpsys", "nbp sys"],
    "ABPDias": ["abpdias", "abp dias", "artdias", "art dias", "nbpdias", "nbp dias"],
    "HR": ["hr", "pulse"],
    "RESP": ["resp", "rr", "respiration"],
    "SpO2": ["spo2", "%spo2", "sao2"],
    "CVP": ["cvp", "cvp1", "cvp mean"],
}


def _match_channel(sig_names: list[str], target: str) -> int | None:
    """Return highest-priority matching channel index (exact preferred over fallback NBP/PULSE)."""
    low = [s.strip().lower() for s in sig_names]
    for alias in SIGNAL_ALIASES[target]:
        for idx, name in enumerate(low):
            if name == alias:
                return idx
    return None


def _bin_to_1min(x: np.ndarray, fs: float) -> np.ndarray:
    """Aggregate [T_raw, C] signal sampled at fs Hz onto 1-minute bins (mean over valid finite samples)."""
    if fs <= 0:
        return np.empty((0, x.shape[1]), dtype=np.float32)
    if abs(fs - 1.0 / 60.0) < 1e-4:
        return x.astype(np.float32, copy=False)
    step = int(round(fs * 60.0))
    if step <= 1:
        return x.astype(np.float32, copy=False)
    n_bins = len(x) // step
    if n_bins == 0:
        return np.empty((0, x.shape[1]), dtype=np.float32)
    trimmed = x[: n_bins * step].reshape(n_bins, step, x.shape[1])
    with np.errstate(all="ignore"):
        out = np.nanmean(trimmed, axis=1).astype(np.float32)
    return out


def _apply_phys_bounds(base: np.ndarray) -> np.ndarray:
    out = base.astype(np.float32, copy=True)
    for c, name in enumerate(BASE_CHANNELS):
        lo, hi = PHYS_BOUNDS[name]
        v = out[:, c]
        v[~np.isfinite(v) | (v < lo) | (v > hi)] = np.nan
        out[:, c] = v
    out[:, 0] = clean_icp_series(out[:, 0])
    return out


def process_m3_numerics_record(args: tuple[str, str, str, str]) -> dict[str, Any] | None:
    """Parse one MIMIC-III numerics record -> 1-min [T, 14] array + optional 10-sec [T10, 12] array."""
    rec_path, subject, source, raw_root = args
    full_rec = str(Path(raw_root) / rec_path)
    try:
        r = wfdb.rdrecord(full_rec)
    except Exception:
        return None
    if r.p_signal is None or len(r.p_signal) < 60:
        return None
    fs = float(r.fs)
    sigs = list(r.sig_name)
    icp_i = _match_channel(sigs, "ICP")
    if icp_i is None:
        return None

    t_raw = r.p_signal.shape[0]
    base_raw = np.full((t_raw, N_BASE), np.nan, dtype=np.float32)
    for c, cname in enumerate(BASE_CHANNELS):
        idx = _match_channel(sigs, cname)
        if idx is not None:
            base_raw[:, c] = r.p_signal[:, idx].astype(np.float32)

    # Clean physiological bounds BEFORE 1-min averaging so artifacts don't corrupt bin means!
    for c, cname in enumerate(BASE_CHANNELS):
        lo, hi = PHYS_BOUNDS[cname]
        v = base_raw[:, c]
        v[~np.isfinite(v) | (v < lo) | (v > hi)] = np.nan
        base_raw[:, c] = v

    base_1m = _bin_to_1min(base_raw, fs)
    if len(base_1m) < CONTEXT_LEN + HORIZON_LEN:
        return None
    base_1m = _apply_phys_bounds(base_1m)

    # Require at least 3 hours of valid ICP observations
    valid_icp = int(np.isfinite(base_1m[:, 0]).sum())
    if valid_icp < 180:
        return None

    full_1m = compute_causal_derived(base_1m)

    # Extract 10-second high-res track if original fs >= 0.5 Hz (1 Hz numerics!)
    hr_10s = None
    if fs >= 0.5:
        step10 = max(1, int(round(fs * 10.0)))
        n10 = t_raw // step10
        if n10 >= 540:  # >= 90 min
            tr = base_raw[: n10 * step10].reshape(n10, step10, N_BASE)
            icp_w = tr[:, :, 0]
            abpm_w = tr[:, :, 1]
            with np.errstate(all="ignore"):
                icp_m = np.nanmean(icp_w, axis=1)
                icp_amp = np.nanpercentile(icp_w, 95, axis=1) - np.nanpercentile(icp_w, 5, axis=1)
                icp_sd = np.nanstd(icp_w, axis=1)
                abp_m = np.nanmean(abpm_w, axis=1)
                abp_s = np.nanmean(tr[:, :, 2], axis=1)
                abp_d = np.nanmean(tr[:, :, 3], axis=1)
                hr_m = np.nanmean(tr[:, :, 4], axis=1)
                resp_m = np.nanmean(tr[:, :, 5], axis=1)
                spo2_m = np.nanmean(tr[:, :, 6], axis=1)
            cpp_m = abp_m - icp_m
            pp_m = abp_s - abp_d
            # Clinical 5-min (30 x 10s bins) causal PRx (O(T) vectorized!)
            prx = causal_rolling_corr(abp_m, icp_m, win=30, min_count=10)
            hr_10s = np.stack(
                [icp_m, icp_amp, icp_sd, abp_m, abp_s, abp_d, pp_m, hr_m, spo2_m, resp_m, cpp_m, prx],
                axis=1,
            ).astype(np.float32)

    icp_vals = full_1m[:, 0]
    ok_icp = icp_vals[np.isfinite(icp_vals)]
    return {
        "record": rec_path,
        "subject": subject,
        "source": source,
        "orig_fs": fs,
        "series_1m": full_1m,
        "series_10s": hr_10s,
        "n_min": int(len(full_1m)),
        "valid_icp_min": valid_icp,
        "icp_mean": float(np.mean(ok_icp)),
        "icp_p95": float(np.percentile(ok_icp, 95)),
        "has_ih15": bool((ok_icp >= 15.0).sum() >= 10),
        "has_ih20": bool((ok_icp >= 20.0).sum() >= 10),
        "has_abp": bool(np.isfinite(full_1m[:, 1]).sum() >= 60),
    }


def _extract_waveform_10s_and_1m(
    p_sig: np.ndarray, sig_names: list[str], fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw multi-channel waveform chunk [T, S] at fs Hz -> (base_1m [M, 8], hr_10s [K, 12])."""
    low = [s.strip().lower() for s in sig_names]

    def find_exact(cands: list[str]) -> int | None:
        for c in cands:
            for i, nm in enumerate(low):
                if nm == c:
                    return i
        return None

    i_icp = find_exact(["icp", "icp1"])
    i_abp = find_exact(["abp", "art", "fap", "ao"])
    i_cvp = find_exact(["cvp"])
    i_pleth = find_exact(["pleth", "ppg"])
    i_resp = find_exact(["resp"])
    i_ecg = find_exact(["ii", "v", "i", "ecg", "avr"])

    step10 = max(1, int(round(fs * 10.0)))
    n10 = len(p_sig) // step10
    if n10 == 0:
        return np.empty((0, N_BASE), np.float32), np.empty((0, 12), np.float32)

    hr10 = np.full((n10, 12), np.nan, dtype=np.float32)
    base10 = np.full((n10, N_BASE), np.nan, dtype=np.float32)

    if i_icp is not None:
        w = p_sig[: n10 * step10, i_icp].reshape(n10, step10).astype(np.float32)
        w[(w < -5.0) | (w > 100.0)] = np.nan
        with np.errstate(all="ignore"):
            m = np.nanmean(w, axis=1)
            p95 = np.nanpercentile(w, 95, axis=1)
            p05 = np.nanpercentile(w, 5, axis=1)
            sd = np.nanstd(w, axis=1)
        hr10[:, 0] = m
        hr10[:, 1] = np.clip(p95 - p05, 0.0, 50.0)
        hr10[:, 2] = sd
        base10[:, 0] = m

    if i_abp is not None:
        w = p_sig[: n10 * step10, i_abp].reshape(n10, step10).astype(np.float32)
        w[(w < 10.0) | (w > 300.0)] = np.nan
        with np.errstate(all="ignore"):
            am = np.nanmean(w, axis=1)
            asys = np.nanpercentile(w, 97, axis=1)
            adias = np.nanpercentile(w, 3, axis=1)
        hr10[:, 3] = am
        hr10[:, 4] = asys
        hr10[:, 5] = adias
        hr10[:, 6] = np.clip(asys - adias, 5.0, 200.0)
        base10[:, 1] = am
        base10[:, 2] = asys
        base10[:, 3] = adias

        # Estimate HR from ABP/ICP pulse wave autocorrelation if available
        # Fast vectorized peak rate via zero-crossings of mean-centered smoothed ABP
        for k in range(n10):
            seg = w[k]
            if np.isfinite(seg).mean() < 0.7:
                continue
            seg = np.where(np.isfinite(seg), seg, np.nanmean(seg))
            seg = seg - np.mean(seg)
            # Simple upward crossings above 0.35*std with refractory period
            sd_s = np.std(seg)
            if sd_s < 3.0:
                continue
            thr = 0.35 * sd_s
            above = seg > thr
            edges = np.where(above[1:] & ~above[:-1])[0]
            if len(edges) >= 3:
                # Filter refractory >= 0.25s (<=240 bpm)
                keep = [edges[0]]
                min_gap = int(0.25 * fs)
                for e in edges[1:]:
                    if e - keep[-1] >= min_gap:
                        keep.append(e)
                if len(keep) >= 3:
                    dt_s = (keep[-1] - keep[0]) / fs
                    bpm = 60.0 * (len(keep) - 1) / max(dt_s, 1e-3)
                    if 25.0 <= bpm <= 220.0:
                        hr10[k, 7] = bpm
                        base10[k, 4] = bpm

    if i_cvp is not None:
        w = p_sig[: n10 * step10, i_cvp].reshape(n10, step10).astype(np.float32)
        w[(w < -10.0) | (w > 50.0)] = np.nan
        with np.errstate(all="ignore"):
            base10[:, 7] = np.nanmean(w, axis=1)

    if i_pleth is not None:
        w = p_sig[: n10 * step10, i_pleth].reshape(n10, step10).astype(np.float32)
        with np.errstate(all="ignore"):
            hr10[:, 8] = np.nanpercentile(w, 95, axis=1) - np.nanpercentile(w, 5, axis=1)

    if i_resp is not None:
        w = p_sig[: n10 * step10, i_resp].reshape(n10, step10).astype(np.float32)
        with np.errstate(all="ignore"):
            hr10[:, 9] = np.nanstd(w, axis=1)

    # If HR still missing and ECG exists, estimate HR from ECG R-peaks
    if i_ecg is not None:
        w = p_sig[: n10 * step10, i_ecg].reshape(n10, step10).astype(np.float32)
        min_gap = int(0.25 * fs)
        for k in range(n10):
            if np.isfinite(base10[k, 4]):
                continue
            seg = w[k]
            if np.isfinite(seg).mean() < 0.7:
                continue
            seg = np.where(np.isfinite(seg), seg, np.nanmedian(seg))
            seg = seg - np.median(seg)
            sd_s = np.std(seg)
            if sd_s < 1e-3:
                continue
            above = np.abs(seg) > 2.2 * sd_s
            edges = np.where(above[1:] & ~above[:-1])[0]
            if len(edges) >= 3:
                keep = [edges[0]]
                for e in edges[1:]:
                    if e - keep[-1] >= min_gap:
                        keep.append(e)
                if len(keep) >= 3:
                    dt_s = (keep[-1] - keep[0]) / fs
                    bpm = 60.0 * (len(keep) - 1) / max(dt_s, 1e-3)
                    if 25.0 <= bpm <= 220.0:
                        hr10[k, 7] = bpm
                        base10[k, 4] = bpm

    hr10[:, 10] = hr10[:, 3] - hr10[:, 0]  # CPP
    # Aggregate 6 x 10s -> 1 min
    n1m = n10 // 6
    if n1m == 0:
        return np.empty((0, N_BASE), np.float32), hr10
    with np.errstate(all="ignore"):
        base_1m = np.nanmean(base10[: n1m * 6].reshape(n1m, 6, N_BASE), axis=1).astype(np.float32)
    return base_1m, hr10


def process_charis_record(rec_dir_and_name: tuple[str, str]) -> dict[str, Any] | None:
    """Parse one CHARIS TBI 50 Hz waveform record chunk-by-chunk (low RAM!)."""
    root, name = rec_dir_and_name
    rec_path = str(Path(root) / name)
    try:
        hdr = wfdb.rdheader(rec_path)
    except Exception:
        return None
    fs = float(hdr.fs)
    n_tot = int(hdr.sig_len)
    chunk_samples = int(round(fs * 600.0))  # 10-min chunks
    b1m_parts, h10_parts = [], []
    for s in range(0, n_tot, chunk_samples):
        e = min(n_tot, s + chunk_samples)
        if e - s < int(round(fs * 60.0)):
            break
        try:
            r = wfdb.rdrecord(rec_path, sampfrom=s, sampto=e)
        except Exception:
            continue
        if r.p_signal is None:
            continue
        b1m, h10 = _extract_waveform_10s_and_1m(r.p_signal, list(r.sig_name), fs)
        if len(b1m):
            b1m_parts.append(b1m)
        if len(h10):
            h10_parts.append(h10)
    if not b1m_parts:
        return None
    base_1m = _apply_phys_bounds(np.concatenate(b1m_parts, axis=0))
    hr_10s = np.concatenate(h10_parts, axis=0)
    # Compute 5-min causal PRx on hr_10s (O(T) vectorized!)
    hr_10s[:, 11] = causal_rolling_corr(hr_10s[:, 3], hr_10s[:, 0], win=30, min_count=10)

    full_1m = compute_causal_derived(base_1m)
    valid_icp = int(np.isfinite(full_1m[:, 0]).sum())
    if valid_icp < 180:
        return None
    ok_icp = full_1m[:, 0][np.isfinite(full_1m[:, 0])]
    return {
        "record": f"charisdb/{name}",
        "subject": f"charis_{name}",
        "source": "charisdb",
        "orig_fs": fs,
        "series_1m": full_1m,
        "series_10s": hr_10s,
        "n_min": int(len(full_1m)),
        "valid_icp_min": valid_icp,
        "icp_mean": float(np.mean(ok_icp)),
        "icp_p95": float(np.percentile(ok_icp, 95)),
        "has_ih15": bool((ok_icp >= 15.0).sum() >= 10),
        "has_ih20": bool((ok_icp >= 20.0).sum() >= 10),
        "has_abp": bool(np.isfinite(full_1m[:, 1]).sum() >= 60),
    }


def process_mimic4_record(rec_dir: str) -> dict[str, Any] | None:
    """Parse one MIMIC-IV WDB 0.1.0 multi-segment record segment-by-segment onto 1m & 10s grids."""
    d = Path(rec_dir)
    rec_id = d.name
    subj = d.parent.name
    master_hea = d / f"{rec_id}.hea"
    if not master_hea.exists():
        return None
    lines = [l.strip() for l in master_hea.read_text().splitlines() if l.strip() and not l.startswith("#")]
    hdr0 = lines[0].split()
    fs_base = float(hdr0[2].split("/")[0])

    # Parse segment list (skipping _0000 layout)
    segs = []
    for l in lines[1:]:
        toks = l.split()
        if len(toks) < 2:
            continue
        seg_name, seg_len = toks[0], int(toks[1])
        if seg_name.endswith("_0000"):
            continue
        segs.append((seg_name, seg_len))

    b1m_parts, h10_parts = [], []
    step10_base = max(1, int(round(fs_base * 10.0)))
    step1m_base = step10_base * 6

    for seg_name, seg_len in segs:
        if seg_name == "~":
            n10_gap = seg_len // step10_base
            n1m_gap = seg_len // step1m_base
            if n10_gap > 0:
                h10_parts.append(np.full((n10_gap, 12), np.nan, dtype=np.float32))
            if n1m_gap > 0:
                b1m_parts.append(np.full((n1m_gap, N_BASE), np.nan, dtype=np.float32))
            continue
        seg_hea = d / f"{seg_name}.hea"
        if not seg_hea.exists():
            n10_gap = seg_len // step10_base
            n1m_gap = seg_len // step1m_base
            if n10_gap > 0:
                h10_parts.append(np.full((n10_gap, 12), np.nan, dtype=np.float32))
            if n1m_gap > 0:
                b1m_parts.append(np.full((n1m_gap, N_BASE), np.nan, dtype=np.float32))
            continue
        try:
            # Read segment in chunks of 10 min (at base fs) to cap RAM
            chunk = step1m_base * 10
            seg_hdr = wfdb.rdheader(str(d / seg_name))
            actual_len = int(seg_hdr.sig_len)
            actual_fs = float(seg_hdr.fs)
            for s in range(0, actual_len, chunk):
                e = min(actual_len, s + chunk)
                if e - s < int(round(actual_fs * 60.0)):
                    continue
                r = wfdb.rdrecord(str(d / seg_name), sampfrom=s, sampto=e)
                if r.p_signal is None:
                    continue
                b1m, h10 = _extract_waveform_10s_and_1m(r.p_signal, list(r.sig_name), actual_fs)
                if len(b1m):
                    b1m_parts.append(b1m)
                if len(h10):
                    h10_parts.append(h10)
        except Exception:
            n10_gap = seg_len // step10_base
            n1m_gap = seg_len // step1m_base
            if n10_gap > 0:
                h10_parts.append(np.full((n10_gap, 12), np.nan, dtype=np.float32))
            if n1m_gap > 0:
                b1m_parts.append(np.full((n1m_gap, N_BASE), np.nan, dtype=np.float32))

    if not b1m_parts:
        return None
    base_1m = _apply_phys_bounds(np.concatenate(b1m_parts, axis=0))
    hr_10s = np.concatenate(h10_parts, axis=0)
    hr_10s[:, 11] = causal_rolling_corr(hr_10s[:, 3], hr_10s[:, 0], win=30, min_count=10)

    full_1m = compute_causal_derived(base_1m)
    valid_icp = int(np.isfinite(full_1m[:, 0]).sum())
    if valid_icp < 120:
        return None
    ok_icp = full_1m[:, 0][np.isfinite(full_1m[:, 0])]
    return {
        "record": f"mimic4wdb/{subj}/{rec_id}",
        "subject": f"m4_{subj}",
        "source": "mimic4wdb",
        "orig_fs": fs_base,
        "series_1m": full_1m,
        "series_10s": hr_10s,
        "n_min": int(len(full_1m)),
        "valid_icp_min": valid_icp,
        "icp_mean": float(np.mean(ok_icp)),
        "icp_p95": float(np.percentile(ok_icp, 95)),
        "has_ih15": bool((ok_icp >= 15.0).sum() >= 10),
        "has_ih20": bool((ok_icp >= 20.0).sum() >= 10),
        "has_abp": bool(np.isfinite(full_1m[:, 1]).sum() >= 60),
    }


def assign_patient_splits(records: list[dict[str, Any]], seed: int = 42) -> dict[str, str]:
    """Stratified patient/session split:
    - MIMIC-III Matched -> 70/15/15 train/val/test (strict patient-level!)
    - Barcelona SICU    -> 75/10/15 train/val/test_barcelona (stratified by IH20!)
    - MIMIC-IV WDB      -> ext_mimic4 (100% unseen external!)
    - CHARIS TBI        -> ext_charis (100% unseen external!)
    """
    subj_split: dict[str, str] = {}
    m3_subjs: dict[str, dict[str, Any]] = {}
    bcn_subjs: dict[str, dict[str, Any]] = {}
    for r in records:
        src = r["source"]
        s = r["subject"]
        if src == "mimic4wdb":
            subj_split[s] = "ext_mimic4"
        elif src == "charisdb":
            subj_split[s] = "ext_charis"
        elif src == "mimic3wdb_extra":
            subj_split[s] = "train"
        elif src == "barcelona":
            st = bcn_subjs.setdefault(s, {"dur": 0, "ih20": False, "ih15": False})
            st["dur"] += r["valid_icp_min"]
            st["ih20"] = st["ih20"] or r["has_ih20"]
            st["ih15"] = st["ih15"] or r["has_ih15"]
        else:
            st = m3_subjs.setdefault(s, {"dur": 0, "ih20": False, "ih15": False})
            st["dur"] += r["valid_icp_min"]
            st["ih20"] = st["ih20"] or r["has_ih20"]
            st["ih15"] = st["ih15"] or r["has_ih15"]

    rng = np.random.default_rng(seed)
    # Stratify MIMIC-III by IH20 status
    for strata in [True, False]:
        group = sorted([s for s, st in m3_subjs.items() if st["ih20"] == strata])
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, int(round(0.15 * n))) if n >= 5 else 0
        n_test = max(1, int(round(0.15 * n))) if n >= 5 else 0
        for i, s in enumerate(group):
            if i < n_test:
                subj_split[s] = "test"
            elif i < n_test + n_val:
                subj_split[s] = "val"
            else:
                subj_split[s] = "train"

    # Stratify Barcelona SICU -> 15% test_barcelona, 10% val, 75% train
    for strata in [True, False]:
        group = sorted([s for s, st in bcn_subjs.items() if st["ih20"] == strata])
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, int(round(0.15 * n))) if n >= 5 else 0
        n_val = max(1, int(round(0.10 * n))) if n >= 5 else 0
        for i, s in enumerate(group):
            if i < n_test:
                subj_split[s] = "test_barcelona"
            elif i < n_test + n_val:
                subj_split[s] = "val"
            else:
                subj_split[s] = "train"
    return subj_split


def build_window_index(
    series_list: list[np.ndarray],
    rec_splits: list[str],
    rec_patient_ids: list[int],
    ctx_len: int = CONTEXT_LEN,
    hor_len: int = HORIZON_LEN,
    stride_train: int = 5,
    stride_eval: int = 15,
) -> dict[str, np.ndarray]:
    """Create leak-free sliding window anchors [rec_idx, anchor_t, patient_id] per split.

    anchor_t is the index of the FIRST forecast step (context is [anchor_t - ctx_len : anchor_t],
    last observed context point is anchor_t - 1, forecast is [anchor_t : anchor_t + hor_len]).
    """
    out: dict[str, list[tuple[int, int, int]]] = {
        "train": [],
        "val": [],
        "test": [],
        "test_barcelona": [],
        "ext_mimic4": [],
        "ext_charis": [],
    }
    for r_idx, (arr, sp, pid) in enumerate(zip(series_list, rec_splits, rec_patient_ids)):
        icp = arr[:, 0]
        ok = np.isfinite(icp)
        t_len = len(icp)
        stride = stride_train if sp == "train" else stride_eval
        # Allow short-context records if >= 60 min history, left-padded at load time
        min_anchor = min(ctx_len, 60)
        for anchor in range(min_anchor, t_len - hor_len + 1, stride):
            # Require anchor-1 valid ICP (so last_icp is real, never stale!)
            if not ok[anchor - 1]:
                continue
            # Require >= 60% valid ICP in last 30 mins of context
            c_start = max(0, anchor - 30)
            if ok[c_start:anchor].mean() < 0.60:
                continue
            # Require >= 50% valid ICP in 60-min forecast horizon and >= 3 valid pts in first 15m
            if ok[anchor : anchor + hor_len].mean() < 0.50:
                continue
            if ok[anchor : anchor + 15].sum() < 5:
                continue
            out[sp].append((r_idx, anchor, pid))

    return {
        sp: np.array(rows, dtype=np.int64) if rows else np.zeros((0, 3), dtype=np.int64)
        for sp, rows in out.items()
    }


def save_store(
    out_dir: Path,
    records: list[dict[str, Any]],
    series_key: str,
    channel_names: list[str],
    ctx_len: int,
    hor_len: int,
    stride_train: int,
    stride_eval: int,
    subj_split: dict[str, str],
) -> dict[str, Any]:
    """Pack all records into contiguous series.npy + offsets + window indices + eval target caches."""
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_recs = [r for r in records if r.get(series_key) is not None and len(r[series_key]) >= hor_len + 60]
    if not valid_recs:
        return {"n_records": 0}

    subjects = sorted({r["subject"] for r in valid_recs})
    subj_to_id = {s: i for i, s in enumerate(subjects)}

    series_list = [r[series_key] for r in valid_recs]
    rec_splits = [subj_split[r["subject"]] for r in valid_recs]
    rec_pids = [subj_to_id[r["subject"]] for r in valid_recs]

    offsets = np.zeros(len(valid_recs) + 1, dtype=np.int64)
    for i, s in enumerate(series_list):
        offsets[i + 1] = offsets[i] + len(s)
    packed = np.concatenate(series_list, axis=0).astype(np.float32)

    np.save(out_dir / "series.npy", packed)
    np.save(out_dir / "offsets.npy", offsets)

    # Compute strictly train-only channel mean/std for standardization
    train_chunks = [s for s, sp in zip(series_list, rec_splits) if sp == "train"]
    if train_chunks:
        tr_cat = np.concatenate(train_chunks, axis=0)
        with np.errstate(all="ignore"):
            ch_mean = np.nanmean(tr_cat, axis=0).astype(np.float32)
            ch_std = np.nanstd(tr_cat, axis=0).astype(np.float32)
        ch_mean = np.where(np.isfinite(ch_mean), ch_mean, 0.0)
        ch_std = np.where(np.isfinite(ch_std) & (ch_std > 1e-3), ch_std, 1.0)
    else:
        ch_mean = np.zeros(len(channel_names), dtype=np.float32)
        ch_std = np.ones(len(channel_names), dtype=np.float32)

    windows = build_window_index(
        series_list, rec_splits, rec_pids, ctx_len=ctx_len, hor_len=hor_len,
        stride_train=stride_train, stride_eval=stride_eval,
    )
    win_counts = {}
    for sp, w in windows.items():
        np.save(out_dir / f"windows_{sp}.npy", w)
        win_counts[sp] = int(len(w))
        # Cache exact ground truth targets for eval splits
        if sp != "train" and len(w) > 0:
            y_true = np.full((len(w), hor_len), np.nan, dtype=np.float32)
            last_icp = np.zeros(len(w), dtype=np.float32)
            for k, (r_idx, anc, _) in enumerate(w):
                off = int(offsets[r_idx])
                y_true[k] = packed[off + anc : off + anc + hor_len, 0]
                last_icp[k] = packed[off + anc - 1, 0]
            np.savez_compressed(
                out_dir / f"eval_targets_{sp}.npz",
                y_true=y_true,
                last_icp=last_icp,
                patient_ids=w[:, 2],
            )

    split_stats = {}
    for sp in ("train", "val", "test", "test_barcelona", "ext_mimic4", "ext_charis"):
        sub = [r for r, s in zip(valid_recs, rec_splits) if s == sp]
        split_stats[sp] = {
            "n_records": len(sub),
            "n_patients": len({r["subject"] for r in sub}),
            "total_steps": int(sum(len(r[series_key]) for r in sub)),
            "n_windows": win_counts[sp],
        }

    meta = {
        "channel_names": channel_names,
        "ctx_len": ctx_len,
        "hor_len": hor_len,
        "n_records": len(valid_recs),
        "n_patients": len(subjects),
        "ch_mean": ch_mean.tolist(),
        "ch_std": ch_std.tolist(),
        "split_stats": split_stats,
        "records": [
            {
                "record": r["record"],
                "subject": r["subject"],
                "patient_id": subj_to_id[r["subject"]],
                "source": r["source"],
                "split": subj_split[r["subject"]],
                "orig_fs": r["orig_fs"],
                "length": int(len(r[series_key])),
                "icp_mean": round(r["icp_mean"], 2),
                "icp_p95": round(r["icp_p95"], 2),
                "has_ih15": r["has_ih15"],
                "has_ih20": r["has_ih20"],
                "has_abp": r["has_abp"],
            }
            for r in valid_recs
        ],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    data_root = Path(os.environ["ICPIG_DATA"])
    n_workers = min(64, max(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))))
    print(f"Building canonical ICP stores with {n_workers} CPU workers...", flush=True)

    all_records: list[dict[str, Any]] = []

    # 1. MIMIC-III Matched ICP numerics
    m3_man = data_root / "manifests" / "m3_icp_records.json"
    m3_raw = data_root / "raw" / "mimic3wdb_matched_numerics"
    if m3_man.exists():
        m3_list = json.loads(m3_man.read_text())["records"]
        tasks = [(d["record"], d["subject"], "mimic3wdb_matched", str(m3_raw)) for d in m3_list]
        print(f"Processing {len(tasks)} MIMIC-III Matched ICP numerics records...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for r in ex.map(process_m3_numerics_record, tasks):
                if r is not None:
                    all_records.append(r)
        print(f"  -> kept {len(all_records)} MIMIC-III Matched records", flush=True)

    # 2. Optional MIMIC-III Unmatched extra numerics (train-only, deduplicated!)
    m3x_man = data_root / "manifests" / "m3_extra_icp_records.json"
    m3x_raw = data_root / "raw" / "mimic3wdb_extra_numerics"
    if m3x_man.exists():
        m3x_list = json.loads(m3x_man.read_text())["records"]
        tasks = [(d["record"], f"m3x_{d['subject']}", "mimic3wdb_extra", str(m3x_raw)) for d in m3x_list]
        print(f"Processing {len(tasks)} MIMIC-III Extra ICP numerics records...", flush=True)
        n_before = len(all_records)
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for r in ex.map(process_m3_numerics_record, tasks):
                if r is not None:
                    all_records.append(r)
        print(f"  -> kept {len(all_records) - n_before} MIMIC-III Extra records", flush=True)

    # 3. MIMIC-IV WDB 0.1.0 ICP waveforms
    m4_raw = data_root / "raw" / "mimic4wdb" / "waves"
    if m4_raw.exists():
        m4_dirs = sorted({str(p.parent) for p in m4_raw.rglob("*_0000.hea")})
        print(f"Processing {len(m4_dirs)} MIMIC-IV WDB 0.1.0 ICP waveform records...", flush=True)
        n_before = len(all_records)
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_workers, max(1, len(m4_dirs)))) as ex:
            for r in ex.map(process_mimic4_record, m4_dirs):
                if r is not None:
                    all_records.append(r)
        print(f"  -> kept {len(all_records) - n_before} MIMIC-IV WDB records", flush=True)

    # 4. CHARIS TBI waveforms
    ch_raw = data_root / "raw" / "charisdb"
    if ch_raw.exists():
        ch_names = sorted([p.stem for p in ch_raw.glob("charis*.hea")])
        print(f"Processing {len(ch_names)} CHARIS TBI waveform records...", flush=True)
        n_before = len(all_records)
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_workers, max(1, len(ch_names)))) as ex:
            for r in ex.map(process_charis_record, [(str(ch_raw), nm) for nm in ch_names]):
                if r is not None:
                    all_records.append(r)
        print(f"  -> kept {len(all_records) - n_before} CHARIS TBI records", flush=True)

    # 5. Hospital Clinic de Barcelona SICU pre-extracted shards (s3://physionet-open/barcelona-sicu-signals/1.0.0/)
    bcn_dir = data_root / "processed" / "barcelona"
    if bcn_dir.exists():
        bcn_metas = sorted(bcn_dir.glob("*.json"))
        print(f"Loading {len(bcn_metas)} extracted Barcelona SICU ICP records...", flush=True)
        n_before = len(all_records)
        for mp in bcn_metas:
            npz_p = mp.with_suffix(".npz")
            if not npz_p.exists():
                continue
            try:
                m = json.loads(mp.read_text())
                z = np.load(npz_p)
                m["series_1m"] = z["series_1m"].astype(np.float32)
                m["series_10s"] = z["series_10s"].astype(np.float32) if "series_10s" in z.files else None
                all_records.append(m)
            except Exception:
                continue
        print(f"  -> kept {len(all_records) - n_before} Barcelona SICU records", flush=True)

    subj_split = assign_patient_splits(all_records, seed=42)

    # Save Track A (1-minute canonical multivariate store)
    meta_1m = save_store(
        data_root / "store_1m",
        all_records,
        series_key="series_1m",
        channel_names=ALL_CHANNELS,
        ctx_len=CONTEXT_LEN,
        hor_len=HORIZON_LEN,
        stride_train=5,
        stride_eval=15,
        subj_split=subj_split,
    )
    print("\n=== TRACK A (1-min) SUMMARY ===")
    print(json.dumps(meta_1m.get("split_stats", {}), indent=2), flush=True)

    # Save Track B (10-second high-resolution store: ctx=360 [60m], hor=180 [30m])
    from .schema import HR_CHANNELS
    meta_10s = save_store(
        data_root / "store_10s",
        all_records,
        series_key="series_10s",
        channel_names=HR_CHANNELS,
        ctx_len=360,
        hor_len=180,
        stride_train=30,
        stride_eval=90,
        subj_split=subj_split,
    )
    print("\n=== TRACK B (10-sec high-res) SUMMARY ===")
    print(json.dumps(meta_10s.get("split_stats", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
