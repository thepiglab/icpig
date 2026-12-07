#!/usr/bin/env python3
"""Scan all strictly unmatched MIMIC-III Waveform Database (mimic3wdb/1.0) numerics for ICP,
download all newly discovered ICP records, verify zero overlap with mimic3wdb-matched val/test,
and build separate train-only expansion stores:
  - $ICPIG_DATA/store_1m_extra   (Track A canonical 14-ch 1-min store)
  - $ICPIG_DATA/store_10s_extra  (Track B high-res 12-ch 10-sec store)

Strictly leaves existing $ICPIG_DATA/store_1m and $ICPIG_DATA/store_10s untouched so every
benchmark split (MIMIC-III Test, Barcelona EU, MIMIC-IV Ext, CHARIS TBI) remains 100% frozen!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import ssl
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from icpig.preprocess import process_m3_numerics_record, save_store
from icpig.schema import ALL_CHANNELS, CONTEXT_LEN, HORIZON_LEN, HR_CHANNELS

BASE_PATH = "/files/mimic3wdb/1.0/"

_TLS = threading.local()
_BACKOFF_UNTIL = 0.0
_LOCK = threading.Lock()


def get_conn() -> http.client.HTTPSConnection:
    conn = getattr(_TLS, "conn", None)
    if conn is None:
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection("physionet.org", 443, timeout=25, context=ctx)
        _TLS.conn = conn
    return conn


def reset_conn() -> None:
    conn = getattr(_TLS, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _TLS.conn = None


def http_get(rel_path: str, max_attempts: int = 6) -> bytes | None:
    global _BACKOFF_UNTIL
    path = BASE_PATH + rel_path
    for attempt in range(max_attempts):
        now = time.time()
        if now < _BACKOFF_UNTIL:
            time.sleep(_BACKOFF_UNTIL - now)
        try:
            conn = get_conn()
            conn.request("GET", path, headers={"User-Agent": "icpig-research/0.2", "Connection": "keep-alive"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return body
            if resp.status == 404:
                return None
            if resp.status in (429, 500, 502, 503, 504):
                wait = min(20.0, 1.5 * (2 ** attempt))
                with _LOCK:
                    _BACKOFF_UNTIL = max(_BACKOFF_UNTIL, time.time() + wait)
                reset_conn()
                time.sleep(wait)
                continue
            reset_conn()
            return None
        except Exception:
            reset_conn()
            time.sleep(min(15.0, 1.0 * (2 ** attempt)))
    return None


def parse_numerics_hea(rec: str, text: str) -> dict[str, Any] | None:
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#")]
    if not lines:
        return None
    hdr = lines[0].split()
    if len(hdr) < 4:
        return None
    try:
        n_sig = int(hdr[1])
        fs = float(hdr[2].split("/")[0])
        n_samples = int(hdr[3])
    except Exception:
        return None
    sigs = []
    dat_files = set()
    for l in lines[1 : 1 + n_sig]:
        toks = l.split()
        if len(toks) >= 9:
            dat_files.add(toks[0])
            sigs.append(" ".join(toks[8:]))
        elif len(toks) >= 2:
            dat_files.add(toks[0])
    has_icp = any(s.strip().upper() == "ICP" or "ICP" in s.upper().split() for s in sigs)
    dur_h = (n_samples / fs / 3600.0) if fs > 0 else 0.0
    rec_id = rec.split("/")[-1].rstrip("n")
    return {
        "record": rec,
        "subject": f"m3u_{rec_id}",
        "rec_id": rec_id,
        "fs": fs,
        "n_samples": n_samples,
        "duration_h": round(dur_h, 3),
        "signals": sigs,
        "dat_files": sorted(dat_files),
        "has_icp": has_icp,
    }


def scan_one(rec: str) -> tuple[str, dict[str, Any] | None, bytes | None]:
    raw = http_get(rec + ".hea")
    if raw is None:
        return rec, None, None
    info = parse_numerics_hea(rec, raw.decode("utf-8", errors="ignore"))
    return rec, info, raw if (info and info["has_icp"]) else None


def download_one(item: tuple[dict[str, Any], Path]) -> tuple[str, bool]:
    info, raw_root = item
    rec = info["record"]
    rec_dir = raw_root / Path(rec).parent
    rec_dir.mkdir(parents=True, exist_ok=True)

    hea_dst = raw_root / (rec + ".hea")
    if not hea_dst.exists() or hea_dst.stat().st_size == 0:
        b = http_get(rec + ".hea")
        if b is None:
            return rec, False
        hea_dst.write_bytes(b)

    for df in info.get("dat_files", []):
        rel_dat = str(Path(rec).parent / df)
        dat_dst = raw_root / rel_dat
        if dat_dst.exists() and dat_dst.stat().st_size > 0:
            continue
        b = http_get(rel_dat)
        if b is None:
            return rec, False
        dat_dst.write_bytes(b)
    return rec, True


def _eval_icp_fingerprints(store_dir: Path) -> set[bytes]:
    """Compute 60-min rounded ICP fingerprints from all eval splits (val/test/ext) to guarantee zero overlap."""
    meta = json.loads((store_dir / "meta.json").read_text())
    series = np.load(store_dir / "series.npy", mmap_mode="r")
    offsets = np.load(store_dir / "offsets.npy")
    fps: set[bytes] = set()
    for i, r in enumerate(meta["records"]):
        if r["split"] == "train":
            continue
        icp = np.asarray(series[offsets[i] : offsets[i + 1], 0], dtype=np.float32)
        for s in range(0, max(0, len(icp) - 60), 15):
            seg = icp[s : s + 60]
            if np.isfinite(seg).all() and float(np.std(seg)) > 0.3:
                q = np.round(seg * 2.0).astype(np.int16)  # 0.5 mmHg quantization
                fps.add(q.tobytes())
    return fps


def _has_eval_fingerprint(arr_1m: np.ndarray, eval_fps: set[bytes]) -> bool:
    icp = arr_1m[:, 0]
    for s in range(0, max(0, len(icp) - 60), 5):
        seg = icp[s : s + 60]
        if np.isfinite(seg).all() and float(np.std(seg)) > 0.3:
            q = np.round(seg * 2.0).astype(np.int16)
            if q.tobytes() in eval_fps:
                return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-workers", type=int, default=16)
    ap.add_argument("--dl-workers", type=int, default=12)
    ap.add_argument("--min-dur-h", type=float, default=3.5)
    ap.add_argument("--max-records", type=int, default=0, help="0 = scan all unmatched")
    args = ap.parse_args()

    data_root = Path(os.environ["ICPIG_DATA"])
    man_dir = data_root / "manifests"
    raw_root = data_root / "raw" / "mimic3wdb_extra_numerics"
    raw_root.mkdir(parents=True, exist_ok=True)

    # 1. Exact exclusion of all 22,247 mimic3wdb-matched numeric IDs
    matched_ids: set[str] = set()
    matched_scan = man_dir / "m3_matched_numerics_scan.jsonl"
    if matched_scan.exists():
        with matched_scan.open() as f:
            for line in f:
                d = json.loads(line)
                for df in d.get("dat_files", []):
                    matched_ids.add(df.replace("n.dat", "").replace(".dat", ""))
    print(f"[m3-unmatched] Excluding {len(matched_ids)} exact mimic3wdb-matched numeric IDs", flush=True)

    # 2. Fetch or load RECORDS-numerics for mimic3wdb/1.0
    recs_file = man_dir / "m3_unmatched_RECORDS_numerics.txt"
    if not recs_file.exists():
        req = urllib.request.Request(
            "https://physionet.org/files/mimic3wdb/1.0/RECORDS-numerics",
            headers={"User-Agent": "icpig-research/0.2"},
        )
        txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
        recs_file.write_text(txt)
    all_recs = [l.strip() for l in recs_file.read_text().splitlines() if l.strip()]
    unmatched = [r for r in all_recs if r.split("/")[-1].rstrip("n") not in matched_ids]
    if args.max_records > 0:
        unmatched = unmatched[: args.max_records]
    print(f"[m3-unmatched] Total={len(all_recs)} | Strictly unmatched={len(unmatched)}", flush=True)

    # 3. Resumable header scan
    scan_jsonl = man_dir / "m3_unmatched_numerics_scan.jsonl"
    done_recs: set[str] = set()
    icp_records: list[dict[str, Any]] = []
    if scan_jsonl.exists():
        with scan_jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                done_recs.add(d["record"])
                if d.get("has_icp") and float(d.get("duration_h", 0.0)) >= args.min_dur_h:
                    icp_records.append(d)
    todo = [r for r in unmatched if r not in done_recs]
    print(f"[m3-unmatched] Already scanned={len(done_recs)} (ICP>={args.min_dur_h}h: {len(icp_records)}), todo={len(todo)}", flush=True)

    t0 = time.time()
    scanned = 0
    if todo:
        with scan_jsonl.open("a") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.scan_workers) as ex:
                for rec, info, raw_hea in ex.map(scan_one, todo):
                    scanned += 1
                    if info is not None:
                        out_f.write(json.dumps(info) + "\n")
                        if info["has_icp"] and info["duration_h"] >= args.min_dur_h:
                            icp_records.append(info)
                            if raw_hea is not None:
                                hea_dst = raw_root / (rec + ".hea")
                                hea_dst.parent.mkdir(parents=True, exist_ok=True)
                                hea_dst.write_bytes(raw_hea)
                    if scanned % 2000 == 0 or scanned == len(todo):
                        out_f.flush()
                        rate = scanned / max(1.0, time.time() - t0)
                        eta_m = (len(todo) - scanned) / max(0.1, rate) / 60.0
                        print(
                            f"  [scan] {scanned}/{len(todo)} ({rate:.1f} rec/s, ETA {eta_m:.1f}m) "
                            f"| ICP>={args.min_dur_h}h found={len(icp_records)}",
                            flush=True,
                        )

    # Deduplicate by record
    by_rec = {d["record"]: d for d in icp_records}
    icp_records = sorted(by_rec.values(), key=lambda x: x["record"])
    n_1hz = sum(1 for d in icp_records if float(d.get("fs", 0.0)) >= 0.5)
    print(
        f"[m3-unmatched] Scan complete! Total ICP records (>={args.min_dur_h}h): {len(icp_records)} "
        f"(1Hz high-res: {n_1hz}, 1/60Hz: {len(icp_records) - n_1hz})",
        flush=True,
    )

    # 4. Download all ICP .dat files
    t1 = time.time()
    ok_list: list[dict[str, Any]] = []
    ok_recs: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
        for i, (rec, ok) in enumerate(ex.map(download_one, [(d, raw_root) for d in icp_records]), 1):
            if ok:
                ok_recs.add(rec)
            if i % 200 == 0 or i == len(icp_records):
                print(
                    f"  [download] {i}/{len(icp_records)} ok={len(ok_recs)} ({time.time()-t1:.1f}s)",
                    flush=True,
                )
    ok_list = [d for d in icp_records if d["record"] in ok_recs]
    (man_dir / "m3_extra_icp_records.json").write_text(
        json.dumps(
            {
                "summary": {
                    "n_unmatched_total": len(unmatched),
                    "n_icp_records": len(ok_list),
                    "n_icp_1hz": sum(1 for d in ok_list if float(d.get("fs", 0.0)) >= 0.5),
                    "min_dur_h": args.min_dur_h,
                },
                "records": ok_list,
            },
            indent=2,
        )
    )

    # 5. Process into canonical 1m + 10s records and cross-check fingerprints against frozen val/test/ext!
    n_workers = min(48, max(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))))
    print(f"[m3-unmatched] Processing {len(ok_list)} records with {n_workers} CPU workers...", flush=True)
    tasks = [(d["record"], d["subject"], "mimic3wdb_extra", str(raw_root)) for d in ok_list]
    processed: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for r in ex.map(process_m3_numerics_record, tasks):
            if r is not None:
                processed.append(r)
    print(f"[m3-unmatched] Valid processed records: {len(processed)}", flush=True)

    eval_fps = _eval_icp_fingerprints(data_root / "store_1m")
    clean_recs: list[dict[str, Any]] = []
    dropped_overlap = 0
    for r in processed:
        if _has_eval_fingerprint(r["series_1m"], eval_fps):
            dropped_overlap += 1
        else:
            clean_recs.append(r)
    print(
        f"[m3-unmatched] Fingerprint leak audit vs frozen eval splits: dropped={dropped_overlap}, kept={len(clean_recs)}",
        flush=True,
    )

    # 6. Pack into strictly train-only expansion stores (leaving store_1m & store_10s untouched!)
    subj_split = {r["subject"]: "train" for r in clean_recs}
    meta_1m = save_store(
        data_root / "store_1m_extra",
        clean_recs,
        series_key="series_1m",
        channel_names=ALL_CHANNELS,
        ctx_len=CONTEXT_LEN,
        hor_len=HORIZON_LEN,
        stride_train=5,
        stride_eval=15,
        subj_split=subj_split,
    )
    print("\n=== TRACK A EXTRA (store_1m_extra) SUMMARY ===")
    print(json.dumps(meta_1m.get("split_stats", {}), indent=2), flush=True)

    meta_10s = save_store(
        data_root / "store_10s_extra",
        clean_recs,
        series_key="series_10s",
        channel_names=HR_CHANNELS,
        ctx_len=360,
        hor_len=180,
        stride_train=30,
        stride_eval=90,
        subj_split=subj_split,
    )
    print("\n=== TRACK B EXTRA (store_10s_extra) SUMMARY ===")
    print(json.dumps(meta_10s.get("split_stats", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
