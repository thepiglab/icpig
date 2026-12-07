#!/usr/bin/env python3
"""Politely scan all 22,247 MIMIC-III Matched numerics headers for ICP and download all ICP numerics.

Uses persistent HTTP keep-alive connections (bounded concurrency=8) with exponential backoff on
429/5xx so PhysioNet stays happy, and saves incremental progress for resumability.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files/mimic3wdb-matched/1.0/"

# Use stdlib http.client persistent connections per thread so this runs even before venv finishes!
import http.client
import ssl

_TLS = threading.local()
_BACKOFF_UNTIL = 0.0
_LOCK = threading.Lock()


def get_conn() -> http.client.HTTPSConnection:
    conn = getattr(_TLS, "conn", None)
    if conn is None:
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection("physionet.org", 443, timeout=20, context=ctx)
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
    path = "/files/mimic3wdb-matched/1.0/" + rel_path
    for attempt in range(max_attempts):
        now = time.time()
        if now < _BACKOFF_UNTIL:
            time.sleep(_BACKOFF_UNTIL - now)
        try:
            conn = get_conn()
            conn.request("GET", path, headers={"User-Agent": "icpig-research/0.1", "Connection": "keep-alive"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return body
            if resp.status == 404:
                return None
            if resp.status in (429, 500, 502, 503, 504):
                with _LOCK:
                    _BACKOFF_UNTIL = max(_BACKOFF_UNTIL, time.time() + min(20.0, 1.5 * (2 ** attempt)))
                reset_conn()
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
            reset_conn()
            return None
        except Exception:
            reset_conn()
            time.sleep(min(15.0, 1.0 * (2 ** attempt)))
    return None


def parse_numerics_hea(rec: str, text: str) -> dict | None:
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#")]
    if not lines:
        return None
    hdr = lines[0].split()
    if len(hdr) < 4:
        return None
    try:
        n_sig = int(hdr[1])
        fs_raw = hdr[2].split("/")[0]
        fs = float(fs_raw)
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
    subject = rec.split("/")[1] if "/" in rec else rec
    dur_h = (n_samples / fs / 3600.0) if fs > 0 else 0.0
    return {
        "record": rec,
        "subject": subject,
        "fs": fs,
        "n_samples": n_samples,
        "duration_h": round(dur_h, 3),
        "signals": sigs,
        "dat_files": sorted(dat_files),
        "has_icp": has_icp,
    }


def scan_one(rec: str) -> tuple[str, dict | None, bytes | None]:
    raw = http_get(rec + ".hea")
    if raw is None:
        return rec, None, None
    info = parse_numerics_hea(rec, raw.decode("utf-8", errors="ignore"))
    return rec, info, raw if (info and info["has_icp"]) else None


def download_icp_record(args: tuple[dict, Path]) -> tuple[str, int, str]:
    info, out_root = args
    rec = info["record"]
    rec_dir = "/".join(rec.split("/")[:-1])
    total = 0
    # Ensure .hea is written
    hea_dst = out_root / (rec + ".hea")
    if not hea_dst.exists():
        raw = http_get(rec + ".hea")
        if raw is None:
            return rec, 0, "missing_hea"
        hea_dst.parent.mkdir(parents=True, exist_ok=True)
        hea_dst.write_bytes(raw)
        total += len(raw)
    # Download every referenced .dat file
    for df in info["dat_files"]:
        if df == "~":
            continue
        rel = f"{rec_dir}/{df}"
        dst = out_root / rel
        if dst.exists() and dst.stat().st_size > 0:
            total += dst.stat().st_size
            continue
        raw = http_get(rel)
        if raw is None:
            return rec, total, f"missing_dat:{df}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, dst)
        total += len(raw)
    return rec, total, "ok"


def main() -> None:
    data_root = Path(os.environ["ICPIG_DATA"])
    man_dir = data_root / "manifests"
    out_root = data_root / "raw" / "mimic3wdb_matched_numerics"
    man_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    rec_list_path = man_dir / "m3_matched_RECORDS_numerics.txt"
    if not rec_list_path.exists():
        urllib.request.urlretrieve(BASE + "RECORDS-numerics", rec_list_path)
    records = [l.strip() for l in rec_list_path.read_text().splitlines() if l.strip()]
    print(f"Total MIMIC-III Matched numerics records: {len(records)}", flush=True)

    scan_cache = man_dir / "m3_matched_numerics_scan.jsonl"
    done: dict[str, dict] = {}
    if scan_cache.exists():
        for line in scan_cache.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            done[d["record"]] = d
    print(f"Already scanned: {len(done)}", flush=True)

    todo = [r for r in records if r not in done]
    t0 = time.time()
    n_icp = sum(1 for d in done.values() if d.get("has_icp"))

    if todo:
        with open(scan_cache, "a") as fout:
            # 8 polite persistent keep-alive connections
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for i, (rec, info, hea_bytes) in enumerate(ex.map(scan_one, todo), 1):
                    if info is None:
                        info = {"record": rec, "has_icp": False, "error": True}
                    done[rec] = info
                    fout.write(json.dumps(info) + "\n")
                    if info.get("has_icp"):
                        n_icp += 1
                        if hea_bytes is not None:
                            dst = out_root / (rec + ".hea")
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(hea_bytes)
                    if i % 1000 == 0 or i == len(todo):
                        fout.flush()
                        dt = time.time() - t0
                        rate = i / max(dt, 1e-3)
                        eta = (len(todo) - i) / max(rate, 1e-3)
                        print(
                            f"  scan [{len(done)}/{len(records)}] icp_found={n_icp} "
                            f"rate={rate:.1f}/s eta={eta:.0f}s",
                            flush=True,
                        )

    icp_records = [d for d in done.values() if d.get("has_icp")]
    subjects = sorted({d["subject"] for d in icp_records})
    hz1 = [d for d in icp_records if d.get("fs", 0) >= 0.5]
    min1 = [d for d in icp_records if 0 < d.get("fs", 0) < 0.5]
    total_h = sum(d.get("duration_h", 0.0) for d in icp_records)
    summary = {
        "n_scanned": len(done),
        "n_icp_records": len(icp_records),
        "n_icp_subjects": len(subjects),
        "n_1hz_records": len(hz1),
        "n_1hz_subjects": len({d["subject"] for d in hz1}),
        "n_1min_records": len(min1),
        "n_1min_subjects": len({d["subject"] for d in min1}),
        "total_duration_hours": round(total_h, 1),
    }
    print("ICP SCAN SUMMARY:", json.dumps(summary, indent=2), flush=True)
    (man_dir / "m3_icp_records.json").write_text(json.dumps({"summary": summary, "records": icp_records}, indent=2))

    # Download ALL matching ICP numerics .dat files (tiny files, 6 polite connections)
    print(f"Downloading {len(icp_records)} ICP numerics records...", flush=True)
    t1 = time.time()
    ok = errs = total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for i, (rec, nbytes, status) in enumerate(
            ex.map(download_icp_record, [(d, out_root) for d in icp_records]), 1
        ):
            total_bytes += nbytes
            if status == "ok":
                ok += 1
            else:
                errs += 1
                print(f"  WARN {rec}: {status}", flush=True)
            if i % 100 == 0 or i == len(icp_records):
                print(
                    f"  dl [{i}/{len(icp_records)}] ok={ok} errs={errs} "
                    f"MB={total_bytes/1e6:.1f} elapsed={time.time()-t1:.1f}s",
                    flush=True,
                )

    print(f"ALL DONE: ok={ok} errs={errs} MB={total_bytes/1e6:.1f}", flush=True)


if __name__ == "__main__":
    main()
