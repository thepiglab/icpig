#!/usr/bin/env python3
"""Polite, fast, smallest-first streaming downloader for MIMIC-III Matched ICP numerics.

- Sorts SMALLEST-FIRST so all 289 1/min records (136 MB) + hundreds of 1Hz records finish in ~2-3 min!
- Uses archive.physionet.org (primary) with physionet.org fallback, capped at 6 polite connections.
- Supports --max-mb to stop Phase 1 quickly (e.g. <=15 MB/file = ~550/629 records, ~260/278 patients!)
  so preprocessing & 20-GPU training can launch immediately while Phase 2 grabs the remaining giant files.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

HOSTS = [
    "https://physionet.org/files/mimic3wdb-matched/1.0/",
    "https://archive.physionet.org/physiobank/database/mimic3wdb/matched/",
]
_BACKOFF_UNTIL = 0.0
_LOCK = threading.Lock()
_TLS = threading.local()


def get_session() -> requests.Session:
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "icpig-research/0.1"})
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        s.mount("https://", adapter)
        _TLS.sess = s
    return s


def download_one(args: tuple[str, Path, int, int]) -> tuple[str, int, str]:
    global _BACKOFF_UNTIL
    rel, dst, est_bytes, host_idx = args
    if dst.exists() and dst.stat().st_size > 0:
        return rel, dst.stat().st_size, "cached"

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err = ""
    for attempt in range(6):
        now = time.time()
        if now < _BACKOFF_UNTIL:
            time.sleep(_BACKOFF_UNTIL - now)
        base = HOSTS[(host_idx + attempt) % len(HOSTS)]
        url = base + rel
        try:
            sess = get_session()
            with sess.get(url, stream=True, timeout=(25, 120)) as r:
                if r.status_code == 404:
                    return rel, 0, "404"
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = min(30.0, 2.0 * (2 ** attempt))
                    with _LOCK:
                        _BACKOFF_UNTIL = max(_BACKOFF_UNTIL, time.time() + wait)
                    time.sleep(wait)
                    last_err = f"HTTP {r.status_code}"
                    continue
                r.raise_for_status()
                n = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            n += len(chunk)
            os.replace(tmp, dst)
            return rel, n, "ok"
        except Exception as e:
            last_err = str(e)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(min(20.0, 1.5 * (2 ** attempt)))
    return rel, 0, f"ERR:{last_err}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-mb", type=float, default=1e9, help="Skip .dat files estimated larger than max-mb")
    args = ap.parse_args()

    data_root = Path(os.environ["ICPIG_DATA"])
    man = json.loads((data_root / "manifests" / "m3_icp_records.json").read_text())
    out_root = data_root / "raw" / "mimic3wdb_matched_numerics"

    # Clean up any stale .part files from cancelled runs
    for p in out_root.rglob("*.part"):
        p.unlink(missing_ok=True)

    tasks: list[tuple[str, Path, int, int]] = []
    seen: set[str] = set()
    max_bytes = int(args.max_mb * 1e6)
    n_skipped_big = 0
    for idx, r in enumerate(man["records"]):
        rec = r["record"]
        rec_dir = "/".join(rec.split("/")[:-1])
        est = r["n_samples"] * max(1, len(r["signals"])) * 2
        if est > max_bytes:
            n_skipped_big += 1
            continue
        hea_rel = rec + ".hea"
        if hea_rel not in seen:
            seen.add(hea_rel)
            tasks.append((hea_rel, out_root / hea_rel, 1024, 0))
        for df in r["dat_files"]:
            if df == "~":
                continue
            rel = f"{rec_dir}/{df}"
            if rel not in seen:
                seen.add(rel)
                # Primary physionet.org (282 KB/s/conn), 1/6 on archive.physionet.org
                tasks.append((rel, out_root / rel, est, 0 if (idx % 6 != 0) else 1))

    # SMALLEST-FIRST so hundreds of patients finish rapidly!
    tasks.sort(key=lambda x: x[2])
    est_tot = sum(x[2] for x in tasks) / 1e6
    print(
        f"Downloading {len(tasks)} files (est {est_tot:.1f} MB, skipped_big={n_skipped_big}) "
        f"with {args.workers} polite workers (smallest-first)...",
        flush=True,
    )

    t0 = time.time()
    ok = cached = errs = total_bytes = done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_one, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            rel, n, status = fut.result()
            done_cnt += 1
            total_bytes += n
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                errs += 1
                print(f"  WARN {rel}: {status}", flush=True)
            if done_cnt % 50 == 0 or done_cnt == len(tasks):
                dt = time.time() - t0
                mb = total_bytes / 1e6
                print(
                    f"  [{done_cnt}/{len(tasks)}] ok={ok} cached={cached} errs={errs} "
                    f"MB={mb:.1f} rate={mb/max(dt,1):.2f} MB/s elapsed={dt:.1f}s",
                    flush=True,
                )

    print(f"ALL DONE: ok={ok} cached={cached} errs={errs} total_MB={total_bytes/1e6:.1f}", flush=True)


if __name__ == "__main__":
    main()
