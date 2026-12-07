#!/usr/bin/env python3
"""Politely download all MIMIC-IV WDB 0.1.0 ICP records (7 patients) and inspect durations."""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files/mimic4wdb/0.1.0/"
ICP_PREFIXES = [
    "waves/p156/p15649186/87702634/",
    "waves/p164/p16450343/87509018/",
    "waves/p174/p17488284/84486962/",
    "waves/p183/p18324626/86874920/",
    "waves/p184/p18423403/84261835/",
    "waves/p187/p18700695/81937383/",
    "waves/p193/p19313794/88537698/",
]


def fetch_file(args: tuple[str, Path]) -> tuple[str, int, str]:
    rel, out_root = args
    dst = out_root / rel
    if dst.exists() and dst.stat().st_size > 0:
        return rel, dst.stat().st_size, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    url = BASE + rel
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "icpig-research/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                n = 0
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
                    n += len(chunk)
            os.replace(tmp, dst)
            return rel, n, "ok"
        except Exception as e:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            wait = min(30, 2 ** attempt)
            time.sleep(wait)
            last_err = str(e)
    return rel, 0, f"ERR:{last_err}"


def main() -> None:
    data_root = Path(os.environ["ICPIG_DATA"]) / "raw" / "mimic4wdb"
    data_root.mkdir(parents=True, exist_ok=True)

    sha_path = data_root / "SHA256SUMS.txt"
    if not sha_path.exists():
        urllib.request.urlretrieve(BASE + "SHA256SUMS.txt", sha_path)

    files: list[str] = []
    for line in sha_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        rel = parts[1]
        if any(rel.startswith(p) for p in ICP_PREFIXES):
            files.append(rel)

    print(f"MIMIC-IV WDB 0.1.0 ICP files to download: {len(files)}", flush=True)
    ok = cached = errs = total_bytes = 0
    t0 = time.time()
    # Keep concurrency polite (4 workers) for physionet.org
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i, (rel, n, status) in enumerate(ex.map(fetch_file, [(f, data_root) for f in files]), 1):
            total_bytes += n
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                errs += 1
                print(f"  FAIL {rel}: {status}", flush=True)
            if i % 50 == 0 or i == len(files):
                dt = time.time() - t0
                print(
                    f"  [{i}/{len(files)}] ok={ok} cached={cached} errs={errs} "
                    f"MB={total_bytes/1e6:.1f} elapsed={dt:.1f}s",
                    flush=True,
                )

    manifest = {
        "prefixes": ICP_PREFIXES,
        "n_files": len(files),
        "ok": ok,
        "cached": cached,
        "errs": errs,
        "total_bytes": total_bytes,
    }
    man_dir = Path(os.environ["ICPIG_DATA"]) / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / "mimic4wdb_icp.json").write_text(json.dumps(manifest, indent=2))
    print("DONE:", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
