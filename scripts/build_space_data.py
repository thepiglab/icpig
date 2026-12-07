"""Build space/data/samples.json for the Hugging Face Space demo.

Only openly redistributable records are used:
  - Hospital Clinic de Barcelona SICU (PhysioNet, CC BY 4.0)
  - CHARIS severe TBI (PhysioNet, ODC-By 1.0)

Input is the npz/json pair exported from store_1m (records keyed r<idx>).
Usage: python scripts/build_space_data.py <space_store_1m.npz> <space_store_1m.json> space/data/samples.json
"""
import json
import sys

import numpy as np

# Channels shipped to the browser (store_1m order). CVP is absent in both datasets and is fed as missing.
KEEP = ["ICP", "ABPMean", "ABPSys", "ABPDias", "HR", "RESP", "SpO2", "CPP", "PRx10", "ICP_std10"]
DECIMALS = {"PRx10": 2, "ICP_std10": 2}


# (store index, title, [lo, hi) slice or None)
PICKS = [
    (261, "Onset of hypertension", None),
    (252, "Plateau waves", None),
    (262, "Repeated crises", (1500, 4380)),
    (256, "Transient spikes", None),
    (369, "Full hemodynamics", None),
    (350, "Late decompensation", None),
    (406, "Stable", None),
]
DATASETS = {
    "charisdb": {"key": "charis", "name": "CHARIS", "note": "Severe TBI"},
    "barcelona": {"key": "barcelona", "name": "Barcelona SICU", "note": "Surgical ICU"},
}


def main(npz_path: str, meta_path: str, out_path: str) -> None:
    z = np.load(npz_path)
    meta = json.load(open(meta_path))
    names = meta["channels"]
    recs = {r["idx"]: r for r in meta["records"]}
    out = []
    for idx, title, sl in PICKS:
        a = z[f"r{idx}"]
        if sl:
            a = a[sl[0]:sl[1]]
        r = recs[idx]
        ds = DATASETS[r["source"]]
        ch = {}
        for n in KEEP:
            col = a[:, names.index(n)].astype(np.float64)
            d = DECIMALS.get(n, 1)
            ch[n] = [None if not np.isfinite(v) else round(float(v), d) for v in col]
        out.append({
            "id": r["record"].split("/")[-1], "title": title, "dataset": ds["key"], "datasetName": ds["name"],
            "note": ds["note"], "n": int(len(a)), "ch": ch,
        })
        print(out[-1]["id"], title, len(a))
    json.dump({"dt": 60, "samples": out}, open(out_path, "w"), separators=(",", ":"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
