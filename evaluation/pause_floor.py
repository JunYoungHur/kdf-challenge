"""How quiet are the quietest moments of a file?  Descriptive measure for docs/EVAL_PLAN_REVERB.md.

For every released file: level of each 20 ms frame in dB relative to the level of the whole file, then the
10th percentile of these frame levels ("pause floor").  A dry, clean recording or a clean synthetic voice has a
low floor (pauses are close to silence); reverberation and noise raise it.  Reported per cell as the median
over files.  No detector is involved.

Cells: the eval c0 cells of Zeroth real and the five generators, FLEURS real, X1 by room, X2, and the same
utterances with the renderings of data/add_reverb.py.

  python evaluation/pause_floor.py --data_dir kdf_data --limit 20      # code check, writes *_smoke.json
  python evaluation/pause_floor.py --data_dir kdf_data
"""
import argparse
import json
import os
import sys

import numpy as np
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import load_wav, read_csv  # noqa: E402

FRAME = 320


def floor_db(y, q=10):
    k = len(y) // FRAME
    e = np.sqrt((y[: k * FRAME].reshape(k, FRAME).astype(np.float64) ** 2).mean(1) + 1e-12)
    return float(np.percentile(20 * np.log10(e / np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12)), q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--limit", type=int, default=0, help="code check: N files per cell")
    ap.add_argument("--out", default="results/reverb_floor.json")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    rows = []
    for f in ["protocol.csv", "protocol_fleurs.csv", "protocol_ext.csv"]:
        rows += [r for r in read_csv(os.path.join(D, f)) if r["split"] == "eval" and r["rendering"] == "c0"]
    rows += read_csv(os.path.join(D, "protocol_reverb.csv"))
    cells = {}
    for r in rows:
        g = r["system"] if r["system"] != "human_slr97" else f"human_slr97/{r['cond']}"
        cells.setdefault((g, r["rendering"]), []).append(r)
    res = {}
    for (g, rd), rs in tqdm(sorted(cells.items()), desc="pause floor", mininterval=10):
        rs = sorted(rs, key=lambda r: r["source_utt"])
        if a.limit:
            rs = rs[:: max(1, len(rs) // a.limit)][: a.limit]
        v = np.array([floor_db(load_wav(os.path.join(D, r["path"]))) for r in rs])
        res.setdefault(g, {})[rd] = {"n": len(v), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
    rends = ["c0", "rvb_s", "rvb_l", "noise30", "noise20"]
    print("pause floor: 10th percentile of the 20 ms frame levels, dB relative to the level of the file; median over files (p10, p90)")
    print(f"{'cell':32s}{'n':>6s}" + "".join(f"{rd:>24s}" for rd in rends))
    for g, v in res.items():
        print(f"{g:32s}{v['c0']['n']:6d}" + "".join(f"{'%.1f (%.1f, %.1f)' % (v[rd]['median'], v[rd]['p10'], v[rd]['p90']):>24s}" for rd in rends))
    out = os.path.join(ROOT, a.out.replace(".json", "_smoke.json") if a.limit else a.out)
    json.dump({"plan": "docs/EVAL_PLAN_REVERB.md", "frame_ms": 1000 * FRAME / 16000, "percentile": 10, "limit": a.limit, "cells": res},
              open(out, "w", encoding="utf-8"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
