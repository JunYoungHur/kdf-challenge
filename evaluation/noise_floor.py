"""How loud is the steady background of a file?  Descriptive measure for docs/EVAL_PLAN_REVERB.md (listening check).

For every released file: level of each 20 ms frame in dBFS, leaving out 40 ms at both ends (fades), then the
2nd percentile of these frame levels ("noise floor": the level of the quietest moments; in a file with any pause
this is the level of what stays when nobody speaks).  The same is done after removing everything below 4 kHz
("floor above 4 kHz": a hiss sits there).  Every released file has the same overall level (-23 dBFS), so the
values are comparable across files.  Reported per cell as the median over files.  No detector is involved.

Cells: the eval c0 cells of Zeroth real and the five generators, FLEURS real, X1 by room, X2, and the same
utterances with the renderings of data/add_reverb.py.

  python evaluation/noise_floor.py --data_dir kdf_data --limit 20      # code check, writes *_smoke.json
  python evaluation/noise_floor.py --data_dir kdf_data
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

SR, FRAME, EDGE, CUT_HZ, Q = 16000, 320, 640, 4000.0, 2


def frame_db(y):
    y = y[EDGE: len(y) - EDGE]
    k = len(y) // FRAME
    return 10 * np.log10((y[: k * FRAME].reshape(k, FRAME) ** 2).mean(1) + 1e-15)


def floors(y):
    y = y.astype(np.float64)
    Y = np.fft.rfft(y)
    Y[np.fft.rfftfreq(len(y), 1 / SR) < CUT_HZ] = 0
    return float(np.percentile(frame_db(y), Q)), float(np.percentile(frame_db(np.fft.irfft(Y, len(y))), Q)), float(10 * np.log10(np.mean(y ** 2) + 1e-15))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--limit", type=int, default=0, help="code check: N files per cell")
    ap.add_argument("--out", default="results/reverb_noise_floor.json")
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
    st = lambda v: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
    res = {}
    for (g, rd), rs in tqdm(sorted(cells.items()), desc="noise floor", mininterval=10):
        rs = sorted(rs, key=lambda r: r["source_utt"])
        if a.limit:
            rs = rs[:: max(1, len(rs) // a.limit)][: a.limit]
        v = np.array([floors(load_wav(os.path.join(D, r["path"]))) for r in rs])
        res.setdefault(g, {})[rd] = {"n": len(v), "floor_dbfs": st(v[:, 0]), "floor_above_4k_dbfs": st(v[:, 1]), "file_level_dbfs": st(v[:, 2])}
    rends = ["c0", "rvb_s", "rvb_l", "noise30", "noise20"]
    for key, title in [("floor_dbfs", "noise floor, dBFS: 2nd percentile of the 20 ms frame levels; median over files (p10, p90)"),
                       ("floor_above_4k_dbfs", "the same above 4 kHz")]:
        print(title)
        print(f"{'cell':32s}{'n':>6s}" + "".join(f"{rd:>24s}" for rd in rends))
        for g, v in res.items():
            print(f"{g:32s}{v['c0']['n']:6d}" + "".join(f"{'%.1f (%.1f, %.1f)' % (v[rd][key]['median'], v[rd][key]['p10'], v[rd][key]['p90']):>24s}" for rd in rends))
    lv = [v[rd]["file_level_dbfs"] for v in res.values() for rd in v]
    print("file level, dBFS: medians of the cells between %.2f and %.2f" % (min(x["median"] for x in lv), max(x["median"] for x in lv)))
    out = os.path.join(ROOT, a.out.replace(".json", "_smoke.json") if a.limit else a.out)
    json.dump({"plan": "docs/EVAL_PLAN_REVERB.md", "frame_ms": 1000 * FRAME / SR, "edge_ms": 1000 * EDGE / SR, "percentile": Q, "cut_hz": CUT_HZ,
               "limit": a.limit, "cells": res}, open(out, "w", encoding="utf-8"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
