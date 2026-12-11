"""Shortcut check: can a non-acoustic statistic alone tell two cells apart?

For every cell of a split, each statistic's stand-alone EER against the reference cell
(default human x c0) is reported; 50 % means the statistic carries no information.
Statistics that the construction controls (lead/trail silence, RMS, DC, zero fraction) must sit
near 50 %.  Peak / crest / hf_ratio describe the signal itself and are reported as the
"trivial cue" baseline that any deep model has to beat.

  python evaluation/check_shortcut.py --protocol kdf_data/protocol.csv --split dev --out results/shortcut_dev.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import STAT_FIELDS, read_csv  # noqa: E402
from evaluation.metrics import eer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", default="kdf_data/protocol.csv")
ap.add_argument("--split", default="dev")
ap.add_argument("--ref", default="human/c0")
ap.add_argument("--out", default=None)
ap.add_argument("--rendering", default=None, help="only the cells of this rendering (the reference must be one of them)")
a = ap.parse_args()
P = [r for r in read_csv(a.protocol) if r["split"] == a.split and (a.rendering is None or r["rendering"] == a.rendering)]
key = lambda r: f"{r['system']}/{r['rendering']}"
cells = sorted({key(r) for r in P} - {a.ref})
ref = [r for r in P if key(r) == a.ref]
res = {}
print(f"split={a.split} reference={a.ref} (n={len(ref)})  stand-alone EER %, 50 = no information")
print(f"{'cell':22s}" + "".join(f"{f:>10s}" for f in STAT_FIELDS))
for c in cells:
    rows = [r for r in P if key(r) == c]
    y = np.r_[np.zeros(len(ref)), np.ones(len(rows))]
    res[c] = {}
    for f in STAT_FIELDS:
        s = np.array([float(r[f]) for r in ref + rows])
        res[c][f] = 100 * min(eer(y, s)[0], eer(y, -s)[0])
    print(f"{c:22s}" + "".join(f"{res[c][f]:10.2f}" for f in STAT_FIELDS))
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"split": a.split, "ref": a.ref, "eer_percent": res}, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")
