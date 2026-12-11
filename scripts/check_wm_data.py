"""Verification numbers of the watermark-check files (data/add_wm_check.py): difference between the watermarked
and the round-trip copy, and whether the watermark detector still finds the mark in the released 16 kHz files.

  envs/chatterbox/Scripts/python.exe scripts/check_wm_data.py --data_dir kdf_data
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import SR, load_wav, read_csv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="kdf_data")
a = ap.parse_args()
import perth  # noqa: E402
wm = perth.PerthImplicitWatermarker()
P = read_csv(os.path.join(a.data_dir, "protocol_wm.csv"))
by = {r["utt_id"]: r for r in P}
out = {}
for base in ("human", "human_fleurs"):
    snr, det = [], {"rt": [], "wm": []}
    for r in [r for r in P if r["system"] == base + "_wm"]:
        y = {k: load_wav(os.path.join(a.data_dir, by[f"{base}_{k}__c0__{r['source_utt']}"]["path"])) for k in ("rt", "wm")}
        d = y["wm"] - y["rt"]
        snr.append(10 * np.log10(float((y["rt"] ** 2).sum()) / max(float((d ** 2).sum()), 1e-12)))
        for k in det:
            det[k].append(float(wm.get_watermark(y[k], sample_rate=SR)))
    q = np.percentile(snr, [0, 10, 50, 90, 100])
    out[base] = {"n": len(snr), "signal_to_difference_db": dict(zip(["min", "p10", "median", "p90", "max"], map(float, q))),
                 "detector_says_watermarked_percent": {k: 100 * float(np.mean(v)) for k, v in det.items()}}
json.dump(out, open(os.path.join(ROOT, "results", "wm_data_eval.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
