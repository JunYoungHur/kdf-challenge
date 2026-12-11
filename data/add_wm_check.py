"""Watermark check (docs/EVAL_PLAN_NEWGEN.md, section 7): put Chatterbox's PerTh watermark on REAL speech.

For every real c0 file of the evaluation set (Zeroth, FLEURS): resample to 24 kHz (the rate at which
Chatterbox applies the watermark), then
  <system>_rt   back to 16 kHz                      (control: the resampling round trip alone)
  <system>_wm   watermark, then back to 16 kHz
Both go through common.standardize.  Writes kdf_data/protocol_wm.csv; the files stay local.

Run with the Chatterbox environment (it has the watermarker):
  envs/chatterbox/Scripts/python.exe data/add_wm_check.py --data_dir kdf_data --limit 20
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import PROTOCOL_FIELDS, SR, file_stats, load_wav, read_csv, resample, save_wav, standardize, write_csv  # noqa: E402

WM_SR = 24000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="protocol_wm.csv")
    a = ap.parse_args()
    import perth
    wm = perth.PerthImplicitWatermarker()
    D = a.data_dir
    real = [r for r in read_csv(os.path.join(D, "protocol.csv")) if r["split"] == "eval" and r["system"] == "human" and r["rendering"] == "c0"]
    real += [r for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == "eval" and r["rendering"] == "c0"]
    if a.limit:
        real = real[:: max(1, len(real) // a.limit)][: a.limit]
    rows, snr, det = [], [], {"rt": [], "wm": []}
    for i, r in enumerate(real):
        x = load_wav(os.path.join(D, r["path"]))
        up = resample(x, SR, WM_SR).astype(np.float32)
        ver = {"rt": up, "wm": np.asarray(wm.apply_watermark(up, sample_rate=WM_SR), dtype=np.float32)}
        out = {}
        for k, v in ver.items():
            det[k].append(float(wm.get_watermark(v, sample_rate=WM_SR)))          # 1.0 = watermark found
            y = standardize(resample(v, WM_SR, SR).astype(np.float32)[: len(x)], 0)
            name = f"{r['system']}_{k}"
            cid = f"{name}__c0__{r['source_utt']}"
            rel = f"proc/{name}/c0/eval/{cid}.wav"
            save_wav(os.path.join(D, rel), y)
            out[k] = y
            rows.append({**{f: r.get(f, "") for f in PROTOCOL_FIELDS}, "utt_id": cid, "path": rel, "system": name, **file_stats(y)})
        d = out["wm"] - out["rt"]
        snr.append(10 * np.log10(float((out["rt"] ** 2).sum()) / max(float((d ** 2).sum()), 1e-12)))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(real)}", flush=True)
    write_csv(os.path.join(D, a.out), rows, PROTOCOL_FIELDS)
    q = np.percentile(snr, [0, 10, 50, 90, 100])
    print(f"{len(rows)} rows -> {os.path.join(D, a.out)}")
    print(f"signal-to-difference ratio wm vs rt (dB): min {q[0]:.1f}, p10 {q[1]:.1f}, median {q[2]:.1f}, p90 {q[3]:.1f}, max {q[4]:.1f}")
    print(f"watermark detector at 24 kHz, share reported as watermarked: rt {100 * np.mean(det['rt']):.1f}%, wm {100 * np.mean(det['wm']):.1f}%")
    for name in sorted({r["system"] for r in rows}):
        rs = [r for r in rows if r["system"] == name]
        print(f"  {name} ({len(rs)}) listen:", *[os.path.join(D, r["path"]) for r in rs[:: max(1, len(rs) // 5)][:5]], sep="\n      ")


if __name__ == "__main__":
    main()
