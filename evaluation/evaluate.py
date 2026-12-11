"""Score a system on the KDF v2 grid.

The threshold is NOT chosen by the participant and NOT re-tuned per cell.  It is fixed once on
dev clean cells (human x c0 vs generated x c0) at the EER point and then applied to every cell.
If dev has no generated speech yet (pilot stage), the threshold is the (1 - far_target) quantile
of dev human x c0 scores instead, and this is recorded in the output.

Reported per cell of the chosen split:
  human cells      FAR  = share flagged as generated            (re-rendering false alarms)
                   AUROC of (human x c0) vs (human x rendering) (0.5 = score ignores rendering)
                   mean paired score shift vs the same utterance un-rendered
  generated cells  FRR  = share accepted as human, EER and AUROC against human x c0 (standard)
                   and against human x same rendering
All intervals: speaker-level bootstrap, 95 %.

  python evaluation/evaluate.py --protocol kdf_data/protocol.csv --scores results/scores_x.csv \
      --split dev --name "B1 AASIST zero-shot" --out results/pilot_x.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import read_csv  # noqa: E402
from evaluation.metrics import auroc, eer, speaker_bootstrap  # noqa: E402


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--far_target", type=float, default=0.05)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tau_systems", nargs="*", default=None,
                    help="generators whose dev cells fix the threshold (default: all in dev)")
    ap.add_argument("--name", default="system")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    P = read_csv(a.protocol)
    S = {r["utt_id"]: float(r["score"]) for r in read_csv(a.scores)}
    missing = [r["utt_id"] for r in P if r["split"] in ("dev", a.split) and r["utt_id"] not in S]
    if missing:
        sys.exit(f"{len(missing)} utt_ids of dev/{a.split} have no score, e.g. {missing[:3]}")

    def cell(split, system, rendering):
        rows = [r for r in P if r["split"] == split and r["system"] == system and r["rendering"] == rendering]
        rows.sort(key=lambda r: r["source_utt"])
        return rows

    def sc(rows):
        return np.array([S[r["utt_id"]] for r in rows])

    # ---- threshold from dev only ----
    dev_h = sc(cell("dev", "human", "c0"))
    dev_g = np.concatenate([sc(cell("dev", s, "c0")) for s in sorted({r["system"] for r in P
                            if r["split"] == "dev" and r["source"] == "generated"
                            and (a.tau_systems is None or r["system"] in a.tau_systems)})] or [np.zeros(0)])
    if len(dev_g):
        _, tau = eer(np.r_[np.zeros(len(dev_h)), np.ones(len(dev_g))], np.r_[dev_h, dev_g])
        tau_rule = "dev EER point (human x c0 vs generated x c0)" + (f", generators: {a.tau_systems}" if a.tau_systems else "")
    else:
        tau = float(np.quantile(dev_h, 1 - a.far_target))
        tau_rule = f"PILOT: {1 - a.far_target:.2f} quantile of dev human x c0 (no generated speech in dev yet)"

    # ---- cells of the evaluated split ----
    base = cell(a.split, "human", "c0")
    base_s, base_spk = sc(base), np.array([r["speaker"] for r in base])
    base_utt = [r["source_utt"] for r in base]
    cells = sorted({(r["system"], r["rendering"]) for r in P if r["split"] == a.split})
    res = {"system": a.name, "split": a.split, "threshold": tau, "threshold_rule": tau_rule,
           "n_speakers": int(len(set(base_spk))), "n_boot": a.n_boot, "git": git_rev(), "cells": {}}
    kw = dict(n_boot=a.n_boot, seed=a.seed)

    for system, rd in cells:
        rows = cell(a.split, system, rd)
        assert [r["source_utt"] for r in rows] == base_utt, f"cell {system}/{rd} is not paired with human/c0"
        s = sc(rows)
        out = {"n": len(rows), "mean_score": float(s.mean())}
        if system == "human":
            flag = (s >= tau).astype(float)
            out["FAR"] = float(flag.mean())
            out["FAR_ci"] = speaker_bootstrap(base_spk, lambda i: flag[i].mean(), **kw)
            if rd != "c0":
                d = s - base_s
                out["paired_shift"] = float(d.mean())
                out["paired_shift_ci"] = speaker_bootstrap(base_spk, lambda i: d[i].mean(), **kw)
                out["share_score_up"] = float((d > 0).mean())
                y = np.r_[np.zeros(len(base_s)), np.ones(len(s))]
                both = np.r_[base_s, s]
                n = len(s)
                out["render_AUROC"] = auroc(y, both)
                out["render_AUROC_ci"] = speaker_bootstrap(
                    base_spk, lambda i: auroc(np.r_[np.zeros(len(i)), np.ones(len(i))], np.r_[base_s[i], s[i]]), **kw)
                out["corr_src_mean"] = float(np.nanmean([float(r["corr_src"]) for r in rows]))
                out["lsd_src_mean"] = float(np.nanmean([float(r["lsd_src"]) for r in rows]))
        else:
            miss = (s < tau).astype(float)
            out["FRR"] = float(miss.mean())
            out["FRR_ci"] = speaker_bootstrap(base_spk, lambda i: miss[i].mean(), **kw)
            pairs = [("std", base_s), ("matched", sc(cell(a.split, "human", rd)))]
            dm = cell(a.split, "human", f"m_{system}")      # human speech through this system's decoder
            if rd == "c0" and dm:
                pairs.append(("decoder_matched", sc(dm)))
            for tag, neg in pairs:
                y = np.r_[np.zeros(len(neg)), np.ones(len(s))]
                out[f"EER_{tag}"] = eer(y, np.r_[neg, s])[0]
                out[f"AUROC_{tag}"] = auroc(y, np.r_[neg, s])
                out[f"EER_{tag}_ci"] = speaker_bootstrap(
                    base_spk, lambda i, neg=neg: eer(np.r_[np.zeros(len(i)), np.ones(len(i))], np.r_[neg[i], s[i]])[0], **kw)
        res["cells"][f"{system}/{rd}"] = out

    h = [v["FAR"] for k, v in res["cells"].items() if k.startswith("human/")]
    g = [v["FRR"] for k, v in res["cells"].items() if not k.startswith("human/")]
    res["FAR_macro"] = float(np.mean(h)) if h else None
    res["FRR_macro"] = float(np.mean(g)) if g else None
    res["balanced_error"] = float((np.mean(h) + np.mean(g)) / 2) if h and g else None

    print(f"\n{a.name} | split={a.split} | tau={tau:.4f} ({tau_rule})")
    print(f"{'cell':22s} {'n':>5s} {'FAR/FRR':>9s} {'95% CI':>17s} {'AUROC':>7s} {'shift':>8s} {'corr':>6s} {'LSD':>6s}")
    for k, v in res["cells"].items():
        rate = v.get("FAR", v.get("FRR"))
        ci = v.get("FAR_ci", v.get("FRR_ci"))
        au = v.get("render_AUROC", v.get("AUROC_std", float("nan")))
        extra = "".join(f"  EER_{t}={100 * v['EER_' + t]:.1f}%" for t in ("std", "matched", "decoder_matched") if "EER_" + t in v)
        print(f"{k:22s} {v['n']:5d} {100 * rate:8.2f}% [{100 * ci[0]:6.2f},{100 * ci[1]:6.2f}] "
              f"{au:7.3f} {v.get('paired_shift', float('nan')):8.3f} {v.get('corr_src_mean', float('nan')):6.3f} {v.get('lsd_src_mean', float('nan')):6.2f}{extra}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
