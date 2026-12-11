"""Does training on MORE generators help against a generator never seen in training?

Standard recipe (real = human/c0, fake = generator/c0) on the frozen backbone.  The target
generator (default xtts_v2) is in no training set.  Compared training sets:

  1 generator          knnvc only / openvoice_v2 only
  2 generators, same N both, each subsampled to half -> same number of fake files as 1 generator
  2 generators, full   both, all files -> twice the fake files

"same N" separates the effect of diversity from the effect of sheer amount.
The threshold is fixed on dev cells of the generators that were in training.

  python scripts/run_scaling.py --data_dir kdf_data --split dev
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv, write_csv  # noqa: E402
from run_arms import LogReg  # noqa: E402

SETS = {"1gen_knnvc": (["knnvc"], 1.0), "1gen_openvoice": (["openvoice_v2"], 1.0),
        "2gen_sameN": (["knnvc", "openvoice_v2"], 0.5), "2gen_full": (["knnvc", "openvoice_v2"], 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--target", default="xtts_v2")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    P = read_csv(os.path.join(D, "protocol.csv"))
    feats = {}
    for s in {"train", "dev", a.split}:
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{s}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
    te = [r for r in P if r["split"] in {"dev", a.split}]
    Xte = np.stack([feats[r["utt_id"]] for r in te])
    spk_all = sorted({r["speaker"] for r in tr})
    out, rows_out = {}, []

    for name, (gens, frac) in SETS.items():
        assert a.target not in gens
        runs = []
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
            pos = []
            for g in gens:
                pg = [r for r in tr if r["speaker"] in keep and r["system"] == g]
                if frac < 1:
                    pg = [pg[i] for i in sorted(rng.choice(len(pg), int(round(frac * len(pg))), replace=False))]
                pos += pg
            X = np.stack([feats[r["utt_id"]] for r in neg + pos])
            y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
            sc = LogReg().fit(X, y).decision_function(Xte)
            tag = f"{name}_s{seed}"
            sp = os.path.join(ROOT, "results", f"scores_scaling_{tag}_{a.split}.csv")
            write_csv(sp, [{"utt_id": r["utt_id"], "score": f"{s:.6f}"} for r, s in zip(te, sc)], ["utt_id", "score"])
            op = os.path.join(ROOT, "results", f"scaling_{tag}_{a.split}.json")
            subprocess.run([sys.executable, "evaluation/evaluate.py", "--protocol", os.path.join(D, "protocol.csv"),
                            "--scores", sp, "--split", a.split, "--tau_systems", *gens, "--name", tag,
                            "--out", op, "--n_boot", "1000"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            c = json.load(open(op, encoding="utf-8"))["cells"]
            t = c[f"{a.target}/c0"]
            runs.append({"seed": seed, "n_fake": len(pos), "n_real": len(neg),
                         "target_EER": t["EER_std"], "target_miss": t["FRR"], "target_miss_ci": t["FRR_ci"],
                         "human_FAR": c["human/c0"]["FAR"],
                         "balanced_error": (t["FRR"] + c["human/c0"]["FAR"]) / 2,
                         "human_FAR_rendered_mean": float(np.mean([v["FAR"] for k, v in c.items()
                                                                  if k.startswith("human/") and not k.split("/")[1].startswith("m_")])),
                         "target_miss_rendered": {k.split("/")[1]: v["FRR"] for k, v in c.items() if k.startswith(a.target + "/")}})
        out[name] = runs

    def m(name, key):
        v = [100 * r[key] for r in out[name]]
        return f"{np.mean(v):5.1f} [{min(v):5.1f},{max(v):5.1f}]"

    print(f"\nsplit={a.split}  unseen target={a.target}  %: mean over {len(a.seeds)} seeds [min,max]")
    print(f"{'training set':16s} {'fake files':>10s} {'target EER':>20s} {'target miss rate':>20s} {'human false alarm':>20s} {'balanced error':>20s}")
    for name in SETS:
        print(f"{name:16s} {out[name][0]['n_fake']:10d} {m(name, 'target_EER'):>20s} {m(name, 'target_miss'):>20s} "
              f"{m(name, 'human_FAR'):>20s} {m(name, 'balanced_error'):>20s}")
    op = os.path.join(ROOT, "results", f"scaling_summary_{a.split}.json")
    json.dump({"target": a.target, "split": a.split, "sets": out}, open(op, "w", encoding="utf-8"), indent=1)
    print(f"-> {op}")


if __name__ == "__main__":
    main()
