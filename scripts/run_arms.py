"""Three training recipes on one frozen backbone (features from models/features.py).

Train generator: knnvc (seen).  Every other generator in the evaluated split is unseen.

  A  proxy     real = human/c0                         fake = human/m_knnvc   (re-rendered human taught as fake)
  B  standard  real = human/c0                         fake = knnvc/c0
  C  proposed  real = human/{c0, alaw, vocos, m_knnvc} fake = knnvc/{c0, alaw, vocos}

Evaluation labels never change: a re-rendered human utterance is human.  The classifier is
standardisation + L2 logistic regression (class LogReg).  It is deterministic, so the "seed" is the draw of
80 % of the training speakers (3 seeds), which measures sensitivity to the training set.
The threshold comes from dev cells of the SEEN generator only.

  python scripts/run_arms.py --data_dir kdf_data --split dev
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import read_csv, write_csv  # noqa: E402

SEEN = "knnvc"
AUG = ["alaw", "vocos"]
ARMS = {
    "A_proxy": ([("human", "c0")], [("human", f"m_{SEEN}")]),
    "B_standard": ([("human", "c0")], [(SEEN, "c0")]),
    "C_proposed": ([("human", r) for r in ["c0", *AUG, f"m_{SEEN}"]], [(SEEN, r) for r in ["c0", *AUG]]),
}


class LogReg:
    """Standardisation + L2 logistic regression (same objective as scikit-learn's C=1.0),
    fitted with full-batch L-BFGS in PyTorch.  scikit-learn's compiled modules are blocked by
    Windows Smart App Control on the development machine.  Deterministic."""

    def __init__(self, C=1.0, max_iter=500):
        self.C, self.max_iter = C, max_iter

    def fit(self, X, y):
        X = torch.tensor(X, dtype=torch.float64)
        y = torch.tensor(y, dtype=torch.float64)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=self.max_iter, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y, reduction="sum")                 + 0.5 / self.C * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.w, self.b = w.detach(), b.detach()
        return self

    def decision_function(self, X):
        Z = (torch.tensor(X, dtype=torch.float64) - self.mu) / self.sd
        return (Z @ self.w + self.b).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir) if not os.path.isabs(a.data_dir) else a.data_dir
    P = read_csv(os.path.join(D, "protocol.csv"))
    feats = {}
    for s in {"train", "dev", a.split}:
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{s}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    tr = [r for r in P if r["split"] == "train"]
    te = [r for r in P if r["split"] in {"dev", a.split}]
    Xte = np.stack([feats[r["utt_id"]] for r in te])
    spk_all = sorted({r["speaker"] for r in tr})
    summary = {}

    for arm, (neg, pos) in ARMS.items():
        runs = []
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            rows = [(r, 0) for r in tr if r["speaker"] in keep and (r["system"], r["rendering"]) in neg] + \
                   [(r, 1) for r in tr if r["speaker"] in keep and (r["system"], r["rendering"]) in pos]
            assert rows and len({y for _, y in rows}) == 2, f"{arm}: training cells missing in protocol"
            X = np.stack([feats[r["utt_id"]] for r, _ in rows])
            y = np.array([y for _, y in rows])
            clf = LogReg().fit(X, y)
            sc = clf.decision_function(Xte)
            name = f"{arm}_s{seed}{a.tag}"
            sp = os.path.join(ROOT, "results", f"scores_{name}_{a.split}.csv")
            write_csv(sp, [{"utt_id": r["utt_id"], "score": f"{s:.6f}"} for r, s in zip(te, sc)], ["utt_id", "score"])
            op = os.path.join(ROOT, "results", f"arms_{name}_{a.split}.json")
            subprocess.run([sys.executable, "evaluation/evaluate.py", "--protocol", os.path.join(D, "protocol.csv"),
                            "--scores", sp, "--split", a.split, "--tau_systems", SEEN, "--name", name,
                            "--out", op, "--n_boot", "1000"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            res = json.load(open(op, encoding="utf-8"))
            res["n_train"] = int(len(y))
            runs.append(res)
        summary[arm] = runs

    # ---- table: mean over seeds [min, max]; CI of the first seed in the JSON files ----
    def agg(arm, cell, key):
        v = [100 * r["cells"][cell][key] for r in summary[arm] if cell in r["cells"] and key in r["cells"][cell]]
        return f"{np.mean(v):5.1f} [{min(v):5.1f},{max(v):5.1f}]" if v else "        -        "

    cells = list(summary["B_standard"][0]["cells"])
    print(f"\nsplit={a.split}  seen generator={SEEN}  values in %: mean over {len(a.seeds)} seeds [min,max]")
    print(f"{'human cell: false-alarm rate':34s}" + "".join(f"{k:>22s}" for k in ARMS))
    for c in [c for c in cells if c.startswith("human/")]:
        print(f"{c:34s}" + "".join(f"{agg(k, c, 'FAR'):>22s}" for k in ARMS))
    for key, title in (("EER_std", "EER vs human/c0"), ("EER_matched", "EER vs human/same rendering"),
                       ("EER_decoder_matched", "EER vs human through its decoder"), ("FRR", "miss rate at threshold")):
        print(f"\n{'generated cell: ' + title:34s}" + "".join(f"{k:>22s}" for k in ARMS))
        for c in [c for c in cells if not c.startswith("human/")]:
            if any(key in r["cells"][c] for r in summary["B_standard"]):
                print(f"{c:34s}" + "".join(f"{agg(k, c, key):>22s}" for k in ARMS))
    out = os.path.join(ROOT, "results", f"arms_summary_{a.split}{a.tag}.json")
    json.dump({k: [{"threshold": r["threshold"], "n_train": r["n_train"], "balanced_error": r["balanced_error"],
                    "FAR_macro": r["FAR_macro"], "FRR_macro": r["FRR_macro"], "cells": r["cells"]} for r in v]
               for k, v in summary.items()}, open(out, "w", encoding="utf-8"), indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
