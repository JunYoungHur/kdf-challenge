"""Miss rate on a held-out generator as a function of HOW MANY other generators are in training.

For every held-out generator and every subset (size k = 1 .. n-1) of the remaining generators:
standard recipe, total number of fake training files kept constant (each generator subsampled
to 1/k), so the curve shows diversity, not amount.  Thresholds from one half of the Zeroth dev
speakers, rates on the other half.  Averaged over subsets, held-out generators and seeds.

  python scripts/run_logo_scaling.py --data_dir kdf_data
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv  # noqa: E402
from evaluation.metrics import eer  # noqa: E402
from run_arms import LogReg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--far", type=float, default=0.01)
    ap.add_argument("--split", default="dev", choices=["dev", "eval"],
                    help="eval: threshold from ALL dev speakers, rates on eval (docs/EVAL_PLAN.md)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    P = read_csv(os.path.join(D, "protocol.csv"))
    feats = {}
    for n in {"train", "dev", a.split}:
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{n}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
    dev = [r for r in P if r["split"] in {"dev", a.split}]
    Xte = np.stack([feats[r["utt_id"]] for r in dev])
    gens = sorted({r["system"] for r in tr} - {"human"})
    spk_all = sorted({r["speaker"] for r in tr})
    dev_spk = sorted({r["speaker"] for r in dev if r["split"] == "dev"})
    rec = []
    for held in gens:
        rest = [g for g in gens if g != held]
        for k in range(1, len(rest) + 1):
            for sub in itertools.combinations(rest, k):
                for seed in a.seeds:
                    rng = np.random.default_rng(seed)
                    keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
                    neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
                    pos = []
                    for g_ in sub:
                        pg = [r for r in tr if r["speaker"] in keep and r["system"] == g_]
                        pos += [pg[i] for i in sorted(rng.choice(len(pg), len(pg) // k, replace=False))]
                    X = np.stack([feats[r["utt_id"]] for r in neg + pos])
                    S = dict(zip([r["utt_id"] for r in dev],
                                 LogReg().fit(X, np.r_[np.zeros(len(neg)), np.ones(len(pos))]).decision_function(Xte)))
                    half = set(np.random.default_rng(seed).permutation(dev_spk)[: len(dev_spk) // 2])
                    if a.split == "eval":
                        half = set(dev_spk)      # eval speakers are disjoint from dev speakers
                    g = lambda inA, s_, rd: np.array([S[r["utt_id"]] for r in dev if (r["speaker"] in half) == inA
                                                      and r["system"] == s_ and r["rendering"] == rd])
                    hA = g(True, "human", "c0")
                    gA = np.concatenate([g(True, s_, "c0") for s_ in sub])
                    t1 = eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[1]
                    t2 = float(np.quantile(np.concatenate([hA, g(True, "human", "mulaw"), g(True, "human", "vocos")]), 1 - a.far))
                    v, hB = g(False, held, "c0"), g(False, "human", "c0")
                    rec.append({"held": held, "k": k, "train": list(sub), "seed": seed, "n_fake": len(pos),
                                "miss_eer_on_seen": 100 * float((v < t1).mean()),
                                "miss_anchored": 100 * float((v < t2).mean()),
                                "fa_vocos_anchored": 100 * float((g(False, "human", "vocos") >= t2).mean()),
                                "eer": 100 * eer(np.r_[np.zeros(len(hB)), np.ones(len(v))], np.r_[hB, v])[0]})
    ks = sorted({r["k"] for r in rec})
    for key, title in (("miss_eer_on_seen", "miss rate of the held-out generator, threshold = EER point on training generators"),
                       ("miss_anchored", "miss rate of the held-out generator, threshold anchored on real + re-rendered real (1 %)"),
                       ("eer", "EER of the held-out generator (threshold-free)")):
        print(f"\n{title}\n{'held-out':16s}" + "".join(f"{'k=' + str(k):>10s}" for k in ks))
        for held in gens:
            print(f"{held:16s}" + "".join(f"{np.mean([r[key] for r in rec if r['held'] == held and r['k'] == k]):10.1f}" for k in ks))
        print(f"{'mean':16s}" + "".join(f"{np.mean([np.mean([r[key] for r in rec if r['held'] == h and r['k'] == k]) for h in gens]):10.1f}" for k in ks))
        print(f"{'worst':16s}" + "".join(f"{max(np.mean([r[key] for r in rec if r['held'] == h and r['k'] == k]) for h in gens):10.1f}" for k in ks))
    print("fake training files per k:", {k: int(np.mean([r["n_fake"] for r in rec if r["k"] == k])) for k in ks})
    print("false alarm on Zeroth real through Vocos (anchored rule):", {k: round(float(np.mean([r["fa_vocos_anchored"] for r in rec if r["k"] == k])), 1) for k in ks})
    op = os.path.join(ROOT, "results", f"logo_scaling_{a.split}.json")
    json.dump({"generators": gens, "runs": rec}, open(op, "w", encoding="utf-8"), indent=1)
    print("->", op)


if __name__ == "__main__":
    main()
