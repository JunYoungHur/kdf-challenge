"""Is real speech from a SECOND corpus (FLEURS ko_kr) flagged as generated?

Detectors: standard recipe on the frozen backbone, trained on Zeroth human vs generators
(same sets as run_scaling.py).  Nothing from FLEURS is used for training or for the threshold.
Thresholds come from one half of the Zeroth dev speakers (seeded); Zeroth cells are measured on
the other half, FLEURS cells on all files.

  python scripts/run_second_corpus.py --data_dir kdf_data
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv, write_csv  # noqa: E402
from evaluation.metrics import auroc, eer  # noqa: E402
from run_arms import LogReg  # noqa: E402

SETS = {"1gen_knnvc": ["knnvc"], "2gen_full": ["knnvc", "openvoice_v2"]}
F = "human_fleurs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--far", type=float, default=0.01)
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    P = read_csv(os.path.join(D, "protocol.csv"))
    PF = [r for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == "dev"]
    feats = {}
    for n in ("train", "dev", "fleurs_dev"):
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{n}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
    dev = [r for r in P if r["split"] == "dev"]
    te = dev + PF
    Xte = np.stack([feats[r["utt_id"]] for r in te])
    spk_all = sorted({r["speaker"] for r in tr})
    dev_spk = sorted({r["speaker"] for r in dev})
    gens = sorted({r["system"] for r in dev} - {"human"})
    out = {}
    for name, seen in SETS.items():
        res = {}
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
            pos = [r for r in tr if r["speaker"] in keep and r["system"] in seen]
            X = np.stack([feats[r["utt_id"]] for r in neg + pos])
            sc = LogReg().fit(X, np.r_[np.zeros(len(neg)), np.ones(len(pos))]).decision_function(Xte)
            S = dict(zip([r["utt_id"] for r in te], sc))
            write_csv(os.path.join(ROOT, "results", f"scores_corpus2_{name}_s{seed}_dev.csv"),
                      [{"utt_id": u, "score": f"{s:.6f}"} for u, s in S.items()], ["utt_id", "score"])
            half = set(np.random.default_rng(seed).permutation(dev_spk)[: len(dev_spk) // 2])
            A = [r for r in dev if r["speaker"] in half]
            B = [r for r in dev if r["speaker"] not in half] + PF
            g = lambda rows, s_, rd: np.array([S[r["utt_id"]] for r in rows if r["system"] == s_ and r["rendering"] == rd])
            hA = g(A, "human", "c0")
            gA = np.concatenate([g(A, s_, "c0") for s_ in seen])
            taus = {"eer_on_seen": eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[1],
                    "anchored_on_real": float(np.quantile(hA, 1 - a.far)),
                    "anchored_real+rendered": float(np.quantile(
                        np.concatenate([hA, g(A, "human", "mulaw"), g(A, "human", "vocos")]), 1 - a.far))}
            for rule, tau in taus.items():
                for s_, rd in sorted({(r["system"], r["rendering"]) for r in B}):
                    v = g(B, s_, rd)
                    rate = (v >= tau).mean() if s_.startswith("human") else (v < tau).mean()
                    res.setdefault(rule, {}).setdefault(f"{s_}/{rd}", []).append(100 * float(rate))
            # threshold-free views
            hz, hf = g(dev, "human", "c0"), g(PF, F, "c0")
            res.setdefault("auroc", {}).setdefault("zeroth_real_vs_fleurs_real", []).append(
                auroc(np.r_[np.zeros(len(hz)), np.ones(len(hf))], np.r_[hz, hf]))
            for s_ in gens:
                v = g(dev, s_, "c0")
                res.setdefault("eer_vs_zeroth_real", {}).setdefault(s_, []).append(
                    100 * eer(np.r_[np.zeros(len(hz)), np.ones(len(v))], np.r_[hz, v])[0])
                res.setdefault("eer_vs_fleurs_real", {}).setdefault(s_, []).append(
                    100 * eer(np.r_[np.zeros(len(hf)), np.ones(len(v))], np.r_[hf, v])[0])
            res.setdefault("median_score", {})
            for k, v in (("zeroth_real", hz), ("fleurs_real", hf), *[(s_, g(dev, s_, "c0")) for s_ in gens]):
                res["median_score"].setdefault(k, []).append(float(np.median(v)))
        out[name] = res
        f = lambda v, w=6: f"{np.mean(v):{w}.1f} [{min(v):5.1f},{max(v):5.1f}]"
        rules = ["eer_on_seen", "anchored_on_real", "anchored_real+rendered"]
        print(f"\n=== trained on Zeroth real vs {seen}; % mean over seeds [min,max] ===")
        print(f"{'cell (real: false alarm, generated: miss)':42s}" + "".join(f"{k:>24s}" for k in rules))
        for c in sorted(res[rules[0]]):
            print(f"{c:42s}" + "".join(f"{f(res[k][c]):>24s}" for k in rules))
        print(f"AUROC Zeroth real vs FLEURS real (0.5 = same score range): {np.mean(res['auroc']['zeroth_real_vs_fleurs_real']):.3f}")
        print(f"{'EER % of generator vs real from':34s}{'Zeroth':>22s}{'FLEURS':>22s}")
        for s_ in gens:
            print(f"{s_:34s}{f(res['eer_vs_zeroth_real'][s_]):>22s}{f(res['eer_vs_fleurs_real'][s_]):>22s}")
        print("median score:", {k: round(float(np.mean(v)), 2) for k, v in res["median_score"].items()})
    op = os.path.join(ROOT, "results", "second_corpus_dev.json")
    json.dump({"n_fleurs": len([r for r in PF if r["rendering"] == "c0"]), "far_target": a.far, "sets": out},
              open(op, "w", encoding="utf-8"), indent=1)
    print(f"-> {op}")


if __name__ == "__main__":
    main()
