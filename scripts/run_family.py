"""Leave-one-FAMILY-out: train on voice-conversion systems only and test text-to-speech, and
the reverse.  Same recipe, features and threshold rules as run_logo.py (docs/EVAL_PLAN.md).
Added after the single eval scoring -> exploratory, not part of H1-H5.

  python scripts/run_family.py --data_dir kdf_data --split eval
"""
import argparse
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

FAMILY = {"knnvc": "VC", "openvoice_v2": "VC", "xtts_v2": "TTS", "mms_tts_kor": "TTS", "qwen3_tts": "TTS"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--far", type=float, default=0.01)
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    P = read_csv(os.path.join(D, "protocol.csv"))
    PF = [r for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == a.split]
    feats = {}
    for n in {"train", "dev", a.split, f"fleurs_{a.split}"}:
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{n}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
    dev = [r for r in P if r["split"] == "dev"]
    ev = [r for r in P if r["split"] == "eval"] if a.split == "eval" else []
    te = dev + ev + PF
    Xte = np.stack([feats[r["utt_id"]] for r in te])
    gens = sorted(g for g in {r["system"] for r in tr} - {"human"} if g in FAMILY)
    spk_all = sorted({r["speaker"] for r in tr})
    dev_spk = sorted({r["speaker"] for r in dev})
    out = {}
    for fam in ("VC", "TTS"):
        seen = [g for g in gens if FAMILY[g] == fam]
        res = {}
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
            pos = [r for r in tr if r["speaker"] in keep and r["system"] in seen]
            X = np.stack([feats[r["utt_id"]] for r in neg + pos])
            S = dict(zip([r["utt_id"] for r in te],
                         LogReg().fit(X, np.r_[np.zeros(len(neg)), np.ones(len(pos))]).decision_function(Xte)))
            half = set(np.random.default_rng(seed).permutation(dev_spk)[: len(dev_spk) // 2])
            A = [r for r in dev if r["speaker"] in half] if a.split == "dev" else dev
            B = ([r for r in dev if r["speaker"] not in half] if a.split == "dev" else ev) + PF
            g = lambda rows, s_, rd: np.array([S[r["utt_id"]] for r in rows if r["system"] == s_ and r["rendering"] == rd])
            hA = g(A, "human", "c0")
            gA = np.concatenate([g(A, s_, "c0") for s_ in seen])
            taus = {"R1": eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[1],
                    "R2": float(np.quantile(np.concatenate([hA, g(A, "human", "mulaw"), g(A, "human", "vocos")]), 1 - a.far))}
            hB = g(B, "human", "c0")
            for s_ in gens:
                v = g(B, s_, "c0")
                for rule, tau in taus.items():
                    res.setdefault(f"miss_{rule}", {}).setdefault(s_, []).append(100 * float((v < tau).mean()))
                res.setdefault("eer", {}).setdefault(s_, []).append(100 * eer(np.r_[np.zeros(len(hB)), np.ones(len(v))], np.r_[hB, v])[0])
            for rule, tau in taus.items():
                for cell in (("human", "c0"), ("human", "vocos"), ("human_fleurs", "c0"), ("human_fleurs", "vocos")):
                    res.setdefault(f"fa_{rule}", {}).setdefault("/".join(cell), []).append(100 * float((g(B, *cell) >= tau).mean()))
        out[f"train_{fam}"] = {"seen": seen, **res}
    f = lambda v: f"{np.mean(v):5.1f} [{min(v):5.1f},{max(v):5.1f}]"
    print(f"{a.split}, % mean over seeds [min,max]")
    for name, r in out.items():
        print(f"\n=== {name}: trained on {r['seen']} ===")
        print(f"{'generator':16s}{'family':>8s}{'in training':>12s}{'miss R1':>22s}{'miss R2':>22s}{'EER':>22s}")
        for s_ in gens:
            print(f"{s_:16s}{FAMILY[s_]:>8s}{('yes' if s_ in r['seen'] else 'no'):>12s}{f(r['miss_R1'][s_]):>22s}{f(r['miss_R2'][s_]):>22s}{f(r['eer'][s_]):>22s}")
        for rule in ("R1", "R2"):
            print(f"false alarm {rule}: " + "  ".join(f"{c} {np.mean(v):.1f}" for c, v in r[f"fa_{rule}"].items()))
    op = os.path.join(ROOT, "results", f"family_{a.split}.json")
    json.dump({"split": a.split, "family": FAMILY, "folds": out}, open(op, "w", encoding="utf-8"), indent=1)
    print("->", op)


if __name__ == "__main__":
    main()
