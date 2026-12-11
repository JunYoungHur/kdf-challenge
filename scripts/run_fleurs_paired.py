"""Real vs generated speech INSIDE the second corpus (FLEURS dev, paired by sentence). Exploratory.

Detectors are trained on Zeroth only (as in run_logo) or with half of the real FLEURS sentences
added to the training negatives; everything is measured on the other half of the sentences.
Threshold = EER point on the Zeroth dev half (R1).  The FLEURS-condition generator is never in
training, so its miss rate is always that of an unseen condition.

  python scripts/run_fleurs_paired.py --data_dir kdf_data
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    P = read_csv(os.path.join(D, "protocol.csv"))
    PF = [r for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == "dev" and r["rendering"] == "c0"]
    FK = [r for r in read_csv(os.path.join(D, "protocol_fleurs_fake.csv")) if r["split"] == "dev"]
    feats = {}
    for n in ["train", "dev", "fleurs_dev", "fleurs_fake_dev"]:
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{n}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    X = lambda rows: np.stack([feats[r["utt_id"]] for r in rows])
    tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
    dev = [r for r in P if r["split"] == "dev" and r["rendering"] == "c0"]
    gens = sorted({r["system"] for r in tr} - {"human"})
    fsys = sorted({r["system"] for r in FK})
    paired = {r["source_utt"] for r in FK}
    PFp = [r for r in PF if r["source_utt"] in paired]
    spk_all, dev_spk = sorted({r["speaker"] for r in tr}), sorted({r["speaker"] for r in dev})
    fl_sent = sorted({r["speaker"] for r in PF})
    out = {}
    print(f"FLEURS dev: {len(PFp)} real with a generated counterpart, {len(FK)} generated; % mean over seeds, rule R1")
    print("columns per generator g: miss of g in the FLEURS condition / EER of g against real FLEURS / miss of g in the Zeroth condition")
    folds = [("all", gens)] + [(f"without_{g}", [x for x in gens if x != g]) for g in gens]
    for label, seen in folds:
        for fneg in [False, True]:
            acc = {}
            for seed in a.seeds:
                rng = np.random.default_rng(seed)
                keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
                neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
                pos = [r for r in tr if r["speaker"] in keep and r["system"] in seen]
                fh = set(np.random.default_rng(seed).permutation(fl_sent)[: len(fl_sent) // 2])
                fl_tr = [r for r in PF if r["speaker"] in fh] if fneg else []
                m = LogReg().fit(np.concatenate([X(neg + fl_tr), X(pos)]),
                                 np.r_[np.zeros(len(neg) + len(fl_tr)), np.ones(len(pos))])
                half = set(np.random.default_rng(seed).permutation(dev_spk)[: len(dev_spk) // 2])
                A, B = [r for r in dev if r["speaker"] in half], [r for r in dev if r["speaker"] not in half]
                s = lambda rows, sy: m.decision_function(X([r for r in rows if r["system"] == sy]))
                hA = s(A, "human")
                gA = np.concatenate([s(A, g) for g in seen])
                tau = eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[1]
                fr = m.decision_function(X([r for r in PFp if r["speaker"] not in fh]))
                acc.setdefault("FA_zeroth", []).append(100 * float((s(B, "human") >= tau).mean()))
                acc.setdefault("FA_fleurs", []).append(100 * float((fr >= tau).mean()))
                for fs in fsys:
                    ff = m.decision_function(X([r for r in FK if r["system"] == fs and r["speaker"] not in fh]))
                    acc.setdefault(f"miss_{fs}", []).append(100 * float((ff < tau).mean()))
                    acc.setdefault(f"eer_{fs}", []).append(
                        100 * eer(np.r_[np.zeros(len(fr)), np.ones(len(ff))], np.r_[fr, ff])[0])
                    acc.setdefault(f"miss_zeroth_{fs}", []).append(
                        100 * float((s(B, fs[: -len("_fleurs")]) < tau).mean()))
            out[f"{label}|fleurs_real_in_training={fneg}"] = {k: float(np.mean(v)) for k, v in acc.items()}
    for fneg in [False, True]:
        print(f"\n=== real FLEURS in the training negatives: {'yes' if fneg else 'no'} ===")
        print(f"{'fold':24s}{'FA Zeroth':>10s}{'FA FLEURS':>10s}" + "".join(f"{s_[:-7][:14]:>20s}" for s_ in fsys))
        for label, seen in folds:
            mean = out[f"{label}|fleurs_real_in_training={fneg}"]
            print(f"{label:24s}{mean['FA_zeroth']:10.1f}{mean['FA_fleurs']:10.1f}" + "".join(
                f"{mean['miss_' + s_]:6.1f}/{mean['eer_' + s_]:5.1f}/{mean['miss_zeroth_' + s_]:5.1f}"
                f"{'*' if s_[:-7] not in seen else ' '}" for s_ in fsys))
        print("* = generator not in training")
    op = os.path.join(ROOT, "results", "fleurs_paired_dev.json")
    json.dump(out, open(op, "w", encoding="utf-8"), indent=1)
    print(f"-> {op}")


if __name__ == "__main__":
    main()
