"""Leave-one-generator-out: train on all generators but one, test on the one left out.

Standard recipe (real = Zeroth human/c0, fake = generator/c0) on the frozen backbone.  Every
generator takes the role of "never seen" once, so no conclusion rests on a single unseen system.
Reference rows: "all" (the held-out generator is also in training = upper bound) and
"n-1 sameN" is not needed because each fold already has the same number of training generators.

Thresholds come from one half of the Zeroth dev speakers (seeded), rates from the other half;
FLEURS real speech (never used for training or thresholds) is measured on all files.

  python scripts/run_logo.py --data_dir kdf_data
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
from evaluation.metrics import eer  # noqa: E402
from run_arms import LogReg  # noqa: E402

RULES = ["eer_on_seen", "anchored_real+rendered", "anchored_on_real"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--far", type=float, default=0.01)
    ap.add_argument("--split", default="dev", choices=["dev", "eval"],
                    help="dev: threshold from half of the dev speakers, rates on the other half. "
                         "eval: threshold from ALL dev speakers, rates on eval (docs/EVAL_PLAN.md)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--scores_dir", default=None, help="read scores_<fold>_s<seed>.csv from here (scripts/run_finetune.py) "
                    "instead of fitting the logistic regression on frozen features")
    ap.add_argument("--tag", default="", help="inserted in the output name: logo_<tag>_<split>.json")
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
    ind = {}   # (fold, rule, cell) -> {utt_id: [0/1 error per seed]} for the bootstrap
    Xte = np.stack([feats[r["utt_id"]] for r in te])
    gens = sorted({r["system"] for r in tr} - {"human"})
    assert gens == sorted({r["system"] for r in dev} - {"human"}), "train and dev must hold the same generators"
    spk_all = sorted({r["speaker"] for r in tr})
    dev_spk = sorted({r["speaker"] for r in dev})
    folds = {f"without_{g}": [x for x in gens if x != g] for g in gens}
    folds["all"] = gens
    out = {}
    for name, seen in folds.items():
        res = {}
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
            pos = [r for r in tr if r["speaker"] in keep and r["system"] in seen]
            if a.scores_dir:
                S = {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(ROOT, a.scores_dir, f"scores_{name}_s{seed}.csv"))}
                assert all(r["utt_id"] in S for r in te), "score file does not cover the protocol"
            else:
                X = np.stack([feats[r["utt_id"]] for r in neg + pos])
                sc = LogReg().fit(X, np.r_[np.zeros(len(neg)), np.ones(len(pos))]).decision_function(Xte)
                S = dict(zip([r["utt_id"] for r in te], sc))
            if not a.scores_dir:
                write_csv(os.path.join(ROOT, "results", f"scores_logo_{name}_s{seed}_{a.split}.csv"),
                          [{"utt_id": u, "score": f"{s:.6f}"} for u, s in S.items()], ["utt_id", "score"])
            half = set(np.random.default_rng(seed).permutation(dev_spk)[: len(dev_spk) // 2])
            A = [r for r in dev if r["speaker"] in half] if a.split == "dev" else dev
            B = ([r for r in dev if r["speaker"] not in half] if a.split == "dev" else ev) + PF
            g = lambda rows, s_, rd: np.array([S[r["utt_id"]] for r in rows if r["system"] == s_ and r["rendering"] == rd])
            hA = g(A, "human", "c0")
            gA = np.concatenate([g(A, s_, "c0") for s_ in seen])
            taus = {"eer_on_seen": eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[1],
                    "anchored_real+rendered": float(np.quantile(
                        np.concatenate([hA, g(A, "human", "mulaw"), g(A, "human", "vocos")]), 1 - a.far)),
                    "anchored_on_real": float(np.quantile(hA, 1 - a.far))}
            for rule, tau in taus.items():
                for s_, rd in sorted({(r["system"], r["rendering"]) for r in B}):
                    v = g(B, s_, rd)
                    rate = (v >= tau).mean() if s_.startswith("human") else (v < tau).mean()
                    res.setdefault(rule, {}).setdefault(f"{s_}/{rd}", []).append(100 * float(rate))
                    if rd == "c0":
                        d_ = ind.setdefault((name, rule, f"{s_}/{rd}"), {})
                        for r in B:
                            if r["system"] == s_ and r["rendering"] == rd:
                                e = (S[r["utt_id"]] >= tau) if s_.startswith("human") else (S[r["utt_id"]] < tau)
                                d_.setdefault(r["utt_id"], []).append(float(e))
            hB = g(B, "human", "c0")
            for s_ in gens:
                v = g(B, s_, "c0")
                res.setdefault("eer", {}).setdefault(s_, []).append(100 * eer(np.r_[np.zeros(len(hB)), np.ones(len(v))], np.r_[hB, v])[0])
        res["n_train_fake"] = len(pos)
        out[name] = res

    from evaluation.metrics import speaker_bootstrap
    spk_of = {r["utt_id"]: r["speaker"] for r in te}
    ci = {}
    for (name, rule, cell), d_ in ind.items():
        ids = sorted(d_)
        v = np.array([np.mean(d_[u]) for u in ids])
        lo, hi = speaker_bootstrap([spk_of[u] for u in ids], lambda idx: float(v[idx].mean()), a.n_boot)
        ci.setdefault(name, {}).setdefault(rule, {})[cell] = [100 * lo, 100 * hi]
    f = lambda v: f"{np.mean(v):5.1f} [{min(v):5.1f},{max(v):5.1f}]"
    print(f"{a.split}, % mean over {len(a.seeds)} seeds [min,max]; generators: {gens}")
    for rule in RULES:
        print(f"\n--- threshold rule: {rule} ---")
        print(f"{'held-out generator':16s}{'miss when held out':>22s}{'miss when in training':>24s}{'EER held out':>20s}"
              f"{'FA Zeroth c0':>20s}{'FA Zeroth vocos':>20s}{'FA FLEURS c0':>20s}{'FA FLEURS vocos':>20s}")
        worst = []
        for g_ in gens:
            r, ra = out[f"without_{g_}"], out["all"]
            worst.append(np.mean(r[rule][f"{g_}/c0"]))
            print(f"{g_:16s}{f(r[rule][g_ + '/c0']):>22s}{f(ra[rule][g_ + '/c0']):>24s}{f(r['eer'][g_]):>20s}"
                  f"{f(r[rule]['human/c0']):>20s}{f(r[rule]['human/vocos']):>20s}"
                  f"{f(r[rule]['human_fleurs/c0']):>20s}{f(r[rule]['human_fleurs/vocos']):>20s}")
        print(f"mean over held-out generators {np.mean(worst):.1f}   worst {max(worst):.1f}")
        print("95% bootstrap interval of the held-out miss rate (speakers resampled, seeds averaged): " +
              "  ".join(f"{g_} [{ci['without_' + g_][rule][g_ + '/c0'][0]:.1f}, {ci['without_' + g_][rule][g_ + '/c0'][1]:.1f}]" for g_ in gens))
    op = os.path.join(ROOT, "results", f"logo_{a.tag + '_' if a.tag else ''}{a.split}.json")
    json.dump({"generators": gens, "far_target": a.far, "split": a.split, "folds": out, "bootstrap_ci": ci}, open(op, "w", encoding="utf-8"), indent=1)
    print(f"-> {op}")


if __name__ == "__main__":
    main()
