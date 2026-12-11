"""Two-corpus training experiment (docs/EVAL_PLAN_2CORPUS.md).  Exploratory.

Arms   A: real Zeroth                 + fakes in the Zeroth condition
       B: real Zeroth + real FLEURS T + fakes in the Zeroth condition
       C: real Zeroth + real FLEURS T + fakes in the Zeroth condition + fakes in the FLEURS T condition
FLEURS dev is split by sentence into T (training) and V (threshold), re-drawn per seed.
Threshold R1 = EER point on dev between real and training-generator fakes, taken from the same
conditions the arm trained on.  Rates are measured on eval (Zeroth eval, FLEURS test).

  python scripts/run_two_corpus.py --data_dir kdf_data            # eval, once
  python scripts/run_two_corpus.py --data_dir kdf_data --smoke    # code check only: measures on the dev rows used for the threshold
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

ARMS = ["A", "B", "C"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--scores_dir", default=None, help="fine-tuned detector: read <scores_dir>[_B|_C]/scores_<fold>_s<seed>.csv "
                    "(scripts/run_finetune.py --arm) instead of fitting on frozen features; writes two_corpus_ft_eval.json")
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    ms = "dev" if a.smoke else "eval"
    P = [r for r in read_csv(os.path.join(D, "protocol.csv")) if r["rendering"] == "c0"]
    PF = [r for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["rendering"] == "c0"]
    FK = read_csv(os.path.join(D, "protocol_fleurs_fake.csv"))
    feats = {}
    for n in {"train", "dev", ms, "fleurs_dev", f"fleurs_{ms}", "fleurs_fake_dev", f"fleurs_fake_{ms}"}:
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{n}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    X = lambda rows: np.stack([feats[r["utt_id"]] for r in rows])
    sel = lambda rows, split, sy=None: [r for r in rows if r["split"] == split and (sy is None or r["system"] == sy)]
    tr, dev = sel(P, "train"), sel(P, "dev")
    gens = sorted({r["system"] for r in tr} - {"human"})
    spk_all, fl_sent = sorted({r["speaker"] for r in tr}), sorted({r["speaker"] for r in sel(PF, "dev")})
    folds = [("all", gens)] + [(f"without_{g}", [x for x in gens if x != g]) for g in gens]
    out = {}
    for label, seen in folds:
        for arm in ARMS:
            acc = {}
            for seed in a.seeds:
                rng = np.random.default_rng(seed)
                keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
                T = set(np.random.default_rng(seed).permutation(fl_sent)[: len(fl_sent) // 2])
                fl_real_T = [r for r in sel(PF, "dev") if r["speaker"] in T]
                fl_real_V = [r for r in sel(PF, "dev") if r["speaker"] not in T]
                fl_fake = lambda part, g: [r for r in sel(FK, "dev", g + "_fleurs") if (r["speaker"] in T) == (part == "T")]
                neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"] + (fl_real_T if arm != "A" else [])
                pos = [r for r in tr if r["speaker"] in keep and r["system"] in seen]
                if arm == "C":
                    pos = pos + sum([fl_fake("T", g) for g in seen], [])
                if a.scores_dir:
                    S = {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(
                        ROOT, a.scores_dir + ("" if arm == "A" else "_" + arm), f"scores_{label}_s{seed}.csv"))}
                    sc = lambda rows: np.array([S[r["utt_id"]] for r in rows])
                else:
                    m = LogReg().fit(np.concatenate([X(neg), X(pos)]), np.r_[np.zeros(len(neg)), np.ones(len(pos))])
                    sc = lambda rows: m.decision_function(X(rows))
                thr_real = sel(dev, "dev", "human") + (fl_real_V if arm != "A" else [])
                thr_fake = sum([sel(dev, "dev", g) for g in seen], []) + (sum([fl_fake("V", g) for g in seen], []) if arm == "C" else [])
                tau = eer(np.r_[np.zeros(len(thr_real)), np.ones(len(thr_fake))], np.r_[sc(thr_real), sc(thr_fake)])[1]
                if a.smoke:
                    zr, fr = sel(dev, "dev", "human"), fl_real_V
                    zf = lambda g: sel(dev, "dev", g)
                    ff = lambda g: fl_fake("V", g)
                else:
                    zr, fr = sel(P, "eval", "human"), sel(PF, "eval")
                    zf = lambda g: sel(P, "eval", g)
                    ff = lambda g: sel(FK, "eval", g + "_fleurs")
                szr, sfr = sc(zr), sc(fr)
                acc.setdefault("FA_zeroth", []).append(100 * float((szr >= tau).mean()))
                acc.setdefault("FA_fleurs", []).append(100 * float((sfr >= tau).mean()))
                for g in gens:
                    for cond, real_s, rows in [("zeroth", szr, zf(g)), ("fleurs", sfr, ff(g))]:
                        s = sc(rows)
                        acc.setdefault(f"miss_{cond}_{g}", []).append(100 * float((s < tau).mean()))
                        acc.setdefault(f"eer_{cond}_{g}", []).append(
                            100 * eer(np.r_[np.zeros(len(real_s)), np.ones(len(s))], np.r_[real_s, s])[0])
                acc.setdefault("n_train", []).append(len(neg) + len(pos))
            out[f"{label}|{arm}"] = {k: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))} for k, v in acc.items()}

    v = lambda label, arm, k: out[f"{label}|{arm}"][k]["mean"]
    print(f"{'SMOKE (dev rows, not a result)' if a.smoke else 'eval'}; % mean over {len(a.seeds)} seeds; threshold rule R1")
    print("\n=== trained on all 5 generators ===")
    for cond in ["zeroth", "fleurs"]:
        print(f"\n{cond} condition: miss / EER inside the corpus")
        print(f"{'arm':5s}{'FA real':>9s}" + "".join(f"{g[:12]:>16s}" for g in gens) + f"{'mean miss':>11s}{'worst':>7s}")
        for arm in ARMS:
            mi = [v("all", arm, f"miss_{cond}_{g}") for g in gens]
            print(f"{arm:5s}{v('all', arm, 'FA_' + cond):9.1f}" + "".join(
                f"{v('all', arm, f'miss_{cond}_{g}'):9.1f} /{v('all', arm, f'eer_{cond}_{g}'):5.1f}" for g in gens) +
                f"{np.mean(mi):11.1f}{max(mi):7.1f}")
    print("\n=== one generator held out: miss / EER of the held-out generator ===")
    print(f"{'held out':16s}{'arm':5s}{'FA Zeroth':>10s}{'FA FLEURS':>10s}{'Zeroth cond.':>16s}{'FLEURS cond.':>16s}")
    for g in gens:
        for arm in ARMS:
            f = f"without_{g}"
            print(f"{g:16s}{arm:5s}{v(f, arm, 'FA_zeroth'):10.1f}{v(f, arm, 'FA_fleurs'):10.1f}"
                  f"{v(f, arm, 'miss_zeroth_' + g):9.1f} /{v(f, arm, 'eer_zeroth_' + g):5.1f}"
                  f"{v(f, arm, 'miss_fleurs_' + g):9.1f} /{v(f, arm, 'eer_fleurs_' + g):5.1f}")
    if not a.smoke:
        op = os.path.join(ROOT, "results", "two_corpus_ft_eval.json" if a.scores_dir else "two_corpus_eval.json")
        json.dump({"generators": gens, "arms": ARMS, "folds": out}, open(op, "w", encoding="utf-8"), indent=1)
        print(f"-> {op}")


if __name__ == "__main__":
    main()
