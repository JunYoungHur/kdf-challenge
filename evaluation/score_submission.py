"""Score a submission on the public evaluation set (kdf_eval_v2/) alone.

Needs only kdf_eval_v2/protocol_eval.csv and the submitted scores: no training data, no features, no dev audio.
Scores: higher = more likely generated.  The threshold is part of the submission.  It has to be fixed before
the evaluation set is scored (the baselines use rule R1: the equal-error point between dev real speech and the
dev fakes of the training generators).  Nothing is tuned on the evaluation set here.

Leave-one-out protocol (ranked track), one file per training condition and seed:

  DIR/scores_<fold>_s<seed>.csv     utt_id,score        fold = all | without_<generator>
  DIR/thresholds.csv                fold,seed,threshold
  python evaluation/score_submission.py --scores_dir DIR

One model for every condition (for example a public detector used as shipped):

  python evaluation/score_submission.py --scores my_scores.csv --threshold 0.5

Rank value = mean over the five held-out generators g of

  (miss of g inside Zeroth + false alarm of Zeroth real + miss of g inside FLEURS + false alarm of FLEURS real) / 4

measured with the model that did not train on g (fold without_<g>).  Real and fake are always compared inside
one corpus, so a constant output, a corpus-only classifier and random scores all get 50.  Lower is better.
The interval is a group bootstrap (Zeroth speakers, FLEURS sentences), the same draws as scripts/run_board.py.

  python evaluation/score_submission.py --scores_dir results/ft --limit 20     # code check on 20 files per cell, not a result
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluation.metrics import eer  # noqa: E402


def read_scores(path, col):
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and "utt_id" in rows[0] and col in rows[0], f"{path}: need the columns utt_id and {col}"
    return {r["utt_id"]: float(r[col]) for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=os.path.join(ROOT, "kdf_eval_v2", "protocol_eval.csv"))
    ap.add_argument("--scores_dir", help="leave-one-out submission: scores_<fold>_s<seed>.csv and thresholds.csv")
    ap.add_argument("--thresholds", help="csv with fold,seed,threshold (default: <scores_dir>/thresholds.csv)")
    ap.add_argument("--scores", help="one csv scored by one model, used for every condition")
    ap.add_argument("--threshold", type=float, help="fixed threshold for --scores, or for every file of --scores_dir")
    ap.add_argument("--score_col", default="score")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026, help="seed of the bootstrap draws")
    ap.add_argument("--limit", type=int, default=0, help="code check: first N files of every cell")
    ap.add_argument("--out", help="write the result as json")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert bool(a.scores_dir) != bool(a.scores), "give exactly one of --scores_dir and --scores"

    with open(a.protocol, encoding="utf-8", newline="") as fh:
        P = list(csv.DictReader(fh))
    gens = sorted({r["system"] for r in P if r["label"] == "generated"})
    cells = {}                                               # (corpus, system) -> rows
    for r in P:
        cells.setdefault((r["corpus"], r["system"]), []).append(r)
    if a.limit:
        cells = {k: v[: a.limit] for k, v in cells.items()}
    corpora = ["zeroth", "fleurs"]
    need = [r["utt_id"] for rows in cells.values() for r in rows]
    groups = {c: {s: i for i, s in enumerate(sorted({r["speaker"] for r in P if r["corpus"] == c}))} for c in corpora}
    rng = np.random.default_rng(a.seed)                      # Zeroth first, then FLEURS: the order of run_board.py
    draws = {c: rng.multinomial(len(groups[c]), np.full(len(groups[c]), 1 / len(groups[c])), size=a.n_boot).astype(float)
             for c in corpora}

    folds = ["all"] + [f"without_{g}" for g in gens]
    if a.scores:                                             # one model: the same scores stand in for every condition
        assert a.threshold is not None, "--scores needs --threshold"
        S = read_scores(a.scores, a.score_col)
        runs = {f: {0: (S, a.threshold)} for f in folds}
    else:
        thr = {}
        tp = a.thresholds or os.path.join(a.scores_dir, "thresholds.csv")
        if a.threshold is None:
            assert os.path.exists(tp), (f"{tp} not found. Give the thresholds you fixed before scoring eval "
                                        "(csv with fold,seed,threshold) or one --threshold for every file.")
            with open(tp, encoding="utf-8", newline="") as fh:
                thr = {(r["fold"], int(r["seed"])): float(r["threshold"]) for r in csv.DictReader(fh)}
        runs = {}
        for path in sorted(glob.glob(os.path.join(a.scores_dir, "scores_*_s*.csv"))):
            m = re.fullmatch(r"scores_(.+)_s(\d+)\.csv", os.path.basename(path))
            fold, seed = m.group(1), int(m.group(2))
            if fold not in folds:
                continue
            tau = a.threshold if a.threshold is not None else thr.get((fold, seed))
            assert tau is not None, f"no threshold for fold {fold}, seed {seed} in {tp}"
            runs.setdefault(fold, {})[seed] = (read_scores(path, a.score_col), tau)
        assert runs, f"no scores_<fold>_s<seed>.csv in {a.scores_dir}"

    R = {"protocol": os.path.relpath(a.protocol, ROOT).replace("\\", "/"), "n_files": len(need), "limit": a.limit,
         "generators": gens, "folds": {}}
    rep = {}                                                 # fold -> cell -> bootstrap replicates of the error rate
    for fold, by_seed in runs.items():
        acc, errs = {}, {}
        for seed, (S, tau) in sorted(by_seed.items()):
            missing = [u for u in need if u not in S]
            assert not missing, f"fold {fold}, seed {seed}: {len(missing)} files of the protocol have no score, e.g. {missing[:3]}"
            for (c, s_), rows in cells.items():
                v = np.array([S[r["utt_id"]] for r in rows])
                e = (v >= tau) if s_ == "human" else (v < tau)          # real: false alarm.  generated: miss
                acc.setdefault((c, s_), []).append(100 * float(e.mean()))
                errs.setdefault((c, s_), []).append(e.astype(float))
            for c in corpora:
                neg = np.array([S[r["utt_id"]] for r in cells[(c, "human")]])
                for g in gens:
                    pos = np.array([S[r["utt_id"]] for r in cells[(c, g)]])
                    acc.setdefault((c, "eer_" + g), []).append(100 * eer(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])[0])
        rep[fold] = {}
        for (c, s_), e in errs.items():
            gi = np.array([groups[c][r["speaker"]] for r in cells[(c, s_)]])
            num = np.bincount(gi, weights=np.mean(e, 0), minlength=len(groups[c]))
            den = np.bincount(gi, minlength=len(groups[c])).astype(float)
            rep[fold][(c, s_)] = 100 * (draws[c] @ num) / np.maximum(draws[c] @ den, 1.0)
        R["folds"][fold] = {"seeds": sorted(by_seed), "threshold": [by_seed[s][1] for s in sorted(by_seed)],
                            "rate": {f"{c}/{s_}": float(np.mean(v)) for (c, s_), v in acc.items()}}
        R["folds"][fold]["_per_seed"] = {f"{c}/{s_}": v for (c, s_), v in acc.items()}

    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    held = [g for g in gens if f"without_{g}" in runs]
    print(f"protocol {R['protocol']}: {len(need)} files" + (f"  (--limit {a.limit}: code check, not a result)" if a.limit else ""))
    if len(held) == len(gens):
        per, reps = {}, []
        for g in gens:
            f_ = f"without_{g}"
            ps = R["folds"][f_]["_per_seed"]
            w = (np.array(ps[f"zeroth/{g}"]) + np.array(ps["zeroth/human"]) + np.array(ps[f"fleurs/{g}"]) + np.array(ps["fleurs/human"])) / 4
            r_ = (rep[f_][("zeroth", g)] + rep[f_][("zeroth", "human")] + rep[f_][("fleurs", g)] + rep[f_][("fleurs", "human")]) / 4
            reps.append(r_)
            rate = R["folds"][f_]["rate"]
            per[g] = {"balanced_within": float(w.mean()), "balanced_within_ci": ci(r_), "_seed": w,
                      "miss_zeroth": rate[f"zeroth/{g}"], "fa_zeroth": rate["zeroth/human"],
                      "miss_fleurs": rate[f"fleurs/{g}"], "fa_fleurs": rate["fleurs/human"],
                      "eer_zeroth": rate[f"zeroth/eer_{g}"], "eer_fleurs": rate[f"fleurs/eer_{g}"]}
        seedwise = np.mean([per[g].pop("_seed") for g in gens], 0)
        worst = max(gens, key=lambda g: per[g]["balanced_within"])
        R["rank_value"] = {"mean": float(seedwise.mean()), "min": float(seedwise.min()), "max": float(seedwise.max()),
                           "ci95": ci(np.mean(reps, 0)), "worst_generator": worst, "worst": per[worst]["balanced_within"],
                           "inside_zeroth": float(np.mean([(per[g]["miss_zeroth"] + per[g]["fa_zeroth"]) / 2 for g in gens])),
                           "inside_fleurs": float(np.mean([(per[g]["miss_fleurs"] + per[g]["fa_fleurs"]) / 2 for g in gens]))}
        R["per_held_out_generator"] = per
        v = R["rank_value"]
        print(f"\nrank value {v['mean']:.1f}   95% interval {v['ci95'][0]:.1f}~{v['ci95'][1]:.1f}   "
              f"seeds {v['min']:.1f}~{v['max']:.1f}   (50 = chance, lower is better)")
        print(f"inside Zeroth {v['inside_zeroth']:.1f}   inside FLEURS {v['inside_fleurs']:.1f}   worst {v['worst']:.1f} ({worst})\n")
        print(f"{'held-out generator':20s} {'balanced':>9s} {'miss Z':>7s} {'FA Z':>6s} {'miss F':>7s} {'FA F':>6s} {'EER Z':>6s} {'EER F':>6s}")
        for g in gens:
            p = per[g]
            print(f"{g:20s} {p['balanced_within']:9.1f} {p['miss_zeroth']:7.1f} {p['fa_zeroth']:6.1f} {p['miss_fleurs']:7.1f} "
                  f"{p['fa_fleurs']:6.1f} {p['eer_zeroth']:6.1f} {p['eer_fleurs']:6.1f}")
    else:
        print("\nrank value not computed: it needs the five folds without_<generator>; found " + ", ".join(sorted(runs)))
    if "all" in runs:
        rate = R["folds"]["all"]["rate"]
        print("\nmodel trained on every generator (fold all), %:")
        for c in corpora:
            print(f"  {c:7s} false alarm of real {rate[f'{c}/human']:5.1f}   miss " + "  ".join(f"{g} {rate[f'{c}/{g}']:.1f}" for g in gens))
    for f_ in R["folds"].values():
        f_.pop("_per_seed")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(R, fh, indent=1, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
