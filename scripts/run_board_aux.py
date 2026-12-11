"""Supplementary columns for the leaderboard (docs/EVAL_PLAN_AUX.md, sections 1 and 2).

Same systems, folds, seeds and thresholds as run_board.py.  The rank value is not changed.
  minDCF   ASVspoof 5 Track 1 cost (Cmiss 1, Cfa 10, prior of spoof 0.05, beta = 1.9), threshold re-chosen on the cell
  DCF@R1   the same cost at our dev threshold (not ASVspoof's actDCF, which uses the Bayes threshold on LLR scores)
  Cllr     ASVspoof 5 eq. 3 with (score - threshold) read as a log-likelihood ratio; no slope calibration
Scores here: higher = generated.  DCF(t) = beta * P(real flagged) + P(fake passed); pass-everything = 1.0.
Every value is computed inside a corpus (Zeroth: real vs held-out g; FLEURS: real vs g_fleurs), then
averaged over the two corpora and the five held-out generators, like the rank value.

Multiple comparisons: the 45 pairwise differences of the rank value and the 10 "differs from 50"
comparisons, with plain 95 % intervals and Bonferroni intervals (level 1 - 0.05 / 55), 20,000 draws.

  python scripts/run_board_aux.py --data_dir kdf_data            # eval, once
  python scripts/run_board_aux.py --data_dir kdf_data --smoke    # code check on dev rows, not a result
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_board import LABEL, RANKED, Data, make_systems, st  # noqa: E402

BETA = (1 / 10) * (1 - 0.05) / 0.05          # 1.9
KEYS = ["min_dcf", "dcf_r1", "cllr"]


def dcf_at(neg, pos, t):
    return BETA * float((neg >= t).mean()) + float((pos < t).mean())


def min_dcf(neg, pos):
    """Minimum over every threshold, including 'pass everything' (t above all scores)."""
    ths = np.unique(np.r_[neg, pos])
    sn, sp = np.sort(neg), np.sort(pos)
    fa = 1 - np.searchsorted(sn, ths, side="left") / len(sn)      # real with score >= t
    miss = np.searchsorted(sp, ths, side="left") / len(sp)        # fake with score < t
    return float(min((BETA * fa + miss).min(), 1.0))


def cllr(neg, pos, t):
    """llr = score - t, positive = generated.  Uninformative scores (all 0) give 1.0."""
    return float((np.logaddexp(0, neg - t).mean() + np.logaddexp(0, -(pos - t)).mean()) / (2 * np.log(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--systems", nargs="+", default=["b0", "aasist_asis", "aasist_cal", "b1", "b2", "b1_C", "b2_C",
                                                     "nii_asis", "nii_cal", "b3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--n_boot", type=int, default=20000)
    ap.add_argument("--ft_dir", default="results/ft")
    ap.add_argument("--aasist_scores", default="results/scores_aasist_all.csv")
    ap.add_argument("--nii_scores", default="results/scores_nii_mms300m.csv")
    ap.add_argument("--b3_feat", default="niimms300m")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.score_file, a.score_dir = [], []
    if a.smoke:
        a.seeds, a.n_boot = a.seeds[:1], 200
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    CZ, CF = d.boot_counts(a.n_boot)
    systems = make_systems(d, a)
    wo = lambda g: f"without_{g}"
    R, REPW = {}, {}
    for name, (arm, seeds, run) in systems.items():
        cells, reps, aux = {}, {}, {}
        for fold, seen in d.folds:
            if fold == "all":
                continue
            g = fold[len("without_"):]
            acc, errs = {}, {}
            for seed in seeds:
                S, fixed = run(fold, seen, seed)
                tau = d.tau_r1(S, seen, seed, arm) if fixed is None else fixed
                rate, err = d.measure(S, tau)
                for k in err:
                    acc.setdefault(k, []).append(rate[k])
                    errs.setdefault(k, []).append(err[k])
                sc = lambda s_: np.array([S[r["utt_id"]] for r in d.cells[(s_, "c0")]])
                for corp, real, fake in [("z", "human", g), ("f", "human_fleurs", g + "_fleurs")]:
                    neg, pos = sc(real), sc(fake)
                    for k, v in [("min_dcf", min_dcf(neg, pos)), ("dcf_r1", dcf_at(neg, pos, tau)), ("cllr", cllr(neg, pos, tau))]:
                        aux.setdefault(g, {}).setdefault(corp, {}).setdefault(k, []).append(v)
            cells[fold] = acc
            reps[fold] = {k: d.boot_rate(k, np.mean(v, 0), CZ, CF) for k, v in errs.items()}
        four = lambda x, g: (x[wo(g)][g + "/c0"] + x[wo(g)]["human/c0"] + x[wo(g)][g + "_fleurs/c0"] + x[wo(g)]["human_fleurs/c0"]) / 4
        cells = {f: {k: np.array(v) for k, v in c.items()} for f, c in cells.items()}
        REPW[name] = np.mean([four(reps, g) for g in G], 0)
        w_seed = np.stack([four(cells, g) for g in G]).mean(0)
        per_g = {g: {corp: {k: st(aux[g][corp][k]) for k in KEYS} for corp in "zf"} for g in G}
        agg = {}
        for k in KEYS:
            z = np.stack([aux[g]["z"][k] for g in G]).mean(0)          # per seed
            f_ = np.stack([aux[g]["f"][k] for g in G]).mean(0)
            agg[k] = {"within": st((z + f_) / 2), "zeroth": st(z), "fleurs": st(f_)}
        R[name] = {"label": LABEL[name], "ranked": name in RANKED, "rank_within": st(w_seed), "aux": agg, "per_generator": per_g}
        print(f"  {name:12s} done", flush=True)

    names = list(R)
    comps = [(f"{x} - {y}", REPW[x] - REPW[y], 0.0) for i, x in enumerate(names) for y in names[i + 1:]]
    comps += [(f"{x} vs 50", REPW[x], 50.0) for x in names]
    m = len(comps)
    alpha_b = 0.05 / m
    pc = lambda rep, al: [float(np.percentile(rep, 100 * al / 2)), float(np.percentile(rep, 100 * (1 - al / 2)))]
    MC = {}
    for key, rep, ref in comps:
        c95, cb = pc(rep, 0.05), pc(rep, alpha_b)
        MC[key] = {"ci95": c95, "ci_bonferroni": cb, "ref": ref,
                   "distinct_95": not (c95[0] <= ref <= c95[1]), "distinct_bonferroni": not (cb[0] <= ref <= cb[1])}

    L = []
    P = lambda s="": L.append(s)
    P(f"{'SMOKE: dev rows, one seed. NOT A RESULT' if a.smoke else 'eval'}; mean over seeds; beta = {BETA:.2f}; pass-everything: DCF 1.0, Cllr of all-zero scores 1.0")
    P("\n=== supplementary columns (within-corpus mean | Zeroth | FLEURS) ===")
    P(f"{'system':42s}{'rank value':>11s} |{'minDCF':>22s} |{'DCF@R1':>22s} |{'Cllr':>24s}")
    for n in sorted(names, key=lambda n: (not R[n]["ranked"], R[n]["rank_within"]["mean"])):
        x = R[n]["aux"]
        tri = lambda k, w=5, p=2: f"{x[k]['within']['mean']:{w}.{p}f} |{x[k]['zeroth']['mean']:{w}.{p}f} |{x[k]['fleurs']['mean']:{w}.{p}f}"
        P(f"{LABEL[n] + ('' if R[n]['ranked'] else ' (ref)'):42s}{R[n]['rank_within']['mean']:11.1f} |{tri('min_dcf'):>22s} |{tri('dcf_r1'):>22s} |{tri('cllr', 6):>24s}")
    P("\n=== per held-out generator: minDCF Zeroth / FLEURS | DCF@R1 Zeroth / FLEURS | Cllr Zeroth / FLEURS ===")
    for n in names:
        P(LABEL[n])
        for g in G:
            v = R[n]["per_generator"][g]
            P(f"   {g:14s}" + " |".join(f"{v['z'][k]['mean']:8.2f} /{v['f'][k]['mean']:8.2f}" for k in KEYS))
    P(f"\n=== multiple comparisons: {m} comparisons, {a.n_boot} bootstrap draws; plain 95 % | Bonferroni (level 1 - 0.05/{m}) ===")
    for key, v in MC.items():
        P(f"   {key:28s}[{v['ci95'][0]:6.1f}, {v['ci95'][1]:6.1f}] {'distinct' if v['distinct_95'] else 'not distinct':13s}|"
          f" [{v['ci_bonferroni'][0]:6.1f}, {v['ci_bonferroni'][1]:6.1f}] {'distinct' if v['distinct_bonferroni'] else 'not distinct'}")
    P(f"comparisons distinct at plain 95 %: {sum(v['distinct_95'] for v in MC.values())} of {m}; after Bonferroni: {sum(v['distinct_bonferroni'] for v in MC.values())} of {m}")
    if not a.smoke:
        old = json.load(open(os.path.join(ROOT, "results", "board_eval.json"), encoding="utf-8"))["systems"]
        worst = max(abs(R[n]["rank_within"]["mean"] - old[n]["board"]["rank_within"]["mean"]) for n in names)
        P(f"\ncheck: largest |difference| of rank_within to results/board_eval.json: {worst:.6f}")
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_AUX.md", "split": d.ms, "beta": BETA, "n_boot": a.n_boot, "seeds": a.seeds, "generators": G,
               "n_comparisons": m, "bonferroni_alpha": alpha_b, "systems": R, "comparisons": MC},
              open(os.path.join(ROOT, "results", f"board_aux_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"board_aux_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/board_aux_{tag}.json, results/board_aux_{tag}.txt")


if __name__ == "__main__":
    main()
