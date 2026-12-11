"""Evaluation-only generators scored with the unchanged leaderboard systems (docs/EVAL_PLAN_NEWGEN.md).

Models: trained on all five generators (fold "all"), threshold rule R1 (dev) or the model's own decision.
Nothing is fitted or tuned on the new generators.  Per new generator and condition (inside Zeroth, inside
FLEURS): miss rate at the fixed threshold with a bootstrap interval (Zeroth speakers / FLEURS sentences),
false alarm of the corpus' real speech, their mean (balanced error inside the condition), EER, minDCF.
Reject scores on B1 features (shrink 0.1, k 10, quantile 0.95): share rejected of the new fakes and of
FLEURS / X1 / X2 real speech, AUROC real of a new corpus (negative) vs new fake (positive).
B2 and B2-C are not scored: their fine-tuned weights were not kept.

  python scripts/run_newgen.py --data_dir kdf_data            # eval, once
  python scripts/run_newgen.py --data_dir kdf_data --smoke    # code check on dev rows with stand-ins, not a result
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import STAT_FIELDS, read_csv  # noqa: E402
from evaluation.metrics import auroc, eer  # noqa: E402
from models.ood_scores import KNN, Mahalanobis  # noqa: E402
from run_arms import LogReg  # noqa: E402
from run_board import Data, lr_scorer  # noqa: E402
from run_board_aux import min_dcf  # noqa: E402

NEW = ["supertonic3", "chatterbox"]
LABEL = {"b0": "B0 file statistics only + LR", "aasist_asis": "Z1a AASIST, as shipped", "aasist_cal": "Z1b AASIST, dev threshold",
         "b1": "B1 frozen XLS-R + LR", "b1_C": "B1-C two-corpus training", "nii_asis": "Z2a NII MMS-300M, as shipped",
         "nii_cal": "Z2b NII MMS-300M, dev threshold", "b3": "B3 frozen NII MMS-300M feats + LR"}
SCORES = ["maha", "knn", "conf"]


def st(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--b3_feat", default="niimms300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--aasist_scores", default="results/scores_aasist_all.csv")
    ap.add_argument("--aasist_new", default="results/scores_aasist_newgen.csv")
    ap.add_argument("--nii_scores", default="results/scores_nii_mms300m.csv")
    ap.add_argument("--nii_new", default="results/scores_nii_newgen.csv")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    csvd = lambda p, col: {r["utt_id"]: float(r[col]) for r in read_csv(os.path.join(ROOT, p))}
    npz = lambda tag, part: dict(zip(*[np.load(os.path.join(d.D, "feats", f"{tag}_{part}.npz"), allow_pickle=True)[k] for k in ("utt_id", "X")]))
    F, F3 = d.load_feats(a.feat), d.load_feats(a.b3_feat)
    A_s, A_m, N = csvd(a.aasist_scores, "score"), csvd(a.aasist_scores, "margin"), csvd(a.nii_scores, "score")
    if a.smoke:      # stand-ins: two known generators play the new ones, halves of FLEURS dev real play X1 and X2
        a.seeds, a.n_boot = a.seeds[:1], 50
        stand = {"supertonic3": "mms_tts_kor", "chatterbox": "xtts_v2"}
        cells = {n + sfx: d.cells[(stand[n] + sfx, "c0")] for n in NEW for sfx in ("", "_fleurs")}
        fr = d.cells[("human_fleurs", "c0")]
        ext = [dict(r, system="human_slr97" if i % 2 else "human_minds14") for i, r in enumerate(fr)]
    else:
        new = read_csv(os.path.join(d.D, "protocol_newgen.csv"))
        ext = read_csv(os.path.join(d.D, "protocol_ext.csv"))
        d.te = d.te + new + ext                              # before the scorers are built: they score every row of d.te
        F.update(npz(a.feat, "newgen_eval")), F3.update(npz(a.b3_feat, "newgen_eval"))
        F.update(npz(a.feat, "ext_eval")), F3.update(npz(a.b3_feat, "ext_eval"))
        A_s.update(csvd(a.aasist_new, "score")), A_m.update(csvd(a.aasist_new, "margin")), N.update(csvd(a.nii_new, "score"))
        for u in (r["utt_id"] for r in ext):                 # extra-corpus real rows are used by the reject scores only;
            A_s.setdefault(u, float("nan")), A_m.setdefault(u, float("nan")), N.setdefault(u, float("nan"))   # no detector cell reads them
        cells = {}
        for r in new:
            cells.setdefault(r["system"], []).append(r)
        assert set(cells) == {n + sfx for n in NEW for sfx in ("", "_fleurs")}, sorted(cells)
    ids = [r["utt_id"] for r in d.te]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = lambda rows: np.array([pos_of[r["utt_id"]] for r in rows])
    real = {"zeroth": d.cells[("human", "c0")], "fleurs": d.cells[("human_fleurs", "c0")]}
    cond_of = lambda cell: "fleurs" if cell.endswith("_fleurs") else "zeroth"
    G = d.gens
    stat = lambda r: np.array([float(r[k]) for k in STAT_FIELDS])
    systems = {"b0": ("A", a.seeds, lr_scorer(d, stat, "A")),
               "aasist_asis": ("A", [0], lambda f, s, sd: (A_m, 0.0)), "aasist_cal": ("A", [0], lambda f, s, sd: (A_s, None)),
               "b1": ("A", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "A")),
               "b1_C": ("C", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "C")),
               "nii_asis": ("A", [0], lambda f, s, sd: (N, 0.0)), "nii_cal": ("A", [0], lambda f, s, sd: (N, None)),
               "b3": ("A", a.seeds, lr_scorer(d, lambda r: F3[r["utt_id"]], "A"))}
    rng = np.random.default_rng(2026)
    grp_ix, draws = {}, {}
    for c, rows in cells.items():                            # group bootstrap: Zeroth speakers, FLEURS sentences
        gs = sorted({r["speaker"] for r in rows})
        grp_ix[c] = np.array([gs.index(r["speaker"]) for r in rows])
        draws[c] = rng.multinomial(len(gs), np.full(len(gs), 1 / len(gs)), size=a.n_boot).astype(float)

    R = {}
    for name, (arm, seeds, run) in systems.items():
        acc, errs = {}, {}
        for seed in seeds:
            S, fixed = run("all", G, seed)
            assert all(u in S for u in ids), f"{name}: scores do not cover every file"
            tau = d.tau_r1(S, G, seed, arm) if fixed is None else fixed
            s = np.array([S[u] for u in ids])
            fa = {c: 100 * float((s[ix(rows)] >= tau).mean()) for c, rows in real.items()}
            for c, rows in cells.items():
                neg, pos = s[ix(real[cond_of(c)])], s[ix(rows)]
                e = (pos < tau).astype(float)
                rec = {"miss": 100 * e.mean(), "fa_real": fa[cond_of(c)], "balanced": (100 * e.mean() + fa[cond_of(c)]) / 2,
                       "eer": 100 * eer(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])[0], "min_dcf": min_dcf(neg, pos)}
                for k, v in rec.items():
                    acc.setdefault(c, {}).setdefault(k, []).append(v)
                errs.setdefault(c, []).append(e)
        R[name] = {"label": LABEL[name], "arm": arm, "cells": {}}
        for c in cells:
            e = np.mean(errs[c], 0)
            num = np.stack([np.bincount(grp_ix[c], weights=e, minlength=draws[c].shape[1])])[0]
            den = np.bincount(grp_ix[c], minlength=draws[c].shape[1]).astype(float)
            rep = 100 * (draws[c] @ num) / np.maximum(draws[c] @ den, 1.0)
            R[name]["cells"][c] = {k: st(v) for k, v in acc[c].items()}
            R[name]["cells"][c]["miss_ci"] = [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))]
            R[name]["cells"][c]["n"] = len(cells[c])
        print(f"  {name} done", flush=True)

    # ---- reject scores on B1 features, model trained on all five generators ----
    Xte = np.stack([F[u] for u in ids]).astype(np.float64)
    devc = lambda s_: ix([r for r in d.dev if r["system"] == s_ and r["rendering"] == "c0"])
    known_dev = np.concatenate([devc("human")] + [devc(g) for g in G])
    groups = {"known": np.concatenate([ix(d.cells[("human", "c0")])] + [ix(d.cells[(g, "c0")]) for g in G]),
              "fleurs_real": ix(real["fleurs"]), "x1_real": ix([r for r in ext if r["system"] == "human_slr97"]),
              "x2_real": ix([r for r in ext if r["system"] == "human_minds14"])}
    groups.update({c: ix(rows) for c, rows in cells.items()})
    rj = {}
    for seed in a.seeds:
        neg, pos = d.train_rows(G, seed)
        Xtr = np.stack([F[r["utt_id"]] for r in neg + pos]).astype(np.float64)
        m = LogReg().fit(Xtr, np.r_[np.zeros(len(neg)), np.ones(len(pos))])
        s = m.decision_function(Xte)
        tau = d.tau_r1(dict(zip(ids, s)), G, seed)
        mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1) + 1e-8
        Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
        sc = {"maha": Mahalanobis(a.shrink).fit(Ztr, [r["system"] for r in neg + pos]).score(Zte),
              "knn": KNN(a.k).fit(Ztr).score(Zte), "conf": -np.abs(s - tau)}
        for n_, o in sc.items():
            tq = float(np.quantile(o[known_dev], a.q))
            for g_, i_ in groups.items():
                rj.setdefault(n_, {}).setdefault(f"reject/{g_}", []).append(100 * float((o[i_] >= tq).mean()))
            for c in cells:
                for rc in ("fleurs_real", "x1_real", "x2_real"):
                    n_i, p_i = groups[rc], groups[c]
                    rj[n_].setdefault(f"auroc/{rc}_vs_{c}", []).append(
                        100 * auroc(np.r_[np.zeros(len(n_i)), np.ones(len(p_i))], np.r_[o[n_i], o[p_i]]))
    RJ = {n_: {k: float(np.mean(v)) for k, v in dct.items()} for n_, dct in rj.items()}

    cell = lambda name, c, k: R[name]["cells"][c][k]["mean"]
    pred = {
        "NG1": {"b1_miss_zeroth": {n: cell("b1", n, "miss") for n in NEW}, "holds": any(cell("b1", n, "miss") >= 50 for n in NEW)},
        "NG2": {"b1_miss": {n: [cell("b1", n, "miss"), cell("b1", n + "_fleurs", "miss")] for n in NEW},
                "holds": all(cell("b1", n + "_fleurs", "miss") < cell("b1", n, "miss") for n in NEW)},
        "NG3": {"b1_C_miss_fleurs": {n: cell("b1_C", n + "_fleurs", "miss") for n in NEW},
                "holds": any(cell("b1_C", n + "_fleurs", "miss") >= 50 for n in NEW)},
        "NG4": {"miss_zeroth": {n: {"nii_asis": cell("nii_asis", n, "miss"), "b1": cell("b1", n, "miss")} for n in NEW},
                "holds": all(cell("nii_asis", n, "miss") < cell("b1", n, "miss") for n in NEW)},
        "NG5": {"balanced": {z: {c: cell(z, c, "balanced") for c in cells} for z in ("aasist_asis", "aasist_cal")},
                "holds": all(cell(z, c, "balanced") >= 40 for z in ("aasist_asis", "aasist_cal") for c in cells)},
        "NG6": {"maha_reject": {k: RJ["maha"][f"reject/{k}"] for k in [*NEW, "x1_real", "x2_real"]},
                "holds": all(RJ["maha"][f"reject/{n}"] < min(RJ["maha"]["reject/x1_real"], RJ["maha"]["reject/x2_real"]) for n in NEW)},
        "NG7": {"maha_auroc": {n: [RJ["maha"][f"auroc/x1_real_vs_{n}"], RJ["maha"][f"auroc/x2_real_vs_{n}"]] for n in NEW},
                "holds": all(RJ["maha"][f"auroc/{rc}_vs_{n}"] < 50 for n in NEW for rc in ("x1_real", "x2_real"))}}

    L = []
    P = lambda s="": L.append(s)
    P(f"{'SMOKE: dev rows, one seed, known generators stand in for the new ones. NOT A RESULT' if a.smoke else 'eval'}; "
      f"models trained on all five generators; values in %, mean over seeds")
    for c in cells:
        P(f"\n=== {c} (n = {len(cells[c])}), real speech of the same corpus as the negative class ===")
        P(f"{'system':36s}{'miss':>7s}{'95% interval':>16s}{'FA real':>9s}{'balanced':>10s}{'EER':>7s}{'minDCF':>8s}")
        for name in systems:
            v = R[name]["cells"][c]
            P(f"{LABEL[name]:36s}{v['miss']['mean']:7.1f}   [{v['miss_ci'][0]:5.1f}, {v['miss_ci'][1]:5.1f}]{v['fa_real']['mean']:9.1f}"
              f"{v['balanced']['mean']:10.1f}{v['eer']['mean']:7.1f}{v['min_dcf']['mean']:8.2f}")
    P(f"\n=== reject scores, B1 features, shrink {a.shrink}, k {a.k}, quantile {a.q}: share rejected (%) ===")
    P(f"{'group':24s}" + "".join(f"{n_:>8s}" for n_ in SCORES))
    for g_ in groups:
        P(f"{g_:24s}" + "".join(f"{RJ[n_][f'reject/{g_}']:8.1f}" for n_ in SCORES))
    P("\nAUROC real of a new corpus (negative) vs new fake (positive); below 50 = the real speech is farther from the training data")
    for c in cells:
        for rc in ("fleurs_real", "x1_real", "x2_real"):
            P(f"{rc + ' vs ' + c:40s}" + "".join(f"{RJ[n_][f'auroc/{rc}_vs_{c}']:8.1f}" for n_ in SCORES))
    P("\n=== predictions (docs/EVAL_PLAN_NEWGEN.md) ===")
    for k, v in pred.items():
        P(f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}  {json.dumps({a_: b_ for a_, b_ in v.items() if a_ != 'holds'})}")
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_NEWGEN.md", "split": d.ms, "seeds": a.seeds, "n_boot": a.n_boot, "new_generators": NEW,
               "not_run": ["b2", "b2_C"], "systems": R, "reject": {"settings": {"shrink": a.shrink, "k": a.k, "q": a.q}, "scores": RJ},
               "predictions": pred}, open(os.path.join(ROOT, "results", f"newgen_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"newgen_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/newgen_{tag}.json, results/newgen_{tag}.txt")


if __name__ == "__main__":
    main()
