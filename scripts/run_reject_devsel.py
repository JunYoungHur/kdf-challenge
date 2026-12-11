"""Choose the reject-score setting on dev only, then measure it on eval (docs/EVAL_PLAN_AUX.md, section 6).

Per outer fold (generator g left out), per feature space:
  inner step   leave one more training generator h out, fit the reject scores on the remaining three (seed 2026),
               criterion = AUROC(FLEURS dev real = negative, dev fakes of h = positive), averaged over the four h
  choice       the candidate (maha shrink 0.01/0.1/0.5/1.0, knn k 1/5/10/50) with the largest criterion; quantile fixed at 0.95
  eval         the chosen setting, fitted on the four training generators (3 seeds), same quantities as run_reject_sens.py
Nothing of g, X1 or X2 is used for the choice.

  python scripts/run_reject_devsel.py --data_dir kdf_data            # eval, once
  python scripts/run_reject_devsel.py --data_dir kdf_data --smoke    # code check on dev rows, not a result
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv  # noqa: E402
from evaluation.metrics import auroc  # noqa: E402
from models.ood_scores import Mahalanobis  # noqa: E402
from run_board import Data  # noqa: E402
from run_reject_sens import FEATS, KS, SHRINK, knn_scores  # noqa: E402

Q = 0.95
CAND = [("maha", 0.1), ("knn", 10)] + [("maha", s) for s in SHRINK if s != 0.1] + [("knn", k) for k in KS if k != 10]   # base settings first: ties go to them
CORP = ["fleurs", "x1", "x2"]


def scores(d, F, Xte, seen, seed, cands):
    neg, pos = d.train_rows(seen, seed)
    Xtr = np.stack([F[r["utt_id"]] for r in neg + pos]).astype(np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1) + 1e-8
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    labels = [r["system"] for r in neg + pos]
    out = {}
    ks = [int(p) for s, p in cands if s == "knn"]
    if ks:
        out.update({("knn", k): v for k, v in knn_scores(Ztr, Zte, ks).items()})
    for s, p in cands:
        if s == "maha":
            out[("maha", p)] = Mahalanobis(p).fit(Ztr, labels).score(Zte)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    folds = [f for f in d.folds if f[0] != "all"]
    if a.smoke:
        a.seeds, folds = a.seeds[:1], [f for f in folds if f[0] in ("without_qwen3_tts", "without_knnvc")]
        ext = [dict(r, system="human_slr97" if i % 2 else "human_minds14") for i, r in enumerate(d.cells[("human_fleurs", "c0")])]
    else:
        ext = read_csv(os.path.join(d.D, "protocol_ext.csv"))
    rows, seen_id = [], set()
    for r in d.te + ext:
        if r["utt_id"] not in seen_id:
            seen_id.add(r["utt_id"])
            rows.append(r)
    ids = [r["utt_id"] for r in rows]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = lambda rs: np.array([pos_of[r["utt_id"]] for r in rs])
    cell = lambda s_: ix(d.cells[(s_, "c0")])
    devc = lambda s_: ix([r for r in d.dev if r["system"] == s_ and r["rendering"] == "c0"])
    fdev = ix(d.fdev_real)
    real_new = {"fleurs": cell("human_fleurs"), "x1": ix([r for r in ext if r["system"] == "human_slr97"]),
                "x2": ix([r for r in ext if r["system"] == "human_minds14"])}
    au = lambda o, n_, p_: 100 * auroc(np.r_[np.zeros(len(n_)), np.ones(len(p_))], np.r_[o[n_], o[p_]])
    R = {}
    for feat in FEATS:
        F = d.load_feats(feat)
        if not a.smoke:
            z = np.load(os.path.join(d.D, "feats", f"{feat}_ext_eval.npz"), allow_pickle=True)
            F.update(dict(zip(z["utt_id"], z["X"])))
        Xte = np.stack([F[u] for u in ids]).astype(np.float64)
        for fold, seen in folds:
            g = fold[len("without_"):]
            crit = {c: [] for c in CAND}
            for h in seen:                                             # dev only
                sc = scores(d, F, Xte, [x for x in seen if x != h], a.seeds[0], CAND)
                for c in CAND:
                    crit[c].append(au(sc[c], fdev, devc(h)))
            crit = {c: float(np.mean(v)) for c, v in crit.items()}
            best = max(CAND, key=lambda c: crit[c])                    # first maximum in CAND order
            known = np.concatenate([cell("human")] + [cell(x) for x in seen])
            known_dev = np.concatenate([devc("human")] + [devc(x) for x in seen])
            new_fake = cell(g)
            acc = {}
            for seed in a.seeds:                                       # eval, chosen setting only
                o = scores(d, F, Xte, seen, seed, [best])[best]
                tq = float(np.quantile(o[known_dev], Q))
                rec = {"reject_known": 100 * float((o[known] >= tq).mean()), "reject_new_fake": 100 * float((o[new_fake] >= tq).mean()),
                       "auroc_known_vs_new_fake": au(o, known, new_fake)}
                for c, v in real_new.items():
                    rec[f"reject_{c}"] = 100 * float((o[v] >= tq).mean())
                    rec[f"auroc_{c}_vs_new_fake"] = au(o, v, new_fake)
                for k, v in rec.items():
                    acc.setdefault(k, []).append(v)
            R.setdefault(feat, {})[g] = {"chosen": {"score": best[0], "param": best[1], "q": Q},
                                         "dev_criterion": {f"{s}|{p:g}": v for (s, p), v in crit.items()},
                                         "eval": {k: float(np.mean(v)) for k, v in acc.items()}}
            print(f"  {feat:12s} {fold:22s} chose {best[0]} {best[1]:g}  {time.time() - t0:.0f}s", flush=True)

    G = [f[0][len("without_"):] for f in folds]
    QW = "qwen3_tts"
    ev = lambda feat, g: R[feat][g]["eval"]
    pred = {}
    if QW in G:
        e = ev("xlsr300m", QW)
        pred["DS1"] = {"auroc_x1": e["auroc_x1_vs_new_fake"], "auroc_x2": e["auroc_x2_vs_new_fake"],
                       "holds": e["auroc_x1_vs_new_fake"] < 50 and e["auroc_x2_vs_new_fake"] < 50}
        e = ev("niimms300m", QW)
        works = e["reject_new_fake"] >= 50 and e["reject_x1"] <= 50 and e["reject_x2"] <= 50
        pred["DS2"] = {"chosen": R["niimms300m"][QW]["chosen"], "reject_new_fake": e["reject_new_fake"], "reject_x1": e["reject_x1"],
                       "reject_x2": e["reject_x2"], "holds": not works}
    n_over = [g for g in G if ev("niimms300m", g)["auroc_x1_vs_new_fake"] > 50 and ev("niimms300m", g)["auroc_x2_vs_new_fake"] > 50]
    pred["DS3"] = {"folds_over_50": n_over, "holds": len(n_over) <= 2}

    L = []
    P = lambda s="": L.append(s)
    P(f"{'SMOKE: dev rows, one seed, two folds, X1/X2 replaced by halves of FLEURS dev. NOT A RESULT' if a.smoke else 'eval'}; setting chosen on dev per fold; quantile {Q}; values in %")
    for feat in R:
        P(f"\n=== features: {FEATS[feat]} ===")
        P(f"{'held-out':14s}{'chosen':>12s}{'dev crit.':>10s} |{'known':>6s}{'FLEURS':>8s}{'X1':>7s}{'X2':>7s}{'new fake':>10s} | AUROC real vs new fake FLEURS / X1 / X2 | known vs new fake")
        for g in G:
            r, e = R[feat][g], R[feat][g]["eval"]
            ch = f"{r['chosen']['score']} {r['chosen']['param']:g}"
            P(f"{g:14s}{ch:>12s}{max(r['dev_criterion'].values()):10.1f} |{e['reject_known']:6.1f}{e['reject_fleurs']:8.1f}{e['reject_x1']:7.1f}{e['reject_x2']:7.1f}{e['reject_new_fake']:10.1f} |"
              f"      {e['auroc_fleurs_vs_new_fake']:5.1f} / {e['auroc_x1_vs_new_fake']:5.1f} / {e['auroc_x2_vs_new_fake']:5.1f}          |{e['auroc_known_vs_new_fake']:6.1f}")
        P("   dev criterion per candidate (mean over inner held-out generators):")
        for g in G:
            P(f"   {g:14s}" + "  ".join(f"{k} {v:.1f}" for k, v in R[feat][g]["dev_criterion"].items()))
    P("\n=== predictions (docs/EVAL_PLAN_AUX.md, section 6) ===")
    for k, v in pred.items():
        P(f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}  {json.dumps({a_: b_ for a_, b_ in v.items() if a_ != 'holds'})}")
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_AUX.md", "split": d.ms, "seeds": a.seeds, "selection_seed": a.seeds[0], "q": Q, "folds": R, "predictions": pred},
              open(os.path.join(ROOT, "results", f"reject_devsel_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"reject_devsel_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/reject_devsel_{tag}.json, results/reject_devsel_{tag}.txt  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
