"""Does the conclusion about reject scores depend on their settings?  (docs/EVAL_PLAN_AUX.md, section 3)

Same folds, seeds, training rows, standardisation and dev reference rows as run_reject.py.  Varied:
  feature space   xlsr300m (B1), niimms300m (B3; its backbone was trained on FLEURS real speech)
  maha            covariance shrinkage 0.01, 0.1, 0.5, 1.0 (1.0 = standardised Euclidean distance)
  knn             k = 1, 5, 10, 50
  reject quantile 0.90, 0.95, 0.99 of the score on dev files of the known conditions
Measured on the five leave-one-out folds: share rejected of known files, FLEURS / X1 / X2 real speech and
the held-out generator's fakes; AUROC known vs held-out fake; AUROC real of a new corpus (negative) vs
held-out fake (positive), below 50 = the real speech is farther from the training data than the fake.

  python scripts/run_reject_sens.py --data_dir kdf_data            # eval, once
  python scripts/run_reject_sens.py --data_dir kdf_data --smoke    # code check: dev rows, one seed, two folds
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
from models.ood_scores import KNN, Mahalanobis  # noqa: E402
from run_board import Data  # noqa: E402

FEATS = {"xlsr300m": "XLS-R 300M (B1)", "niimms300m": "NII MMS-300M (B3)"}
SHRINK, KS, QS = [0.01, 0.1, 0.5, 1.0], [1, 5, 10, 50], [0.90, 0.95, 0.99]
BASE = {"maha": 0.1, "knn": 10, "q": 0.95}
CORP = ["fleurs", "x1", "x2"]


def knn_scores(Ztr, Zte, ks, chunk=2048):
    """Distance to the k-th nearest training file for several k at once (same definition as models.ood_scores.KNN)."""
    T = (Ztr / np.linalg.norm(Ztr, axis=1, keepdims=True)).astype(np.float32)
    Q = (Zte / np.linalg.norm(Zte, axis=1, keepdims=True)).astype(np.float32)
    out = {k: [] for k in ks}
    for i in range(0, len(Q), chunk):
        part = -np.partition(-(Q[i: i + chunk] @ T.T), [k - 1 for k in ks], axis=1)
        for k in ks:
            out[k].append(np.sqrt(np.maximum(2 - 2 * part[:, k - 1].astype(np.float64), 0.0)))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    folds = [f for f in d.folds if f[0] != "all"]
    if a.smoke:                                        # no extra corpora on dev: two halves of FLEURS dev stand in for X1, X2
        a.seeds, folds = a.seeds[:1], [f for f in folds if f[0] in ("without_qwen3_tts", "without_knnvc")]
        fr = d.cells[("human_fleurs", "c0")]
        ext = [dict(r, system="human_slr97" if i % 2 else "human_minds14") for i, r in enumerate(fr)]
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
    real_new = {"fleurs": cell("human_fleurs"), "x1": ix([r for r in ext if r["system"] == "human_slr97"]),
                "x2": ix([r for r in ext if r["system"] == "human_minds14"])}
    out = {}
    for feat in FEATS:
        F = d.load_feats(feat)
        if not a.smoke:
            z = np.load(os.path.join(d.D, "feats", f"{feat}_ext_eval.npz"), allow_pickle=True)
            F.update(dict(zip(z["utt_id"], z["X"])))
        Xte = np.stack([F[u] for u in ids]).astype(np.float64)
        for fold, seen in folds:
            held = fold[len("without_"):]
            known = np.concatenate([cell("human")] + [cell(g) for g in seen])
            known_dev = np.concatenate([devc("human")] + [devc(g) for g in seen])
            new_fake = cell(held)
            for seed in a.seeds:
                neg, pos = d.train_rows(seen, seed)
                Xtr = np.stack([F[r["utt_id"]] for r in neg + pos]).astype(np.float64)
                mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1) + 1e-8
                Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
                labels = [r["system"] for r in neg + pos]
                sc = {("maha", s): Mahalanobis(s).fit(Ztr, labels).score(Zte) for s in SHRINK}
                sc.update({("knn", k): v for k, v in knn_scores(Ztr, Zte, KS).items()})
                if feat == "xlsr300m" and fold == folds[0][0] and seed == a.seeds[0]:      # the multi-k routine must equal the class
                    assert np.allclose(sc[("knn", 10)], KNN(10).fit(Ztr).score(Zte), atol=1e-5)
                au = lambda o, n_, p_: 100 * auroc(np.r_[np.zeros(len(n_)), np.ones(len(p_))], np.r_[o[n_], o[p_]])
                for (score, par), o in sc.items():
                    A = {"auroc_known_vs_new_fake": au(o, known, new_fake)}
                    A.update({f"auroc_{c}_vs_new_fake": au(o, v, new_fake) for c, v in real_new.items()})
                    for q in QS:
                        tq = float(np.quantile(o[known_dev], q))
                        rec = dict(A, **{"reject/known": 100 * float((o[known] >= tq).mean()),
                                         "reject/new_fake": 100 * float((o[new_fake] >= tq).mean())})
                        rec.update({f"reject/{c}": 100 * float((o[v] >= tq).mean()) for c, v in real_new.items()})
                        for k, v in rec.items():
                            out.setdefault(feat, {}).setdefault(f"{score}|{par}|{q}", {}).setdefault(held, {}).setdefault(k, []).append(v)
            print(f"  {feat:12s} {fold:22s} done  {time.time() - t0:.0f}s", flush=True)

    Gm = [f[0][len("without_"):] for f in folds]
    S = {}
    for feat, settings in out.items():
        for key, by_g in settings.items():
            score, par, q = key.split("|")
            v = lambda g, k: float(np.mean(by_g[g][k]))
            mg = lambda k: float(np.mean([v(g, k) for g in Gm]))
            S.setdefault(feat, {})[key] = {
                "score": score, "param": float(par), "q": float(q),
                "base": float(par) == BASE[score] and float(q) == BASE["q"],
                "reject_known": mg("reject/known"), "reject_real": {c: mg(f"reject/{c}") for c in CORP},
                "reject_new_fake": {g: v(g, "reject/new_fake") for g in Gm},
                "auroc_known_vs_new_fake": {g: v(g, "auroc_known_vs_new_fake") for g in Gm},
                "auroc_real_vs_new_fake": {c: {g: v(g, f"auroc_{c}_vs_new_fake") for g in Gm} for c in CORP},
                "reject_real_qwen_fold": {c: v("qwen3_tts", f"reject/{c}") for c in CORP} if "qwen3_tts" in Gm else None}
    Q = "qwen3_tts"
    xs, bs = list(S["xlsr300m"].values()), list(S["niimms300m"].values())
    rs1 = [all(s["reject_real"][c] > s["reject_new_fake"][Q] for c in CORP) for s in xs]
    works = [(f, k) for f in S for k, s in S[f].items()
             if s["reject_new_fake"][Q] >= 50 and s["reject_real"]["x1"] <= 50 and s["reject_real"]["x2"] <= 50]
    rs3 = [all(s["auroc_real_vs_new_fake"][c][Q] < 50 for c in CORP) for s in xs]
    rs4 = [all(s["reject_real"][c] > s["reject_new_fake"][Q] for c in ["x1", "x2"]) for s in bs]
    pred = {"RS1": {"n_settings": len(rs1), "n_hold": int(sum(rs1)), "holds": all(rs1)},
            "RS2": {"n_settings": len(xs) + len(bs), "settings_that_work": [f"{f}|{k}" for f, k in works], "holds": not works},
            "RS3": {"n_settings": len(rs3), "n_hold": int(sum(rs3)), "holds": all(rs3)},
            "RS4": {"n_settings": len(rs4), "n_hold": int(sum(rs4)), "holds": sum(rs4) >= 20}}

    L = []
    P = lambda s="": L.append(s)
    P(f"{'SMOKE: dev rows, one seed, two folds, X1/X2 replaced by halves of FLEURS dev. NOT A RESULT' if a.smoke else 'eval'}; "
      f"values in %, mean over leave-one-out folds and seeds; * = setting used so far")
    for feat in S:
        P(f"\n=== features: {FEATS[feat]} ===")
        P(f"{'score':6s}{'param':>6s}{'q':>6s} |{'known':>6s} |{'FLEURS':>7s}{'X1':>7s}{'X2':>7s}  real |" + "".join(f"{g[:9]:>10s}" for g in Gm)
          + "  held-out fake |  AUROC real vs held-out Qwen fake: FLEURS / X1 / X2 | AUROC known vs Qwen")
        for key, s in S[feat].items():
            rr, nf = s["reject_real"], s["reject_new_fake"]
            tail = ""
            if Q in Gm:
                tail = (" / ".join(f"{s['auroc_real_vs_new_fake'][c][Q]:5.1f}" for c in CORP) + f" |{s['auroc_known_vs_new_fake'][Q]:6.1f}")
            P(f"{s['score']:6s}{s['param']:6g}{s['q']:6.2f}{'*' if s['base'] else ' '}|{s['reject_known']:6.1f} |{rr['fleurs']:7.1f}{rr['x1']:7.1f}{rr['x2']:7.1f}       |"
              + "".join(f"{nf[g]:10.1f}" for g in Gm) + "                |  " + tail)
    P("\n=== predictions (docs/EVAL_PLAN_AUX.md) ===")
    for k, v in pred.items():
        P(f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}  {json.dumps({a_: b_ for a_, b_ in v.items() if a_ != 'holds'})}")
    if not a.smoke:
        sm = json.load(open(os.path.join(ROOT, "results", "summary.json"), encoding="utf-8"))
        b = S["xlsr300m"]["maha|0.1|0.95"]
        b2 = S["xlsr300m"]["knn|10|0.95"]
        diffs = [abs(b["reject_new_fake"][g] - sm["reject"]["per_generator"]["maha"][g]["reject/new_fake"]) for g in Gm]
        diffs += [abs(b2["reject_new_fake"][g] - sm["reject"]["per_generator"]["knn"][g]["reject/new_fake"]) for g in Gm]
        for c, old in [("fleurs", "fleurs"), ("x1", "human_slr97"), ("x2", "human_minds14")]:
            diffs += [abs(b["reject_real"][c] - sm["ext"]["reject"]["maha"][f"reject/{old}"]), abs(b2["reject_real"][c] - sm["ext"]["reject"]["knn"][f"reject/{old}"])]
        P(f"\ncheck: largest |difference| of the base setting to results/summary.json (reject, ext.reject): {max(diffs):.6f}")
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_AUX.md", "split": d.ms, "seeds": a.seeds, "folds": [f[0] for f in folds],
               "grid": {"shrink": SHRINK, "k": KS, "q": QS, "features": list(FEATS)}, "settings": S, "predictions": pred},
              open(os.path.join(ROOT, "results", f"reject_sens_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"reject_sens_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/reject_sens_{tag}.json, results/reject_sens_{tag}.txt  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
