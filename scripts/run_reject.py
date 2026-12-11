"""Reject ("I do not know") scores on top of B1 (docs/EVAL_PLAN_BOARD.md, section 5).

Question: does a score that measures the distance from the training data notice (a) fakes of a
generator that was not in training and (b) real speech from another corpus, and can it tell the two apart?

Scores (fitted on the fold's training files only, higher = farther from training):
  maha  Mahalanobis distance to the nearest class mean, shared covariance, shrinkage 0.1
  knn   distance to the 10th nearest training file, unit-length features
  conf  closeness of the detection score to its threshold, -|score - tau|
Reject threshold: 95 % quantile of the score on dev files of the known conditions.
Combined rule: a file passes as real only if score < tau AND reject score < reject threshold.

  python scripts/run_reject.py --data_dir kdf_data             # eval, once
  python scripts/run_reject.py --data_dir kdf_data --smoke     # code check: dev rows, one seed, two folds
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluation.metrics import auroc  # noqa: E402
from models.ood_scores import KNN, Mahalanobis  # noqa: E402
from run_arms import LogReg  # noqa: E402
from run_board import Data  # noqa: E402

SCORES = ["maha", "knn", "conf"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--q", type=float, default=0.95, help="quantile of the dev known-condition reject scores used as reject threshold")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    F = d.load_feats(a.feat)
    Xte = np.stack([F[r["utt_id"]] for r in d.te]).astype(np.float64)
    ids = [r["utt_id"] for r in d.te]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = lambda rows: np.array([pos_of[r["utt_id"]] for r in rows])
    cell = lambda s_, rd="c0": ix(d.cells[(s_, rd)])
    devc = lambda s_: ix([r for r in d.dev if r["system"] == s_ and r["rendering"] == "c0"])
    folds = d.folds
    if a.smoke:
        a.seeds, folds = a.seeds[:1], [f for f in d.folds if f[0] in ("all", "without_qwen3_tts")]
    out = {}
    for fold, seen in folds:
        held = fold[len("without_"):] if fold != "all" else None
        for seed in a.seeds:
            neg, pos = d.train_rows(seen, seed)
            Xtr = np.stack([F[r["utt_id"]] for r in neg + pos]).astype(np.float64)
            m = LogReg().fit(Xtr, np.r_[np.zeros(len(neg)), np.ones(len(pos))])
            s = m.decision_function(Xte)
            tau = d.tau_r1(dict(zip(ids, s)), seen, seed)
            mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1) + 1e-8          # the standardisation of LogReg
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            ood = {"maha": Mahalanobis(a.shrink).fit(Ztr, [r["system"] for r in neg + pos]).score(Zte),
                   "knn": KNN(a.k).fit(Ztr).score(Zte), "conf": -np.abs(s - tau)}
            known_dev = np.concatenate([devc("human")] + [devc(g) for g in seen])
            grp = {"known_real": cell("human"), "known_fake": np.concatenate([cell(g) for g in seen]),
                   "fleurs_real": cell("human_fleurs"), "real_mulaw": cell("human", "mulaw"), "real_vocos": cell("human", "vocos"),
                   "real_bigvgan": cell("human", "bigvgan"), "fleurs_known_fake": np.concatenate([cell(g + "_fleurs") for g in seen])}
            if held:
                grp["new_fake"], grp["new_fake_fleurs"] = cell(held), cell(held + "_fleurs")
            known = np.concatenate([grp["known_real"], grp["known_fake"]])
            for name in SCORES:
                o = ood[name]
                tq = float(np.quantile(o[known_dev], a.q))
                au = lambda n_, p_: 100 * auroc(np.r_[np.zeros(len(n_)), np.ones(len(p_))], np.r_[o[n_], o[p_]])
                rec = {"auroc_known_vs/" + k: au(known, v) for k, v in grp.items() if not k.startswith("known")}
                rec["reject/known"] = 100 * float((o[known] >= tq).mean())
                for k, v in grp.items():
                    rej = o[v] >= tq
                    rec[f"pass/{k}"] = 100 * float((~rej & (s[v] < tau)).mean())
                    rec[f"fake/{k}"] = 100 * float((~rej & (s[v] >= tau)).mean())
                    rec[f"reject/{k}"] = 100 * float(rej.mean())
                fa_f = 100 * float((s[grp["fleurs_real"]] >= tau).mean())
                rec["fa_f_plain"], rec["fa_f_combined"] = fa_f, 100 - rec["pass/fleurs_real"]
                rec["fa_z_plain"], rec["fa_z_combined"] = 100 * float((s[grp["known_real"]] >= tau).mean()), 100 - rec["pass/known_real"]
                if held:
                    rec["auroc_fleurs_real_vs_new_fake"] = au(grp["fleurs_real"], grp["new_fake"])
                    miss = 100 * float((s[grp["new_fake"]] < tau).mean())
                    miss_ff = 100 * float((s[grp["new_fake_fleurs"]] < tau).mean())
                    rec["miss_plain"], rec["miss_combined"] = miss, rec["pass/new_fake"]
                    rec["bal_plain"], rec["bal_combined"] = (miss + fa_f) / 2, (rec["pass/new_fake"] + rec["fa_f_combined"]) / 2
                    rec["bal_ff_plain"], rec["bal_ff_combined"] = (miss_ff + fa_f) / 2, (rec["pass/new_fake_fleurs"] + rec["fa_f_combined"]) / 2
                    rec["bal_zz_plain"], rec["bal_zz_combined"] = (miss + rec["fa_z_plain"]) / 2, (rec["pass/new_fake"] + rec["fa_z_combined"]) / 2
                    rec["bal_within_plain"] = (rec["bal_zz_plain"] + rec["bal_ff_plain"]) / 2
                    rec["bal_within_combined"] = (rec["bal_zz_combined"] + rec["bal_ff_combined"]) / 2
                for k, v in rec.items():
                    out.setdefault(name, {}).setdefault(fold, {}).setdefault(k, []).append(float(v))
        print(f"  {fold} done", flush=True)

    L = []
    P = lambda s="": L.append(s)
    v = lambda name, fold, k: float(np.mean(out[name][fold][k]))
    P(f"{'SMOKE: dev rows, one seed. NOT A RESULT' if a.smoke else 'eval'}; values in %, mean over seeds; B1, threshold rule R1; "
      f"reject threshold = {a.q:.2f} quantile on dev known conditions")
    summary = {}
    for name in SCORES:
        P(f"\n=== reject score: {name} ===")
        P(f"{'held-out generator':20s}{'AUROC known vs':>16s}{'AUROC known vs':>16s}{'AUROC FLEURS real':>19s} |{'rejected %':>30s} |"
          f"{'new fake: pass/fake/reject':>30s} |{'FLEURS real: pass/fake/reject':>32s} |{'Bal within: plain -> combined':>31s}")
        P(f"{'':20s}{'new fake':>16s}{'FLEURS real':>16s}{'vs new fake':>19s} |{'known / new fake / FLEURS real':>30s} |{'':>30s} |{'':>32s} |")
        bp, bc, bfp, bfc, bzp, bzc = [], [], [], [], [], []
        for fold, _ in folds:
            if fold == "all":
                continue
            g = fold[len("without_"):]
            known_rej = v(name, fold, "reject/known")
            P(f"{g:20s}{v(name, fold, 'auroc_known_vs/new_fake'):16.1f}{v(name, fold, 'auroc_known_vs/fleurs_real'):16.1f}"
              f"{v(name, fold, 'auroc_fleurs_real_vs_new_fake'):19.1f} |"
              f"{'%.1f / %.1f / %.1f' % (known_rej, v(name, fold, 'reject/new_fake'), v(name, fold, 'reject/fleurs_real')):>30s} |"
              f"{'%.1f / %.1f / %.1f' % tuple(v(name, fold, k + '/new_fake') for k in ['pass', 'fake', 'reject']):>30s} |"
              f"{'%.1f / %.1f / %.1f' % tuple(v(name, fold, k + '/fleurs_real') for k in ['pass', 'fake', 'reject']):>32s} |"
              f"{'%.1f -> %.1f' % (v(name, fold, 'bal_within_plain'), v(name, fold, 'bal_within_combined')):>31s}")
            bp.append(v(name, fold, "bal_plain")), bc.append(v(name, fold, "bal_combined"))
            bfp.append(v(name, fold, "bal_ff_plain")), bfc.append(v(name, fold, "bal_ff_combined"))
            bzp.append(v(name, fold, "bal_zz_plain")), bzc.append(v(name, fold, "bal_zz_combined"))
        if bp:
            summary[name] = {"rank_within_plain": float(np.mean(bzp + bfp)), "rank_within_combined": float(np.mean(bzc + bfc)),
                             "bal_zz_plain": float(np.mean(bzp)), "bal_zz_combined": float(np.mean(bzc)),
                             "bal_ff_plain": float(np.mean(bfp)), "bal_ff_combined": float(np.mean(bfc)),
                             "rank_value_plain": float(np.mean(bp)), "rank_value_combined": float(np.mean(bc))}
            P(f"rank value, within-corpus: plain {np.mean(bzp + bfp):.1f} -> combined {np.mean(bzc + bfc):.1f}   |   corpus seen (Bal_ZZ): {np.mean(bzp):.1f} -> {np.mean(bzc):.1f}"
              f"   |   corpus new (Bal_FF): {np.mean(bfp):.1f} -> {np.mean(bfc):.1f}   |   value planned first: {np.mean(bp):.1f} -> {np.mean(bc):.1f}")
        P("AUROC known vs other groups, mean over the leave-one-out folds: " + "  ".join(
            f"{k} {np.mean([v(name, f, 'auroc_known_vs/' + k) for f, _ in folds if f != 'all']):.1f}"
            for k in ["real_mulaw", "real_vocos", "real_bigvgan", "fleurs_real", "fleurs_known_fake", "new_fake_fleurs"]
            if any(f != "all" for f, _ in folds)))
        P("model trained on all generators: rejected % of  " + "  ".join(
            f"{k} {v(name, 'all', 'reject/' + k):.1f}" for k in ["known_real", "known_fake", "real_mulaw", "real_vocos", "real_bigvgan", "fleurs_real", "fleurs_known_fake"]))
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_BOARD.md", "split": d.ms, "rule": "eer_on_seen", "generators": G, "seeds": a.seeds,
               "shrink": a.shrink, "k": a.k, "q": a.q, "summary": summary, "scores": out},
              open(os.path.join(ROOT, "results", f"reject_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"reject_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/reject_{tag}.json, results/reject_{tag}.txt")


if __name__ == "__main__":
    main()
