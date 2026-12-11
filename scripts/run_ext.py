"""Extra corpora of REAL speech: false alarms only (docs/EVAL_PLAN_EXT.md, section 4).

  human_slr97    OpenSLR 97 public sample: read speech, one subject group, three rooms, one phone
                 (cond = room; sub = first nine characters of the file name, see data/add_ext_real.py)
  human_minds14  MInDS-14 ko-KR: spoken banking requests, 8 kHz mu-law telephone audio
No system was trained or tuned on them.  Every system keeps the threshold of the leaderboard (rule R1
from the Zeroth dev set, or the model's own decision).  Reported per system: false alarm (mean of the
five leave-one-out models, and the model trained on all five), corpus offset of the score (AUROC Zeroth
real vs the corpus), SLR97 by room and by file-name prefix.  For B1 also: by training subset, and the reject scores of
run_reject.py on the same files.

  python scripts/run_ext.py --data_dir kdf_data
  python scripts/run_ext.py --data_dir kdf_data --smoke   # code check WITHOUT the extra corpora: FLEURS dev
                                                          # real files stand in for them; not a result
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import STAT_FIELDS, read_csv  # noqa: E402
from evaluation.metrics import auroc  # noqa: E402
from models.ood_scores import KNN, Mahalanobis  # noqa: E402
from run_arms import LogReg  # noqa: E402
from run_board import Data, lr_scorer  # noqa: E402

CORPORA = {"human_slr97": "X1 SLR97", "human_minds14": "X2 MInDS-14"}
REF = {"zeroth": "Zeroth", "fleurs": "FLEURS"}
LABEL = {"b0": "B0 file statistics only + LR", "aasist_asis": "Z1a AASIST, as shipped", "aasist_cal": "Z1b AASIST, dev threshold",
         "nii_asis": "Z2a NII MMS-300M, as shipped", "nii_cal": "Z2b NII MMS-300M, dev threshold",
         "b1": "B1 frozen XLS-R + LR", "b3": "B3 frozen NII MMS-300M feats + LR", "b1_C": "B1-C two-corpus training"}
Q = "qwen3_tts"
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
    ap.add_argument("--aasist_ext", default="results/scores_aasist_ext.csv")
    ap.add_argument("--nii_scores", default="results/scores_nii_mms300m.csv")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    csvd = lambda p, col: {r["utt_id"]: float(r[col]) for r in read_csv(os.path.join(ROOT, p))}
    npz = lambda tag: dict(zip(*[np.load(os.path.join(d.D, "feats", f"{tag}_ext_eval.npz"), allow_pickle=True)[k] for k in ("utt_id", "X")]))
    F, F3 = d.load_feats(a.feat), d.load_feats(a.b3_feat)
    A_s, A_m, N = csvd(a.aasist_scores, "score"), csvd(a.aasist_scores, "margin"), csvd(a.nii_scores, "score")
    if a.smoke:      # stand-ins from FLEURS dev real speech: the code runs, the extra corpora are not touched
        a.seeds, a.n_boot = a.seeds[:1], 50
        half = len(d.fdev_real) // 2
        ext = [dict(r, system="human_slr97", cond=["room_a", "room_b", "room_c"][i % 3], sub=f"sub{i % 3}{i % 2}")
               for i, r in enumerate(d.fdev_real[:half])]
        ext += [dict(r, system="human_minds14", cond="", sub="") for r in d.fdev_real[half:]]
    else:
        ext = read_csv(os.path.join(d.D, "protocol_ext.csv"))
        d.te = d.te + ext                                   # before the scorers are built: they score every row of d.te
        F.update(npz(a.feat)), F3.update(npz(a.b3_feat))
        A_s.update(csvd(a.aasist_ext, "score")), A_m.update(csvd(a.aasist_ext, "margin"))
    ids = [r["utt_id"] for r in d.te]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = lambda rows: np.array([pos_of[r["utt_id"]] for r in rows])
    grp = {"zeroth": ix(d.cells[("human", "c0")]), "fleurs": ix(d.cells[("human_fleurs", "c0")])}
    for c in CORPORA:
        grp[c] = ix([r for r in ext if r["system"] == c])
    rooms = {cd: ix([r for r in ext if r["system"] == "human_slr97" and r["cond"] == cd])
             for cd in sorted({r["cond"] for r in ext if r["system"] == "human_slr97"})}
    subs = {sb: ix([r for r in ext if r["system"] == "human_slr97" and r["sub"] == sb])
            for sb in sorted({r["sub"] for r in ext if r["system"] == "human_slr97"})}
    folds = d.folds
    if a.smoke:
        folds = [f for f in d.folds if f[0] in ("all", "without_qwen3_tts", "without_knnvc")]
    logo = [f for f, _ in folds if f != "all"]
    stat = lambda r: np.array([float(r[k]) for k in STAT_FIELDS])
    systems = {"b0": ("A", a.seeds, lr_scorer(d, stat, "A")),
               "aasist_asis": ("A", [0], lambda f, s, sd: (A_m, 0.0)), "aasist_cal": ("A", [0], lambda f, s, sd: (A_s, None)),
               "nii_asis": ("A", [0], lambda f, s, sd: (N, 0.0)), "nii_cal": ("A", [0], lambda f, s, sd: (N, None)),
               "b1": ("A", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "A")),
               "b3": ("A", a.seeds, lr_scorer(d, lambda r: F3[r["utt_id"]], "A")),
               "b1_C": ("C", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "C"))}
    rng = np.random.default_rng(2026)
    draws = {c: rng.multinomial(len(grp[c]), np.full(len(grp[c]), 1 / len(grp[c])), size=a.n_boot).astype(float) for c in CORPORA}

    R = {}
    for name, (arm, seeds, run) in systems.items():
        fa, err, au, rm, sbm = {}, {}, {}, {}, {}  # [fold][group] -> per-seed values / per-file errors
        for fold, seen in folds:
            for seed in seeds:
                S, fixed = run(fold, seen, seed)
                assert all(u in S for u in ids), f"{name}: scores do not cover every file"
                tau = d.tau_r1(S, seen, seed, arm) if fixed is None else fixed
                s = np.array([S[u] for u in ids])
                for g, i_ in grp.items():
                    e = (s[i_] >= tau).astype(float)
                    fa.setdefault(fold, {}).setdefault(g, []).append(100 * e.mean())
                    err.setdefault(fold, {}).setdefault(g, []).append(e)
                for c in CORPORA:
                    z, x = s[grp["zeroth"]], s[grp[c]]
                    au.setdefault(fold, {}).setdefault(c, []).append(100 * auroc(np.r_[np.zeros(len(z)), np.ones(len(x))], np.r_[z, x]))
                for cd, i_ in rooms.items():
                    rm.setdefault(fold, {}).setdefault(cd, []).append(100 * float((s[i_] >= tau).mean()))
                for sb, i_ in subs.items():
                    sbm.setdefault(fold, {}).setdefault(sb, []).append(100 * float((s[i_] >= tau).mean()))
        lm = lambda dct, g: np.mean([dct[f][g] for f in logo], 0)            # per-seed mean over the leave-one-out folds
        rec = {"label": LABEL[name], "arm": arm, "seeds": seeds,
               "fa_logo": {g: st(lm(fa, g)) for g in grp}, "fa_all": {g: st(fa["all"][g]) for g in grp},
               "corpus_auroc_logo": {c: st(lm(au, c)) for c in CORPORA}, "fa_room_logo": {cd: st(lm(rm, cd)) for cd in rooms},
               "fa_sub_logo": {sb: st(lm(sbm, sb)) for sb in subs}, "fa_room_all": {cd: st(rm["all"][cd]) for cd in rooms},
               "fa_by_fold": {f: {g: st(v) for g, v in fa[f].items()} for f in fa}, "fa_logo_ci": {}, "fa_all_ci": {}}
        for c in CORPORA:                                                    # bootstrap over utterances
            e_logo = np.mean([np.mean(err[f][c], 0) for f in logo], 0)
            e_all = np.mean(err["all"][c], 0)
            for key, e in [("fa_logo_ci", e_logo), ("fa_all_ci", e_all)]:
                rep = 100 * (draws[c] @ e) / len(e)
                rec[key][c] = [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))]
        R[name] = rec
        print(f"  {name} done", flush=True)

    # ---- B1 by training subset ----
    Xte = np.stack([F[u] for u in ids])
    subsets = [s for k in range(1, len(G) + 1) for s in itertools.combinations(G, k)]
    if a.smoke:
        subsets = [subsets[0], subsets[4], subsets[7], subsets[-1]]
    runs = []
    for sub in subsets:
        for seed in a.seeds:
            neg, pos = d.train_rows(list(sub), seed)
            m = LogReg().fit(np.stack([F[r["utt_id"]] for r in neg + pos]), np.r_[np.zeros(len(neg)), np.ones(len(pos))])
            s = m.decision_function(Xte)
            tau = d.tau_r1(dict(zip(ids, s)), list(sub), seed)
            runs.append({"train": list(sub), "k": len(sub), "seed": seed, "fa": {g: 100 * float((s[i_] >= tau).mean()) for g, i_ in grp.items()}})
    print("  subsets done", flush=True)
    sub_sum = {}
    for k in sorted({r["k"] for r in runs}):
        for has_q in [False, True]:
            rs = [r for r in runs if r["k"] == k and (Q in r["train"]) == has_q]
            if rs:
                sub_sum[f"k{k}_{'with' if has_q else 'without'}_qwen"] = {
                    "n_subsets": len({tuple(r["train"]) for r in rs}), **{g: float(np.mean([r["fa"][g] for r in rs])) for g in grp}}
    single = {r0[0]: {g: float(np.mean([r["fa"][g] for r in runs if r["train"] == list(r0)])) for g in grp} for r0 in subsets if len(r0) == 1}

    # ---- reject scores of run_reject.py on the same real speech (B1 features) ----
    X64 = Xte.astype(np.float64)
    devc = lambda s_: ix([r for r in d.dev if r["system"] == s_ and r["rendering"] == "c0"])
    rj = {}
    for fold, seen in folds:
        for seed in a.seeds:
            neg, pos = d.train_rows(seen, seed)
            Xtr = np.stack([F[r["utt_id"]] for r in neg + pos]).astype(np.float64)
            m = LogReg().fit(Xtr, np.r_[np.zeros(len(neg)), np.ones(len(pos))])
            s = m.decision_function(X64)
            tau = d.tau_r1(dict(zip(ids, s)), seen, seed)
            mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1) + 1e-8
            Ztr, Zte = (Xtr - mu) / sd, (X64 - mu) / sd
            ood = {"maha": Mahalanobis(a.shrink).fit(Ztr, [r["system"] for r in neg + pos]).score(Zte),
                   "knn": KNN(a.k).fit(Ztr).score(Zte), "conf": -np.abs(s - tau)}
            known_dev = np.concatenate([devc("human")] + [devc(g) for g in seen])
            for sc in SCORES:
                o = ood[sc]
                tq = float(np.quantile(o[known_dev], a.q))
                for g, i_ in grp.items():
                    rej = o[i_] >= tq
                    for key, val in [("pass", (~rej & (s[i_] < tau)).mean()), ("fake", (~rej & (s[i_] >= tau)).mean()), ("reject", rej.mean())]:
                        rj.setdefault(sc, {}).setdefault(fold, {}).setdefault(f"{key}/{g}", []).append(100 * float(val))
        print(f"  reject {fold} done", flush=True)
    rj_logo = {sc: {key: float(np.mean([np.mean(rj[sc][f][key]) for f in logo])) for key in rj[sc][logo[0]]} for sc in SCORES}

    # ---- report ----
    L = []
    P = lambda s="": L.append(s)
    n = {g: len(i_) for g, i_ in grp.items()}
    cols = list(REF) + list(CORPORA)
    name_of = {**REF, **CORPORA}
    P(f"{'SMOKE: FLEURS dev files stand in for the extra corpora, one seed. NOT A RESULT' if a.smoke else 'extra real corpora'}; "
      f"values in %; thresholds as on the leaderboard (R1 from Zeroth dev, or the model's own decision)")
    P("files: " + ", ".join(f"{name_of[g]} {n[g]}" for g in cols) + "; 95% interval: bootstrap over utterances, " + str(a.n_boot) + " draws")
    P("\n=== false alarm on real speech: mean of the five leave-one-out models [95% interval] ===")
    P(f"{'system':36s}" + "".join(f"{name_of[g]:>10s}" for g in REF) + "".join(f"{name_of[c]:>13s}{'':>15s}" for c in CORPORA) +
      "   corpus AUROC " + " / ".join(name_of[c] for c in CORPORA))
    for nm, r in R.items():
        P(f"{r['label']:36s}" + "".join(f"{r['fa_logo'][g]['mean']:10.1f}" for g in REF) +
          "".join(f"{r['fa_logo'][c]['mean']:13.1f}{'[%.1f, %.1f]' % tuple(r['fa_logo_ci'][c]):>15s}" for c in CORPORA) +
          "   " + " / ".join(f"{r['corpus_auroc_logo'][c]['mean']:.1f}" for c in CORPORA))
    P("\n=== false alarm on real speech: model trained on all five generators [95% interval] ===")
    P(f"{'system':36s}" + "".join(f"{name_of[g]:>10s}" for g in REF) + "".join(f"{name_of[c]:>13s}{'':>15s}" for c in CORPORA))
    for nm, r in R.items():
        P(f"{r['label']:36s}" + "".join(f"{r['fa_all'][g]['mean']:10.1f}" for g in REF) +
          "".join(f"{r['fa_all'][c]['mean']:13.1f}{'[%.1f, %.1f]' % tuple(r['fa_all_ci'][c]):>15s}" for c in CORPORA))
    P("\n=== X1 SLR97 by room (same subject group, same phone): false alarm, mean of the five leave-one-out models ===")
    P(f"{'system':36s}" + "".join(f"{cd + ' (' + str(len(i_)) + ')':>26s}" for cd, i_ in rooms.items()))
    for nm, r in R.items():
        P(f"{r['label']:36s}" + "".join(f"{r['fa_room_logo'][cd]['mean']:26.1f}" for cd in rooms))
    P("\n=== X1 SLR97 by file-name prefix (last two characters: room digit + a digit the archive does not document): same measure ===")
    P(f"{'system':36s}" + "".join(f"{sb[-2:] + ' (' + str(len(i_)) + ')':>10s}" for sb, i_ in subs.items()))
    for nm, r in R.items():
        P(f"{r['label']:36s}" + "".join(f"{r['fa_sub_logo'][sb]['mean']:10.1f}" for sb in subs))
    P(f"\n=== B1 by training subset: false alarm on real speech, by number of training generators k and whether {Q} is among them ===")
    P(f"{'k':>2s}{'Qwen in':>9s}{'subsets':>8s}" + "".join(f"{name_of[g]:>13s}" for g in cols))
    P(f"{'':>2s}{'training':>9s}")
    for key, row in sub_sum.items():
        P(f"{key[1]:>2s}{'yes' if key.endswith('with_qwen') else 'no':>9s}{row['n_subsets']:8d}" + "".join(f"{row[g]:13.1f}" for g in cols))
    P("\n=== B1 trained on ONE generator: false alarm on real speech ===")
    P(f"{'trained on':16s}" + "".join(f"{name_of[g]:>13s}" for g in cols))
    for g0, row in single.items():
        P(f"{g0:16s}" + "".join(f"{row[g]:13.1f}" for g in cols))
    P("\n=== reject scores on real speech (B1 features), mean of the five leave-one-out models: passed as real / called fake / rejected ===")
    P(f"{'score':8s}" + "".join(f"{name_of[g]:>26s}" for g in cols))
    for sc in SCORES:
        P(f"{sc:8s}" + "".join(f"{'%.1f / %.1f / %.1f' % tuple(rj_logo[sc][f'{k}/{g}'] for k in ['pass', 'fake', 'reject']):>26s}" for g in cols))
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_EXT.md", "rule": "eer_on_seen", "generators": G, "seeds": a.seeds, "n_boot": a.n_boot,
               "n_files": n, "rooms": {cd: len(i_) for cd, i_ in rooms.items()},
               "subs": {sb: len(i_) for sb, i_ in subs.items()}, "systems": R,
               "b1_subsets": {"by_k_and_qwen": sub_sum, "single_generator": single, "runs": runs},
               "reject": {"shrink": a.shrink, "k": a.k, "q": a.q, "logo_mean": rj_logo,
                          "by_fold": {sc: {f: {k: float(np.mean(v)) for k, v in rj[sc][f].items()} for f in rj[sc]} for sc in SCORES}}},
              open(os.path.join(ROOT, "results", f"ext_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"ext_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/ext_{tag}.json, results/ext_{tag}.txt")


if __name__ == "__main__":
    main()
