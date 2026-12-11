"""X1-condition fakes scored inside X1 with the unchanged systems (docs/EVAL_PLAN_X1FAKE.md).

Real side: the 360 paired real X1 utterances (same sentences, rooms and takes as the fakes).
Fake side: <generator>_x1, the five training generators applied to X1 material (data/make_gen_x1.py).
Nothing is fitted or tuned on X1: models, folds, seeds and thresholds (rule R1 on dev, or the model's own
decision) are those of the leaderboard.  B2 / B2-C: the retrained weights of LOG (27), fold "all" only
(scripts/score_ckpt.py); their leave-one-out folds are not run.  B1+RN / B1-C+RN: the augmentation models of
docs/EVAL_PLAN_AUG.md (training rows plus their reverberation / noise copies, threshold on dev rows plus copies),
built here exactly as in run_aug.py, fold "all" only.

Per system, fold and cell: miss rate (all, by room, by take), false alarm on the paired real speech (all, by
room), balanced error, EER inside X1.  Intervals: bootstrap over the 40 sentences, one draw shared by every
system and cell, so differences between rooms and between systems are paired by sentence.  X1 has one speaker,
so there is no interval over speakers.  Reject scores on B1 features as in run_newgen.py.

  python scripts/run_x1fake.py --data_dir kdf_data --smoke    # code check: FLEURS dev rows stand in for X1, not a result
  python scripts/run_x1fake.py --data_dir kdf_data            # eval, once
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

GEN = ["knnvc", "openvoice_v2", "xtts_v2", "mms_tts_kor", "qwen3_tts"]
ROOMS = ["AnechoicChamber", "AirbnbStudio", "DanceStudio"]        # no reverberation, moderate, high
REVERB = ["AirbnbStudio", "DanceStudio"]
LABEL = {"b0": "B0 file statistics only + LR", "aasist_asis": "Z1a AASIST, as shipped", "aasist_cal": "Z1b AASIST, dev threshold",
         "nii_asis": "Z2a NII MMS-300M, as shipped", "nii_cal": "Z2b NII MMS-300M, dev threshold",
         "b1": "B1 frozen XLS-R + LR", "b3": "B3 frozen NII MMS-300M feats + LR", "b1_C": "B1-C two-corpus training",
         "b2": "B2 fine-tuned XLS-R (retrained)", "b2_C": "B2-C two-corpus fine-tuning (retrained)",
         "b1_RN": "B1+RN reverberation / noise copies", "b1_C_RN": "B1-C+RN two-corpus + copies"}
KINDS = ["aug_r", "aug_n", "aug_rn"]                               # copies used by the +RN systems (run_aug.py)
LOO = ["b0", "b1", "b3", "b1_C"]                                   # systems whose leave-one-out folds are scored
SCORES = ["maha", "knn", "conf"]


def st(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def ci(rep):
    return [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--b3_feat", default="niimms300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--aasist_scores", default="results/scores_aasist_all.csv")
    ap.add_argument("--aasist_new", default="results/scores_aasist_x1fake.csv")
    ap.add_argument("--nii_scores", default="results/scores_nii_mms300m.csv")
    ap.add_argument("--nii_new", default="results/scores_nii_x1fake.csv")
    ap.add_argument("--ft_dirs", nargs=2, default=["results/ft2", "results/ft2_C"], help="score directories of B2 and B2-C")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    assert sorted(G) == sorted(GEN)
    csvd = lambda p, col: {r["utt_id"]: float(r[col]) for r in read_csv(os.path.join(ROOT, p))}
    npz = lambda tag, part: dict(zip(*[np.load(os.path.join(d.D, "feats", f"{tag}_{part}.npz"), allow_pickle=True)[k] for k in ("utt_id", "X")]))
    F, F3 = d.load_feats(a.feat), d.load_feats(a.b3_feat)
    A_s, A_m, N = csvd(a.aasist_scores, "score"), csvd(a.aasist_scores, "margin"), csvd(a.nii_scores, "score")
    if a.smoke:      # stand-ins: FLEURS dev real and FLEURS-condition dev fakes play X1; rooms and takes are dealt out by position
        a.seeds, a.n_boot = a.seeds[:1], 50
        deal = lambda rows: [dict(r, cond=ROOMS[i % 3], take=str(i // 3 % 3), sent=r["speaker"]) for i, r in enumerate(rows)]
        real = deal(d.cells[("human_fleurs", "c0")])
        fake = {g + "_x1": deal(d.cells[(g + "_fleurs", "c0")]) for g in GEN}
        ft_tag, check = None, {}
    else:
        X = read_csv(os.path.join(d.D, "protocol_x1fake.csv"))
        real = [r for r in X if r["system"] == "human_slr97"]
        fake = {g + "_x1": [r for r in X if r["system"] == g + "_x1"] for g in GEN}
        assert len(real) + sum(len(v) for v in fake.values()) == len(X)
        key = lambda r: (r["sent"], r["cond"], r["take"])           # one real recording per sentence, room and take; every fake has its pair
        assert len({key(r) for r in real}) == len(real) and all(sum(r["cond"] == room for r in real) * 3 == len(real) for room in ROOMS)
        assert all(len({key(r) for r in v}) == len(v) and {key(r) for r in v} <= {key(r) for r in real} for v in fake.values())
        d.te = d.te + X                                         # before the scorers are built: they score every row of d.te
        Fx, F3x = npz(a.feat, "x1fake_eval"), npz(a.b3_feat, "x1fake_eval")
        old, old3 = npz(a.feat, "ext_eval"), npz(a.b3_feat, "ext_eval")   # the paired real rows were extracted before, with protocol_ext.csv
        check = {"paired_real_feature_max_abs_diff": {"xlsr300m": float(max(np.abs(Fx[r["utt_id"]] - old[r["utt_id"]]).max() for r in real)),
                                                      "niimms300m": float(max(np.abs(F3x[r["utt_id"]] - old3[r["utt_id"]]).max() for r in real))}}
        for r in real:                                          # the real side keeps the features and scores it had in LOG (18)
            Fx[r["utt_id"]], F3x[r["utt_id"]] = old[r["utt_id"]], old3[r["utt_id"]]
        F.update(Fx), F3.update(F3x)
        for dst, new in ((A_s, csvd(a.aasist_new, "score")), (A_m, csvd(a.aasist_new, "margin")), (N, csvd(a.nii_new, "score"))):
            for u, v in new.items():
                dst.setdefault(u, v)
        for dst, p, col in ((A_s, "results/scores_aasist_ext.csv", "score"), (A_m, "results/scores_aasist_ext.csv", "margin")):
            dst.update({u: v for u, v in csvd(p, col).items() if u in {r["utt_id"] for r in real}})
        ft_tag = "x1fake"
    cells = list(fake)
    sents = sorted({r["sent"] for r in real})
    assert all(r["sent"] in sents for c in cells for r in fake[c])
    ids = [r["utt_id"] for r in d.te]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = lambda rows: np.array([pos_of[r["utt_id"]] for r in rows])
    grp = lambda rows: np.array([sents.index(r["sent"]) for r in rows])
    takes = sorted({r["take"] for r in real})

    def masks(rows):
        m = {"all": np.ones(len(rows), bool), "reverb": np.array([r["cond"] in REVERB for r in rows])}
        m.update({room: np.array([r["cond"] == room for r in rows]) for room in ROOMS})
        m.update({f"take{t}": np.array([r["take"] == t for r in rows]) for t in takes})
        m.update({f"{room}/take{t}": np.array([r["cond"] == room and r["take"] == t for r in rows]) for room in ROOMS for t in takes})
        return m
    IR, GR, MR = ix(real), grp(real), masks(real)
    IF, GF, MF = {c: ix(fake[c]) for c in cells}, {c: grp(fake[c]) for c in cells}, {c: masks(fake[c]) for c in cells}
    C = np.random.default_rng(2026).multinomial(len(sents), np.full(len(sents), 1 / len(sents)), size=a.n_boot).astype(float)

    def reps(e, g, m):
        """Bootstrap replicates (in %) of the mean of e over the rows of mask m; sentences are resampled."""
        num = np.bincount(g[m], weights=e[m], minlength=len(sents))
        den = np.bincount(g[m], minlength=len(sents)).astype(float)
        return 100 * (C @ num) / np.maximum(C @ den, 1.0)

    def ft_scorer(dirname):
        def run(fold, seen, seed):
            S = csvd(os.path.join(dirname, f"scores_all_s{seed}.csv"), "score")
            if ft_tag:
                for u, v in csvd(os.path.join(dirname, f"scores_{ft_tag}_all_s{seed}.csv"), "score").items():
                    S.setdefault(u, v)                          # real rows keep the score of LOG (27)
            return S, None
        return run
    FAUG = {}                                                   # features of the augmentation copies (train, dev, FLEURS dev)
    for part in ("aug_train", "aug_dev", "aug_fleurs_dev"):
        FAUG.update(npz(a.feat, part))
    feat = lambda r: F[r["utt_id"]] if r["utt_id"] in F else FAUG[r["utt_id"]]
    Xte_cache = []

    def aug_scorer(arm):
        """run_aug.py: training rows of the fold plus their copies; threshold R1 on the dev rows plus their copies."""
        rows = read_csv(os.path.join(d.D, "protocol_aug.csv")) + (read_csv(os.path.join(d.D, "protocol_aug_fleurs.csv")) if arm == "C" else [])
        AUG = {(r["system"], r["source_utt"], r["rendering"], r["split"]): r for r in rows}
        copies = lambda rr: [AUG[(r["system"], r["source_utt"], k, r["split"])] for r in rr for k in KINDS]

        def run(fold, seen, seed):
            if not Xte_cache:
                Xte_cache.append(np.stack([F[u] for u in ids]).astype(np.float64))
            neg, pos = d.train_rows(seen, seed, arm)
            neg, pos = neg + copies(neg), pos + copies(pos)
            m = LogReg().fit(np.stack([feat(r) for r in neg + pos]).astype(np.float64), np.r_[np.zeros(len(neg)), np.ones(len(pos))])
            real_, fake_ = d.thr_rows(seen, seed, arm)
            real_, fake_ = real_ + copies(real_), fake_ + copies(fake_)
            sd = m.decision_function(np.stack([feat(r) for r in real_ + fake_]).astype(np.float64))
            tau = eer(np.r_[np.zeros(len(real_)), np.ones(len(fake_))], sd)[1]
            return dict(zip(ids, m.decision_function(Xte_cache[0]))), float(tau)
        return run
    stat = lambda r: np.array([float(r[k]) for k in STAT_FIELDS])
    systems = {"b0": ("A", a.seeds, lr_scorer(d, stat, "A")),
               "aasist_asis": ("A", [0], lambda f, s, sd: (A_m, 0.0)), "aasist_cal": ("A", [0], lambda f, s, sd: (A_s, None)),
               "nii_asis": ("A", [0], lambda f, s, sd: (N, 0.0)), "nii_cal": ("A", [0], lambda f, s, sd: (N, None)),
               "b1": ("A", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "A")),
               "b3": ("A", a.seeds, lr_scorer(d, lambda r: F3[r["utt_id"]], "A")),
               "b1_C": ("C", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "C")),
               "b2": ("A", a.seeds, ft_scorer(a.ft_dirs[0])), "b2_C": ("C", a.seeds, ft_scorer(a.ft_dirs[1])),
               "b1_RN": ("A", a.seeds, aug_scorer("A")), "b1_C_RN": ("C", a.seeds, aug_scorer("C"))}
    zf = {"zeroth": ix(d.cells[("human", "c0")]), "fleurs": ix(d.cells[("human_fleurs", "c0")])}     # for the check against results/aug*_eval.json

    R, BAL, REPS = {}, {}, {}                                             # BAL[(system, fold)] = replicates of the mean balanced error over the cells
    for name, (arm, seeds, run) in systems.items():
        R[name] = {"label": LABEL[name], "arm": arm, "folds": {}}
        for fold, seen in (d.folds if name in LOO else d.folds[:1]):
            acc, er_all, ef_all = {}, [], {c: [] for c in cells}
            add = lambda k, v: acc.setdefault(k, []).append(float(v))
            for seed in seeds:
                S, fixed = run(fold, seen, seed)
                assert all(u in S for u in ids), f"{name}: scores do not cover every file"
                tau = d.tau_r1(S, seen, seed, arm) if fixed is None else fixed
                s = np.array([S[u] for u in ids])
                sr = s[IR]
                er = (sr >= tau).astype(float)
                er_all.append(er)
                for k in ["all", "reverb", *ROOMS]:
                    add(f"fa/{k}", 100 * er[MR[k]].mean())
                    add(f"gap_real/{k}", np.median(sr[MR[k]] - tau))
                for k, i_ in zf.items():
                    add(f"fa_known_corpus/{k}", 100 * (s[i_] >= tau).mean())
                for c in cells:
                    sf = s[IF[c]]
                    ef = (sf < tau).astype(float)
                    ef_all[c].append(ef)
                    for k, m in MF[c].items():
                        add(f"{c}/miss/{k}", 100 * ef[m].mean() if m.any() else np.nan)
                    for k in ["all", "reverb", *ROOMS]:
                        add(f"{c}/balanced/{k}", (100 * ef[MF[c][k]].mean() + 100 * er[MR[k]].mean()) / 2)
                        add(f"{c}/gap_fake/{k}", np.median(sf[MF[c][k]] - tau))
                    add(f"{c}/eer", 100 * eer(np.r_[np.zeros(len(sr)), np.ones(len(sf))], np.r_[sr, sf])[0])
                add("mean_miss", np.mean([acc[f"{c}/miss/all"][-1] for c in cells]))
                add("mean_balanced", np.mean([acc[f"{c}/balanced/all"][-1] for c in cells]))
            er = np.mean(er_all, 0)
            rfa = {k: reps(er, GR, MR[k]) for k in ["all", "reverb", *ROOMS]}
            cis = {f"fa/{k}": ci(v) for k, v in rfa.items()}
            bal = []
            for c in cells:
                ef = np.mean(ef_all[c], 0)
                rm = {k: reps(ef, GF[c], MF[c][k]) for k in ["all", "reverb", *ROOMS]}
                cis.update({f"{c}/miss/{k}": ci(v) for k, v in rm.items()})
                REPS.update({(name, fold, f"{c}/miss/{k}"): v for k, v in rm.items()})
                cis.update({f"{c}/balanced/{k}": ci((rm[k] + rfa[k]) / 2) for k in rm})
                for room in REVERB:                             # room minus the anechoic chamber, paired by sentence
                    cis[f"{c}/miss/{room}-AnechoicChamber"] = ci(rm[room] - rm["AnechoicChamber"])
                bal.append((rm["all"] + rfa["all"]) / 2)
            BAL[(name, fold)] = np.mean(bal, 0)
            cis["mean_balanced"] = ci(BAL[(name, fold)])
            R[name]["folds"][fold] = {"values": {k: st(v) for k, v in acc.items()}, "ci": cis}
        print(f"  {name} done", flush=True)
    V = lambda name, key, fold="all": R[name]["folds"][fold]["values"][key]["mean"]
    CI = lambda name, key, fold="all": R[name]["folds"][fold]["ci"][key]

    # ---- reject scores on B1 features, model trained on all five generators (settings of run_newgen.py) ----
    Xte = np.stack([F[u] for u in ids]).astype(np.float64)
    devc = lambda s_: ix([r for r in d.dev if r["system"] == s_ and r["rendering"] == "c0"])
    known_dev = np.concatenate([devc("human")] + [devc(g) for g in G])
    groups = {"known": np.concatenate([ix(d.cells[("human", "c0")])] + [ix(d.cells[(g, "c0")]) for g in G]), "x1_real_paired": IR}
    groups.update({f"x1_real_paired/{room}": IR[MR[room]] for room in ROOMS})
    for c in cells:
        groups[c] = IF[c]
        groups.update({f"{c}/{room}": IF[c][MF[c][room]] for room in ROOMS})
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
                for k in ["all", *ROOMS]:
                    n_i, p_i = (IR, IF[c]) if k == "all" else (IR[MR[k]], IF[c][MF[c][k]])
                    rj[n_].setdefault(f"auroc/{c}/{k}", []).append(100 * auroc(np.r_[np.zeros(len(n_i)), np.ones(len(p_i))], np.r_[o[n_i], o[p_i]]))
    RJ = {n_: {k: float(np.mean(v)) for k, v in dct.items()} for n_, dct in rj.items()}

    # ---- predictions (docs/EVAL_PLAN_X1FAKE.md, section 6) ----
    ov, wq = "openvoice_v2_x1", "without_qwen3_tts"
    xf1 = {room: {"miss": V("b1", f"{ov}/miss/{room}"), "minus_anechoic": V("b1", f"{ov}/miss/{room}") - V("b1", f"{ov}/miss/AnechoicChamber"),
                  "minus_anechoic_ci": CI("b1", f"{ov}/miss/{room}-AnechoicChamber")} for room in REVERB}
    d_bal = BAL[("b1", "all")] - BAL[("b1_C", "all")]
    xf5 = {c: {"dance_minus_anechoic": V("b1", f"{c}/miss/DanceStudio") - V("b1", f"{c}/miss/AnechoicChamber"),
               "ci": CI("b1", f"{c}/miss/DanceStudio-AnechoicChamber")} for c in ("xtts_v2_x1", "qwen3_tts_x1")}
    xf4 = {n: {c: V(n, f"{c}/miss/all") for c in ("mms_tts_kor_x1", "knnvc_x1")} for n in ("b1", "b1_C")}
    xf6 = {n: V(n, "qwen3_tts_x1/miss/all", wq) for n in ("b1", "b1_C")}
    xf8 = {c: RJ["maha"][f"auroc/{c}/all"] for c in cells}
    xf9 = {n: {c: V(n, f"{c}/balanced/all") for c in cells} for n in ("aasist_asis", "aasist_cal")}
    d10 = REPS[("b1", "all", f"{ov}/miss/reverb")] - REPS[("b1_RN", "all", f"{ov}/miss/reverb")]
    pred = {
        "XF1": {"b1_openvoice_v2": xf1, "anechoic_miss": V("b1", f"{ov}/miss/AnechoicChamber"),
                "holds": all(v["miss"] >= 50 and v["minus_anechoic"] >= 30 and v["minus_anechoic_ci"][0] > 0 for v in xf1.values())},
        "XF2": {"mean_balanced": {n: V(n, "mean_balanced") for n in ("b1", "b1_C")}, "mean_miss": {n: V(n, "mean_miss") for n in ("b1", "b1_C")},
                "fa_paired_real": {n: V(n, "fa/all") for n in ("b1", "b1_C")},
                "b1_minus_b1_C": V("b1", "mean_balanced") - V("b1_C", "mean_balanced"), "b1_minus_b1_C_ci": ci(d_bal),
                "holds": V("b1", "mean_balanced") - V("b1_C", "mean_balanced") >= 5},
        "XF3": {"b1_C_openvoice_v2_miss_reverberant_rooms": V("b1_C", f"{ov}/miss/reverb"), "ci": CI("b1_C", f"{ov}/miss/reverb"),
                "holds": V("b1_C", f"{ov}/miss/reverb") >= 30},
        "XF4": {"miss": xf4, "holds": all(v < 10 for x in xf4.values() for v in x.values())},
        "XF5": {"b1": xf5, "holds": any(v["dance_minus_anechoic"] >= 20 and v["ci"][0] > 0 for v in xf5.values())},
        "XF6": {"miss_qwen3_tts_x1_held_out": xf6, "holds": all(v >= 90 for v in xf6.values())},
        "XF7": {"nii_asis_miss": {c: V("nii_asis", f"{c}/miss/all") for c in ("qwen3_tts_x1", "knnvc_x1")},
                "holds": V("nii_asis", "qwen3_tts_x1/miss/all") >= 80 and V("nii_asis", "knnvc_x1/miss/all") < 10},
        "XF8": {"maha_auroc_paired_real_vs_fake": xf8, "holds": sum(v < 50 for v in xf8.values()) >= 4},
        "XF9": {"balanced": xf9, "holds": all(v >= 40 for x in xf9.values() for v in x.values())},
        "XF10": {"openvoice_v2_miss_reverberant_rooms": {n: V(n, f"{ov}/miss/reverb") for n in ("b1", "b1_RN")},
                 "b1_minus_b1_RN": V("b1", f"{ov}/miss/reverb") - V("b1_RN", f"{ov}/miss/reverb"), "ci": ci(d10),
                 "holds": V("b1", f"{ov}/miss/reverb") - V("b1_RN", f"{ov}/miss/reverb") >= 20 and ci(d10)[0] > 0}}
    if not a.smoke:      # the +RN systems rebuilt here against the stored values of run_aug.py (fold "all", c0)
        for n_, f_ in (("b1_RN", "aug_eval.json"), ("b1_C_RN", "aug_c_eval.json")):
            ref = json.load(open(os.path.join(ROOT, "results", f_), encoding="utf-8"))["systems"][n_]["rate"]["all"]
            check[f"{n_}_fa_real_here_vs_run_aug"] = {k: [V(n_, f"fa_known_corpus/{k}"), ref[k]["c0"]["mean"]] for k in ("zeroth", "fleurs")}

    L = []
    P = lambda s="": L.append(s)
    n_of = {c: len(fake[c]) for c in cells}
    P(f"{'SMOKE: FLEURS dev rows stand in for X1, one seed. NOT A RESULT' if a.smoke else 'eval'}; fakes made from X1 material against the "
      f"{len(real)} paired real X1 utterances ({len(sents)} sentences); values in %, mean over seeds; intervals: bootstrap over sentences")
    P(f"files: " + ", ".join(f"{c} {n}" for c, n in n_of.items()) + f"; rooms: {', '.join(ROOMS)} (no / moderate / high reverberation)")
    P("\n=== FALSE ALARM on the paired real X1 speech, models trained on all five generators ===")
    P(f"{'system':42s}{'all':>7s}{'95% interval':>16s}" + "".join(f"{r_[:9]:>11s}" for r_ in ROOMS))
    for name in systems:
        P(f"{LABEL[name]:42s}{V(name, 'fa/all'):7.1f}   [{CI(name, 'fa/all')[0]:5.1f}, {CI(name, 'fa/all')[1]:5.1f}]"
          + "".join(f"{V(name, f'fa/{r_}'):11.1f}" for r_ in ROOMS))
    for c in cells:
        P(f"\n=== MISS on {c} (n = {n_of[c]}), models trained on all five generators ===")
        P(f"{'system':42s}{'all':>7s}{'95% interval':>16s}" + "".join(f"{r_[:9]:>11s}" for r_ in ROOMS) + f"{'balanced':>10s}{'EER':>7s}")
        for name in systems:
            P(f"{LABEL[name]:42s}{V(name, f'{c}/miss/all'):7.1f}   [{CI(name, f'{c}/miss/all')[0]:5.1f}, {CI(name, f'{c}/miss/all')[1]:5.1f}]"
              + "".join(f"{V(name, f'{c}/miss/{r_}'):11.1f}" for r_ in ROOMS) + f"{V(name, f'{c}/balanced/all'):10.1f}{V(name, f'{c}/eer'):7.1f}")
    P("\n=== mean over the five cells, models trained on all five generators ===")
    P(f"{'system':42s}{'miss':>7s}{'FA real':>9s}{'balanced':>10s}{'95% interval':>16s}")
    for name in systems:
        P(f"{LABEL[name]:42s}{V(name, 'mean_miss'):7.1f}{V(name, 'fa/all'):9.1f}{V(name, 'mean_balanced'):10.1f}"
          f"   [{CI(name, 'mean_balanced')[0]:5.1f}, {CI(name, 'mean_balanced')[1]:5.1f}]")
    P("\n=== generator NOT in training (leave-one-out model): miss on that generator's X1 fakes | false alarm on the paired real speech ===")
    P(f"{'system':36s}{'held out':>14s}{'miss':>7s}{'95% interval':>16s}" + "".join(f"{r_[:9]:>11s}" for r_ in ROOMS) + f"{'FA real':>9s}{'balanced':>10s}")
    for name in LOO:
        for g in G:
            f_, c = f"without_{g}", g + "_x1"
            P(f"{LABEL[name]:36s}{g:>14s}{V(name, f'{c}/miss/all', f_):7.1f}   [{CI(name, f'{c}/miss/all', f_)[0]:5.1f}, {CI(name, f'{c}/miss/all', f_)[1]:5.1f}]"
              + "".join(f"{V(name, f'{c}/miss/{r_}', f_):11.1f}" for r_ in ROOMS) + f"{V(name, 'fa/all', f_):9.1f}{V(name, f'{c}/balanced/all', f_):10.1f}")
    P("\n=== room minus anechoic chamber, miss in points [95% interval], models trained on all five generators ===")
    for name in ("b1", "b1_C", "b1_RN", "b1_C_RN", "b3", "b2", "b2_C", "nii_asis"):
        for c in cells:
            P(f"{LABEL[name]:42s}{c:18s}" + "   ".join(
                f"{r_[:9]} {V(name, f'{c}/miss/{r_}') - V(name, f'{c}/miss/AnechoicChamber'):+6.1f} [{CI(name, f'{c}/miss/{r_}-AnechoicChamber')[0]:+6.1f}, "
                f"{CI(name, f'{c}/miss/{r_}-AnechoicChamber')[1]:+6.1f}]" for r_ in REVERB))
    P("\n=== miss by take (second digit of the file name), models trained on all five generators ===")
    for name in ("b1", "b1_C"):
        for c in cells:
            P(f"{LABEL[name]:42s}{c:18s}" + "".join(f"{V(name, f'{c}/miss/take{t}'):8.1f}" for t in takes))
    P("\n=== median of (score - threshold), positive = called generated; models trained on all five generators ===")
    P(f"{'system':28s}{'group':20s}" + "".join(f"{r_[:9]:>11s}" for r_ in ROOMS))
    for name in ("b1", "b1_C", "b1_RN", "b1_C_RN", "b3", "b2", "b2_C"):
        P(f"{LABEL[name][:27]:28s}{'paired real':20s}" + "".join(f"{V(name, f'gap_real/{r_}'):11.2f}" for r_ in ROOMS))
        for c in cells:
            P(f"{'':28s}{c:20s}" + "".join(f"{V(name, f'{c}/gap_fake/{r_}'):11.2f}" for r_ in ROOMS))
    P(f"\n=== reject scores, B1 features, shrink {a.shrink}, k {a.k}, quantile {a.q}: share rejected (%) ===")
    P(f"{'group':40s}" + "".join(f"{n_:>8s}" for n_ in SCORES))
    for g_ in groups:
        P(f"{g_:40s}" + "".join(f"{RJ[n_][f'reject/{g_}']:8.1f}" for n_ in SCORES))
    P("\nAUROC paired real X1 (negative) vs X1 fake (positive); below 50 = the real speech is farther from the training data")
    for c in cells:
        for k in ["all", *ROOMS]:
            P(f"{c + ' / ' + k:40s}" + "".join(f"{RJ[n_][f'auroc/{c}/{k}']:8.1f}" for n_ in SCORES))
    P("\n=== predictions (docs/EVAL_PLAN_X1FAKE.md, section 6) ===")
    for k, v in pred.items():
        P(f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}  {json.dumps({a_: b_ for a_, b_ in v.items() if a_ != 'holds'})}")
    P(f"\nchecks: {json.dumps(check)}")
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_X1FAKE.md", "split": d.ms, "seeds": a.seeds, "n_boot": a.n_boot, "generators": GEN, "rooms": ROOMS,
               "n": {"paired_real": len(real), "sentences": len(sents), **n_of}, "not_run": ["leave-one-out folds of b2, b2_C, b1_RN and b1_C_RN"],
               "check": check, "systems": R, "reject": {"settings": {"shrink": a.shrink, "k": a.k, "q": a.q}, "scores": RJ}, "predictions": pred},
              open(os.path.join(ROOT, "results", f"x1fake_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"x1fake_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/x1fake_{tag}.json, results/x1fake_{tag}.txt")


if __name__ == "__main__":
    main()
