"""Reverberation hypothesis: the existing systems on eval files that carry a test-time rendering
(docs/EVAL_PLAN_REVERB.md, sections 5 and 6).

Renderings (data/add_reverb.py): rvb_s, rvb_l = synthetic reverberation, weak and strong; noise30, noise20 =
additive pink noise.  They are applied to the eval c0 cells of Zeroth real speech and the five generators,
FLEURS real, X1 (OpenSLR 97, by room) and X2 (MInDS-14).  No system is retrained and no threshold is moved:
every system keeps the threshold of the leaderboard (rule R1 from the Zeroth dev c0 cells, or the model's own
decision).  Reported per system and rendering: false alarm on real speech, miss on the generators (held out /
seen), the EER inside one rendering, the paired change from c0 with a bootstrap interval, B1 by training
subset, the reject scores of run_reject.py, and the verdicts of the predictions RV1-RV9.

  python scripts/run_reverb.py --data_dir kdf_data --smoke   # code check WITHOUT the new files: existing dev cells
                                                             # (mulaw, vocos, bigvgan) stand in for the renderings,
                                                             # FLEURS dev real for X1 and X2; not a result
  python scripts/run_reverb.py --data_dir kdf_data           # eval, once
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
from evaluation.metrics import eer  # noqa: E402
from models.ood_scores import KNN, Mahalanobis  # noqa: E402
from run_arms import LogReg  # noqa: E402
from run_board import Data, lr_scorer  # noqa: E402

SETS = {"reverb": {"rend": ["c0", "rvb_s", "rvb_l", "noise30", "noise20"], "smoke_as": {"rvb_s": "mulaw", "rvb_l": "vocos", "noise30": "bigvgan", "noise20": "mulaw"},
                   "protocol": "protocol_reverb.csv", "part": "reverb_eval", "aasist": "results/scores_aasist_reverb.csv", "nii": "results/scores_nii_reverb.csv",
                   "show": ("rvb_l", "noise20"), "plan": "docs/EVAL_PLAN_REVERB.md", "out": "reverb", "title": "eval, reverberation hypothesis",
                   "desc": "renderings: c0 = none, rvb_s / rvb_l = synthetic reverberation weak / strong, noise30 / noise20 = pink noise at 30 / 20 dB SNR"},
        "room": {"rend": ["c0", "room_s", "room_m", "room_l"], "smoke_as": {"room_s": "mulaw", "room_m": "bigvgan", "room_l": "vocos"},
                 "protocol": "protocol_room.csv", "part": "room_eval", "aasist": "results/scores_aasist_room.csv", "nii": "results/scores_nii_room.csv",
                 "show": ("room_s", "room_l"), "plan": "docs/EVAL_PLAN_ROOM.md", "out": "room", "title": "eval, reverberation from simulated rooms",
                 "desc": "renderings: c0 = none, room_s / room_m / room_l = image-source room, small / medium / large (data/add_room.py)"}}
REND = SETS["reverb"]["rend"]                              # replaced in main() by the renderings of --set
NEW = REND[1:]
SMOKE_AS = SETS["reverb"]["smoke_as"]
ROOMS = {"AirbnbStudio": "x1_apartment", "AnechoicChamber": "x1_anechoic", "DanceStudio": "x1_dance"}
REAL = {"x1_anechoic": "X1 anechoic room", "x1_apartment": "X1 apartment", "x1_dance": "X1 dance studio", "x1": "X1 all rooms",
        "fleurs": "FLEURS real", "x2": "X2 MInDS-14", "zeroth": "Zeroth real"}
LABEL = {"b0": "B0 file statistics only + LR", "aasist_asis": "Z1a AASIST, as shipped", "aasist_cal": "Z1b AASIST, dev threshold",
         "nii_asis": "Z2a NII MMS-300M, as shipped", "nii_cal": "Z2b NII MMS-300M, dev threshold",
         "b1": "B1 frozen XLS-R + LR", "b3": "B3 frozen NII MMS-300M feats + LR", "b1_C": "B1-C two-corpus training"}
Q = "qwen3_tts"
SCORES = ["maha", "knn", "conf"]


def st(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def ci(rep):
    return [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))]


def rnd(o):
    """Rounded copy for printing."""
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    return round(float(o), 1) if isinstance(o, (float, np.floating)) else o


def group_of(r):
    s = r["system"]
    if s == "human":
        return ["zeroth"]
    if s == "human_fleurs":
        return ["fleurs"]
    if s == "human_slr97":
        return [ROOMS[r["cond"]], "x1"]
    if s == "human_minds14":
        return ["x2"]
    return [s]                                             # a generator in the Zeroth condition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--b3_feat", default="niimms300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--set", default="reverb", choices=list(SETS), help="which renderings: reverb (EVAL_PLAN_REVERB) or room (EVAL_PLAN_ROOM)")
    ap.add_argument("--aasist_scores", nargs="+", default=None)
    ap.add_argument("--nii_scores", nargs="+", default=None)
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check_only", action="store_true", help="load every input, check that all files are covered, score nothing")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    global REND, NEW, SMOKE_AS
    cfg = SETS[a.set]
    REND, NEW, SMOKE_AS = cfg["rend"], cfg["rend"][1:], cfg["smoke_as"]
    a.aasist_scores = a.aasist_scores or ["results/scores_aasist_all.csv", "results/scores_aasist_ext.csv", cfg["aasist"]]
    a.nii_scores = a.nii_scores or ["results/scores_nii_mms300m.csv", cfg["nii"]]
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    F, F3 = d.load_feats(a.feat), d.load_feats(a.b3_feat)

    def csvd(paths, col):
        out = {}
        for p in paths:
            out.update({r["utt_id"]: float(r[col]) for r in read_csv(os.path.join(ROOT, p))})
        return out

    # ---- rows: the c0 cells and the same utterances with every rendering ----
    if a.smoke:      # stand-ins from dev: the code runs, no new eval file is scored
        a.seeds, a.n_boot = a.seeds[:1], 50
        a.aasist_scores, a.nii_scores = a.aasist_scores[:1], a.nii_scores[:1]
        fc0 = sorted(d.cells[("human_fleurs", "c0")], key=lambda r: r["source_utt"])
        part = {r["source_utt"]: i % 4 for i, r in enumerate(fc0)}             # 0-2: the X1 rooms, 3: X2
        relabel = lambda r: (dict(r, system="human_slr97", cond=list(ROOMS)[part[r["source_utt"]]]) if part[r["source_utt"]] < 3
                             else dict(r, system="human_minds14", cond=""))
        base = [r for r in d.zm if r["rendering"] == "c0"] + fc0 + [relabel(r) for r in fc0]
        new = []
        for nr, er in SMOKE_AS.items():
            fs = [dict(r, rendering=nr) for r in d.fm_real if r["rendering"] == er]
            new += [dict(r, rendering=nr) for r in d.zm if r["rendering"] == er] + fs + [relabel(r) for r in fs]
    else:
        ext = read_csv(os.path.join(d.D, "protocol_ext.csv"))
        new = read_csv(os.path.join(d.D, cfg["protocol"]))
        d.te = d.te + ext + new                             # before the scorers are built: they score every row of d.te
        for tag, FF in [(a.feat, F), (a.b3_feat, F3)]:
            for part in ["ext_eval", cfg["part"]]:
                z = np.load(os.path.join(d.D, "feats", f"{tag}_{part}.npz"), allow_pickle=True)
                FF.update(dict(zip(z["utt_id"], z["X"])))
        base = [r for r in d.zm if r["rendering"] == "c0"] + d.cells[("human_fleurs", "c0")] + ext
    A_s, A_m, N = csvd(a.aasist_scores, "score"), csvd(a.aasist_scores, "margin"), csvd(a.nii_scores, "score")
    cells = {}
    for r in base + new:
        for g in group_of(r):
            cells.setdefault((g, r["rendering"]), []).append(r)
    groups = list(REAL) + G
    for g in groups:
        for rd in REND:
            cells[(g, rd)].sort(key=lambda r: r["source_utt"])
            assert [r["source_utt"] for r in cells[(g, rd)]] == [r["source_utt"] for r in cells[(g, "c0")]], f"{g}/{rd}: not the utterances of c0"
    n = {g: len(cells[(g, "c0")]) for g in groups}
    ids = [r["utt_id"] for r in d.te]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = {key: np.array([pos_of[r["utt_id"]] for r in rows]) for key, rows in cells.items() if key[0] in groups and key[1] in REND}
    if a.check_only:                                       # inputs only: no score is computed or shown
        for nm, dct in [("features " + a.feat, F), ("features " + a.b3_feat, F3), ("AASIST scores", A_s), ("NII scores", N)]:
            print(f"{nm}: {sum(u not in dct for u in ids)} of {len(ids)} files missing")
        print("files per rendering:", n, "\ncells:", len(ix), "renderings:", REND)
        return

    # ---- bootstrap units: Zeroth speakers, FLEURS sentences, X1 and X2 utterances; one draw per corpus, shared by all systems ----
    corp = lambda g: "X1" if g.startswith("x1") else "X2" if g == "x2" else "F" if g == "fleurs" else "Z"
    unit = lambda g, r: r["source_utt"] if corp(g) in ("X1", "X2") else r["speaker"]
    names = {}
    for g in groups:
        names.setdefault(corp(g), set()).update(unit(g, r) for r in cells[(g, "c0")])
    cidx = {c: {u: i for i, u in enumerate(sorted(v))} for c, v in names.items()}
    rng = np.random.default_rng(2026)
    C = {c: rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=a.n_boot).astype(float) for c, v in cidx.items()}
    cl = {g: np.array([cidx[corp(g)][unit(g, r)] for r in cells[(g, "c0")]]) for g in groups}

    def rep(g, e):
        """Bootstrap replicates (in %) of the mean of the per-file values e of group g."""
        Cg = C[corp(g)]
        return 100 * (Cg @ np.bincount(cl[g], weights=e, minlength=Cg.shape[1])) / np.maximum(Cg @ np.bincount(cl[g], minlength=Cg.shape[1]), 1.0)

    folds = d.folds
    logo = [f for f, _ in folds if f != "all"]
    views = lambda g: {"logo": logo, "all": ["all"]} if g in REAL else {"heldout": [f"without_{g}"], "seen": ["all"]}
    stat = lambda r: np.array([float(r[k]) for k in STAT_FIELDS])
    systems = {"b0": ("A", a.seeds, lr_scorer(d, stat, "A")),
               "aasist_asis": ("A", [0], lambda f, s, sd: (A_m, 0.0)), "aasist_cal": ("A", [0], lambda f, s, sd: (A_s, None)),
               "nii_asis": ("A", [0], lambda f, s, sd: (N, 0.0)), "nii_cal": ("A", [0], lambda f, s, sd: (N, None)),
               "b1": ("A", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "A")),
               "b3": ("A", a.seeds, lr_scorer(d, lambda r: F3[r["utt_id"]], "A")),
               "b1_C": ("C", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "C"))}

    R, RP = {}, {}                                         # results; bootstrap replicates [(system, view, group, rendering)]
    for name, (arm, seeds, run) in systems.items():
        E, EE, MG = {}, {}, {}                             # [(fold, group, rendering)] -> per-seed 0/1 errors; [(fold, generator, rendering)] -> per-seed EER;
        for fold, seen in folds:                           # MG [(fold, group, rendering)] -> per-seed median of (score - threshold)
            for seed in seeds:
                S, fixed = run(fold, seen, seed)
                assert all(u in S for u in ids), f"{name}: scores do not cover every file"
                tau = d.tau_r1(S, seen, seed, arm) if fixed is None else fixed
                s = np.array([S[u] for u in ids])
                for (g, rd), i_ in ix.items():
                    E.setdefault((fold, g, rd), []).append(((s[i_] >= tau) if g in REAL else (s[i_] < tau)).astype(float))
                    MG.setdefault((fold, g, rd), []).append(float(np.median(s[i_] - tau)))
                for g in G:
                    for rd in REND:
                        hz, vz = s[ix[("zeroth", rd)]], s[ix[(g, rd)]]
                        EE.setdefault((fold, g, rd), []).append(100 * eer(np.r_[np.zeros(len(hz)), np.ones(len(vz))], np.r_[hz, vz])[0])
        rec = {"label": LABEL[name], "arm": arm, "seeds": seeds, "rate": {}, "change": {}, "eer": {}}
        for g in groups:
            for view, fl in views(g).items():
                for rd in REND:
                    v = st(np.mean([[100 * e.mean() for e in E[(f, g, rd)]] for f in fl], 0))        # per-seed values
                    RP[(name, view, g, rd)] = rep(g, np.mean([np.mean(E[(f, g, rd)], 0) for f in fl], 0))
                    v["ci"] = ci(RP[(name, view, g, rd)])
                    rec["rate"].setdefault(view, {}).setdefault(g, {})[rd] = v
                for rd in NEW:
                    rec["change"].setdefault(view, {}).setdefault(g, {})[rd] = {
                        "mean": rec["rate"][view][g][rd]["mean"] - rec["rate"][view][g]["c0"]["mean"],
                        "ci": ci(RP[(name, view, g, rd)] - RP[(name, view, g, "c0")])}
        for g in G:
            for view, fl in views(g).items():
                rec["eer"].setdefault(view, {})[g] = {rd: float(np.mean([EE[(f, g, rd)] for f in fl])) for rd in REND}
        # descriptive, added after the first scoring: every model on its own, and the distance of the scores from the threshold
        rec["rate_by_fold"] = {f: {g: {rd: float(np.mean([100 * e.mean() for e in E[(f, g, rd)]])) for rd in REND} for g in groups} for f, _ in folds}
        rec["margin_median_by_fold"] = {f: {g: {rd: float(np.mean(MG[(f, g, rd)])) for rd in REND} for g in groups} for f, _ in folds}
        R[name] = rec
        print(f"  {name} done", flush=True)

    # ---- B1 by training subset ----
    Xte = np.stack([F[u] for u in ids])
    subsets = [s for k in range(1, len(G) + 1) for s in itertools.combinations(G, k)]
    if a.smoke:
        subsets = [subsets[0], subsets[3], subsets[7], subsets[-1]]
    runs = []
    for sub in subsets:
        for seed in a.seeds:
            neg, pos = d.train_rows(list(sub), seed)
            m = LogReg().fit(np.stack([F[r["utt_id"]] for r in neg + pos]), np.r_[np.zeros(len(neg)), np.ones(len(pos))])
            s = m.decision_function(Xte)
            tau = d.tau_r1(dict(zip(ids, s)), list(sub), seed)
            runs.append({"train": list(sub), "seed": seed,
                         "fa": {g: {rd: 100 * float((s[ix[(g, rd)]] >= tau).mean()) for rd in REND} for g in REAL},
                         "miss": {g: {rd: 100 * float((s[ix[(g, rd)]] < tau).mean()) for rd in REND} for g in G}})
    print("  subsets done", flush=True)
    # descriptive, added after the first scoring: miss on a generator that is in training / not in training, by whether qwen3_tts is in training
    miss_q = {}
    for g in G:
        for where, inside in [("seen", True), ("heldout", False)]:
            for key, has_q in [("with_qwen", True), ("without_qwen", False)]:
                rs = [r for r in runs if (g in r["train"]) == inside and (Q in r["train"]) == has_q]
                if rs:
                    miss_q.setdefault(g, {}).setdefault(where, {})[key] = {
                        "n_subsets": len({tuple(r["train"]) for r in rs}), **{rd: float(np.mean([r["miss"][g][rd] for r in rs])) for rd in REND}}
    by_q = {}
    for key, has_q in [("with_qwen", True), ("without_qwen", False)]:
        rs = [r for r in runs if (Q in r["train"]) == has_q]
        by_q[key] = {"n_subsets": len({tuple(r["train"]) for r in rs}),
                     "fa": {g: {rd: float(np.mean([r["fa"][g][rd] for r in rs])) for rd in REND} for g in REAL}}
    single = {r0[0]: {g: {rd: float(np.mean([r["fa"][g][rd] for r in runs if r["train"] == list(r0)])) for rd in REND} for g in REAL}
              for r0 in subsets if len(r0) == 1}

    # ---- reject scores of run_reject.py (B1 features) on the same cells ----
    devc = lambda s_: np.array([pos_of[r["utt_id"]] for r in d.dev if r["system"] == s_ and r["rendering"] == "c0"])
    need = np.unique(np.concatenate(list(ix.values()) + [devc(s_) for s_ in ["human"] + G]))     # rows that are measured or set a threshold
    loc = lambda arr: np.searchsorted(need, arr)
    Xn, ids_n = Xte[need].astype(np.float64), [ids[i] for i in need]
    rj = {}                                                # [score][(fold, group, rendering)] -> list over seeds of (pass, fake, reject)
    for fold, seen in folds:
        for seed in a.seeds:
            neg, pos = d.train_rows(seen, seed)
            Xtr = np.stack([F[r["utt_id"]] for r in neg + pos]).astype(np.float64)
            m = LogReg().fit(Xtr, np.r_[np.zeros(len(neg)), np.ones(len(pos))])
            s = m.decision_function(Xn)
            tau = d.tau_r1(dict(zip(ids_n, s)), seen, seed)
            mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1) + 1e-8
            Ztr, Zte = (Xtr - mu) / sd, (Xn - mu) / sd
            ood = {"maha": Mahalanobis(a.shrink).fit(Ztr, [r["system"] for r in neg + pos]).score(Zte),
                   "knn": KNN(a.k).fit(Ztr).score(Zte), "conf": -np.abs(s - tau)}
            known_dev = loc(np.concatenate([devc("human")] + [devc(g) for g in seen]))
            for sc in SCORES:
                tq = float(np.quantile(ood[sc][known_dev], a.q))
                for (g, rd), i_ in ix.items():
                    j = loc(i_)
                    rej = ood[sc][j] >= tq
                    rj.setdefault(sc, {}).setdefault((fold, g, rd), []).append(
                        (100 * float((~rej & (s[j] < tau)).mean()), 100 * float((~rej & (s[j] >= tau)).mean()), 100 * float(rej.mean())))
        print(f"  reject {fold} done", flush=True)
    rjm = {sc: {g: {rd: dict(zip(["pass", "fake", "reject"],
                                 np.mean([np.mean(rj[sc][(f, g, rd)], 0) for f in (logo if g in REAL else [f"without_{g}"])], 0).tolist()))
                    for rd in REND} for g in groups} for sc in SCORES}

    # ---- predictions RV1-RV9 (docs/EVAL_PLAN_REVERB.md, section 6) ----
    rate = lambda nm, view, g, rd: R[nm]["rate"][view][g][rd]["mean"]
    chg = lambda nm, view, g, rd: R[nm]["change"][view][g][rd]
    AN = "x1_anechoic"
    PR = {}
    if a.set == "reverb":
        c0, vs, vl = (rate("b1", "logo", AN, rd) for rd in ["c0", "rvb_s", "rvb_l"])
        PR["RV1"] = {"c0": c0, "rvb_s": vs, "rvb_l": vl, "change_rvb_l": chg("b1", "logo", AN, "rvb_l"),
                     "holds": bool(vl <= c0 / 2 and chg("b1", "logo", AN, "rvb_l")["ci"][1] < 0 and c0 >= vs >= vl)}
        c0, vl = rate("b3", "logo", AN, "c0"), rate("b3", "logo", AN, "rvb_l")
        PR["RV2"] = {"c0": c0, "rvb_l": vl, "change_rvb_l": chg("b3", "logo", AN, "rvb_l"),
                     "holds": bool(vl <= c0 / 2 and chg("b3", "logo", AN, "rvb_l")["ci"][1] < 0)}
        dn = ci(RP[("b1", "logo", AN, "noise20")] - RP[("b1", "logo", AN, "rvb_l")])
        less = lambda rd: bool(chg("b1", "logo", AN, rd)["ci"][1] < 0)
        PR["RV3"] = {"noise20": rate("b1", "logo", AN, "noise20"), "rvb_l": rate("b1", "logo", AN, "rvb_l"),
                     "noise20_minus_rvb_l": rate("b1", "logo", AN, "noise20") - rate("b1", "logo", AN, "rvb_l"), "ci": dn,
                     "reduced_under_rvb_l": less("rvb_l"), "reduced_under_noise20": less("noise20"),
                     "change_noise20": chg("b1", "logo", AN, "noise20"),
                     "holds": bool(rate("b1", "logo", AN, "noise20") > rate("b1", "logo", AN, "rvb_l") and dn[0] > 0)}
        wq, nq = by_q["with_qwen"]["fa"], by_q["without_qwen"]["fa"]
        worst_nq = max(nq[g][rd] for g in ROOMS.values() for rd in NEW)
        PR["RV4"] = {"with_qwen_c0": wq[AN]["c0"], "with_qwen_rvb_l": wq[AN]["rvb_l"], "without_qwen_max_rooms_renderings": worst_nq,
                     "holds": bool(wq[AN]["rvb_l"] <= wq[AN]["c0"] / 2 and worst_nq <= 5)}
        dq = chg("b1", "seen", Q, "rvb_l")
        others = float(np.mean([chg("b1", "seen", g, "rvb_l")["mean"] for g in G if g != Q]))
        rise = lambda g: RP[("b1", "seen", g, "rvb_l")] - RP[("b1", "seen", g, "c0")]
        PR["RV5"] = {"qwen_c0": rate("b1", "seen", Q, "c0"), "qwen_rvb_l": rate("b1", "seen", Q, "rvb_l"), "qwen_change": dq,
                     "other_four_mean_change": others, "qwen_minus_others_ci": ci(rise(Q) - np.mean([rise(g) for g in G if g != Q], 0)),
                     "holds": bool(dq["mean"] >= 20 and dq["ci"][0] > 0 and dq["mean"] > others)}
        da = chg("aasist_cal", "logo", AN, "rvb_l")
        PR["RV6"] = {"c0": rate("aasist_cal", "logo", AN, "c0"), "rvb_l": rate("aasist_cal", "logo", AN, "rvb_l"), "change_rvb_l": da,
                     "holds": bool(da["mean"] >= 20 and da["ci"][0] > 0)}
        worst = max((rate("nii_asis", "logo", g, rd), g, rd) for g in REAL for rd in REND)
        PR["RV7"] = {"max_false_alarm": worst[0], "at": f"{worst[1]}/{worst[2]}", "holds": bool(worst[0] <= 2)}
        zmax = max(rate("b1", "logo", "zeroth", rd) for rd in NEW)
        PR["RV8"] = {"fleurs_change_rvb_l": chg("b1", "logo", "fleurs", "rvb_l"), "x2_change_rvb_l": chg("b1", "logo", "x2", "rvb_l"),
                     "zeroth_max_over_renderings": zmax,
                     "holds": bool(chg("b1", "logo", "fleurs", "rvb_l")["mean"] <= -10 and chg("b1", "logo", "x2", "rvb_l")["mean"] <= -10 and zmax <= 5)}
        PR["RV9"] = {"maha_reject_zeroth_c0": rjm["maha"]["zeroth"]["c0"]["reject"], "maha_reject_zeroth_rvb_l": rjm["maha"]["zeroth"]["rvb_l"]["reject"],
                     "holds": bool(rjm["maha"]["zeroth"]["rvb_l"]["reject"] >= 50)}
    else:                                                  # ---- predictions RM1-RM8 (docs/EVAL_PLAN_ROOM.md, section 6) ----
        RL = "room_l"
        seq = [rate("b1", "logo", AN, rd) for rd in REND]
        PR["RM1"] = {**dict(zip(REND, seq)), "change_room_l": chg("b1", "logo", AN, RL),
                     "holds": bool(seq[-1] <= seq[0] / 2 and chg("b1", "logo", AN, RL)["ci"][1] < 0 and all(x >= y for x, y in zip(seq, seq[1:])))}
        c0, vl = rate("b3", "logo", AN, "c0"), rate("b3", "logo", AN, RL)
        PR["RM2"] = {"c0": c0, "room_l": vl, "change_room_l": chg("b3", "logo", AN, RL), "holds": bool(vl <= c0 / 2 and chg("b3", "logo", AN, RL)["ci"][1] < 0)}
        rise = {g: chg("b1", "seen", g, RL) for g in G}
        PR["RM3"] = {"change_room_l_by_generator": rise, "holds": bool(all(v["mean"] >= 20 and v["ci"][0] > 0 for v in rise.values()))}
        da = chg("aasist_cal", "logo", AN, RL)
        PR["RM4"] = {"c0": rate("aasist_cal", "logo", AN, "c0"), "room_l": rate("aasist_cal", "logo", AN, RL), "change_room_l": da,
                     "holds": bool(da["mean"] >= 20 and da["ci"][0] > 0)}
        zmax = max(rate("b1", "logo", "zeroth", rd) for rd in NEW)
        PR["RM5"] = {"fleurs_change_room_l": chg("b1", "logo", "fleurs", RL), "x2_change_room_l": chg("b1", "logo", "x2", RL), "zeroth_max_over_renderings": zmax,
                     "holds": bool(chg("b1", "logo", "fleurs", RL)["mean"] <= -10 and chg("b1", "logo", "x2", RL)["mean"] <= -10 and zmax <= 5)}
        PR["RM6"] = {"maha_reject_zeroth_c0": rjm["maha"]["zeroth"]["c0"]["reject"], "maha_reject_zeroth_room_l": rjm["maha"]["zeroth"][RL]["reject"],
                     "holds": bool(rjm["maha"]["zeroth"][RL]["reject"] >= 50)}
        wq, nq = by_q["with_qwen"]["fa"], by_q["without_qwen"]["fa"]
        worst_nq = max(nq[g][rd] for g in ROOMS.values() for rd in NEW)
        PR["RM7"] = {"with_qwen_c0": wq[AN]["c0"], "with_qwen_room_l": wq[AN][RL], "without_qwen_max_rooms_renderings": worst_nq,
                     "holds": bool(wq[AN][RL] <= wq[AN]["c0"] / 2 and worst_nq <= 5)}
        worst = max((rate("nii_asis", "logo", g, rd), g, rd) for g in REAL for rd in REND)
        PR["RM8"] = {"max_false_alarm": worst[0], "at": f"{worst[1]}/{worst[2]}", "holds": bool(worst[0] <= 2)}

    # ---- report ----
    L = []
    P = lambda s="": L.append(s)
    fc = lambda c: "[%.1f, %.1f]" % tuple(c)
    S1, S2 = cfg["show"]
    head = f"{'system':36s}" + "".join(f"{rd:>9s}" for rd in REND) + f"{S1 + ' - c0':>13s}{'[95% interval]':>17s}{S2 + ' - c0':>14s}{'[95% interval]':>17s}"

    def block(view, g):
        P(head)
        for nm, r in R.items():
            v, ch = r["rate"][view][g], r["change"][view][g]
            P(f"{r['label']:36s}" + "".join(f"{v[rd]['mean']:9.1f}" for rd in REND) + f"{ch[S1]['mean']:13.1f}{fc(ch[S1]['ci']):>17s}"
              f"{ch[S2]['mean']:14.1f}{fc(ch[S2]['ci']):>17s}")

    P(f"{'SMOKE: existing dev cells stand in for the renderings and for X1, X2; one seed. NOT A RESULT' if a.smoke else cfg['title']}; "
      f"values in %; thresholds as on the leaderboard (R1 from Zeroth dev c0, or the model's own decision)")
    P(cfg["desc"])
    P(f"files per rendering: " + ", ".join(f"{REAL.get(g, g)} {n[g]}" for g in groups) +
      f"; 95% interval: paired bootstrap, {a.n_boot} draws (Zeroth speakers, FLEURS sentences, X1 and X2 utterances)")
    for view, title in [("logo", "mean of the five leave-one-out models"), ("all", "model trained on all five generators")]:
        for g in REAL:
            P(f"\n=== FALSE ALARM on {REAL[g]} ({n[g]} files): {title} ===")
            block(view, g)
    for view, title in [("heldout", "generator NOT in training (leave-one-out model)"), ("seen", "generator in training (model trained on all five)")]:
        for g in G:
            P(f"\n=== MISS on {g} fakes, Zeroth condition ({n[g]} files): {title} ===")
            block(view, g)
    P("\n=== EER inside one rendering: Zeroth real (rendering r) against the generator (rendering r);  generator held out  |  generator seen ===")
    for nm, r in R.items():
        P(r["label"])
        P(f"   {'generator':14s}" + "".join(f"{rd:>9s}" for rd in REND) + "   |" + "".join(f"{rd:>9s}" for rd in REND))
        for g in G:
            P(f"   {g:14s}" + "".join(f"{r['eer']['heldout'][g][rd]:9.1f}" for rd in REND) + "   |" + "".join(f"{r['eer']['seen'][g][rd]:9.1f}" for rd in REND))
    P(f"\n=== B1 by training subset: false alarm on real speech, mean of the subsets with {Q} ({by_q['with_qwen']['n_subsets']}) and without ({by_q['without_qwen']['n_subsets']}) ===")
    P(f"{'group':20s}{'Qwen in training':>18s}" + "".join(f"{rd:>9s}" for rd in REND))
    for g in REAL:
        for key, lab in [("with_qwen", "yes"), ("without_qwen", "no")]:
            P(f"{REAL[g]:20s}{lab:>18s}" + "".join(f"{by_q[key]['fa'][g][rd]:9.1f}" for rd in REND))
    P(f"\n=== B1 trained on ONE generator: false alarm on {REAL[AN]} ===")
    P(f"{'trained on':20s}" + "".join(f"{rd:>9s}" for rd in REND))
    for g0, row in single.items():
        P(f"{g0:20s}" + "".join(f"{row[AN][rd]:9.1f}" for rd in REND))
    P("\n--- descriptive, added after the first scoring (no prediction) ---")
    P(f"\n=== B1 by training subset: MISS on a generator, mean of the subsets with / without {Q} in training ===")
    P(f"{'generator':14s}{'generator is':>14s}{'Qwen in training':>18s}{'subsets':>9s}" + "".join(f"{rd:>9s}" for rd in REND))
    for g in G:
        for where, lab in [("seen", "in training"), ("heldout", "held out")]:
            for key, ql in [("with_qwen", "yes"), ("without_qwen", "no")]:
                if key in miss_q.get(g, {}).get(where, {}):
                    v = miss_q[g][where][key]
                    P(f"{g:14s}{lab:>14s}{ql:>18s}{v['n_subsets']:9d}" + "".join(f"{v[rd]:9.1f}" for rd in REND))
    for nm, fold, title in [("b1", "all", "B1 trained on all five generators"), ("b1", f"without_{Q}", f"B1 trained without {Q}"),
                            ("b3", "all", "B3 trained on all five generators"), ("nii_asis", "all", "Z2a NII MMS-300M as shipped (threshold 0)"),
                            ("aasist_cal", "all", "Z1b AASIST, dev threshold")]:
        P(f"\n=== {title}: error rate in %  |  median of (score - threshold), positive = called generated ===")
        P(f"{'group':20s}" + "".join(f"{rd:>9s}" for rd in REND) + "   |" + "".join(f"{rd:>9s}" for rd in REND))
        for g in groups:
            rb, mg = R[nm]["rate_by_fold"][fold][g], R[nm]["margin_median_by_fold"][fold][g]
            P(f"{REAL.get(g, g + ' fakes'):20s}" + "".join(f"{rb[rd]:9.1f}" for rd in REND) + "   |" + "".join(f"{mg[rd]:9.2f}" for rd in REND))
    P("    error rate: false alarm for real speech, miss for fakes")
    P("\n=== reject scores (B1 features): passed as real / called fake / rejected ===")
    P("    real speech: mean of the five leave-one-out models; generators: the model that did not train on that generator")
    for sc in SCORES:
        P(sc)
        P(f"   {'group':20s}" + "".join(f"{rd:>22s}" for rd in REND))
        for g in groups:
            P(f"   {REAL.get(g, g + ' (held out)'):20s}" + "".join(f"{'%.1f / %.1f / %.1f' % tuple(rjm[sc][g][rd][k] for k in ['pass', 'fake', 'reject']):>22s}" for rd in REND))
    P(f"\n=== predictions ({cfg['plan']}, section 6) ===")
    for k, v in PR.items():
        P(f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}   " + json.dumps(rnd({x: y for x, y in v.items() if x != 'holds'})))
    if a.set == "reverb":
        P(f"   reading of RV1 with RV3: reduced under rvb_l = {PR['RV3']['reduced_under_rvb_l']}, reduced under noise20 = {PR['RV3']['reduced_under_noise20']}")
    print("\n".join(L))
    tag = cfg["out"] + ("_smoke" if a.smoke else "_eval")
    json.dump({"plan": cfg["plan"], "split": d.ms, "rule": "eer_on_seen", "generators": G, "seeds": a.seeds, "n_boot": a.n_boot,
               "renderings": REND, "n_files": n, "groups_real": REAL, "systems": R,
               "b1_subsets": {"by_qwen": by_q, "single_generator": single, "miss_by_qwen": miss_q, "runs": runs},
               "reject": {"shrink": a.shrink, "k": a.k, "q": a.q, "mean": rjm}, "predictions": PR},
              open(os.path.join(ROOT, "results", f"{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/{tag}.json, results/{tag}.txt")


if __name__ == "__main__":
    main()
