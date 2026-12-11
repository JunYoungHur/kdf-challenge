"""Training-time augmentation: does reverberation / noise in training repair the failures of LOG (19), (20)?
(docs/EVAL_PLAN_AUG.md)

Systems: B1 (frozen XLS-R 300M + logistic regression) trained on c0 only, and the same model with augmentation
copies of its training rows (data/add_aug.py): +R reverberation, +N pink noise, +RN reverberation, noise and both.
Threshold: rule R1 on the dev rows of the conditions the system trained on (dev c0 + the same kinds of dev copies).
Measured on the existing eval files: c0, the renderings of data/add_reverb.py (same construction as the
augmentation) and of data/add_room.py (image-source rooms, never used in training).

  python scripts/run_aug.py --data_dir kdf_data --smoke   # code check: dev cells stand in for the renderings, FLEURS dev
                                                          # real for X1 and X2, one seed; not a result
  python scripts/run_aug.py --data_dir kdf_data           # eval, once
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv  # noqa: E402
from evaluation.metrics import eer  # noqa: E402
from models.ood_scores import Mahalanobis  # noqa: E402
from run_arms import LogReg  # noqa: E402
from run_board import Data  # noqa: E402
from run_reverb import REAL, ROOMS, ci, group_of, rnd, st  # noqa: E402

REND = ["c0", "rvb_s", "rvb_l", "noise30", "noise20", "room_s", "room_m", "room_l"]
SMOKE_AS = {"rvb_s": "mulaw", "rvb_l": "vocos", "noise30": "bigvgan", "noise20": "mulaw", "room_s": "bigvgan", "room_m": "mulaw", "room_l": "vocos"}
SETS = {"A": {"arms": {"b1": [], "b1_R": ["aug_r"], "b1_N": ["aug_n"], "b1_RN": ["aug_r", "aug_n", "aug_rn"]}, "base": "b1", "main": "b1_RN", "out": "aug"},
        # plan section 8: two-corpus training (arm C of EVAL_PLAN_2CORPUS) with the same copies
        "C": {"arms": {"b1_C": [], "b1_C_RN": ["aug_r", "aug_n", "aug_rn"]}, "base": "b1_C", "main": "b1_C_RN", "out": "aug_c"}}
LABEL = {"b1": "B1 (c0 only)", "b1_R": "B1+R reverberation copies", "b1_N": "B1+N noise copies", "b1_RN": "B1+RN reverberation, noise, both",
         "b1_C": "B1-C two-corpus (c0 only)", "b1_C_RN": "B1-C+RN two-corpus + copies"}
Q = "qwen3_tts"
AN = "x1_anechoic"


def knn_score(Ztr, Zte, k, dev):
    """Same definition as models.ood_scores.KNN (distance to the k-th nearest training file on the unit sphere), on the GPU."""
    T = torch.nn.functional.normalize(torch.tensor(Ztr, dtype=torch.float32, device=dev), dim=1)
    out = []
    for i in range(0, len(Zte), 4096):
        q = torch.nn.functional.normalize(torch.tensor(Zte[i: i + 4096], dtype=torch.float32, device=dev), dim=1)
        kth = (q @ T.T).topk(k, dim=1).values[:, -1].double()
        out.append(torch.sqrt(torch.clamp(2 - 2 * kth, min=0.0)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arms", default="A", choices=list(SETS), help="A: Zeroth training (plan sections 1-5); C: two-corpus training (section 8)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    dev_t = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = SETS[a.arms]
    ARMS, BASE, MAIN, ARM = cfg["arms"], cfg["base"], cfg["main"], a.arms
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    F = d.load_feats(a.feat)
    npz = lambda part: dict(zip(*[np.load(os.path.join(d.D, "feats", f"{a.feat}_{part}.npz"), allow_pickle=True)[k] for k in ("utt_id", "X")]))
    for part in ["aug_train", "aug_dev"] + (["aug_fleurs_dev"] if ARM == "C" else []):
        F.update(npz(part))
    aug_rows = read_csv(os.path.join(d.D, "protocol_aug.csv")) + (read_csv(os.path.join(d.D, "protocol_aug_fleurs.csv")) if ARM == "C" else [])
    AUG = {(r["system"], r["source_utt"], r["rendering"], r["split"]): r for r in aug_rows}
    copies = lambda rows, kinds: [AUG[(r["system"], r["source_utt"], k, r["split"])] for r in rows for k in kinds]
    aug_dev = [r for r in AUG.values() if r["split"] == "dev"]

    # ---- measured rows ----
    if a.smoke:
        a.seeds, a.n_boot = a.seeds[:1], 50
        fc0 = sorted(d.cells[("human_fleurs", "c0")], key=lambda r: r["source_utt"])
        part = {r["source_utt"]: i % 4 for i, r in enumerate(fc0)}
        relabel = lambda r: (dict(r, system="human_slr97", cond=list(ROOMS)[part[r["source_utt"]]]) if part[r["source_utt"]] < 3
                             else dict(r, system="human_minds14", cond=""))
        base = [r for r in d.zm if r["rendering"] == "c0"] + fc0 + [relabel(r) for r in fc0]
        new = []
        for nr, er in SMOKE_AS.items():
            fs = [dict(r, rendering=nr) for r in d.fm_real if r["rendering"] == er]
            new += [dict(r, rendering=nr) for r in d.zm if r["rendering"] == er] + fs + [relabel(r) for r in fs]
        te = d.te + aug_dev
    else:
        ext = read_csv(os.path.join(d.D, "protocol_ext.csv"))
        new = read_csv(os.path.join(d.D, "protocol_reverb.csv")) + read_csv(os.path.join(d.D, "protocol_room.csv"))
        for part in ["ext_eval", "reverb_eval", "room_eval"]:
            F.update(npz(part))
        base = [r for r in d.zm if r["rendering"] == "c0"] + d.cells[("human_fleurs", "c0")] + ext
        te = d.te + ext + new + aug_dev
    ids, seen_id = [], set()
    for r in te:
        if r["utt_id"] not in seen_id:
            seen_id.add(r["utt_id"])
            ids.append(r["utt_id"])
    pos_of = {u: i for i, u in enumerate(ids)}
    Xte = np.stack([F[u] for u in ids]).astype(np.float64)
    cells = {}
    for r in base + new:
        for g in group_of(r):
            cells.setdefault((g, r["rendering"]), []).append(r)
    groups = list(REAL) + G
    for g in groups:
        for rd in REND:
            cells[(g, rd)].sort(key=lambda r: r["source_utt"])
            assert [r["source_utt"] for r in cells[(g, rd)]] == [r["source_utt"] for r in cells[(g, "c0")]], f"{g}/{rd}: not the utterances of c0"
    ix = {(g, rd): np.array([pos_of[r["utt_id"]] for r in cells[(g, rd)]]) for g in groups for rd in REND}
    ixf = {g: np.array([pos_of[r["utt_id"]] for r in d.cells[(g + "_fleurs", "c0")]]) for g in G}       # FLEURS-condition fakes, for the board value
    n = {g: len(cells[(g, "c0")]) for g in groups}
    print("files per rendering:", n, "| rows scored:", len(ids), flush=True)

    # ---- bootstrap units as in run_reverb.py ----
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
        Cg = C[corp(g)]
        return 100 * (Cg @ np.bincount(cl[g], weights=e, minlength=Cg.shape[1])) / np.maximum(Cg @ np.bincount(cl[g], minlength=Cg.shape[1]), 1.0)

    folds = d.folds
    logo = [f for f, _ in folds if f != "all"]
    views = lambda g: {"logo": logo, "all": ["all"]} if g in REAL else {"heldout": [f"without_{g}"], "seen": ["all"]}
    SC = ["maha", "knn"]
    R, RP = {}, {}
    for arm, kinds in ARMS.items():
        E, E0, EE, RJ, BD, TAU, NTR = {}, {}, {}, {}, {}, [], []
        for fold, seen in folds:
            for seed in a.seeds:
                neg, pos = d.train_rows(seen, seed, ARM)
                neg, pos = neg + copies(neg, kinds), pos + copies(pos, kinds)
                Xtr = np.stack([F[r["utt_id"]] for r in neg + pos]).astype(np.float64)
                m = LogReg().fit(Xtr, np.r_[np.zeros(len(neg)), np.ones(len(pos))])
                s = m.decision_function(Xte)
                real, fake = d.thr_rows(seen, seed, ARM)
                thr = lambda rr, ff: eer(np.r_[np.zeros(len(rr)), np.ones(len(ff))], np.array([s[pos_of[r["utt_id"]]] for r in rr + ff]))[1]
                tau0 = thr(real, fake)                                         # dev c0 only (descriptive)
                real_a, fake_a = real + copies(real, kinds), fake + copies(fake, kinds)
                tau = thr(real_a, fake_a)                                      # dev rows of the training conditions (the rule of the plan)
                TAU.append((float(tau), float(tau0)))
                NTR.append(len(neg) + len(pos))
                for (g, rd), i_ in ix.items():
                    E.setdefault((fold, g, rd), []).append(((s[i_] >= tau) if g in REAL else (s[i_] < tau)).astype(float))
                    E0.setdefault((fold, g, rd), []).append(100 * float(((s[i_] >= tau0) if g in REAL else (s[i_] < tau0)).mean()))
                for g in G:
                    for rd in REND:
                        hz, vz = s[ix[("zeroth", rd)]], s[ix[(g, rd)]]
                        EE.setdefault((fold, g, rd), []).append(100 * eer(np.r_[np.zeros(len(hz)), np.ones(len(vz))], np.r_[hz, vz])[0])
                if fold != "all":                                              # clean board value: the held-out generator, inside each corpus
                    g = fold[len("without_"):]
                    BD.setdefault(g, []).append(100 * np.mean([(s[ix[(g, "c0")]] < tau).mean(), (s[ix[("zeroth", "c0")]] >= tau).mean(),
                                                               (s[ixf[g]] < tau).mean(), (s[ix[("fleurs", "c0")]] >= tau).mean()]))
                # reject scores fitted on this system's training rows
                mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1) + 1e-8
                Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
                ood = {"maha": Mahalanobis(a.shrink).fit(Ztr, [r["system"].replace("_fleurs", "") for r in neg + pos]).score(Zte), "knn": knn_score(Ztr, Zte, a.k, dev_t)}
                known = np.array([pos_of[r["utt_id"]] for r in real_a + fake_a])
                for sc in SC:
                    tq = float(np.quantile(ood[sc][known], a.q))
                    for (g, rd), i_ in ix.items():
                        rej = ood[sc][i_] >= tq
                        RJ.setdefault((sc, fold, g, rd), []).append(
                            (100 * float((~rej & (s[i_] < tau)).mean()), 100 * float((~rej & (s[i_] >= tau)).mean()), 100 * float(rej.mean())))
            print(f"  {arm} {fold} done", flush=True)
        rec = {"label": LABEL[arm], "train_kinds": ["c0"] + kinds, "n_train_rows": st(NTR), "tau": st([t for t, _ in TAU]), "tau_c0_only": st([t for _, t in TAU]),
               "rate": {}, "rate_c0_threshold": {}, "eer": {}, "reject": {}}
        for g in groups:
            for view, fl in views(g).items():
                for rd in REND:
                    v = st(np.mean([[100 * e.mean() for e in E[(f, g, rd)]] for f in fl], 0))
                    RP[(arm, view, g, rd)] = rep(g, np.mean([np.mean(E[(f, g, rd)], 0) for f in fl], 0))
                    v["ci"] = ci(RP[(arm, view, g, rd)])
                    rec["rate"].setdefault(view, {}).setdefault(g, {})[rd] = v
                    rec["rate_c0_threshold"].setdefault(view, {}).setdefault(g, {})[rd] = float(np.mean([E0[(f, g, rd)] for f in fl]))
        for g in G:
            for view, fl in views(g).items():
                rec["eer"].setdefault(view, {})[g] = {rd: float(np.mean([EE[(f, g, rd)] for f in fl])) for rd in REND}
        for sc in SC:
            rec["reject"][sc] = {g: {rd: dict(zip(["pass", "fake", "reject"],
                                                  np.mean([np.mean(RJ[(sc, f, g, rd)], 0) for f in (logo if g in REAL else [f"without_{g}"])], 0).tolist()))
                                     for rd in REND} for g in groups}
        w = np.stack([BD[g] for g in G])                                       # [generator, seed]
        rec["board"] = {"rank_within": st(w.mean(0)), "per_generator": {g: float(np.mean(BD[g])) for g in G}}
        R[arm] = rec
    # ---- difference to B1 with intervals ----
    for arm in ARMS:
        if arm == BASE:
            continue
        R[arm]["diff_to_b1"] = {view: {g: {rd: {"mean": R[arm]["rate"][view][g][rd]["mean"] - R[BASE]["rate"][view][g][rd]["mean"],
                                                "ci": ci(RP[(arm, view, g, rd)] - RP[(BASE, view, g, rd)])} for rd in REND}
                                       for g in groups if view in views(g)} for view in ["logo", "all", "heldout", "seen"]}

    # ---- predictions AG1-AG8 (docs/EVAL_PLAN_AUG.md, section 5) ----
    rate = lambda arm, view, g, rd: R[arm]["rate"][view][g][rd]["mean"]
    PR = {}
    if ARM == "A":
        v = {g: rate("b1_RN", "seen", g, "rvb_l") for g in G}
        PR["AG1"] = {"miss_rvb_l": v, "b1": {g: rate("b1", "seen", g, "rvb_l") for g in G}, "holds": bool(max(v.values()) <= 20)}
        v = {g: rate("b1_RN", "seen", g, "room_l") for g in G}
        dd = {g: R["b1_RN"]["diff_to_b1"]["seen"][g]["room_l"] for g in G}
        PR["AG2"] = {"miss_room_l": v, "b1": {g: rate("b1", "seen", g, "room_l") for g in G}, "diff_to_b1": dd,
                     "holds": bool(max(v.values()) <= 50 and all(x["ci"][1] < 0 for x in dd.values()))}
        v = {rd: rate("b1_RN", "logo", "zeroth", rd) for rd in REND}
        PR["AG3"] = {"zeroth_false_alarm": v, "holds": bool(max(v.values()) <= 10)}
        PR["AG4"] = {"b1_RN": rate("b1_RN", "logo", AN, "c0"), "b1": rate("b1", "logo", AN, "c0"),
                     "holds": bool(rate("b1_RN", "logo", AN, "c0") > rate("b1", "logo", AN, "c0") / 2)}
        mz = lambda arm, rd: R[arm]["reject"]["maha"]["zeroth"][rd]["reject"]
        PR["AG5"] = {"b1_RN": {rd: mz("b1_RN", rd) for rd in ["c0", "rvb_l", "room_l"]}, "b1": {rd: mz("b1", rd) for rd in ["c0", "rvb_l", "room_l"]},
                     "holds": bool(mz("b1_RN", "rvb_l") <= 30 and mz("b1_RN", "room_l") <= 50)}
        mq = lambda arm: R[arm]["reject"]["maha"][Q]["c0"]["reject"]
        PR["AG6"] = {"b1_RN": mq("b1_RN"), "b1": mq("b1"), "holds": bool(mq("b1_RN") <= 20)}
        bw = lambda arm: R[arm]["board"]["rank_within"]["mean"]
        PR["AG7"] = {"b1_RN": bw("b1_RN"), "b1": bw("b1"), "holds": bool(abs(bw("b1_RN") - bw("b1")) <= 3)}
        v = {g: rate("b1_N", "seen", g, "rvb_l") for g in G}
        PR["AG8"] = {"miss_rvb_l": v, "holds": bool(sum(x >= 50 for x in v.values()) >= 4)}
    else:                                                  # ---- CA1-CA6 (plan section 8) ----
        M = MAIN
        PR["CA1"] = {"fleurs_false_alarm": {rd: rate(M, "logo", "fleurs", rd) for rd in ["c0", "rvb_l"]},
                     "holds": bool(rate(M, "logo", "fleurs", "rvb_l") <= 20 and rate(M, "logo", "fleurs", "c0") <= 5)}
        v, w = {g: rate(M, "seen", g, "rvb_l") for g in G}, {g: rate(M, "seen", g, "room_l") for g in G}
        PR["CA2"] = {"miss_rvb_l": v, "miss_room_l": w, "holds": bool(max(v.values()) <= 25 and max(w.values()) <= 70)}
        PR["CA3"] = {"x2_noise20": rate(M, "logo", "x2", "noise20"), "base": rate(BASE, "logo", "x2", "noise20"), "holds": bool(rate(M, "logo", "x2", "noise20") >= 20)}
        bw = lambda arm: R[arm]["board"]["rank_within"]["mean"]
        PR["CA4"] = {M: bw(M), BASE: bw(BASE), "holds": bool(abs(bw(M) - bw(BASE)) <= 3)}
        mz, mq = R[M]["reject"]["maha"]["zeroth"]["rvb_l"]["reject"], R[M]["reject"]["maha"][Q]["c0"]["reject"]
        PR["CA5"] = {"zeroth_rvb_l": mz, "qwen_heldout_c0": mq, "base_zeroth_rvb_l": R[BASE]["reject"]["maha"]["zeroth"]["rvb_l"]["reject"],
                     "base_qwen_heldout_c0": R[BASE]["reject"]["maha"][Q]["c0"]["reject"], "holds": bool(mz <= 30 and mq <= 20)}
        v = {rd: rate(M, "logo", "zeroth", rd) for rd in REND}
        PR["CA6"] = {"zeroth_false_alarm": v, "holds": bool(max(v.values()) <= 10)}

    # ---- output ----
    out = {"plan": "docs/EVAL_PLAN_AUG.md", "split": d.ms, "smoke": a.smoke, "seeds": a.seeds, "n_boot": a.n_boot, "renderings": REND, "generators": G,
           "n_files": n, "groups_real": REAL, "reject_settings": {"shrink": a.shrink, "k": a.k, "q": a.q}, "systems": R, "predictions": PR}
    tag = "smoke" if a.smoke else "eval"
    out["arms"], out["base"], out["main"] = ARM, BASE, MAIN
    L = []
    P = lambda s="": L.append(s)
    head = f"{'':34s}" + "".join(f"{rd:>9s}" for rd in REND)
    P(f"=== {tag}: training-time augmentation (docs/EVAL_PLAN_AUG.md).  All values in %")
    P("    renderings: c0 = none; rvb_s, rvb_l, noise30, noise20 = data/add_reverb.py (same construction as the augmentation);")
    P("                room_s, room_m, room_l = data/add_room.py (image-source rooms, not used in training)")
    for arm in ARMS:
        P(f"    {LABEL[arm]}: {R[arm]['n_train_rows']['mean']:.0f} training rows, threshold {R[arm]['tau']['mean']:.2f} (dev c0 only: {R[arm]['tau_c0_only']['mean']:.2f})")
    for g in REAL:
        P(f"\n=== FALSE ALARM on {REAL[g]} ({n[g]} files): mean of the five leave-one-out models ===\n{head}")
        for arm in ARMS:
            P(f"{LABEL[arm]:34s}" + "".join(f"{rate(arm, 'logo', g, rd):9.1f}" for rd in REND))
    for view, ttl in [("seen", "generator in training (model trained on all five)"), ("heldout", "generator NOT in training (leave-one-out model)")]:
        for g in G:
            P(f"\n=== MISS on {g} fakes, Zeroth condition ({n[g]} files): {ttl} ===\n{head}")
            for arm in ARMS:
                P(f"{LABEL[arm]:34s}" + "".join(f"{rate(arm, view, g, rd):9.1f}" for rd in REND))
    P(f"\n=== {LABEL[MAIN]} minus {LABEL[BASE]}, percentage points [95% interval] ===")
    for view, gs in [("logo", list(REAL)), ("seen", G), ("heldout", G)]:
        for g in gs:
            x = R[MAIN]["diff_to_b1"][view][g]
            P(f"{view:8s}{g:16s}" + "  ".join(f"{rd} {x[rd]['mean']:+.1f} [{x[rd]['ci'][0]:.1f}, {x[rd]['ci'][1]:.1f}]" for rd in ["c0", "rvb_l", "noise20", "room_s", "room_l"]))
    for view, ttl in [("seen", "generator seen"), ("heldout", "generator held out")]:
        P(f"\n=== EER inside one rendering (Zeroth real vs the generator, same rendering): {ttl} ===")
        for arm in ARMS:
            P(f"{LABEL[arm]}\n{head}")
            for g in G:
                P(f"   {g:31s}" + "".join(f"{R[arm]['eer'][view][g][rd]:9.1f}" for rd in REND))
    P("\n=== same systems with the threshold from dev c0 only (descriptive) ===")
    for arm in [x for x in ARMS if x != BASE]:
        P(f"{LABEL[arm]}\n{head}")
        for g in ["zeroth", AN, "fleurs", "x2"]:
            P(f"   FA   {g:26s}" + "".join(f"{R[arm]['rate_c0_threshold']['logo'][g][rd]:9.1f}" for rd in REND))
        for g in G:
            P(f"   miss {g:26s}" + "".join(f"{R[arm]['rate_c0_threshold']['seen'][g][rd]:9.1f}" for rd in REND))
    for sc in SC:
        P(f"\n=== reject score {sc}, fitted on each system's training rows: rejected share (real: leave-one-out mean; generators: held out) ===")
        for arm in ARMS:
            P(f"{LABEL[arm]}\n{head}")
            for g in ["zeroth", "x1_apartment", "x1_dance", AN, "fleurs", "x2"] + G:
                P(f"   {g:31s}" + "".join(f"{R[arm]['reject'][sc][g][rd]['reject']:9.1f}" for rd in REND))
    P(f"\n=== maha, {LABEL[MAIN]}: passed as real / called fake / rejected ===")
    for g in ["zeroth"] + G:
        P(f"   {g:14s}" + "  ".join(f"{rd} " + "/".join(f"{R[MAIN]['reject']['maha'][g][rd][k]:.1f}" for k in ["pass", "fake", "reject"]) for rd in ["c0", "rvb_s", "rvb_l", "room_s", "room_l"]))
    P("\n=== clean board value rank_within (lower is better, 50 = chance): held-out generator, inside each corpus, c0 ===")
    for arm in ARMS:
        b = R[arm]["board"]
        P(f"{LABEL[arm]:34s}{b['rank_within']['mean']:7.2f}   " + "  ".join(f"{g} {b['per_generator'][g]:.1f}" for g in G))
    P(f"\n=== predictions (docs/EVAL_PLAN_AUG.md, section {5 if ARM == 'A' else 8}) ===")
    for k, v in PR.items():
        P(f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}   " + json.dumps(rnd({x: y for x, y in v.items() if x != 'holds'})))
    txt = "\n".join(L)
    print(txt)
    base_p = os.path.join(ROOT, "results", f"{cfg['out']}_{tag}")
    json.dump(out, open(base_p + ".json", "w", encoding="utf-8"), indent=1)
    open(base_p + ".txt", "w", encoding="utf-8").write(txt + "\n")
    print(f"\n-> {base_p}.json, {base_p}.txt")


if __name__ == "__main__":
    main()
