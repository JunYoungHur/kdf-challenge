"""Evaluation-only generators scored with models of every training combination (docs/EVAL_PLAN_NEWGEN.md section 9).

run_newgen.py scored only the models trained on all five generators.  Here the frozen-feature models are refitted
for other training combinations and the two new generators are scored again:
  B1, B1-C, B3   the six leave-one-out conditions (all five, each one left out)
  B1             all 31 training subsets (same draws as run_subsets.py, setting "full")
Threshold: rule R1 of each combination on dev.  Nothing is fitted or tuned on the new generators.
Per combination: miss rate of the four new cells (2 generators x inside Zeroth / inside FLEURS) with a group
bootstrap interval, false alarm of the real speech of the same corpus at the same threshold, EER.

  python scripts/run_newgen_folds.py --data_dir kdf_data --smoke    # code check on dev rows with stand-ins, not a result
  python scripts/run_newgen_folds.py --data_dir kdf_data            # eval, once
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
from common import read_csv  # noqa: E402
from evaluation.metrics import eer  # noqa: E402
from run_board import Data, lr_scorer  # noqa: E402

NEW = ["supertonic3", "chatterbox"]
LABEL = {"b1": "B1 frozen XLS-R + LR", "b1_C": "B1-C two-corpus training", "b3": "B3 frozen NII MMS-300M feats + LR"}
Q = "qwen3_tts"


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
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    npz = lambda tag, part: dict(zip(*[np.load(os.path.join(d.D, "feats", f"{tag}_{part}.npz"), allow_pickle=True)[k] for k in ("utt_id", "X")]))
    F, F3 = d.load_feats(a.feat), d.load_feats(a.b3_feat)
    G = d.gens
    folds = [("all", tuple(G))] + [(f"without_{g}", tuple(x for x in G if x != g)) for g in G]
    subsets = [s for k in range(1, len(G) + 1) for s in itertools.combinations(G, k)]
    if a.smoke:      # stand-ins: two known generators play the new ones; B1 gets the six leave-one-out conditions only
        a.seeds, a.n_boot = a.seeds[:1], 50
        stand = {"supertonic3": "mms_tts_kor", "chatterbox": "xtts_v2"}
        cells = {n + sfx: d.cells[(stand[n] + sfx, "c0")] for n in NEW for sfx in ("", "_fleurs")}
        subsets = [s for _, s in folds]
    else:
        new = read_csv(os.path.join(d.D, "protocol_newgen.csv"))
        d.te = d.te + new                                    # before the scorers are built: they score every row of d.te
        F.update(npz(a.feat, "newgen_eval")), F3.update(npz(a.b3_feat, "newgen_eval"))
        cells = {}
        for r in new:
            cells.setdefault(r["system"], []).append(r)
        assert set(cells) == {n + sfx for n in NEW for sfx in ("", "_fleurs")}, sorted(cells)
    ids = [r["utt_id"] for r in d.te]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = lambda rows: np.array([pos_of[r["utt_id"]] for r in rows])
    real = {"zeroth": d.cells[("human", "c0")], "fleurs": d.cells[("human_fleurs", "c0")]}
    cond_of = lambda cell: "fleurs" if cell.endswith("_fleurs") else "zeroth"
    key_of = lambda seen: "+".join(seen)
    rng = np.random.default_rng(2026)                        # same construction and order as run_newgen.py: same draws
    grp_ix, draws = {}, {}
    for c, rows in cells.items():                            # group bootstrap: Zeroth speakers, FLEURS sentences
        gs = sorted({r["speaker"] for r in rows})
        grp_ix[c] = np.array([gs.index(r["speaker"]) for r in rows])
        draws[c] = rng.multinomial(len(gs), np.full(len(gs), 1 / len(gs)), size=a.n_boot).astype(float)

    plan = [("b1", "A", F, subsets), ("b1_C", "C", F, [s for _, s in folds]), ("b3", "A", F3, [s for _, s in folds])]
    R = {}
    for name, arm, FF, combos in plan:
        run = lr_scorer(d, lambda r, FF=FF: FF[r["utt_id"]], arm)
        R[name] = {"label": LABEL[name], "arm": arm, "combos": {}}
        for seen in combos:
            acc, errs = {}, {}
            for seed in a.seeds:
                S, _ = run(None, list(seen), seed)
                tau = d.tau_r1(S, list(seen), seed, arm)
                s = np.array([S[u] for u in ids])
                for c, rows in real.items():
                    acc.setdefault("fa_" + c, []).append(100 * float((s[ix(rows)] >= tau).mean()))
                for g in G:                                  # context: the five known generators inside Zeroth
                    acc.setdefault("miss_zeroth_" + g, []).append(100 * float((s[ix(d.cells[(g, "c0")])] < tau).mean()))
                for c, rows in cells.items():
                    neg, pos = s[ix(real[cond_of(c)])], s[ix(rows)]
                    e = (pos < tau).astype(float)
                    acc.setdefault("miss/" + c, []).append(100 * e.mean())
                    acc.setdefault("eer/" + c, []).append(100 * eer(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])[0])
                    errs.setdefault(c, []).append(e)
            rec = {"seen": list(seen), "k": len(seen), "has_qwen": Q in seen, "fa_zeroth": st(acc["fa_zeroth"]), "fa_fleurs": st(acc["fa_fleurs"]),
                   "miss_zeroth_known": {g: float(np.mean(acc["miss_zeroth_" + g])) for g in G}, "cells": {}}
            for c in cells:
                e = np.mean(errs[c], 0)
                num = np.bincount(grp_ix[c], weights=e, minlength=draws[c].shape[1])
                den = np.bincount(grp_ix[c], minlength=draws[c].shape[1]).astype(float)
                rep = 100 * (draws[c] @ num) / np.maximum(draws[c] @ den, 1.0)
                rec["cells"][c] = {"miss": st(acc["miss/" + c]), "miss_ci": [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))],
                                   "eer": st(acc["eer/" + c]), "n": len(cells[c])}
            R[name]["combos"][key_of(seen)] = rec
            print(f"  {name:5s} {key_of(seen):60s} done", flush=True)

    check = None
    if not a.smoke:      # the model trained on all five must give the numbers of run_newgen.py again
        old = json.load(open(os.path.join(ROOT, "results", "newgen_eval.json"), encoding="utf-8"))["systems"]
        check = max(abs(old[name]["cells"][c]["miss"]["mean"] - R[name]["combos"][key_of(G)]["cells"][c]["miss"]["mean"])
                    for name in R for c in cells)
        assert check < 1e-6, f"fold all does not reproduce results/newgen_eval.json: {check}"

    mz = lambda name, seen, c: R[name]["combos"][key_of(seen)]["cells"][c]["miss"]["mean"]
    wq = tuple(x for x in G if x != Q)
    with_q = [s for s in subsets if Q in s]
    without_q = [s for s in subsets if Q not in s]
    mean_over = lambda group, c: float(np.mean([mz("b1", s, c) for s in group]))
    q4 = {n: {"without_qwen": mean_over(without_q, n), "with_qwen": mean_over(with_q, n)} for n in NEW}
    loo_q = [s for f_, s in folds if f_ not in ("all", "without_" + Q)]
    pred = {
        "NQ1": {"b1_without_qwen_miss_zeroth": mz("b1", wq, "chatterbox"), "holds": mz("b1", wq, "chatterbox") > 50},
        "NQ2": {"b1_without_qwen_miss_zeroth": mz("b1", wq, "supertonic3"), "holds": mz("b1", wq, "supertonic3") > 20},
        "NQ3": {"b1_miss_zeroth": {key_of(s): {n: mz("b1", s, n) for n in NEW} for s in loo_q},
                "holds": all(mz("b1", s, n) < 10 for s in loo_q for n in NEW)},
        "NQ4": {"b1_mean_miss_zeroth": q4, "n_subsets": {"without_qwen": len(without_q), "with_qwen": len(with_q)},
                "holds": all(q4[n]["without_qwen"] - q4[n]["with_qwen"] >= 30 for n in NEW)},
        "NQ5": {"b1_C_without_qwen_miss_zeroth": mz("b1_C", wq, "chatterbox"), "holds": mz("b1_C", wq, "chatterbox") > 50}}

    # B1, all subsets: by number of training generators and whether Qwen3-TTS is among them
    by_k = {}
    for k in range(1, len(G) + 1):
        for has_q, lab in [(False, "without_qwen"), (True, "with_qwen")]:
            grp = [s for s in subsets if len(s) == k and (Q in s) == has_q]
            if grp:
                rec = lambda s: R["b1"]["combos"][key_of(s)]
                by_k[f"k{k}_{lab}"] = {"n_subsets": len(grp), "fa_zeroth": float(np.mean([rec(s)["fa_zeroth"]["mean"] for s in grp])),
                                       "fa_fleurs": float(np.mean([rec(s)["fa_fleurs"]["mean"] for s in grp])),
                                       "miss": {c: float(np.mean([mz("b1", s, c) for s in grp])) for c in cells},
                                       "miss_min": {c: float(np.min([mz("b1", s, c) for s in grp])) for c in cells},
                                       "miss_max": {c: float(np.max([mz("b1", s, c) for s in grp])) for c in cells}}

    L = []
    P = lambda s="": L.append(s)
    P(f"{'SMOKE: dev rows, one seed, known generators stand in for the new ones. NOT A RESULT' if a.smoke else 'eval'}; "
      f"values in %, mean over seeds, threshold rule R1 of each training combination")
    cs = list(cells)
    for name in R:
        P(f"\n=== {LABEL[name]}: leave-one-out conditions ===")
        P(f"{'training':24s}" + "".join(f"{c:>30s}" for c in cs) + f"{'FA Zeroth':>11s}{'FA FLEURS':>11s}")
        for f_, s in folds:
            v = R[name]["combos"][key_of(s)]
            P(f"{f_:24s}" + "".join(f"{v['cells'][c]['miss']['mean']:12.1f} [{v['cells'][c]['miss_ci'][0]:5.1f}, {v['cells'][c]['miss_ci'][1]:5.1f}]  " for c in cs)
              + f"{v['fa_zeroth']['mean']:11.1f}{v['fa_fleurs']['mean']:11.1f}")
    P("\n=== B1, all training subsets: mean miss of the new generators by number of training generators and Qwen3-TTS in / out ===")
    P(f"{'k':>2s}{'Qwen in':>9s}{'subsets':>8s}" + "".join(f"{c:>22s}" for c in cs) + f"{'FA Zeroth':>11s}{'FA FLEURS':>11s}")
    for kk, v in by_k.items():
        P(f"{kk[1]:>2s}{'yes' if kk.endswith('with_qwen') else 'no':>9s}{v['n_subsets']:8d}" + "".join(f"{v['miss'][c]:22.1f}" for c in cs)
          + f"{v['fa_zeroth']:11.1f}{v['fa_fleurs']:11.1f}")
    P("\n=== B1, every subset: miss inside Zeroth (supertonic3, chatterbox), FA FLEURS ===")
    for s in subsets:
        v = R["b1"]["combos"][key_of(s)]
        P(f"  {key_of(s):58s}{v['cells']['supertonic3']['miss']['mean']:7.1f}{v['cells']['chatterbox']['miss']['mean']:7.1f}{v['fa_fleurs']['mean']:8.1f}")
    P("\n=== predictions (docs/EVAL_PLAN_NEWGEN.md section 9) ===")
    for k, v in pred.items():
        P(f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}  {json.dumps({a_: b_ for a_, b_ in v.items() if a_ != 'holds'})}")
    if check is not None:
        P(f"\ncheck: fold all vs results/newgen_eval.json, largest difference of a miss rate {check:.2e}")
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_NEWGEN.md section 9", "split": d.ms, "seeds": a.seeds, "n_boot": a.n_boot, "new_generators": NEW,
               "generators": G, "folds": {f_: key_of(s) for f_, s in folds}, "not_run": ["b2", "b2_C"], "systems": R,
               "b1_by_k_and_qwen": by_k, "predictions": pred, "check_fold_all_vs_newgen_eval": check},
              open(os.path.join(ROOT, "results", f"newgen_folds_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"newgen_folds_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/newgen_folds_{tag}.json, results/newgen_folds_{tag}.txt")


if __name__ == "__main__":
    main()
