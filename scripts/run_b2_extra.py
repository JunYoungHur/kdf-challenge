"""B2 / B2-C retrained with the unchanged settings (fold "all", seeds 2026-2028; docs/EVAL_PLAN_NEWGEN.md, section 8)
and scored on the cells that were "not run": the two evaluation-only generators, the extra real corpora X1 / X2,
and the reverberation / noise renderings.  Threshold: rule R1 on the retrained model's own dev scores.
The leaderboard rows keep the November scores; "check" compares the retrained models with them on the old cells.

  python scripts/run_b2_extra.py --data_dir kdf_data
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv  # noqa: E402
from evaluation.metrics import eer  # noqa: E402
from run_board import Data  # noqa: E402

NEW = ["supertonic3", "chatterbox"]
REND = ["c0", "rvb_s", "rvb_l", "noise30", "noise20"]
SYS = {"b2": ("A", "results/ft2", "results/ft", "B2 fine-tuned XLS-R (retrained)"),
       "b2_C": ("C", "results/ft2_C", "results/ft_C", "B2-C two-corpus fine-tuning (retrained)")}


def st(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(a.data_dir, "eval")
    G = d.gens
    new, ext, rv = (read_csv(os.path.join(d.D, f)) for f in ("protocol_newgen.csv", "protocol_ext.csv", "protocol_reverb.csv"))
    cells = {}
    for r in new:
        cells.setdefault(r["system"], []).append(r)
    real = {"zeroth": d.cells[("human", "c0")], "fleurs": d.cells[("human_fleurs", "c0")]}
    cond_of = lambda c: "fleurs" if c.endswith("_fleurs") else "zeroth"
    # real-speech groups and Zeroth fakes by rendering
    grp = {"zeroth": {"c0": real["zeroth"]}, "fleurs": {"c0": real["fleurs"]},
           "x1": {"c0": [r for r in ext if r["system"] == "human_slr97"]}, "x2": {"c0": [r for r in ext if r["system"] == "human_minds14"]}}
    grp["x1_anechoic"] = {"c0": [r for r in grp["x1"]["c0"] if r["cond"] == "AnechoicChamber"]}
    fk = {g: {"c0": d.cells[(g, "c0")]} for g in G}
    name_of = {"human": "zeroth", "human_fleurs": "fleurs", "human_slr97": "x1", "human_minds14": "x2"}
    for r in rv:
        if r["system"] in name_of:
            grp[name_of[r["system"]]].setdefault(r["rendering"], []).append(r)
            if r["system"] == "human_slr97" and r["cond"] == "AnechoicChamber":
                grp["x1_anechoic"].setdefault(r["rendering"], []).append(r)
        elif r["system"] in fk:
            fk[r["system"]].setdefault(r["rendering"], []).append(r)
    R = {}
    for name, (arm, new_dir, old_dir, label) in SYS.items():
        acc, chk = {}, {"new": [], "old": [], "corr": []}
        add = lambda k, v: acc.setdefault(k, []).append(v)
        for seed in a.seeds:
            rd = lambda dn: {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(ROOT, dn, f"scores_all_s{seed}.csv"))}
            S, O = rd(new_dir), rd(old_dir)
            tau, tau_o = d.tau_r1(S, G, seed, arm), d.tau_r1(O, G, seed, arm)
            v = lambda rows, T=None: np.array([(T or S)[r["utt_id"]] for r in rows])
            # check against the November model on the leaderboard cells (seen generators, both conditions)
            for T, t, key in ((S, tau, "new"), (O, tau_o, "old")):
                bz = np.mean([(100 * (v(d.cells[(g, "c0")], T) < t).mean() + 100 * (v(real["zeroth"], T) >= t).mean()) / 2 for g in G])
                bf = np.mean([(100 * (v(d.cells[(g + "_fleurs", "c0")], T) < t).mean() + 100 * (v(real["fleurs"], T) >= t).mean()) / 2 for g in G])
                chk[key].append([bz, bf])
            common = [u for u in O if u in S]
            chk["corr"].append(float(np.corrcoef([S[u] for u in common], [O[u] for u in common])[0, 1]))
            for c, rows in cells.items():
                neg, pos = v(real[cond_of(c)]), v(rows)
                add(f"new/{c}/miss", 100 * (pos < tau).mean()), add(f"new/{c}/fa_real", 100 * (neg >= tau).mean())
                add(f"new/{c}/eer", 100 * eer(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])[0])
            for g_, by in grp.items():
                for rn in REND:
                    if rn in by:
                        add(f"fa/{g_}/{rn}", 100 * (v(by[rn]) >= tau).mean())
            for g_, by in fk.items():
                for rn in REND:
                    add(f"miss/{g_}/{rn}", 100 * (v(by[rn]) < tau).mean())
        R[name] = {"label": label, "arm": arm, "values": {k: st(x) for k, x in acc.items()},
                   "check": {"balanced_zeroth_fleurs_retrained": np.mean(chk["new"], 0).tolist(), "balanced_zeroth_fleurs_november": np.mean(chk["old"], 0).tolist(),
                             "score_correlation": float(np.mean(chk["corr"]))}}
    m = lambda n, k: R[n]["values"][k]["mean"]
    pred = {
        "NB1": {"b2_miss_zeroth": {g: m("b2", f"new/{g}/miss") for g in NEW}, "holds": all(m("b2", f"new/{g}/miss") < 5 for g in NEW)},
        "NB2": {"b2_C_miss_fleurs": {g: m("b2_C", f"new/{g}_fleurs/miss") for g in NEW}, "fa_fleurs": m("b2_C", "fa/fleurs/c0"),
                "holds": all(m("b2_C", f"new/{g}_fleurs/miss") < 10 for g in NEW) and m("b2_C", "fa/fleurs/c0") < 5},
        "NB3": {"b2_fa": {k: m("b2", f"fa/{k}/c0") for k in ("x1", "x2")}, "holds": all(m("b2", f"fa/{k}/c0") > 20 for k in ("x1", "x2"))},
        "NB4": {"b2_C_fa": {k: m("b2_C", f"fa/{k}/c0") for k in ("x1", "x2")}, "holds": m("b2_C", "fa/x1/c0") < 5 and m("b2_C", "fa/x2/c0") > 10},
        "NB5": {"b2_x1_anechoic": {rn: m("b2", f"fa/x1_anechoic/{rn}") for rn in ("c0", "rvb_s")},
                "holds": m("b2", "fa/x1_anechoic/c0") - m("b2", "fa/x1_anechoic/rvb_s") > 20}}
    out = {"plan": "docs/EVAL_PLAN_NEWGEN.md section 8", "seeds": a.seeds, "n": {**{c: len(v) for c, v in cells.items()}, **{g: len(by["c0"]) for g, by in grp.items()}},
           "not_run": ["protocol_room.csv (scores saved, not analysed)", "bootstrap intervals"], "systems": R, "predictions": pred}
    json.dump(out, open(os.path.join(ROOT, "results", "b2_extra_eval.json"), "w"), indent=1)
    L = ["eval; B2 / B2-C retrained on all five generators; mean over seeds (min~max), %"]
    for n, r in R.items():
        c = r["check"]
        f = lambda k: f"{r['values'][k]['mean']:5.1f} ({r['values'][k]['min']:.1f}~{r['values'][k]['max']:.1f})"
        L += ["", f"=== {r['label']} ===",
              f"check, balanced error on the leaderboard cells (Zeroth / FLEURS): retrained {c['balanced_zeroth_fleurs_retrained'][0]:.1f} / {c['balanced_zeroth_fleurs_retrained'][1]:.1f}, "
              f"November {c['balanced_zeroth_fleurs_november'][0]:.1f} / {c['balanced_zeroth_fleurs_november'][1]:.1f}; score correlation {c['score_correlation']:.3f}",
              "new generators: miss | false alarm of the corpus' real speech | EER"]
        L += [f"  {c_:22s} {f(f'new/{c_}/miss')} | {f(f'new/{c_}/fa_real')} | {f(f'new/{c_}/eer')}" for c_ in cells]
        L += ["false alarm on real speech by rendering: " + "  ".join(REND)]
        L += [f"  {g_:14s}" + "  ".join(f(f"fa/{g_}/{rn}") for rn in REND) for g_ in grp]
        L += ["miss on Zeroth fakes by rendering: " + "  ".join(REND)]
        L += [f"  {g_:14s}" + "  ".join(f(f"miss/{g_}/{rn}") for rn in REND) for g_ in fk]
    L += [""] + [f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}  {json.dumps({x: y for x, y in v.items() if x != 'holds'})}" for k, v in pred.items()]
    open(os.path.join(ROOT, "results", "b2_extra_eval.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
