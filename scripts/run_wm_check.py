"""Watermark check (docs/EVAL_PLAN_NEWGEN.md, section 7): false alarms on REAL speech that carries Chatterbox's
watermark (data/add_wm_check.py), against the same files after the resampling round trip alone.

Models: trained on all five generators, the thresholds of run_newgen.py.  Values: share of real files called fake (%).

  python scripts/run_wm_check.py --data_dir kdf_data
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
from run_board import Data, lr_scorer  # noqa: E402
from run_newgen import LABEL  # noqa: E402

CELLS = ["human", "human_rt", "human_wm", "human_fleurs", "human_fleurs_rt", "human_fleurs_wm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(a.data_dir, "eval")
    csvd = lambda p, col: {r["utt_id"]: float(r[col]) for r in read_csv(os.path.join(ROOT, p))}
    npz = lambda tag: dict(zip(*[np.load(os.path.join(d.D, "feats", f"{tag}_wm_eval.npz"), allow_pickle=True)[k] for k in ("utt_id", "X")]))
    F, F3 = d.load_feats("xlsr300m"), d.load_feats("niimms300m")
    A_s, A_m, N = csvd("results/scores_aasist_all.csv", "score"), csvd("results/scores_aasist_all.csv", "margin"), csvd("results/scores_nii_mms300m.csv", "score")
    new = read_csv(os.path.join(d.D, "protocol_wm.csv"))
    d.te = d.te + new
    F.update(npz("xlsr300m")), F3.update(npz("niimms300m"))
    A_s.update(csvd("results/scores_aasist_wm.csv", "score")), A_m.update(csvd("results/scores_aasist_wm.csv", "margin")), N.update(csvd("results/scores_nii_wm.csv", "score"))
    cells = {"human": d.cells[("human", "c0")], "human_fleurs": d.cells[("human_fleurs", "c0")]}
    for r in new:
        cells.setdefault(r["system"], []).append(r)
    assert sorted(cells) == sorted(CELLS), sorted(cells)
    src = {c: [r["source_utt"] for r in rows] for c, rows in cells.items()}
    for b in ("human", "human_fleurs"):
        assert src[b] == src[b + "_rt"] == src[b + "_wm"], b               # paired, same order
    ids = [r["utt_id"] for r in d.te]
    pos_of = {u: i for i, u in enumerate(ids)}
    ix = lambda rows: np.array([pos_of[r["utt_id"]] for r in rows])
    G = d.gens
    stat = lambda r: np.array([float(r[k]) for k in STAT_FIELDS])
    systems = {"b0": ("A", a.seeds, lr_scorer(d, stat, "A")),
               "aasist_asis": ("A", [0], lambda f, s, sd: (A_m, 0.0)), "aasist_cal": ("A", [0], lambda f, s, sd: (A_s, None)),
               "b1": ("A", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "A")),
               "b1_C": ("C", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "C")),
               "nii_asis": ("A", [0], lambda f, s, sd: (N, 0.0)), "nii_cal": ("A", [0], lambda f, s, sd: (N, None)),
               "b3": ("A", a.seeds, lr_scorer(d, lambda r: F3[r["utt_id"]], "A"))}
    rng = np.random.default_rng(2026)
    R = {}
    for name, (arm, seeds, run) in systems.items():
        flag, shift = {c: [] for c in CELLS}, {}
        for seed in seeds:
            S, fixed = run("all", G, seed)
            tau = d.tau_r1(S, G, seed, arm) if fixed is None else fixed
            s = np.array([S[u] for u in ids])
            for c in CELLS:
                flag[c].append((s[ix(cells[c])] >= tau).astype(float))
            for b in ("human", "human_fleurs"):                                  # score shift wm - rt in sd of the real scores
                shift.setdefault(b, []).append(float((s[ix(cells[b + "_wm"])] - s[ix(cells[b + "_rt"])]).mean() / (s[ix(cells[b])].std() + 1e-9)))
        rec = {"label": LABEL[name], "fa": {c: 100 * float(np.mean(flag[c])) for c in CELLS}, "wm_minus_rt": {}, "score_shift_sd": {b: float(np.mean(v)) for b, v in shift.items()}}
        for b in ("human", "human_fleurs"):
            dlt = np.mean(flag[b + "_wm"], 0) - np.mean(flag[b + "_rt"], 0)        # per file, mean over seeds
            gs = sorted({r["speaker"] for r in cells[b]})
            gi = np.array([gs.index(r["speaker"]) for r in cells[b]])
            w = rng.multinomial(len(gs), np.full(len(gs), 1 / len(gs)), size=a.n_boot).astype(float)
            rep = 100 * (w @ np.bincount(gi, weights=dlt, minlength=len(gs))) / np.maximum(w @ np.bincount(gi, minlength=len(gs)), 1.0)
            rec["wm_minus_rt"][b] = {"mean": 100 * float(dlt.mean()), "ci": [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))]}
        R[name] = rec
    dz = lambda n, b: R[n]["wm_minus_rt"][b]["mean"]
    pred = {"WM1": {"b1_zeroth": dz("b1", "human"), "holds": dz("b1", "human") <= 5},
            "WM2": {"nii_asis": [dz("nii_asis", "human"), dz("nii_asis", "human_fleurs")], "holds": max(dz("nii_asis", "human"), dz("nii_asis", "human_fleurs")) <= 5},
            "WM3": {"b1_C": [dz("b1_C", "human"), dz("b1_C", "human_fleurs")], "holds": max(dz("b1_C", "human"), dz("b1_C", "human_fleurs")) <= 5}}
    out = {"plan": "docs/EVAL_PLAN_NEWGEN.md section 7", "seeds": a.seeds, "n": {c: len(v) for c, v in cells.items()}, "systems": R, "predictions": pred}
    json.dump(out, open(os.path.join(ROOT, "results", "wm_check_eval.json"), "w"), indent=1)
    L = ["real speech called fake (%), models trained on all five generators; rt = resampling round trip only, wm = round trip + watermark",
         f"{'system':36s}" + "".join(f"{c:>17s}" for c in CELLS) + "   wm-rt Zeroth [95%]      wm-rt FLEURS [95%]     shift (sd) Z / F"]
    for n, r in R.items():
        dd = lambda b: f"{r['wm_minus_rt'][b]['mean']:6.1f} [{r['wm_minus_rt'][b]['ci'][0]:5.1f},{r['wm_minus_rt'][b]['ci'][1]:5.1f}]"
        L.append(f"{r['label']:36s}" + "".join(f"{r['fa'][c]:17.1f}" for c in CELLS) + f"   {dd('human')}   {dd('human_fleurs')}   "
                 f"{r['score_shift_sd']['human']:+.2f} / {r['score_shift_sd']['human_fleurs']:+.2f}")
    L += [""] + [f"   {k}: {'HOLDS' if v['holds'] else 'FAILS'}  {json.dumps({x: y for x, y in v.items() if x != 'holds'})}" for k, v in pred.items()]
    open(os.path.join(ROOT, "results", "wm_check_eval.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
