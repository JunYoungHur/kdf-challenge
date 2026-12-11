"""Training-subset analysis (docs/EVAL_PLAN_BOARD.md, section 4).

B1 (frozen XLS-R + logistic regression) is trained on every non-empty subset of the generators.
For each subset: threshold R1 from dev, then on eval the miss rate of every generator (Zeroth and
FLEURS condition) and the false alarm on Zeroth and FLEURS real speech.  The tables show how
"catches a generator it has not seen" and "calls real speech of another corpus fake" move together.

Two settings: "full" = every file of the generators in the subset (the leave-one-out recipe),
"same_n" = total number of fake files constant (1/k of each generator, as run_logo_scaling.py).

  python scripts/run_subsets.py --data_dir kdf_data             # eval, once
  python scripts/run_subsets.py --data_dir kdf_data --smoke     # code check: dev rows, one seed, 4 subsets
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
from run_arms import LogReg  # noqa: E402
from run_board import Data  # noqa: E402

Q = "qwen3_tts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    F = d.load_feats(a.feat)
    Xte, ids = np.stack([F[r["utt_id"]] for r in d.te]), [r["utt_id"] for r in d.te]
    subsets = [s for k in range(1, len(G) + 1) for s in itertools.combinations(G, k)]
    if a.smoke:
        a.seeds, subsets = a.seeds[:1], [subsets[0], subsets[4], subsets[7], subsets[-1]]
    runs = []
    for mode in ["full", "same_n"]:
        for sub in subsets:
            if mode == "same_n" and len(sub) == 1:        # identical to "full"
                continue
            for seed in a.seeds:
                neg, pos = d.train_rows(list(sub), seed, same_n=(mode == "same_n"))
                m = LogReg().fit(np.stack([F[r["utt_id"]] for r in neg + pos]), np.r_[np.zeros(len(neg)), np.ones(len(pos))])
                S = dict(zip(ids, m.decision_function(Xte)))
                tau = d.tau_r1(S, list(sub), seed)
                rate, _ = d.measure(S, tau)
                runs.append({"mode": mode, "train": list(sub), "k": len(sub), "seed": seed, "n_fake": len(pos), "tau": float(tau),
                             "fa_z": rate["human/c0"], "fa_f": rate["human_fleurs/c0"],
                             "fa_z_rendered": {rd: rate[f"human/{rd}"] for rd in ["mulaw", "vocos", "bigvgan"]},
                             "miss_z": {g: rate[g + "/c0"] for g in G}, "miss_f": {g: rate[g + "_fleurs/c0"] for g in G},
                             "eer_z": {g: rate["eer_z/" + g] for g in G}, "eer_f": {g: rate["eer_f/" + g] for g in G}})
            print(f"  {mode:7s} {'+'.join(sub)}", flush=True)

    L = []
    P = lambda s="": L.append(s)
    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    f1 = lambda v: f"{v:6.1f}" if v is not None and v == v else "     -"
    P(f"{'SMOKE: dev rows, one seed, 4 subsets. NOT A RESULT' if a.smoke else 'eval'}; values in %, threshold rule R1; "
      f"B1 trained on every subset of {G}")
    summary = {}
    for mode in ["full", "same_n"]:
        P(f"\n=== setting: {mode} === by number of training generators k and whether {Q} is among them")
        P("    others = generators NOT in training, Qwen excluded.  Bal same = (miss Zeroth cond. + FA Zeroth) / 2, Bal new = (miss FLEURS cond. + FA FLEURS) / 2,")
        P("    Bal within = mean of the two (the rank value of run_board.py), planned = (miss Zeroth cond. + FA FLEURS) / 2 (value planned first, flawed)")
        P(f"{'k':>2s}{'Qwen in':>9s}{'subsets':>8s}{'FA':>8s}{'FA':>8s}{'miss, in':>10s} |{'others: miss':>13s}{'miss':>8s}{'Bal':>7s}{'Bal':>7s}{'Bal':>8s}{'planned':>9s} |"
          f"{'Qwen: miss':>11s}{'miss':>8s}{'Bal':>8s}{'planned':>9s}")
        P(f"{'':>2s}{'training':>9s}{'':>8s}{'FLEURS':>8s}{'Zeroth':>8s}{'training':>10s} |{'Zeroth':>13s}{'FLEURS':>8s}{'same':>7s}{'new':>7s}{'within':>8s}{'':>9s} |"
          f"{'Zeroth':>11s}{'FLEURS':>8s}{'within':>8s}{'':>9s}")
        for k in sorted({r["k"] for r in runs}):
            for has_q in [False, True]:
                rs = [r for r in runs if r["mode"] == mode and r["k"] == k and (Q in r["train"]) == has_q]
                if not rs:
                    continue
                uo = [(r, g) for r in rs for g in G if g not in r["train"] and g != Q]     # (run, unseen generator other than Qwen)
                uq = [r for r in rs if Q not in r["train"]]
                row = {"n_subsets": len({tuple(r["train"]) for r in rs}), "fa_f": mean([r["fa_f"] for r in rs]), "fa_z": mean([r["fa_z"] for r in rs]),
                       "miss_seen": mean([r["miss_z"][g] for r in rs for g in r["train"]]),
                       "miss_f_seen": mean([r["miss_f"][g] for r in rs for g in r["train"]]),
                       "bal_zz_seen": mean([(r["miss_z"][g] + r["fa_z"]) / 2 for r in rs for g in r["train"]]),
                       "bal_ff_seen": mean([(r["miss_f"][g] + r["fa_f"]) / 2 for r in rs for g in r["train"]]),
                       "miss_z_others_unseen": mean([r["miss_z"][g] for r, g in uo]),
                       "miss_f_others_unseen": mean([r["miss_f"][g] for r, g in uo]),
                       "bal_zz_others_unseen": mean([(r["miss_z"][g] + r["fa_z"]) / 2 for r, g in uo]),
                       "bal_ff_others_unseen": mean([(r["miss_f"][g] + r["fa_f"]) / 2 for r, g in uo]),
                       "bal_within_others_unseen": mean([(r["miss_z"][g] + r["fa_z"] + r["miss_f"][g] + r["fa_f"]) / 4 for r, g in uo]),
                       "planned_bal_others_unseen": mean([(r["miss_z"][g] + r["fa_f"]) / 2 for r, g in uo]),
                       "miss_z_qwen_unseen": mean([r["miss_z"][Q] for r in uq]),
                       "miss_f_qwen_unseen": mean([r["miss_f"][Q] for r in uq]),
                       "bal_within_qwen_unseen": mean([(r["miss_z"][Q] + r["fa_z"] + r["miss_f"][Q] + r["fa_f"]) / 4 for r in uq]),
                       "planned_bal_qwen_unseen": mean([(r["miss_z"][Q] + r["fa_f"]) / 2 for r in uq])}
                row = {key: (None if isinstance(val, float) and val != val else val) for key, val in row.items()}   # empty cell -> null
                summary.setdefault(mode, {})[f"k{k}_{'with' if has_q else 'without'}_qwen"] = row
                P(f"{k:2d}{'yes' if has_q else 'no':>9s}{row['n_subsets']:8d}{f1(row['fa_f']):>8s}{f1(row['fa_z']):>8s}{f1(row['miss_seen']):>10s} |"
                  f"{f1(row['miss_z_others_unseen']):>13s}{f1(row['miss_f_others_unseen']):>8s}{f1(row['bal_zz_others_unseen']):>7s}{f1(row['bal_ff_others_unseen']):>7s}"
                  f"{f1(row['bal_within_others_unseen']):>8s}{f1(row['planned_bal_others_unseen']):>9s} |"
                  f"{f1(row['miss_z_qwen_unseen']):>11s}{f1(row['miss_f_qwen_unseen']):>8s}{f1(row['bal_within_qwen_unseen']):>8s}{f1(row['planned_bal_qwen_unseen']):>9s}")
    for mode in ["full", "same_n"]:
        P(f"\n=== setting: {mode} === generators IN training: miss in the Zeroth / FLEURS condition and balanced error inside each corpus")
        P(f"{'k':>2s}{'Qwen in':>9s}{'miss':>9s}{'miss':>9s}{'FA':>9s}{'FA':>9s}{'Bal same':>10s}{'Bal new':>9s}")
        P(f"{'':>2s}{'training':>9s}{'Zeroth':>9s}{'FLEURS':>9s}{'Zeroth':>9s}{'FLEURS':>9s}{'corpus':>10s}{'corpus':>9s}")
        for key_, row in summary.get(mode, {}).items():
            k_, has_q = key_[1], key_.endswith("with_qwen")
            P(f"{k_:>2s}{'yes' if has_q else 'no':>9s}{f1(row['miss_seen']):>9s}{f1(row['miss_f_seen']):>9s}{f1(row['fa_z']):>9s}{f1(row['fa_f']):>9s}"
              f"{f1(row['bal_zz_seen']):>10s}{f1(row['bal_ff_seen']):>9s}")
    for cond, key in [("Zeroth", "miss_z"), ("FLEURS", "miss_f")]:
        P(f"\n=== setting: full === trained on ONE generator: miss rate of each generator in the {cond} condition, and false alarms")
        P(f"{'trained on':16s}" + "".join(f"{g[:12]:>14s}" for g in G) + f"{'FA Zeroth':>11s}{'FA FLEURS':>11s}")
        for g0 in G:
            rs = [r for r in runs if r["mode"] == "full" and r["train"] == [g0]]
            if rs:
                P(f"{g0:16s}" + "".join(f"{mean([r[key][g] for r in rs]):14.1f}" for g in G) +
                  f"{mean([r['fa_z'] for r in rs]):11.1f}{mean([r['fa_f'] for r in rs]):11.1f}")
    P("\n=== setting: full === every subset (seed mean): false alarms, and miss of the generators that are NOT in training")
    P(f"{'training generators':58s}{'FA FLEURS':>10s}{'FA Zeroth':>10s}   miss of generators not in training (Zeroth condition)")
    per_subset = {}
    for sub in sorted({tuple(r["train"]) for r in runs if r["mode"] == "full"}, key=lambda s: (len(s), s)):
        rs = [r for r in runs if r["mode"] == "full" and tuple(r["train"]) == sub]
        un = {g: mean([r["miss_z"][g] for r in rs]) for g in G if g not in sub}
        per_subset["+".join(sub)] = {"fa_f": mean([r["fa_f"] for r in rs]), "fa_z": mean([r["fa_z"] for r in rs]), "miss_unseen": un,
                                    "miss_unseen_fleurs": {g: mean([r["miss_f"][g] for r in rs]) for g in G if g not in sub},
                                    "fa_f_min": min(r["fa_f"] for r in rs), "fa_f_max": max(r["fa_f"] for r in rs)}
        P(f"{'+'.join(sub):58s}{mean([r['fa_f'] for r in rs]):10.1f}{mean([r['fa_z'] for r in rs]):10.1f}   " +
          "  ".join(f"{g[:10]} {v:.1f}" for g, v in un.items()))
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_BOARD.md", "split": d.ms, "rule": "eer_on_seen", "generators": G, "seeds": a.seeds,
               "summary": summary, "per_subset_full": per_subset, "runs": runs},
              open(os.path.join(ROOT, "results", f"subsets_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"subsets_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/subsets_{tag}.json, results/subsets_{tag}.txt")


if __name__ == "__main__":
    main()
