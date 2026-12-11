"""Write the frozen-feature baselines B1 and B1-C in the submission format of evaluation/score_submission.py.

For every training condition (all, without_<generator>) and seed: the scores of the public evaluation files and the
threshold fixed on dev (rule R1).  Same models, draws and thresholds as scripts/run_board.py, so
`python evaluation/score_submission.py --scores_dir results/b1` gives the B1 row of the leaderboard again.

  python scripts/export_baseline_scores.py --data_dir kdf_data              # results/b1, results/b1_C
  python scripts/export_baseline_scores.py --data_dir kdf_data --limit 1    # code check: first fold and seed only, results/_smoke_b1
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv  # noqa: E402
from run_board import Data, lr_scorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--protocol", default=os.path.join(ROOT, "kdf_eval_v2", "protocol_eval.csv"))
    ap.add_argument("--limit", type=int, default=0, help="code check: only the first N folds and seeds")
    a = ap.parse_args()
    d = Data(a.data_dir, "eval")
    F = d.load_feats(a.feat)
    pub = [r["utt_id"] for r in read_csv(a.protocol)]
    folds, seeds = (d.folds[: a.limit], a.seeds[: a.limit]) if a.limit else (d.folds, a.seeds)
    for name, arm in [("b1", "A"), ("b1_C", "C")]:
        out = os.path.join(ROOT, "results", ("_smoke_" if a.limit else "") + name)
        os.makedirs(out, exist_ok=True)
        run, thr = lr_scorer(d, lambda r: F[r["utt_id"]], arm), []
        for fold, seen in folds:
            for seed in seeds:
                S, _ = run(fold, seen, seed)
                thr.append({"fold": fold, "seed": seed, "threshold": repr(float(d.tau_r1(S, seen, seed, arm)))})
                with open(os.path.join(out, f"scores_{fold}_s{seed}.csv"), "w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["utt_id", "score"])
                    w.writerows([u, f"{S[u]:.6f}"] for u in pub)
            print(f"  {name:5s} {fold:22s} done", flush=True)
        with open(os.path.join(out, "thresholds.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["fold", "seed", "threshold"])
            w.writeheader()
            w.writerows(thr)
        print("->", out)


if __name__ == "__main__":
    main()
