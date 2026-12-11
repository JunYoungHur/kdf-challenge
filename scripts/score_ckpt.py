"""Score more files with the fine-tuned detectors kept by run_finetune.py --save_dir (LOG (27): B2 = arm A,
B2-C = arm C, fold "all", seeds 2026-2028).  No training.

Rows of the protocol that already have a score in <out dir>/scores_all_s<seed>.csv are scored again and compared
with the stored value: a check that the weights on disk are the ones that produced the stored scores.

  python scripts/score_ckpt.py --data_dir kdf_data --protocol protocol_x1fake.csv --tag x1fake --limit 16     # code check
  python scripts/score_ckpt.py --data_dir kdf_data --protocol protocol_x1fake.csv --tag x1fake --throttle 1.5
-> results/ft2/scores_<tag>_all_s<seed>.csv, results/ft2_C/scores_<tag>_all_s<seed>.csv, results/ckpt_check_<tag>.json
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import read_csv, write_csv  # noqa: E402
from run_finetune import Detector, score  # noqa: E402

OUT = {"A": "results/ft2", "C": "results/ft2_C"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--protocol", required=True, help="protocol file inside data_dir; every row is scored")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="ckpt", help="inside data_dir")
    ap.add_argument("--arms", nargs="+", default=["A", "C"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--score_batch", type=int, default=32)
    ap.add_argument("--throttle", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="code check: this many rows, outputs get a _smoke suffix")
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    rows = read_csv(os.path.join(D, a.protocol))
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    sm, chk = "_smoke" if a.limit else "", {}
    for arm in a.arms:
        for seed in a.seeds:
            model = Detector().to("cuda")
            model.load_state_dict(torch.load(os.path.join(D, a.ckpt, f"{arm}_all_s{seed}.pt"), map_location="cuda", weights_only=True))
            s = score(model, D, rows, a, f"{arm} s{seed}")
            op = os.path.join(ROOT, OUT[arm], f"scores_{a.tag}{sm}_all_s{seed}.csv")
            write_csv(op, [{"utt_id": r["utt_id"], "score": f"{v:.6f}"} for r, v in zip(rows, s)], ["utt_id", "score"])
            old = {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(ROOT, OUT[arm], f"scores_all_s{seed}.csv"))}
            both = [abs(float(v) - old[r["utt_id"]]) for r, v in zip(rows, s) if r["utt_id"] in old]
            chk[f"{arm}_s{seed}"] = {"rows": len(rows), "rows_with_stored_score": len(both), "max_abs_diff": max(both) if both else None}
            print(f"arm {arm} seed {seed}: {len(rows)} rows -> {op}; stored-score check {chk[f'{arm}_s{seed}']}", flush=True)
            del model
            torch.cuda.empty_cache()
    json.dump(chk, open(os.path.join(ROOT, "results", f"ckpt_check_{a.tag}{sm}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
