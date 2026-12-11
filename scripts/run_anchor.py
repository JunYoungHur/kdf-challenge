"""Threshold anchored on REAL speech instead of on seen fakes.

Baseline rule : threshold = EER point between dev human and dev SEEN generators.
Anchored rule : threshold = (1 - far) quantile of human scores only (no fake needed).
To avoid choosing and testing the threshold on the same files, dev speakers are split in two
halves (seeded): the threshold comes from half A, all rates are measured on half B.

  python scripts/run_anchor.py --data_dir kdf_data --prefix scaling_1gen_knnvc --seen knnvc
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import read_csv  # noqa: E402
from evaluation.metrics import eer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="kdf_data")
ap.add_argument("--prefix", required=True)
ap.add_argument("--seen", nargs="+", required=True)
ap.add_argument("--far", type=float, default=0.01)
ap.add_argument("--anchor_renderings", nargs="*", default=["mulaw", "vocos"],
                help="rendered real speech also used to anchor the third rule")
ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
a = ap.parse_args()
P = [r for r in read_csv(os.path.join(ROOT, a.data_dir, "protocol.csv")) if r["split"] == "dev"]
spk = sorted({r["speaker"] for r in P})
res = {}
for seed in a.seeds:
    S = {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(ROOT, "results", f"scores_{a.prefix}_s{seed}_dev.csv"))}
    half = set(np.random.default_rng(seed).permutation(spk)[: len(spk) // 2])
    A = [r for r in P if r["speaker"] in half]
    B = [r for r in P if r["speaker"] not in half]
    sc = lambda rows, sys_, rd: np.array([S[r["utt_id"]] for r in rows if r["system"] == sys_ and r["rendering"] == rd])
    hA = sc(A, "human", "c0")
    gA = np.concatenate([sc(A, g, "c0") for g in a.seen])
    taus = {"eer_on_seen": eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[1],
            "anchored_on_real": float(np.quantile(hA, 1 - a.far)),
            "anchored_real+rendered": float(np.quantile(
                np.concatenate([hA] + [sc(A, "human", rd) for rd in a.anchor_renderings]), 1 - a.far))}
    for rule, tau in taus.items():
        for system, rd in sorted({(r["system"], r["rendering"]) for r in B}):
            s = sc(B, system, rd)
            rate = float((s >= tau).mean()) if system == "human" else float((s < tau).mean())
            res.setdefault(rule, {}).setdefault(f"{system}/{rd}", []).append(100 * rate)
print(f"{a.prefix}  seen={a.seen}  held-out half of dev speakers, % mean over seeds [min,max]")
print(f"{'cell (human: false alarm, generated: miss)':44s}" + "".join(f"{k:>26s}" for k in res))
for c in sorted(res["eer_on_seen"]):
    print(f"{c:44s}" + "".join(f"{np.mean(res[k][c]):13.1f} [{min(res[k][c]):5.1f},{max(res[k][c]):5.1f}]" for k in res))
json.dump(res, open(os.path.join(ROOT, "results", f"anchor_{a.prefix}_dev.json"), "w"), indent=1)
