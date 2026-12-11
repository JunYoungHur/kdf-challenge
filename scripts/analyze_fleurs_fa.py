"""Why does real FLEURS speech get flagged once Qwen3-TTS is in training?  Dev only, exploratory.

A. which training generators trigger the false alarm (single generators and combinations)
B. geometry in the standardised feature space: is the direction "Zeroth real -> generator"
   aligned with "Zeroth real -> FLEURS real"?
C. candidate fix: add real FLEURS speech (half of the dev sentences) to the training negatives,
   measure the false alarm on the other half and the miss rates.

  python scripts/analyze_fleurs_fa.py --data_dir kdf_data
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
from run_arms import LogReg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    P = read_csv(os.path.join(D, "protocol.csv"))
    PF = [r for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == "dev" and r["rendering"] == "c0"]
    feats = {}
    for n in ["train", "dev", "fleurs_dev"]:
        z = np.load(os.path.join(D, "feats", f"{a.feat}_{n}.npz"), allow_pickle=True)
        feats.update(dict(zip(z["utt_id"], z["X"])))
    X = lambda rows: np.stack([feats[r["utt_id"]] for r in rows])
    tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
    dev = [r for r in P if r["split"] == "dev" and r["rendering"] == "c0"]
    gens = sorted({r["system"] for r in tr} - {"human"})
    spk_all, dev_spk = sorted({r["speaker"] for r in tr}), sorted({r["speaker"] for r in dev})
    fl_sent = sorted({r["speaker"] for r in PF})
    out = {}

    def run(seen, seed, fleurs_neg=False):
        rng = np.random.default_rng(seed)
        keep = set(rng.choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
        neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
        pos = [r for r in tr if r["speaker"] in keep and r["system"] in seen]
        fh = set(np.random.default_rng(seed).permutation(fl_sent)[: len(fl_sent) // 2])
        fl_tr = [r for r in PF if r["speaker"] in fh] if fleurs_neg else []
        fl_te = [r for r in PF if r["speaker"] not in fh]
        m = LogReg().fit(np.concatenate([X(neg + fl_tr), X(pos)]), np.r_[np.zeros(len(neg) + len(fl_tr)), np.ones(len(pos))])
        half = set(np.random.default_rng(seed).permutation(dev_spk)[: len(dev_spk) // 2])
        A, B = [r for r in dev if r["speaker"] in half], [r for r in dev if r["speaker"] not in half]
        s = lambda rows, sy: m.decision_function(X([r for r in rows if r["system"] == sy]))
        hA = s(A, "human")
        tau = eer(np.r_[np.zeros(len(hA)), np.ones(sum(r["system"] in seen for r in A))],
                  np.r_[hA, np.concatenate([s(A, g) for g in seen])])[1]
        res = {"FA_zeroth": 100 * float((s(B, "human") >= tau).mean()),
               "FA_fleurs": 100 * float((m.decision_function(X(fl_te)) >= tau).mean())}
        for g in gens:
            res[f"miss_{g}"] = 100 * float((s(B, g) < tau).mean())
        return res

    def table(title, sets, fleurs_neg=False):
        print(f"\n{title}\n{'training generators':44s}{'FA Zeroth':>10s}{'FA FLEURS':>10s}" + "".join(f"{g[:9]:>10s}" for g in gens))
        for seen in sets:
            rs = [run(seen, sd, fleurs_neg) for sd in a.seeds]
            mean = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            out.setdefault(title, {})["+".join(seen)] = mean
            print(f"{'+'.join(seen):44s}{mean['FA_zeroth']:10.1f}{mean['FA_fleurs']:10.1f}" +
                  "".join(f"{mean['miss_' + g]:9.1f}{' ' if g in seen else '*'}" for g in gens))
        print("* = generator not in training (miss rate of an unseen generator)")

    vc = ["knnvc", "openvoice_v2"]
    sets = [[g] for g in gens] + [vc, vc + ["xtts_v2"], vc + ["mms_tts_kor"], vc + ["qwen3_tts"],
                                  vc + ["xtts_v2", "mms_tts_kor"], gens]
    table("A. false alarm by training set (FLEURS real measured on half of the sentences)", sets)
    table("C. same, with real FLEURS (other half of the sentences) added to the training negatives",
          [["qwen3_tts"], vc + ["qwen3_tts"], vc + ["xtts_v2", "mms_tts_kor"], gens], fleurs_neg=True)

    Xtr = X(tr)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    c = lambda rows: ((X(rows) - mu) / sd).mean(0)
    z0, zf = c([r for r in dev if r["system"] == "human"]), c(PF)
    d = zf - z0
    print(f"\nB. geometry (features standardised with train statistics); |Zeroth real -> FLEURS real| = {np.linalg.norm(d):.1f}")
    print(f"{'generator':16s}{'dist to Zeroth real':>22s}{'dist to FLEURS real':>22s}{'cos with FLEURS direction':>28s}")
    for g in gens:
        zg = c([r for r in dev if r["system"] == g])
        cos = float((zg - z0) @ d / (np.linalg.norm(zg - z0) * np.linalg.norm(d)))
        out.setdefault("B", {})[g] = {"d_zeroth": float(np.linalg.norm(zg - z0)), "d_fleurs": float(np.linalg.norm(zg - zf)), "cos": cos}
        print(f"{g:16s}{np.linalg.norm(zg - z0):22.1f}{np.linalg.norm(zg - zf):22.1f}{cos:28.2f}")
    op = os.path.join(ROOT, "results", "fleurs_fa_analysis_dev.json")
    json.dump(out, open(op, "w", encoding="utf-8"), indent=1)
    print(f"-> {op}")


if __name__ == "__main__":
    main()
