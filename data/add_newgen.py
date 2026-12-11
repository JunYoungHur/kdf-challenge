"""Put the evaluation-only generators (gen_new/<system>/<zeroth|fleurs>/) through the same fixed-length crop
and standardisation as every other cell and write kdf_data/protocol_newgen.csv (docs/EVAL_PLAN_NEWGEN.md).

System names: <system> (Zeroth condition) and <system>_fleurs.  Split: eval.  Only sentences whose real
counterpart is in the evaluation set are kept, so real and fake stay paired by sentence.  The existing
protocol files are not touched.

  python data/add_newgen.py --data_dir kdf_data
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import (PROTOCOL_FIELDS, crop_start, file_stats, load_wav, read_csv, save_wav,  # noqa: E402
                    speech_bounds, standardize, write_csv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="protocol_newgen.csv")
    a = ap.parse_args()
    D = a.data_dir
    real = {"zeroth": {r["source_utt"]: r for r in read_csv(os.path.join(D, "protocol.csv"))
                       if r["split"] == "eval" and r["system"] == "human" and r["rendering"] == "c0"},
            "fleurs": {r["source_utt"]: r for r in read_csv(os.path.join(D, "protocol_fleurs.csv"))
                       if r["split"] == "eval" and r["rendering"] == "c0"}}
    rows, dropped, n_gen = [], {}, {}
    root = os.path.join(D, "gen_new")
    for sysname in sorted(s for s in os.listdir(root) if not s.startswith("_")):
        for cond in ("zeroth", "fleurs"):
            d = os.path.join(root, sysname, cond)
            name = sysname + ("_fleurs" if cond == "fleurs" else "")
            files = sorted(os.listdir(d)) if os.path.isdir(d) else []
            n_gen[name] = len(files)
            for f in files[: a.limit] if a.limit else files:
                uid = f[:-4]
                if uid not in real[cond]:
                    dropped[name] = dropped.get(name, 0) + 1
                    continue
                x = load_wav(os.path.join(d, f))
                start = crop_start(uid, speech_bounds(x), a.seed)
                if start is None:
                    dropped[name] = dropped.get(name, 0) + 1
                    continue
                y = standardize(x, start)
                cid = f"{name}__c0__{uid}"
                rel = f"proc/{name}/c0/eval/{cid}.wav"
                save_wav(os.path.join(D, rel), y)
                rows.append({"utt_id": cid, "path": rel, "split": "eval", "source": "generated", "system": name,
                             "rendering": "c0", "speaker": real[cond][uid]["speaker"], "source_utt": uid,
                             "corr_src": "", "lsd_src": "", **file_stats(y)})
    write_csv(os.path.join(D, a.out), rows, PROTOCOL_FIELDS)
    by = {}
    for r in rows:
        by.setdefault(r["system"], []).append(r)
    print(f"{len(rows)} rows -> {os.path.join(D, a.out)}")
    for name, rs in by.items():
        print(f"  {name:22s} generated {n_gen[name]:4d}, kept {len(rs):4d}, real counterparts {len(real['fleurs' if name.endswith('_fleurs') else 'zeroth']):4d}, "
              f"dropped (no real counterpart or shorter than the crop) {dropped.get(name, 0)}")
        print("    listen:", *[os.path.join(D, r["path"]) for r in rs[:: max(1, len(rs) // 5)][:5]], sep="\n      ")


if __name__ == "__main__":
    main()
