"""Put generated speech in the FLEURS condition (gen_fleurs/<system>/<split>) through the same
fixed-length crop and standardisation as real FLEURS speech (add_real_corpus.py) and write
kdf_data/protocol_fleurs_fake.csv.  System name: <system>_fleurs.  Only utterances whose real
counterpart is in protocol_fleurs.csv are kept, so real and fake stay paired by sentence.

  python data/add_fleurs_fakes.py --data_dir kdf_data --split dev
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
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    D = a.data_dir
    real = {r["source_utt"]: r for r in read_csv(os.path.join(D, "protocol_fleurs.csv"))
            if r["split"] == a.split and r["rendering"] == "c0"}
    rows, dropped = [], {}
    for sysname in sorted(os.listdir(os.path.join(D, "gen_fleurs"))):
        d = os.path.join(D, "gen_fleurs", sysname, a.split)
        name = sysname + "_fleurs"
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            uid = f[:-4]
            if uid not in real:
                dropped[name] = dropped.get(name, 0) + 1
                continue
            x = load_wav(os.path.join(d, f))
            start = crop_start(uid, speech_bounds(x), a.seed)
            if start is None:
                dropped[name] = dropped.get(name, 0) + 1
                continue
            y = standardize(x, start)
            cid = f"{name}__c0__{uid}"
            rel = f"proc/{name}/c0/{a.split}/{cid}.wav"
            save_wav(os.path.join(D, rel), y)
            rows.append({"utt_id": cid, "path": rel, "split": a.split, "source": "generated", "system": name,
                         "rendering": "c0", "speaker": real[uid]["speaker"], "source_utt": uid,
                         "corr_src": "", "lsd_src": "", **file_stats(y)})
    out = os.path.join(D, "protocol_fleurs_fake.csv")
    if os.path.exists(out):
        rows = [r for r in read_csv(out) if r["split"] != a.split] + rows
    write_csv(out, rows, PROTOCOL_FIELDS)
    print(f"{len(rows)} rows -> {out}; dropped (no real counterpart or shorter than the crop): {dropped}")
    print("listen:", *[os.path.join(D, r["path"]) for r in rows[:5]], sep="\n  ")


if __name__ == "__main__":
    main()
