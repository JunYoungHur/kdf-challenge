"""Put the X1-condition fakes (gen_x1/<system>/eval, data/make_gen_x1.py) through the same fixed-length crop and
standardisation as real X1 speech (add_ext_real.py) and write <data_dir>/protocol_x1fake.csv
(docs/EVAL_PLAN_X1FAKE.md, section 3):

  human_slr97   the 360 paired real utterances, rows copied from protocol_ext.csv (the files are not rebuilt)
  <system>_x1   the fakes; a fake whose speech span is shorter than the crop is dropped, its real counterpart stays

Extra columns: cond (room), sub, take (second digit of the file name), sent (script line), target_spk (voice
conversion only).  Everything stays local: OpenSLR 97 is CC BY-NC-ND 4.0.

  python data/add_x1_fakes.py --data_dir kdf_data --limit 8      # code check -> protocol_x1fake_smoke.csv
  python data/add_x1_fakes.py --data_dir kdf_data
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import (PROTOCOL_FIELDS, crop_start, file_stats, load_wav, read_csv, save_wav,  # noqa: E402
                    speech_bounds, standardize, write_csv)

SYSTEMS = ["knnvc", "openvoice_v2", "xtts_v2", "mms_tts_kor", "qwen3_tts"]
VC = {"knnvc", "openvoice_v2"}
FIELDS = PROTOCOL_FIELDS + ["cond", "sub", "take", "sent", "target_spk"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="code check: at most this many files per generator")
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    S = [r for r in read_csv(os.path.join(D, "x1_manifest.csv")) if r["role"] == "sample"]
    real = {r["source_utt"]: r for r in read_csv(os.path.join(D, "protocol_ext.csv")) if r["system"] == "human_slr97"}
    assert all(r["uid"] in real for r in S), "a sample is not in protocol_ext.csv"
    rows = [{**real[r["uid"]], "take": r["take"], "sent": r["sent"], "target_spk": ""} for r in S]
    assert all(x["cond"] == r["cond"] for x, r in zip(rows, S))
    info = {"planned_per_generator": len(S), "paired_real": len(rows), "generators": {}}
    for sysname in SYSTEMS:
        name, n_made, n_short, kept = sysname + "_x1", 0, 0, []
        for r in S:
            p = os.path.join(D, "gen_x1", sysname, "eval", r["uid"] + ".wav")
            if not os.path.exists(p) or (a.limit and n_made >= a.limit):
                continue
            n_made += 1
            x = load_wav(p)
            start = crop_start(r["uid"], speech_bounds(x), a.seed)
            if start is None:
                n_short += 1
                continue
            y = standardize(x, start)
            cid = f"{name}__c0__{r['uid']}"
            rel = f"proc/{name}/c0/eval/{cid}.wav"
            save_wav(os.path.join(D, rel), y)
            kept.append({"utt_id": cid, "path": rel, "split": "eval", "source": "generated", "system": name, "rendering": "c0",
                         "speaker": real[r["uid"]]["speaker"], "source_utt": r["uid"], "corr_src": "", "lsd_src": "", **file_stats(y),
                         "cond": r["cond"], "sub": real[r["uid"]]["sub"], "take": r["take"], "sent": r["sent"],
                         "target_spk": r["target_spk"] if sysname in VC else ""})
        rows += kept
        by_room = {}
        for k in kept:
            by_room[k["cond"]] = by_room.get(k["cond"], 0) + 1
        info["generators"][name] = {"generated": n_made, "not_generated": len(S) - n_made, "shorter_than_crop": n_short,
                                    "kept": len(kept), "kept_by_room": by_room}
        print(f"{name:18s} generated {n_made:4d}  shorter than the crop {n_short:3d}  kept {len(kept):4d}  by room {by_room}", flush=True)
    assert len({r["utt_id"] for r in rows}) == len(rows)
    sm = "_smoke" if a.limit else ""
    out = os.path.join(D, f"protocol_x1fake{sm}.csv")
    write_csv(out, rows, FIELDS)
    json.dump(info, open(os.path.join(ROOT, "results", f"x1fake_data{sm}.json"), "w"), indent=1)
    print(f"{len(rows)} rows -> {out}; results/x1fake_data{sm}.json")


if __name__ == "__main__":
    main()
