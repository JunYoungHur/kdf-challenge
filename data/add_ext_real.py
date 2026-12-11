"""Extra corpora of REAL speech, used for false alarms only (docs/EVAL_PLAN_EXT.md, section 4).

  human_slr97    OpenSLR 97, Deeply Korean read speech corpus, public sample (CC BY-NC-ND 4.0, kept local):
                 read sentences, one subject group (sub1001), three rooms, 16 kHz PCM16.
                 cond = room (directory name), sub = first nine characters of the file name
                 (sub1001 + room digit + one more digit whose meaning the archive does not document)
  human_minds14  MInDS-14 ko-KR (CC BY 4.0): spoken banking requests, 8 kHz mu-law telephone audio,
                 brought to 16 kHz by common.load_wav like every other source.  cond = intent class

No fake speech is made from them and nothing is trained or tuned on them.  Every file goes through the
steps of the Zeroth and FLEURS human c0 cells with the same parameters:
    load_wav (mono, 16 kHz) -> speech_bounds -> crop_start (dropped when the speech span is shorter than
    the crop) -> standardize -> PCM16
Rows go to <data_dir>/protocol_ext.csv (split eval, rendering c0; PROTOCOL_FIELDS + cond, sub).  The
numbers printed here are also written to results/ext_data.json.

  python data/add_ext_real.py --data_dir kdf_data --limit 20     # code check, writes *_smoke files
  python data/add_ext_real.py --data_dir kdf_data
"""
import argparse
import collections
import io
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import (PROTOCOL_FIELDS, SR, STAT_FIELDS, crop_start, file_stats, load_wav, read_csv, save_wav,  # noqa: E402
                    speech_bounds, standardize, write_csv)

FIELDS = PROTOCOL_FIELDS + ["cond", "sub"]
SPLIT = "eval"
ROOMS = ["AirbnbStudio", "AnechoicChamber", "DanceStudio"]
SAFE = re.compile(r"[A-Za-z0-9_]+")          # names from the archives end up in output paths


def slr97_items(raw):
    for room in ROOMS:
        d = os.path.join(raw, room)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(".wav"):
                stem = f[:-4]
                yield {"uid": "sl" + stem, "cond": room, "sub": stem[:9], "speaker": "slr97_" + stem[:7],
                       "open": lambda p=os.path.join(d, f): p}


def minds14_items(parquet):
    import pyarrow.parquet as pq
    for r in pq.read_table(parquet, columns=["path", "audio"]).to_pylist():
        folder, fname = r["path"].split("/")           # 'ko-KR~ATM_LIMIT/602bef265f67b421554f65e7.wav'
        yield {"uid": "md" + fname[:-4], "cond": folder.split("~")[-1], "sub": "", "speaker": "minds14_unknown",
               "open": lambda b=r["audio"]["bytes"]: io.BytesIO(b)}


def process(name, items, D, seed, limit):
    items = sorted(items, key=lambda it: it["uid"])
    assert len({it["uid"] for it in items}) == len(items), f"{name}: file names are not unique"
    assert all(SAFE.fullmatch(it["uid"]) for it in items), f"{name}: unexpected characters in a file name"
    if limit:
        items = items[:: max(1, len(items) // limit)][:limit]
    rows, raw = [], []
    for it in tqdm(items, desc=name, mininterval=5):
        info = sf.info(it["open"]())
        x = load_wav(it["open"]())
        b = speech_bounds(x)
        start = crop_start(it["uid"], b, seed)
        raw.append({"cond": it["cond"], "sub": it["sub"], "sr": info.samplerate, "subtype": info.subtype, "ch": info.channels,
                    "dur": info.frames / info.samplerate, "span": (b[1] - b[0]) / SR,
                    "rms_db": float(10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)), "kept": start is not None})
        if start is None:
            continue
        y = standardize(x, start)
        cid = f"{name}__c0__{it['uid']}"
        rel = f"proc/{name}/c0/{SPLIT}/{cid}.wav"
        save_wav(os.path.join(D, rel), y)
        rows.append({"utt_id": cid, "path": rel, "split": SPLIT, "source": "human", "system": name, "rendering": "c0",
                     "speaker": it["speaker"], "source_utt": it["uid"], "corr_src": "1.0000", "lsd_src": "0.000",
                     "cond": it["cond"], "sub": it["sub"], **file_stats(y)})
    return rows, raw


def quant(v):
    return {k: round(float(np.percentile(v, p)), 3) for k, p in [("min", 0), ("p10", 10), ("median", 50), ("p90", 90), ("max", 100)]}


def describe(raw, rows):
    group = lambda key: {g: {"files": len(rs), "kept": sum(r["kept"] for r in rs),
                             "duration_s_median": round(float(np.median([r["dur"] for r in rs])), 2),
                             "raw_rms_db_median": round(float(np.median([r["rms_db"] for r in rs])), 1)}
                         for g in sorted({r[key] for r in raw}) for rs in [[r for r in raw if r[key] == g]]}
    return {"files": len(raw), "kept": len(rows), "dropped_speech_shorter_than_crop": len(raw) - len(rows),
            "sample_rate": dict(collections.Counter(r["sr"] for r in raw)), "subtype": dict(collections.Counter(r["subtype"] for r in raw)),
            "channels": dict(collections.Counter(r["ch"] for r in raw)),
            "duration_s": quant([r["dur"] for r in raw]), "duration_total_min": round(sum(r["dur"] for r in raw) / 60, 1),
            "speech_span_s": quant([r["span"] for r in raw]), "raw_rms_db": quant([r["rms_db"] for r in raw]),
            "by_cond": group("cond"), "by_sub": group("sub"), "stat_median": stat_median(rows)}


def stat_median(rows):
    return {k: float(np.median([float(r[k]) for r in rows])) for k in STAT_FIELDS} if rows else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--slr97", default="ext_raw/slr97/extracted", help="inside data_dir")
    ap.add_argument("--minds14", default="ext_raw/minds14/ko-KR_train-00000-of-00001.parquet", help="inside data_dir")
    ap.add_argument("--limit", type=int, default=0, help="code check: N files per corpus, spread over the corpus")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    sm = "_smoke" if a.limit else ""
    jobs = [("human_slr97", slr97_items(os.path.join(D, a.slr97))), ("human_minds14", minds14_items(os.path.join(D, a.minds14)))]
    rows, info = [], {}
    for name, items in jobs:
        r, raw = process(name, items, D, a.seed, a.limit)
        rows += r
        info[name] = describe(raw, r)
        info[name]["listen"] = [x["path"] for x in r[:: max(1, len(r) // 5)][:5]]
    assert len({r["utt_id"] for r in rows}) == len(rows)
    out = os.path.join(D, f"protocol_ext{sm}.csv")
    write_csv(out, rows, FIELDS)
    ref = {}                                             # same statistics of the real speech already in the protocol
    for label, pf in [("zeroth_eval_human_c0", "protocol.csv"), ("fleurs_eval_human_c0", "protocol_fleurs.csv")]:
        rs = [r for r in read_csv(os.path.join(D, pf)) if r["split"] == "eval" and r["rendering"] == "c0" and r["source"] == "human"]
        ref[label] = {"files": len(rs), "stat_median": stat_median(rs)}

    for name, s in info.items():
        print(f"\n=== {name}: {s['files']} files read, {s['kept']} kept, {s['dropped_speech_shorter_than_crop']} dropped (speech span shorter than the crop)")
        print(f"  sample rate {s['sample_rate']}, encoding {s['subtype']}, channels {s['channels']}, total {s['duration_total_min']} min")
        print(f"  duration s      {s['duration_s']}")
        print(f"  speech span s   {s['speech_span_s']}")
        print(f"  raw level dBFS  {s['raw_rms_db']}")
        for key in ["by_cond", "by_sub"]:
            if len(s[key]) > 1 and len(s[key]) <= 20:
                for g, v in s[key].items():
                    print(f"    {key[3:]} {g:18s} files {v['files']:5d}  kept {v['kept']:5d}  median duration {v['duration_s_median']:6.2f} s  median raw level {v['raw_rms_db_median']:6.1f} dBFS")
        print("  listen:", *[os.path.join(D, p) for p in s["listen"]], sep="\n    ")
    print("\n=== file statistics after processing (medians; the eight numbers B0 sees) ===")
    print(f"{'':24s}" + "".join(f"{k:>11s}" for k in STAT_FIELDS))
    for label, s in [*((k, v["stat_median"]) for k, v in ref.items()), *((k, v["stat_median"]) for k, v in info.items())]:
        print(f"{label:24s}" + "".join(f"{s[k]:11.4g}" for k in STAT_FIELDS))
    res = os.path.join(ROOT, "results", f"ext_data{sm}.json")
    json.dump({"plan": "docs/EVAL_PLAN_EXT.md", "seed": a.seed, "limit": a.limit, "protocol": os.path.basename(out),
               "corpora": info, "reference": ref}, open(res, "w", encoding="utf-8"), indent=1)
    print(f"\n{len(rows)} rows -> {out}\n-> {res}")


if __name__ == "__main__":
    main()
