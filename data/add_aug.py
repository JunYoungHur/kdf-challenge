"""Training-time augmentation copies of the train and dev c0 cells (docs/EVAL_PLAN_AUG.md, section 1).

Three label-preserving copies, applied with the same code and parameters to real and generated speech:
  aug_r    synthetic reverberation (same construction as data/add_reverb.py): RT60 U(0.20, 1.00) s,
           direct-to-reverberant ratio U(-6, +9) dB, first reflection after U(3, 20) ms
  aug_n    additive pink noise, SNR U(15, 35) dB inside the released crop
  aug_rn   reverberation, then noise; both drawn again from the same ranges
The random numbers depend on the seed and the SOURCE utterance id only, so a Zeroth recording and the five
fakes made from the same sentence get the same parameters, the same tail and the same noise.

Chain, as for every other rendering: full-length source -> rendering on the whole file -> cut at the offset of
the c0 cell -> standardize -> PCM16.  Before anything is written c0 is rebuilt and compared with the stored file.

Outputs: <data_dir>/proc/<system>/<aug>/<split>/*.wav, <data_dir>/protocol_aug.csv, results/aug_data.json,
listening copies in <data_dir>/listen_aug/.

  python data/add_aug.py --data_dir kdf_data --limit 20      # code check, writes *_smoke files
  python data/add_aug.py --data_dir kdf_data
"""
import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import fftconvolve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import (CROP, SR, STAT_FIELDS, crop_start, file_stats, load_wav, log_spectral_distance, read_csv,  # noqa: E402
                    save_wav, speech_bounds, standardize, write_csv)
from data.add_reverb import FIELDS, SAFE, TOL_C0, make_rir, measure_rir, pink, quant, rng_for  # noqa: E402

AUGS = ["aug_r", "aug_n", "aug_rn"]
SPLITS = ["train", "dev"]
RT60, DRR, GAP, SNR = (0.20, 1.00), (-6.0, 9.0), (0.003, 0.020), (15.0, 35.0)


def draw_rir(seed, kind, uid):
    rng = rng_for(seed, kind, uid)
    p = {"rt60": float(rng.uniform(*RT60)), "drr_db": float(rng.uniform(*DRR)), "gap_s": float(rng.uniform(*GAP))}
    h, n0 = make_rir(rng.standard_normal(int(round(RT60[1] * SR))), **p)
    return h, n0, p


def add_noise(seed, kind, uid, y, start):
    rng = rng_for(seed, kind, uid)
    snr = float(rng.uniform(*SNR))
    nz = pink(rng, len(y))
    seg = y[start: start + CROP].astype(np.float64)
    out = (y + np.sqrt(np.var(seg) / (np.var(nz[start: start + CROP]) * 10.0 ** (snr / 10.0))) * nz).astype(np.float32)
    got = float(10 * np.log10(np.var(seg) / np.var(out[start: start + CROP].astype(np.float64) - seg)))
    return out, snr, got


def work(job):
    """One source utterance -> its three copies.  Returns (protocol rows, verification record)."""
    D, seed, r, path, bounds = job
    s, uid, split = r["system"], r["source_utt"], r["split"]
    x = load_wav(path)
    start = crop_start(uid, bounds or speech_bounds(x), seed)
    assert start is not None, f"{s} {uid}: the c0 cell exists but the source does not fill the crop"
    d0 = float(np.abs(standardize(x, start) - load_wav(os.path.join(D, r["path"]))).max())
    assert d0 <= TOL_C0, f"{s} {uid}: rebuilt c0 differs from the stored file by {d0:.2e}"
    seg = x[start: start + CROP].astype(np.float64)
    conv = lambda h: fftconvolve(x.astype(np.float64), h)[: len(x)].astype(np.float32)
    par, rend = {}, {}
    h, n0, p = draw_rir(seed, "augr", uid)
    rend["aug_r"], par["aug_r"] = conv(h), {**p, "rt60_measured": measure_rir(h, n0)[0], "drr_measured": measure_rir(h, n0)[1]}
    rend["aug_n"], snr, got = add_noise(seed, "augn", uid, x, start)
    par["aug_n"] = {"snr_db": snr, "snr_measured": got}
    h, n0, p = draw_rir(seed, "augrn_r", uid)
    rend["aug_rn"], snr, got = add_noise(seed, "augrn_n", uid, conv(h), start)
    par["aug_rn"] = {**p, "snr_db": snr, "snr_measured": got}
    rows, ver = [], {}
    for name, y in rend.items():
        sy = y[start: start + CROP].astype(np.float64)
        ver[name] = (float(np.corrcoef(seg, sy)[0, 1]), log_spectral_distance(seg, sy))
        out = standardize(y, start)
        cid = f"{s}__{name}__{uid}"
        rel = f"proc/{s}/{name}/{split}/{cid}.wav"
        save_wav(os.path.join(D, rel), out)
        rows.append({"utt_id": cid, "path": rel, "split": split, "source": r["source"], "system": s, "rendering": name,
                     "speaker": r["speaker"], "source_utt": uid, "corr_src": f"{ver[name][0]:.4f}", "lsd_src": f"{ver[name][1]:.3f}",
                     "cond": "", "sub": "", **file_stats(out)})
    return rows, {"system": s, "split": split, "d0": d0, "par": par, "ver": ver}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--limit", type=int, default=0, help="code check: N sources per system and split, spread")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--set", default="zeroth", choices=["zeroth", "fleurs"],
                    help="zeroth: train and dev of protocol.csv; fleurs: FLEURS dev real and FLEURS-condition fakes (plan section 8)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    sm = ("_fleurs" if a.set == "fleurs" else "") + ("_smoke" if a.limit else "")
    man = {r["utt_id"]: r for r in read_csv(os.path.join(D, "manifest.csv"))}
    if a.set == "fleurs":
        src = [r for f in ["protocol_fleurs.csv", "protocol_fleurs_fake.csv"] for r in read_csv(os.path.join(D, f)) if r["split"] == "dev"]
    else:
        src = [r for r in read_csv(os.path.join(D, "protocol.csv")) if r["split"] in SPLITS]
    c0 = sorted((r for r in src if r["rendering"] == "c0"), key=lambda r: (r["split"], r["system"], r["source_utt"]))
    if a.limit:
        by = {}
        for r in c0:
            by.setdefault((r["split"], r["system"]), []).append(r)
        c0 = sum([v[:: max(1, len(v) // a.limit)][: a.limit] for v in by.values()], [])
    jobs = []
    for r in c0:
        s, uid = r["system"], r["source_utt"]
        assert SAFE.fullmatch(uid) and SAFE.fullmatch(s), f"unexpected characters: {s} {uid}"
        if s == "human_fleurs":
            jobs.append((D, a.seed, r, os.path.join(D, "fleurs_raw", r["split"], uid[2:] + ".wav"), None))
        elif s.endswith("_fleurs"):
            jobs.append((D, a.seed, r, os.path.join(D, "gen_fleurs", s[: -len("_fleurs")], r["split"], uid + ".wav"), None))
        elif s == "human":
            m = man[uid]
            jobs.append((D, a.seed, r, os.path.join(D, m["path"]), (int(m["b_start"]), int(m["b_end"]))))
        else:
            jobs.append((D, a.seed, r, os.path.join(D, "gen", s, r["split"], uid + ".wav"), None))
    rows, recs = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (rw, rec) in enumerate(ex.map(work, jobs, chunksize=16)):
            rows += rw
            recs.append(rec)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1} / {len(jobs)} sources", flush=True)
    assert len({x["utt_id"] for x in rows}) == len(rows)
    proto = os.path.join(D, f"protocol_aug{sm}.csv")
    write_csv(proto, rows, FIELDS)

    # ---- listening copies: five dev utterances, c0 and the three copies each ----
    dev = {(r["system"], r["source_utt"]): r for r in c0 if r["split"] == "dev"}
    if a.set == "fleurs":
        hs = sorted(u for (s, u) in dev if s == "human_fleurs" and all((g, u) in dev for g in ["qwen3_tts_fleurs", "knnvc_fleurs", "xtts_v2_fleurs"]))
        picks = [("1_FLEURS-real", ("human_fleurs", hs[len(hs) // 4])), ("2_Qwen3TTS-fake-same-sentence", ("qwen3_tts_fleurs", hs[len(hs) // 4])),
                 ("3_FLEURS-real", ("human_fleurs", hs[len(hs) // 2])), ("4_kNN-VC-fake-same-sentence", ("knnvc_fleurs", hs[len(hs) // 2])),
                 ("5_XTTS-fake", ("xtts_v2_fleurs", hs[3 * len(hs) // 4]))]
    else:
        hs = sorted(u for (s, u) in dev if s == "human")
        picks = [("1_Zeroth-real", ("human", hs[len(hs) // 4])), ("2_Qwen3TTS-fake-same-sentence", ("qwen3_tts", hs[len(hs) // 4])),
                 ("3_Zeroth-real", ("human", hs[len(hs) // 2])), ("4_kNN-VC-fake-same-sentence", ("knnvc", hs[len(hs) // 2])),
                 ("5_XTTS-fake", ("xtts_v2", hs[3 * len(hs) // 4]))]
    ldir = os.path.join(D, f"listen_aug{sm}")
    os.makedirs(ldir, exist_ok=True)
    listen = []
    for tag, (s, uid) in picks:
        for name in ["c0", *AUGS]:
            src = os.path.join(D, dev[(s, uid)]["path"] if name == "c0" else f"proc/{s}/{name}/dev/{s}__{name}__{uid}.wav")
            dst = os.path.join(ldir, f"{tag}__{name}.wav")
            shutil.copyfile(src, dst)
            listen.append(dst)

    # ---- report ----
    n_src = {}
    for rec in recs:
        k = f"{rec['split']}/{rec['system']}"
        n_src[k] = n_src.get(k, 0) + 1
    d0_max = max(rec["d0"] for rec in recs)
    col = lambda name, key: np.array([rec["par"][name][key] for rec in recs])
    R = {"plan": "docs/EVAL_PLAN_AUG.md", "seed": a.seed, "limit": a.limit, "protocol": os.path.basename(proto),
         "ranges": {"rt60_s": RT60, "drr_db": DRR, "gap_s": GAP, "snr_db": SNR}, "n_sources": n_src, "n_files": len(rows),
         "c0_rebuild_max_abs_diff": d0_max, "c0_rebuild_limit": TOL_C0,
         "drawn": {"aug_r": {k: quant(col("aug_r", k)) for k in ["rt60", "rt60_measured", "drr_db", "drr_measured", "gap_s"]},
                   "aug_n": {k: quant(col("aug_n", k)) for k in ["snr_db", "snr_measured"]},
                   "aug_rn": {k: quant(col("aug_rn", k)) for k in ["rt60", "drr_db", "gap_s", "snr_db", "snr_measured"]}},
         "max_abs_measured_minus_drawn": {"aug_r_drr_db": float(np.abs(col("aug_r", "drr_measured") - col("aug_r", "drr_db")).max()),
                                          "aug_n_snr_db": float(np.abs(col("aug_n", "snr_measured") - col("aug_n", "snr_db")).max()),
                                          "aug_rn_snr_db": float(np.abs(col("aug_rn", "snr_measured") - col("aug_rn", "snr_db")).max()),
                                          "aug_r_rt60_rel": float(np.abs(col("aug_r", "rt60_measured") / col("aug_r", "rt60") - 1).max())},
         "difference_to_source": {}, "stat_median": {}, "listen": listen}
    print(f"\n=== sources (train and dev c0 cells): {len(jobs)} files -> {len(rows)} copies")
    print("   " + ", ".join(f"{k} {v}" for k, v in sorted(n_src.items())))
    print(f"=== c0 rebuilt from the source vs the stored c0 file: max |difference| {d0_max:.2e} (limit {TOL_C0:.2e})")
    print("=== drawn parameters (min / p10 / median / p90 / max)")
    for name, v in R["drawn"].items():
        for k, q in v.items():
            print(f"   {name:7s}{k:15s}" + "  ".join(f"{q[x]:8.3f}" for x in ["min", "p10", "median", "p90", "max"]))
    print("   largest |measured - drawn|:", json.dumps(R["max_abs_measured_minus_drawn"]))
    print("=== difference to the un-rendered crop (before the final processing)")
    print(f"   {'copy':8s}{'system':16s}{'n':>6s}{'corr median':>13s}{'(p10, p90)':>18s}{'LSD dB median':>15s}{'(p10, p90)':>16s}")
    for name in AUGS:
        for s in sorted({rec["system"] for rec in recs}):
            c, l = np.array([rec["ver"][name] for rec in recs if rec["system"] == s]).T
            R["difference_to_source"].setdefault(name, {})[s] = {"n": len(c), "corr": quant(c), "lsd_db": quant(l)}
            print(f"   {name:8s}{s:16s}{len(c):6d}{np.median(c):13.3f}{'(%.3f, %.3f)' % tuple(np.percentile(c, [10, 90])):>18s}"
                  f"{np.median(l):15.2f}{'(%.2f, %.2f)' % tuple(np.percentile(l, [10, 90])):>16s}")
    print("=== file statistics after processing (medians, dev; the eight numbers B0 sees)")
    print(f"   {'cell':26s}" + "".join(f"{k:>11s}" for k in STAT_FIELDS))
    cells = {}
    for r in [r for r in c0 if r["split"] == "dev"] + [r for r in rows if r["split"] == "dev"]:
        cells.setdefault(f"{r['system']}/{r['rendering']}", []).append(r)
    for cell in sorted(cells):
        R["stat_median"][cell] = {k: float(np.median([float(r[k]) for r in cells[cell]])) for k in STAT_FIELDS}
        print(f"   {cell:26s}" + "".join(f"{R['stat_median'][cell][k]:11.4g}" for k in STAT_FIELDS))
    print("=== listen (c0 and the three copies of five dev utterances)", *listen, sep="\n   ")
    res = os.path.join(ROOT, "results", f"aug_data{sm}.json")
    json.dump(R, open(res, "w", encoding="utf-8"), indent=1)
    print(f"\n{len(rows)} rows -> {proto}\n-> {res}")


if __name__ == "__main__":
    main()
