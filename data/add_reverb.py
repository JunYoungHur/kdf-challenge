"""Test-time renderings for the reverberation hypothesis (docs/EVAL_PLAN_REVERB.md, sections 2-4).

Four label-preserving renderings, applied with the same code and parameters to real and generated speech:
  rvb_s    synthetic reverberation, RT60 0.30 s, direct-to-reverberant ratio +6 dB, first reflection after 5 ms
  rvb_l    synthetic reverberation, RT60 0.80 s, direct-to-reverberant ratio  0 dB, first reflection after 15 ms
  noise30  additive pink noise, 30 dB below the speech inside the released crop
  noise20  additive pink noise, 20 dB below the speech inside the released crop
The impulse response is computed, not measured: a unit direct sample followed by exponentially decaying
Gaussian noise (-60 dB after RT60), scaled to the requested direct-to-reverberant ratio.

Chain, the same as for the existing renderings: full-length source of an existing c0 cell -> rendering on
the whole file -> cut at the SAME offset as the c0 cell (crop_start) -> standardize -> PCM16.  The random
numbers depend on the seed and the SOURCE utterance id only, so a Zeroth recording and the five fakes made
from the same sentence get the same room and the same noise, and the weak and the strong variant of one
utterance differ in strength only.

Sources (eval, c0): Zeroth real and the five generators, FLEURS real, X1 (OpenSLR 97), X2 (MInDS-14).
Before anything is written, c0 is rebuilt from the source and compared with the stored c0 file.

Outputs: <data_dir>/proc/<system>/<rendering>/eval/*.wav, <data_dir>/protocol_reverb.csv,
results/reverb_data.json, listening copies in <data_dir>/listen_reverb/.  X1 is CC BY-NC-ND 4.0: the files
made from it stay on this machine.

  python data/add_reverb.py --data_dir kdf_data --limit 20      # code check, writes *_smoke files
  python data/add_reverb.py --data_dir kdf_data
"""
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import fftconvolve
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import (CROP, PROTOCOL_FIELDS, SR, STAT_FIELDS, align_to, crop_start, file_stats, load_wav,  # noqa: E402
                    log_spectral_distance, read_csv, save_wav, speech_bounds, standardize, write_csv)

FIELDS = PROTOCOL_FIELDS + ["cond", "sub"]
SPLIT = "eval"
REVERB = {"rvb_s": {"rt60": 0.30, "drr_db": 6.0, "gap_s": 0.005},
          "rvb_l": {"rt60": 0.80, "drr_db": 0.0, "gap_s": 0.015}}
NOISE = {"noise30": 30.0, "noise20": 20.0}
RENDERINGS = [*REVERB, *NOISE]
N_TAIL_MAX = int(round(max(p["rt60"] for p in REVERB.values()) * SR))
ROOMS = ["AirbnbStudio", "AnechoicChamber", "DanceStudio"]
SAFE = re.compile(r"[A-Za-z0-9_]+")
TOL_C0 = 2.0 / 32768                       # two PCM16 steps


def rng_for(seed, kind, uid):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:{kind}:{uid}".encode()).hexdigest()[:16], 16))


def make_rir(w, rt60, drr_db, gap_s):
    """Unit direct sample + decaying-noise tail from the first reflection on; tail energy = 10^(-DRR/10)."""
    n_tail, n0 = int(round(rt60 * SR)), int(round(gap_s * SR))
    tail = w[:n_tail] * np.exp(-3.0 * np.log(10.0) * (np.arange(n_tail) / SR) / rt60)
    tail *= np.sqrt(10.0 ** (-drr_db / 10.0) / np.sum(tail ** 2))
    h = np.zeros(n0 + n_tail)
    h[0] = 1.0
    h[n0:] = tail
    return h, n0


def measure_rir(h, n0):
    """(RT60 from the Schroeder decay curve, line fit between -5 and -35 dB; direct-to-reverberant ratio in dB)."""
    tail = h[n0:]
    edc = np.cumsum(tail[::-1] ** 2)[::-1]
    db = 10 * np.log10(edc / edc[0])
    m = (db <= -5) & (db >= -35)
    slope = np.polyfit(np.arange(len(tail))[m] / SR, db[m], 1)[0]
    return float(-60.0 / slope), float(10 * np.log10(h[0] ** 2 / np.sum(h[1:] ** 2)))


def pink(rng, n):
    """Gaussian noise with a 1/f power spectrum (nothing below 20 Hz), n samples."""
    L = next_fast_len(n, real=True)
    W = np.fft.rfft(rng.standard_normal(L))
    f = np.fft.rfftfreq(L, 1 / SR)
    g = np.zeros_like(f)
    g[f >= 20.0] = 1.0 / np.sqrt(f[f >= 20.0])
    return np.fft.irfft(W * g, L)[:n]


def sources(D, minds14, slr97, limit):
    """Every eval c0 cell that gets the renderings: (row of the c0 cell, opener of its full-length source, bounds)."""
    c0 = lambda f: sorted((r for r in read_csv(os.path.join(D, f)) if r["split"] == SPLIT and r["rendering"] == "c0"),
                          key=lambda r: (r["system"], r["source_utt"]))
    man = read_csv(os.path.join(D, "manifest.csv"))
    assert len({r["utt_id"] for r in man}) == len(man), "manifest: utt_id is not unique"
    man = {r["utt_id"]: r for r in man}
    md = None
    out = []
    for r in c0("protocol.csv") + c0("protocol_fleurs.csv") + c0("protocol_ext.csv"):
        s, uid = r["system"], r["source_utt"]
        assert SAFE.fullmatch(uid) and SAFE.fullmatch(s), f"unexpected characters: {s} {uid}"
        bounds = None
        if s == "human":
            m = man[uid]
            path, bounds = os.path.join(D, m["path"]), (int(m["b_start"]), int(m["b_end"]))
        elif s == "human_fleurs":
            path = os.path.join(D, "fleurs_raw", "test", uid[2:] + ".wav")
        elif s == "human_slr97":
            assert r["cond"] in ROOMS, r["cond"]
            path = os.path.join(D, slr97, r["cond"], uid[2:] + ".wav")
        elif s == "human_minds14":
            if md is None:
                import pyarrow.parquet as pq
                md = {"md" + x["path"].split("/")[-1][:-4]: x["audio"]["bytes"]
                      for x in pq.read_table(os.path.join(D, minds14), columns=["path", "audio"]).to_pylist()}
            path = None
        else:                                              # a generator in the Zeroth condition
            path = os.path.join(D, "gen", s, SPLIT, uid + ".wav")
        opener = (lambda b=md[uid]: io.BytesIO(b)) if path is None else (lambda p=path: p)
        out.append((r, opener, bounds))
    if limit:                                              # N per system, spread; the same sentences for Zeroth real and fakes
        by = {}
        for it in out:
            by.setdefault(it[0]["system"], []).append(it)
        out = sum([v[:: max(1, len(v) // limit)][:limit] for v in by.values()], [])
    return out


def quant(v):
    return {k: round(float(np.percentile(v, p)), 4) for k, p in [("min", 0), ("p10", 10), ("median", 50), ("p90", 90), ("max", 100)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--slr97", default="ext_raw/slr97/extracted", help="inside data_dir")
    ap.add_argument("--minds14", default="ext_raw/minds14/ko-KR_train-00000-of-00001.parquet", help="inside data_dir")
    ap.add_argument("--limit", type=int, default=0, help="code check: N sources per system, spread")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    sm = "_smoke" if a.limit else ""
    items = sources(D, a.minds14, a.slr97, a.limit)
    rows, d0_max, rir, snr = [], 0.0, {k: [] for k in REVERB}, {k: [] for k in NOISE}
    ver = {}                                               # (rendering, group) -> list of (corr, lsd, lag, level change dB)
    for r, opener, bounds in tqdm(items, desc="reverb", mininterval=10):
        s, uid = r["system"], r["source_utt"]
        x = load_wav(opener())
        start = crop_start(uid, bounds or speech_bounds(x), a.seed)
        assert start is not None, f"{s} {uid}: the c0 cell exists but the source does not fill the crop"
        d0 = float(np.abs(standardize(x, start) - load_wav(os.path.join(D, r["path"]))).max())
        assert d0 <= TOL_C0, f"{s} {uid}: rebuilt c0 differs from the stored file by {d0:.2e}"
        d0_max = max(d0_max, d0)
        seg = x[start: start + CROP].astype(np.float64)
        rend = {}
        w = rng_for(a.seed, "rvb", uid).standard_normal(N_TAIL_MAX)
        for name, p in REVERB.items():
            h, n0 = make_rir(w, **p)
            rir[name].append(measure_rir(h, n0))
            rend[name] = fftconvolve(x.astype(np.float64), h)[: len(x)].astype(np.float32)
        nz = pink(rng_for(a.seed, "noise", uid), len(x))
        px, pn = np.var(seg), np.var(nz[start: start + CROP])
        for name, db in NOISE.items():
            y = (x + np.sqrt(px / (pn * 10.0 ** (db / 10.0))) * nz).astype(np.float32)
            snr[name].append(float(10 * np.log10(px / np.var(y[start: start + CROP].astype(np.float64) - seg))))
            rend[name] = y
        grp = s if s != "human_slr97" else f"{s}/{r['cond']}"
        for name, y in rend.items():
            sy = y[start: start + CROP].astype(np.float64)
            ver.setdefault((name, grp), []).append((float(np.corrcoef(seg, sy)[0, 1]), log_spectral_distance(seg, sy),
                                                    align_to(y, x)[1], float(10 * np.log10(np.var(sy) / px))))
            out = standardize(y, start)
            cid = f"{s}__{name}__{uid}"
            rel = f"proc/{s}/{name}/{SPLIT}/{cid}.wav"
            save_wav(os.path.join(D, rel), out)
            rows.append({"utt_id": cid, "path": rel, "split": SPLIT, "source": r["source"], "system": s, "rendering": name,
                         "speaker": r["speaker"], "source_utt": uid, "corr_src": f"{ver[(name, grp)][-1][0]:.4f}",
                         "lsd_src": f"{ver[(name, grp)][-1][1]:.3f}", "cond": r.get("cond", ""), "sub": r.get("sub", ""),
                         **file_stats(out)})
    assert len({x["utt_id"] for x in rows}) == len(rows)
    proto = os.path.join(D, f"protocol_reverb{sm}.csv")
    write_csv(proto, rows, FIELDS)

    # ---- listening copies: five utterances, c0 and the four renderings each ----
    c0_of = {(r["system"], r["source_utt"]): r for r, _, _ in items}
    mid = lambda sel: sorted(k for k in c0_of if sel(c0_of[k]))[len([k for k in c0_of if sel(c0_of[k])]) // 2]
    z = mid(lambda r: r["system"] == "human")
    picks = [("1_X1-anechoic-real", mid(lambda r: r.get("cond") == "AnechoicChamber")),
             ("2_X1-dance-studio-real", mid(lambda r: r.get("cond") == "DanceStudio")),
             ("3_Zeroth-real", z), ("4_Qwen3TTS-fake-same-sentence", ("qwen3_tts", z[1])),
             ("5_FLEURS-real", mid(lambda r: r["system"] == "human_fleurs"))]
    ldir = os.path.join(D, f"listen_reverb{sm}")
    os.makedirs(ldir, exist_ok=True)
    listen = []
    for tag, (s, uid) in picks:
        for name in ["c0", *RENDERINGS]:
            src = os.path.join(D, c0_of[(s, uid)]["path"] if name == "c0" else f"proc/{s}/{name}/{SPLIT}/{s}__{name}__{uid}.wav")
            dst = os.path.join(ldir, f"{tag}__{name}.wav")
            shutil.copyfile(src, dst)
            listen.append(dst)

    # ---- report ----
    n_src = {}
    for r, _, _ in items:
        n_src[r["system"]] = n_src.get(r["system"], 0) + 1
    print(f"\n=== sources (eval c0 cells): {len(items)} files -> {len(rows)} rendered files")
    print("   " + ", ".join(f"{k} {v}" for k, v in n_src.items()))
    print(f"=== c0 rebuilt from the source vs the stored c0 file: max |difference| {d0_max:.2e} (limit {TOL_C0:.2e})")
    R = {"plan": "docs/EVAL_PLAN_REVERB.md", "seed": a.seed, "limit": a.limit, "protocol": os.path.basename(proto),
         "renderings": {**REVERB, **{k: {"snr_db": v} for k, v in NOISE.items()}}, "n_sources": n_src, "n_files": len(rows),
         "c0_rebuild_max_abs_diff": d0_max, "c0_rebuild_limit": TOL_C0, "rir": {}, "noise": {}, "difference_to_source": {},
         "stat_median": {}, "listen": listen}
    print("=== impulse responses, measured again (one per source utterance)")
    for name, p in REVERB.items():
        t, dr = np.array(rir[name]).T
        R["rir"][name] = {"rt60_nominal_s": p["rt60"], "rt60_measured_s": quant(t), "drr_nominal_db": p["drr_db"], "drr_measured_db": quant(dr)}
        print(f"   {name:8s} RT60 nominal {p['rt60']:.2f} s, measured median {np.median(t):.3f} (min {t.min():.3f}, max {t.max():.3f}); "
              f"DRR nominal {p['drr_db']:+.1f} dB, measured {dr.min():+.3f} to {dr.max():+.3f}")
    print("=== noise level, measured again inside the crop")
    for name, db in NOISE.items():
        v = np.array(snr[name])
        R["noise"][name] = {"snr_nominal_db": db, "snr_measured_db": quant(v)}
        print(f"   {name:8s} SNR nominal {db:.0f} dB, measured {v.min():.3f} to {v.max():.3f}")
    print("=== difference to the un-rendered crop (before the final processing)")
    print(f"   {'rendering':9s}{'group':30s}{'n':>6s}{'corr median':>13s}{'(p10, p90)':>18s}{'LSD dB median':>15s}{'(p10, p90)':>16s}{'lag 0':>8s}{'level dB':>10s}")
    for (name, grp), v in sorted(ver.items()):
        c, l, lag, g = np.array(v, float).T
        rec = {"n": len(v), "corr": quant(c), "lsd_db": quant(l), "lag0_share": float(np.mean(lag == 0)), "level_change_db_median": float(np.median(g))}
        R["difference_to_source"].setdefault(name, {})[grp] = rec
        print(f"   {name:9s}{grp:30s}{len(v):6d}{np.median(c):13.3f}{'(%.3f, %.3f)' % (rec['corr']['p10'], rec['corr']['p90']):>18s}"
              f"{np.median(l):15.2f}{'(%.2f, %.2f)' % (rec['lsd_db']['p10'], rec['lsd_db']['p90']):>16s}{100 * rec['lag0_share']:7.0f}%{np.median(g):10.2f}")
    print("=== file statistics after processing (medians; the eight numbers B0 sees)")
    print(f"   {'cell':34s}" + "".join(f"{k:>11s}" for k in STAT_FIELDS))
    cells = {}
    for r, _, _ in items:
        cells.setdefault(f"{r['system']}/c0", []).append(r)
    for r in rows:
        cells.setdefault(f"{r['system']}/{r['rendering']}", []).append(r)
    for cell in sorted(cells):
        R["stat_median"][cell] = {k: float(np.median([float(r[k]) for r in cells[cell]])) for k in STAT_FIELDS}
        print(f"   {cell:34s}" + "".join(f"{R['stat_median'][cell][k]:11.4g}" for k in STAT_FIELDS))
    print("=== listen (c0 and the four renderings of five utterances)", *listen, sep="\n   ")
    res = os.path.join(ROOT, "results", f"reverb_data{sm}.json")
    json.dump(R, open(res, "w", encoding="utf-8"), indent=1)
    print(f"\n{len(rows)} rows -> {proto}\n-> {res}")


if __name__ == "__main__":
    main()
