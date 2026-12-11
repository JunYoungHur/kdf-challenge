"""Test-time reverberation from simulated rooms (docs/EVAL_PLAN_ROOM.md, sections 2-4).

Three label-preserving renderings, applied with the same code and parameters to real and generated speech:
  room_s   4.0 x 3.2 x 2.6 m,  target RT60 0.30 s at 1 kHz, source 0.5 m from the microphone
  room_m   6.0 x 5.0 x 2.8 m,  target RT60 0.50 s,          1.5 m
  room_l  10.0 x 8.0 x 3.5 m,  target RT60 0.80 s,          3.0 m
The impulse response is computed with the image-source method for a rectangular room (every wall reflection is
an image of the source), with an absorption that grows with frequency, so high frequencies die away sooner.
Sixteen source / microphone placements per room are drawn once; an utterance picks one by a hash of its SOURCE
utterance id, so a Zeroth recording and the five fakes of the same sentence get the same room response.

Chain as in data/add_reverb.py: full-length source of an existing c0 cell -> convolution (cut to the source
length, direct sound at sample 0) -> cut at the offset of the c0 cell -> standardize -> PCM16.

Outputs: <data_dir>/proc/<system>/<rendering>/eval/*.wav, <data_dir>/protocol_room.csv, results/room_data.json,
listening copies in <data_dir>/listen_room/.  X1 is CC BY-NC-ND 4.0: the files made from it stay on this machine.

  python data/add_room.py --data_dir kdf_data --limit 20      # code check, writes *_smoke files
  python data/add_room.py --data_dir kdf_data
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
from scipy.signal import fftconvolve
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import (CROP, SR, STAT_FIELDS, align_to, crop_start, file_stats, load_wav, log_spectral_distance,  # noqa: E402
                    save_wav, speech_bounds, standardize, write_csv)
from data.add_reverb import FIELDS, SPLIT, TOL_C0, quant, sources  # noqa: E402

C_SOUND, K_POS, WALL, Z_LO, Z_HI, HP_LO, HP_HI = 343.0, 16, 0.5, 1.2, 1.8, 50.0, 100.0
BANDS = np.array([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0])
PROFILE = np.array([0.55, 0.65, 0.80, 1.00, 1.15, 1.30, 1.45])
ROOMS = {"room_s": {"dims": (4.0, 3.2, 2.6), "rt60": 0.30, "dist": 0.5},
         "room_m": {"dims": (6.0, 5.0, 2.8), "rt60": 0.50, "dist": 1.5},
         "room_l": {"dims": (10.0, 8.0, 3.5), "rt60": 0.80, "dist": 3.0}}
RENDERINGS = list(ROOMS)


def eyring_absorption(dims, rt60):
    V, S = float(np.prod(dims)), 2.0 * (dims[0] * dims[1] + dims[0] * dims[2] + dims[1] * dims[2])
    return 1.0 - np.exp(-0.161 * V / (S * rt60))


def placements(rng, dims, dist, k):
    out = []
    while len(out) < k:
        src = np.array([rng.uniform(WALL, dims[0] - WALL), rng.uniform(WALL, dims[1] - WALL), rng.uniform(Z_LO, Z_HI)])
        dz = rng.uniform(Z_LO, Z_HI) - src[2]
        if abs(dz) >= dist:
            continue
        th, hd = rng.uniform(0, 2 * np.pi), np.sqrt(dist ** 2 - dz ** 2)
        mic = src + np.array([hd * np.cos(th), hd * np.sin(th), dz])
        if WALL <= mic[0] <= dims[0] - WALL and WALL <= mic[1] <= dims[1] - WALL:
            out.append((src, mic))
    return out


def band_weights(n):
    """Triangular weights over log frequency, one row per band, summing to 1 at every frequency."""
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    return np.stack([np.interp(np.log2(f), np.log2(BANDS), np.eye(len(BANDS))[b]) for b in range(len(BANDS))])


def image_rir(dims, src, mic, a1k, n_len):
    """Impulse response of a rectangular room, direct sound = 1 at sample 0.  Returns (h, n early reflections within 50 ms)."""
    d0 = float(np.linalg.norm(src - mic))
    reach = C_SOUND * n_len / SR + d0
    ax = []
    for L, s, m in zip(dims, src, mic):
        N = int(np.ceil(reach / (2 * L))) + 1
        n = np.arange(-N, N + 1)
        pos = np.concatenate([2 * n * L + s, 2 * n * L - s]) - m          # p = 0, p = 1
        refl = np.concatenate([2 * np.abs(n), np.abs(n - 1) + np.abs(n)])
        ax.append((pos, refl))
    d = np.sqrt(ax[0][0][:, None, None] ** 2 + ax[1][0][None, :, None] ** 2 + ax[2][0][None, None, :] ** 2)
    r = ax[0][1][:, None, None] + ax[1][1][None, :, None] + ax[2][1][None, None, :]
    idx = np.rint((d - d0) / C_SOUND * SR).astype(np.int64)
    keep = (idx >= 0) & (idx < n_len)
    d, r, idx = d[keep], r[keep], idx[keep]
    assert np.sum((r == 0)) == 1 and abs(d[r == 0][0] - d0) < 1e-9
    W = band_weights(n_len)
    H = np.zeros(n_len // 2 + 1, complex)
    E = []                                                                  # per band: energy of the reflections over time (direct sound left out)
    for b, rel in enumerate(PROFILE):
        beta = np.sqrt(1.0 - min(0.99, a1k * rel))                          # pressure reflection coefficient of every wall
        amp = beta ** r * d0 / d
        H += W[b] * np.fft.rfft(np.bincount(idx, weights=amp, minlength=n_len))
        E.append(np.bincount(idx[r > 0], weights=amp[r > 0] ** 2, minlength=n_len))
    f = np.fft.rfftfreq(n_len, 1 / SR)                                      # all reflections have the same sign: their sum has a large very
    H *= np.clip((f - HP_LO) / (HP_HI - HP_LO), 0.0, 1.0)                   # low frequency part, removed here (usual for this method)
    return np.fft.irfft(H, n_len), int(np.sum((idx <= int(0.05 * SR)) & (r > 0))), np.array(E)


def measure(h, E):
    """RT60 per band (Schroeder curve of the reflection energy of that band, line fit between -5 and -25 dB); DRR in dB of the final response."""
    rt = []
    for e in E:
        edc = np.cumsum(e[::-1])[::-1]
        db = 10 * np.log10(edc / edc[0] + 1e-30)
        m = (db <= -5) & (db >= -25)
        rt.append(float(-60.0 / np.polyfit(np.arange(len(e))[m] / SR, db[m], 1)[0]))
    return rt, float(10 * np.log10(h[0] ** 2 / np.sum(h[1:] ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--slr97", default="ext_raw/slr97/extracted", help="inside data_dir")
    ap.add_argument("--minds14", default="ext_raw/minds14/ko-KR_train-00000-of-00001.parquet", help="inside data_dir")
    ap.add_argument("--limit", type=int, default=0, help="code check: N sources per system, spread")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--a1k", nargs=3, type=float, default=None, help="absorption at 1 kHz per room; 0 or absent: Eyring's formula for the target RT60")
    ap.add_argument("--rir_only", action="store_true", help="compute and measure the impulse responses, write nothing else")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    sm = "_smoke" if a.limit else ""

    # ---- impulse responses: 16 placements per room ----
    rng = np.random.default_rng(a.seed)
    RIR, rep = {}, {}
    for i, (name, p) in enumerate(ROOMS.items()):
        a1k = a.a1k[i] if a.a1k and a.a1k[i] > 0 else float(eyring_absorption(p["dims"], p["rt60"]))
        n_len = int(round(1.2 * p["rt60"] * SR))
        hs, rts, drrs, early = [], [], [], []
        for src, mic in placements(rng, p["dims"], p["dist"], K_POS):
            h, ne, E = image_rir(p["dims"], src, mic, a1k, n_len)
            rt, drr = measure(h, E)
            hs.append(h), rts.append(rt), drrs.append(drr), early.append(ne)
        RIR[name] = hs
        rts = np.array(rts)
        rep[name] = {"dims_m": p["dims"], "distance_m": p["dist"], "rt60_target_s": p["rt60"], "absorption_1k": a1k, "length_s": n_len / SR,
                     "rt60_measured_s_by_band": {str(int(f)): quant(rts[:, b]) for b, f in enumerate(BANDS)},
                     "drr_db": quant(drrs), "reflections_within_50ms": quant(early)}
        print(f"{name}: absorption at 1 kHz {a1k:.3f}; RT60 median by band " + ", ".join(f"{int(f)} Hz {np.median(rts[:, b]):.2f}" for b, f in enumerate(BANDS))
              + f"; DRR {np.min(drrs):+.1f} to {np.max(drrs):+.1f} dB (median {np.median(drrs):+.1f}); reflections within 50 ms: median {int(np.median(early))}", flush=True)
    if a.rir_only:
        return

    pick = lambda uid: int(hashlib.sha256(f"{a.seed}:room:{uid}".encode()).hexdigest()[:8], 16) % K_POS
    items = sources(D, a.minds14, a.slr97, a.limit)
    rows, d0_max, ver, used = [], 0.0, {}, {}
    for r, opener, bounds in tqdm(items, desc="room", mininterval=10):
        s, uid = r["system"], r["source_utt"]
        x = load_wav(opener())
        start = crop_start(uid, bounds or speech_bounds(x), a.seed)
        assert start is not None, f"{s} {uid}: the c0 cell exists but the source does not fill the crop"
        d0 = float(np.abs(standardize(x, start) - load_wav(os.path.join(D, r["path"]))).max())
        assert d0 <= TOL_C0, f"{s} {uid}: rebuilt c0 differs from the stored file by {d0:.2e}"
        d0_max = max(d0_max, d0)
        seg = x[start: start + CROP].astype(np.float64)
        k = pick(uid)
        used[k] = used.get(k, 0) + 1
        grp = s if s != "human_slr97" else f"{s}/{r['cond']}"
        for name in RENDERINGS:
            y = fftconvolve(x.astype(np.float64), RIR[name][k])[: len(x)].astype(np.float32)
            sy = y[start: start + CROP].astype(np.float64)
            v = (float(np.corrcoef(seg, sy)[0, 1]), log_spectral_distance(seg, sy), align_to(y, x)[1], float(10 * np.log10(np.var(sy) / np.var(seg))))
            ver.setdefault((name, grp), []).append(v)
            out = standardize(y, start)
            cid = f"{s}__{name}__{uid}"
            rel = f"proc/{s}/{name}/{SPLIT}/{cid}.wav"
            save_wav(os.path.join(D, rel), out)
            rows.append({"utt_id": cid, "path": rel, "split": SPLIT, "source": r["source"], "system": s, "rendering": name,
                         "speaker": r["speaker"], "source_utt": uid, "corr_src": f"{v[0]:.4f}", "lsd_src": f"{v[1]:.3f}",
                         "cond": r.get("cond", ""), "sub": r.get("sub", ""), **file_stats(out)})
    assert len({x["utt_id"] for x in rows}) == len(rows)
    proto = os.path.join(D, f"protocol_room{sm}.csv")
    write_csv(proto, rows, FIELDS)

    # ---- listening copies: the five utterances of listen_reverb; c0, the three rooms, and rvb_l of (19) for comparison ----
    c0_of = {(r["system"], r["source_utt"]): r for r, _, _ in items}
    mid = lambda sel: sorted(k for k in c0_of if sel(c0_of[k]))[len([k for k in c0_of if sel(c0_of[k])]) // 2]
    z = mid(lambda r: r["system"] == "human")
    picks = [("1_X1-anechoic-real", mid(lambda r: r.get("cond") == "AnechoicChamber")), ("2_X1-dance-studio-real", mid(lambda r: r.get("cond") == "DanceStudio")),
             ("3_Zeroth-real", z), ("4_Qwen3TTS-fake-same-sentence", ("qwen3_tts", z[1])), ("5_FLEURS-real", mid(lambda r: r["system"] == "human_fleurs"))]
    ldir = os.path.join(D, f"listen_room{sm}")
    os.makedirs(ldir, exist_ok=True)
    listen = []
    for tag, (s, uid) in picks:
        for i, name in enumerate(["c0", *RENDERINGS, "rvb_l"]):
            src = os.path.join(D, c0_of[(s, uid)]["path"] if name == "c0" else f"proc/{s}/{name}/{SPLIT}/{s}__{name}__{uid}.wav")
            if os.path.exists(src):
                dst = os.path.join(ldir, f"{tag}__{i}_{name}{'_old-synthetic' if name == 'rvb_l' else ''}.wav")
                shutil.copyfile(src, dst)
                listen.append(dst)

    # ---- report ----
    n_src = {}
    for r, _, _ in items:
        n_src[r["system"]] = n_src.get(r["system"], 0) + 1
    print(f"\n=== sources (eval c0 cells): {len(items)} files -> {len(rows)} rendered files")
    print("   " + ", ".join(f"{k} {v}" for k, v in n_src.items()))
    print(f"=== c0 rebuilt from the source vs the stored c0 file: max |difference| {d0_max:.2e} (limit {TOL_C0:.2e})")
    print(f"=== placements used: {dict(sorted(used.items()))}")
    R = {"plan": "docs/EVAL_PLAN_ROOM.md", "seed": a.seed, "limit": a.limit, "protocol": os.path.basename(proto), "bands_hz": BANDS.tolist(),
         "absorption_profile": PROFILE.tolist(), "placements_per_room": K_POS, "rooms": rep, "n_sources": n_src, "n_files": len(rows),
         "c0_rebuild_max_abs_diff": d0_max, "c0_rebuild_limit": TOL_C0, "placements_used": {str(k): v for k, v in sorted(used.items())},
         "difference_to_source": {}, "stat_median": {}, "listen": listen}
    print("=== difference to the un-rendered crop (before the final processing)")
    print(f"   {'rendering':9s}{'group':30s}{'n':>6s}{'corr median':>13s}{'(p10, p90)':>18s}{'LSD dB median':>15s}{'(p10, p90)':>16s}{'lag 0':>8s}{'level dB':>10s}")
    for (name, grp), v in sorted(ver.items()):
        c, l, lag, g = np.array(v, float).T
        rec = {"n": len(v), "corr": quant(c), "lsd_db": quant(l), "lag0_share": float(np.mean(lag == 0)), "level_change_db_median": float(np.median(g))}
        R["difference_to_source"].setdefault(name, {})[grp] = rec
        print(f"   {name:9s}{grp:30s}{len(v):6d}{np.median(c):13.3f}{'(%.3f, %.3f)' % (rec['corr']['p10'], rec['corr']['p90']):>18s}"
              f"{np.median(l):15.2f}{'(%.2f, %.2f)' % (rec['lsd_db']['p10'], rec['lsd_db']['p90']):>16s}{100 * rec['lag0_share']:7.0f}%{np.median(g):10.2f}")
    cells = {}
    for r in rows:
        cells.setdefault(f"{r['system']}/{r['rendering']}", []).append(r)
    for cell in sorted(cells):
        R["stat_median"][cell] = {k: float(np.median([float(r[k]) for r in cells[cell]])) for k in STAT_FIELDS}
    print("=== listen", *listen, sep="\n   ")
    res = os.path.join(ROOT, "results", f"room_data{sm}.json")
    json.dump(R, open(res, "w", encoding="utf-8"), indent=1)
    print(f"\n{len(rows)} rows -> {proto}\n-> {res}")


if __name__ == "__main__":
    main()
