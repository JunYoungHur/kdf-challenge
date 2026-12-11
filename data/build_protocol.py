"""Assemble the grid: source (human / generated system) x rendering -> protocol.csv.

Every cell goes through the same final processing (common.standardize): a fixed-length crop
from inside the speech span, fade, RMS normalisation.  A rendering of an utterance is first
time-aligned to its un-rendered version and then cut at the SAME offset, so all renderings of
one utterance are sample-aligned copies of the same 4 s of speech.  Generated speech has its
own speech span (it is a different waveform) but uses the same rule.

An utterance that cannot fill the crop in any requested cell is dropped from ALL cells, so the
set of utterances is identical across cells.

  python data/build_protocol.py --data_dir kdf_data --splits dev --renderings mulaw vocos bigvgan
"""
import argparse
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (CROP, PROTOCOL_FIELDS, align_to, crop_start, file_stats, load_wav, log_spectral_distance,  # noqa: E402
                    read_csv, save_wav, speech_bounds, standardize, write_csv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--renderings", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    D = a.data_dir
    man = [r for r in read_csv(os.path.join(D, "manifest.csv")) if r["role"] == "sample" and r["split"] in a.splits]
    if a.limit:
        man = man[: a.limit]
    gen_root = os.path.join(D, "gen")
    systems = sorted(os.listdir(gen_root)) if os.path.isdir(gen_root) else []
    rows, dropped, lags = [], [], []

    for r in tqdm(man, desc="protocol"):
        uid, split = r["utt_id"], r["split"]
        srcs = [("human", os.path.join(D, r["path"]), (int(r["b_start"]), int(r["b_end"])))]
        for s in systems:
            p = os.path.join(gen_root, s, split, uid + ".wav")
            if os.path.exists(p):
                srcs.append((s, p, None))
            elif os.path.isdir(os.path.join(gen_root, s, split)):
                srcs = None          # this system covers the split but failed on this utterance
                break
        if srcs is None:
            dropped.append(uid)
            continue
        if False:
            pass
        cells, ok = [], True
        for src, path, bounds in srcs:
            x = load_wav(path)
            start = crop_start(uid, bounds or speech_bounds(x), a.seed)
            if start is None:
                ok = False
                break
            cells.append((src, "c0", x, start, 1.0, 0.0))
            for rd in a.renderings:
                if rd.startswith("m_") and src != "human":
                    continue   # decoder-matched cells exist for human speech only (see docs 3.2)
                p = os.path.join(D, "render", rd, src, split, uid + ".wav")
                if not os.path.exists(p):
                    ok = False
                    break
                y, lag = align_to(load_wav(p), x)
                lags.append((rd, lag))
                seg_x, seg_y = x[start: start + CROP], y[start: start + CROP]
                n = min(len(seg_x), len(seg_y))
                corr = float(np.corrcoef(seg_x[:n], seg_y[:n])[0, 1]) if n > 16 else float("nan")
                cells.append((src, rd, y, start, corr, log_spectral_distance(seg_x, seg_y)))
            if not ok:
                break
        if not ok:
            dropped.append(uid)
            continue
        for src, rd, wav, start, corr, lsd in cells:
            y = standardize(wav, start)
            cell_id = f"{src}__{rd}__{uid}"
            rel = os.path.join("proc", src, rd, split, cell_id + ".wav").replace("\\", "/")
            save_wav(os.path.join(D, rel), y)
            rows.append({"utt_id": cell_id, "path": rel, "split": split,
                         "source": "human" if src == "human" else "generated", "system": src,
                         "rendering": rd, "speaker": r["speaker"], "source_utt": uid,
                         "corr_src": f"{corr:.4f}", "lsd_src": f"{lsd:.3f}", **file_stats(y)})

    # keep rows of other splits from an earlier run
    out = os.path.join(D, "protocol.csv")
    old = [x for x in read_csv(out) if x["split"] not in a.splits] if os.path.exists(out) and not a.limit else []
    write_csv(out, old + rows, PROTOCOL_FIELDS)
    for rd in sorted({rd for rd, _ in lags}):
        v = np.array([l for q, l in lags if q == rd])
        print(f"alignment {rd:8s} median lag {np.median(v):+.0f} samples, |lag|>0 in {np.mean(v != 0):.0%}")
    from collections import Counter
    c = Counter((x["split"], x["system"], x["rendering"]) for x in rows)
    for k in sorted(c):
        print(f"{k[0]:5s} {k[1]:10s} {k[2]:8s} {c[k]}")
    print(f"dropped {len(dropped)} utterances (too short in some cell); protocol -> {out} ({len(old) + len(rows)} rows)")


if __name__ == "__main__":
    main()
