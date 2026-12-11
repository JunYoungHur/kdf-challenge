"""Second corpus of REAL speech (FLEURS ko_kr), processed exactly like the Zeroth human cells.

Purpose: the detectors were trained with real speech from one corpus only.  If real speech
from another corpus is flagged as generated, they learned the corpus, not the provenance.
FLEURS has no speaker ids; the sentence id is stored in the speaker column (several people
read the same sentence), so bootstrap units are sentences, not speakers.

  python data/add_real_corpus.py --data_dir kdf_data --split dev --limit 20
"""
import argparse
import os
import sys
import tarfile

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CROP, PROTOCOL_FIELDS, align_to, crop_start, file_stats, load_wav, log_spectral_distance,  # noqa: E402
                    save_wav, speech_bounds, standardize, write_csv)

NAME = "human_fleurs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--split", default="dev", choices=["dev", "test"], help="FLEURS split; test is kept for eval")
    ap.add_argument("--renderings", nargs="*", default=["mulaw", "vocos", "bigvgan"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    D = a.data_dir
    raw = os.path.join(D, "fleurs_raw")
    wav_dir = os.path.join(raw, a.split)
    if not os.path.isdir(wav_dir):
        with tarfile.open(os.path.join(raw, "dl", f"{a.split}.tar.gz")) as t:
            t.extractall(raw, filter="data")
    meta = [l.rstrip("\n").split("\t") for l in open(os.path.join(raw, "dl", f"{a.split}.tsv"), encoding="utf-8")]
    meta = [m for m in meta if os.path.exists(os.path.join(wav_dir, m[1]))]
    if a.limit:
        meta = meta[: a.limit]
    our_split = "dev" if a.split == "dev" else "eval"
    from render import RENDERERS
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runs = {rd: RENDERERS[rd](dev) for rd in a.renderings}
    rows, dropped = [], 0
    for m in tqdm(meta, desc=NAME):
        uid = "fl" + m[1][:-4]
        x = load_wav(os.path.join(wav_dir, m[1]))
        start = crop_start(uid, speech_bounds(x), a.seed)
        if start is None:
            dropped += 1
            continue
        cells = [("c0", x, 1.0, 0.0)]
        for rd, run in runs.items():
            y, _ = align_to(np.asarray(run(x), np.float32), x)
            sx, sy = x[start: start + CROP], y[start: start + CROP]
            n = min(len(sx), len(sy))
            cells.append((rd, y, float(np.corrcoef(sx[:n], sy[:n])[0, 1]), log_spectral_distance(sx, sy)))
        for rd, wav, corr, lsd in cells:
            y = standardize(wav, start)
            cid = f"{NAME}__{rd}__{uid}"
            rel = f"proc/{NAME}/{rd}/{our_split}/{cid}.wav"
            save_wav(os.path.join(D, rel), y)
            rows.append({"utt_id": cid, "path": rel, "split": our_split, "source": "human", "system": NAME,
                         "rendering": rd, "speaker": "flsent" + m[0], "source_utt": uid,
                         "corr_src": f"{corr:.4f}", "lsd_src": f"{lsd:.3f}", **file_stats(y)})
    out = os.path.join(D, f"protocol_fleurs{'_smoke' if a.limit else ''}.csv")
    if os.path.exists(out) and not a.limit:
        from common import read_csv
        rows = [r for r in read_csv(out) if r["split"] != our_split] + rows
    write_csv(out, rows, PROTOCOL_FIELDS)
    print(f"{len(meta)} files, dropped {dropped} (speech shorter than the crop), {len(rows)} rows -> {out}")
    for rd in ["c0", *a.renderings]:
        v = [float(r["lsd_src"]) for r in rows if r["rendering"] == rd]
        print(f"  {rd:8s} n={len(v)} mean LSD to original {np.mean(v):.2f} dB")
    print("listen:", *[os.path.join(D, r["path"]) for r in rows if r["rendering"] == "c0"][:5], sep="\n  ")


if __name__ == "__main__":
    main()
