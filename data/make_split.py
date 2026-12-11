"""Speaker-disjoint re-split of Zeroth-Korean (CC BY 4.0) for KDF v2.

v1 used the official test set (10 speakers) as eval, which is too few for speaker-level
confidence intervals.  v2 pools all speakers and draws train / dev / eval speaker groups
(default 55 / 20 / 40) with the same number of utterances per speaker.  Two extra utterances
per speaker are set aside as a "prompt pool" (reference audio for voice cloning only, never
used as real samples).  Only utterances whose speech span leaves room for the fixed-length
crop are eligible.

Reads the parquet files already in the Hugging Face cache with the low-level pyarrow reader
(`datasets` / pandas are not needed).

  python data/make_split.py --data_dir kdf_data            # full
  python data/make_split.py --data_dir kdf_data --limit 3  # 3 speakers per split
"""
import argparse
import glob
import io
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CROP, SR, crop_start, resample, save_wav, speech_bounds, write_csv  # noqa: E402

FIELDS = ["utt_id", "path", "split", "speaker", "role", "b_start", "b_end", "zeroth_split", "text"]
N_PROMPT = 2


def open_parquets(cache):
    import pyarrow as pa
    from pyarrow._parquet import ParquetReader
    files = sorted(glob.glob(os.path.join(cache, "snapshots", "*", "data", "*.parquet")))
    if not files:
        sys.exit(f"no parquet files under {cache}")
    out = []
    for f in files:
        r = ParquetReader()
        r.open(pa.memory_map(f))
        out.append((f, r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--cache", default=os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--kresnik--zeroth_korean"))
    ap.add_argument("--n_spk", nargs=3, type=int, default=[55, 20, 40], metavar=("TRAIN", "DEV", "EVAL"))
    ap.add_argument("--n_utt", nargs=3, type=int, default=[30, 10, 10], metavar=("TRAIN", "DEV", "EVAL"))
    ap.add_argument("--limit", type=int, default=0, help="speakers per split (smoke test)")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    readers = open_parquets(a.cache)

    # pass 1: ids and speakers only
    index = []   # (file_idx, row_group, row, id, speaker, zeroth_split)
    for fi, (f, r) in enumerate(readers):
        zs = "test" if os.path.basename(f).startswith("test") else "train"
        for g in range(r.metadata.num_row_groups):
            t = r.read_row_group(g, column_indices=[0, 1])
            for k, (uid, spk) in enumerate(zip(t.column("id").to_pylist(), t.column("speaker_id").to_pylist())):
                index.append((fi, g, k, uid, str(spk), zs))
    by_spk = {}
    for it in index:
        by_spk.setdefault(it[4], []).append(it)
    test_spk = sorted({it[4] for it in index if it[5] == "test"})
    train_spk = sorted(set(by_spk) - set(test_spk))
    print(f"{len(index)} utterances, {len(by_spk)} speakers ({len(test_spk)} from the official test set)")

    # speaker assignment: official test speakers stay in eval, the rest is drawn at random
    order = [train_spk[i] for i in rng.permutation(len(train_spk))]
    n_tr, n_dev, n_ev = a.n_spk
    need_ev = max(0, n_ev - len(test_spk))
    groups = {"eval": test_spk[:n_ev] + order[:need_ev],
              "dev": order[need_ev: need_ev + n_dev],
              "train": order[need_ev + n_dev: need_ev + n_dev + n_tr]}
    if a.limit:
        groups = {k: v[: a.limit] for k, v in groups.items()}
    n_utt = dict(zip(["train", "dev", "eval"], a.n_utt))

    # pass 2: decode candidates in random order until each speaker has enough eligible ones
    wanted = {}   # (file_idx, row_group) -> {row: (split, spk, rank)}
    for split, spks in groups.items():
        for spk in spks:
            items = by_spk[spk]
            for rank, j in enumerate(rng.permutation(len(items))):
                fi, g, k = items[j][:3]
                wanted.setdefault((fi, g), {})[k] = (split, spk, rank)
    cand = {}     # (split, spk) -> list of (rank, id, zeroth_split, text, wav, bounds)
    for (fi, g), rows in sorted(wanted.items()):
        t = readers[fi][1].read_row_group(g)
        ids, audio, text = t.column("id"), t.column("audio"), t.column("text")
        zs = "test" if os.path.basename(readers[fi][0]).startswith("test") else "train"
        for k, (split, spk, rank) in rows.items():
            if rank >= 3 * (n_utt[split] + N_PROMPT):      # enough spare candidates, skip decoding
                continue
            x, sr = sf.read(io.BytesIO(audio[k].as_py()["bytes"]), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                x = resample(x, sr, SR)
            b = speech_bounds(x)
            if crop_start(ids[k].as_py(), b, a.seed) is None:
                continue
            cand.setdefault((split, spk), []).append((rank, ids[k].as_py(), zs, text[k].as_py(), x, b))

    rows, short = [], []
    for split, spks in groups.items():
        for spk in spks:
            c = sorted(cand.get((split, spk), []), key=lambda z: z[0])
            need = n_utt[split] + N_PROMPT
            if len(c) < need:
                short.append((split, spk, len(c)))
            for i, (_, uid, zs, text, x, b) in enumerate(c[:need]):
                role = "prompt" if i < N_PROMPT else "sample"
                rel = os.path.join("real", split, uid + ".wav")
                save_wav(os.path.join(a.data_dir, rel), x)
                rows.append({"utt_id": uid, "path": rel.replace("\\", "/"), "split": split, "speaker": spk,
                             "role": role, "b_start": b[0], "b_end": b[1], "zeroth_split": zs, "text": text})

    # leakage assertions
    spk_sets = {s: {r["speaker"] for r in rows if r["split"] == s} for s in groups}
    assert not (spk_sets["train"] & spk_sets["dev"]) and not (spk_sets["train"] & spk_sets["eval"]) \
        and not (spk_sets["dev"] & spk_sets["eval"]), "speaker overlap between splits"
    assert len({r["utt_id"] for r in rows}) == len(rows), "duplicate utterance"

    write_csv(os.path.join(a.data_dir, "manifest.csv"), rows, FIELDS)
    for s in ["train", "dev", "eval"]:
        n_s = sum(r["split"] == s and r["role"] == "sample" for r in rows)
        n_p = sum(r["split"] == s and r["role"] == "prompt" for r in rows)
        print(f"{s:5s} speakers {len(spk_sets[s]):3d}  samples {n_s:5d}  prompts {n_p:4d}")
    if short:
        print(f"[warn] {len(short)} speakers have fewer eligible utterances than requested: {short[:8]}")
    print(f"crop length {CROP} samples; manifest -> {a.data_dir}/manifest.csv ({len(rows)} files)")


if __name__ == "__main__":
    main()
