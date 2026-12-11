"""Frozen SSL features for every file in protocol.csv.

Backbone: facebook/wav2vec2-xls-r-300m (multilingual, no fine-tuning).  One vector per file:
time-average of each hidden layer, then the average over all layers (fixed before any result
was seen; no layer selection on dev).  Cached in <data_dir>/feats/<tag>_<split>.npz.

  python models/features.py --data_dir kdf_data --splits train dev
  python models/features.py --data_dir kdf_data --protocol protocol_reverb.csv --suffix _reverb --splits eval --throttle 1.5

--throttle t sleeps t x (time of the batch) after every batch: 1.0 = about half GPU load.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CROP, load_wav, read_csv  # noqa: E402

MODEL = "facebook/wav2vec2-xls-r-300m"
TAG = "xlsr300m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--protocol", default="protocol.csv", help="protocol file inside data_dir")
    ap.add_argument("--suffix", default="", help="appended to the feature tag, e.g. _fleurs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--throttle", type=float, default=0.0)
    a = ap.parse_args()
    from transformers import Wav2Vec2Model
    model = Wav2Vec2Model.from_pretrained(MODEL).to(a.device).eval()
    P = read_csv(os.path.join(a.data_dir, a.protocol))
    for split in a.splits:
        out = os.path.join(a.data_dir, "feats", f"{TAG}{a.suffix}_{split}.npz")
        old = dict(zip(*[np.load(out, allow_pickle=True)[k] for k in ("utt_id", "X")])) if os.path.exists(out) else {}
        rows = [r for r in P if r["split"] == split]
        if a.limit:
            rows = rows[: a.limit]
        todo = [r for r in rows if r["utt_id"] not in old]
        with torch.inference_mode():
            for i in tqdm(range(0, len(todo), a.batch), desc=f"feats/{split}", mininterval=15):
                t0 = time.time()
                chunk = todo[i: i + a.batch]
                x = np.stack([load_wav(os.path.join(a.data_dir, r["path"]))[:CROP] for r in chunk])
                x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-7)   # wav2vec2 input norm
                with torch.autocast("cuda", enabled=a.device.startswith("cuda")):
                    hs = model(torch.from_numpy(x).to(a.device), output_hidden_states=True).hidden_states
                v = torch.stack([h.float().mean(1) for h in hs]).mean(0).cpu().numpy()
                for r, e in zip(chunk, v):
                    old[r["utt_id"]] = e.astype(np.float32)
                if a.throttle > 0:
                    time.sleep(a.throttle * (time.time() - t0))
        ids = [r["utt_id"] for r in rows]
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, utt_id=np.array(ids), X=np.stack([old[u] for u in ids]))
        print(f"{split}: {len(ids)} vectors ({len(todo)} new) -> {out}")


if __name__ == "__main__":
    main()
