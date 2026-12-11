"""Reference system Z1: AASIST trained on ASVspoof 2019 LA (English), applied zero-shot.

Uses the clovaai/aasist clone and weights under <KDF_V1_ROOT>/third_party/aasist.
Output columns, both higher = more likely generated:
  score   -(bona fide logit), the score of the dev pilot; thresholds come from our dev set
  margin  spoof logit - bona fide logit; margin >= 0 is the model's own decision ("as shipped")

  python baseline/aasist_zero_shot.py --data_dir kdf_data --splits dev --out results/scores_aasist_dev.csv
  python baseline/aasist_zero_shot.py --data_dir kdf_data --protocols protocol.csv protocol_fleurs.csv \
      protocol_fleurs_fake.csv --splits dev eval --out results/scores_aasist_all.csv --throttle 1.5

--throttle t sleeps t x (time of the batch) after every batch: 1.0 = about half GPU load.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CROP, V1_ROOT, load_wav, read_csv, write_csv  # noqa: E402

AASIST_DIR = os.path.join(V1_ROOT, "third_party", "aasist")


def load_model(device, name="AASIST"):
    sys.path.insert(0, AASIST_DIR)
    from models.AASIST import Model
    conf = json.load(open(os.path.join(AASIST_DIR, "config", f"{name}.conf")))
    m = Model(conf["model_config"]).to(device)
    m.load_state_dict(torch.load(os.path.join(AASIST_DIR, "models", "weights", f"{name}.pth"), map_location=device))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--out", default="results/scores_aasist_dev.csv")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--protocols", nargs="+", default=["protocol.csv"])
    ap.add_argument("--throttle", type=float, default=0.0)
    a = ap.parse_args()
    m = load_model(a.device)
    rows = []
    for p in a.protocols:
        part = [r for r in read_csv(os.path.join(a.data_dir, p)) if r["split"] in a.splits]
        rows += part[: a.limit] if a.limit else part      # --limit applies to every protocol file
    assert len({r["utt_id"] for r in rows}) == len(rows), "duplicate utt_id across protocol files"
    out = []
    with torch.inference_mode():
        for i in tqdm(range(0, len(rows), a.batch), desc="aasist", mininterval=10):
            t0 = time.time()
            chunk = rows[i: i + a.batch]
            x = np.stack([load_wav(os.path.join(a.data_dir, r["path"]))[:CROP] for r in chunk])
            _, logits = m(torch.from_numpy(x).to(a.device))
            for r, lg in zip(chunk, logits.cpu().numpy()):
                out.append({"utt_id": r["utt_id"], "score": f"{-float(lg[1]):.6f}",       # index 1 = bona fide
                            "margin": f"{float(lg[0]) - float(lg[1]):.6f}"})
            if a.throttle > 0:
                time.sleep(a.throttle * (time.time() - t0))
    write_csv(a.out, out, ["utt_id", "score", "margin"])
    print(f"{len(out)} scores -> {a.out}")


if __name__ == "__main__":
    main()
