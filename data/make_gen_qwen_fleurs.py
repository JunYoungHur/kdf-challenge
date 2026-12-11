"""Qwen3-TTS fakes in the FLEURS recording condition (exploratory, dev).

For FLEURS utterance i the model reads the SAME sentence; the cloning reference is another FLEURS
utterance of a different sentence (seeded pick, shared by a batch; FLEURS has no speaker ids).  This gives real and
generated speech that share the second corpus, so corpus and label are no longer confounded.
Output: <data_dir>/gen_fleurs/qwen3_tts/<split>/fl<id>.wav

--throttle t sleeps t x (time of the batch) after every batch: 1.0 = about half GPU load.

  envs/qwen/Scripts/python.exe data/make_gen_qwen_fleurs.py --data_dir kdf_data --limit 8
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shims"))
sys.path.insert(0, ROOT)
from common import SR, load_wav, resample, save_wav  # noqa: E402

NAME, REPO = "qwen3_tts", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_new_tokens", type=int, default=480, help="12 Hz codec, 480 = 40 s")
    ap.add_argument("--max_sec", type=float, default=35.0)
    ap.add_argument("--max_ref_sec", type=float, default=15.0)
    ap.add_argument("--throttle", type=float, default=1.0)
    a = ap.parse_args()
    raw = os.path.join(a.data_dir, "fleurs_raw")
    meta = [l.rstrip("\n").split("\t") for l in open(os.path.join(raw, "dl", f"{a.split}.tsv"), encoding="utf-8")]
    meta = [m for m in meta if os.path.exists(os.path.join(raw, a.split, m[1]))]
    rng = np.random.default_rng(a.seed)
    refs = {}
    for m in meta:   # reference picked over the full list so --limit does not change the pairing
        cand = [k for k in meta if k[0] != m[0] and len(k[2]) <= 120]
        refs[m[1]] = cand[rng.integers(len(cand))]
    if a.limit:
        meta = meta[: a.limit]
    out_dir = os.path.join(a.data_dir, "gen_fleurs", NAME, "dev" if a.split == "dev" else "eval")
    todo = [m for m in meta if not os.path.exists(os.path.join(out_dir, "fl" + m[1]))]
    from qwen_tts import Qwen3TTSModel
    model = Qwen3TTSModel.from_pretrained(REPO, device_map="cuda:0", dtype=torch.bfloat16)
    failed, n_new, durs = [], 0, []
    for i in tqdm(range(0, len(todo), a.batch), desc=f"{NAME}/fleurs_{a.split}"):
        chunk, t0 = todo[i: i + a.batch], time.time()
        try:
            torch.manual_seed(a.seed + i)
            # one reference per batch (the pick of its first utterance, never one of the batch's own sentences)
            ref = next(k for k in [refs[m[1]] for m in chunk] + list(refs.values()) if k[0] not in {m[0] for m in chunk})
            r = load_wav(os.path.join(raw, a.split, ref[1]))
            ok = len(r) <= a.max_ref_sec * SR   # a cut reference no longer matches its transcript
            r = r[: int(a.max_ref_sec * SR)]
            p = model.create_voice_clone_prompt(ref_audio=(0.9 * r / (np.abs(r).max() + 1e-9), SR),
                                                ref_text=ref[2] if ok else None, x_vector_only_mode=not ok)
            wavs, sr = model.generate_voice_clone(text=[m[2] for m in chunk], language=["Korean"] * len(chunk),
                                                  voice_clone_prompt=p, max_new_tokens=a.max_new_tokens)
        except Exception as e:  # noqa: BLE001
            failed += [(m[1], repr(e)[:120]) for m in chunk]
            continue
        for m, w in zip(chunk, wavs):
            y = resample(np.asarray(w, np.float32), sr, SR)
            if len(y) / SR > a.max_sec:
                failed.append((m[1], f"runaway {len(y) / SR:.0f} s"))
                continue
            save_wav(os.path.join(out_dir, "fl" + m[1]), 0.9 * y / (np.abs(y).max() + 1e-9))
            durs.append(len(y) / SR)
            n_new += 1
        time.sleep(a.throttle * (time.time() - t0))
    print(f"{NAME}/fleurs: {n_new} new, {len(failed)} failed {failed[:3]}; mean duration {np.mean(durs) if durs else 0:.2f} s, "
          f"shorter than 4.2 s: {sum(d < 4.2 for d in durs)}")


if __name__ == "__main__":
    main()
