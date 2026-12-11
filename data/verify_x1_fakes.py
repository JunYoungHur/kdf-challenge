"""Verification of the X1-condition fakes before they are scored (docs/EVAL_PLAN_X1FAKE.md, section 4).

(a) numbers: for every generator, how many of the planned files exist, their length, and the character error rate
    of a speech recogniser (openai/whisper-large-v3-turbo, as in evaluation/check_intelligibility.py) against the
    sentence the file was made to carry.  The real X1 recordings of the same samples are the reference row.
    A generated file has no original waveform to be compared with, so intelligibility is the quality number.
(b) listening: --listen N copies N generated files per generator (spread over the rooms) and their real
    counterparts to <data_dir>/listen_x1fake/ and prints the paths.  The copies stay local (OpenSLR 97: CC BY-NC-ND).

Nothing here looks at a detector score.

  python data/verify_x1_fakes.py --data_dir kdf_data --smoke          # the files that exist, -> results/x1fake_verify_smoke.json
  python data/verify_x1_fakes.py --data_dir kdf_data --listen 5
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import CROP, SR, load_wav, read_csv, speech_bounds, usable_span  # noqa: E402
from evaluation.check_intelligibility import ASR, edit, norm  # noqa: E402

SYSTEMS = ["knnvc", "openvoice_v2", "xtts_v2", "mms_tts_kor", "qwen3_tts"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--smoke", action="store_true", help="code check on whatever files exist; not a result")
    ap.add_argument("--listen", type=int, default=0)
    ap.add_argument("--throttle", type=float, default=0.0, help="sleep throttle x (time of the file) after every file")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    S = [r for r in read_csv(os.path.join(D, "x1_manifest.csv")) if r["role"] == "sample"]
    path = {"human_x1": lambda r: os.path.join(D, r["path"]),
            **{s: (lambda r, s=s: os.path.join(D, "gen_x1", s, "eval", r["uid"] + ".wav")) for s in SYSTEMS}}
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(ASR)
    model = WhisperForConditionalGeneration.from_pretrained(ASR, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    out = {}
    for name, pf in path.items():
        have = [r for r in S if os.path.exists(pf(r))]
        if a.smoke and name == "human_x1":
            have = have[:: max(1, len(have) // 8)][:8]
        cer, sec, short, by_room = [], [], 0, {}
        for r in tqdm(have, desc=name, mininterval=10):
            t0 = time.time()
            x = load_wav(pf(r))
            s, e = usable_span(speech_bounds(x))
            short += int(e - s < CROP)                        # would be dropped by the fixed-length crop
            sec.append(len(x) / SR)
            f = proc(x, sampling_rate=SR, return_tensors="pt").input_features.to(dev, model.dtype)
            with torch.inference_mode():
                ids = model.generate(f, language="ko", task="transcribe", max_new_tokens=200)
            ref = norm(r["text"])
            c = edit(ref, norm(proc.batch_decode(ids, skip_special_tokens=True)[0])) / max(len(ref), 1)
            cer.append(c)
            by_room.setdefault(r["cond"], []).append(c)
            if a.throttle > 0:
                time.sleep(a.throttle * (time.time() - t0))
        c = np.array(cer) if cer else np.zeros(1)
        out[name] = {"planned": len(S), "files": len(have), "shorter_than_crop": short,
                     "seconds_mean": float(np.mean(sec)) if sec else 0.0, "seconds_min": float(np.min(sec)) if sec else 0.0,
                     "cer_mean": float(c.mean()), "cer_median": float(np.median(c)), "share_cer_above_0.5": float((c > 0.5).mean()),
                     "cer_mean_by_room": {k: float(np.mean(v)) for k, v in sorted(by_room.items())}}
        o = out[name]
        print(f"{name:14s} files {o['files']:4d}/{o['planned']}  shorter than the crop {short:3d}  mean {o['seconds_mean']:5.2f} s  "
              f"CER mean {100 * o['cer_mean']:5.1f}%  median {100 * o['cer_median']:5.1f}%  above 50%: {100 * o['share_cer_above_0.5']:4.1f}%  "
              f"by room {({k: round(100 * v, 1) for k, v in o['cer_mean_by_room'].items()})}", flush=True)
    tag = "smoke" if a.smoke else "eval"
    op = os.path.join(ROOT, "results", f"x1fake_verify_{tag}.json")
    json.dump({"asr": ASR, "note": "CER of the full generated file against the sentence it was made to carry; human_x1 = the real recordings",
               "systems": out}, open(op, "w", encoding="utf-8"), indent=1)
    print("->", op)
    if a.listen:
        L = os.path.join(D, "listen_x1fake")
        os.makedirs(L, exist_ok=True)
        rooms = sorted({r["cond"] for r in S})
        pick = [[r for r in S if r["cond"] == rooms[i % len(rooms)]][7 * i] for i in range(a.listen)]   # spread over rooms and sentences
        print("listen (local only):")
        for r in pick:
            for name, pf in path.items():
                if os.path.exists(pf(r)):
                    dst = os.path.join(L, f"{r['cond']}_t{r['take']}_{r['sent']}__{name}.wav")
                    shutil.copyfile(pf(r), dst)
                    print("  ", os.path.relpath(dst, ROOT))


if __name__ == "__main__":
    main()
