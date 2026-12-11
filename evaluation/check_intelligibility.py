"""Generation check: does the generated speech say the intended sentence?

Character error rate (CER) of an ASR model (openai/whisper-large-v3-turbo) against the sentence
the generator was given, with the human recording of the same sentence as the reference level.
Only text-driven systems are checked (voice conversion carries another utterance's content).
Spaces and punctuation are removed before scoring.  CER = edit distance / reference length.

  python evaluation/check_intelligibility.py --data_dir kdf_data --split dev --systems xtts_v2 mms_tts_kor
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_wav, read_csv  # noqa: E402

ASR = "openai/whisper-large-v3-turbo"


def norm(t):
    return re.sub(r"[^0-9a-z가-힣]", "", t.lower())


def edit(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--systems", nargs="+", default=["xtts_v2", "mms_tts_kor"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gen_new", action="store_true", help="evaluation-only generators: files from gen_new/<system>/<zeroth|fleurs>/; "
                    "sentences without a generated file of the first system are skipped for every row, human included")
    ap.add_argument("--fleurs", action="store_true", help="second corpus: text from fleurs_raw/dl/<split>.tsv, "
                    "generated files from gen_fleurs/ (voice conversion keeps the sentence there, so it is checked too)")
    a = ap.parse_args()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(ASR)
    model = WhisperForConditionalGeneration.from_pretrained(ASR, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    if a.fleurs:
        fs = "dev" if a.split == "dev" else "test"
        raw = os.path.join(a.data_dir, "fleurs_raw")
        man = [{"utt_id": "fl" + m[1][:-4], "text": m[2], "path": f"fleurs_raw/{fs}/{m[1]}"} for m in
               (l.rstrip("\n").split("\t") for l in open(os.path.join(raw, "dl", f"{fs}.tsv"), encoding="utf-8"))
               if os.path.exists(os.path.join(raw, fs, m[1]))]
    else:
        man = [r for r in read_csv(os.path.join(a.data_dir, "manifest.csv")) if r["role"] == "sample" and r["split"] == a.split]
    gen_dir = (lambda name: os.path.join(a.data_dir, "gen_new", name, "fleurs" if a.fleurs else "zeroth")) if a.gen_new else \
              (lambda name: os.path.join(a.data_dir, "gen_fleurs" if a.fleurs else "gen", name, a.split))
    if a.gen_new:
        man = [r for r in man if os.path.exists(os.path.join(gen_dir(a.systems[0]), r["utt_id"] + ".wav"))]
    if a.limit:
        man = man[: a.limit]
    res = {}
    for name in ["human", *a.systems]:
        cers, per, miss = [], [], 0
        for r in tqdm(man, desc=name):
            p = os.path.join(a.data_dir, r["path"]) if name == "human" else os.path.join(gen_dir(name), r["utt_id"] + ".wav")
            if not os.path.exists(p):
                miss += 1
                continue
            f = proc(load_wav(p), sampling_rate=16000, return_tensors="pt").input_features.to(dev, model.dtype)
            with torch.inference_mode():
                ids = model.generate(f, language="ko", task="transcribe", max_new_tokens=200)
            hyp, ref = norm(proc.batch_decode(ids, skip_special_tokens=True)[0]), norm(r["text"])
            c = edit(ref, hyp) / max(len(ref), 1)
            cers.append(c)
            per.append({"utt_id": r["utt_id"], "cer": round(c, 4), "ref_len": len(ref), "hyp_len": len(hyp)})
        res[name] = {"n": len(cers), "missing": miss, "cer_mean": float(np.mean(cers)), "cer_median": float(np.median(cers)),
                     "share_cer_over_0.3": float(np.mean(np.array(cers) > 0.3)),
                     "share_hyp_shorter_than_70pct": float(np.mean([q["hyp_len"] < 0.7 * q["ref_len"] for q in per])), "per_utt": per}
        print(f"{name:14s} n={len(cers)} CER mean {100 * res[name]['cer_mean']:.1f}% median {100 * res[name]['cer_median']:.1f}% "
              f"| CER>30%: {100 * res[name]['share_cer_over_0.3']:.1f}% | transcript <70% of text length: {100 * res[name]['share_hyp_shorter_than_70pct']:.1f}%")
    if a.out:
        json.dump({"asr": ASR, "split": a.split, "systems": res}, open(a.out, "w", encoding="utf-8"), indent=1)
        print("->", a.out)


if __name__ == "__main__":
    main()
