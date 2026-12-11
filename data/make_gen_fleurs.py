"""Generated speech in the FLEURS recording condition for the coqui-environment systems
(exploratory, pairs with make_gen_qwen_fleurs.py).

For FLEURS utterance i (sentence s_i) and its seeded partner j (an utterance of a DIFFERENT
sentence, the same pairing as make_gen_qwen_fleurs.py):

  xtts_v2       reads the text of i in the voice of j           (text-to-speech, cloning)
  mms_tts_kor   reads the text of i in its single built-in voice (text-to-speech, no cloning)
  knnvc, openvoice_v2   utterance i converted to the voice of j  (voice conversion)

So every generated file carries the sentence of its real counterpart i.  FLEURS has no speaker
ids: j is a different sentence but could by chance be the same speaker as i, in which case the
conversion forges nothing.  The reference is one utterance (cut to --max_ref_sec), far less
than the prompt pool used for Zeroth, so voice-conversion quality is expected to be lower.

Output: <data_dir>/gen_fleurs/<system>/<split>/fl<id>.wav
--throttle t sleeps t x (time of the item) after every item: 1.0 = about half GPU load.

  envs/coqui/Scripts/python.exe data/make_gen_fleurs.py --data_dir kdf_data --systems knnvc --limit 8
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "shims"))
from common import SR, load_wav, resample, save_wav  # noqa: E402

VC = {"knnvc": "voice_conversion_models/multilingual/multi-dataset/knnvc",
      "openvoice_v2": "voice_conversion_models/multilingual/multi-dataset/openvoice_v2"}
XTTS = "tts_models/multilingual/multi-dataset/xtts_v2"   # CPML: non-commercial use only
MMS = "facebook/mms-tts-kor"                             # CC-BY-NC 4.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--systems", nargs="+", choices=[*VC, "xtts_v2", "mms_tts_kor"], required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_ref_sec", type=float, default=15.0)
    ap.add_argument("--throttle", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    D = a.data_dir
    raw = os.path.join(D, "fleurs_raw")
    meta = [l.rstrip("\n").split("\t") for l in open(os.path.join(raw, "dl", f"{a.split}.tsv"), encoding="utf-8")]
    meta = [m for m in meta if os.path.exists(os.path.join(raw, a.split, m[1]))]
    rng = np.random.default_rng(a.seed)
    refs = {}
    for m in meta:   # identical to make_gen_qwen_fleurs.py; picked over the full list so --limit keeps the pairing
        cand = [k for k in meta if k[0] != m[0] and len(k[2]) <= 120]
        refs[m[1]] = cand[rng.integers(len(cand))]
    if a.limit:
        meta = meta[: a.limit]
    our = "dev" if a.split == "dev" else "eval"

    def ref_path(k):   # peak-normalised reference (quiet references make kNN-VC's VAD return nothing)
        p = os.path.join(D, "fleurs_ref", our, k[1])
        if not os.path.exists(p):
            r = load_wav(os.path.join(raw, a.split, k[1]))[: int(a.max_ref_sec * SR)]
            save_wav(p, 0.9 * r / (np.abs(r).max() + 1e-9))
        return p

    for system in a.systems:
        out_dir = os.path.join(D, "gen_fleurs", system, our)
        os.makedirs(out_dir, exist_ok=True)
        todo = [m for m in meta if not os.path.exists(os.path.join(out_dir, "fl" + m[1]))]
        failed, durs = [], []
        if system == "mms_tts_kor":
            import uroman as ur
            from transformers import VitsModel, VitsTokenizer
            tok, model, rom = VitsTokenizer.from_pretrained(MMS), VitsModel.from_pretrained(MMS).to(a.device).eval(), ur.Uroman()
        else:
            from TTS.api import TTS
            model = TTS(XTTS if system == "xtts_v2" else VC[system]).to(a.device)
        for i, m in enumerate(tqdm(todo, desc=f"{system}/fleurs_{a.split}")):
            t0, out = time.time(), os.path.join(out_dir, "fl" + m[1])
            tmp = out + ".tmp.wav"
            try:
                torch.manual_seed(a.seed + i)
                if system == "mms_tts_kor":
                    with torch.inference_mode():
                        y = model(**tok(rom.romanize_string(m[2], lcode="kor"), return_tensors="pt").to(a.device)
                                  ).waveform.squeeze().cpu().numpy()
                    y = resample(y, model.config.sampling_rate, SR)
                else:
                    if system == "xtts_v2":
                        model.tts_to_file(text=m[2], speaker_wav=ref_path(refs[m[1]]), language="ko", file_path=tmp)
                    else:
                        model.voice_conversion_to_file(source_wav=os.path.join(raw, a.split, m[1]),
                                                       target_wav=ref_path(refs[m[1]]), file_path=tmp)
                    y = load_wav(tmp)
                    os.remove(tmp)
                save_wav(out, 0.9 * y / (np.abs(y).max() + 1e-9))
                durs.append(len(y) / SR)
            except Exception as e:  # noqa: BLE001
                failed.append((m[1], type(e).__name__, str(e)[:80]))
            time.sleep(a.throttle * (time.time() - t0))
        print(f"{system}/fleurs: {len(durs)} new, {len(failed)} failed {failed[:3]}; "
              f"mean duration {np.mean(durs) if durs else 0:.2f} s, shorter than 4.2 s: {sum(d < 4.2 for d in durs)}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
