"""Generated speech from MMS-TTS Korean (facebook/mms-tts-kor, VITS, single speaker, CC-BY-NC 4.0).

Plain text-to-speech of the SAME sentence as the human utterance (no voice cloning).  Used as a
generator that is never in training.  Output: <data_dir>/gen/mms_tts_kor/<split>/<utt_id>.wav

  envs/coqui/Scripts/python.exe data/make_gen_mms.py --data_dir kdf_data --splits dev --limit 20
"""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import SR, read_csv, resample, save_wav  # noqa: E402

NAME, REPO = "mms_tts_kor", "facebook/mms-tts-kor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    import uroman as ur
    from transformers import VitsModel, VitsTokenizer
    tok = VitsTokenizer.from_pretrained(REPO)
    model = VitsModel.from_pretrained(REPO).to(a.device).eval()
    rom = ur.Uroman()
    man = [r for r in read_csv(os.path.join(a.data_dir, "manifest.csv")) if r["role"] == "sample" and r["split"] in a.splits]
    if a.limit:
        man = man[: a.limit]
    failed, durs = [], []
    for i, r in enumerate(tqdm(man, desc=NAME)):
        out = os.path.join(a.data_dir, "gen", NAME, r["split"], r["utt_id"] + ".wav")
        if os.path.exists(out):
            continue
        try:
            text = rom.romanize_string(r["text"], lcode="kor")
            torch.manual_seed(a.seed + i)
            with torch.inference_mode():
                y = model(**tok(text, return_tensors="pt").to(a.device)).waveform.squeeze().cpu().numpy()
            y = resample(y, model.config.sampling_rate, SR)
            save_wav(out, 0.9 * y / (np.abs(y).max() + 1e-9))
            durs.append(len(y) / SR)
            if i < 2:
                print(f"\n  text: {r['text']}\n  uroman: {text}")
        except Exception as e:  # noqa: BLE001
            failed.append((r["utt_id"], repr(e)[:80]))
    print(f"{NAME}: {len(durs)} new, {len(failed)} failed {failed[:3]}; mean duration {np.mean(durs) if durs else 0:.2f} s, "
          f"shorter than 4.2 s: {sum(d < 4.2 for d in durs)}")


if __name__ == "__main__":
    main()
