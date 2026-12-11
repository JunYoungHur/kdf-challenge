"""Generated (spoof) speech from voice-conversion systems in the coqui-tts registry.

Run with the coqui environment:  envs/coqui/Scripts/python.exe data/make_gen.py ...

For every real sample u (speaker s) two files are made per system:

  gen     the utterance of ANOTHER speaker of the same split, converted to the voice of s.
          Speaker identity is forged -> label "generated".
          -> <data_dir>/gen/<system>/<split>/<u>.wav
          The source utterances are a rotation of the same sample set, so the sentences
          spoken in the generated class are exactly the sentences of the human class.

  self    u itself converted to the voice of its OWN speaker s (reference = prompt pool).
          Nothing is forged; the speech only passed through the system's decoder.
          This is the decoder-matched control cell M_g -> label "human".
          -> <data_dir>/render/m_<system>/human/<split>/<u>.wav

The reference audio is the speaker's prompt pool (never used as a real sample).

  data/make_gen.py --data_dir kdf_data --systems knnvc freevc24 openvoice_v2 --splits dev --limit 20
"""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "shims"))   # numba stand-in, see shims/numba/__init__.py
from common import SR, load_wav, read_csv, save_wav  # noqa: E402

MODELS = {"knnvc": "voice_conversion_models/multilingual/multi-dataset/knnvc",
          "freevc24": "voice_conversion_models/multilingual/vctk/freevc24",
          "openvoice_v2": "voice_conversion_models/multilingual/multi-dataset/openvoice_v2"}


TTS_MODELS = {"xtts_v2": "tts_models/multilingual/multi-dataset/xtts_v2"}   # CPML: non-commercial use only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--systems", nargs="+", choices=[*MODELS, *TTS_MODELS], required=True)
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--modes", nargs="+", choices=["gen", "self"], default=["gen", "self"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    D = a.data_dir
    man = read_csv(os.path.join(D, "manifest.csv"))
    from TTS.api import TTS

    # one reference file per speaker = its prompt utterances concatenated
    ref = {}
    for r in man:
        if r["role"] == "prompt" and r["split"] in a.splits:
            ref.setdefault((r["split"], r["speaker"]), []).append(r)
    for (split, spk), rs in ref.items():
        p = os.path.join(D, "prompt_cat", split, f"{spk}.wav")
        if not os.path.exists(p):
            gap = np.zeros(int(0.3 * SR), np.float32)
            cat = np.concatenate(sum([[load_wav(os.path.join(D, r["path"])), gap] for r in rs], []))
            save_wav(p, 0.9 * cat / (np.abs(cat).max() + 1e-9))   # quiet references make kNN-VC's VAD return nothing
        ref[(split, spk)] = p

    for split in a.splits:
        samples = [r for r in man if r["role"] == "sample" and r["split"] == split]
        if a.limit:
            samples = samples[: a.limit]
        spk_order = sorted({r["speaker"] for r in samples})
        by_spk = {s: [r for r in samples if r["speaker"] == s] for s in spk_order}
        jobs, failed = [], []
        for r in samples:
            if "gen" in a.modes and len(spk_order) > 1:
                # source: same position in the list of the next speaker (deterministic rotation)
                nxt = by_spk[spk_order[(spk_order.index(r["speaker"]) + 1) % len(spk_order)]]
                src = nxt[by_spk[r["speaker"]].index(r) % len(nxt)]
                assert src["speaker"] != r["speaker"]
                jobs.append(("gen", r, src))
            if "self" in a.modes:
                jobs.append(("self", r, r))
        for system in a.systems:
            if system in TTS_MODELS:
                # text-to-speech with zero-shot cloning: speaker s reads the SAME sentence as the real sample
                tts = TTS(TTS_MODELS[system]).to(a.device)
                done = 0
                for r in tqdm(samples, desc=f"{system}/{split}"):
                    out = os.path.join(D, "gen", system, split, r["utt_id"] + ".wav")
                    if os.path.exists(out):
                        continue
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    tmp = out + ".tmp.wav"
                    try:
                        tts.tts_to_file(text=r["text"], speaker_wav=ref[(split, r["speaker"])], language="ko",
                                        file_path=tmp)
                    except Exception as e:
                        failed.append((system, "tts", r["utt_id"], type(e).__name__, str(e)[:80]))
                        continue
                    save_wav(out, load_wav(tmp))
                    os.remove(tmp)
                    done += 1
                print(f"{system}/{split}: {done} new files, {len(failed)} failures so far {failed[:3]}")
                del tts
                torch.cuda.empty_cache()
                continue
            tts = TTS(MODELS[system]).to(a.device)
            done = 0
            for mode, r, src in tqdm(jobs, desc=f"{system}/{split}"):
                out = (os.path.join(D, "gen", system, split, r["utt_id"] + ".wav") if mode == "gen" else
                       os.path.join(D, "render", f"m_{system}", "human", split, r["utt_id"] + ".wav"))
                if os.path.exists(out):
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                tmp = out + ".tmp.wav"
                try:
                    tts.voice_conversion_to_file(source_wav=os.path.join(D, src["path"]),
                                                 target_wav=ref[(split, r["speaker"])], file_path=tmp)
                except Exception as e:   # a failed utterance is dropped from ALL cells by build_protocol
                    failed.append((system, mode, r["utt_id"], type(e).__name__))
                    continue
                save_wav(out, load_wav(tmp))       # everything stored as 16 kHz PCM16 by the common resampler
                os.remove(tmp)
                done += 1
            print(f"{system}/{split}: {done} new files, {len(failed)} failures so far {failed[:5]}")
            del tts
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
