"""Generated speech in the X1 recording condition (OpenSLR 97 public sample) with the five training
generators (docs/EVAL_PLAN_X1FAKE.md).  Same recipes as the FLEURS-condition fakes
(make_gen_fleurs.py, make_gen_qwen_fleurs.py); the sample set and the references come from
x1_manifest.csv (data/x1_select.py).

For X1 utterance i (sentence s_i, room r, take t = second digit of the file name):

  xtts_v2, qwen3_tts     read the text of i in the voice cloned from the reference of (r, t):
                         the recording of another sentence in the same room and take
  mms_tts_kor            reads the text of i in its single built-in voice (no cloning)
  knnvc, openvoice_v2    utterance i converted to the voice of a Zeroth eval speaker (prompt pool).
                         X1 holds one speaker, so the other voice comes from outside the corpus.

Every generated file carries the sentence of its real counterpart i.
Output: <data_dir>/gen_x1/<system>/eval/<uid>.wav (peak-normalised; kept local, OpenSLR 97 is CC BY-NC-ND)
--throttle t sleeps t x (time of the item or batch) after every item or batch: 1.0 = about half GPU load.

  envs/coqui/Scripts/python.exe data/make_gen_x1.py --data_dir kdf_data --systems knnvc openvoice_v2 xtts_v2 mms_tts_kor --limit 8
  envs/qwen/Scripts/python.exe  data/make_gen_x1.py --data_dir kdf_data --systems qwen3_tts --limit 8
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
from common import SR, load_wav, read_csv, resample, save_wav  # noqa: E402

VC = {"knnvc": "voice_conversion_models/multilingual/multi-dataset/knnvc",
      "openvoice_v2": "voice_conversion_models/multilingual/multi-dataset/openvoice_v2"}
XTTS = "tts_models/multilingual/multi-dataset/xtts_v2"   # CPML: non-commercial use only
MMS = "facebook/mms-tts-kor"                             # CC-BY-NC 4.0
QWEN = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"                   # Apache-2.0
SYSTEMS = [*VC, "xtts_v2", "mms_tts_kor", "qwen3_tts"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, required=True)
    ap.add_argument("--limit", type=int, default=0, help="code check: this many samples, spread over the conditions")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=8, help="qwen3_tts: utterances per call (one condition per batch)")
    ap.add_argument("--max_new_tokens", type=int, default=360, help="qwen3_tts: 12 Hz codec, 360 = 30 s")
    ap.add_argument("--max_sec", type=float, default=25.0, help="qwen3_tts: longer outputs are runaways and count as failed")
    ap.add_argument("--retries", type=int, default=2, help="qwen3_tts: further passes over the items that failed, with another seed")
    ap.add_argument("--throttle", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    man = read_csv(os.path.join(D, "x1_manifest.csv"))
    samples = [r for r in man if r["role"] == "sample"]
    pos = {r["uid"]: i for i, r in enumerate(samples)}               # seed offset of an item does not depend on --limit
    prompt_text = {}
    for r in man:
        if r["role"] == "prompt":
            prompt_text.setdefault(r["ref"], []).append(r["text"])
    if a.limit:
        samples = samples[:: max(1, len(samples) // a.limit)][: a.limit]

    for system in a.systems:
        out_dir = os.path.join(D, "gen_x1", system, "eval")
        os.makedirs(out_dir, exist_ok=True)
        out_of = lambda r: os.path.join(out_dir, r["uid"] + ".wav")
        todo = [r for r in samples if not os.path.exists(out_of(r))]
        failed, durs, t_sys = [], [], time.time()

        def keep(r, y):
            save_wav(out_of(r), 0.9 * y / (np.abs(y).max() + 1e-9))
            durs.append(len(y) / SR)

        if system == "qwen3_tts":
            from huggingface_hub import snapshot_download
            from qwen_tts import Qwen3TTSModel
            local = snapshot_download(QWEN, local_files_only=True)        # the cached copy: no request to the hub
            model = Qwen3TTSModel.from_pretrained(local, device_map="cuda:0", dtype=torch.bfloat16)
            for attempt in range(1 + a.retries):                          # later passes: only the items that failed, another seed
                todo = [r for r in samples if not os.path.exists(out_of(r))]
                if not todo:
                    break
                failed, by_ref = [], {}
                for r in todo:
                    by_ref.setdefault(r["ref"], []).append(r)
                bar = tqdm(total=len(todo), desc=f"{system}/x1 pass {attempt + 1}", mininterval=10)
                for ref, rs in by_ref.items():
                    try:
                        prompt = model.create_voice_clone_prompt(ref_audio=(load_wav(os.path.join(D, ref)), SR),
                                                                 ref_text=" ".join(prompt_text[ref]), x_vector_only_mode=False)
                    except Exception as e:  # noqa: BLE001
                        failed += [(r["uid"], "prompt " + repr(e)[:80]) for r in rs]
                        bar.update(len(rs))
                        continue
                    for i in range(0, len(rs), a.batch):
                        chunk, t0 = rs[i: i + a.batch], time.time()
                        try:
                            torch.manual_seed(a.seed + pos[chunk[0]["uid"]] + 100000 * attempt)
                            wavs, sr = model.generate_voice_clone(text=[r["text"] for r in chunk], language=["Korean"] * len(chunk),
                                                                  voice_clone_prompt=prompt, max_new_tokens=a.max_new_tokens)
                        except Exception as e:  # noqa: BLE001
                            failed += [(r["uid"], repr(e)[:80]) for r in chunk]
                            bar.update(len(chunk))
                            continue
                        for r, w in zip(chunk, wavs):
                            y = resample(np.asarray(w, np.float32), sr, SR)
                            if len(y) / SR > a.max_sec:
                                failed.append((r["uid"], f"runaway {len(y) / SR:.0f} s"))
                            else:
                                keep(r, y)
                        bar.update(len(chunk))
                        time.sleep(a.throttle * (time.time() - t0))
                bar.close()
                print(f"{system}/x1 pass {attempt + 1}: {len(todo) - len(failed)} of {len(todo)} made, failed {failed[:4]}", flush=True)
        else:
            if system == "mms_tts_kor":
                import uroman as ur
                from transformers import VitsModel, VitsTokenizer
                tok, model, rom = VitsTokenizer.from_pretrained(MMS), VitsModel.from_pretrained(MMS).to(a.device).eval(), ur.Uroman()
            else:
                from TTS.api import TTS
                model = TTS(XTTS if system == "xtts_v2" else VC[system]).to(a.device)
            for r in tqdm(todo, desc=f"{system}/x1", mininterval=10):
                t0, tmp = time.time(), out_of(r) + ".tmp.wav"
                try:
                    torch.manual_seed(a.seed + pos[r["uid"]])
                    if system == "mms_tts_kor":
                        with torch.inference_mode():
                            y = model(**tok(rom.romanize_string(r["text"], lcode="kor"), return_tensors="pt").to(a.device)
                                      ).waveform.squeeze().cpu().numpy()
                        y = resample(y, model.config.sampling_rate, SR)
                    else:
                        if system == "xtts_v2":
                            model.tts_to_file(text=r["text"], speaker_wav=os.path.join(D, r["ref"]), language="ko", file_path=tmp)
                        else:
                            model.voice_conversion_to_file(source_wav=os.path.join(D, r["path"]),
                                                           target_wav=os.path.join(D, "prompt_cat", "eval", r["target_spk"] + ".wav"),
                                                           file_path=tmp)
                        y = load_wav(tmp)
                        os.remove(tmp)
                    keep(r, y)
                except Exception as e:  # noqa: BLE001
                    failed.append((r["uid"], type(e).__name__, str(e)[:80]))
                time.sleep(a.throttle * (time.time() - t0))
        print(f"{system}/x1: {len(durs)} new, {len(failed)} failed {failed[:3]}; mean duration {np.mean(durs) if durs else 0:.2f} s, "
              f"shorter than 4.2 s: {sum(d < 4.2 for d in durs)}; {(time.time() - t_sys) / 60:.1f} min", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
