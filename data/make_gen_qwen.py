"""Generated speech from Qwen3-TTS (Qwen/Qwen3-TTS-12Hz-1.7B-Base, Apache-2.0): a codec
language-model TTS with zero-shot voice cloning.  Speaker s reads the SAME sentence as the real
sample; the reference is the speaker's prompt utterances (audio + transcript), which never
appear as samples.  Output: <data_dir>/gen/qwen3_tts/<split>/<utt_id>.wav

  envs/qwen/Scripts/python.exe data/make_gen_qwen.py --data_dir kdf_data --splits dev --limit 20
"""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shims"))
sys.path.insert(0, ROOT)
from common import SR, load_wav, read_csv, resample, save_wav  # noqa: E402

NAME, REPO = "qwen3_tts", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_new_tokens", type=int, default=360, help="12 Hz codec, 360 = 30 s; stops runaway generation")
    ap.add_argument("--max_sec", type=float, default=25.0, help="longer outputs are runaways and count as failed")
    a = ap.parse_args()
    from qwen_tts import Qwen3TTSModel
    model = Qwen3TTSModel.from_pretrained(REPO, device_map="cuda:0", dtype=torch.bfloat16)
    man = read_csv(os.path.join(a.data_dir, "manifest.csv"))
    failed, n_new, durs = [], 0, []
    for split in a.splits:
        samples = [r for r in man if r["role"] == "sample" and r["split"] == split]
        if a.limit:
            samples = samples[: a.limit]
        for spk in tqdm(sorted({r["speaker"] for r in samples}), desc=f"{NAME}/{split}"):
            todo = [r for r in samples if r["speaker"] == spk and
                    not os.path.exists(os.path.join(a.data_dir, "gen", NAME, split, r["utt_id"] + ".wav"))]
            if not todo:
                continue
            pr = [r for r in man if r["role"] == "prompt" and r["split"] == split and r["speaker"] == spk]
            gap = np.zeros(int(0.3 * SR), np.float32)
            ref = np.concatenate(sum([[load_wav(os.path.join(a.data_dir, r["path"])), gap] for r in pr], []))
            ref = 0.9 * ref / (np.abs(ref).max() + 1e-9)
            try:
                prompt = model.create_voice_clone_prompt(ref_audio=(ref, SR), ref_text=" ".join(r["text"] for r in pr),
                                                         x_vector_only_mode=False)
            except Exception as e:  # noqa: BLE001
                failed += [(r["utt_id"], "prompt " + repr(e)[:80]) for r in todo]
                continue
            for i in range(0, len(todo), a.batch):
                chunk = todo[i: i + a.batch]
                try:
                    torch.manual_seed(a.seed + i)
                    wavs, sr = model.generate_voice_clone(text=[r["text"] for r in chunk], language=["Korean"] * len(chunk),
                                                          voice_clone_prompt=prompt, max_new_tokens=a.max_new_tokens)
                except Exception as e:  # noqa: BLE001
                    failed += [(r["utt_id"], repr(e)[:80]) for r in chunk]
                    continue
                for r, w in zip(chunk, wavs):
                    y = resample(np.asarray(w, np.float32), sr, SR)
                    if len(y) / SR > a.max_sec:
                        failed.append((r["utt_id"], f"runaway {len(y) / SR:.0f} s"))
                        continue
                    save_wav(os.path.join(a.data_dir, "gen", NAME, split, r["utt_id"] + ".wav"), 0.9 * y / (np.abs(y).max() + 1e-9))
                    durs.append(len(y) / SR)
                    n_new += 1
    print(f"{NAME}: {n_new} new, {len(failed)} failed {failed[:3]}; mean duration {np.mean(durs) if durs else 0:.2f} s, "
          f"shorter than 4.2 s: {sum(d < 4.2 for d in durs)}")


if __name__ == "__main__":
    main()
