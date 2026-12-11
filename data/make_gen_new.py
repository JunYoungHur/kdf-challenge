"""Evaluation-only generators added after every setting was fixed (docs/EVAL_PLAN_NEWGEN.md).
They are never used for training, thresholds or reject-score references.

  supertonic3   Supertone/supertonic-3 (code MIT, weights BigScience OpenRAIL-M): flow-matching text-to-latent
                TTS, ONNX, ten preset voices, no cloning.  Voice = preset picked by a hash of the utterance id.
  chatterbox    ResembleAI/chatterbox multilingual (MIT): token language model + S3Gen decoder, zero-shot
                cloning.  Used as shipped, including its built-in inaudible watermark on every output.

Conditions (the same sentences as the real samples of the evaluation set):
  zeroth   sentence of every Zeroth eval sample; cloning reference = the speaker's prompt utterances (as Qwen3-TTS)
  fleurs   sentence of every FLEURS eval utterance; cloning reference = the seeded partner utterance of a
           different sentence (same pairing as make_gen_fleurs.py / make_gen_qwen_fleurs.py)

Output: <data_dir>/gen_new/<system>/<cond>/<id>.wav (16 kHz, peak 0.9)
--throttle t sleeps t x (time of the item) after every item.

  envs/supertonic/Scripts/python.exe data/make_gen_new.py --system supertonic3 --cond zeroth --limit 20
  envs/chatterbox/Scripts/python.exe data/make_gen_new.py --system chatterbox --cond fleurs --limit 20
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import SR, load_wav, read_csv, resample, save_wav  # noqa: E402


def items(D, cond, seed, max_ref_sec):
    """[(id, text, reference wav path or None)] for the evaluation sentences that have a real counterpart."""
    out = []
    if cond == "zeroth":
        man = read_csv(os.path.join(D, "manifest.csv"))
        keep = {r["source_utt"] for r in read_csv(os.path.join(D, "protocol.csv"))
                if r["split"] == "eval" and r["system"] == "human" and r["rendering"] == "c0"}
        for r in man:
            if r["role"] == "sample" and r["split"] == "eval" and r["utt_id"] in keep:
                out.append((r["utt_id"], r["text"], ("spk", r["speaker"])))
        prompts = {}
        for r in man:
            if r["role"] == "prompt" and r["split"] == "eval":
                prompts.setdefault(r["speaker"], []).append(r)

        def ref_path(key):
            p = os.path.join(D, "gen_new", "_ref_zeroth", key[1] + ".wav")
            if not os.path.exists(p):
                gap = np.zeros(int(0.3 * SR), np.float32)
                ref = np.concatenate(sum([[load_wav(os.path.join(D, r["path"])), gap] for r in prompts[key[1]]], []))[: int(max_ref_sec * SR)]
                save_wav(p, 0.9 * ref / (np.abs(ref).max() + 1e-9))
            return p
    else:
        raw = os.path.join(D, "fleurs_raw")
        meta = [l.rstrip("\n").split("\t") for l in open(os.path.join(raw, "dl", "test.tsv"), encoding="utf-8")]
        meta = [m for m in meta if os.path.exists(os.path.join(raw, "test", m[1]))]
        rng = np.random.default_rng(seed)
        refs = {}
        for m in meta:                                    # identical draw to make_gen_fleurs.py
            cand = [k for k in meta if k[0] != m[0] and len(k[2]) <= 120]
            refs[m[1]] = cand[rng.integers(len(cand))]
        keep = {r["source_utt"] for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == "eval" and r["rendering"] == "c0"}
        for m in meta:
            if "fl" + m[1][:-4] in keep:
                out.append(("fl" + m[1][:-4], m[2], ("fl", refs[m[1]][1])))

        def ref_path(key):
            p = os.path.join(D, "fleurs_ref", "eval", key[1])
            if not os.path.exists(p):
                r = load_wav(os.path.join(raw, "test", key[1]))[: int(max_ref_sec * SR)]
                save_wav(p, 0.9 * r / (np.abs(r).max() + 1e-9))
            return p
    return out, ref_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--system", required=True, choices=["supertonic3", "chatterbox"])
    ap.add_argument("--cond", required=True, choices=["zeroth", "fleurs"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_ref_sec", type=float, default=15.0)
    ap.add_argument("--max_sec", type=float, default=40.0, help="longer outputs are runaways and count as failed")
    ap.add_argument("--throttle", type=float, default=1.5)
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir) if not os.path.isabs(a.data_dir) else a.data_dir
    todo, ref_path = items(D, a.cond, a.seed, a.max_ref_sec)
    if a.limit:
        todo = todo[: a.limit]
    out_dir = os.path.join(D, "gen_new", a.system, a.cond)
    os.makedirs(out_dir, exist_ok=True)

    if a.system == "supertonic3":
        from supertonic import TTS
        tts = TTS(model="supertonic-3")
        voices = sorted(tts.voice_style_names)
        styles = {v: tts.get_voice_style(v) for v in voices}
        print("voices:", voices, "sample rate:", tts.sample_rate)

        def synth(uid, text, key, i):
            v = voices[int(hashlib.md5(uid.encode()).hexdigest(), 16) % len(voices)]
            np.random.seed(a.seed + i)
            wav, _ = tts.synthesize(text, voice_style=styles[v], lang="ko")
            return np.asarray(wav, np.float32).squeeze(), tts.sample_rate
    else:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")

        def synth(uid, text, key, i):
            torch.manual_seed(a.seed + i)
            wav = model.generate(text, language_id="ko", audio_prompt_path=ref_path(key))
            return wav.squeeze().detach().cpu().numpy().astype(np.float32), model.sr

    failed, durs, n_skip = [], [], 0
    t_all = time.time()
    for i, (uid, text, key) in enumerate(todo):
        out = os.path.join(out_dir, uid + ".wav")
        if os.path.exists(out):
            n_skip += 1
            continue
        t0 = time.time()
        try:
            y, sr = synth(uid, text, key, i)
            y = resample(y, sr, SR)
            if not np.isfinite(y).all() or len(y) / SR > a.max_sec or len(y) < SR // 2:
                raise ValueError(f"bad output, {len(y) / SR:.1f} s")
            save_wav(out, 0.9 * y / (np.abs(y).max() + 1e-9))
            durs.append(len(y) / SR)
        except Exception as e:  # noqa: BLE001
            failed.append((uid, type(e).__name__, str(e)[:100]))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(todo)}  {time.time() - t_all:.0f}s", flush=True)
        time.sleep(a.throttle * (time.time() - t0))
    print(f"{a.system}/{a.cond}: {len(durs)} new, {n_skip} already there, {len(failed)} failed {failed[:3]}; "
          f"mean duration {np.mean(durs) if durs else 0:.2f} s, shorter than 4.2 s: {sum(d < 4.2 for d in durs)}; {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
