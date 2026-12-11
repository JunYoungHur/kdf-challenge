"""Label-preserving renderings.  The same function is applied to human and generated speech.

A rendering re-creates the waveform after the utterance already exists (codec, vocoder).
It never changes the label.  Output: <data_dir>/render/<rendering>/<src>/<split>/<utt_id>.wav
(full length, 16 kHz; alignment and cropping happen in build_protocol.py).

  python data/render.py --data_dir kdf_data --renderings mulaw vocos bigvgan --splits dev
  python data/render.py --data_dir kdf_data --renderings mulaw --splits dev --limit 20

Renderings
  mulaw   : C1 telephone narrowband, G.711 mu-law at 8 kHz (no external tool)
  alaw    : training-augmentation counterpart of C1
  vocos   : C3 neural re-rendering, charactr/vocos-mel-24khz copy-synthesis
  bigvgan : C3 neural re-rendering, nvidia/bigvgan_v2_22khz_80band_256x copy-synthesis
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import SR, V1_ROOT, alaw_roundtrip, load_wav, mulaw_roundtrip, read_csv, resample, save_wav  # noqa: E402


def get_vocos(device):
    from vocos import Vocos
    m = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()

    def run(x16):
        x = resample(x16, SR, 24000)
        with torch.inference_mode():
            y = m(torch.from_numpy(x)[None].to(device)).squeeze().cpu().numpy()
        return resample(y, 24000, SR)
    return run


def get_bigvgan(device):
    # Built by hand: the repo's from_pretrained() is incompatible with recent huggingface_hub.
    sys.path.insert(0, os.path.join(V1_ROOT, "third_party", "BigVGAN"))
    from huggingface_hub import hf_hub_download
    from bigvgan import BigVGAN
    from env import AttrDict
    from meldataset import get_mel_spectrogram
    repo = "nvidia/bigvgan_v2_22khz_80band_256x"
    h = AttrDict(json.load(open(hf_hub_download(repo, "config.json"))))
    m = BigVGAN(h, use_cuda_kernel=False)
    m.load_state_dict(torch.load(hf_hub_download(repo, "bigvgan_generator.pt"), map_location="cpu")["generator"])
    m.remove_weight_norm()
    m = m.eval().to(device)
    sr = h.sampling_rate

    def run(x16):
        x = resample(x16, SR, sr)
        mel = get_mel_spectrogram(torch.from_numpy(x)[None], h).to(device)
        with torch.inference_mode():
            y = m(mel).squeeze().cpu().numpy()
        return resample(y, sr, SR)
    return run


RENDERERS = {"mulaw": lambda d: mulaw_roundtrip, "alaw": lambda d: alaw_roundtrip,
             "vocos": get_vocos, "bigvgan": get_bigvgan}


def sources(data_dir, splits, limit):
    """(src_name, split, utt_id, wav_path) for human samples and every generated system found."""
    man = [r for r in read_csv(os.path.join(data_dir, "manifest.csv"))
           if r["role"] == "sample" and r["split"] in splits]
    if limit:
        man = man[:limit]
    out = [("human", r["split"], r["utt_id"], os.path.join(data_dir, r["path"])) for r in man]
    gen_root = os.path.join(data_dir, "gen")
    if os.path.isdir(gen_root):
        for system in sorted(os.listdir(gen_root)):
            for r in man:
                p = os.path.join(gen_root, system, r["split"], r["utt_id"] + ".wav")
                if os.path.exists(p):
                    out.append((system, r["split"], r["utt_id"], p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--renderings", nargs="+", choices=RENDERERS, required=True)
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    items = sources(a.data_dir, a.splits, a.limit)
    for name in a.renderings:
        run = RENDERERS[name](a.device)
        done = 0
        for src, split, uid, path in tqdm(items, desc=name):
            out = os.path.join(a.data_dir, "render", name, src, split, uid + ".wav")
            if os.path.exists(out):
                continue
            save_wav(out, np.asarray(run(load_wav(path)), np.float32))
            done += 1
        print(f"{name}: {done} new files ({len(items)} requested)")


if __name__ == "__main__":
    main()
