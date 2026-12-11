"""Export the public evaluation set: every file that the leaderboard is scored on, as FLAC (lossless).

  Zeroth condition   real + 5 generators, original rendering (c0), eval speakers
  FLEURS condition   real (FLEURS ko_kr test) + 5 generators in the FLEURS condition

Train and dev audio are not exported (size); they are rebuilt with the scripts in data/.
Writes <out>/audio/<corpus>/<system>/<utt_id>.flac, <out>/protocol_eval.csv and <out>/NOTICE.md.

  python data/export_eval.py --data_dir kdf_data --out kdf_eval_v2
"""
import argparse
import os
import sys

import soundfile as sf
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import read_csv, write_csv  # noqa: E402

NOTICE = """# KDF v2 evaluation set: sources and licences

Research and education use only. Non-commercial.

| Part | Source | Licence |
|---|---|---|
| Real speech, Zeroth condition | Zeroth-Korean (Atlas Guide / goodatlas) | CC BY 4.0 |
| Real speech, FLEURS condition | FLEURS ko_kr test (Google) | CC BY 4.0 |
| knnvc | kNN-VC | MIT (model) |
| openvoice_v2 | OpenVoice v2 (MyShell) | MIT (model) |
| xtts_v2 | XTTS-v2 (Coqui) | Coqui Public Model License: outputs for non-commercial use only |
| mms_tts_kor | MMS-TTS kor (Meta) | CC BY-NC 4.0 |
| qwen3_tts | Qwen3-TTS 12Hz 1.7B Base (Alibaba) | Apache-2.0 (model card) |

Generated files imitate the voices of the corpus speakers. They exist to evaluate detectors of
generated speech and must not be used to impersonate anyone or to train speech generators.
Every file went through the same processing: 4.0375 s crop, DC removal, RMS -23 dB, 20 ms fades,
dither, 16 kHz PCM16 (stored here as FLAC).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--out", default="kdf_eval_v2")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    D, O = os.path.join(ROOT, a.data_dir), os.path.join(ROOT, a.out)
    rows = [dict(r, corpus="zeroth") for r in read_csv(os.path.join(D, "protocol.csv")) if r["split"] == "eval" and r["rendering"] == "c0"]
    rows += [dict(r, corpus="fleurs") for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == "eval" and r["rendering"] == "c0"]
    rows += [dict(r, corpus="fleurs") for r in read_csv(os.path.join(D, "protocol_fleurs_fake.csv")) if r["split"] == "eval"]
    if a.limit:
        rows = rows[: a.limit]
    out, size = [], 0
    for r in tqdm(rows, mininterval=10):
        system = r["system"].replace("_fleurs", "") if r["source"] == "generated" else "human"
        rel = f"audio/{r['corpus']}/{system}/{r['utt_id']}.flac"
        p = os.path.join(O, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        x, sr = sf.read(os.path.join(D, r["path"]), dtype="int16")
        sf.write(p, x, sr, format="FLAC", subtype="PCM_16")
        size += os.path.getsize(p)
        out.append({"utt_id": r["utt_id"], "path": rel, "corpus": r["corpus"], "label": "generated" if r["source"] == "generated" else "human",
                    "system": system, "speaker": r["speaker"], "source_utt": r["source_utt"]})
    write_csv(os.path.join(O, "protocol_eval.csv"), out, ["utt_id", "path", "corpus", "label", "system", "speaker", "source_utt"])
    open(os.path.join(O, "NOTICE.md"), "w", encoding="utf-8").write(NOTICE)
    print(f"{len(out)} files, {size / 1e6:.0f} MB -> {O}")


if __name__ == "__main__":
    main()
