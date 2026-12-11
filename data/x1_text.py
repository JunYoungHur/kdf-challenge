"""OpenSLR 97 public sample (X1): which script line does each recording read?

The archive ships script.csv (402 lines) but no text per file.  File names are
sub1001<room digit><second digit>a<index>.wav (the second digit, called "take" here, is not the microphone
distance: docs/EVAL_PLAN_EXT.md), and the index is not a script line: the same index
carries different sentences in different rooms (found by the first check of the generated files, see
docs/EVAL_PLAN_X1FAKE.md, change log).  So EVERY recording is transcribed
(openai/whisper-large-v3-turbo, the model of evaluation/check_intelligibility.py) and matched to the
script line with the lowest character error rate (spaces and punctuation removed).  A recording is
accepted when the best CER is at most --max_cer and every script line with a different text is at
least --margin worse.

Nothing here looks at a detector score.  The text is only used to drive the text-to-speech systems
(data/make_gen_x1.py) and the intelligibility check.

Output: <data_dir>/x1_text.csv  (file, room, take, idx, accepted, script_row, text, cer, cer_second), one row per recording

  python data/x1_text.py --data_dir kdf_data --limit 8      # code check, writes x1_text_smoke.csv
  python data/x1_text.py --data_dir kdf_data
"""
import argparse
import csv
import io
import os
import re
import sys

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import load_wav, write_csv  # noqa: E402
from evaluation.check_intelligibility import ASR, edit, norm  # noqa: E402

ROOMS = ["AnechoicChamber", "AirbnbStudio", "DanceStudio"]          # least reverberant first
NAME = re.compile(r"sub1001(\d)(\d)a(\d{5})\.wav")


def x1_files(raw):
    """[(room, second digit of the file name, index, path)] of every recording of the archive."""
    out = []
    for room in ROOMS:
        for f in sorted(os.listdir(os.path.join(raw, room))):
            m = NAME.fullmatch(f)
            assert m, f"unexpected file name {f}"
            out.append((room, int(m.group(2)), int(m.group(3)), os.path.join(raw, room, f)))
    return out


def read_script(raw):
    rows = list(csv.reader(io.StringIO(open(os.path.join(raw, "script.csv"), "rb").read().decode("utf-8-sig"))))[1:]
    return [(int(r[0]), r[2].strip()) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--slr97", default="ext_raw/slr97/extracted", help="inside data_dir")
    ap.add_argument("--max_cer", type=float, default=0.2)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    raw = os.path.join(D, a.slr97)
    script = read_script(raw)
    lines = [(row, text, norm(text)) for row, text in script]
    todo = x1_files(raw)
    if a.limit:
        todo = todo[:: max(1, len(todo) // a.limit)][: a.limit]
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(ASR)
    model = WhisperForConditionalGeneration.from_pretrained(ASR, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    out = []
    for room, dist, idx, p in tqdm(todo, desc="x1 text", mininterval=10):
        f = proc(load_wav(p), sampling_rate=16000, return_tensors="pt").input_features.to(dev, model.dtype)
        with torch.inference_mode():
            ids = model.generate(f, language="ko", task="transcribe", max_new_tokens=200)
        hyp = norm(proc.batch_decode(ids, skip_special_tokens=True)[0])
        cer = np.array([edit(n, hyp) / max(len(n), 1) for _, _, n in lines])
        b = int(cer.argmin())
        other = [c for c, (_, _, n) in zip(cer, lines) if n != lines[b][2]]      # lines with a different text
        second = float(min(other)) if other else 9.0
        ok = cer[b] <= a.max_cer and second - cer[b] >= a.margin
        out.append({"file": os.path.relpath(p, D).replace("\\", "/"), "room": room, "take": dist, "idx": idx, "accepted": int(ok),
                    "script_row": lines[b][0], "text": lines[b][1], "cer": f"{cer[b]:.4f}", "cer_second": f"{second:.4f}"})
    sm = "_smoke" if a.limit else ""
    op = os.path.join(D, f"x1_text{sm}.csv")
    write_csv(op, out, ["file", "room", "take", "idx", "accepted", "script_row", "text", "cer", "cer_second"])
    acc = [r for r in out if r["accepted"]]
    c = np.array([float(r["cer"]) for r in out])
    print(f"{len(out)} recordings transcribed, {len(acc)} accepted (best CER <= {a.max_cer}, margin >= {a.margin}); "
          f"best CER median {np.median(c):.3f}, mean {c.mean():.3f}, above {a.max_cer}: {(c > a.max_cer).sum()}")
    for room in ROOMS:
        for d in range(3):
            st = [r for r in out if r["room"] == room and r["take"] == d]
            ok = [r for r in st if r["accepted"]]
            print(f"  {room:16s} take {d}: {len(st):4d} recordings, {len(ok):4d} accepted, {len({r['script_row'] for r in ok}):4d} distinct script lines, "
                  f"index == script line in {sum(int(r['idx']) == int(r['script_row']) for r in ok):4d}")
    print("->", op)


if __name__ == "__main__":
    main()
