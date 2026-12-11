"""X1 (OpenSLR 97 public sample): sample set and cloning references for the X1-condition fakes
(docs/EVAL_PLAN_X1FAKE.md).  Nothing here looks at a detector score.

A sentence is a line of script.csv.  Which line a recording reads comes from data/x1_text.py (the file
index is not the script line, and the same index carries different sentences in different rooms).

Sample set   --n_sent sentences drawn with the seed from the script lines that have, in each of the nine
             room x take conditions (take = second digit of the file name: the same
             sentence is read three times per room; not the microphone distance), a recording that (a) is in protocol_ext.csv, i.e. survived the
             fixed-length crop, and (b) was confidently matched to that line.
             Every sentence is used in all nine conditions: n_sent x 9 real utterances.
Reference    cloning reference of a condition = the recording of ONE further sentence in that condition
             (the same sentence for every condition: the first candidate in the seeded order that was
             not picked as a sample, whose transcript matched the script line exactly and which is at
             least --min_ref_sec long, in every condition), peak-normalised.  One recording, as in the
             FLEURS recipe (make_gen_fleurs.py).  Never used as a sample.
VC target    one Zeroth eval speaker per sentence (its prompt pool, prompt_cat/eval/<spk>.wav), the
             same speaker in all nine conditions.  X1 has recordings of one speaker only, so the
             other voice has to come from outside the corpus.

Output: <data_dir>/x1_manifest.csv, <data_dir>/x1_ref/<room>_t<take>.wav

  python data/x1_select.py --data_dir kdf_data
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import SR, load_wav, read_csv, save_wav, write_csv  # noqa: E402

ROOMS = ["AirbnbStudio", "DanceStudio", "AnechoicChamber"]
FIELDS = ["role", "uid", "cond", "take", "idx", "script_row", "sent", "text", "path", "ref", "target_spk"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--n_sent", type=int, default=40)
    ap.add_argument("--min_ref_sec", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    kept = {r["source_utt"] for r in read_csv(os.path.join(D, "protocol_ext.csv")) if r["system"] == "human_slr97"}
    strata = [(room, d) for room in ROOMS for d in range(3)]
    by = {st: {} for st in strata}                                    # stratum -> script line -> recording
    for r in read_csv(os.path.join(D, "x1_text.csv")):
        uid = "sl" + os.path.basename(r["file"])[:-4]
        if r["accepted"] == "1" and uid in kept:
            st = (r["room"], int(r["take"]))
            assert int(r["script_row"]) not in by[st], f"two recordings of one sentence in {st}"
            by[st][int(r["script_row"])] = dict(r, uid=uid)
    cand = sorted(set.intersection(*[set(v) for v in by.values()]))
    rng = np.random.default_rng(a.seed)
    order = [cand[j] for j in rng.permutation(len(cand))]
    samples = sorted(order[: a.n_sent])
    assert len(samples) == a.n_sent, f"only {len(cand)} candidate sentences"
    sec = lambda row: min(len(load_wav(os.path.join(D, by[st][row]["file"]))) / SR for st in strata)
    exact = lambda row: all(float(by[st][row]["cer"]) == 0.0 for st in strata)
    prompt = next(row for row in order[a.n_sent:] if exact(row) and sec(row) >= a.min_ref_sec)
    man = read_csv(os.path.join(D, "manifest.csv"))
    spk = sorted({r["speaker"] for r in man if r["split"] == "eval" and r["role"] == "sample"})
    spk = [spk[j] for j in rng.permutation(len(spk))]
    assert all(os.path.exists(os.path.join(D, "prompt_cat", "eval", f"{s}.wav")) for s in spk)
    out = []
    for room, d in strata:
        ref = f"x1_ref/{room}_t{d}.wav"
        x = load_wav(os.path.join(D, by[(room, d)][prompt]["file"]))
        save_wav(os.path.join(D, ref), 0.9 * x / (np.abs(x).max() + 1e-9))
        for role, rows in [("prompt", [prompt]), ("sample", samples)]:
            for row in rows:
                t = by[(room, d)][row]
                assert os.path.exists(os.path.join(D, t["file"])), t["file"]
                out.append({"role": role, "uid": t["uid"], "cond": room, "take": d, "idx": t["idx"], "script_row": row,
                            "sent": f"x1sent{row:03d}", "text": t["text"], "path": t["file"], "ref": ref,
                            "target_spk": spk[samples.index(row) % len(spk)] if role == "sample" else ""})
    assert len({r["uid"] for r in out}) == len(out)
    write_csv(os.path.join(D, "x1_manifest.csv"), out, FIELDS)
    S = [r for r in out if r["role"] == "sample"]
    n_chars = [len(r["text"]) for r in S[: a.n_sent]]
    ref_sec = {f"{room}_t{d}": round(len(load_wav(os.path.join(D, f"x1_ref/{room}_t{d}.wav"))) / SR, 1) for room, d in strata}
    print(f"sentences available in all nine conditions: {len(cand)}; samples {len(S)} = {a.n_sent} sentences x {len(strata)} conditions; "
          f"reference sentence: script line {prompt}")
    print(f"text length of the sample sentences (characters): min {min(n_chars)}, median {int(np.median(n_chars))}, max {max(n_chars)}")
    print(f"reference length per condition (s): {ref_sec}")
    print(f"voice-conversion targets: {len({r['target_spk'] for r in S})} Zeroth eval speakers")
    print("->", os.path.join(D, "x1_manifest.csv"))


if __name__ == "__main__":
    main()
