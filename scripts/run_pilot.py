"""Pilot: do existing detectors move when HUMAN speech is merely re-rendered?

No new speech is generated.  Dev speakers only (eval is not touched).
Steps: split -> render -> protocol -> shortcut -> score -> eval

  python scripts/run_pilot.py --limit 20          # smoke test in a separate data dir
  python scripts/run_pilot.py                     # full dev split
  python scripts/run_pilot.py --from protocol     # resume
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
STEPS = ["split", "gen", "render", "protocol", "shortcut", "score", "eval"]
RENDERINGS = ["mulaw", "vocos", "bigvgan"]
GEN_SYSTEMS = ["knnvc", "openvoice_v2"]            # generated in the coqui environment
COQUI_PY = os.path.join(ROOT, "envs", "coqui", "Scripts", "python.exe")


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    subprocess.run(list(args), cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--from", dest="start", choices=STEPS, default="split")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many utterances")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    D = a.data_dir or ("kdf_data_smoke" if a.limit else "kdf_data")
    tag = "smoke" if a.limit else "dev"
    todo = STEPS[STEPS.index(a.start):]
    lim = ["--limit", str(a.limit)] if a.limit else []
    seed = ["--seed", str(a.seed)]
    scores = f"results/scores_aasist_{tag}.csv"

    if "split" in todo:
        run(PY, "data/make_split.py", "--data_dir", D, *seed, *(["--limit", "3"] if a.limit else []))
    if "gen" in todo:
        run(COQUI_PY, "data/make_gen.py", "--data_dir", D, "--splits", "dev", "--systems", *GEN_SYSTEMS, *lim)
    if "render" in todo:
        run(PY, "data/render.py", "--data_dir", D, "--splits", "dev", "--renderings", *RENDERINGS, *lim)
    if "protocol" in todo:
        run(PY, "data/build_protocol.py", "--data_dir", D, "--splits", "dev", "--renderings", *RENDERINGS,
            *[f"m_{g}" for g in GEN_SYSTEMS], *lim, *seed)
    P = os.path.join(D, "protocol.csv")
    if "shortcut" in todo:
        run(PY, "evaluation/check_shortcut.py", "--protocol", P, "--split", "dev", "--out", f"results/shortcut_{tag}.json")
    if "score" in todo:
        run(PY, "baseline/aasist_zero_shot.py", "--data_dir", D, "--splits", "dev", "--out", scores)
    if "eval" in todo:
        run(PY, "evaluation/evaluate.py", "--protocol", P, "--scores", scores, "--split", "dev",
            "--name", "B1 AASIST zero-shot", "--out", f"results/pilot_aasist_{tag}.json", *seed)


if __name__ == "__main__":
    main()
