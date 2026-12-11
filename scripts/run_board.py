"""Unified leaderboard (docs/EVAL_PLAN_BOARD.md): one balanced number per system.

For every held-out generator g, at the dev threshold (rule R1), real and fake are compared INSIDE a corpus:
    Bal_ZZ(g) = (miss of g in the Zeroth condition + false alarm on Zeroth real speech) / 2     corpus seen
    Bal_FF(g) = (miss of g in the FLEURS condition + false alarm on FLEURS real speech) / 2     corpus new
    rank value = mean over g of (Bal_ZZ(g) + Bal_FF(g)) / 2
A system that gives the same answer to every file, random scores, and a system that only tells the
two corpora apart all score 50.

The value planned first, Bal(g) = (miss in the Zeroth condition + false alarm on FLEURS real) / 2,
compares fakes of one corpus with real speech of the other, so a score offset between the corpora
changes it without any detection.  It is still computed and stored as "rank_value" (see the change
log of the plan); the within-corpus value is "rank_within".

Systems
  b0           file statistics only (common.STAT_FIELDS) + logistic regression: a system that does not listen
  aasist_asis  AASIST (ASVspoof 2019 LA weights) as shipped: decision = larger of its two logits
  aasist_cal   same model, threshold from our dev set (R1 on the generators that are not held out)
  b1           frozen XLS-R 300M + logistic regression (docs/EVAL_PLAN.md)
  b2           fine-tuned XLS-R 300M, scores read from results/ft (docs/EVAL_PLAN_FT.md)
  b1_C, b2_C   reference rows, not ranked: two-corpus training, arm C of docs/EVAL_PLAN_2CORPUS.md
  nii_asis, nii_cal, b3   reference rows, not ranked (docs/EVAL_PLAN_EXT.md): NII AntiDeepfake MMS-300M, a public
               detector (unofficial port, baseline/nii_antideepfake.py), as shipped / with the dev threshold, and
               a logistic regression on its frozen features.  Its training data contains FLEURS real speech.

  python scripts/run_board.py --data_dir kdf_data            # eval, once
  python scripts/run_board.py --data_dir kdf_data --smoke    # code check on dev rows, not a result
  python scripts/run_board.py --data_dir kdf_data --score_file mydetector=results/scores_mydetector.csv   # add a system
  (NAME=CSV@0.0 uses the fixed threshold 0.0 instead of the dev threshold)
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import STAT_FIELDS, read_csv  # noqa: E402
from evaluation.metrics import auroc, eer  # noqa: E402
from run_arms import LogReg  # noqa: E402

REND = ["c0", "mulaw", "vocos", "bigvgan"]
LABEL = {"b0": "B0 file statistics only + LR", "aasist_asis": "Z1a AASIST zero-shot, as shipped",
         "aasist_cal": "Z1b AASIST zero-shot, dev threshold", "b1": "B1 frozen XLS-R + LR",
         "b2": "B2 fine-tuned XLS-R", "b1_C": "B1-C two-corpus training (corpus seen)",
         "b2_C": "B2-C two-corpus training (corpus seen)",
         "nii_asis": "Z2a NII MMS-300M, as shipped", "nii_cal": "Z2b NII MMS-300M, dev threshold",
         "b3": "B3 frozen NII MMS-300M feats + LR"}
RANKED = ["b0", "aasist_asis", "aasist_cal", "b1", "b2"]
REF_PRE = ["nii_asis", "nii_cal", "b3"]      # reference rows: public model whose training data contains FLEURS real speech


def mark(n):
    return "" if n in RANKED else (" ++" if n in REF_PRE else " **")


class Data:
    """Protocol rows and row groups shared by run_board.py, run_subsets.py and run_reject.py."""

    def __init__(self, data_dir, ms):
        self.D = os.path.join(ROOT, data_dir)
        self.ms = ms                                   # split that is measured: eval, or dev for --smoke
        P = read_csv(os.path.join(self.D, "protocol.csv"))
        PF = read_csv(os.path.join(self.D, "protocol_fleurs.csv"))
        FK = read_csv(os.path.join(self.D, "protocol_fleurs_fake.csv"))
        self.tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
        self.dev = [r for r in P if r["split"] == "dev"]
        self.gens = sorted({r["system"] for r in self.tr} - {"human"})
        self.spk_all = sorted({r["speaker"] for r in self.tr})
        self.fdev_real = [r for r in PF if r["split"] == "dev" and r["rendering"] == "c0"]
        self.fdev_fake = [r for r in FK if r["split"] == "dev"]
        self.fl_sent = sorted({r["speaker"] for r in self.fdev_real})
        self.zm = [r for r in P if r["split"] == ms]
        self.fm_real = [r for r in PF if r["split"] == ms]
        self.fm_fake = [r for r in FK if r["split"] == ms]
        self.te, seen = [], set()                      # every row a system has to score, once
        for r in self.dev + self.zm + self.fdev_real + self.fdev_fake + self.fm_real + self.fm_fake:
            if r["utt_id"] not in seen:
                seen.add(r["utt_id"])
                self.te.append(r)
        self.cells = {}                                # measured cells: (system, rendering) -> rows
        for r in self.zm + self.fm_real + self.fm_fake:
            self.cells.setdefault((r["system"], r["rendering"]), []).append(r)
        # bootstrap groups: Zeroth speakers, FLEURS sentences (FLEURS has no speaker labels)
        self.gZ = {s: i for i, s in enumerate(sorted({r["speaker"] for r in self.zm}))}
        self.gF = {s: i for i, s in enumerate(sorted({r["speaker"] for r in self.fm_real + self.fm_fake}))}
        self.folds = [("all", self.gens)] + [(f"without_{g}", [x for x in self.gens if x != g]) for g in self.gens]

    def load_feats(self, feat="xlsr300m"):
        F = {}
        for n in sorted({"train", "dev", self.ms, "fleurs_dev", f"fleurs_{self.ms}", "fleurs_fake_dev", f"fleurs_fake_{self.ms}"}):
            z = np.load(os.path.join(self.D, "feats", f"{feat}_{n}.npz"), allow_pickle=True)
            F.update(dict(zip(z["utt_id"], z["X"])))
        return F

    def fleurs_T(self, seed):
        """Half of the FLEURS dev sentences used for training in arm C (the other half: threshold)."""
        return set(np.random.default_rng(seed).permutation(self.fl_sent)[: len(self.fl_sent) // 2])

    def train_rows(self, seen, seed, arm="A", same_n=False):
        """Same draws as run_logo.py (arm A), run_two_corpus.py (arm C) and run_logo_scaling.py (same_n)."""
        rng = np.random.default_rng(seed)
        keep = set(rng.choice(self.spk_all, int(round(0.8 * len(self.spk_all))), replace=False))
        neg = [r for r in self.tr if r["speaker"] in keep and r["system"] == "human"]
        if same_n:                                     # total number of fake files constant: 1/k of each generator
            pos = []
            for g in seen:
                pg = [r for r in self.tr if r["speaker"] in keep and r["system"] == g]
                pos += [pg[i] for i in sorted(rng.choice(len(pg), len(pg) // len(seen), replace=False))]
        else:
            pos = [r for r in self.tr if r["speaker"] in keep and r["system"] in seen]
        if arm == "C":
            T = self.fleurs_T(seed)
            neg = neg + [r for r in self.fdev_real if r["speaker"] in T]
            pos = pos + sum([[r for r in self.fdev_fake if r["system"] == g + "_fleurs" and r["speaker"] in T] for g in seen], [])
        return neg, pos

    def thr_rows(self, seen, seed, arm="A"):
        """Rule R1: dev real vs dev fakes of the training generators, in the conditions the arm trained on."""
        real = [r for r in self.dev if r["system"] == "human" and r["rendering"] == "c0"]
        fake = sum([[r for r in self.dev if r["system"] == g and r["rendering"] == "c0"] for g in seen], [])
        if arm == "C":
            T = self.fleurs_T(seed)
            real = real + [r for r in self.fdev_real if r["speaker"] not in T]
            fake = fake + sum([[r for r in self.fdev_fake if r["system"] == g + "_fleurs" and r["speaker"] not in T] for g in seen], [])
        return real, fake

    def tau_r1(self, S, seen, seed, arm="A"):
        real, fake = self.thr_rows(seen, seed, arm)
        return eer(np.r_[np.zeros(len(real)), np.ones(len(fake))], np.array([S[r["utt_id"]] for r in real + fake]))[1]

    def measure(self, S, tau):
        """Rates in % for every measured cell, EERs, and the 0/1 errors of the c0 cells (for the bootstrap)."""
        rate, err = {}, {}
        for (s_, rd), rows in self.cells.items():
            v = np.array([S[r["utt_id"]] for r in rows])
            e = (v >= tau) if s_.startswith("human") else (v < tau)
            rate[f"{s_}/{rd}"] = 100 * float(e.mean())
            if rd == "c0":
                err[f"{s_}/{rd}"] = e.astype(float)
        sc = lambda s_: np.array([S[r["utt_id"]] for r in self.cells[(s_, "c0")]])
        hz, hf = sc("human"), sc("human_fleurs")
        # corpus offset of the score among REAL speech: 50 = none, 100 = FLEURS real scores higher than Zeroth real
        rate["corpus_auroc"] = 100 * auroc(np.r_[np.zeros(len(hz)), np.ones(len(hf))], np.r_[hz, hf])
        for g in self.gens:
            vz, vf = sc(g), sc(g + "_fleurs")
            rate[f"eer_z/{g}"] = 100 * eer(np.r_[np.zeros(len(hz)), np.ones(len(vz))], np.r_[hz, vz])[0]
            rate[f"eer_f/{g}"] = 100 * eer(np.r_[np.zeros(len(hf)), np.ones(len(vf))], np.r_[hf, vf])[0]
        return rate, err

    def boot_counts(self, n_boot, seed=2026):
        """How often each group is drawn in each bootstrap replicate; one draw shared by all systems."""
        rng = np.random.default_rng(seed)
        return (rng.multinomial(len(self.gZ), np.full(len(self.gZ), 1 / len(self.gZ)), size=n_boot).astype(float),
                rng.multinomial(len(self.gF), np.full(len(self.gF), 1 / len(self.gF)), size=n_boot).astype(float))

    def boot_rate(self, cell, e, CZ, CF):
        """Replicates (in %) of the error rate of one c0 cell; e = per-file error averaged over seeds."""
        s_ = cell.split("/")[0]
        groups, C = (self.gF, CF) if s_.endswith("_fleurs") else (self.gZ, CZ)
        gi = np.array([groups[r["speaker"]] for r in self.cells[(s_, "c0")]])
        num = np.bincount(gi, weights=e, minlength=len(groups))
        den = np.bincount(gi, minlength=len(groups)).astype(float)
        return 100 * (C @ num) / np.maximum(C @ den, 1.0)


def lr_scorer(d, X_of, arm):
    """Fit the logistic regression on the fold's training rows and score every row of d.te."""
    Xte, ids = np.stack([X_of(r) for r in d.te]), [r["utt_id"] for r in d.te]

    def run(fold, seen, seed):
        neg, pos = d.train_rows(seen, seed, arm)
        m = LogReg().fit(np.stack([X_of(r) for r in neg + pos]), np.r_[np.zeros(len(neg)), np.ones(len(pos))])
        return dict(zip(ids, m.decision_function(Xte))), None
    return run


def file_scorer(dirname):
    def run(fold, seen, seed):
        return {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(ROOT, dirname, f"scores_{fold}_s{seed}.csv"))}, None
    return run


def make_systems(d, a):
    """name -> (arm, seeds, run(fold, seen, seed) -> ({utt_id: score}, fixed threshold or None))"""
    out = {}
    if {"b1", "b1_C"} & set(a.systems):
        F = d.load_feats(a.feat)
        if "b1" in a.systems:
            out["b1"] = ("A", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "A"))
        if "b1_C" in a.systems:
            out["b1_C"] = ("C", a.seeds, lr_scorer(d, lambda r: F[r["utt_id"]], "C"))
    if "b0" in a.systems:
        out["b0"] = ("A", a.seeds, lr_scorer(d, lambda r: np.array([float(r[k]) for k in STAT_FIELDS]), "A"))
    if "b2" in a.systems:
        out["b2"] = ("A", a.seeds, file_scorer(a.ft_dir))
    if "b2_C" in a.systems:
        out["b2_C"] = ("C", a.seeds, file_scorer(a.ft_dir + "_C"))
    if {"aasist_asis", "aasist_cal"} & set(a.systems):
        A = read_csv(os.path.join(ROOT, a.aasist_scores))
        S_cal, S_asis = {r["utt_id"]: float(r["score"]) for r in A}, {r["utt_id"]: float(r["margin"]) for r in A}
        if "aasist_asis" in a.systems:
            out["aasist_asis"] = ("A", [0], lambda fold, seen, seed: (S_asis, 0.0))
        if "aasist_cal" in a.systems:
            out["aasist_cal"] = ("A", [0], lambda fold, seen, seed: (S_cal, None))
    if {"nii_asis", "nii_cal"} & set(a.systems):
        S_nii = {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(ROOT, a.nii_scores))}
        if "nii_asis" in a.systems:                    # score = fake logit - real logit; the model's own decision is score >= 0
            out["nii_asis"] = ("A", [0], lambda fold, seen, seed: (S_nii, 0.0))
        if "nii_cal" in a.systems:
            out["nii_cal"] = ("A", [0], lambda fold, seen, seed: (S_nii, None))
    if "b3" in a.systems:                              # same recipe as b1, other frozen backbone
        F3 = d.load_feats(a.b3_feat)
        out["b3"] = ("A", a.seeds, lr_scorer(d, lambda r: F3[r["utt_id"]], "A"))
    out = {k: out[k] for k in a.systems}
    for spec in a.score_file:                          # any pretrained detector: one score per file, threshold R1 from dev
        name, path = spec.split("=", 1)
        fixed = None
        if "@" in path:                                # NAME=CSV@TAU: fixed threshold instead of the dev threshold
            path, fixed = path.rsplit("@", 1)[0], float(path.rsplit("@", 1)[1])
        S = {r["utt_id"]: float(r["score"]) for r in read_csv(os.path.join(ROOT, path))}
        out[name] = ("A", [0], lambda fold, seen, seed, S=S, fixed=fixed: (S, fixed))
    for spec in a.score_dir:                           # any detector trained in the leave-one-out protocol
        name, path = spec.split("=", 1)
        out[name] = ("A", a.seeds, file_scorer(path))
    for name in out:
        if name not in LABEL:
            LABEL[name] = name
            RANKED.append(name)
    return out


def st(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def ci(rep):
    return [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--feat", default="xlsr300m")
    ap.add_argument("--systems", nargs="+", default=["b0", "aasist_asis", "aasist_cal", "b1", "b2", "b1_C", "b2_C",
                                                     "nii_asis", "nii_cal", "b3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--ft_dir", default="results/ft")
    ap.add_argument("--aasist_scores", default="results/scores_aasist_all.csv")
    ap.add_argument("--nii_scores", default="results/scores_nii_mms300m.csv")
    ap.add_argument("--b3_feat", default="niimms300m")
    ap.add_argument("--score_file", nargs="*", default=[], metavar="NAME=CSV",
                    help="add a system from one csv (utt_id,score; higher = generated) covering dev, eval and both FLEURS protocols; "
                         "the threshold comes from dev (rule R1)")
    ap.add_argument("--score_dir", nargs="*", default=[], metavar="NAME=DIR",
                    help="add a system trained in the leave-one-out protocol: DIR/scores_<fold>_s<seed>.csv as written by run_finetune.py")
    ap.add_argument("--smoke", action="store_true", help="code check: one seed, dev rows, 50 bootstrap draws; writes board_smoke.*")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.n_boot = a.seeds[:1], 50
    d = Data(a.data_dir, "dev" if a.smoke else "eval")
    G = d.gens
    CZ, CF = d.boot_counts(a.n_boot)
    systems = make_systems(d, a)
    R, REP, REPW = {}, {}, {}                         # results per system; bootstrap replicates of the two rank values
    for name, (arm, seeds, run) in systems.items():
        folds = {}
        for fold, seen in d.folds:
            acc, errs, taus = {}, {}, []
            for seed in seeds:
                S, fixed = run(fold, seen, seed)
                assert all(r["utt_id"] in S for r in d.te), f"{name}: scores do not cover the protocol"
                tau = d.tau_r1(S, seen, seed, arm) if fixed is None else fixed
                rate, err = d.measure(S, tau)
                taus.append(float(tau))
                for k, v in rate.items():
                    acc.setdefault(k, []).append(v)
                for k, v in err.items():
                    errs.setdefault(k, []).append(v)
            folds[fold] = {"tau": taus, "cells": acc,
                           "rep": {k: d.boot_rate(k, np.mean(v, 0), CZ, CF) for k, v in errs.items()}}
            print(f"  {name:12s} {fold:22s} done", flush=True)
        c = lambda fold, cell: np.array(folds[fold]["cells"][cell])          # per-seed values
        b = lambda fold, cell: folds[fold]["rep"][cell]                      # bootstrap replicates
        wo = lambda g: f"without_{g}"
        per_fold = {}
        for g in G:
            f = wo(g)
            per_fold[g] = {
                "bal": st((c(f, g + "/c0") + c(f, "human_fleurs/c0")) / 2),
                "bal_ci": ci((b(f, g + "/c0") + b(f, "human_fleurs/c0")) / 2),
                "miss_z": st(c(f, g + "/c0")), "miss_z_ci": ci(b(f, g + "/c0")),
                "fa_f": st(c(f, "human_fleurs/c0")), "fa_f_ci": ci(b(f, "human_fleurs/c0")),
                "fa_z": st(c(f, "human/c0")), "miss_f": st(c(f, g + "_fleurs/c0")),
                "bal_ff": st((c(f, g + "_fleurs/c0") + c(f, "human_fleurs/c0")) / 2),
                "bal_zz": st((c(f, g + "/c0") + c(f, "human/c0")) / 2),
                "bal_within": st((c(f, g + "/c0") + c(f, "human/c0") + c(f, g + "_fleurs/c0") + c(f, "human_fleurs/c0")) / 4),
                "bal_within_ci": ci((b(f, g + "/c0") + b(f, "human/c0") + b(f, g + "_fleurs/c0") + b(f, "human_fleurs/c0")) / 4),
                "corpus_auroc": st(c(f, "corpus_auroc")),
                "eer_z": st(c(f, "eer_z/" + g)), "eer_f": st(c(f, "eer_f/" + g)),
                "miss_by_rendering": {rd: st(c(f, f"{g}/{rd}")) for rd in REND}}
        mean_g = lambda fn: np.mean([fn(g) for g in G], 0)
        rep_board = mean_g(lambda g: (b(wo(g), g + "/c0") + b(wo(g), "human_fleurs/c0")) / 2)
        REP[name] = rep_board
        bal_seed = np.stack([(c(wo(g), g + "/c0") + c(wo(g), "human_fleurs/c0")) / 2 for g in G])   # [generator, seed]
        within = lambda x, g: (x(wo(g), g + "/c0") + x(wo(g), "human/c0") + x(wo(g), g + "_fleurs/c0") + x(wo(g), "human_fleurs/c0")) / 4
        REPW[name] = mean_g(lambda g: within(b, g))
        w_seed = np.stack([within(c, g) for g in G])
        board = {
            "rank_within": st(w_seed.mean(0)), "rank_within_ci": ci(REPW[name]),
            "worst_within": {"mean": float(w_seed.mean(1).max()), "generator": G[int(w_seed.mean(1).argmax())]},
            "corpus_auroc": st(mean_g(lambda g: c(wo(g), "corpus_auroc"))),
            "rank_value": st(bal_seed.mean(0)), "rank_value_ci": ci(rep_board),
            "worst": {"mean": float(bal_seed.mean(1).max()), "generator": G[int(bal_seed.mean(1).argmax())]},
            "mean_miss_z": st(mean_g(lambda g: c(wo(g), g + "/c0"))),
            "mean_fa_f": st(mean_g(lambda g: c(wo(g), "human_fleurs/c0"))),
            "mean_fa_z": st(mean_g(lambda g: c(wo(g), "human/c0"))),
            # the 2 x 2 grid: generator seen / new  x  corpus seen / new
            "grid": {
                "gen_new_corpus_new": st(mean_g(lambda g: (c(wo(g), g + "_fleurs/c0") + c(wo(g), "human_fleurs/c0")) / 2)),
                "gen_new_corpus_seen": st(mean_g(lambda g: (c(wo(g), g + "/c0") + c(wo(g), "human/c0")) / 2)),
                "gen_seen_corpus_new": st((mean_g(lambda g: c("all", g + "_fleurs/c0")) + c("all", "human_fleurs/c0")) / 2),
                "gen_seen_corpus_seen": st((mean_g(lambda g: c("all", g + "/c0")) + c("all", "human/c0")) / 2)}}
        real_cells = sorted(k for k in folds["all"]["cells"] if k.startswith("human"))
        proc = {"fa_logo_mean": {k: st(mean_g(lambda g: c(wo(g), k))) for k in real_cells},
                "fa_all": {k: st(c("all", k)) for k in real_cells},
                "heldout_miss": {rd: st(mean_g(lambda g: c(wo(g), f"{g}/{rd}"))) for rd in REND}}
        R[name] = {"label": LABEL[name], "arm": arm, "seeds": seeds, "board": board, "per_generator": per_fold,
                   "processing": proc, "folds": {f: {"tau": v["tau"], "cells": v["cells"]} for f, v in folds.items()}}

    names = list(R)
    diff = {f"{x} - {y}": ci(REP[x] - REP[y]) for i, x in enumerate(names) for y in names[i + 1:]}
    diff_w = {f"{x} - {y}": ci(REPW[x] - REPW[y]) for i, x in enumerate(names) for y in names[i + 1:]}
    L = []
    P = lambda s="": L.append(s)
    m = lambda s: f"{s['mean']:5.1f}"
    mr = lambda s: f"{s['mean']:5.1f} ({s['min']:.1f}-{s['max']:.1f})"
    P(f"{'SMOKE: dev rows, one seed. NOT A RESULT' if a.smoke else 'eval'}; values in %, mean over seeds; threshold rule R1; "
      f"95% interval from {a.n_boot} bootstrap draws (Zeroth speakers, FLEURS sentences)")
    P("\n=== LEADERBOARD (within-corpus): rank value = mean over held-out generators of (Bal_ZZ + Bal_FF) / 2 ===")
    P("    Bal_ZZ = (held-out miss + false alarm) / 2 inside Zeroth (corpus seen),  Bal_FF = the same inside FLEURS (corpus new)")
    P(f"{'system':42s}{'rank value':>11s}{'95% interval':>16s}{'seeds':>14s}{'worst':>7s}{'':16s}{'corpus seen':>12s}{'corpus new':>11s}{'corpus AUROC':>13s}")
    P(f"{'constant output / corpus-only / random *':42s}{50.0:11.1f}{'':>16s}{'':>14s}{'':>7s}{'':16s}{50.0:12.1f}{50.0:11.1f}")
    for n in sorted(names, key=lambda n: (n not in RANKED, R[n]["board"]["rank_within"]["mean"])):
        bd = R[n]["board"]
        rv = bd["rank_within"]
        P(f"{LABEL[n] + mark(n):42s}{rv['mean']:11.1f}{'[%.1f, %.1f]' % tuple(bd['rank_within_ci']):>16s}"
          f"{'%.1f-%.1f' % (rv['min'], rv['max']):>14s}{bd['worst_within']['mean']:7.1f} {bd['worst_within']['generator']:15s}"
          f"{m(bd['grid']['gen_new_corpus_seen']):>12s}{m(bd['grid']['gen_new_corpus_new']):>11s}{m(bd['corpus_auroc']):>13s}")
    P("*  by definition: same answer for every file, a system that only tells the corpora apart, or random scores")
    P("** reference rows, not ranked: FLEURS dev was used for training and for the threshold")
    if any(n in REF_PRE for n in names):
        P("++ reference rows, not ranked: public model NII AntiDeepfake MMS-300M (unofficial port). Its training data contains FLEURS")
        P("   real speech and Korean data, so for these rows the column 'corpus new' is not a new corpus (docs/EVAL_PLAN_EXT.md)")
    P("corpus AUROC: Zeroth real vs FLEURS real by the detection score; 50 = no offset, 100 = FLEURS real scores higher (more 'generated')")
    P("\n=== 95% interval of the difference in the within-corpus rank value (same bootstrap draws) ===")
    for k, v in diff_w.items():
        P(f"   {k:28s}[{v[0]:6.1f}, {v[1]:6.1f}]")
    P("\n=== value planned first (kept for the record; flawed, see the change log of docs/EVAL_PLAN_BOARD.md) ===")
    P("    Bal(g) = (held-out miss in the Zeroth condition + false alarm on FLEURS real) / 2, mean over the held-out generators")
    P("    a system that only tells the corpora apart (Zeroth -> fake, FLEURS -> real) would score 0 here")
    P(f"{'system':42s}{'rank value':>11s}{'95% interval':>16s}{'seeds':>14s}{'worst':>7s}{'':16s}{'mean miss':>10s}{'FA FLEURS':>10s}{'FA Zeroth':>10s}")
    P(f"{'constant output (reference, by definition)':42s}{50.0:11.1f}")
    for n in sorted(names, key=lambda n: (n not in RANKED, R[n]["board"]["rank_value"]["mean"])):
        bd = R[n]["board"]
        rv = bd["rank_value"]
        P(f"{LABEL[n] + mark(n):42s}{rv['mean']:11.1f}{'[%.1f, %.1f]' % tuple(bd['rank_value_ci']):>16s}"
          f"{'%.1f-%.1f' % (rv['min'], rv['max']):>14s}{bd['worst']['mean']:7.1f} {bd['worst']['generator']:15s}"
          f"{m(bd['mean_miss_z']):>10s}{m(bd['mean_fa_f']):>10s}{m(bd['mean_fa_z']):>10s}")
    P("** and ++: reference rows, not ranked")
    P("\n=== 2 x 2 grid: balanced error (miss + false alarm) / 2 by what is new at test time ===")
    P(f"{'system':42s}{'gen seen, corpus seen':>24s}{'gen NEW, corpus seen':>24s}{'gen seen, corpus NEW':>24s}{'gen NEW, corpus NEW':>24s}")
    for n in names:
        g_ = R[n]["board"]["grid"]
        P(f"{LABEL[n]:42s}" + "".join(f"{m(g_[k]):>24s}" for k in ["gen_seen_corpus_seen", "gen_new_corpus_seen", "gen_seen_corpus_new", "gen_new_corpus_new"]))
    P("\n=== per held-out generator: within-corpus Bal [95% interval] | Zeroth: miss / FA | FLEURS: miss / FA | EER Zeroth / FLEURS | value planned first ===")
    for n in names:
        P(LABEL[n])
        for g in G:
            v = R[n]["per_generator"][g]
            P(f"   {g:14s}{v['bal_within']['mean']:6.1f} {'[%.1f, %.1f]' % tuple(v['bal_within_ci']):>14s} |{m(v['miss_z']):>7s} /{m(v['fa_z']):>6s} |"
              f"{m(v['miss_f']):>7s} /{m(v['fa_f']):>6s} |{m(v['eer_z']):>7s} /{m(v['eer_f']):>6s} |{v['bal']['mean']:6.1f}")
    P("\n=== real speech by processing: false alarm, mean over the five leave-one-out models | model trained on all five ===")
    for n in names:
        P(LABEL[n])
        pr = R[n]["processing"]
        for k in pr["fa_all"]:
            P(f"   {k:26s}{mr(pr['fa_logo_mean'][k]):>24s} |{mr(pr['fa_all'][k]):>24s}")
        P("   held-out generator, miss by processing: " + "  ".join(f"{rd} {m(pr['heldout_miss'][rd])}" for rd in REND))
    if not a.smoke:                                   # the new scorer must reproduce the published files
        P("\n=== check against existing result files: largest |difference| of seed means, in %p ===")
        for n, fn, kind in [("b1", "logo_eval.json", "logo"), ("b2", "logo_ft_eval.json", "logo"),
                            ("b1_C", "two_corpus_eval.json", "2c"), ("b2_C", "two_corpus_ft_eval.json", "2c")]:
            if n not in R:
                continue
            old, worst = json.load(open(os.path.join(ROOT, "results", fn), encoding="utf-8"))["folds"], 0.0
            for fold, _ in d.folds:
                mine = R[n]["folds"][fold]["cells"]
                if kind == "logo":
                    pairs = [(np.mean(v), np.mean(mine[k])) for k, v in old[fold]["eer_on_seen"].items()]
                else:
                    o = old[f"{fold}|C"]
                    pairs = [(o["FA_zeroth"]["mean"], np.mean(mine["human/c0"])), (o["FA_fleurs"]["mean"], np.mean(mine["human_fleurs/c0"]))]
                    pairs += [(o[f"miss_zeroth_{g}"]["mean"], np.mean(mine[g + "/c0"])) for g in G]
                    pairs += [(o[f"miss_fleurs_{g}"]["mean"], np.mean(mine[g + "_fleurs/c0"])) for g in G]
                worst = max(worst, max(abs(x - y) for x, y in pairs))
            P(f"   {n:6s} vs {fn:26s}{worst:.3f}")
    print("\n".join(L))
    tag = "smoke" if a.smoke else "eval"
    json.dump({"plan": "docs/EVAL_PLAN_BOARD.md", "split": d.ms, "rule": "eer_on_seen", "generators": G, "n_boot": a.n_boot,
               "constant_output": 50.0, "corpus_only_system": {"rank_within": 50.0, "rank_value": 0.0},
               "ranked": [n for n in names if n in RANKED], "systems": R, "diff_ci_within": diff_w, "diff_ci": diff},
              open(os.path.join(ROOT, "results", f"board_{tag}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(ROOT, "results", f"board_{tag}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> results/board_{tag}.json, results/board_{tag}.txt")


if __name__ == "__main__":
    main()
