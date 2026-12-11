"""Collect every number that the page, the README and the slides show into results/summary.json.

Nothing is computed here that is not already in results/*.json or the protocol files; this is the
single place where report numbers are read, so a number in a report can be traced to its file.

  python scripts/collect_summary.py --data_dir kdf_data
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import read_csv  # noqa: E402

GENS = ["knnvc", "openvoice_v2", "xtts_v2", "mms_tts_kor", "qwen3_tts"]
R1, R2 = "eer_on_seen", "anchored_real+rendered"
m = lambda v: float(np.mean(v))


def load(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def logo(name, GENS=GENS):
    d = load(name)
    f, ci = d["folds"], d["bootstrap_ci"]
    out = {"held_out": {}, "all": {}}
    for g in GENS:
        r = f[f"without_{g}"]
        out["held_out"][g] = {
            "miss_R1": m(r[R1][g + "/c0"]), "miss_R1_min": min(r[R1][g + "/c0"]), "miss_R1_max": max(r[R1][g + "/c0"]),
            "miss_R1_ci": ci[f"without_{g}"][R1][g + "/c0"], "miss_R2": m(r[R2][g + "/c0"]), "eer": m(r["eer"][g]),
            "fa_zeroth_R1": m(r[R1]["human/c0"]), "fa_zeroth_vocos_R1": m(r[R1]["human/vocos"]),
            "fa_fleurs_R1": m(r[R1]["human_fleurs/c0"]), "miss_when_trained_R1": m(f["all"][R1][g + "/c0"])}
    for rule, key in [(R1, "R1"), (R2, "R2")]:
        v = [m(f[f"without_{g}"][rule][g + "/c0"]) for g in GENS]
        out[f"mean_miss_{key}"], out[f"worst_miss_{key}"] = m(v), max(v)
    if "qwen3_tts" not in GENS:
        return out
    out["all"] = {"fa_zeroth_R1": m(f["all"][R1]["human/c0"]), "fa_fleurs_R1": m(f["all"][R1]["human_fleurs/c0"]),
                  "fa_zeroth_mulaw_R1": m(f["all"][R1]["human/mulaw"]), "fa_zeroth_vocos_R1": m(f["all"][R1]["human/vocos"]),
                  "fa_zeroth_bigvgan_R1": m(f["all"][R1]["human/bigvgan"]),
                  "miss_R1": {g: m(f["all"][R1][g + "/c0"]) for g in GENS}, "eer": {g: m(f["all"]["eer"][g]) for g in GENS}}
    return out


def two_corpus(name):
    f = load(name)["folds"]
    out = {"all": {}, "held_out": {}}
    for arm in "ABC":
        r = f[f"all|{arm}"]
        mi = [r[f"miss_fleurs_{g}"]["mean"] for g in GENS]
        out["all"][arm] = {"fa_zeroth": r["FA_zeroth"]["mean"], "fa_fleurs": r["FA_fleurs"]["mean"],
                           "miss_fleurs": {g: r[f"miss_fleurs_{g}"]["mean"] for g in GENS},
                           "eer_fleurs": {g: r[f"eer_fleurs_{g}"]["mean"] for g in GENS},
                           "miss_zeroth": {g: r[f"miss_zeroth_{g}"]["mean"] for g in GENS},
                           "mean_miss_fleurs": m(mi), "worst_miss_fleurs": max(mi)}
        out["held_out"][arm] = {g: {k: f[f"without_{g}|{arm}"][k2]["mean"] for k, k2 in [
            ("fa_zeroth", "FA_zeroth"), ("fa_fleurs", "FA_fleurs"), ("miss_zeroth", f"miss_zeroth_{g}"),
            ("eer_zeroth", f"eer_zeroth_{g}"), ("miss_fleurs", f"miss_fleurs_{g}"), ("eer_fleurs", f"eer_fleurs_{g}")]}
            | {"miss_fleurs_min": f[f"without_{g}|{arm}"][f"miss_fleurs_{g}"]["min"],
               "miss_fleurs_max": f[f"without_{g}|{arm}"][f"miss_fleurs_{g}"]["max"]} for g in GENS}
    return out


def board():
    """Unified leaderboard, scripts/run_board.py (docs/EVAL_PLAN_BOARD.md)."""
    d = load("board_eval.json")
    out = {"plan": d["plan"], "constant_output": d["constant_output"], "ranked": d["ranked"], "systems": {},
           "diff_ci_within": d["diff_ci_within"]}
    for n, s in d["systems"].items():
        b, pg = s["board"], s["per_generator"]
        out["systems"][n] = {
            "label": s["label"], "ranked": n in d["ranked"],
            "rank_within": b["rank_within"], "rank_within_ci": b["rank_within_ci"], "worst_within": b["worst_within"],
            "corpus_seen": b["grid"]["gen_new_corpus_seen"]["mean"], "corpus_new": b["grid"]["gen_new_corpus_new"]["mean"],
            "grid": {k: v["mean"] for k, v in b["grid"].items()}, "corpus_auroc": b["corpus_auroc"]["mean"],
            "planned_rank_value": b["rank_value"]["mean"], "planned_rank_value_ci": b["rank_value_ci"],
            "mean_eer_z": m([pg[g]["eer_z"]["mean"] for g in GENS]), "mean_eer_f": m([pg[g]["eer_f"]["mean"] for g in GENS]),
            "per_generator": {g: {k: pg[g][k]["mean"] for k in ["bal_within", "miss_z", "fa_z", "miss_f", "fa_f", "eer_z", "eer_f"]}
                              | {"bal_within_ci": pg[g]["bal_within_ci"]} for g in GENS},
            "fa_by_processing_logo": {k: v["mean"] for k, v in s["processing"]["fa_logo_mean"].items()},
            "fa_by_processing_all": {k: v["mean"] for k, v in s["processing"]["fa_all"].items()},
            "heldout_miss_by_processing": {k: v["mean"] for k, v in s["processing"]["heldout_miss"].items()}}
    return out


def reject():
    """Reject scores on top of B1, scripts/run_reject.py."""
    d = load("reject_eval.json")
    keep = ["auroc_known_vs/new_fake", "auroc_known_vs/fleurs_real", "auroc_fleurs_real_vs_new_fake", "reject/known",
            "reject/new_fake", "reject/fleurs_real", "pass/new_fake", "fake/new_fake", "pass/fleurs_real", "fake/fleurs_real",
            "bal_within_plain", "bal_within_combined",
            "reject/new_fake_fleurs", "reject/fleurs_known_fake", "pass/new_fake_fleurs", "fake/new_fake_fleurs"]   # same-corpus comparison
    return {"settings": {"shrink": d["shrink"], "k": d["k"], "q": d["q"]}, "summary": d["summary"],
            "per_generator": {name: {f[len("without_"):]: {k: m(r[k]) for k in keep} for f, r in folds.items() if f != "all"}
                              for name, folds in d["scores"].items()}}


def board_predictions(S):
    """Verdicts of the predictions P1-P4 of docs/EVAL_PLAN_BOARD.md section 6, judged as LOG (16) did:
    with the rank value as first defined (planned_rank_value), main subset setting, leave-one-out folds."""
    B, sub, rj = S["board"]["systems"], S["subsets"]["by_k_and_qwen"]["full"], S["reject"]
    eers = lambda name: [B[name]["per_generator"][g]["eer_z"] for g in GENS]
    P = {}
    v = {name: B[name]["planned_rank_value"] for name in ("aasist_asis", "aasist_cal")}
    P["P1a"] = {"holds": all(40 <= x <= 60 for x in v.values()), "values": v}
    P["P1b"] = {"holds": sum(x >= 25 for x in eers("aasist_cal")) >= 4, "values": eers("aasist_cal")}
    P["P2a"] = {"holds": B["b0"]["planned_rank_value"] >= 35, "values": B["b0"]["planned_rank_value"]}
    P["P2b"] = {"holds": sum(x >= 25 for x in eers("b0")) >= 4, "values": eers("b0")}
    d = [sub[f"k{k}_with_qwen"]["fa_f"] - sub[f"k{k}_without_qwen"]["fa_f"] for k in (1, 2, 3, 4)]
    P["P3a"] = {"holds": all(x >= 30 for x in d), "values": d}
    mo = [sub[f"k{k}_without_qwen"]["miss_z_others_unseen"] for k in (1, 2, 3)]
    P["P3b"] = {"holds": mo[0] > mo[1] > mo[2], "values": mo}
    mq = [sub[f"k{k}_without_qwen"]["miss_z_qwen_unseen"] for k in (1, 2, 3, 4)]
    P["P3c"] = {"holds": all(x >= 90 for x in mq), "values": mq}
    au = {s_: [rj["per_generator"][s_][g]["auroc_known_vs/fleurs_real"] for g in GENS] for s_ in ("maha", "knn")}
    P["P4a"] = {"holds": all(x >= 90 for s_ in au for x in au[s_]), "values": au}
    aq = {s_: rj["per_generator"][s_]["qwen3_tts"]["auroc_known_vs/new_fake"] for s_ in ("maha", "knn", "conf")}
    P["P4b"] = {"holds": all(x <= 70 for x in aq.values()), "values": aq}
    gain = {s_: rj["summary"][s_]["rank_value_plain"] - rj["summary"][s_]["rank_value_combined"] for s_ in ("maha", "knn", "conf")}
    P["P4c"] = {"holds": all(x < 5 for x in gain.values()), "values": gain}
    return P


def max_abs_diff(x, y):
    """Largest |difference| between the numbers of two nested json values with the same shape."""
    if isinstance(x, dict):
        assert set(x) == set(y), (sorted(set(x) ^ set(y)))
        return max([max_abs_diff(x[k], y[k]) for k in x] or [0.0])
    if isinstance(x, list):
        assert len(x) == len(y)
        return max([max_abs_diff(u, v) for u, v in zip(x, y)] or [0.0])
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return abs(x - y)
    assert x == y, (x, y)
    return 0.0


def ext():
    """Extra real corpora and the public-detector reference rows (docs/EVAL_PLAN_EXT.md):
    scripts/run_ext.py, data/add_ext_real.py, and the verdicts of the predictions P5-P9."""
    d, data, b = load("ext_eval.json"), load("ext_data.json"), load("board_eval.json")["systems"]
    X = ["human_slr97", "human_minds14"]
    mean = lambda dct: {k: v["mean"] for k, v in dct.items()}
    out = {"plan": d["plan"], "n_files": d["n_files"], "rooms": d["rooms"], "subs": d["subs"],
           "data": {c: {k: v[k] for k in ["files", "kept", "dropped_speech_shorter_than_crop", "sample_rate", "subtype",
                                          "duration_total_min", "duration_s", "by_cond", "by_sub", "stat_median", "listen"]}
                    for c, v in data["corpora"].items()},
           "data_reference": data["reference"],
           "systems": {n: {"label": s["label"], "fa_logo": mean(s["fa_logo"]), "fa_logo_ci": s["fa_logo_ci"],
                           "fa_all": mean(s["fa_all"]), "fa_all_ci": s["fa_all_ci"], "corpus_auroc_logo": mean(s["corpus_auroc_logo"]),
                           "fa_room_logo": mean(s["fa_room_logo"]), "fa_room_all": mean(s["fa_room_all"]),
                           "fa_sub_logo": mean(s["fa_sub_logo"]),
                           "fa_by_fold": {f: mean(v) for f, v in s["fa_by_fold"].items()}} for n, s in d["systems"].items()},
           "b1_subsets": d["b1_subsets"]["by_k_and_qwen"], "b1_single_generator": d["b1_subsets"]["single_generator"],
           "reject": d["reject"]["logo_mean"]}
    S, sub = d["systems"], d["b1_subsets"]["by_k_and_qwen"]
    fa = lambda n, c: S[n]["fa_logo"][c]["mean"]
    rw = lambda n: b[n]["board"]["rank_within"]["mean"]
    gap = {c: {k: sub[f"k{k}_with_qwen"][c] - sub[f"k{k}_without_qwen"][c] for k in range(1, 5)} for c in X}
    wo = {c: {k: sub[f"k{k}_without_qwen"][c] for k in range(1, 5)} for c in X}
    pg = b["nii_asis"]["per_generator"]
    eer_z, eer_f = {g: pg[g]["eer_z"]["mean"] for g in GENS}, {g: pg[g]["eer_f"]["mean"] for g in GENS}
    fa0 = {k: b["nii_asis"]["processing"]["fa_all"][c]["mean"] for k, c in [("zeroth", "human/c0"), ("fleurs", "human_fleurs/c0")]}
    q_miss = b["b3"]["per_generator"]["qwen3_tts"]["miss_z"]["mean"]
    out["predictions"] = {
        "P5": {"values": {c: fa("b1", c) for c in X}, "holds": all(fa("b1", c) >= 30 for c in X)},
        "P6a": {"values": gap, "holds": all(v >= 30 for c in X for v in gap[c].values())},
        "P6b": {"values": wo, "holds": all(v <= 10 for c in X for v in wo[c].values())},
        "P7a": {"values": eer_z, "holds": sum(v <= 15 for v in eer_z.values()) >= 3},
        "P7b": {"values": {"zeroth": eer_z, "fleurs": eer_f}, "holds": max(eer_z, key=eer_z.get) == "qwen3_tts",
                "holds_in_fleurs_condition": max(eer_f, key=eer_f.get) == "qwen3_tts"},
        "P7c": {"values": fa0, "holds": all(v <= 10 for v in fa0.values())},
        "P7d": {"values": {"nii_cal": rw("nii_cal"), "b1": rw("b1")}, "holds": rw("nii_cal") < rw("b1")},
        "P7e": {"values": {c: {"nii_asis": fa("nii_asis", c), "b1": fa("b1", c)} for c in X},
                "holds": all(fa("nii_asis", c) < fa("b1", c) for c in X)},
        "P8a": {"values": {"b3": rw("b3"), "b1": rw("b1")}, "holds": rw("b3") < rw("b1")},
        "P8b": {"values": {"b3_miss_heldout_qwen_zeroth": q_miss}, "holds": q_miss >= 50},
        "P9": {"values": {c: {"b1_C": fa("b1_C", c), "b1": fa("b1", c)} for c in X},
               "holds": all(fa("b1_C", c) < fa("b1", c) for c in X) and any(fa("b1_C", c) >= 20 for c in X)}}
    prev = load("board_eval_prev.json")["systems"]           # the board before the reference rows were added
    out["board_rows_unchanged"] = {n: max_abs_diff(prev[n], b[n]) for n in prev}
    return out


def sub_diff(x, y):
    """Largest |difference| over every value of x; y must hold all of x and may hold more keys."""
    if isinstance(x, dict):
        return max([sub_diff(v, y[k]) for k, v in x.items()] or [0.0])
    if isinstance(x, list):
        assert len(x) == len(y)
        return max([sub_diff(u, v) for u, v in zip(x, y)] or [0.0])
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return abs(x - y)
    assert x == y, (x, y)
    return 0.0


def reverb():
    """Reverberation hypothesis (docs/EVAL_PLAN_REVERB.md): scripts/run_reverb.py (rates, changes, verdicts RV1-RV9),
    data/add_reverb.py (verification of the renderings) and the shortcut check of the new cells."""
    d, data = load("reverb_eval.json"), load("reverb_data.json")
    low = lambda v: {"stat": min(v, key=v.get), "eer": min(v.values())}
    return {"plan": d["plan"], "renderings": data["renderings"], "n_files": d["n_files"], "n_rendered_files": data["n_files"],
            "data": {k: data[k] for k in ["c0_rebuild_max_abs_diff", "c0_rebuild_limit", "rir", "noise", "difference_to_source", "listen"]},
            "shortcut": {rd: {c: low(v) for c, v in load(f"shortcut_reverb_{rd}.json")["eer_percent"].items()} for rd in d["renderings"][1:]},
            "pause_floor_db": {g: {rd: x["median"] for rd, x in v.items()} for g, v in load("reverb_floor.json")["cells"].items()},
            "systems": {n: {"label": s["label"], "change": s["change"], "eer": s["eer"],
                            "rate": {view: {g: {rd: {"mean": x["mean"], "ci": x["ci"]} for rd, x in v.items()} for g, v in gv.items()}
                                     for view, gv in s["rate"].items()}} for n, s in d["systems"].items()},
            "b1_subsets": {"by_qwen": d["b1_subsets"]["by_qwen"], "single_generator": d["b1_subsets"]["single_generator"],
                           "miss_by_qwen": d["b1_subsets"]["miss_by_qwen"]},
            # descriptive, added after the first scoring: every model on its own, error rate and median of (score - threshold)
            "by_fold": {n: {"rate": s["rate_by_fold"], "margin_median": s["margin_median_by_fold"]} for n, s in d["systems"].items()},
            "rerun_max_abs_diff_to_first_scoring": sub_diff(load("reverb_eval_run1.json"), d),
            "reject": d["reject"]["mean"], "predictions": d["predictions"]}


def room():
    """Room re-check of the reverberation result (docs/EVAL_PLAN_ROOM.md): image-source rooms, scripts/run_reverb.py --set room
    (verdicts RM1-RM8), data/add_room.py (verification of the renderings) and the shortcut check of the new cells."""
    d, data = load("room_eval.json"), load("room_data.json")
    low = lambda v: {"stat": min(v, key=v.get), "eer": min(v.values())}
    return {"plan": d["plan"], "renderings": d["renderings"][1:], "n_files": d["n_files"], "n_rendered_files": data["n_files"],
            "data": {k: data[k] for k in ["c0_rebuild_max_abs_diff", "c0_rebuild_limit", "rooms", "difference_to_source", "listen"]},
            "shortcut": {rd: {c: low(v) for c, v in load(f"shortcut_room_{rd}.json")["eer_percent"].items()} for rd in d["renderings"][1:]},
            "systems": {n: {"label": s["label"], "change": s["change"], "eer": s["eer"],
                            "rate": {view: {g: {rd: {"mean": x["mean"], "ci": x["ci"]} for rd, x in v.items()} for g, v in gv.items()}
                                     for view, gv in s["rate"].items()}} for n, s in d["systems"].items()},
            "b1_subsets": {"by_qwen": d["b1_subsets"]["by_qwen"], "single_generator": d["b1_subsets"]["single_generator"],
                           "miss_by_qwen": d["b1_subsets"]["miss_by_qwen"]},
            "by_fold": {n: {"rate": s["rate_by_fold"], "margin_median": s["margin_median_by_fold"]} for n, s in d["systems"].items()},
            "reject": d["reject"]["mean"], "predictions": d["predictions"]}


def aug():
    """Training-time augmentation (docs/EVAL_PLAN_AUG.md): scripts/run_aug.py (B1 with reverberation / noise copies, verdicts AG1-AG8),
    data/add_aug.py (verification of the copies) and the shortcut check of the new dev cells."""
    d, data = load("aug_eval.json"), load("aug_data.json")
    low = lambda v: {"stat": min(v, key=v.get), "eer": min(v.values())}
    return {"plan": d["plan"], "renderings": d["renderings"], "n_files": d["n_files"], "n_copies": data["n_files"],
            "data": {k: data[k] for k in ["ranges", "c0_rebuild_max_abs_diff", "c0_rebuild_limit", "drawn", "max_abs_measured_minus_drawn",
                                          "difference_to_source", "listen"]},
            "shortcut_dev": {k: {c: low(v) for c, v in load(f"shortcut_aug_{k}.json")["eer_percent"].items()} for k in ["aug_r", "aug_n", "aug_rn"]},
            "systems": d["systems"], "predictions": d["predictions"],
            # plan section 8: two-corpus training with the same copies (scripts/run_aug.py --arms C)
            "two_corpus": {"n_copies_fleurs": load("aug_data_fleurs.json")["n_files"],
                           "shortcut_dev": {k: {c: low(v) for c, v in load(f"shortcut_aug_fleurs_{k}.json")["eer_percent"].items()} for k in ["aug_r", "aug_n", "aug_rn"]},
                           "systems": load("aug_c_eval.json")["systems"], "predictions": load("aug_c_eval.json")["predictions"]}}


def newgen():
    """Evaluation-only generators (docs/EVAL_PLAN_NEWGEN.md): scripts/run_newgen.py, the intelligibility and shortcut checks."""
    d = load("newgen_eval.json")
    cer = {"zeroth": load("intelligibility_newgen_eval.json")["systems"], "fleurs": load("intelligibility_newgen_fleurs_eval.json")["systems"]}
    sh = {"zeroth": load("shortcut_newgen_eval.json")["eer_percent"], "fleurs": load("shortcut_newgen_fleurs_eval.json")["eer_percent"]}
    ctl = ["lead_sil", "trail_sil", "rms", "dc"]
    low = lambda v: {"stat": min(v, key=v.get), "eer": min(v.values())}
    return {"plan": d["plan"], "generators": d["new_generators"], "not_run": d["not_run"], "seeds": d["seeds"],
            "n": {c: v["n"] for c, v in d["systems"]["b1"]["cells"].items()},
            "cer": {c: {g: {k: 100 * v[g][k] for k in ("cer_mean", "cer_median", "share_cer_over_0.3")} | {"n": v[g]["n"]} for g in v} for c, v in cer.items()},
            "shortcut": {c: {g.split("/")[0]: {"lowest": low(v[g]), "controlled_min": min(v[g][k] for k in ctl)} for g in v} for c, v in sh.items()},
            "systems": {n: {"label": v["label"], "cells": {c: {"miss": x["miss"]["mean"], "miss_ci": x["miss_ci"], "fa_real": x["fa_real"]["mean"],
                                                               "balanced": x["balanced"]["mean"], "eer": x["eer"]["mean"], "min_dcf": x["min_dcf"]["mean"]}
                                                           for c, x in v["cells"].items()}} for n, v in d["systems"].items()},
            "reject_settings": d["reject"]["settings"], "reject": d["reject"]["scores"], "predictions": d["predictions"]}


def x1fake():
    """Fakes made from the recordings of the X1 speaker (docs/EVAL_PLAN_X1FAKE.md): scripts/run_x1fake.py, the generation
    checks (data/verify_x1_fakes.py, data/add_x1_fakes.py) and the shortcut check inside X1."""
    d = load("x1fake_eval.json")
    v = load("x1fake_verify_eval.json")["systems"]
    sh = load("shortcut_x1fake_eval.json")["eer_percent"]
    ctl = ["lead_sil", "trail_sil", "rms", "dc"]
    low = lambda x: {"stat": min(x, key=x.get), "eer": min(x.values())}
    pct = lambda s: {"n": s["files"], "planned": s["planned"], "shorter_than_crop": s["shorter_than_crop"], "seconds_mean": s["seconds_mean"],
                     "cer_mean": 100 * s["cer_mean"], "cer_median": 100 * s["cer_median"], "share_cer_over_0.5": 100 * s["share_cer_above_0.5"],
                     "cer_mean_by_room": {r: 100 * x for r, x in s["cer_mean_by_room"].items()}}
    return {**d, "data": load("x1fake_data.json"), "cer": {g: pct(x) for g, x in v.items()},
            "shortcut": {c.split("/")[0]: {"lowest": low(x), "controlled_min": min(x[k] for k in ctl), "all": x} for c, x in sh.items()}}


def aux():
    """Supplementary metrics, Bonferroni intervals and reject-score settings (docs/EVAL_PLAN_AUX.md)."""
    A, RS = load("board_aux_eval.json"), load("reject_sens_eval.json")
    sy, mc = A["systems"], A["comparisons"]
    x = lambda n, k, part="within": sy[n]["aux"][k][part]["mean"]
    worst_z = lambda n: max(GENS, key=lambda g: sy[n]["per_generator"][g]["z"]["min_dcf"]["mean"])
    pair = lambda a_, b_: mc[f"{a_} - {b_}"] if f"{a_} - {b_}" in mc else mc[f"{b_} - {a_}"]
    weak = ["aasist_asis", "aasist_cal", "b0"]
    pred = {
        "AX1": {"b1": x("b1", "min_dcf"), "b2": x("b2", "min_dcf"), "b1_seed_range": [sy["b1"]["aux"]["min_dcf"]["within"][k] for k in ("min", "max")],
                "b2_seed_range": [sy["b2"]["aux"]["min_dcf"]["within"][k] for k in ("min", "max")], "holds": x("b2", "min_dcf") < x("b1", "min_dcf")},
        "AX2": {"fleurs": {n: x(n, "dcf_r1", "fleurs") for n in ("b1", "b2")}, "zeroth": {n: x(n, "dcf_r1", "zeroth") for n in ("b1", "b2")},
                "holds": all(x(n, "dcf_r1", "fleurs") > 1.0 and x(n, "dcf_r1", "zeroth") <= 0.5 for n in ("b1", "b2"))},
        "AX3": {"fleurs": {n: x(n, "cllr", "fleurs") for n in ("b1", "b2")}, "holds": all(x(n, "cllr", "fleurs") > 1.0 for n in ("b1", "b2"))},
        "AX4": {"values": {n: x(n, "min_dcf") for n in weak}, "holds": all(x(n, "min_dcf") >= 0.9 for n in weak)},
        "AX5": {"worst_generator": {n: worst_z(n) for n in ("b1", "b2", "nii_asis")}, "holds": all(worst_z(n) == "qwen3_tts" for n in ("b1", "b2", "nii_asis"))},
        "MC1": {"b1 - b2": pair("b1", "b2")["ci_bonferroni"],
                "holds": pair("b1", "b2")["distinct_bonferroni"] and all(pair(a_, b_)["distinct_bonferroni"] for a_ in ("b1", "b2") for b_ in weak)},
        "MC2": {"vs_50": {n: mc[f"{n} vs 50"]["ci_bonferroni"] for n in weak},
                "holds": not any(pair(a_, b_)["distinct_bonferroni"] for i, a_ in enumerate(weak) for b_ in weak[i + 1:])
                and not any(mc[f"{n} vs 50"]["distinct_bonferroni"] for n in weak)}}
    pred.update(RS["predictions"])
    DS = load("reject_devsel_eval.json")
    pred.update(DS["predictions"])
    return {"plan": A["plan"], "beta": A["beta"], "n_boot": A["n_boot"], "n_comparisons": A["n_comparisons"],
            "systems": {n: {"label": v["label"], "ranked": v["ranked"], "rank_within": v["rank_within"]["mean"], **v["aux"],
                            "per_generator": v["per_generator"]} for n, v in sy.items()},
            "comparisons": mc, "n_distinct_95": sum(v["distinct_95"] for v in mc.values()),
            "n_distinct_bonferroni": sum(v["distinct_bonferroni"] for v in mc.values()),
            "not_distinct_bonferroni": [k for k, v in mc.items() if not v["distinct_bonferroni"]],
            "devsel": {"q": DS["q"], "selection_seed": DS["selection_seed"], "folds": DS["folds"]},
            "reject_grid": RS["grid"], "reject_settings": RS["settings"], "predictions": pred}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    a = ap.parse_args()
    D = os.path.join(ROOT, a.data_dir)
    S = {"generators": GENS}
    P = read_csv(os.path.join(D, "protocol.csv"))
    PF = read_csv(os.path.join(D, "protocol_fleurs.csv"))
    FK = read_csv(os.path.join(D, "protocol_fleurs_fake.csv"))
    S["data"] = {
        "files_total": len(P),
        "utts": {s: len({r["source_utt"] for r in P if r["split"] == s and r["system"] == "human"}) for s in ["train", "dev", "eval"]},
        "speakers": {s: len({r["speaker"] for r in P if r["split"] == s}) for s in ["train", "dev", "eval"]},
        "cells": {s: len({(r["system"], r["rendering"]) for r in P if r["split"] == s}) for s in ["train", "dev", "eval"]},
        "fleurs_real": {s: len([r for r in PF if r["split"] == s and r["rendering"] == "c0"]) for s in ["dev", "eval"]},
        "fleurs_fake": {s: dict(Counter(r["system"][:-7] for r in FK if r["split"] == s)) for s in ["dev", "eval"]},
        "eval_c0_files": len([r for r in P if r["split"] == "eval" and r["rendering"] == "c0"])}
    S["logo_frozen"], S["logo_ft"] = logo("logo_eval.json"), logo("logo_ft_eval.json")
    S["logo_frozen_4gen"] = logo("eval_4gen/logo_eval.json", GENS[:4])
    S["two_corpus_frozen"], S["two_corpus_ft"] = two_corpus("two_corpus_eval.json"), two_corpus("two_corpus_ft_eval.json")

    runs = load("logo_scaling_eval.json")["runs"]
    sc = {}
    for k in sorted({r["k"] for r in runs}):
        per = {g: {key: m([r[key] for r in runs if r["k"] == k and r["held"] == g])
                   for key in ["miss_eer_on_seen", "miss_anchored", "eer"]} for g in GENS}
        sc[str(k)] = {"per_generator": per, "n_fake": m([r["n_fake"] for r in runs if r["k"] == k]),
                      "mean_miss_R1": m([per[g]["miss_eer_on_seen"] for g in GENS]), "worst_miss_R1": max(per[g]["miss_eer_on_seen"] for g in GENS),
                      "mean_miss_R2": m([per[g]["miss_anchored"] for g in GENS]), "worst_miss_R2": max(per[g]["miss_anchored"] for g in GENS),
                      "mean_eer": m([per[g]["eer"] for g in GENS]), "worst_eer": max(per[g]["eer"] for g in GENS)}
    S["scaling"] = sc

    fam = load("family_eval.json")["folds"]
    S["family"] = {k: {"seen": v["seen"], "miss_R1": {g: m(v["miss_R1"][g]) for g in GENS}, "eer": {g: m(v["eer"][g]) for g in GENS},
                       "fa_fleurs_R1": m(v["fa_R1"]["human_fleurs/c0"]), "fa_zeroth_R1": m(v["fa_R1"]["human/c0"])} for k, v in fam.items()}

    sh, shf = load("shortcut_eval.json")["eer_percent"], load("shortcut_fleurs_fake_eval.json")["eer_percent"]
    low = lambda d: (lambda k: {"stat": k, "eer": d[k]})(min(d, key=d.get))
    S["shortcut"] = {"zeroth": {g: low(sh[g + "/c0"]) for g in GENS}, "fleurs": {g: low(shf[g + "_fleurs/c0"]) for g in GENS}}

    cer = {}
    for cond, files in [("zeroth", ["intelligibility_eval.json", "intelligibility_qwen_eval.json"]), ("fleurs", ["intelligibility_fleurs_eval.json"])]:
        cer[cond] = {}
        for fn in files:
            for name, v in load(fn)["systems"].items():
                cer[cond].setdefault(name, {"cer_mean": 100 * v["cer_mean"], "share_over_30": 100 * v["share_cer_over_0.3"], "n": v["n"]})
    S["cer"] = cer
    S["board"], S["reject"] = board(), reject()
    sub = load("subsets_eval.json")
    S["subsets"] = {"by_k_and_qwen": sub["summary"], "per_subset_full": sub["per_subset_full"]}
    S["board"]["predictions"] = board_predictions(S)
    S["ext"] = ext()
    S["reverb"] = reverb()
    S["room"] = room()
    S["aug"] = aug()
    S["aux"] = aux()
    S["newgen"] = newgen()
    S["wm"] = {**load("wm_check_eval.json"), "data": load("wm_data_eval.json")}      # watermark check, EVAL_PLAN_NEWGEN.md section 7
    S["b2_extra"] = load("b2_extra_eval.json")                                        # retrained B2 / B2-C, section 8
    S["newgen_folds"] = load("newgen_folds_eval.json")                               # new generators by training combination, section 9
    S["x1fake"] = x1fake()                                                           # fakes made from the X1 recordings, EVAL_PLAN_X1FAKE.md
    op = os.path.join(ROOT, "results", "summary.json")
    json.dump(S, open(op, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: S[k] for k in ["data", "cer", "shortcut"]}, indent=1)[:3500])
    print("->", op)


if __name__ == "__main__":
    main()
