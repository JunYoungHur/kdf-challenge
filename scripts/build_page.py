"""Build the challenge page (one self-contained HTML file) from results/summary.json.

Every number on the page is read from results/summary.json (scripts/collect_summary.py);
none is typed here, except the midterm numbers quoted from the midterm page itself.

  python scripts/collect_summary.py --data_dir kdf_data
  python scripts/build_page.py
"""
import csv
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.environ.get("KDF_SUMMARY") or os.path.join(ROOT, "results", "summary.json"), encoding="utf-8"))   # KDF_SUMMARY, KDF_PAGE_OUT: code checks only
REPO = "https://github.com/JunYoungHur/kdf-challenge"
V2 = REPO + "/tree/main"
GENS = S["generators"]
NAME = {"knnvc": "kNN-VC", "openvoice_v2": "OpenVoice v2", "xtts_v2": "XTTS-v2", "mms_tts_kor": "MMS-TTS", "qwen3_tts": "Qwen3-TTS"}
KIND = {"knnvc": "음성 변환", "openvoice_v2": "음성 변환", "xtts_v2": "TTS (음성 복제)", "mms_tts_kor": "TTS (단일 화자)", "qwen3_tts": "TTS (코덱 언어모델, 음성 복제)"}
LIC = {"knnvc": "MIT", "openvoice_v2": "MIT", "xtts_v2": "Coqui CPML (비상업)", "mms_tts_kor": "CC BY-NC 4.0", "qwen3_tts": "Apache 2.0"}
f = lambda x: f"{x:.1f}"
n = lambda x: f"{x:,}"
D, LF, LT, L4 = S["data"], S["logo_frozen"], S["logo_ft"], S["logo_frozen_4gen"]
TF, TT, SC, FAM, CER, SH = S["two_corpus_frozen"], S["two_corpus_ft"], S["scaling"], S["family"], S["cer"], S["shortcut"]


def table(head, rows, num_from=1, cls=None):
    th = "".join(f'<th{" class=num" if i >= num_from else ""}>{h}</th>' for i, h in enumerate(head))
    body = ""
    for i, r in enumerate(rows):
        tr = f' class="{cls[i]}"' if cls and cls[i] else ""
        body += f"<tr{tr}>" + "".join(f'<td{" class=num" if j >= num_from else ""}>{c}</td>' for j, c in enumerate(r)) + "</tr>\n"
    return f'<div class="tbl"><table><thead><tr>{th}</tr></thead><tbody>\n{body}</tbody></table></div>'


def bars():
    """Mean and worst held-out miss rate against the number of training generators (R1)."""
    W, H, x0, y0, h = 720, 300, 60, 250, 200
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="학습 생성기 수에 따른 뺀 생성기의 평균과 최악 미탐지율">']
    for t in [0, 25, 50, 75, 100]:
        y = y0 - h * t / 100
        out.append(f'<line x1="{x0}" y1="{y}" x2="{W - 20}" y2="{y}" stroke="var(--rule)" stroke-width="1"/>'
                   f'<text x="{x0 - 8}" y="{y + 4}" text-anchor="end" class="svg-small">{t}%</text>')
    for i, k in enumerate(sorted(SC, key=int)):
        cx = x0 + 80 + i * 155
        for j, (key, col, lab) in enumerate([("mean_miss_R1", "var(--real)", "평균"), ("worst_miss_R1", "var(--fake)", "최악")]):
            v = SC[k][key]
            x = cx - 44 + j * 46
            out.append(f'<rect x="{x}" y="{y0 - h * v / 100}" width="40" height="{h * v / 100}" fill="{col}" rx="2"/>'
                       f'<text x="{x + 20}" y="{y0 - h * v / 100 - 6}" text-anchor="middle" class="svg-small">{f(v)}</text>')
        out.append(f'<text x="{cx}" y="{y0 + 20}" text-anchor="middle" class="svg-text">학습 생성기 {k}개</text>')
    out.append(f'<rect x="{x0 + 10}" y="12" width="12" height="12" fill="var(--real)"/><text x="{x0 + 28}" y="23" class="svg-small">뺀 생성기 5종의 평균 미탐지율</text>'
               f'<rect x="{x0 + 250}" y="12" width="12" height="12" fill="var(--fake)"/><text x="{x0 + 268}" y="23" class="svg-small">가장 나쁜 생성기의 미탐지율</text></svg>')
    return "".join(out)


ho = lambda L, g, k: L["held_out"][g][k]
rows_logo = [[NAME[g], f(ho(LF, g, "miss_R1")), f"{f(ho(LF, g, 'miss_R1_ci')[0])}~{f(ho(LF, g, 'miss_R1_ci')[1])}", f(ho(LF, g, "eer")),
              f(ho(LF, g, "fa_fleurs_R1")), f(ho(LT, g, "miss_R1")), f"{f(ho(LT, g, 'miss_R1_ci')[0])}~{f(ho(LT, g, 'miss_R1_ci')[1])}",
              f(ho(LT, g, "eer")), f(ho(LT, g, "fa_fleurs_R1"))] for g in GENS]
lb1 = [["B2 XLS-R 미세 조정", f(LT["worst_miss_R1"]), f(LT["mean_miss_R1"]), f(max(ho(LT, g, "eer") for g in GENS)), f(LT["all"]["fa_zeroth_R1"]), f(LT["all"]["fa_fleurs_R1"])],
       ["B1 XLS-R 고정 특징 + 로지스틱 회귀", f(LF["worst_miss_R1"]), f(LF["mean_miss_R1"]), f(max(ho(LF, g, "eer") for g in GENS)), f(LF["all"]["fa_zeroth_R1"]), f(LF["all"]["fa_fleurs_R1"])]]
lb1.sort(key=lambda r: float(r[1]))
arm_name = {"A": "A: Zeroth 만 학습", "B": "B: + FLEURS 진짜", "C": "C: + FLEURS 진짜와 가짜"}
lb2 = []
for tag, T in [("B1", TF), ("B2", TT)]:
    for arm in "ABC":
        a = T["all"][arm]
        h = T["held_out"][arm]
        lb2.append([f"{tag} / {arm_name[arm]}", f(a["fa_fleurs"]), f(a["mean_miss_fleurs"]), f(a["worst_miss_fleurs"]), f(a["fa_zeroth"]),
                    f(h["qwen3_tts"]["eer_fleurs"]), f(h["openvoice_v2"]["miss_fleurs"])])
rows_gen = [[NAME[g], KIND[g], LIC[g], n(D["utts"]["eval"]), n(D["fleurs_fake"]["eval"][g]),
             (f(CER["zeroth"][g]["cer_mean"]) if g in CER["zeroth"] else "해당 없음") + " / " + f(CER["fleurs"][g]["cer_mean"]),
             f"{f(SH['zeroth'][g]['eer'])} / {f(SH['fleurs'][g]['eer'])}"] for g in GENS]
rows_scale = [[f"{k}개", f(SC[k]["mean_miss_R1"]), f(SC[k]["worst_miss_R1"]), f(SC[k]["mean_miss_R2"]), f(SC[k]["mean_eer"]), f(SC[k]["worst_eer"])] for k in sorted(SC, key=int)]

REFS = [
    "M. Todisco et al., &quot;ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection,&quot; arXiv:1904.05441.",
    "X. Liu et al., &quot;ASVspoof 2021: Towards Spoofed and Deepfake Speech Detection in the Wild,&quot; IEEE/ACM TASLP 2023, arXiv:2210.02437.",
    "X. Wang et al., &quot;ASVspoof 5: Crowdsourced Speech Data, Deepfakes, and Adversarial Attacks at Scale,&quot; 2024, arXiv:2408.08739.",
    "N. Müller et al., &quot;Does Audio Deepfake Detection Generalize?&quot; Interspeech 2022, arXiv:2203.16263.",
    "N. Müller et al., &quot;Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?&quot; ASVspoof 2021 Workshop, arXiv:2106.12914.",
    "H. Tak et al., &quot;Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation,&quot; arXiv:2202.12233.",
    "H. Wu et al., &quot;CodecFake: Enhancing Anti-Spoofing Models Against Deepfake Audios from Codec-Based Speech Synthesis Systems,&quot; Interspeech 2024, arXiv:2406.07237.",
    "X. Wang and J. Yamagishi, &quot;Spoofed training data for speech spoofing countermeasure can be efficiently created using neural vocoders,&quot; ICASSP 2023, arXiv:2210.10570.",
    "J. Frank and L. Schönherr, &quot;WaveFake: A Data Set to Facilitate Audio Deepfake Detection,&quot; NeurIPS 2021 Datasets and Benchmarks, arXiv:2111.02813.",
    "N. Müller et al., &quot;MLAAD: The Multi-Language Audio Anti-Spoofing Dataset,&quot; IJCNN 2024, arXiv:2401.09512.",
    "C. Kwok et al., &quot;Bona fide Cross Testing Reveals Weak Spot in Audio Deepfake Detection Systems,&quot; Interspeech 2025, arXiv:2509.09204.",
    "K. Trapeznikov et al., &quot;Synthetic Audio Forensics Evaluation (SAFE) Challenge,&quot; IH&amp;MMSec 2025, arXiv:2510.03387.",
    "Pascu et al., &quot;Towards generalisable and calibrated audio deepfake detection with self-supervised representations,&quot; Interspeech 2024.",
    "N. Müller et al., &quot;Harder or Different? Understanding Generalization of Audio Deepfake Detection,&quot; Interspeech 2024, arXiv:2406.03512.",
    "Xie et al., &quot;Does Current Deepfake Audio Detection Model Effectively Detect ALM-based Deepfake Audio?&quot; ISCSLP 2024, arXiv:2408.10853.",
    "Huang et al., &quot;SpeechFake: A Large-Scale Multilingual Speech Deepfake Dataset,&quot; ACL 2025, arXiv:2507.21463.",
    "Borodin et al., &quot;When Spoof Detectors Travel: Evaluation Across 66 Languages in the Low-Resource Language Spoofing Corpus,&quot; Interspeech 2026, arXiv:2603.02364.",
    "Chen et al., &quot;CodecFake+: Codec-Based Resynthesized Data as a Proxy for Detecting CodecFake Speech,&quot; IEEE/ACM TASLP 2026, arXiv:2501.08238.",
    "A. Babu et al., &quot;XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale,&quot; arXiv:2111.09296.",
    "M. Baas et al., &quot;Voice Conversion With Just Nearest Neighbors,&quot; Interspeech 2023, arXiv:2305.18975.",
    "Z. Qin et al., &quot;OpenVoice: Versatile Instant Voice Cloning,&quot; arXiv:2312.01479.",
    "E. Casanova et al., &quot;XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model,&quot; Interspeech 2024, arXiv:2406.04904.",
    "V. Pratap et al., &quot;Scaling Speech Technology to 1,000+ Languages,&quot; arXiv:2305.13516.",
    "Qwen Team, &quot;Qwen3-TTS Technical Report,&quot; 2026, arXiv:2601.15621.",
    "J. Jung et al., &quot;AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks,&quot; arXiv:2110.01200.",
    "NII Yamagishi Lab, AntiDeepfake MMS-300M 모델 카드, huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake, CC BY-NC-SA 4.0.",
    "Jin et al., &quot;RVCBench: Benchmarking Robustness of Voice Cloning Across Modern Audio Generation Models,&quot; NeurIPS 2026 Evaluations &amp; Datasets, arXiv:2602.00443.",
    "Deeply Korean read speech corpus 공개 표본, openslr.org/97, CC BY-NC-ND 4.0. MInDS-14 ko-KR, huggingface.co/datasets/PolyAI/minds14, CC BY 4.0.",
    "Zeroth-Korean, openslr.org/40, CC BY 4.0. A. Conneau et al., &quot;FLEURS,&quot; arXiv:2205.12446, CC BY 4.0.",
]
qf, qt = LF["held_out"]["qwen3_tts"], LT["held_out"]["qwen3_tts"]
others_f = [ho(LF, g, "miss_R1") for g in GENS if g != "qwen3_tts"]
others_t = [ho(LT, g, "miss_R1") for g in GENS if g != "qwen3_tts"]
fa_f = [ho(LF, g, "fa_fleurs_R1") for g in GENS if g != "qwen3_tts"]
fa_t = [ho(LT, g, "fa_fleurs_R1") for g in GENS]
n_eval = D["eval_c0_files"] + D["fleurs_real"]["eval"] + sum(D["fleurs_fake"]["eval"].values())

# ---- additions of LOG (16)-(22): board, extra corpora, reject scores, reverberation, augmentation ----
BD, EX, RJ, RV, RM, AG = S["board"], S["ext"], S["reject"], S["reverb"], S["room"], S["aug"]
B, TC = BD["systems"], AG["two_corpus"]
SYS = {"b0": "B0 파일 통계만 + 로지스틱 회귀", "aasist_asis": "Z1a AASIST 공개 가중치, 판정 그대로",
       "aasist_cal": "Z1b AASIST 공개 가중치, 임계값만 dev", "b1": "B1 XLS-R 고정 특징 + 로지스틱 회귀",
       "b2": "B2 XLS-R 미세 조정", "b1_C": "B1-C 두 코퍼스 학습", "b2_C": "B2-C 두 코퍼스 학습",
       "nii_asis": "Z2a NII AntiDeepfake, 판정 그대로", "nii_cal": "Z2b NII AntiDeepfake, 임계값만 dev",
       "b3": "B3 NII 특징 + 로지스틱 회귀"}
SHORT = {"b0": "B0", "aasist_asis": "Z1a", "aasist_cal": "Z1b", "b1": "B1", "b2": "B2", "b1_C": "B1-C", "b2_C": "B2-C",
         "nii_asis": "Z2a", "nii_cal": "Z2b", "b3": "B3"}
ci = lambda c: f"{f(c[0])}~{f(c[1])}".replace("-", "−")
rng = lambda xs: f"{f(min(xs))}~{f(max(xs))}"
rankv = lambda k: B[k]["rank_within"]["mean"]


def board_row(k, ref=False):
    b = B[k]
    return [("참고 · " if ref else "") + SYS[k], f(rankv(k)), ci(b["rank_within_ci"]),
            f"{f(b['worst_within']['mean'])} ({NAME[b['worst_within']['generator']]})", f(b["corpus_seen"]), f(b["corpus_new"])]


ranked = sorted(BD["ranked"], key=rankv)
refs = sorted([k for k in B if k not in BD["ranked"]], key=rankv)
c50 = f(BD["constant_output"])
lb_main = [board_row(k) for k in ranked] + [["같은 답만 내기, 코퍼스만 구분하기, 무작위 (정의상)", c50, "", "", c50, c50]] + [board_row(k, True) for k in refs]
lb_cls = [""] * len(ranked) + ["ctrl"] * (1 + len(refs))
rows_grid = [[SYS[k], f(B[k]["grid"]["gen_seen_corpus_seen"]), f(B[k]["grid"]["gen_new_corpus_seen"]),
              f(B[k]["grid"]["gen_seen_corpus_new"]), f(B[k]["grid"]["gen_new_corpus_new"])] for k in ranked + refs]
dci = BD["diff_ci_within"]
# false alarm of Zeroth real speech by processing (mean of the five leave-one-out models), LOG (16) and (18)
_PROC = ["human/c0", "human/mulaw", "human/vocos", "human/bigvgan", "human/m_knnvc", "human/m_openvoice_v2"]
_PSYS = ["b1", "b2", "b1_C", "b2_C", "b3", "nii_asis", "nii_cal"]
rows_proc = [[SYS[k]] + [f(B[k]["fa_by_processing_logo"][c]) for c in _PROC] for k in _PSYS]
proc_own = [B[k]["fa_by_processing_logo"][c] for k in ("b1", "b2") for c in _PROC[1:4]]
proc_dec = [B[k]["fa_by_processing_logo"][c] for k in ("b1", "b2", "b1_C", "b2_C", "b3") for c in _PROC[4:]]
proc_miss = list(B["b1"]["heldout_miss_by_processing"].values())

AUGS = [("b1", "B1 (복사본 없음)", AG), ("b1_R", "B1+R 울림 복사본", AG), ("b1_N", "B1+N 잡음 복사본", AG), ("b1_RN", "B1+RN 울림, 잡음, 둘 다", AG),
        ("b1_C", "B1-C (복사본 없음)", TC), ("b1_C_RN", "B1-C+RN 울림, 잡음, 둘 다", TC)]
rows_augboard = []
for k, lab, src in AUGS:
    bb = src["systems"][k]["board"]
    wg = max(bb["per_generator"], key=bb["per_generator"].get)
    rows_augboard.append([lab, f(bb["rank_within"]["mean"]), f"{f(bb['rank_within']['min'])}~{f(bb['rank_within']['max'])}", f"{f(bb['per_generator'][wg])} ({NAME[wg]})"])

EXT_SYS = ["b0", "aasist_asis", "aasist_cal", "nii_asis", "nii_cal", "b1", "b3", "b1_C"]
exs = EX["systems"]
rows_ext = [[SYS[k], f(exs[k]["fa_logo"]["zeroth"]), f(exs[k]["fa_logo"]["fleurs"]),
             f"{f(exs[k]['fa_logo']['human_slr97'])} ({ci(exs[k]['fa_logo_ci']['human_slr97'])})",
             f"{f(exs[k]['fa_logo']['human_minds14'])} ({ci(exs[k]['fa_logo_ci']['human_minds14'])})"] for k in EXT_SYS]
ROOMS = [("AirbnbStudio", "원룸"), ("AnechoicChamber", "무향실"), ("DanceStudio", "무용실")]
rows_x1room = [[SYS[k]] + [f(exs[k]["fa_room_logo"][r]) for r, _ in ROOMS] for k in ["b1", "b3", "aasist_cal", "nii_asis", "b1_C"]]
sub = EX["b1_subsets"]
with_q = [sub[k] for k in sub if k.endswith("with_qwen")]
without_q = [sub[k] for k in sub if k.endswith("without_qwen")]

RJM = ["maha", "knn", "conf"]
REALS = [("zeroth", "Zeroth 진짜 (학습한 코퍼스)"), ("fleurs", "FLEURS 진짜"), ("human_slr97", "X1 진짜"), ("human_minds14", "X2 진짜")]
rows_rej = [[lab] + [f(EX["reject"][m][f"reject/{k}"]) for m in RJM] for k, lab in REALS]
rows_rej += [[f"처음 보는 {NAME[g]} 가짜"] + [f(RJ["per_generator"][m][g]["reject/new_fake"]) for m in RJM] for g in GENS]
rej_cls = ["ctrl"] + [""] * (len(rows_rej) - 1)
known = {m: [RJ["per_generator"][m][g]["reject/known"] for g in GENS] for m in RJM}
qrej = RJ["per_generator"]["maha"]["qwen3_tts"]
rej_same = {m: {k: [RJ["per_generator"][m][g][f"reject/{k}"] for g in GENS] for k in ("fleurs_real", "new_fake_fleurs")} for m in RJM}
rjs = RJ["summary"]


def reject_fig():
    """Share rejected by the Mahalanobis score: real speech of four corpora and held-out fakes of five generators."""
    items = [(lab.replace(" (학습한 코퍼스)", ""), EX["reject"]["maha"][f"reject/{k}"], "var(--real)") for k, lab in REALS]
    items += [(f"처음 보는 {NAME[g]} 가짜", RJ["per_generator"]["maha"][g]["reject/new_fake"], "var(--fake)") for g in GENS]
    W, x0, bw, rh, top = 720, 230, 400, 26, 34
    H = top + rh * len(items) + 30
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="거부 점수가 거부한 비율: 진짜 음성 코퍼스 네 곳과 처음 보는 가짜 다섯 종">']
    for t in [0, 25, 50, 75, 100]:
        x = x0 + bw * t / 100
        out.append(f'<line x1="{x}" y1="{top - 4}" x2="{x}" y2="{top + rh * len(items)}" stroke="var(--rule)" stroke-width="1"/>'
                   f'<text x="{x}" y="{top + rh * len(items) + 16}" text-anchor="middle" class="svg-small">{t}%</text>')
    for i, (lab, v, col) in enumerate(items):
        y = top + i * rh
        out.append(f'<text x="{x0 - 10}" y="{y + 15}" text-anchor="end" class="svg-text">{lab}</text>'
                   f'<rect x="{x0}" y="{y + 3}" width="{max(bw * v / 100, 1):.1f}" height="{rh - 8}" fill="{col}" rx="2"/>'
                   f'<text x="{x0 + bw * v / 100 + 6:.1f}" y="{y + 15}" class="svg-small">{f(v)}</text>')
    out.append(f'<rect x="{x0}" y="8" width="12" height="12" fill="var(--real)"/><text x="{x0 + 18}" y="19" class="svg-small">진짜 음성</text>'
               f'<rect x="{x0 + 110}" y="8" width="12" height="12" fill="var(--fake)"/><text x="{x0 + 128}" y="19" class="svg-small">학습에서 뺀 생성기의 가짜</text></svg>')
    return "".join(out)


REN = AG["renderings"]
RNAME = {"c0": "원본", "rvb_s": "약한 울림", "rvb_l": "강한 울림", "noise30": "잡음 30 dB", "noise20": "잡음 20 dB",
         "room_s": "작은 방", "room_m": "회의실", "room_l": "강의실"}
GRP = [("zeroth", "Zeroth 진짜"), ("fleurs", "FLEURS 진짜"), ("x1_anechoic", "X1 무향실 진짜"), ("x1_apartment", "X1 원룸 진짜"),
       ("x1_dance", "X1 무용실 진짜"), ("x2", "X2 진짜")]
rate = lambda src, k: src["systems"][k]["rate"]
b1r = rate(AG, "b1")
rows_cond = [[lab + " 오경보"] + [f(b1r["logo"][g][c]["mean"]) for c in REN] for g, lab in GRP]
rows_cond += [[f"{NAME[g]} 가짜 미탐지"] + [f(b1r["seen"][g][c]["mean"]) for c in REN] for g in GENS]
PV, PM = RV["predictions"], RM["predictions"]
rvr = RV["renderings"]

CMP = [("B1", AG, "b1"), ("B1+RN", AG, "b1_RN"), ("B1-C", TC, "b1_C"), ("B1-C+RN", TC, "b1_C_RN")]
cell = lambda src, k, part, g, c: rate(src, k)[part][g][c]["mean"]
mrej = lambda src, k, g, c: src["systems"][k]["reject"]["maha"][g][c]["reject"]
rows_cmp = [
    ["FLEURS 진짜 오경보, 원본"] + [f(cell(s_, k, "logo", "fleurs", "c0")) for _, s_, k in CMP],
    ["FLEURS 진짜 오경보, 강한 울림"] + [f(cell(s_, k, "logo", "fleurs", "rvb_l")) for _, s_, k in CMP],
    ["Zeroth 진짜 오경보, 여덟 조건의 범위"] + [rng([cell(s_, k, "logo", "zeroth", c) for c in REN]) for _, s_, k in CMP],
    ["X1 무향실 진짜 오경보, 원본"] + [f(cell(s_, k, "logo", "x1_anechoic", "c0")) for _, s_, k in CMP],
    ["X2 진짜 오경보, 잡음 20 dB"] + [f(cell(s_, k, "logo", "x2", "noise20")) for _, s_, k in CMP],
    ["학습한 생성기 5종의 미탐지, 강한 울림"] + [rng([cell(s_, k, "seen", g, "rvb_l") for g in GENS]) for _, s_, k in CMP],
    ["학습한 생성기 5종의 미탐지, 강의실"] + [rng([cell(s_, k, "seen", g, "room_l") for g in GENS]) for _, s_, k in CMP],
    ["처음 보는 Qwen3-TTS 미탐지, 원본"] + [f(cell(s_, k, "heldout", "qwen3_tts", "c0")) for _, s_, k in CMP],
    ["처음 보는 OpenVoice v2 미탐지, 원본"] + [f(cell(s_, k, "heldout", "openvoice_v2", "c0")) for _, s_, k in CMP],
    ["순위 값 (원본 조건)"] + [f(s_["systems"][k]["board"]["rank_within"]["mean"]) for _, s_, k in CMP],
    ["거부 점수가 거부한 Zeroth 진짜, 강한 울림"] + [f(mrej(s_, k, "zeroth", "rvb_l")) for _, s_, k in CMP],
    ["거부 점수가 거부한 처음 보는 Qwen3-TTS 가짜, 원본"] + [f(mrej(s_, k, "qwen3_tts", "c0")) for _, s_, k in CMP],
]
ag1, ag2, ag4 = AG["predictions"]["AG1"], AG["predictions"]["AG2"], AG["predictions"]["AG4"]
ca4 = TC["predictions"]["CA4"]
p5, p6a, p9 = EX["predictions"]["P5"]["values"], EX["predictions"]["P6a"]["values"], EX["predictions"]["P9"]["values"]
WRONG = {
    "P5": f"B1 이 X1 과 X2 의 진짜를 둘 다 30% 이상 가짜로 부른다고 적었습니다. X2 는 {f(p5['human_minds14'])}% 로 맞고 X1 은 {f(p5['human_slr97'])}% 로 못 미쳤습니다.",
    "P6a": f"Qwen3-TTS 를 학습에 넣으면 오경보가 30%p 이상 오른다고 적었습니다. X1 에서는 {rng(list(p6a['human_slr97'].values()))}%p 였습니다. 방향은 모두 같습니다.",
    "P9": f"두 코퍼스로 학습해도 X1, X2 중 한 곳은 20% 이상 남는다고 적었습니다. X1 {f(p9['human_slr97']['b1_C'])}%, X2 {f(p9['human_minds14']['b1_C'])}% 로 둘 다 그 아래였습니다.",
    "RM1": f"무향실 오경보가 방이 커질수록 차례로 준다고 적었습니다. {f(PM['RM1']['c0'])}% 에서 {f(PM['RM1']['room_l'])}% 로 줄었지만, 작은 방과 회의실에서 이미 {f(PM['RM1']['room_s'])}% 여서 순서 조건이 어긋났습니다.",
    "RM8": f"공개 탐지기 Z2a 의 진짜 오경보가 어느 조건에서도 2% 이하라고 적었습니다. X2 에 강의실 울림을 입혔을 때 {f(PM['RM8']['max_false_alarm'])}% 였습니다.",
    "AG1": f"복사본을 섞으면 강한 울림에서 다섯 생성기 각각을 20% 이하로 놓친다고 적었습니다. Qwen3-TTS 가 {f(ag1['miss_rvb_l']['qwen3_tts'])}% 였습니다.",
    "AG2": f"강의실 울림에서는 각각 50% 이하라고 적었습니다. Qwen3-TTS 가 {f(ag2['miss_room_l']['qwen3_tts'])}% 였습니다.",
    "AG4": f"울림 없는 무향실 진짜의 오경보는 절반 넘게 남는다고 적었습니다. {f(ag4['b1'])}% 에서 {f(ag4['b1_RN'])}% 로 예측보다 많이 줄었습니다.",
    "CA4": f"두 코퍼스 학습에 복사본을 섞어도 순위 값이 ±3 안에 머문다고 적었습니다. {f(ca4['b1_C'])} 에서 {f(ca4['b1_C_RN'])} 로 나빠졌습니다.",
}
PLANS = [("추가 진짜 코퍼스, 공개 탐지기", "EVAL_PLAN_EXT.md", EX["predictions"]), ("인공 울림과 잡음", "EVAL_PLAN_REVERB.md", PV),
         ("계산으로 만든 방", "EVAL_PLAN_ROOM.md", PM), ("학습 때 울림과 잡음 섞기", "EVAL_PLAN_AUG.md", AG["predictions"]),
         ("두 코퍼스 학습에 섞기", "EVAL_PLAN_AUG.md", TC["predictions"])]
AX = S["aux"]
f2 = lambda x: f"{x:.2f}"
_ax = AX["systems"]
_tri = lambda n, k: " / ".join(f2(_ax[n][k][p_]["mean"]) for p_ in ("within", "zeroth", "fleurs"))
_axo = sorted(_ax, key=lambda n: (not _ax[n]["ranked"], _ax[n]["rank_within"]))
rows_aux = [[SYS[n], f(_ax[n]["rank_within"]), _tri(n, "min_dcf"), _tri(n, "dcf_r1"), _tri(n, "cllr")] for n in _axo]
aux_cls = ["" if _ax[n]["ranked"] else "ctrl" for n in _axo]
_mc = AX["comparisons"]
mc_b12 = _mc["b1 - b2"]
mc_txt = (f"순위표의 비교 {AX['n_comparisons']}개 (시스템 쌍 45개, 무작위 수준 50 과의 비교 10개) 에 Bonferroni 보정을 적용해도 "
          f"구분되는 비교는 {AX['n_distinct_95']}개에서 {AX['n_distinct_bonferroni']}개로 그대로입니다. "
          f"B1 과 B2 의 차이는 보정 구간 {ci(mc_b12['ci_bonferroni'])} 로 0 을 포함하지 않습니다. "
          f"B0, Z1a, Z1b 는 서로와도 50 과도 구분되지 않습니다 (부트스트랩 {AX['n_boot']:,}회).")
_rs = AX["reject_settings"]
_GQ = ["knnvc", "mms_tts_kor", "openvoice_v2", "qwen3_tts", "xtts_v2"]
def _sens(feat, lab):
    out = []
    for s in _rs[feat].values():
        if s["q"] != 0.95:
            continue
        name = ("maha, 축소 " if s["score"] == "maha" else "knn, k = ") + f"{s['param']:g}" + (" (기존)" if s["base"] else "")
        out.append([name, f(s["reject_known"])] + [f(s["reject_real"][c]) for c in ("fleurs", "x1", "x2")]
                   + [f(s["reject_new_fake"]["qwen3_tts"]), " / ".join(f(s["auroc_real_vs_new_fake"][c]["qwen3_tts"]) for c in ("x1", "x2"))])
    return out
rows_sens_b1, rows_sens_b3 = _sens("xlsr300m", "B1 특징"), _sens("niimms300m", "B3 특징")
SENS_HEAD = ["점수와 설정", "아는 자료", "FLEURS 진짜", "X1 진짜", "X2 진짜", "뺀 Qwen 가짜", "AUROC (X1 / X2)"]
_xs, _w = list(_rs["xlsr300m"].values()), _rs["niimms300m"]["maha|1.0|0.9"]
_PA = AX["predictions"]
assert [k for k in _PA if not _PA[k]["holds"]] == ["RS2"]
_ds = AX["devsel"]["folds"]
_dx = [max(_ds["xlsr300m"][g]["dev_criterion"].values()) for g in _GQ]
_dq = _ds["niimms300m"]["qwen3_tts"]
_dqn = ("maha, 축소 " if _dq["chosen"]["score"] == "maha" else "knn, k = ") + f"{_dq['chosen']['param']:g}"
devsel_txt = (f"설정을 dev 만으로 다시 골라 봤습니다 (학습한 생성기 넷 중 하나를 더 빼서 처음 보는 가짜의 대역으로, FLEURS dev 의 진짜를 처음 보는 조건의 진짜의 대역으로 씀). "
              f"B1 의 특징에서는 dev 에서도 둘을 가르는 후보가 없습니다 (가장 나은 후보의 AUROC {rng(_dx)}, 모두 50 미만). "
              f"B3 의 특징에서 Qwen3-TTS 를 뺀 경우 dev 가 고른 설정은 {_dqn} 이고, eval 에서 뺀 Qwen3-TTS 가짜를 {f(_dq['eval']['reject_new_fake'])}% 만 거부합니다 "
              f"(AUROC 는 X1 {f(_dq['eval']['auroc_x1_vs_new_fake'])}, X2 {f(_dq['eval']['auroc_x2_vs_new_fake'])}). 위에서 찾은 설정은 dev 로는 고를 수 없었습니다.")
sens_x = (f"B1 의 특징에서는 24개 설정 모두에서 처음 보는 코퍼스의 진짜가 학습에서 뺀 Qwen3-TTS 의 가짜보다 더 많이 거부됩니다 "
          f"(Qwen3-TTS 가짜의 거부 비율 {rng([s['reject_new_fake']['qwen3_tts'] for s in _xs])}%).")
sens_w = (f"B3 의 특징, 공분산을 쓰지 않는 거리 (축소 1.0), 분위수 0.90 에서 학습에서 뺀 Qwen3-TTS 가짜를 {f(_w['reject_new_fake']['qwen3_tts'])}% 거부하고 "
          f"X1 진짜 {f(_w['reject_real']['x1'])}%, X2 진짜 {f(_w['reject_real']['x2'])}% 를 거부합니다. "
          f"다만 이 설정은 eval 을 본 뒤에 찾은 것이고, 아는 자료도 {f(_w['reject_known'])}% 거부하며, 학습에서 뺀 XTTS-v2 는 {f(_w['reject_new_fake']['xtts_v2'])}%, kNN-VC 는 {f(_w['reject_new_fake']['knnvc'])}% 만 거부합니다.")
PLANS.append(("보조 지표, 다중 비교, 거부 점수 설정 (dev 로 고르기 포함)", "EVAL_PLAN_AUX.md", _PA))
WRONG["RS2"] = "RS2: 뺀 Qwen3-TTS 가짜를 절반 넘게 거부하면서 X1, X2 진짜를 절반 이하로 거부하는 설정이 48개 중 하나 있었다 (B3 특징)"
NG = S["newgen"]
_NGN = {"supertonic3": "Supertonic 3", "chatterbox": "Chatterbox Multilingual"}
_NGS = [("b0", "B0"), ("aasist_asis", "Z1a"), ("aasist_cal", "Z1b"), ("b1", "B1"), ("b1_C", "B1-C"), ("nii_asis", "Z2a"), ("nii_cal", "Z2b"), ("b3", "B3")]
rows_ng_gen = [[_NGN[g], kind, lic, n(NG["n"][g]), n(NG["n"][g + "_fleurs"]),
                f"{f(NG['cer']['zeroth'][g]['cer_mean'])} / {f(NG['cer']['fleurs'][g]['cer_mean'])}",
                f"{f(NG['shortcut']['zeroth'][g]['lowest']['eer'])} / {f(NG['shortcut']['fleurs'][g + '_fleurs']['lowest']['eer'])}"]
               for g, kind, lic in [("supertonic3", "TTS, 정해진 목소리 10개", "코드 MIT, 가중치 OpenRAIL-M"), ("chatterbox", "TTS, 음성 복제", "MIT")]]
def _ngc(k, c):
    x = NG["systems"][k]["cells"][c]
    return f"{f(x['miss'])} / {f(x['fa_real'])}"
rows_ng = [[lab] + [_ngc(k, g + sfx) for g in ("supertonic3", "chatterbox") for sfx in ("", "_fleurs")] for k, lab in _NGS]
_nr = NG["reject"]
rows_ng_rej = [[lab] + [f(_nr[m][f"reject/{k}"]) for m in ("maha", "knn", "conf")] for k, lab in
               [("known", "아는 자료"), ("fleurs_real", "FLEURS 진짜"), ("x1_real", "X1 진짜"), ("x2_real", "X2 진짜"),
                ("supertonic3", "Supertonic 3 가짜 (Zeroth 문장)"), ("chatterbox", "Chatterbox 가짜 (Zeroth 문장)"),
                ("supertonic3_fleurs", "Supertonic 3 가짜 (FLEURS 문장)"), ("chatterbox_fleurs", "Chatterbox 가짜 (FLEURS 문장)")]]
_ngb1 = NG["systems"]["b1"]["cells"]
_PN = NG["predictions"]
assert [k for k in _PN if not _PN[k]["holds"]] == ["NG1", "NG2", "NG3", "NG4", "NG5"]
PLANS.append(("평가에만 쓴 새 생성기 2종", "EVAL_PLAN_NEWGEN.md", _PN))
WRONG["NG1"] = "NG1: B1 이 새 생성기 중 하나를 절반 넘게 놓친다고 봤으나 Zeroth 안에서 둘 다 거의 다 잡았다"
WRONG["NG2"] = "NG2: FLEURS 안의 미탐지가 Zeroth 안보다 낮다고 봤으나 Supertonic 3 는 두 조건 모두 0 이라 차이가 없었다"
WRONG["NG3"] = "NG3: 두 코퍼스 학습 B1-C 도 하나를 절반 넘게 놓친다고 봤으나 둘 다 거의 다 잡았다"
WRONG["NG4"] = "NG4: 공개 탐지기 Z2a 의 미탐지가 B1 보다 낮다고 봤으나 그렇지 않았다"
WRONG["NG5"] = "NG5: AASIST 의 균형 오류가 모든 칸에서 40 이상이라고 봤으나 FLEURS 안에서는 40 아래로 내려갔다"
WM, B2X = S["wm"], S["b2_extra"]
_b2 = lambda k, key: B2X["systems"][k]["values"][key]["mean"]
rows_ng += [[lab] + [f"{f(_b2(k, f'new/{g}{sfx}/miss'))} / {f(_b2(k, f'new/{g}{sfx}/fa_real'))}" for g in ("supertonic3", "chatterbox") for sfx in ("", "_fleurs")]
            for k, lab in [("b2", "B2 (다시 학습)"), ("b2_C", "B2-C (다시 학습)")]]
_wmd = lambda k, b: WM["systems"][k]["wm_minus_rt"][b]
rows_wm = [[lab] + sum([[f(WM["systems"][k]["fa"][b + "_rt"]), f(WM["systems"][k]["fa"][b + "_wm"]),
                         f"{f(_wmd(k, b)['mean'])} ({ci(_wmd(k, b)['ci'])})".replace("-", "−")] for b in ("human", "human_fleurs")], [])
           for k, lab in [("b1", "B1"), ("b1_C", "B1-C"), ("nii_asis", "Z2a"), ("nii_cal", "Z2b"), ("b3", "B3")]]
_RB = ["c0", "rvb_s", "rvb_l", "noise30", "noise20"]
rows_b2x = [[lab] + [f(_b2("b2", f"fa/{g}/c0")), f(_b2("b2_C", f"fa/{g}/c0"))] for g, lab in
            [("zeroth", "Zeroth 진짜"), ("fleurs", "FLEURS 진짜"), ("x1", "X1 진짜"), ("x2", "X2 진짜")]]
rows_b2r = [[lab] + [f(_b2("b2", f"{part}/{g}/{rn}")) for rn in _RB] for part, g, lab in
            [("fa", "zeroth", "Zeroth 진짜 오경보"), ("fa", "fleurs", "FLEURS 진짜 오경보"), ("fa", "x1_anechoic", "X1 무향실 진짜 오경보"), ("fa", "x2", "X2 진짜 오경보")]
            + [("miss", g, f"{NAME[g]} 가짜 미탐지") for g in GENS]]
_b2chk = {k: B2X["systems"][k]["check"] for k in ("b2", "b2_C")}
_PB, _PW = B2X["predictions"], WM["predictions"]
PLANS.append(("워터마크 점검", "EVAL_PLAN_NEWGEN.md", _PW))
PLANS.append(("B2, B2-C 를 다시 학습해 채점", "EVAL_PLAN_NEWGEN.md", _PB))
WRONG.update({
    "NB1": "NB1: B2 가 새 생성기 둘 다 Zeroth 안에서 5% 미만으로 놓친다고 적었으나 Chatterbox 를 13.7% 놓쳤다 (Supertonic 3 은 0.0%)",
    "NB2": "NB2: B2-C 가 FLEURS 안에서 둘 다 10% 미만으로 놓치고 오경보 5% 미만이라고 적었으나 그렇지 않았다",
    "NB3": "NB3: B2 가 X1, X2 진짜를 각각 20% 넘게 가짜로 판정한다고 적었으나 그렇지 않았다",
    "NB4": "NB4: B2-C 의 X1 오경보 5% 미만, X2 오경보 10% 초과라고 적었으나 그렇지 않았다",
    "NB5": "NB5: 약한 울림에서 B2 의 X1 무향실 오경보가 20점 넘게 내려간다고 적었으나 그렇지 않았다",
    "WM1": "WM1", "WM2": "WM2", "WM3": "WM3"})
_BP = BD["predictions"]
assert [k for k in _BP if not _BP[k]["holds"]] == ["P1a", "P4a", "P4b"]
PLANS.insert(0, ("순위 지표, 기준 행, 학습 조합, 거부 점수", "EVAL_PLAN_BOARD.md", _BP))
WRONG.update({
    "P1a": (f"P1: 공개 탐지기 AASIST 의 순위 값이 40~60 이라고 적었습니다. 처음 정한 식으로 계산한 값은 {f(_BP['P1a']['values']['aasist_cal'])}, {f(_BP['P1a']['values']['aasist_asis'])} 입니다. "
            f"이 식의 결함이 여기서 드러나 순위 값을 바꿨고, 바꾼 값으로는 {f(B['aasist_cal']['rank_within']['mean'])}, {f(B['aasist_asis']['rank_within']['mean'])} 입니다."),
    "P4a": f"P4: maha 와 knn 이 새 코퍼스의 진짜를 AUROC 90 이상으로 알아챈다고 적었습니다. maha 는 맞고 knn 의 값은 {rng(_BP['P4a']['values']['knn'])} 입니다.",
    "P4b": f"P4: Qwen3-TTS 를 뺀 조건에서 세 점수 모두 그 가짜를 AUROC 70 이하로만 알아챈다고 적었습니다. maha 의 값이 {f(_BP['P4b']['values']['maha'])} 입니다."})
# new generators scored with every training combination (LOG 28, EVAL_PLAN_NEWGEN.md section 9)
NF = S["newgen_folds"]
_nfc = lambda name, fold: NF["systems"][name]["combos"][NF["folds"][fold]]
_nfb = NF["b1_by_k_and_qwen"]
rows_nf_k = [[f"{kk[1]}종", "넣음" if kk.endswith("with_qwen") else "넣지 않음", str(v["n_subsets"]), f(v["miss"]["chatterbox"]), f(v["miss"]["supertonic3"]),
              f(v["fa_fleurs"])] for kk, v in sorted(_nfb.items(), key=lambda t: (t[0].endswith("with_qwen"), t[0]))]
def _nfm(v, c):
    return f"{f(v['cells'][c]['miss']['mean'])} ({ci(v['cells'][c]['miss_ci'])})"
rows_nf_loo = [[lab, _nfm(_nfc(k, fold), "chatterbox"), _nfm(_nfc(k, fold), "supertonic3"), f(_nfc(k, fold)["fa_fleurs"]["mean"]),
                f(_nfc(k, fold)["miss_zeroth_known"]["qwen3_tts"])]
               for k, fold, lab in [("b1", "all", "B1, 5종 전부"), ("b1", "without_qwen3_tts", "B1, Qwen3-TTS 를 뺌"),
                                    ("b1_C", "all", "B1-C, 5종 전부"), ("b1_C", "without_qwen3_tts", "B1-C, Qwen3-TTS 를 뺌"),
                                    ("b3", "all", "B3, 5종 전부"), ("b3", "without_qwen3_tts", "B3, Qwen3-TTS 를 뺌")]]
_nfall = list(NF["systems"]["b1"]["combos"].values())
_nfq = lambda has, fn: [fn(v) for v in _nfall if v["has_qwen"] == has]
nf_cb = {h: _nfq(h, lambda v: v["cells"]["chatterbox"]["miss"]["mean"]) for h in (True, False)}
nf_fa = {h: _nfq(h, lambda v: v["fa_fleurs"]["mean"]) for h in (True, False)}
nf_qm = {h: _nfq(h, lambda v: v["miss_zeroth_known"]["qwen3_tts"]) for h in (True, False)}
# Supertonic 3 without Qwen3-TTS: subsets that hold both MMS-TTS and XTTS-v2, and the rest
_nf_mx = lambda v: {"mms_tts_kor", "xtts_v2"} <= set(v["seen"])
nf_sup = {True: [v for v in _nfall if not v["has_qwen"] and _nf_mx(v)], False: [v for v in _nfall if not v["has_qwen"] and not _nf_mx(v)]}
_supz = lambda vs: rng([v["cells"]["supertonic3"]["miss"]["mean"] for v in vs])
assert S["newgen"]["shortcut"]["zeroth"]["supertonic3"]["lowest"]["stat"] == SH["zeroth"]["mms_tts_kor"]["stat"] == "hf_ratio"
_b3q = [_nfc("b3", fo)["fa_fleurs"]["mean"] for fo in NF["folds"] if fo != "without_qwen3_tts"]
_PQ = NF["predictions"]
assert [k for k in _PQ if not _PQ[k]["holds"]] == ["NQ2"]
PLANS.append(("새 생성기 2종을 학습 조합별 모델로 채점", "EVAL_PLAN_NEWGEN.md", _PQ))
WRONG["NQ2"] = f"NQ2: Qwen3-TTS 없이 넷으로 학습한 B1 이 Supertonic 3 을 20% 넘게 놓친다고 적었으나 {f(_PQ['NQ2']['b1_without_qwen_miss_zeroth'])}% 였다"
# fakes made from the recordings of the X1 speaker (LOG 29, EVAL_PLAN_X1FAKE.md)
XF = S["x1fake"]
XROOMS = [("AnechoicChamber", "무향실"), ("AirbnbStudio", "원룸"), ("DanceStudio", "무용실")]
XGEN = XF["generators"]
XSYS = [("b1", "B1"), ("b1_C", "B1-C (두 코퍼스 학습)"), ("b1_RN", "B1+RN (울림·잡음 복사본)"), ("b1_C_RN", "B1-C+RN"), ("b2", "B2 (다시 학습)"), ("b2_C", "B2-C (다시 학습)"),
        ("b3", "B3"), ("nii_asis", "Z2a"), ("nii_cal", "Z2b"), ("aasist_asis", "Z1a"), ("aasist_cal", "Z1b"), ("b0", "B0")]
_xv = lambda name, key, fold="all": XF["systems"][name]["folds"][fold]["values"][key]["mean"]
_xi = lambda name, key, fold="all": XF["systems"][name]["folds"][fold]["ci"][key]
XHOW = {"knnvc": "X1 녹음을 Zeroth 화자의 목소리로 변환 (음색을 목표 화자의 녹음에서 가져옴)", "openvoice_v2": "X1 녹음을 Zeroth 화자의 목소리로 변환 (원본 발화의 음색만 바꾸는 방식)",
        "xtts_v2": "같은 방, 같은 읽기의 X1 녹음 하나를 참조로 목소리 복제", "qwen3_tts": "같은 방, 같은 읽기의 X1 녹음 하나를 참조로 목소리 복제",
        "mms_tts_kor": "X1 음성을 쓰지 않음 (정해진 목소리로 같은 문장을 읽음)"}
STATK = {"hf_ratio": "고주파 비율", "zero_frac": "값이 0 인 표본의 비율", "peak": "최대 진폭", "crest": "파고율", "lead_sil": "앞 무음", "trail_sil": "뒤 무음",
         "rms": "음량", "dc": "직류 성분"}
_xcer = lambda g: f"{f(XF['cer'][g]['cer_mean'])} ({' / '.join(f(XF['cer'][g]['cer_mean_by_room'][r]) for r, _ in XROOMS)})"
_xsh = lambda g: XF["shortcut"][g + "_x1"]["lowest"]
rows_xf_gen = [["X1 진짜 (짝)", "같은 사람이 세 방에서 읽은 녹음", n(XF["n"]["paired_real"]), _xcer("human_x1"), "기준"]]
rows_xf_gen += [[NAME[g], XHOW[g], n(XF["n"][g + "_x1"]), _xcer(g), f"{f(_xsh(g)['eer'])} ({STATK[_xsh(g)['stat']]})"] for g in XGEN]
rows_xf_main = [[lab, f(_xv(k, "fa/all"))] + [f(_xv(k, f"{g}_x1/miss/all")) for g in XGEN]
                + [f"{f(_xv(k, 'mean_balanced'))} ({ci(_xi(k, 'mean_balanced'))})"] for k, lab in XSYS]
_x3 = lambda k, key: " / ".join(f(_xv(k, f"{key}/{r}")) for r, _ in XROOMS)
XROOM_SYS = [("b1", "B1"), ("b1_C", "B1-C"), ("b1_RN", "B1+RN"), ("b1_C_RN", "B1-C+RN")]
rows_xf_room = [["X1 짝 진짜 오경보"] + [_x3(k, "fa") for k, _ in XROOM_SYS]]
rows_xf_room += [[f"{NAME[g]} 가짜 미탐지"] + [_x3(k, f"{g}_x1/miss") for k, _ in XROOM_SYS] for g in XGEN]
_xlo = lambda k, g: (f"{f(_xv(k, f'{g}_x1/miss/all', 'without_' + g))} ({ci(_xi(k, f'{g}_x1/miss/all', 'without_' + g))}) / "
                     f"{f(_xv(k, 'fa/all', 'without_' + g))}")
rows_xf_loo = [[NAME[g]] + [_xlo(k, g) for k in ("b1", "b1_C", "b3")] for g in XGEN]
_xr = XF["reject"]["scores"]
rows_xf_rej = [[lab] + [f(_xr[m][f"reject/{k}"]) for m in ("maha", "knn", "conf")] + [f(_xr["maha"][f"auroc/{k}/all"]) if k.endswith("_x1") else "해당 없음"]
               for k, lab in [("known", "아는 자료"), ("x1_real_paired", "X1 짝 진짜")] + [(g + "_x1", NAME[g] + " 가짜") for g in XGEN]]
_PX = XF["predictions"]
PLANS.append(("X1 의 음성으로 만든 가짜", "EVAL_PLAN_X1FAKE.md", _PX))
if os.environ.get("KDF_SUMMARY"):                              # code check with stand-in data: no reading of the predictions
    WRONG.update({k: k for k in _PX})
# the reading of the tables, written after the one scoring run (docs/LOG.md (29)); every number is read from results/x1fake_eval.json
_xm = lambda k, g, part="all", fold="all": f(_xv(k, f"{g}_x1/miss/{part}", fold))
_xfa = lambda k, part="all", fold="all": f(_xv(k, f"fa/{part}", fold))
_xmb = lambda k: f(_xv(k, "mean_balanced"))
_xm3 = lambda k, g: " / ".join(_xm(k, g, r) + "%" for r, _ in XROOMS)
_xgap = lambda k, g, room: (f"{_xv(k, f'{g}_x1/miss/{room}') - _xv(k, f'{g}_x1/miss/AnechoicChamber'):+.1f}", ci(_xi(k, f"{g}_x1/miss/{room}-AnechoicChamber")))
_x4 = [_xv(k, f"{g}_x1/miss/all") for k in ("b1", "b1_C", "b2", "b2_C") for g in XGEN if g != "qwen3_tts"]
_xsc = [XF["shortcut"][g + "_x1"]["lowest"]["eer"] for g in XGEN]
_xlo4 = [_xv(k, f"{g}_x1/miss/all", "without_" + g) for k in ("b1", "b1_C", "b3") for g in XGEN if g != "qwen3_tts"]
_xfa4 = [_xv("b1", "fa/all", "without_" + g) for g in XGEN if g != "qwen3_tts"]
_xau = [_xr["maha"][f"auroc/{g}_x1/all"] for g in XGEN]
_xrj = lambda k: f(_xr["maha"][f"reject/{k}"])
if not os.environ.get("KDF_SUMMARY"):
    assert [k for k in _PX if not _PX[k]["holds"]] == ["XF1", "XF3", "XF10"]
    assert max(_x4) < 1 and max(_xau) < 50 and max(_xlo4) < 5        # the sentences below say "거의 다", "모두 50 아래"
WRONG["XF1"] = (f"XF1: 울리는 방의 녹음을 OpenVoice v2 로 변환한 가짜를 B1 이 원룸과 무용실에서 각각 절반 넘게 놓친다고 봤으나 "
                f"{f(_PX['XF1']['b1_openvoice_v2']['AirbnbStudio']['miss'])}%, {f(_PX['XF1']['b1_openvoice_v2']['DanceStudio']['miss'])}% 로 놓치지 않았다")
WRONG["XF3"] = f"XF3: 두 코퍼스로 학습한 B1-C 도 그 가짜를 30% 넘게 놓친다고 봤으나 {f(_PX['XF3']['b1_C_openvoice_v2_miss_reverberant_rooms'])}% 였다"
WRONG["XF10"] = (f"XF10: 울림·잡음 복사본을 섞은 B1+RN 이 그 가짜를 B1 보다 20%p 넘게 덜 놓친다고 봤으나, B1 이 애초에 놓치지 않아 "
                 f"({f(_PX['XF10']['openvoice_v2_miss_reverberant_rooms']['b1'])}%) 차이가 없었다")
XF_LI_MAIN = [
    f"<strong>두 코퍼스 학습의 이득은 학습에 넣지 않은 세 번째 코퍼스에서도 나왔습니다.</strong> 다섯 칸의 평균 균형 오류가 B1 {_xmb('b1')}% ({ci(_xi('b1', 'mean_balanced'))}) 에서 "
    f"B1-C {_xmb('b1_C')}% ({ci(_xi('b1_C', 'mean_balanced'))}) 로, B2 {_xmb('b2')}% 에서 B2-C {_xmb('b2_C')}% 로 내려갔습니다. 내려간 것은 대부분 진짜의 오경보입니다 "
    f"(B1 {_xfa('b1')}% → B1-C {_xfa('b1_C')}%, B2 {_xfa('b2')}% → B2-C {_xfa('b2_C')}%). 가짜 미탐지의 평균은 B1 {f(_xv('b1', 'mean_miss'))}% → B1-C {f(_xv('b1_C', 'mean_miss'))}% 로 조금 내려갔고, "
    f"B2 {f(_xv('b2', 'mean_miss'))}% → B2-C {f(_xv('b2_C', 'mean_miss'))}% 로는 내려가지 않았습니다.",
    f"<strong>다섯 생성기 가운데 넷의 X1 가짜는 거의 다 잡혔습니다.</strong> kNN-VC, OpenVoice v2, XTTS-v2, MMS-TTS 칸에서 B1, B1-C, B2, B2-C 의 미탐지는 {f(min(_x4))}~{f(max(_x4))}% 입니다. "
    f"남은 것은 Qwen3-TTS 로, 학습에 넣었는데도 B1 {_xm('b1', 'qwen3_tts')}%, B1-C {_xm('b1_C', 'qwen3_tts')}%, B2 {_xm('b2', 'qwen3_tts')}%, B2-C {_xm('b2_C', 'qwen3_tts')}% 를 놓쳤습니다.",
    f"<strong>울림·잡음 복사본을 섞은 학습 (+RN) 은 이득과 손해가 함께 나왔습니다.</strong> B1+RN 은 B1 보다 오경보 ({_xfa('b1')}% → {_xfa('b1_RN')}%) 와 Qwen3-TTS 미탐지 "
    f"({_xm('b1', 'qwen3_tts')}% → {_xm('b1_RN', 'qwen3_tts')}%) 가 낮지만, B1 이 거의 다 잡던 XTTS-v2 가짜를 {_xm('b1_RN', 'xtts_v2')}% 놓칩니다 (B1 {_xm('b1', 'xtts_v2')}%). "
    f"두 코퍼스 학습에 더한 B1-C+RN 은 평균 균형 오류가 B1-C 의 {_xmb('b1_C')}% 에서 {_xmb('b1_C_RN')}% 로 오히려 올랐습니다.",
    f"공개 탐지기 Z2a 는 X1 의 진짜를 거의 가짜로 부르지 않지만 ({_xfa('nii_asis')}%) Qwen3-TTS 가짜의 {_xm('nii_asis', 'qwen3_tts')}%, MMS-TTS 가짜의 {_xm('nii_asis', 'mms_tts_kor')}% 를 놓칩니다. "
    f"AASIST (Z1a, Z1b) 와 파일 통계만 쓰는 B0 의 평균 균형 오류는 {_xmb('aasist_asis')}%, {_xmb('aasist_cal')}%, {_xmb('b0')}% 로 무작위 수준이거나 그보다 나쁩니다.",
    f"<strong>주의.</strong> X1 안에서는 파일 통계 하나만으로도 진짜와 가짜가 단독 EER {f(min(_xsc))}~{f(max(_xsc))}% 까지 갈립니다 (첫 표의 마지막 열). "
    f"X1 의 진짜 녹음에는 방과 기기의 바닥 잡음이 깔려 있어, 값이 정확히 0 인 표본의 비율이나 고주파 에너지가 생성기의 출력과 다릅니다. 탐지기가 합성 흔적이 아니라 이 차이로 가짜를 잡았을 가능성을 배제하지 못합니다. "
    f"kNN-VC 와 XTTS-v2 는 글자 오류율이 높아 ({f(XF['cer']['knnvc']['cer_mean'])}%, {f(XF['cer']['xtts_v2']['cer_mean'])}%) 두 칸은 근거로 약합니다.",
]
XF_LI_ROOM = [
    f"<strong>예측이 틀렸습니다. 방에서 녹음한 재료로 만든 변환 가짜는 통과하지 못했습니다.</strong> 앞 절에서 가짜에 계산으로 울림을 입히면 대부분 통과했기 때문에, 울리는 방의 녹음을 OpenVoice v2 로 변환한 가짜도 "
    f"B1 이 절반 넘게 놓칠 것이라고 적었습니다. 실제 미탐지는 원룸 {_xm('b1', 'openvoice_v2', 'AirbnbStudio')}%, 무용실 {_xm('b1', 'openvoice_v2', 'DanceStudio')}% 였습니다. "
    f"앞 절의 결론은 가짜를 만든 <em>뒤에</em> 울림이 더해지는 경우로 한정합니다. 변환기의 출력에는 원본 녹음의 바닥 잡음이 남지 않았습니다 (파일 통계, 계획 문서의 변경 이력).",
    f"<strong>참조 녹음을 따라 하는 Qwen3-TTS 는 달랐습니다.</strong> B1 의 미탐지가 무향실, 원룸, 무용실 순으로 {_xm3('b1', 'qwen3_tts')} 입니다 "
    f"(무용실 − 무향실 {_xgap('b1', 'qwen3_tts', 'DanceStudio')[0]}%p, 95% 구간 {_xgap('b1', 'qwen3_tts', 'DanceStudio')[1]}). B1-C 는 {_xm3('b1_C', 'qwen3_tts')}, "
    f"표에 없는 B2 는 {_xm3('b2', 'qwen3_tts')} 입니다. 학습에 넣은 생성기인데도, 복제에 쓴 참조가 울리는 방의 녹음이면 놓칩니다.",
    f"<strong>B1 의 임계값은 방마다 다르게 작동합니다.</strong> 무향실에서는 진짜의 {_xfa('b1', 'AnechoicChamber')}% 를 가짜로 부르고 Qwen3-TTS 가짜는 놓치지 않으며, 울리는 두 방에서는 진짜를 가짜로 부르지 않고 "
    f"({_xfa('b1', 'AirbnbStudio')}%, {_xfa('b1', 'DanceStudio')}%) Qwen3-TTS 가짜의 절반 안팎을 놓칩니다. B1-C 는 무향실 오경보가 {_xfa('b1_C', 'AnechoicChamber')}% 로 내려갔지만 방에 따른 미탐지 차이는 남았습니다.",
    f"<strong>점수는 가르는데 임계값이 맞지 않습니다.</strong> X1 의 정답을 써서 임계값을 다시 잡으면 (EER) B1-C 의 Qwen3-TTS 칸은 {f(_xv('b1_C', 'qwen3_tts_x1/eer'))}% 까지 갈립니다. "
    f"dev 에서 정한 임계값을 그대로 쓰면 미탐지가 {_xm('b1_C', 'qwen3_tts')}% 입니다. EER 은 정답을 알아야 잡을 수 있어 실제 운용의 기준은 아닙니다.",
    f"B1+RN 은 Qwen3-TTS 미탐지가 방에 따라 달라지지 않습니다 ({_xm3('b1_RN', 'qwen3_tts')}). 대신 XTTS-v2 가짜를 울리는 방에서 더 놓칩니다 ({_xm3('b1_RN', 'xtts_v2')}). "
    f"증강의 효과는 확인한 범위 (가짜를 만든 뒤에 계산으로 입힌 울림) 로 한정합니다.",
]
XF_LI_LOO = [
    f"<strong>처음 보는 생성기는 세 번째 코퍼스에서도 그대로 통과합니다.</strong> Qwen3-TTS 를 빼고 학습하면 X1 의 Qwen3-TTS 가짜를 B1 {_xm('b1', 'qwen3_tts', 'all', 'without_qwen3_tts')}%, "
    f"B1-C {_xm('b1_C', 'qwen3_tts', 'all', 'without_qwen3_tts')}%, B3 {_xm('b3', 'qwen3_tts', 'all', 'without_qwen3_tts')}% 놓칩니다. 두 코퍼스 학습은 이것을 고치지 못합니다. "
    f"코퍼스를 늘리는 것과 생성기를 늘리는 것은 다른 문제입니다.",
    f"나머지 네 생성기는 학습에서 빼도 X1 에서 거의 다 잡힙니다 (세 시스템의 미탐지 최대 {f(max(_xlo4))}%).",
    f"B1 의 X1 진짜 오경보는 Qwen3-TTS 를 뺀 모델에서만 낮습니다 ({_xfa('b1', 'all', 'without_qwen3_tts')}%, 나머지 네 모델 {f(min(_xfa4))}~{f(max(_xfa4))}%). "
    f"Zeroth 밖 진짜의 오경보가 Qwen3-TTS 를 학습에 넣을 때 생긴다는 앞의 결과와 같습니다.",
]
XF_LI_REJ = [
    f"<strong>거부 점수는 여기서도 진짜를 더 멀다고 봤습니다.</strong> Mahalanobis 는 X1 의 짝 진짜를 {_xrj('x1_real_paired')}% 거부했고, 가짜는 MMS-TTS {_xrj('mms_tts_kor_x1')}%, kNN-VC {_xrj('knnvc_x1')}%, "
    f"OpenVoice v2 {_xrj('openvoice_v2_x1')}%, XTTS-v2 {_xrj('xtts_v2_x1')}%, Qwen3-TTS {_xrj('qwen3_tts_x1')}% 를 거부했습니다. 짝 진짜 대 가짜의 AUROC 는 다섯 칸 모두 50 아래입니다 "
    f"({f(min(_xau))}~{f(max(_xau))}). &quot;모른다&quot; 는 신호가 가짜인지보다 녹음 조건에 반응한다는 앞의 결과가, 같은 코퍼스 안의 진짜와 가짜를 놓고 봐도 같았습니다.",
]
# improvement summary (LOG 30): the two baselines with only the training data changed; board values and the third corpus X1
def _imp_board(k):
    if k in B:
        return B[k]["rank_within"]["mean"], B[k]["worst_within"]["mean"], B[k]["worst_within"]["generator"]
    bb = (AG if k in AG["systems"] else TC)["systems"][k]["board"]
    wg = max(bb["per_generator"], key=bb["per_generator"].get)
    return bb["rank_within"]["mean"], bb["per_generator"][wg], wg


IMP = [("b1", "B1", "기준"), ("b1_C", "B1-C", "진짜와 가짜를 두 코퍼스로 학습"), ("b1_RN", "B1+RN", "학습 파일에 울림·잡음 복사본 추가"),
       ("b1_C_RN", "B1-C+RN", "위 둘을 함께"), ("b2", "B2", "기준 (미세 조정)"), ("b2_C", "B2-C", "진짜와 가짜를 두 코퍼스로 학습")]
_ib = {k: _imp_board(k) for k, _, _ in IMP}
_xb = lambda k: _xv(k, "mean_balanced")
rows_imp = [[lab, what, f(_ib[k][0]), f(_ib[k][1]), _xmb(k), _xfa(k), f(_xv(k, "mean_miss"))] for k, lab, what in IMP]
IMP_WORST = NAME[_ib["b1"][2]] if len({v[2] for v in _ib.values()}) == 1 else "행마다 다름"
assert abs(_ib["b1"][0] - AG["systems"]["b1"]["board"]["rank_within"]["mean"]) < 1e-9          # the two sources of the B1 and B1-C rows agree
assert abs(_ib["b1_C"][0] - TC["systems"]["b1_C"]["board"]["rank_within"]["mean"]) < 1e-9
if not os.environ.get("KDF_SUMMARY"):                              # the sentences below say which way each number moves
    assert _ib["b1_C"][0] < _ib["b1"][0] and _ib["b2_C"][0] < _ib["b2"][0] and _xb("b1_C") < _xb("b1") and _xb("b2_C") < _xb("b2")
    assert _xb("b1_RN") < _xb("b1") and _xb("b1_C_RN") > _xb("b1_C") and _ib["b1_C_RN"][0] > _ib["b1_C"][0]
    assert all(v[2] == "qwen3_tts" for v in _ib.values()) and _xv("b1", "fa/all") - _xv("b1_C", "fa/all") > _xv("b1", "mean_miss") - _xv("b1_C", "mean_miss")
IMP_LI = [
    f"<strong>두 코퍼스 학습이 가장 큰 개선입니다.</strong> 순위 값이 내려가고 (B1 {f(_ib['b1'][0])} → {f(_ib['b1_C'][0])}, B2 {f(_ib['b2'][0])} → {f(_ib['b2_C'][0])}), "
    f"학습에 넣지 않은 X1 에서도 평균 균형 오류가 내려갑니다 (B1 {_xmb('b1')} → {_xmb('b1_C')}%, B2 {_xmb('b2')} → {_xmb('b2_C')}%). "
    f"X1 에서 줄어든 것은 대부분 진짜의 오경보입니다 (B1 {_xfa('b1')} → {_xfa('b1_C')}%).",
    f"<strong>울림·잡음 복사본은 이득과 손해가 함께 나옵니다.</strong> B1 에 더하면 X1 의 평균 균형 오류가 내려가지만 ({_xmb('b1')} → {_xmb('b1_RN')}%), "
    f"두 코퍼스 학습에 더하면 올라가고 ({_xmb('b1_C')} → {_xmb('b1_C_RN')}%) 순위 값도 나빠집니다 ({f(_ib['b1_C'][0])} → {f(_ib['b1_C_RN'][0])}).",
    f"<strong>어느 행도 처음 보는 Qwen3-TTS 는 풀지 못합니다.</strong> 최악 열은 여섯 행 모두 {rng([v[1] for v in _ib.values()])} 사이로, 무작위 수준 ({c50}) 에 가깝게 남습니다.",
]
_li = lambda items: "".join(f"<li>{x}</li>\n" for x in items)
rows_pred = []
for lab, doc, P in PLANS:
    bad = [k for k in P if not P[k]["holds"]]
    assert all(k in WRONG for k in bad), bad
    rows_pred.append([f'{lab} (<a href="{V2}/docs/{doc}">{doc}</a>)', f"{len(P) - len(bad)} / {len(P)}", "<br>".join(WRONG[k] for k in bad) or "없음"])
# example of the submission format, read from the exported B1 scores (scripts/export_baseline_scores.py)
_ex_ids = ["human__c0__104_003_1370", "qwen3_tts__c0__104_003_1370"]
_ex_sc = {r["utt_id"]: r["score"] for r in csv.DictReader(open(os.path.join(ROOT, "results", "b1", "scores_without_qwen3_tts_s2026.csv"), encoding="utf-8"))}
_ex_thr = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "b1", "thresholds.csv"), encoding="utf-8"))
           if r["fold"] == "without_qwen3_tts" and r["seed"] == "2026"][0]
SUBMIT_EX = ("python evaluation/score_submission.py --scores_dir results/b1\n\n"
             "results/b1/scores_without_qwen3_tts_s2026.csv\nutt_id,score\n" + "\n".join(f"{u},{_ex_sc[u]}" for u in _ex_ids)
             + f"\n\nresults/b1/thresholds.csv\nfold,seed,threshold\n{_ex_thr['fold']},{_ex_thr['seed']},{float(_ex_thr['threshold']):.6f}")
_ss = json.load(open(os.path.join(ROOT, "results", "score_submission_b1.json"), encoding="utf-8"))["rank_value"]
assert abs(_ss["mean"] - B["b1"]["rank_within"]["mean"]) < 1e-6 and max(abs(x - y) for x, y in zip(_ss["ci95"], B["b1"]["rank_within_ci"])) < 1e-6
PROV = ''
css =open(os.path.join(ROOT, "site", "style.css"), encoding="utf-8").read()

html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KDF: Korean Deepfake-voice Detection Challenge</title>
<meta name="description" content="처음 보는 생성기와 처음 보는 녹음 조건에서 한국어 생성 음성 탐지기가 어떻게 실패하는지 재는 Challenge">
<style>
{css}</style>
</head>
<body>

<header>
  <div class="wrap">
    <p class="host">아주대학교 음성인식 Speech Recognition Challenge 2026</p>
    <h1>KDF: Korean Deepfake-voice Detection Challenge</h1>
    <p class="lede">한국어 음성이 사람의 것인지 생성 시스템이 만든 것인지 가려내는 Challenge. 학습 때 본 생성기는 대체로 잘 잡히므로, 처음 보는 상황 두 가지를 따로 측정한다. 첫째, <strong>처음 보는 생성기</strong>의 가짜를 얼마나 놓치는가. 둘째, <strong>처음 보는 녹음 조건의 진짜 음성</strong>을 얼마나 가짜로 판정하는가. 추가로, 탐지기가 &quot;이 입력은 모르겠다&quot; 고 알려 주는 거부 점수가 이 둘을 구분하는지 확인한다.</p>
    <dl class="facts">
      <div><dt>Team</dt><dd>17</dd></div>
      <div><dt>Name</dt><dd>허준영 (202126881)</dd></div>
      <div><dt>Primary metric</dt><dd>조건 안 균형 오류율 (50 = 무작위 수준)</dd></div>
      <div><dt>Eval set</dt><dd>{n(n_eval)}개 (생성기 5종, 코퍼스 2개)</dd></div>
      <div><dt>Systems</dt><dd>순위 {len(ranked)}개, 참고 {len(refs) + len(AUGS) - 2}개</dd></div>
      <div><dt>Repository</dt><dd><a href="{REPO}">github.com/JunYoungHur/kdf-challenge</a></dd></div>
    </dl>
  </div>
</header>

<div class="wrap layout">
  <nav aria-label="페이지 목차">
    <ul>
      <li class="grp"><a href="#glance">Challenge</a></li>
      <li><a href="#glance">한눈에 보기</a></li>
      <li><a href="#overview">Challenge 개요</a></li>
      <li><a href="#task">Task 정의</a></li>
      <li><a href="#dataset">Dataset</a></li>
      <li><a href="#evaluation">Evaluation</a></li>
      <li><a href="#baseline">Baseline</a></li>
      <li class="grp"><a href="#leaderboard">결과</a></li>
      <li><a href="#leaderboard">Leaderboard</a></li>
      <li><a href="#improve">개선 방법 요약</a></li>
      <li><a href="#analysis">결과 분석</a></li>
      <li class="grp"><a href="#reject">분석</a></li>
      <li><a href="#reject">거부 점수</a></li>
      <li><a href="#newgen">새 생성기</a></li>
      <li><a href="#acoustic">울림과 잡음</a></li>
      <li><a href="#augment">개선 실험</a></li>
      <li><a href="#x1fake">X1 의 가짜</a></li>
      <li><a href="#predictions">사전 예측</a></li>
      <li class="grp"><a href="#submit">제출과 자료</a></li>
      <li><a href="#submit">참가 및 제출</a></li>
      <li><a href="#limits">한계</a></li>
      <li><a href="#resources">Code &amp; References</a></li>
    </ul>
  </nav>

  <main id="main">
    <section id="glance">
      <h2>한눈에 보기</h2>
      <div class="cards">
        <div class="card"><div class="big">{f(qf['miss_R1'])}%</div><div class="cap"><strong>처음 보는 생성기.</strong> 학습에서 뺀 Qwen3-TTS 의 가짜를 B1 이 놓친 비율. 나머지 네 생성기는 빼도 {f(min(others_f))}~{f(max(others_f))}%</div></div>
        <div class="card"><div class="big">{f(LF['all']['fa_fleurs_R1'])}%</div><div class="cap"><strong>처음 보는 코퍼스.</strong> B1 이 FLEURS 의 진짜 음성을 가짜로 부른 비율. 학습한 코퍼스 Zeroth 는 {f(LF['all']['fa_zeroth_R1'])}%</div></div>
        <div class="card"><div class="big">{f(_ib['b1'][0])} → {f(_ib['b1_C'][0])}</div><div class="cap"><strong>개선.</strong> 두 코퍼스로 학습했을 때의 순위 값 (B1 → B1-C, 낮을수록 좋음). 학습에 넣지 않은 X1 의 평균 균형 오류도 {_xmb('b1')} → {_xmb('b1_C')}%</div></div>
        <div class="card"><div class="big">{f(qrej['reject/new_fake'])}%</div><div class="cap"><strong>거부 점수.</strong> 처음 보는 Qwen3-TTS 가짜를 거부한 비율. 처음 보는 코퍼스의 진짜는 {rng([EX['reject']['maha'][f'reject/{k}'] for k in ['fleurs', 'human_slr97', 'human_minds14']])}% 거부</div></div>
      </div>
      <p class="hint">왼쪽의 네 묶음을 누르면 화면이 바뀝니다. 세부 표는 제목을 누르면 펼쳐집니다. <button id="toggle-all" type="button">모두 펼치기</button></p>
    </section>

    <section id="overview">
      <h2>Challenge 개요</h2>
      <p>몇 초의 녹음으로 목소리를 흉내 내는 생성 시스템이 공개되어 있고, 이를 악용한 사기가 보고되고 있습니다. 이것이 이 주제의 동기입니다. 다만 이 Challenge 는 보이스피싱을 잡는 시스템을 평가하지 않습니다. 재는 것은 그보다 좁고 구체적입니다.</p>
      <p>생성 음성 탐지 대회들이 영어에서 반복해서 보고한 실패가 둘 있습니다. 학습에 없던 생성기의 음성을 놓치는 것 (ASVspoof 2019, ASVspoof 5, CodecFake), 그리고 진짜 음성의 출처가 바뀌면 진짜를 가짜로 부르는 것 (ASVspoof 2021 DF, In-the-Wild) 입니다. 이 Challenge 는 두 실패를 한국어 공개 자료 위에서 <strong>한 격자 안에 분리해</strong> 잽니다.</p>
      <ul class="plain">
        <li>생성기 5종을 하나씩 빼고 학습해, 뺀 생성기의 미탐지율을 평균과 최악으로 봅니다.</li>
        <li>두 번째 코퍼스에 진짜와 가짜를 모두 만들어, 오경보와 미탐지를 같은 코퍼스 안에서 봅니다.</li>
        <li>탐지기를 바꿔도 결론이 유지되는지 직접 학습한 기준 모델 둘과 공개 탐지기 둘로 확인합니다.</li>
        <li>진짜 음성 코퍼스 두 곳을 더 가져와 오경보를 재고, 같은 녹음에 울림과 잡음을 입혀 탐지기가 무엇에 반응하는지 봅니다.</li>
        <li>거부 점수가 처음 보는 가짜와 처음 보는 조건의 진짜를 구분하는지 잽니다.</li>
      </ul>
      <p>최근 채택된 연구들도 같은 방향을 가리킵니다. 고정 SSL 특징과 로지스틱 회귀만으로 데이터셋 사이 일반화가 좋아진다는 보고 (Pascu et al., Interspeech 2024), 일반화 격차는 새 자료가 &quot;어려워서&quot; 가 아니라 &quot;달라서&quot; 생긴다는 분석 (Müller et al., Interspeech 2024), 코덱 자료로 학습해야 음성 언어모델의 합성을 잡는다는 보고 (Xie et al., ISCSLP 2024), 공개 탐지기가 한국어 TTS 를 고정 임계값에서 거의 걸러내지 못한다는 보고 (Borodin et al., Interspeech 2026) 가 있습니다. 한국어는 다국어 데이터셋 (MLAAD, SpeechFake, LRLspoof) 의 일부로 들어 있습니다. 국내에서는 딥보이스 범죄 대응을 위한 AI 탐지 모델 경진대회 (2026, 행정안전부·한국지능정보사회진흥원 주최, 국립과학수사연구원 주관) 가 학습 자료 없이 비공개 평가 자료 1,200개로 채점하는 방식으로 열렸습니다. 공개된 한국어 전용 평가셋은 확인한 범위에서 찾지 못했습니다.</p>
      <p>이 Challenge 가 기존 평가에 더하는 것은 세 가지입니다. 두 번째 코퍼스에도 진짜와 가짜를 함께 만들어 오경보와 미탐지를 같은 코퍼스 안에서 비교한 것, 같은 녹음에 울림만 입혀 탐지기가 무엇에 반응하는지 직접 바꿔 본 것, 실험마다 채점 전에 예측을 적고 맞은 것과 틀린 것을 함께 실은 것입니다. 탐지 모델은 공개된 것을 그대로 썼습니다.</p>
    </section>

    <section id="task">
      <h2>Task 정의</h2>
      <p>입력은 16 kHz 한국어 음성 4초입니다. 시스템은 파일마다 <strong>생성 음성일수록 높은</strong> 실수 점수 하나를 냅니다.</p>
      <p>정답은 음성의 <strong>출처</strong>입니다. <span class="k-real">사람</span>이 말했는가, <span class="k-fake">생성 시스템</span> (TTS, 음성 변환) 이 만들었는가. 전화 코덱이나 보코더를 통과시키는 것은 출처를 바꾸지 않습니다. 사람 음성을 압축했다 풀어도 사람 음성이고, 생성 음성을 압축했다 풀어도 생성 음성입니다. 이런 처리는 진짜와 가짜 양쪽에 같은 함수로 적용해, 탐지기가 처리 흔적에 반응하는지 따로 봅니다 (<a href="#processing">결과 분석 6번</a>).</p>
    </section>

    <section id="dataset">
      <h2>Dataset</h2>
      <h3>진짜 음성</h3>
      {table(["코퍼스", "역할", "train", "dev", "eval"], [
          ["Zeroth-Korean (CC BY 4.0)", "주 코퍼스. 화자가 겹치지 않게 분할", f"{n(D['utts']['train'])}발화, {D['speakers']['train']}명", f"{n(D['utts']['dev'])}발화, {D['speakers']['dev']}명", f"{n(D['utts']['eval'])}발화, {D['speakers']['eval']}명"],
          ["FLEURS ko_kr (CC BY 4.0)", "두 번째 코퍼스. 다른 녹음 조건의 진짜", "없음", f"{n(D['fleurs_real']['dev'])}발화", f"{n(D['fleurs_real']['eval'])}발화"],
          ["X1 Deeply 낭독 음성 공개 표본 (OpenSLR 97, CC BY-NC-ND 4.0)", "오경보만 측정. 같은 화자 그룹이 원룸, 무향실, 무용실에서 녹음", "없음", "없음", f"{n(EX['n_files']['human_slr97'])}발화"],
          ["X2 MInDS-14 ko-KR (CC BY 4.0)", "오경보만 측정. 은행 업무 자유 발화, 8 kHz 전화 음성", "없음", "없음", f"{n(EX['n_files']['human_minds14'])}발화"]])}
      <p class="note">X1 과 X2 는 진짜 음성만 있고 가짜는 만들지 않았습니다. 무향실은 벽의 반사를 없애 울림이 거의 없게 만든 방입니다. X1 은 라이선스가 재배포를 허용하지 않아 음성 파일은 싣지 않고 수치만 싣습니다.</p>
      <h3>생성기 5종</h3>
      <p>모두 공개된 시스템입니다. 음성 변환은 진짜 발화를 다른 화자의 목소리로 바꾸고, TTS 는 같은 문장을 글자에서 새로 만듭니다. 그래서 진짜와 가짜는 문장이 같습니다.</p>
      {table(["생성기", "종류", "라이선스", "eval (Zeroth)", "eval (FLEURS)", "글자 오류율 % (Zeroth / FLEURS)", "지름길 최저 단독 EER % (Zeroth / FLEURS)"], rows_gen, num_from=3)}
      <p class="note">글자 오류율은 Whisper large-v3-turbo 로 받아쓴 결과를 원문과 비교한 값입니다. 같은 방식으로 잰 사람 음성은 Zeroth {f(CER['zeroth']['human']['cer_mean'])}%, FLEURS {f(CER['fleurs']['human']['cer_mean'])}% 입니다. 음성 변환은 Zeroth 조건에서 내용이 원 발화와 같아 재지 않았습니다. 지름길 열은 무음 길이, 피크, 고주파 비율 등 통계 8개를 하나씩만 써서 진짜와 가짜를 가를 때의 EER 중 가장 낮은 값이며, 50% 면 단서가 없다는 뜻입니다.</p>
      <h3>격자와 처리</h3>
      <ul class="plain">
        <li>격자: 출처 (사람, 생성기 5종) × 처리 (원본, μ-law, Vocos, BigVGAN 등). 전체 {n(D['files_total'])}개 파일.</li>
        <li>모든 파일은 같은 처리를 거칩니다. 4.04초 고정 길이, 평균 제거, RMS −23 dB, 20 ms 페이드, 16 kHz PCM16.</li>
        <li>어느 칸에서든 4초보다 짧은 발화는 모든 칸에서 뺍니다.</li>
        <li>FLEURS 조건의 가짜는 FLEURS 문장을 FLEURS 발화의 목소리로 만든 것입니다.</li>
      </ul>
      <h3>울림과 잡음을 입힌 사본</h3>
      <p>탐지기가 녹음 조건의 무엇에 반응하는지 보려고, 평가셋의 같은 파일에 울림과 잡음을 계산으로 입힌 사본을 만들었습니다. 진짜와 가짜에 같은 함수를 적용합니다. 실제 방에서 다시 녹음한 것은 아닙니다.</p>
      {table(["이름", "내용"], [
          ["약한 울림, 강한 울림", f"점점 줄어드는 잡음으로 만든 인공 울림. 울림이 60 dB 줄어드는 데 걸리는 시간 {rvr['rvb_s']['rt60']}초, {rvr['rvb_l']['rt60']}초"],
          ["잡음 30 dB, 잡음 20 dB", f"낮은 음이 더 센 배경 잡음 (핑크 잡음). 말소리 대 잡음의 비 {rvr['noise30']['snr_db']:.0f} dB, {rvr['noise20']['snr_db']:.0f} dB"],
          ["작은 방, 회의실, 강의실", "벽에 반사된 소리를 거울상 방법으로 계산한 방 세 개. 위의 인공 울림과 만드는 방식이 다릅니다"]], num_from=9)}
      <!--endfold--><p>평가셋 음성 ({n(n_eval)}개, FLAC): <a href="{V2}/kdf_eval_v2">kdf_eval_v2</a>. train 과 dev 는 용량 때문에 올리지 않았고 <a href="{V2}/data">data</a> 의 스크립트로 다시 만듭니다. XTTS-v2 와 MMS-TTS 출력은 비상업 용도로만 쓸 수 있습니다.</p>
    </section>

    <section id="evaluation">
      <h2>Evaluation</h2>
      <h3>절차</h3>
      <ol class="plain">
        <li><strong>생성기 하나씩 빼기.</strong> 생성기 5종 중 4종과 Zeroth 진짜로 학습하고, 뺀 1종을 평가합니다. 5번 반복해 모든 생성기가 한 번씩 &quot;처음 보는 생성기&quot; 가 됩니다. 5종 전부로 학습한 모델도 함께 냅니다.</li>
        <li><strong>임계값은 dev 에서 고정.</strong> dev 의 진짜와 학습 생성기 가짜 사이의 EER 지점을 임계값으로 씁니다. eval 과 FLEURS 는 임계값에 쓰지 않습니다.</li>
        <li><strong>seed 3개.</strong> 학습 화자의 80% 를 seed 마다 다시 뽑고 평균을 보고합니다.</li>
      </ol>
      <h3>지표</h3>
      {table(["지표", "계산", "용도"], [
          ["조건 안 균형 오류율 (순위 값)", "한 코퍼스 안에서 (뺀 생성기의 미탐지율 + 진짜 오경보율) / 2. Zeroth 안과 FLEURS 안의 값을 평균하고, 뺀 생성기 5개에 대해 다시 평균", "순위"],
          ["최악 미탐지율, 평균 미탐지율", "뺀 생성기의 가짜 중 임계값 아래로 떨어진 비율. 5개 생성기 중 가장 나쁜 값과 평균", "함께 보고"],
          ["진짜 오경보율", "Zeroth eval, FLEURS eval 의 진짜 중 임계값 이상인 비율", "함께 보고. 미탐지율만 낮추는 것을 막음"],
          ["EER", "임계값 없이 진짜와 가짜를 가르는 지점의 오류율", "보조"]], num_from=9)}
      <p>순위 값은 진짜와 가짜를 항상 <strong>같은 코퍼스 안에서</strong> 비교합니다. 같은 답만 내는 시스템, 코퍼스만 구분하는 시스템, 무작위 점수가 모두 {c50}% 가 되고, 미탐지만 낮추거나 오경보만 낮춰서는 값이 내려가지 않습니다. 순위 값 차이에는 부트스트랩 2,000회의 95% 구간을 함께 냅니다 (Zeroth 는 화자 단위, FLEURS 는 문장 단위로 다시 뽑음).</p>
      <p>거부 점수는 탐지 점수와 별개로, 입력이 학습 자료와 얼마나 다른지를 재는 값입니다. 거부 기준은 dev 의 아는 자료 중 5% 가 거부되는 지점으로 고정합니다. 측정하는 것은 처음 보는 생성기의 가짜와 처음 보는 조건의 진짜가 각각 얼마나 거부되는가입니다.</p>
      <p>EER 을 주 지표로 두지 않는 이유는, 임계값을 평가 자료에 맞춰 다시 고른 값이기 때문입니다. 실제로는 임계값을 미리 정해야 합니다. 평균만 보지 않는 이유는, 생성기 하나에서 전부 놓쳐도 평균은 낮게 나올 수 있기 때문입니다.</p>
      <pre><code>python scripts/run_logo.py --data_dir kdf_data --split eval                       # B1
python scripts/run_logo.py --data_dir kdf_data --split eval --scores_dir results/ft --tag ft   # 점수 파일로 채점
python scripts/run_board.py --data_dir kdf_data                                   # 순위표
python scripts/run_reject.py --data_dir kdf_data                                  # 거부 점수</code></pre>
      <p>평가 코드: <a href="{V2}/evaluation">evaluation</a>, <a href="{V2}/scripts">scripts</a></p>
    </section>

    <section id="baseline">
      <h2>Baseline</h2>
      {table(["시스템", "내용"], [
          ["B1 XLS-R 고정 특징 + 로지스틱 회귀", "다국어 음성 모델 XLS-R 300M 을 고정하고, 전 계층 평균 벡터 위에 로지스틱 회귀만 학습합니다. 학습이 몇 초면 끝나 조건을 많이 바꿔 볼 수 있습니다."],
          ["B2 XLS-R 미세 조정", "XLS-R 300M 전체를 Challenge 자료로 다시 학습합니다. 선형층 하나, 3 epoch, 증강 없음. B1 의 결론이 약한 탐지기 탓인지 확인하는 용도입니다."],
          ["B0 파일 통계만", "소리를 듣지 않고 무음 길이, 피크, 고주파 비율 같은 파일 통계 8개만 쓰는 로지스틱 회귀. 자료에 지름길이 있으면 이 행이 잘 나옵니다."],
          ["Z1a, Z1b AASIST", "영어 ASVspoof 2019 LA 로 학습된 공개 탐지기를 재학습 없이 적용합니다. Z1a 는 모델의 판정 그대로, Z1b 는 임계값만 dev 에서 정합니다."],
          ["참고 · Z2a, Z2b NII AntiDeepfake", "대규모 다국어 자료로 학습된 공개 탐지기 (MMS-300M) 를 재학습 없이 적용합니다. 공식 추론 코드를 쓰지 못해 가중치를 같은 구조의 모델에 옮겨 실은 비공식 이식입니다. 학습 자료에 FLEURS 진짜가 들어 있어 순위에서 뺍니다."],
          ["참고 · B3", "위 공개 탐지기의 고정 특징 위에 B1 과 같은 로지스틱 회귀. 같은 이유로 순위에서 뺍니다."],
          ["참고 · B1-C, B2-C", "FLEURS dev 의 절반을 학습에 넣은 두 코퍼스 학습. FLEURS 가 더는 처음 보는 코퍼스가 아니어서 순위에서 뺍니다."],
          ["참고 · B1+R, B1+N, B1+RN, B1-C+RN", "학습 파일에 울림 (R), 잡음 (N), 둘 다 (RN) 를 입힌 복사본을 섞어 B1 을 다시 학습합니다."]], num_from=9)}
      <p>Baseline 코드: <a href="{V2}/models/features.py">models/features.py</a>, <a href="{V2}/scripts/run_logo.py">scripts/run_logo.py</a>, <a href="{V2}/scripts/run_finetune.py">scripts/run_finetune.py</a>, <a href="{V2}/baseline">baseline/</a> (공개 탐지기), <a href="{V2}/scripts/run_aug.py">scripts/run_aug.py</a></p>
    </section>

    <section id="leaderboard">
      <h2>Leaderboard</h2>
      <h3>Track 1. 한 코퍼스로 학습, 생성기 하나씩 빼기</h3>
      <p>순위 값은 조건 안 균형 오류율입니다. 값은 %, seed 3개 평균, 낮을수록 좋고 {c50} 이 무작위 수준입니다. 회색 행은 순위 밖입니다.</p>
      {table(["System", "순위 값", "95% 구간", "최악 (뺀 생성기)", "Zeroth 안", "FLEURS 안"], lb_main, cls=lb_cls)}
      <p class="note">&quot;Zeroth 안&quot; 은 학습한 코퍼스, &quot;FLEURS 안&quot; 은 처음 보는 코퍼스 안에서 (뺀 생성기 미탐지 + 진짜 오경보) / 2 를 평균한 값입니다. B1 과 B2 의 순위 값 차이는 95% 구간이 {ci(dci['b1 - b2'])} 로 0 을 포함하지 않지만, 순위 값의 정의를 첫 채점 결과를 본 뒤에 정했으므로 두 모델의 순서는 주장하지 않습니다. 공개 탐지기 AASIST 두 행과 파일 통계만 쓰는 B0 는 구간이 {c50} 을 포함해 무작위 수준과 구분되지 않습니다. B0 가 무작위 수준이라는 것은 무음 길이, 피크 같은 파일 통계를 묶어 학습한 분류기로는 이 과제가 풀리지 않는다는 뜻입니다 (학습한 생성기와 코퍼스 안에서도 균형 오류율 {f(B['b0']['grid']['gen_seen_corpus_seen'])}%). 다만 생성기 하나만 놓고 통계 하나로 가르면 MMS-TTS 는 단독 EER {f(SH['zeroth']['mms_tts_kor']['eer'])}% 까지 갈리므로, 지름길이 전혀 없다고는 말하지 않습니다 (Dataset 표의 지름길 열). 참고 행 Z2a, Z2b, B3 는 비공식 이식이고 학습 자료에 FLEURS 진짜가 들어 있습니다.</p>
      <h3 id="improve">개선 방법 요약: 학습 자료만 바꿨을 때</h3>
      <p>기준 모델 B1, B2 의 구조는 그대로 두고 학습 자료만 바꾼 결과를 한 표에 모았습니다. 값은 %, 낮을수록 좋습니다. 순위 값과 최악은 이 순위표의 값이고, 최악은 뺀 생성기 가운데 가장 나쁜 칸입니다 (여섯 행 모두 {IMP_WORST}). 뒤의 세 열은 여섯 행 모두 학습에 쓰지 않은 세 번째 코퍼스 X1 에서 잰 값으로, 차례로 다섯 생성기 평균 균형 오류, 짝 진짜의 오경보, 가짜의 평균 미탐지입니다 (<a href="#x1fake">X1 의 가짜</a>).</p>
      {table(["System", "바꾼 것", "순위 값", "최악", "X1 균형 오류", "X1 오경보", "X1 미탐지"], rows_imp, num_from=2)}
      <ul class="plain">
{_li(IMP_LI)}      </ul>
      <p class="note">B1-C, B2-C 의 순위 값에는 이 모델들이 학습한 FLEURS 가 들어 있어 순위 밖 참고 행으로 둡니다. 학습에 넣지 않은 코퍼스에서의 근거는 X1 열입니다. X1 은 화자 1명, 문장 {XF['n']['sentences']}개로 만든 좁은 자료입니다. B2, B2-C 의 X1 열은 5종 전부로 다시 학습한 모델의 값입니다.</p>
      <h3>무엇이 새로운가에 따라 나눈 오류율</h3>
      <p>같은 균형 오류율을 생성기를 학습했는가, 코퍼스를 학습했는가로 네 칸에 나눈 값입니다.</p>
      {table(["System", "둘 다 앎", "생성기만 새것", "코퍼스만 새것", "둘 다 새것"], rows_grid, cls=[""] * len(ranked) + ["ctrl"] * len(refs))}
      <p class="note">B1 과 B2 는 다 아는 조건에서 {f(B['b1']['grid']['gen_seen_corpus_seen'])}%, {f(B['b2']['grid']['gen_seen_corpus_seen'])}% 이고, 코퍼스만 바뀌어도 {f(B['b1']['grid']['gen_seen_corpus_new'])}%, {f(B['b2']['grid']['gen_seen_corpus_new'])}% 로 무작위 수준에 가까워집니다.</p>
      <h3>보조 지표: ASVspoof 5 의 비용 함수로 다시 보기</h3>
      <p>순위 값은 임계값 한 지점의 오류율입니다. 같은 점수를 ASVspoof 5 Track 1 의 지표로도 계산했습니다. DCF 는 진짜를 가짜로 부르는 실수에 1.9배의 무게를 준 비용이고, 전부 통과시키는 시스템이 1.0 입니다. Cllr 은 점수의 크기까지 따지는 값이고 정보가 없는 점수가 1.0 입니다. 세 값은 평균 / Zeroth 안 / FLEURS 안입니다.</p>
      {table(["System", "순위 값", "minDCF", "고정 임계값 DCF", "Cllr"], rows_aux, cls=aux_cls)}
      <ul class="plain">
        <li>임계값을 평가 자료에서 다시 고르면 (minDCF) B1 과 B2 는 {f2(_ax['b1']['min_dcf']['within']['mean'])}, {f2(_ax['b2']['min_dcf']['within']['mean'])} 로 같아집니다. dev 에서 고정한 임계값으로는 FLEURS 안의 DCF 가 {f2(_ax['b1']['dcf_r1']['fleurs']['mean'])}, {f2(_ax['b2']['dcf_r1']['fleurs']['mean'])} 로, 전부 통과시키는 것보다 나쁩니다. 새 코퍼스에서의 실패는 큰 부분이 임계값이 맞지 않는 데서 옵니다.</li>
        <li>{mc_txt}</li>
      </ul>
      <p class="note">고정 임계값 DCF 는 ASVspoof 5 의 actDCF 와 같은 값이 아닙니다 (우리는 dev 에서 정한 임계값을 씁니다). Cllr 은 점수에서 임계값을 뺀 값을 보정 없이 썼습니다. 보조 지표는 seed 평균이고 구간은 내지 않았습니다. 정의와 예측은 <a href="{V2}/docs/EVAL_PLAN_AUX.md">EVAL_PLAN_AUX.md</a> 에 채점 전에 적었습니다.</p>
      <h3>미탐지율과 오경보율로 나눠 본 B1, B2</h3>
      {table(["System", "최악 미탐지", "평균 미탐지", "최악 EER", "Zeroth 오경보", "FLEURS 오경보"], lb1)}
      <p class="note">오경보 두 열은 5종 전부로 학습한 모델의 값입니다. 최악 미탐지율만 보면 B2 가 앞서지만, B2 는 FLEURS 의 진짜를 거의 전부 가짜로 부릅니다. 순위 값을 미탐지와 오경보의 균형으로 정한 이유입니다.</p>
      <h3>뺀 생성기별</h3>
      {table(["뺀 생성기", "B1 미탐지", "95% 구간", "B1 EER", "B1 FLEURS 오경보", "B2 미탐지", "95% 구간", "B2 EER", "B2 FLEURS 오경보"], rows_logo)}
      <h3>Track 2. 두 코퍼스로 학습 (FLEURS 조건)</h3>
      <p>5종 전부로 학습한 모델을 FLEURS eval 에서 잰 값입니다. 뒤의 두 열은 해당 생성기를 빼고 학습했을 때의 값입니다.</p>
      {table(["System / 학습 조건", "FLEURS 오경보", "평균 미탐지", "최악 미탐지", "Zeroth 오경보", "Qwen3-TTS 를 뺐을 때 EER", "OpenVoice v2 를 뺐을 때 미탐지"], lb2,
             cls=["ctrl" if "A:" in r[0] else "" for r in lb2])}
      <p class="note">조건 A 의 낮은 미탐지율은 탐지가 된 것이 아닙니다. FLEURS 음성을 진짜든 가짜든 거의 전부 가짜로 부른 결과입니다.</p>
      <h3>학습 때 울림과 잡음을 섞은 행 (참고)</h3>
      {table(["System", "순위 값", "seed 3개의 범위", "최악 (뺀 생성기)"], rows_augboard)}
      <p class="note">순위 값은 원본 조건에서만 잰 값입니다. 울림과 잡음 조건의 값은 <a href="#augment">개선 실험</a> 에 있습니다.</p>
      <!--endfold--><p>점수 파일과 JSON 결과: <a href="{V2}/results">results</a>. 이 페이지의 모든 수치는 <code>results/summary.json</code> 에서 읽어 만들었습니다.</p>
    </section>

    <section id="analysis">
      <h2>결과 분석</h2>
      <h3>1. 생성기를 늘리면 평균은 내려가지만 최악은 남는다</h3>
      <p>가짜 학습 파일 수를 약 {n(round(SC['1']['n_fake']))}개로 고정하고 학습 생성기의 종류만 늘렸습니다 (B1).</p>
      <figure>{bars()}<figcaption>학습 생성기 수에 따른 뺀 생성기의 미탐지율 (B1, eval). 평균은 {f(SC['1']['mean_miss_R1'])}% 에서 {f(SC['4']['mean_miss_R1'])}% 로 내려가지만, 가장 나쁜 생성기 (Qwen3-TTS) 는 계속 {f(min(SC[k]['worst_miss_R1'] for k in SC))}% 이상 놓칩니다.</figcaption></figure>
      {table(["학습 생성기", "평균 미탐지", "최악 미탐지", "평균 미탐지 (진짜 기준 임계값)", "평균 EER", "최악 EER"], rows_scale)}
      <p>Qwen3-TTS 를 빼면 B1 은 {f(qf['miss_R1'])}%, B2 는 {f(qt['miss_R1'])}% 를 놓칩니다. 나머지 네 생성기는 빼도 B1 {f(min(others_f))}~{f(max(others_f))}%, B2 {f(min(others_t))}~{f(max(others_t))}% 입니다. Qwen3-TTS 는 음성을 코덱 토큰으로 만드는 최신 계열이고, 코덱 기반 합성을 기존 탐지기가 놓친다는 CodecFake 의 보고와 같은 방향입니다. 다만 생성기가 5종뿐이라 &quot;최신 계열이라서&quot; 라고 단정하지 않습니다.</p>
      <h3>2. 다른 코퍼스의 진짜를 가짜로 부른다: B1 은 Qwen3-TTS 를 학습했을 때만, B2 는 항상</h3>
      <p>5종 전부로 학습한 모델은 Zeroth 진짜를 {f(LF['all']['fa_zeroth_R1'])}% (B1), {f(LT['all']['fa_zeroth_R1'])}% (B2) 만 가짜로 부르지만, FLEURS 진짜는 {f(LF['all']['fa_fleurs_R1'])}% (B1), {f(LT['all']['fa_fleurs_R1'])}% (B2) 를 가짜로 부릅니다. B1 에서 이 오경보는 Qwen3-TTS 를 학습에 넣었을 때만 생깁니다. Qwen3-TTS 를 넣은 네 조건에서는 {f(min(fa_f))}~{f(max(fa_f))}% 이고, Qwen3-TTS 를 빼고 나머지 넷으로 학습하면 {f(qf['fa_fleurs_R1'])}% 로 내려갑니다. 그 대신 Qwen3-TTS 를 {f(qf['miss_R1'])}% 놓칩니다. 가장 가르기 어려운 생성기를 가짜로 가르도록 학습하면 판정 경계가 학습한 진짜 (Zeroth) 에 바짝 붙고, 그 밖의 진짜 음성이 가짜 쪽으로 넘어가는 것으로 해석합니다. 학습 조합 31개로 넓혀도 같습니다. Qwen3-TTS 를 넣은 {len(nf_fa[True])}개 조합은 FLEURS 진짜의 {rng(nf_fa[True])}% 를 가짜로 부르고, 넣지 않은 {len(nf_fa[False])}개 조합은 Qwen3-TTS 를 {rng(nf_qm[False])}% 놓칩니다. B1 에는 Qwen3-TTS 를 잡으면서 FLEURS 진짜를 통과시키는 조합이 없습니다. 미세 조정한 B2 는 Qwen3-TTS 를 빼고 학습해도 가짜로 부릅니다 (모든 조건에서 {f(min(fa_t))}~{f(max(fa_t))}%). 학습에 한 번도 쓰지 않은 새 생성기 Chatterbox 도 Qwen3-TTS 를 넣은 조합에서만 잡혔습니다. Supertonic 3 은 Qwen3-TTS 없이도 일부 조합에서 잡혔습니다 (<a href="#newgen-folds">새 생성기 절</a>).</p>
      <h3>3. 두 코퍼스로 학습하면 넣은 코퍼스의 오경보는 사라지지만 생성기 문제는 남는다</h3>
      <p>FLEURS 진짜만 학습에 더하면 (조건 B) 오경보는 사라지지만 FLEURS 조건의 가짜를 놓칩니다 (B1 평균 {f(TF['all']['B']['mean_miss_fleurs'])}%). 진짜와 가짜를 모두 더하면 (조건 C) 오경보 {f(TF['all']['C']['fa_fleurs'])}%, 평균 미탐지 {f(TF['all']['C']['mean_miss_fleurs'])}% 로 둘 다 내려갑니다. 그러나 조건 C 에서도 Qwen3-TTS 를 빼면 FLEURS 안에서 EER 이 {f(TF['held_out']['C']['qwen3_tts']['eer_fleurs'])}% (B1), {f(TT['held_out']['C']['qwen3_tts']['eer_fleurs'])}% (B2) 이고, OpenVoice v2 를 빼면 {f(TF['held_out']['C']['openvoice_v2']['miss_fleurs'])}% (B1), {f(TT['held_out']['C']['openvoice_v2']['miss_fleurs'])}% (B2) 를 놓칩니다. 그리고 사라지는 것은 학습에 넣은 코퍼스의 오경보입니다. 학습에 넣지 않은 코퍼스에서는 B1-C 의 오경보가 X1 {f(exs['b1_C']['fa_logo']['human_slr97'])}%, 전화 음성 X2 {f(exs['b1_C']['fa_logo']['human_minds14'])}% 입니다 (5번).</p>
      <h3>4. 강한 탐지기가 더 낫지 않았다</h3>
      <p>B2 는 B1 보다 최악 미탐지율이 낮지만 ({f(LT['worst_miss_R1'])}% 대 {f(LF['worst_miss_R1'])}%), 뺀 Qwen3-TTS 의 EER 은 더 나쁘고 ({f(qt['eer'])}% 대 {f(qf['eer'])}%), 두 코퍼스 학습에서도 평균 미탐지가 더 높습니다 ({f(TT['all']['C']['mean_miss_fleurs'])}% 대 {f(TF['all']['C']['mean_miss_fleurs'])}%). 지금까지의 결론은 탐지기가 약해서 나온 것이 아닙니다.</p>
      <h3>5. 진짜 음성 코퍼스 두 곳을 더해도 같은 모양이다</h3>
      <p>FLEURS 한 곳만으로는 &quot;처음 보는 조건의 진짜&quot; 를 말하기 어려워 X1 과 X2 를 더 쟀습니다. 값은 생성기를 하나씩 뺀 다섯 모델의 평균 오경보율 (%) 이고, 괄호는 95% 구간입니다.</p>
      {table(["System", "Zeroth", "FLEURS", "X1 낭독", "X2 전화"], rows_ext)}
      <p>X1 을 녹음한 방으로 나누면 차이가 뚜렷합니다. 화자 그룹, 기기, 대본이 같고 방만 다릅니다.</p>
      {table(["System", "원룸", "무향실", "무용실"], rows_x1room)}
      <ul class="plain">
        <li>B1 의 X1 오경보는 전부 울림이 없는 무향실에서 나옵니다. 공개 탐지기 AASIST (Z1b) 는 반대로 울림이 있는 두 방에서 진짜를 가짜로 부릅니다. 탐지기가 반응하는 것은 코퍼스의 이름이 아니라 녹음의 음향 조건입니다.</li>
        <li>B1 의 학습 조합 31개를 모두 돌려 학습 생성기 수별로 평균하면, Qwen3-TTS 를 학습에 넣지 않은 조합의 오경보는 FLEURS {rng([x['fleurs'] for x in without_q])}%, X1 {rng([x['human_slr97'] for x in without_q])}%, X2 {rng([x['human_minds14'] for x in without_q])}% 이고, 넣은 조합은 FLEURS {rng([x['fleurs'] for x in with_q])}%, X1 {rng([x['human_slr97'] for x in with_q])}%, X2 {rng([x['human_minds14'] for x in with_q])}% 입니다. 대신 Qwen3-TTS 를 빼고 나머지 넷으로 학습하면 Qwen3-TTS 를 {f(B['b1']['per_generator']['qwen3_tts']['miss_z'])}% 놓칩니다. &quot;처음 보는 생성기를 잘 잡는다&quot; 와 &quot;다른 코퍼스의 진짜를 가짜로 부른다&quot; 는 같은 상태의 두 면입니다.</li>
        <li>대규모 공개 탐지기 Z2a 는 판정 그대로 쓰면 네 코퍼스의 진짜를 {rng(list(exs['nii_asis']['fa_logo'].values()))}% 만 가짜로 부르지만, Qwen3-TTS 는 Zeroth 조건에서 {f(B['nii_asis']['per_generator']['qwen3_tts']['miss_z'])}%, FLEURS 조건에서 {f(B['nii_asis']['per_generator']['qwen3_tts']['miss_f'])}% 놓칩니다. Qwen3-TTS 가 가장 어렵다는 것은 직접 학습한 탐지기만의 사정이 아닙니다. 임계값을 dev 에서 다시 잡은 Z2b 는 FLEURS, X1, X2 의 진짜를 {rng([exs['nii_cal']['fa_logo'][k] for k in ['fleurs', 'human_slr97', 'human_minds14']])}% 가짜로 부릅니다.</li>
        <li>두 코퍼스로 학습한 B1-C 는 학습에 없던 X1 의 오경보도 {f(exs['b1_C']['fa_logo']['human_slr97'])}% 로 없애지만, 전화 음성 X2 는 {f(exs['b1_C']['fa_logo']['human_minds14'])}% 가 남습니다.</li>
      </ul>
      <p class="note">B2 와 B2-C 는 처음 학습한 모델을 저장하지 않아, 같은 설정으로 다시 학습한 모델로 쟀습니다. 오경보는 B2 가 X1 {f(_b2("b2", "fa/x1/c0"))}%, X2 {f(_b2("b2", "fa/x2/c0"))}%, B2-C 가 X1 {f(_b2("b2_C", "fa/x1/c0"))}%, X2 {f(_b2("b2_C", "fa/x2/c0"))}% 입니다 (표는 <a href="#newgen">새 생성기 절</a>의 끝). X1 은 화자 그룹 하나, X2 는 코퍼스와 전화 대역이 함께 바뀌는 자료입니다.</p>
      <h3 id="processing">6. 처리를 거친 진짜 음성: 무엇을 통과했는가에 따라 다르다</h3>
      <p>Zeroth 의 진짜 음성에 처리를 입힌 뒤의 오경보율입니다 (%, 생성기를 하나씩 뺀 다섯 모델의 평균). 학습에는 처리하지 않은 원본만 썼습니다. 마지막 두 열은 사람의 발화를 음성 변환기에 넣되 목표 화자를 본인으로 둔 것으로, 화자는 바뀌지 않고 변환기의 복원 단계만 통과한 음성입니다.</p>
      {table(["System", "원본", "μ-law", "Vocos", "BigVGAN", "kNN-VC 통과", "OpenVoice v2 통과"], rows_proc)}
      <ul class="plain">
        <li>전화 코덱 (μ-law) 과 일반 보코더 (Vocos, BigVGAN) 를 통과한 진짜는 직접 학습한 B1, B2 가 {rng(proc_own)}% 만 가짜로 부릅니다. 뺀 생성기의 미탐지율도 처리에 따라 {rng(proc_miss)}% (B1) 로 거의 같습니다.</li>
        <li>공개 탐지기 Z2a 는 Vocos 를 통과한 진짜의 {f(B['nii_asis']['fa_by_processing_logo']['human/vocos'])}% 를 가짜로 부릅니다. 이 모델은 보코더를 통과한 진짜 음성을 가짜로 두고 학습했으므로, 오류라기보다 정답 정의의 차이입니다. 같은 모델의 특징을 쓰는 B3 도 {f(B['b3']['fa_by_processing_logo']['human/vocos'])}% 입니다.</li>
        <li>학습한 음성 변환기의 복원 단계를 통과한 진짜는 직접 학습한 모델 다섯이 모두 {f(min(proc_dec))}% 이상 가짜로 부릅니다. 탐지기가 배운 것은 &quot;누가 말했는가&quot; 가 아니라 &quot;이 생성기를 거쳤는가&quot; 에 가깝습니다. 이 칸을 진짜로 둘지는 정의의 문제라 순위 값에는 넣지 않았습니다.</li>
      </ul>
      <h3>가설 판정</h3>
      <p>eval 을 보기 전에 가설 다섯 개를 적어 두었습니다 (<a href="{V2}/docs/EVAL_PLAN.md">EVAL_PLAN.md</a>). 처음에는 생성기 4종으로 채점했고, Qwen3-TTS 를 더한 5종으로 다시 채점했습니다. 5종 판정은 4종 결과를 본 뒤의 것입니다.</p>
      {table(["가설", "4종 (사전)", "5종 (사후)"], [
          ["H1 학습한 생성기는 잡고 뺀 생성기는 평균 20% 이상 놓친다", f"지지 (평균 {f(L4['mean_miss_R1'])}%)", f"지지 (평균 {f(LF['mean_miss_R1'])}%, 기준을 겨우 넘음)"],
          ["H2 파일 수가 같아도 생성기 종류가 많을수록 덜 놓친다", "지지", f"지지 ({f(SC['1']['mean_miss_R1'])} &gt; {f(SC['2']['mean_miss_R1'])} &gt; {f(SC['3']['mean_miss_R1'])})"],
          ["H3 진짜 음성 기준 임계값이 미탐지를 줄인다", f"지지 ({f(L4['mean_miss_R2'])}% 대 {f(L4['mean_miss_R1'])}%)", f"3개 학습에서만 지지 ({f(SC['3']['mean_miss_R2'])}% 대 {f(SC['3']['mean_miss_R1'])}%)"],
          ["H4 FLEURS 진짜의 오경보는 5% 이하다", "부분 지지", f"<strong>기각</strong> (5개 조건 중 4개가 {f(min(fa_f))}% 이상. Qwen3-TTS 를 뺀 조건은 {f(qf['fa_fleurs_R1'])}%)"],
          ["H5 EER 은 낮은데 고정 임계값에서는 놓친다", "지지", f"<strong>기각</strong> (Qwen3-TTS 는 EER 도 {f(SC['3']['per_generator']['qwen3_tts']['eer'])}%)"]], num_from=9)}
      <p class="note">두 코퍼스 학습과 미세 조정 실험은 eval 을 본 뒤에 설계한 탐색적 실험입니다. 설정과 예측은 채점 전에 적었고 (<a href="{V2}/docs/EVAL_PLAN_2CORPUS.md">EVAL_PLAN_2CORPUS.md</a>, <a href="{V2}/docs/EVAL_PLAN_FT.md">EVAL_PLAN_FT.md</a>), 예측 10개 중 9개가 맞았습니다. 틀린 하나는 조건 A 의 미탐지율로 적은 예측으로, 위 표 아래의 주의와 같은 이유입니다. 그 뒤의 실험도 같은 방식으로 예측을 먼저 적었고, 판정은 <a href="#predictions">개선 실험의 끝</a> 에 모았습니다.</p>
    </section>

    <section id="reject">
      <h2>거부 점수: 모르는 것을 모른다고 하는가</h2>
      <p>거부 점수는 <strong>처음 보는 가짜</strong>에는 반응하고, 녹음 조건만 다른 <strong>진짜</strong>에는 반응하지 않아야 한다. B1 의 특징에서 세 가지 점수를 측정했다.</p>
      {table(["점수", "뜻"], [
          ["maha", "마할라노비스 거리. 학습 자료가 특징 공간에서 이루는 덩어리의 중심에서 얼마나 먼가"],
          ["knn", f"학습 자료 중 가장 가까운 {RJ['settings']['k']}개까지의 거리"],
          ["conf", "탐지 점수가 임계값에 얼마나 가까운가. 가까울수록 판정에 자신이 없다고 봄"]], num_from=9)}
      <figure>{reject_fig()}<figcaption>maha 가 거부한 비율 (%). 생성기를 하나씩 뺀 다섯 모델의 평균이고, 거부 기준은 dev 의 아는 자료 5% 가 거부되는 지점입니다. 두 종류를 구분하려면 빨간 막대가 길고 초록 막대가 짧아야 합니다.</figcaption></figure>
      {table(["거부된 비율 (%)", "maha", "knn", "conf"], rows_rej, cls=rej_cls)}
      <ul class="plain">
        <li>maha 는 처음 보는 코퍼스의 진짜를 {rng([EX['reject']['maha'][f'reject/{k}'] for k in ['fleurs', 'human_slr97', 'human_minds14']])}% 거부합니다. 학습에서 뺀 Qwen3-TTS 의 가짜는 {f(qrej['reject/new_fake'])}%, XTTS-v2 는 {f(RJ['per_generator']['maha']['xtts_v2']['reject/new_fake'])}% 만 거부합니다. Qwen3-TTS 가짜의 {f(qrej['pass/new_fake'])}% 는 거부도 탐지도 되지 않고 진짜로 통과합니다.</li>
        <li>knn 과 conf 도 방향이 같습니다. 처음 보는 코퍼스의 진짜는 {rng([EX['reject'][m][f'reject/{k}'] for m in ['knn', 'conf'] for k in ['fleurs', 'human_slr97', 'human_minds14']])}% 거부하고, 학습에서 뺀 Qwen3-TTS 의 가짜는 {f(RJ['per_generator']['knn']['qwen3_tts']['reject/new_fake'])}%, {f(RJ['per_generator']['conf']['qwen3_tts']['reject/new_fake'])}% 만 거부합니다.</li>
        <li>코퍼스를 맞춰 비교해도 같습니다. FLEURS 문장으로 만든 뺀 생성기의 가짜를 maha 는 {rng(rej_same['maha']['new_fake_fleurs'])}% 거부하고, 같은 모델이 FLEURS 진짜는 {rng(rej_same['maha']['fleurs_real'])}% 거부합니다. 반응 대상은 생성 여부가 아니라 녹음 조건이다.</li>
        <li>거부를 탐지에 결합하면 (거부되지 않고 임계값 아래일 때만 진짜로 통과) 순위 값이 {f(rjs['maha']['rank_within_plain'])} 에서 maha {f(rjs['maha']['rank_within_combined'])}, knn {f(rjs['knn']['rank_within_combined'])}, conf {f(rjs['conf']['rank_within_combined'])} 로 모두 나빠집니다.</li>
      </ul>
      <h3>설정과 특징을 바꿔도 같은가</h3>
      <p>위 결과는 설정 하나에서 나왔습니다. maha 의 공분산 축소 네 값, knn 의 이웃 수 네 값, 거부 기준 분위수 세 값을 바꾸고, 대규모 탐지 학습을 거친 B3 의 특징에서도 같은 측정을 했습니다 (특징마다 24개 설정). 아래는 분위수 0.95 의 값입니다.</p>
      <h4>B1 의 특징 (XLS-R 300M)</h4>
      {table(SENS_HEAD, rows_sens_b1)}
      <h4>B3 의 특징 (NII MMS-300M)</h4>
      {table(SENS_HEAD, rows_sens_b3)}
      <p class="note">값은 거부된 비율 (%) 입니다. &quot;뺀 Qwen 가짜&quot; 는 학습에서 뺀 Qwen3-TTS 의 가짜이고, AUROC 는 새 코퍼스의 진짜 대 그 가짜입니다.</p>
      <ul class="plain">
        <li>{sens_x} AUROC 도 모두 50 미만입니다 (50 미만이면 진짜 쪽이 학습 자료에서 더 멉니다).</li>
        <li>B3 의 특징에서는 처음 보는 Qwen3-TTS 가짜가 학습 자료에서 더 떨어져 보입니다. 그래도 24개 중 {_PA['RS4']['n_hold']}개 설정에서 X1, X2 의 진짜가 더 많이 거부됩니다. B3 의 백본은 FLEURS 진짜를 학습했으므로 이 특징에서 FLEURS 는 처음 보는 코퍼스가 아닙니다.</li>
        <li>예외. {sens_w}</li>
        <li>{devsel_txt}</li>
      </ul>
      <!--endfold--><p><strong>요약.</strong> B1 의 특징에서는 모든 설정에서 거부 점수가 처음 보는 조건의 진짜에 더 크게 반응한다. B3 의 특징에는 약하게 구분하는 설정이 하나 있으나 dev 만으로는 고를 수 없다.</p>
      <p class="note">첫 측정의 설정 (공분산 축소 {RJ['settings']['shrink']}, 이웃 {RJ['settings']['k']}개, 분위수 {RJ['settings']['q']}): <a href="{V2}/docs/EVAL_PLAN_BOARD.md">EVAL_PLAN_BOARD.md</a>. 설정 격자: <a href="{V2}/docs/EVAL_PLAN_AUX.md">EVAL_PLAN_AUX.md</a>.</p>
    </section>

    <section id="newgen">
      <h2>학습에 없던 새 생성기 2종</h2>
      <p>학습과 dev 에 넣지 않은 생성기 2종으로 같은 eval 문장을 생성했다. 탐지기와 임계값은 5종을 모두 학습한 조건 그대로이다. 설정: <a href="{V2}/docs/EVAL_PLAN_NEWGEN.md">EVAL_PLAN_NEWGEN.md</a>.</p>
      {table(["생성기", "종류", "라이선스", "eval (Zeroth)", "eval (FLEURS)", "글자 오류율 % (Zeroth / FLEURS)", "지름길 최저 단독 EER % (Zeroth / FLEURS)"], rows_ng_gen, num_from=3)}
      <p class="note">Supertonic 3 의 가중치 라이선스는 기계가 만든 음성임을 밝히도록 요구합니다. 이 절의 가짜 음성은 모두 기계가 만든 것입니다. Chatterbox 의 출력에는 배포본의 워터마크가 그대로 들어 있습니다.</p>
      <h3>탐지: 미탐지 / 진짜 오경보 (%)</h3>
      {table(["시스템", "Supertonic 3, Zeroth 안", "Supertonic 3, FLEURS 안", "Chatterbox, Zeroth 안", "Chatterbox, FLEURS 안"], rows_ng)}
      <ul class="plain">
        <li>B1 은 새 생성기를 거의 다 잡았다. Zeroth 안의 미탐지는 Supertonic 3 {f(_ngb1['supertonic3']['miss'])}%, Chatterbox {f(_ngb1['chatterbox']['miss'])}% 입니다. 단, Qwen3-TTS 를 학습에 넣은 모델의 결과이다 (<a href="#newgen-folds">아래</a>).</li>
        <li>FLEURS 안의 미탐지 0 은 탐지 성공이 아니다. 같은 임계값에서 FLEURS 진짜의 {f(_ngb1['supertonic3_fleurs']['fa_real'])}% 가 가짜로 판정됩니다.</li>
        <li>B2 와 B2-C 는 같은 설정으로 다시 학습한 모델입니다 (5종 전부 조건, seed 3개). 순위표의 B2 행은 처음 학습한 모델의 값 그대로이고, 다시 학습한 모델은 기존 칸의 균형 오류가 Zeroth 안 {f(_b2chk['b2']['balanced_zeroth_fleurs_retrained'][0])} (처음 {f(_b2chk['b2']['balanced_zeroth_fleurs_november'][0])}), FLEURS 안 {f(_b2chk['b2']['balanced_zeroth_fleurs_retrained'][1])} (처음 {f(_b2chk['b2']['balanced_zeroth_fleurs_november'][1])}) 입니다. 이 표는 순위표에 넣지 않습니다.</li>
      </ul>
      <h3 id="newgen-folds">Chatterbox 는 Qwen3-TTS 를 학습에 넣은 조합에서만 잡힌다</h3>
      <p>위 표는 5종을 모두 학습한 모델의 값입니다. 학습 생성기의 조합을 바꿔 같은 새 가짜를 다시 채점했습니다. B1 은 조합 31개 전부, B1-C 와 B3 는 하나씩 뺀 조건입니다. 임계값은 조합마다 dev 에서 정했고, 새 생성기에는 아무것도 맞추지 않았습니다.</p>
      {table(["B1 의 학습 생성기 수", "Qwen3-TTS", "조합 수", "Chatterbox 미탐지 (Zeroth 안)", "Supertonic 3 미탐지 (Zeroth 안)", "FLEURS 진짜 오경보"], rows_nf_k, num_from=2)}
      {table(["모델과 학습 조건 (%)", "Chatterbox 미탐지 (95% 구간)", "Supertonic 3 미탐지 (95% 구간)", "FLEURS 진짜 오경보", "Qwen3-TTS 미탐지"], rows_nf_loo)}
      <ul class="plain">
        <li>B1 은 Qwen3-TTS 를 학습에 넣은 {len(nf_cb[True])}개 조합 모두에서 Chatterbox 를 {rng(nf_cb[True])}% 만 놓치고, 넣지 않은 {len(nf_cb[False])}개 조합 모두에서 {rng(nf_cb[False])}% 놓칩니다. Chatterbox 를 잡는지를 가른 것은 학습한 생성기의 수가 아니라 Qwen3-TTS 를 학습했는가입니다.</li>
        <li>같은 선이 오경보도 가릅니다. Qwen3-TTS 를 넣은 조합은 FLEURS 진짜의 {rng(nf_fa[True])}% 를 가짜로 부르고, 넣지 않은 조합은 {rng(nf_fa[False])}% 입니다. 한 코퍼스로 학습한 B1 에는 Chatterbox 미탐지와 FLEURS 오경보가 둘 다 낮은 조합이 하나도 없습니다.</li>
        <li>두 코퍼스로 학습한 B1-C 는 5종을 모두 학습하면 Chatterbox {f(_nfc('b1_C', 'all')['cells']['chatterbox']['miss']['mean'])}%, FLEURS 오경보 {f(_nfc('b1_C', 'all')['fa_fleurs']['mean'])}% 로 둘 다 낮습니다. 하지만 Qwen3-TTS 를 빼면 B1-C 도 Chatterbox 를 {f(_nfc('b1_C', 'without_qwen3_tts')['cells']['chatterbox']['miss']['mean'])}% 놓칩니다. 두 코퍼스 학습이 없애는 것은 오경보이고, 처음 보는 생성기를 잡는 능력은 여전히 어떤 생성기를 학습했는가에 달려 있습니다.</li>
        <li>대규모 탐지 학습을 거친 특징을 쓰는 B3 는 Qwen3-TTS 를 빼도 새 생성기를 잡습니다 (Chatterbox {f(_nfc('b3', 'without_qwen3_tts')['cells']['chatterbox']['miss']['mean'])}%). 그 조건에서 Qwen3-TTS 자신은 {f(_nfc('b3', 'without_qwen3_tts')['miss_zeroth_known']['qwen3_tts'])}% 놓칩니다. Qwen3-TTS 를 넣으면 FLEURS 오경보가 {f(_nfc('b3', 'without_qwen3_tts')['fa_fleurs']['mean'])}% 에서 {rng(_b3q)}% 로 오르는 것은 B1 과 같습니다.</li>
        <li>Supertonic 3 은 다릅니다. Qwen3-TTS 를 넣지 않아도 MMS-TTS 와 XTTS-v2 를 함께 학습한 {len(nf_sup[True])}개 조합은 {_supz(nf_sup[True])}% 만 놓치고, 그 조합들의 FLEURS 오경보는 {rng([v['fa_fleurs']['mean'] for v in nf_sup[True]])}% 입니다. 나머지 {len(nf_sup[False])}개 조합은 {_supz(nf_sup[False])}% 놓칩니다. 넷으로 학습한 B1 의 미탐지는 20% 아래이다 ({f(_PQ['NQ2']['b1_without_qwen_miss_zeroth'])}%). 다만 Supertonic 3 와 MMS-TTS 는 둘 다 고주파 비율 하나만으로 진짜와 어느 정도 갈리는 생성기여서 (단독 EER {f(S['newgen']['shortcut']['zeroth']['supertonic3']['lowest']['eer'])}%, {f(SH['zeroth']['mms_tts_kor']['eer'])}%), 탐지기가 합성 흔적을 본 것인지 그 통계를 본 것인지는 가리지 못했습니다.</li>
        <li>B2 는 하나씩 뺀 조건의 모델이 없어 새 생성기를 조합별로 재지 못했습니다 (미실행).</li>
      </ul>
      <h3>워터마크 점검</h3>
      <p>Chatterbox 는 출력에 귀에 들리지 않는 표식 (워터마크) 을 넣습니다. 탐지기가 이 표식에 반응한 것인지 보려고, 같은 워터마크를 진짜 음성에 넣어 오경보가 오르는지 쟀습니다. &quot;대조&quot; 는 워터마크 없이 같은 리샘플링만 거친 것입니다.</p>
      {table(["진짜가 가짜로 판정된 비율 (%)", "Zeroth 대조", "Zeroth 워터마크", "차이 (95% 구간)", "FLEURS 대조", "FLEURS 워터마크", "차이 (95% 구간)"], rows_wm)}
      <ul class="plain">
        <li>B1 과 B1-C 는 워터마크가 든 진짜를 가짜로 부르지 않습니다. 이 둘이 Chatterbox 를 잡은 것은 워터마크만으로는 설명되지 않습니다.</li>
        <li>NII 계열 (Z2b, B3) 은 FLEURS 에서 워터마크만으로 오경보가 오릅니다. 이 시스템들의 Chatterbox 결과에는 워터마크의 몫이 섞여 있을 수 있습니다.</li>
        <li>워터마크는 공개 형식 (16 kHz) 으로 바꾼 뒤에도 검출기가 {f(WM['data']['human']['detector_says_watermarked_percent']['wm'])}% 찾아냅니다. 워터마크와 합성 흔적이 함께 있을 때의 효과는 이 점검으로 알 수 없습니다.</li>
      </ul>
      <h3>다시 학습한 B2 로 본 추가 코퍼스와 울림</h3>
      {table(["진짜 오경보 (%)", "B2", "B2-C"], rows_b2x)}
      {table(["B2 (%)", "원본", "약한 울림", "강한 울림", "잡음 30 dB", "잡음 20 dB"], rows_b2r)}
      <ul class="plain">
        <li>B2 도 B1 과 같은 모양입니다. 학습에 없던 코퍼스의 진짜를 가짜로 부르고 (X1 {f(_b2("b2", "fa/x1/c0"))}%, X2 {f(_b2("b2", "fa/x2/c0"))}%), 두 코퍼스로 학습하면 내려갑니다 (X1 {f(_b2("b2_C", "fa/x1/c0"))}%, X2 {f(_b2("b2_C", "fa/x2/c0"))}%).</li>
        <li>약한 울림을 입히면 X1 무향실 진짜의 오경보가 {f(_b2("b2", "fa/x1_anechoic/c0"))}% 에서 {f(_b2("b2", "fa/x1_anechoic/rvb_s"))}% 로 내려가지만, 같은 울림에서 Qwen3-TTS 가짜의 미탐지는 {f(_b2("b2", "miss/qwen3_tts/c0"))}% 에서 {f(_b2("b2", "miss/qwen3_tts/rvb_s"))}% 로 오릅니다.</li>
        <li>B2 는 Chatterbox 를 Zeroth 안에서 {f(_b2("b2", "new/chatterbox/miss"))}% 놓쳤습니다.</li>
      </ul>
      <p class="note">임계값은 다시 학습한 모델 자신의 dev 점수에서 같은 규칙으로 정했습니다. 구간은 내지 않았고, 계산으로 만든 방의 조건은 분석하지 않았습니다 (미실행).</p>
      <h3>거부 점수 (B1 의 특징, 첫 측정과 같은 설정)</h3>
      {table(["거부된 비율 (%)", "maha", "knn", "conf"], rows_ng_rej)}
      <ul class="plain">
        <li>새 생성기에서도 방향이 같습니다. maha 는 X1 진짜 {f(_nr['maha']['reject/x1_real'])}%, X2 진짜 {f(_nr['maha']['reject/x2_real'])}% 를 거부하고, Zeroth 문장의 새 가짜는 Supertonic 3 {f(_nr['maha']['reject/supertonic3'])}%, Chatterbox {f(_nr['maha']['reject/chatterbox'])}% 를 거부합니다.</li>
        <li>새 코퍼스의 진짜 대 새 가짜의 AUROC 는 maha 에서 {rng([v for k, v in _nr['maha'].items() if k.startswith('auroc/')])} 로 모두 50 미만입니다. 거부 점수는 여기서도 처음 보는 조건의 진짜에 더 크게 반응합니다.</li>
      </ul>
    </section>

    <section id="acoustic">
      <h2>울림과 잡음: 탐지기는 무엇에 반응하는가</h2>
      {PROV}
      <p>방이 바뀌면 음량과 잡음도 함께 바뀌므로, <strong>같은 녹음</strong>에 울림과 잡음만 입혀 다시 채점했다. 모델과 임계값은 그대로이다. 진짜 행은 오경보율, 가짜 행은 5종을 모두 학습한 B1 의 미탐지율 (%).</p>
      {table(["B1"] + [RNAME[c] for c in REN], rows_cond)}
      <ul class="plain">
        <li><strong>진짜 쪽.</strong> 무향실 진짜의 오경보는 {f(PV['RV1']['c0'])}% 에서 강한 울림을 입히면 {f(PV['RV1']['rvb_l'])}%, 20 dB 잡음을 입히면 {f(PV['RV3']['noise20'])}% 로 줄어듭니다. 양쪽에서 줄었으므로 단서는 &quot;울림 없음&quot; 이 아니라 &quot;깨끗함 전반&quot; 이다. FLEURS 와 X2 의 오경보도 강한 울림에서 {f(-PV['RV8']['fleurs_change_rvb_l']['mean'])}%p, {f(-PV['RV8']['x2_change_rvb_l']['mean'])}%p 줄어듭니다.</li>
        <li><strong>가짜 쪽.</strong> 같은 울림을 가짜에 입히면 학습한 생성기 다섯 종 모두를 {rng([b1r['seen'][g]['rvb_l']['mean'] for g in GENS])}% 놓칩니다. B1 은 울림이 있으면 진짜 쪽으로 판정한다.</li>
        <li><strong>계산한 방.</strong> 거울상 방법으로 계산한 강의실에서도 무향실 진짜의 오경보는 {f(PM['RM1']['room_l'])}%, 가짜 미탐지는 {rng([b1r['seen'][g]['room_l']['mean'] for g in GENS])}% 입니다.</li>
        <li><strong>공개 탐지기.</strong> AASIST (Z1b) 는 무향실 진짜의 오경보가 {f(PV['RV6']['c0'])}% 에서 강한 울림 {f(PV['RV6']['rvb_l'])}%, 강의실 {f(PM['RM4']['room_l'])}% 로 오릅니다. Z2a 의 진짜 오경보는 인공 울림과 잡음에서 최대 {f(PV['RV7']['max_false_alarm'])}%, 계산한 방에서 최대 {f(PM['RM8']['max_false_alarm'])}% 입니다.</li>
        <li><strong>거부 점수.</strong> 학습한 코퍼스인 Zeroth 의 진짜도 강한 울림을 입히면 maha 가 {f(PV['RV9']['maha_reject_zeroth_rvb_l'])}% 거부합니다 (원본은 {f(PV['RV9']['maha_reject_zeroth_c0'])}%). 거부 점수가 재는 것은 녹음 조건의 변화입니다.</li>
      </ul>
      <p class="note">울림과 잡음은 계산으로 생성 (실제 방의 재녹음 아님). 설정: <a href="{V2}/docs/EVAL_PLAN_REVERB.md">EVAL_PLAN_REVERB.md</a>, <a href="{V2}/docs/EVAL_PLAN_ROOM.md">EVAL_PLAN_ROOM.md</a>. X1 파일은 라이선스 때문에 비공개.</p>
    </section>

    <section id="augment">
      <h2>개선 실험: 학습 때 울림과 잡음을 섞으면</h2>
      {PROV}
      <p>train 과 dev 의 진짜와 가짜에 같은 무작위 울림, 잡음을 입힌 복사본 {n(AG['n_copies'])}개를 만들어 B1 을 다시 학습했습니다 (B1+RN). 평가에 쓰는 울림 중 방 세 개는 학습 때 쓴 것과 만드는 방식이 다릅니다. 두 코퍼스 학습에도 같은 복사본 {n(TC['n_copies_fleurs'])}개를 더했습니다 (B1-C+RN).</p>
      {table(["항목 (%)"] + [c[0] for c in CMP], rows_cmp)}
      <ul class="plain">
        <li><strong>고쳐진 것.</strong> 강한 울림 속의 가짜를 놓치는 비율이 B1 {rows_cmp[5][1]}% 에서 B1+RN {rows_cmp[5][2]}% 로 내려갑니다. Zeroth 진짜의 오경보는 여덟 조건 모두에서 {rows_cmp[2][2]}% 입니다. 잡음만 섞은 B1+N 은 강한 울림에서 여전히 {rng([cell(AG, 'b1_N', 'seen', g, 'rvb_l') for g in GENS])}% 를 놓칩니다.</li>
        <li><strong>나빠진 것.</strong> B1+RN 은 울림을 입힌 FLEURS 진짜의 {rows_cmp[1][2]}% 를 가짜로 부릅니다 (B1 은 {rows_cmp[1][1]}%). 울림을 입히지 않은 원본 조건에서 학습에서 뺀 생성기를 놓치는 비율도 일부 늘어납니다 (OpenVoice v2 {f(cell(AG, 'b1', 'heldout', 'openvoice_v2', 'c0'))} → {f(cell(AG, 'b1_RN', 'heldout', 'openvoice_v2', 'c0'))}%, MMS-TTS {f(cell(AG, 'b1', 'heldout', 'mms_tts_kor', 'c0'))} → {f(cell(AG, 'b1_RN', 'heldout', 'mms_tts_kor', 'c0'))}%).</li>
        <li><strong>두 코퍼스 학습에 섞으면.</strong> 울림을 입힌 FLEURS 진짜의 오경보는 {rows_cmp[1][2]}% 에서 {rows_cmp[1][4]}% 로 줄어듭니다. 그러나 학습에 없는 X2 는 20 dB 잡음에서 {rows_cmp[4][4]}% 가 가짜로 불리고, 원본 조건의 순위 값은 {rows_cmp[9][3]} 에서 {rows_cmp[9][4]} 로 나빠집니다. 코퍼스 추가는 그 코퍼스만 고친다.</li>
        <li><strong>남은 문제.</strong> 처음 보는 Qwen3-TTS 는 네 시스템 모두 {rng([float(x) for x in rows_cmp[7][1:]])}% 를 놓치고, 학습에 넣어도 강의실 울림에서는 B1+RN {f(cell(AG, 'b1_RN', 'seen', 'qwen3_tts', 'room_l'))}%, B1-C+RN {f(cell(TC, 'b1_C_RN', 'seen', 'qwen3_tts', 'room_l'))}% 가 통과합니다.</li>
        <li><strong>거부 점수.</strong> 복사본을 섞으면 울림을 입힌 Zeroth 진짜는 거의 거부하지 않게 되지만 ({rows_cmp[10][1]}% 에서 {rows_cmp[10][2]}%), 처음 보는 Qwen3-TTS 가짜도 {rows_cmp[11][2]}% 만 거부합니다.</li>
      </ul>
    </section>

    <section id="x1fake">
      <h2>세 번째 코퍼스의 가짜: X1 의 녹음으로 만들면</h2>
      <p>X1 의 녹음 자체를 재료로 가짜를 만들었다. X1 은 한 사람이 같은 문장을 무향실, 원룸, 무용실에서 세 번씩 읽은 녹음이라, 진짜와 가짜를 방마다 짝지을 수 있다. 문장 {XF['n']['sentences']}개 × 방 3개 × 읽기 3번으로 생성기마다 {XF['data']['planned_per_generator']}개를 만들었고, 진짜 쪽은 그 문장들의 원래 녹음 {n(XF['n']['paired_real'])}개입니다 (짝 진짜). 모델과 임계값은 그대로이고 X1 에는 아무것도 맞추지 않았습니다. 설정: <a href="{V2}/docs/EVAL_PLAN_X1FAKE.md">EVAL_PLAN_X1FAKE.md</a>.</p>
      <p><strong>요약.</strong> 두 코퍼스 학습의 이득은 X1 에서도 나왔다. 변환 방식의 가짜는 울리는 방에서도 잡혔다. Qwen3-TTS 는 학습에 넣어도 울리는 방에서 놓쳤다.</p>
      {table(["생성기", "X1 음성이 쓰이는 곳", "파일 수", "글자 오류율 %: 전체 (무향실 / 원룸 / 무용실)", "지름길 최저 단독 EER % (통계)"], rows_xf_gen, num_from=2)}
      <h3>5종을 모두 학습한 모델: 진짜 오경보와 가짜 미탐지 (%)</h3>
      {table(["시스템", "X1 짝 진짜 오경보"] + [NAME[g] for g in XGEN] + ["다섯 칸 평균 균형 오류 (95% 구간)"], rows_xf_main)}
      <ul class="plain">
{_li(XF_LI_MAIN)}      </ul>
      <h3>방별: 무향실 / 원룸 / 무용실 (%)</h3>
      {table(["항목"] + [lab for _, lab in XROOM_SYS], rows_xf_room)}
      <ul class="plain">
{_li(XF_LI_ROOM)}      </ul>
      <h3>생성기를 하나씩 뺀 모델: 뺀 생성기의 X1 가짜 미탐지 (95% 구간) / 짝 진짜 오경보 (%)</h3>
      {table(["학습에서 뺀 생성기", "B1", "B1-C", "B3"], rows_xf_loo)}
      <ul class="plain">
{_li(XF_LI_LOO)}      </ul>
      <h3>거부 점수 (B1 의 특징, 첫 측정과 같은 설정)</h3>
      {table(["거부된 비율 (%)", "maha", "knn", "conf", "maha 의 AUROC (짝 진짜 대 가짜)"], rows_xf_rej)}
      <ul class="plain">
{_li(XF_LI_REJ)}      </ul>
      <!--endfold--><p class="note">X1 의 녹음과 그것으로 만든 가짜는 라이선스 (CC BY-NC-ND 4.0) 때문에 수치만 공개. B2, B2-C, B1+RN, B1-C+RN 의 생성기를 하나씩 뺀 조건은 미실행입니다.</p>
    </section>

    <section id="predictions">
      <h2>사전 예측 적중</h2>
      <p>실험마다 채점 전에 예측을 문서에 적었다. 틀린 예측의 내용은 각 계획 문서와 <a href="{V2}/docs/LOG.md">docs/LOG.md</a> 참고.</p>
      {table(["실험", "맞은 예측"], [r[:2] for r in rows_pred], num_from=9)}
    </section>

    <section id="submit">
      <h2>참가 및 제출</h2>
      <ul class="plain">
        <li><strong>제출물.</strong> 학습 조건 6개 (5종 전부, 하나씩 뺀 5개) × seed 3개마다 eval 전체 <code>utt_id</code> 의 점수 파일. 점수가 높을수록 생성 음성</li>
        <li><strong>임계값.</strong> eval 채점 전에 dev 에서 정해 함께 제출</li>
        <li><strong>채점.</strong> <a href="{V2}/evaluation/score_submission.py">evaluation/score_submission.py</a>. 공개 평가셋의 <code>protocol_eval.csv</code> 와 제출한 점수만 사용</li>
      </ul>
      <pre><code>{SUBMIT_EX}</code></pre>
      <ul class="plain">
        <li>위 예시는 기준 모델 B1 의 실제 파일. 같은 명령으로 순위표의 B1 행 ({f(_ss['mean'])}, {ci(_ss['ci95'])}) 재현</li>
        <li>기준 모델의 점수와 임계값: <code>results/b1</code>, <code>results/b1_C</code>, <code>results/ft</code>, <code>results/ft_C</code></li>
        <li>학습 없이 쓰는 단일 모델: <code>--scores 점수.csv --threshold 값</code></li>
        <li>dev 음성은 저장소에 없음. 임계값을 정하려면 <a href="{V2}/data">data</a> 의 스크립트로 dev 재생성</li>
      </ul>
      <h3>규칙</h3>
      <ul class="plain">
        <li>뺀 생성기의 음성과 그 생성기로 만든 음성은 해당 조건의 학습에 사용 금지</li>
        <li>임계값과 하이퍼파라미터는 train 과 dev 로만 결정. Track 1 에서 FLEURS 사용 금지</li>
        <li>Track 2: FLEURS dev 를 문장 단위로 반씩 나눠 학습과 임계값에 사용. FLEURS test 는 측정 전용</li>
        <li>외부 공개 자료와 사전학습 모델 사용 가능. 사용 내역 제출</li>
      </ul>
    </section>

    <section id="limits">
      <h2>한계</h2>
      <ul class="plain">
        <li>eval 을 여러 번 봄. 사전 가설 외의 실험은 탐색적</li>
        <li>생성기 5종. 그중 4종은 HiFi-GAN 계열</li>
        <li>손실 압축 (MP3, Opus, AAC) 미실행</li>
        <li>울림과 잡음은 계산으로 생성. 실제 방에서의 재녹음 없음</li>
        <li>낭독 음성 위주. 실제 범죄 음성 없음</li>
      </ul>
    </section>

    <section id="resources">
      <h2>Code &amp; References</h2>
      {table(["항목", "위치"], [
          ["Repository", f'<a href="{REPO}">github.com/JunYoungHur/kdf-challenge</a>'],
          ["Baseline", f'<a href="{V2}/models">models</a>, <a href="{V2}/baseline">baseline</a>, <a href="{V2}/scripts/run_logo.py">run_logo.py</a>, <a href="{V2}/scripts/run_finetune.py">run_finetune.py</a>, <a href="{V2}/scripts/run_aug.py">run_aug.py</a>'],
          ["Dataset", f'<a href="{V2}/kdf_eval_v2">kdf_eval_v2</a> (평가셋 음성과 protocol_eval.csv), <a href="{V2}/data">data</a> (생성 코드)'],
          ["Evaluation", f'<a href="{V2}/evaluation">evaluation</a>, <a href="{V2}/scripts">scripts</a>, <a href="{V2}/results">results</a>'],
          ["실험 기록", f'<a href="{V2}/docs/LOG.md">docs/LOG.md</a>, <a href="{V2}/docs/PRIOR_WORK.md">docs/PRIOR_WORK.md</a>, <a href="{V2}/docs/LICENSES.md">docs/LICENSES.md</a>'],
          ["사전 계획", f'<a href="{V2}/docs">docs/EVAL_PLAN*.md</a> (실험별 설정과 예측, 채점 전 작성)']], num_from=9)}
      <details class="fold"><summary><h3>참고 문헌 ({len(REFS)}편)</h3></summary>
      <div class="fold-body"><ol class="refs">
        {"".join(f"<li>{r}</li>" for r in REFS)}
      </ol></div></details>
    </section>
  </main>
</div>

<footer><div class="wrap">Speech Recognition Challenge 2026, Ajou University. Team 17, 허준영 (202126881).</div></footer>
</body>
</html>
"""
# ---- layout pass: secondary sub-sections become <details> blocks; the text itself is unchanged ----
FOLD_KEEP = {"dataset": {0, 1}, "leaderboard": {0, 1}, "analysis": {0}, "reject": set(), "newgen": {0}, "x1fake": {0}}
FOLD_WHOLE = []   # analysis sections: only the heading shows until opened


def _fold(doc):
    for sid, keep in FOLD_KEEP.items():
        m = re.search(r'(<section id="%s">)(.*?)(</section>)' % sid, doc, flags=re.S)
        assert m, sid
        parts = re.split(r"(?=<h3[ >])", m.group(2))
        out = [parts[0]]
        for i, part in enumerate(parts[1:]):
            if i in keep:
                out.append(part)
                continue
            hm = re.match(r"<h3([^>]*)>(.*?)</h3>", part, flags=re.S)
            rest, tail = part[hm.end():], ""
            if "<!--endfold-->" in rest:
                rest, tail = rest.split("<!--endfold-->", 1)
            idm = re.search(r'id="([^"]+)"', hm.group(1))
            out.append('<details class="fold"%s><summary><h3>%s</h3></summary>\n      <div class="fold-body">%s</div></details>\n      %s'
                       % (' id="%s"' % idm.group(1) if idm else "", hm.group(2), rest, tail))
        doc = doc[:m.start(2)] + "".join(out) + doc[m.end(2):]
    for sid in FOLD_WHOLE:
        m = re.search(r'(<section id="%s">\s*<h2[^>]*>.*?</h2>)(.*?)(</section>)' % sid, doc, flags=re.S)
        assert m, sid
        doc = (doc[:m.start(2)] + '\n      <details class="fold whole"><summary>자세히 보기</summary>\n      <div class="fold-body">'
               + m.group(2) + '</div></details>\n    ' + doc[m.end(2):])
    return doc.replace("<!--endfold-->", "")


PAGE_JS = """<script>
(function () {
  var GROUP = { glance: 'c', overview: 'c', task: 'c', dataset: 'c', evaluation: 'c', baseline: 'c', leaderboard: 'r', analysis: 'r',
    reject: 'a', newgen: 'a', acoustic: 'a', augment: 'a', x1fake: 'a', predictions: 'a', submit: 's', limits: 's', resources: 's' };
  var secs = Array.prototype.slice.call(document.querySelectorAll('main > section[id]'));
  var links = Array.prototype.slice.call(document.querySelectorAll('nav a[href^="#"]'));
  var folds = document.querySelectorAll('details.fold'), btn = document.getElementById('toggle-all');
  function key(id) { return GROUP[id] || id; }
  function show(id, jump) {
    var el = document.getElementById(id) || secs[0];
    var sec = el.closest('main > section') || secs[0], k = key(sec.id);
    secs.forEach(function (x) { x.classList.toggle('active', key(x.id) === k); });
    var cur = null;
    Array.prototype.forEach.call(document.querySelectorAll('nav li'), function (li) {
      var a = li.querySelector('a'), t = document.getElementById(a.getAttribute('href').slice(1)), ts = t.closest('main > section');
      if (li.classList.contains('grp')) { cur = key(ts.id); li.classList.toggle('on', cur === k); }
      else { li.hidden = cur !== k; a.classList.toggle('on', t === el || (t === ts && ts === sec && el === sec)); }
    });
    for (var d = el; d; d = d.parentElement) { if (d.tagName === 'DETAILS') { d.open = true; } }
    if (jump) { if (el === secs.filter(function (x) { return key(x.id) === k; })[0]) { window.scrollTo(0, 0); } else { el.scrollIntoView(); } }
  }
  document.body.classList.add('tabs');
  window.addEventListener('hashchange', function () { show(decodeURIComponent(location.hash.slice(1)) || secs[0].id, true); });
  show(decodeURIComponent(location.hash.slice(1)) || secs[0].id, !!location.hash);
  if (btn) { btn.addEventListener('click', function () {
    var open = Array.prototype.some.call(folds, function (d) { return !d.open; });
    Array.prototype.forEach.call(folds, function (d) { d.open = open; });
    btn.textContent = open ? '모두 접기' : '모두 펼치기';
  }); }
  window.addEventListener('beforeprint', function () {
    document.body.classList.remove('tabs'); Array.prototype.forEach.call(folds, function (d) { d.open = true; });
  });
})();
</script>
"""
# ---- style pass: sentence endings in the plain form (-다) instead of the polite form (-습니다) ----
_ADJ_B = {"다릅니다": "다르다", "나쁩니다": "나쁘다", "멉니다": "멀다", "뚜렷합니다": "뚜렷하다", "약합니다": "약하다", "아닙니다": "아니다", "보입니다": "보인다"}
_ADJ_S = {"가깝", "낮", "높", "좋", "맞", "같", "없"}
_ADJ_NOT = ("같지", "낫지", "좋지", "크지", "높지", "낮지", "다르지", "쉽지", "어렵지", "많지")


def _plain_word(m):
    pre, w = m.group(1) or "", m.group(2)
    if w in _ADJ_B:
        return pre + _ADJ_B[w]
    if w.endswith("습니다"):
        stem = w[:-3]
        jong = (ord(stem[-1]) - 0xAC00) % 28
        if jong == 20 or stem.endswith(tuple(_ADJ_S)):                       # past tense (-ㅆ), 있다, and adjectives
            return pre + stem + "다"
        if stem == "않" and pre.strip().endswith(_ADJ_NOT):
            return pre + "않다"
        return pre + stem + "는다"
    if w.endswith("입니다"):
        return pre + w[:-3] + "이다"
    stem = w[:-2]
    c = ord(stem[-1]) - 0xAC00
    if c % 28 != 17:                                                # already plain (아니다)
        return pre + w
    return pre + stem[:-1] + chr(0xAC00 + c - 17 + 4) + "다"        # -ㄴ다


def _plain(doc):
    parts = re.split(r"(<script.*?</script>|<style.*?</style>)", doc, flags=re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"([가-힣]+지 )?([가-힣]*니다)", _plain_word, parts[i])
    return "".join(parts)


html = _plain(html)
_left = re.findall(r".{0,25}(?:습니다|입니다|합니다|됩니다|칩니다|릅니다).{0,5}", re.sub(r"<script.*?</script>", "", html, flags=re.S)); assert not _left, _left[:5]
_n_tables = html.count("<table")
html = _fold(html).replace("</body>", PAGE_JS + "</body>")
assert html.count("<table") == _n_tables and html.count("<details") == html.count("</details>") and "<!--endfold-->" not in html
# ---- trim pass: the page keeps the main line only; detail blocks stay in docs/ and results/ ----
TRIM_SECTIONS = ["reject", "newgen", "acoustic", "augment", "x1fake"]


def _trim(doc):
    a = doc.index('<section id="predictions">'); b = doc.index("</section>", a) + len("</section>")
    doc = doc[:a] + doc[b:]
    doc = re.sub(r'\s*<li><a href="#predictions">[^<]*</a></li>', "", doc)
    for sid in TRIM_SECTIONS:
        a = doc.index(f'<section id="{sid}">'); b = doc.index("</section>", a)
        body = doc[a:b]
        while '<details class="fold"' in body:
            i = body.rindex('<details class="fold"'); j = body.index("</details>", i) + len("</details>")
            body = body[:i] + body[j:]
        doc = doc[:a] + body + doc[b:]
    a = doc.index('<section id="newgen">'); b = doc.index("</section>", a) + len("</section>")
    doc = doc[:a] + doc[b:]
    doc = re.sub(r'\s*<li><a href="#newgen">[^<]*</a></li>', "", doc)
    drop = ("무엇이 새로운가", "보조 지표", "미탐지율과 오경보율로", "뺀 생성기별", "학습 때 울림과 잡음을 섞은 행",
            "4. 강한 탐지기", "5. 진짜 음성 코퍼스", "6. 처리를 거친", "가설 판정")
    while '<details class="fold"' in doc:                      # innermost first: drop it or lay it open
        i = doc.rindex('<details class="fold"'); j = doc.index("</details>", i) + len("</details>")
        m = re.match(r'<details class="fold[^"]*"( id="[^"]+")?><summary>(.*?)</summary>\s*<div class="fold-body">(.*)</div></details>$', doc[i:j], flags=re.S)
        assert m, doc[i:i + 120]
        title = re.sub(r"<[^>]+>", "", m.group(2)).strip()
        if title.startswith(drop):
            doc = doc[:i] + doc[j:]
        else:
            head = m.group(2).replace("<h3>", "<h3%s>" % m.group(1), 1) if m.group(1) else m.group(2)
            doc = doc[:i] + head + m.group(3) + doc[j:]
    doc = re.sub(r'\s*<p class="hint">.*?</p>', "", doc, flags=re.S)
    ids = set(re.findall(r'\bid="([^"]+)"', doc))
    dead = sorted({h for h in re.findall(r'href="#([^"]+)"', doc) if h not in ids})
    for h in dead:
        doc = re.sub(r' ?\(<a href="#%s">[^<]*</a>\)' % re.escape(h), "", doc)
        doc = re.sub(r'<a href="#%s">([^<]*)</a>' % re.escape(h), r"\1", doc)
    print("trim: dead links unwrapped:", dead, "tables:", doc.count("<table"))
    return doc


html = _trim(html)
# ---- tidy pass: short statements instead of explanations (works on the rendered text) ----
def _tidy(doc):
    miss = []

    def P(key, new):
        nonlocal doc
        pat = re.compile(r"<p(?: [^>]*)?>(?:(?!</p>).)*?" + re.escape(key) + r"(?:(?!</p>).)*?</p>", re.S)
        hits = pat.findall(doc)
        if len(hits) != 1:
            miss.append(("P", len(hits), key)); return
        doc = doc.replace(hits[0], new or "")

    def S(old, new, every=False):
        nonlocal doc
        n = doc.count(old)
        if n == 0 or (n != 1 and not every):
            miss.append(("S", n, old[:30])); return
        doc = doc.replace(old, new)

    def ROW(key, desc, name=None):
        nonlocal doc
        a = doc.index('<section id="baseline">'); b = doc.index("</section>", a)
        pat = re.compile(r"(<tr[^>]*>\s*<td[^>]*>)((?:(?!</td>).)*)(</td>\s*<td[^>]*>)((?:(?!</td>).)*)(</td>\s*</tr>)", re.S)
        hits = [m for m in pat.finditer(doc, a, b) if re.sub(r"<[^>]+>", "", m.group(2)).strip().startswith(key)]
        if len(hits) != 1:
            miss.append(("ROW", len(hits), key)); return
        m = hits[0]
        doc = doc[:m.start()] + m.group(1) + (name or m.group(2)) + m.group(3) + desc + m.group(5) + doc[m.end():]

    S("순위 5개, 참고 9개", "순위 5개, 순위 밖 5개")
    # overview
    P("이것이 이 주제의 동기이다", "<p>몇 초의 녹음으로 목소리를 흉내 내는 생성 시스템이 공개되어 있고, 이를 악용한 사기가 보고되고 있다.</p>")
    P("생성 음성 탐지 대회들이 영어에서", "<p>생성 음성 탐지에서 반복해 보고된 실패는 둘이다. 학습에 없던 생성기의 음성을 놓치는 것 (ASVspoof 2019, ASVspoof 5, CodecFake), 진짜 음성의 출처가 바뀌면 진짜를 가짜로 부르는 것 (ASVspoof 2021 DF, In-the-Wild). 이 Challenge 는 두 실패를 한국어 공개 자료에서 분리해 측정한다.</p>")
    P("최근 채택된 연구들도", None)
    P("이 Challenge 가 기존 평가에 더하는 것은", None)
    # task
    P("입력은 16 kHz 한국어 음성 4초이다", "<p>입력: 16 kHz 한국어 음성 4초. 출력: 파일마다 실수 점수 하나 (높을수록 생성 음성).</p>")
    P("사람 음성을 압축했다 풀어도", "<p>정답: 음성의 출처 (사람 / TTS·음성 변환). 코덱이나 보코더를 통과시켜도 출처는 바뀌지 않는다.</p>")
    # dataset
    P("X1 과 X2 는 진짜 음성만 있고", '<p class="note">X1 은 라이선스상 재배포 불가. 음성은 비공개, 수치만 공개.</p>')
    S("오경보만 측정. 같은 화자 그룹이 원룸, 무향실, 무용실에서 녹음", "오경보 측정, 가짜 생성 실험. 원룸, 무향실, 무용실 녹음")
    P("모두 공개된 시스템이다", "<p>모두 공개 시스템. 진짜와 가짜는 문장이 같다.</p>")
    S("글자 오류율은 Whisper large-v3-turbo 로 받아쓴 결과를 원문과 비교한 값이다. 같은 방식으로 잰 사람 음성은", "글자 오류율: Whisper large-v3-turbo 로 받아쓴 결과와 원문 비교. 사람 음성은")
    S(" 음성 변환은 Zeroth 조건에서 내용이 원 발화와 같아 재지 않았다. 지름길 열은 무음 길이, 피크, 고주파 비율 등 통계 8개를 하나씩만 써서 진짜와 가짜를 가를 때의 EER 중 가장 낮은 값이며, 50% 면 단서가 없다는 뜻이다.",
      " 음성 변환의 Zeroth 조건은 내용이 원 발화와 같아 측정 제외. 지름길 열: 파일 통계 8개 중 하나만으로 진짜와 가짜를 가를 때의 최저 EER (50% 면 단서 없음).")
    P("탐지기가 녹음 조건의 무엇에 반응하는지 보려고", "<p>평가셋 파일에 울림과 잡음을 계산으로 입힌 사본. 진짜와 가짜에 같은 함수를 적용한다.</p>")
    # evaluation: drop the "용도" column
    if "용도</th>" in doc:
        i = doc.index("용도</th>"); a = doc.rindex("<table", 0, i); b = doc.index("</table>", i)
        seg = re.sub(r"<t([dh])[^>]*>(?:(?!</t\1>).)*</t\1>\s*(?=</tr>)", "", doc[a:b], flags=re.S)
        doc = doc[:a] + seg + doc[b:]
    else:
        miss.append(("COL", 0, "용도"))
    P("미탐지만 낮추거나 오경보만 낮춰서는", "<p>순위 값은 진짜와 가짜를 같은 코퍼스 안에서 비교한다. 같은 답만 내는 시스템, 코퍼스만 구분하는 시스템, 무작위 점수는 모두 50.0% 가 된다. 95% 구간은 부트스트랩 2,000회 (Zeroth 는 화자 단위, FLEURS 는 문장 단위).</p>")
    P("거부 점수는 탐지 점수와 별개로", "<p>거부 점수: 입력이 학습 자료와 얼마나 다른지를 재는 값. 거부 기준은 dev 의 아는 자료 중 5% 가 거부되는 지점.</p>")
    P("EER 을 주 지표로 두지 않는 이유는", None)
    # baseline
    ROW("B1 XLS-R", "XLS-R 300M 고정, 전 계층 평균 벡터 + 로지스틱 회귀")
    ROW("B2 XLS-R", "XLS-R 300M 전체 미세 조정. 선형층 하나, 3 epoch, 증강 없음")
    ROW("B0", "파일 통계 8개 (무음 길이, 피크, 고주파 비율 등) + 로지스틱 회귀. 지름길 점검용")
    ROW("Z1a", "ASVspoof 2019 LA 로 학습된 공개 탐지기, 재학습 없음. Z1a 는 판정 그대로, Z1b 는 임계값만 dev")
    ROW("참고 · Z2a", "대규모 다국어 자료로 학습된 공개 탐지기 (MMS-300M), 재학습 없음, 비공식 이식. 학습 자료에 FLEURS 진짜가 있어 순위 제외")
    ROW("참고 · B3", "Z2 의 고정 특징 + 로지스틱 회귀. 같은 이유로 순위 제외")
    ROW("참고 · B1-C", "두 코퍼스 학습. FLEURS dev 의 절반을 학습에 추가. FLEURS 를 학습하므로 순위 제외", "개선 · B1-C, B2-C")
    ROW("참고 · B1+R", "학습 파일에 울림 (R), 잡음 (N), 둘 다 (RN) 복사본 추가", "개선 · B1+R, B1+N, B1+RN, B1-C+RN")
    S("참고 · B2-C", "개선 · B2-C", every=True); S("참고 · B1-C", "개선 · B1-C", every=True)
    # leaderboard
    P("은 학습한 코퍼스, ", '<p class="note">&quot;Zeroth 안&quot; 은 학습한 코퍼스, &quot;FLEURS 안&quot; 은 처음 보는 코퍼스 안의 값. AASIST 두 행과 B0 는 구간이 50.0 을 포함해 무작위 수준과 구분되지 않는다. B1 과 B2 의 순서는 주장하지 않는다. Z2a, Z2b, B3 는 비공식 이식이고 학습 자료에 FLEURS 진짜가 들어 있다.</p>')
    P("기준 모델 B1, B2 의 구조는 그대로 두고", '<p>B1, B2 의 구조는 그대로 두고 학습 자료만 바꾼 결과 (%, 낮을수록 좋음). 최악은 뺀 생성기 중 가장 나쁜 칸 (여섯 행 모두 Qwen3-TTS). X1 열은 학습에 쓰지 않은 세 번째 코퍼스의 값 (<a href="#x1fake">X1 의 가짜</a>).</p>')
    S("순위 밖 참고 행으로 둔다", "순위 밖에 둔다")
    S("로 만든 좁은 자료이다. B2, B2-C 의 X1 열은 5종 전부로 다시 학습한 모델의 값이다.", ". B2, B2-C 의 X1 열은 다시 학습한 모델의 값.")
    # analysis
    S(" Qwen3-TTS 는 음성을 코덱 토큰으로 만드는 최신 계열이고, 코덱 기반 합성을 기존 탐지기가 놓친다는 CodecFake 의 보고와 같은 방향이다. 다만 생성기가 5종뿐이라 &quot;최신 계열이라서&quot; 라고 단정하지 않는다.",
      " Qwen3-TTS 는 음성을 코덱 토큰으로 만드는 계열이며, CodecFake 의 보고와 같은 방향이다.")
    S(" 학습에 한 번도 쓰지 않은 새 생성기 Chatterbox 도 Qwen3-TTS 를 넣은 조합에서만 잡혔다. Supertonic 3 은 Qwen3-TTS 없이도 일부 조합에서 잡혔다.", "")
    S(" (5번)", "")
    # limits
    S("생성기 7종 (학습 5, 평가 전용 2). 학습 5종 중 4종은 HiFi-GAN 계열", "생성기 5종. 그중 4종은 HiFi-GAN 계열")
    S("B2 의 생성기를 하나씩 뺀 조건은 미실행", "X1 가짜 실험에서 B2 의 하나씩 뺀 조건은 미실행")
    def RX(pat, new):
        nonlocal doc
        hits = re.findall(pat, doc, flags=re.S)
        if len(hits) != 1:
            miss.append(("RX", len(hits), pat[:30])); return
        doc = re.sub(pat, new, doc, flags=re.S)

    S(" 가장 가르기 어려운 생성기를 가짜로 가르도록 학습하면 판정 경계가 학습한 진짜 (Zeroth) 에 바짝 붙고, 그 밖의 진짜 음성이 가짜 쪽으로 넘어가는 것으로 해석한다.", "")
    RX(r" 학습 조합 \d+개로 넓혀도 같다\.(?:(?!</p>).)*?통과시키는 조합이 없다\.", "")
    RX(r"이고, OpenVoice v2 를 빼면 (?:(?!</p>).)*?를 놓친다\.", "이다.")
    RX(r" 그리고 사라지는 것은 학습에 넣은 코퍼스의 오경보이다\.(?:(?!</p>).)*?(?=\s*</p>)", "")
    def LI(key):
        RX(r"\s*<li>(?:(?!</li>).)*?" + re.escape(key) + r"(?:(?!</li>).)*?</li>", "")

    T = r"(?:(?!</li>).)*?"
    # augment
    RX(r" Zeroth 진짜의 오경보는 여덟 조건 모두에서" + T + r"(?=</li>)", "")
    RX(r" 울림을 입히지 않은 원본 조건에서 학습에서 뺀 생성기를" + T + r"(?=</li>)", "")
    RX(r"로 줄어든다\. 그러나 학습에 없는 X2 는" + T + r"가짜로 불리고, 원본 조건의", "로 줄어들지만, 원본 조건의")
    S(" 코퍼스 추가는 그 코퍼스만 고친다.", "")
    RX(r"를 놓치고, 학습에 넣어도 강의실 울림에서는" + T + r"통과한다\.", "를 놓친다.")
    LI("복사본을 섞으면 울림을 입힌 Zeroth 진짜는")
    # reject
    RX(r" Qwen3-TTS 가짜의 [\d.]+% 는 거부도 탐지도 되지 않고 진짜로 통과한다\.", "")
    LI("knn 과 conf 도 방향이 같다")
    S(" (거부되지 않고 임계값 아래일 때만 진짜로 통과)", "")
    S("B1 의 특징에서는 모든 설정에서 거부 점수가 처음 보는 조건의 진짜에 더 크게 반응한다.", "거부 점수는 처음 보는 가짜보다 처음 보는 조건의 진짜에 더 크게 반응한다.")
    S(" B3 의 특징에는 약하게 구분하는 설정이 하나 있으나 dev 만으로는 고를 수 없다.", "")
    P("첫 측정의 설정", None)
    # x1fake
    RX(r"내려간 것은 대부분 진짜의 오경보이다 \(" + T + r"내려가지 않았다\.", "내려간 것은 대부분 진짜의 오경보이다.")
    LI("울림·잡음 복사본을 섞은 학습 (+RN) 은")
    LI("공개 탐지기 Z2a 는 X1 의 진짜를")
    RX(r" \(첫 표의 마지막 열\)\. X1 의 진짜 녹음에는" + T + r"다르다\. 탐지기가", ". 탐지기가")
    print("tidy: not applied:", miss)
    return doc


html = _tidy(html)
op = os.environ.get("KDF_PAGE_OUT") or os.path.join(ROOT, "site", "Team_JunYoungHur_202126881.html")
open(op, "w", encoding="utf-8").write(html)
print(f"{len(html):,} chars -> {op}")
