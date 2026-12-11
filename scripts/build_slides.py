"""Build the final presentation (15 min) from results/summary.json.

  envs/slides/Scripts/python.exe scripts/build_slides.py       # needs python-pptx

Sections follow the course format: Goal, Related Works, Proposed Method, Results, Conclusion.
Every number is read from results/summary.json; midterm numbers are quoted from the midterm page.
"""
import json
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.environ.get("KDF_SUMMARY") or os.path.join(ROOT, "results", "summary.json"), encoding="utf-8"))   # KDF_SUMMARY, KDF_SLIDES_OUT: code checks only
GENS = S["generators"]
NAME = {"knnvc": "kNN-VC", "openvoice_v2": "OpenVoice v2", "xtts_v2": "XTTS-v2", "mms_tts_kor": "MMS-TTS", "qwen3_tts": "Qwen3-TTS"}
LF, LT, SC, TF, TT, D, CER, SH = (S[k] for k in ["logo_frozen", "logo_ft", "scaling", "two_corpus_frozen", "two_corpus_ft", "data", "cer", "shortcut"])
f = lambda x: f"{x:.1f}"
INK, MUTED, PANEL, REAL, FAKE, WHITE, RULE = (RGBColor.from_string(c) for c in ["1B2430", "5B6573", "F1F4F7", "2E7D5B", "B2412E", "FFFFFF", "D5DAE1"])
FONT = "Malgun Gothic"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(sl, x, y, w, h, runs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=6):
    """runs: str or list of paragraphs; a paragraph is str or list of (text, {bold, color, size})."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate([runs] if isinstance(runs, str) else runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(space)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            r.font.name, r.font.size = FONT, Pt(o.get("size", size))
            r.font.bold, r.font.color.rgb = o.get("bold", bold), o.get("color", color)
            rpr = r._r.get_or_add_rPr()
            for tag in ("a:ea", "a:cs"):
                e = rpr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag[2:], {"typeface": FONT})
                rpr.append(e)
    return tb


def box(sl, x, y, w, h, fill=PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb, s.line.width = line, Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.06
    s.shadow.inherit = False
    return s


def slide(section, title, notes):
    sl = prs.slides.add_slide(BLANK)
    text(sl, 0.6, 0.38, 9, 0.3, section, size=12, color=MUTED, bold=True)
    text(sl, 0.6, 0.68, 12.1, 0.9, title, size=30, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, 11.9, 7.0, 0.9, 0.3, str(len(prs.slides)), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    sl.notes_slide.notes_text_frame.text = notes
    return sl


def tbl(sl, x, y, w, h, head, rows, widths=None, size=14, hl=None):
    t = sl.shapes.add_table(len(rows) + 1, len(head), Inches(x), Inches(y), Inches(w), Inches(h)).table
    tot = sum(widths) if widths else len(head)
    for j in range(len(head)):
        t.columns[j].width = Inches(w * (widths[j] if widths else 1) / tot)
    for i, r in enumerate([head] + rows):
        for j, c in enumerate(r):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = INK if i == 0 else (PANEL if i % 2 == 0 else WHITE)
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(c)
            run.font.name, run.font.size = FONT, Pt(size)
            run.font.bold = i == 0 or j == 0 or (hl is not None and (i - 1, j) in hl)
            run.font.color.rgb = WHITE if i == 0 else (FAKE if hl is not None and (i - 1, j) in hl else INK)
    return t


def chart(sl, x, y, w, h, cats, series, colors, title=None, vmax=100):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, [round(v, 1) for v in vals])
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size, ch.font.name = Pt(12), FONT
    ch.has_legend = True
    ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    ch.has_title = title is not None
    if title:
        ch.chart_title.text_frame.text = title
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    va = ch.value_axis
    va.maximum_scale, va.minimum_scale, va.has_major_gridlines = vmax, 0, True
    va.major_gridlines.format.line.color.rgb = RULE
    va.format.line.fill.background()
    va.tick_labels.font.color.rgb = ch.category_axis.tick_labels.font.color.rgb = MUTED
    plot = ch.plots[0]
    plot.gap_width, plot.overlap, plot.has_data_labels = 80, -10, True
    plot.data_labels.font.size, plot.data_labels.number_format, plot.data_labels.number_format_is_linked = Pt(11), "0.0", False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for s_, c in zip(plot.series, colors):
        s_.format.fill.solid()
        s_.format.fill.fore_color.rgb = c
    return ch


B = lambda t: (t, {"bold": True})
R = lambda t: (t, {"bold": True, "color": FAKE})
G = lambda t: (t, {"bold": True, "color": REAL})
qf, qt = LF["held_out"]["qwen3_tts"], LT["held_out"]["qwen3_tts"]
BD, EX, RJ, AG, AX, NG, B2X, WM = (S[k] for k in ["board", "ext", "reject", "aug", "aux", "newgen", "b2_extra", "wm"])
BS, TC = BD["systems"], AG["two_corpus"]
SYSK = {"b0": "B0 파일 통계 + 로지스틱 회귀", "aasist_asis": "Z1a AASIST 공개 가중치, 판정 그대로", "aasist_cal": "Z1b AASIST, 임계값만 dev",
        "b1": "B1 XLS-R 고정 특징 + 로지스틱 회귀", "b2": "B2 XLS-R 미세 조정", "b1_C": "B1-C 두 코퍼스 학습", "b2_C": "B2-C 두 코퍼스 학습",
        "nii_asis": "Z2a NII AntiDeepfake, 판정 그대로", "nii_cal": "Z2b NII AntiDeepfake, 임계값만 dev", "b3": "B3 NII 특징 + 로지스틱 회귀"}
rankv = lambda k: BS[k]["rank_within"]["mean"]
rng = lambda xs: f"{f(min(xs))}~{f(max(xs))}"
n_eval = D["eval_c0_files"] + D["fleurs_real"]["eval"] + sum(D["fleurs_fake"]["eval"].values())

# 1 title
sl = prs.slides.add_slide(BLANK)
box(sl, 0, 0, 13.333, 7.5, fill=INK, shape=MSO_SHAPE.RECTANGLE)
text(sl, 0.9, 1.5, 11.5, 0.4, "Speech Recognition Challenge 2026 · 기말 발표", size=16, color=RGBColor.from_string("9AA4B1"))
text(sl, 0.9, 2.1, 11.5, 1.6, "KDF: Korean Deepfake-voice Detection Challenge", size=40, bold=True, color=WHITE)
text(sl, 0.9, 4.0, 11.5, 1.2, [[("처음 보는 ", {"color": WHITE}), ("생성기", {"color": RGBColor.from_string("E07A66"), "bold": True}), ("와 처음 보는 ", {"color": WHITE}),
                              ("녹음 조건", {"color": RGBColor.from_string("5CBF91"), "bold": True}), ("을 탐지기와 거부 점수는 구분하는가", {"color": WHITE})]], size=24)
text(sl, 0.9, 5.9, 11.5, 0.4, "Team 17 · 허준영 (202126881) · 아주대학교 음성인식", size=16, color=RGBColor.from_string("9AA4B1"))
sl.notes_slide.notes_text_frame.text = "새 탐지기를 제안하는 것이 아니라 측정입니다. 탐지기가 실패하는 두 지점을 분리해서 재고, 모르는 것을 모른다고 알려 주는 거부 점수가 그 둘을 구분하는지 봅니다."

# 2 goal
sl = slide("GOAL", "탐지기가 실패하는 두 지점을 분리해서 잽니다",
           "학습 때 본 생성기는 누구나 잘 잡습니다. 문제는 그 밖입니다. 이 Challenge는 일반화된 탐지기를 만드는 것이 아니라, 처음 보는 생성기를 얼마나 놓치는지와 처음 보는 녹음 조건의 진짜 음성을 얼마나 가짜로 부르는지를 한 격자 안에서 따로 잽니다. 보이스피싱은 동기이고, 전화 환경이나 실제 범죄 음성을 재는 것은 아닙니다.")
for i, (c, k, h, b) in enumerate([(FAKE, "미탐지", "처음 보는 생성기", "학습에 없던 생성 시스템의 음성을 진짜로 통과시키는 비율. 생성기 5종을 하나씩 빼서 평균과 최악을 본다"),
                                  (REAL, "오경보", "처음 보는 녹음 조건의 진짜", "다른 코퍼스의 사람 음성을 가짜로 부르는 비율. 두 번째 코퍼스에 진짜와 가짜를 모두 만든다")]):
    x = 0.6 + i * 6.15
    box(sl, x, 1.85, 5.95, 2.75)
    text(sl, x + 0.3, 2.0, 5.3, 0.4, k, size=14, bold=True, color=MUTED)
    text(sl, x + 0.3, 2.45, 5.3, 0.6, h, size=24, bold=True, color=c)
    text(sl, x + 0.3, 3.25, 5.3, 1.2, b, size=15)
box(sl, 0.6, 4.9, 12.1, 1.85, fill=WHITE, line=RULE)
text(sl, 0.9, 5.05, 11.5, 0.4, "범위", size=14, bold=True, color=MUTED)
text(sl, 0.9, 5.4, 11.5, 1.3, [[B("하는 것  "), ("한국어 공개 자료로 두 실패를 통제해서 측정. 탐지기를 바꿔도 같은지 확인", {})],
                               [B("핵심 질문  "), ("\"모른다\" 고 알려 주는 거부 점수는 처음 보는 가짜와 처음 보는 조건의 진짜를 구분하는가", {})],
                               [B("더한 것  "), ("두 코퍼스 모두에 진짜와 가짜, 같은 녹음에 울림만 입히는 개입, 채점 전에 적은 예측", {})]], size=15, space=5)

# 4 related work
sl = slide("RELATED WORKS", "두 실패는 기존 대회에서 이미 보고된 것입니다",
           "ASVspoof는 처음부터 못 본 공격을 평가에 넣었고, CodecFake는 코덱 기반 합성을 기존 탐지기가 놓친다고 보고했습니다. ASVspoof 2021 DF에서는 진짜 음성의 출처만 바뀌어도 최상위 시스템의 EER이 0.33%에서 23.39%로 올랐습니다. 국내에서는 올해 딥보이스 탐지 경진대회가 열렸지만 평가 자료는 공개되지 않았습니다. 공개된 한국어 전용 평가셋은 찾지 못했습니다. 없다는 증명은 아닙니다.")
cols = [("처음 보는 생성기", FAKE, [("ASVspoof 2019", "평가 13종 중 11종이 처음 보는 공격"), ("ASVspoof 5 (2024)", "train, dev, eval 의 공격이 서로 겹치지 않음. 주 지표 minDCF"),
                                ("CodecFake (2024)", "ASVspoof 학습 AASIST 가 코덱 기반 합성에서 EER 9.9~33.3%")]),
        ("다른 코퍼스의 진짜", REAL, [("ASVspoof 2021 DF", "진짜의 출처에 따라 최상위 시스템 EER 0.33% → 23.39%"), ("In-the-Wild (2022)", "RawGAT-ST EER 1.2% → 37.2%"),
                                 ("Bona fide cross testing (2025)", "진짜 음성 종류별로 EER 을 따로 보고")]),
        ("지름길과 한국어", INK, [("Silence is Golden (2021)", "앞 무음 길이만으로 EER 15.1%"), ("Wang & Yamagishi (2023)", "보코더 재합성은 학습 자료 확보용으로 제안된 방법"),
                              ("한국어", "MLAAD, SpeechFake, LRLspoof 에 일부로 포함. 국내 딥보이스 탐지 경진대회 (2026) 는 평가 자료 비공개")])]
for i, (h, c, items) in enumerate(cols):
    x = 0.6 + i * 4.1
    box(sl, x, 1.85, 3.85, 4.5)
    text(sl, x + 0.25, 2.0, 3.4, 0.4, h, size=18, bold=True, color=c)
    for j, (a, b_) in enumerate(items):
        text(sl, x + 0.25, 2.6 + j * 1.22, 3.4, 1.15, [[B(a)], [(b_, {"color": MUTED, "size": 13})]], size=14, space=3)
text(sl, 0.6, 6.5, 12.1, 0.4, [[B("우리 위치  "), ("두 실패를 한국어 공개 자료의 한 격자 안에서 분리해 잰다. 탐지 모델은 공개된 것을 그대로 사용", {})]], size=15)

# 4b recent accepted work
sl = slide("RELATED WORKS", "최근 2년에 채택된 가까운 연구",
           "최근 채택 논문 가운데 우리와 가장 가까운 것들입니다. Pascu 등은 우리 B1과 같은 고정 SSL 특징과 로지스틱 회귀를 썼습니다. Müller 등은 일반화 격차가 어려워서가 아니라 달라서 생긴다고 분석했고, 탐지기를 강하게 해도 결과가 같았던 우리 관찰과 맞습니다. LRLspoof는 공개 탐지기들이 한국어 TTS를 고정 임계값에서 거의 걸러내지 못한다고 보고했습니다. 우리가 더한 것은 평균이 아닌 최악 기준의 보고와, 두 번째 코퍼스에 진짜와 가짜를 모두 두는 통제입니다.")
tbl(sl, 0.6, 1.8, 12.1, 4.35, ["논문", "학회", "보고한 것", "우리와의 관계"], [
    ["Pascu et al.", "Interspeech 2024", "고정 SSL 특징 + 로지스틱 회귀로 8개 데이터셋 평균 EER 30.9 → 8.8%", "B1 과 같은 방식"],
    ["Müller et al.", "Interspeech 2024", "일반화 격차 30.3%p 중 30.2 가 \"달라서\", 0.1 이 \"어려워서\"", "탐지기를 강하게 해도 같았던 결과"],
    ["Xie et al.", "ISCSLP 2024", "코덱 자료로 학습해야 음성 언어모델의 합성을 잡는다", "Qwen3-TTS 를 놓친 결과"],
    ["Huang et al. (SpeechFake)", "ACL 2025", "음성 변환으로 학습하면 보코더 자료에서 EER 2.2 → 35.3%. 한국어 포함", "생성기 종류가 바뀌면 실패"],
    ["Kwok et al.", "Interspeech 2025", "진짜 음성 종류 9가지별로 EER 을 따로 보고", "다른 코퍼스 진짜의 오경보"],
    ["Borodin et al. (LRLspoof)", "Interspeech 2026", "공개 탐지기 3종의 한국어 TTS 거부율 0.0~2.1% (임계값을 옮겨 적용)", "한국어, 고정 임계값 평가"]],
    widths=[2.6, 1.9, 4.9, 2.7], size=13)
text(sl, 0.6, 6.3, 12.1, 0.5, [[B("우리가 더한 것  "), ("평균이 아닌 최악 기준의 보고, 두 번째 코퍼스에 진짜와 가짜를 모두 두는 통제. 확인한 범위에서 공개된 한국어 전용 평가셋은 없었음", {})]], size=14)

# 5 method: labels and grid
sl = slide("PROPOSED METHOD", "정답은 출처이고, 처리는 양쪽에 똑같이 적용합니다",
           "사람이 말했는가, 생성 시스템이 만들었는가가 정답입니다. 코덱과 보코더 통과는 출처를 바꾸지 않으므로 진짜와 가짜 양쪽에 같은 함수로 적용합니다. 직접 학습한 기준 모델은 이 처리를 거친 진짜를 거의 가짜로 부르지 않았습니다. 생성기는 음성 변환 2종과 TTS 3종이고, Qwen3-TTS는 코덱 토큰을 만드는 최신 계열입니다.")
box(sl, 0.6, 1.85, 5.9, 4.75)
text(sl, 0.85, 2.0, 5.4, 0.4, "출처 (정답)", size=16, bold=True, color=MUTED)
box(sl, 0.85, 2.5, 5.4, 0.75, fill=WHITE, line=REAL)
text(sl, 1.05, 2.5, 5.0, 0.75, [[G("사람  "), ("Zeroth-Korean, FLEURS 한국어", {})]], size=15, anchor=MSO_ANCHOR.MIDDLE)
box(sl, 0.85, 3.4, 5.4, 1.55, fill=WHITE, line=FAKE)
text(sl, 1.05, 3.5, 5.0, 1.4, [[R("생성 시스템 5종")], [("음성 변환: kNN-VC, OpenVoice v2", {"size": 14})], [("TTS: XTTS-v2, MMS-TTS, Qwen3-TTS", {"size": 14})]], size=15, space=4)
text(sl, 0.85, 5.15, 5.4, 0.4, "처리 (정답을 바꾸지 않음)", size=16, bold=True, color=MUTED)
_pf = [BS["b1"]["fa_by_processing_logo"][c] for c in ("human/mulaw", "human/vocos", "human/bigvgan")]
text(sl, 0.85, 5.6, 5.4, 0.9, ["원본, μ-law, Vocos, BigVGAN 통과. 진짜와 가짜에 같은 함수",
                              [(f"B1 은 이 처리를 거친 Zeroth 진짜를 {rng(_pf)}% 만 가짜로 판정", {"color": MUTED, "size": 13})]], size=14, space=3)
tbl(sl, 6.9, 1.85, 5.8, 2.2, ["", "train", "dev", "eval"], [
    ["Zeroth 발화", f"{D['utts']['train']:,}", f"{D['utts']['dev']:,}", f"{D['utts']['eval']:,}"],
    ["Zeroth 화자", D["speakers"]["train"], D["speakers"]["dev"], D["speakers"]["eval"]],
    ["FLEURS 진짜", "없음", D["fleurs_real"]["dev"], D["fleurs_real"]["eval"]]], widths=[2.2, 1.2, 1.2, 1.2], size=14)
text(sl, 6.9, 4.2, 5.8, 2.5, [[B("전체 격자 "), (f"{D['files_total']:,}개 파일, 공개 평가셋 {n_eval:,}개", {})],
                              [B("대칭 처리 "), ("4초 고정 길이, 음량 정규화, 페이드를 모든 파일에", {})],
                              [B("문장 일치 "), ("진짜와 가짜가 같은 문장", {})],
                              [B("화자 분리 "), ("train, dev, eval 의 화자가 겹치지 않음", {})],
                              [B("평가에만 쓰는 자료 "), (f"진짜 코퍼스 X1 {EX['n_files']['human_slr97']:,}개, X2 {EX['n_files']['human_minds14']:,}개. 새 생성기 2종", {})]], size=14, space=7)

# 6 method: protocol
sl = slide("PROPOSED METHOD", "생성기를 하나씩 빼고, 임계값은 미리 고정합니다",
           "5종 중 4종으로 학습하고 뺀 1종을 평가하는 것을 다섯 번 반복합니다. 임계값은 dev에서 정하고 eval에서는 바꾸지 않습니다. EER은 임계값을 평가 자료에 맞춰 다시 고른 값이라 보조로만 봅니다. 생성물은 글자 오류율과 지름길 점검으로 검증했고, MMS-TTS에는 지름길이 있다는 것을 그대로 보고합니다.")
for i, (h, b) in enumerate([("생성기 하나씩 빼기", "5종 중 4종 + Zeroth 진짜로 학습, 뺀 1종을 평가. 5번 반복"),
                            ("임계값은 dev 에서 고정", "dev 의 진짜와 학습 생성기 사이 EER 지점. eval 과 FLEURS 는 쓰지 않음"),
                            ("순위 값", "같은 코퍼스 안에서 잰 미탐지와 오경보의 평균. 50 이면 무작위 수준"),
                            ("seed 3개와 구간", "학습 화자 80% 를 다시 뽑음. 화자 단위 부트스트랩")]):
    y = 1.85 + i * 1.18
    box(sl, 0.6, y, 6.3, 1.05)
    text(sl, 0.8, y, 0.6, 1.05, str(i + 1), size=26, bold=True, color=REAL, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, 1.45, y + 0.12, 5.3, 0.9, [[B(h)], [(b, {"color": MUTED, "size": 13})]], size=16, space=2)
text(sl, 7.3, 1.85, 5.4, 0.4, "기준 모델", size=16, bold=True, color=MUTED)
text(sl, 7.3, 2.25, 5.4, 1.3, [[B("B0 "), ("파일 통계만.  ", {}), B("Z1 "), ("AASIST 공개 가중치", {})], [B("B1 "), ("XLS-R 고정 특징 + 로지스틱 회귀", {})],
                              [B("B2 "), ("XLS-R 전체 미세 조정.  ", {}), B("Z2, B3 "), ("공개 탐지기 (참고)", {})]], size=14, space=4)
text(sl, 7.3, 3.5, 5.4, 0.4, "생성물 검증", size=16, bold=True, color=MUTED)
tbl(sl, 7.3, 3.95, 5.4, 2.6, ["생성기", "글자 오류율 %", "지름길 EER %"],
    [[NAME[g], f(CER["fleurs"][g]["cer_mean"]), f(SH["zeroth"][g]["eer"])] for g in GENS], widths=[2.2, 1.6, 1.6], size=13,
    hl={(GENS.index("knnvc"), 1), (GENS.index("mms_tts_kor"), 2)})
text(sl, 7.3, 6.62, 5.4, 0.35, f"글자 오류율은 FLEURS 조건 (사람 {f(CER['fleurs']['human']['cer_mean'])}%). 지름길은 통계 하나만 쓴 최저 EER, 50% 면 단서 없음", size=10, color=MUTED)

# leaderboard
ranked = sorted(BD["ranked"], key=rankv)
refs = sorted([k for k in BS if k not in BD["ranked"]], key=rankv)
sl = slide("RESULTS", "Leaderboard: AASIST 와 파일 통계는 무작위 수준입니다",
           f"순위 값은 생성기를 하나씩 뺀 다섯 번의 평균이고, 같은 코퍼스 안에서 잰 미탐지와 오경보의 평균입니다. 50이면 무작위 수준입니다. 파일 통계만 쓴 B0와 AASIST 공개 가중치는 50 근처이고 서로 구분되지 않습니다. B1은 {f(rankv('b1'))}, B2는 {f(rankv('b2'))}입니다. 순위 값의 정의를 첫 채점 뒤에 정했기 때문에 B1과 B2의 순서는 주장하지 않습니다. 아래 참고 행은 FLEURS를 학습에 쓴 시스템이라 순위에서 뺐습니다. 비교 55개에 다중 비교 보정을 해도 구분되는 쌍의 수는 그대로입니다.")
lrow = lambda k, ref=False: [("참고 · " if ref else "") + SYSK[k], f(rankv(k)), f"{f(BS[k]['rank_within_ci'][0])}~{f(BS[k]['rank_within_ci'][1])}",
                             f"{f(BS[k]['worst_within']['mean'])} ({NAME[BS[k]['worst_within']['generator']]})"]
tbl(sl, 0.6, 1.8, 8.6, 4.9, ["System", "순위 값", "95% 구간", "최악 (뺀 생성기)"],
    [lrow(k) for k in ranked] + [["같은 답만 내기 (정의상)", f(BD["constant_output"]), "", ""]] + [lrow(k, True) for k in refs],
    widths=[4.4, 1.1, 1.5, 2.3], size=12, hl={(0, 1)})
box(sl, 9.5, 1.85, 3.2, 2.3)
text(sl, 9.7, 1.95, 2.8, 0.4, "순위 값", size=14, bold=True, color=MUTED)
text(sl, 9.7, 2.35, 2.8, 1.7, "뺀 생성기의 가짜와 같은 코퍼스의 진짜를 놓고 잰 (미탐지 + 오경보) / 2. Zeroth 안과 FLEURS 안의 평균. 낮을수록 좋음", size=13)
box(sl, 9.5, 4.35, 3.2, 2.35, fill=WHITE, line=RULE)
text(sl, 9.7, 4.45, 2.8, 2.2, [[B("다중 비교 보정")], [(f"비교 {AX['n_comparisons']}개에 Bonferroni 를 적용해도 구분되는 비교는 {AX['n_distinct_95']}개 → {AX['n_distinct_bonferroni']}개", {"size": 13})],
                               [("B0, Z1a, Z1b 는 서로와도 50 과도 구분되지 않음", {"size": 13, "color": MUTED})]], size=14, space=5)

# 7 results: scaling
ks = sorted(SC, key=int)
sl = slide("RESULTS", "생성기를 늘리면 평균은 내려가지만 최악은 남습니다",
           f"가짜 학습 파일 수를 고정하고 종류만 늘렸습니다. 평균 미탐지율은 {f(SC['1']['mean_miss_R1'])}%에서 {f(SC['4']['mean_miss_R1'])}%로 내려갑니다. 그러나 가장 나쁜 생성기인 Qwen3-TTS는 계속 99% 이상 놓칩니다. 평균만 봤다면 좋아진다고만 말했을 것입니다. 그리고 평균이 내려가는 것의 일부는 학습 조합에 Qwen3-TTS가 들어가는 비율이 늘어서입니다. 다음 장에서 이어집니다.")
chart(sl, 0.6, 1.8, 7.9, 4.4, [f"학습 생성기 {k}개" for k in ks], [("뺀 생성기의 평균 미탐지율 %", [SC[k]["mean_miss_R1"] for k in ks]), ("가장 나쁜 생성기의 미탐지율 %", [SC[k]["worst_miss_R1"] for k in ks])], [REAL, FAKE], vmax=110)
box(sl, 8.9, 1.85, 3.8, 2.15)
text(sl, 9.15, 1.95, 3.3, 0.8, [[(f(SC["1"]["mean_miss_R1"]) + " → " + f(SC["4"]["mean_miss_R1"]) + "%", {"size": 30, "bold": True, "color": REAL})]], size=30)
text(sl, 9.15, 2.75, 3.3, 1.1, "평균 미탐지율. 파일 수는 같고 종류만 1개에서 4개로", size=14, color=MUTED)
box(sl, 8.9, 4.2, 3.8, 2.15)
text(sl, 9.15, 4.3, 3.3, 0.8, [[(f(min(SC[k]["worst_miss_R1"] for k in ks)) + "% 이상", {"size": 30, "bold": True, "color": FAKE})]], size=30)
text(sl, 9.15, 5.1, 3.3, 1.1, "최악 (Qwen3-TTS). 학습 생성기를 늘려도 그대로", size=14, color=MUTED)
text(sl, 8.9, 6.45, 3.8, 0.3, "B1, eval, seed 3개 평균", size=11, color=MUTED)
_sq = S["subsets"]["by_k_and_qwen"]["full"]
text(sl, 0.6, 6.3, 7.9, 0.6, [[B("주의  "), (f"평균이 내려가는 것의 일부는 Qwen3-TTS 가 든 조합이 늘어서다. Qwen3-TTS 없이 학습한 조합만 보면 나머지 생성기의 미탐지는 "
                                          f"{f(_sq['k1_without_qwen']['miss_z_others_unseen'])} → {f(_sq['k2_without_qwen']['miss_z_others_unseen'])} → {f(_sq['k3_without_qwen']['miss_z_others_unseen'])}% (1, 2, 3종), "
                                          f"Qwen3-TTS 하나만 학습하면 {f(_sq['k1_with_qwen']['miss_z_others_unseen'])}%", {})]], size=12, color=MUTED)

# 8 results: logo table
sl = slide("RESULTS", "실패는 한 생성기에 몰려 있고, 탐지기를 바꿔도 같습니다",
           f"다섯 중 넷은 빼도 0에서 2%만 놓칩니다. Qwen3-TTS를 빼면 고정 특징은 {f(qf['miss_R1'])}%, 미세 조정은 {f(qt['miss_R1'])}%를 놓칩니다. 미세 조정에서 EER은 오히려 더 나쁩니다. 오른쪽 열을 보면 두 탐지기 모두 FLEURS의 진짜 음성을 대부분 가짜로 부릅니다. 이것이 두 번째 실패입니다.")
rows = [[NAME[g], f(LF["held_out"][g]["miss_R1"]), f(LF["held_out"][g]["eer"]), f(LF["held_out"][g]["fa_fleurs_R1"]),
         f(LT["held_out"][g]["miss_R1"]), f(LT["held_out"][g]["eer"]), f(LT["held_out"][g]["fa_fleurs_R1"])] for g in GENS]
rows.append(["평균 / 최악", f"{f(LF['mean_miss_R1'])} / {f(LF['worst_miss_R1'])}", "", "", f"{f(LT['mean_miss_R1'])} / {f(LT['worst_miss_R1'])}", "", ""])
qi = GENS.index("qwen3_tts")
tbl(sl, 0.6, 1.85, 12.1, 3.7, ["뺀 생성기", "B1 미탐지", "B1 EER", "B1 FLEURS 오경보", "B2 미탐지", "B2 EER", "B2 FLEURS 오경보"], rows,
    widths=[2.3, 1.5, 1.3, 2.0, 1.5, 1.3, 2.0], size=14, hl={(qi, 1), (qi, 2), (qi, 4), (qi, 5)})
text(sl, 0.6, 5.7, 12.1, 1.3, [[B("B1 "), ("고정 특징 + 로지스틱 회귀   ", {}), B("B2 "), ("미세 조정.   값은 %, eval, seed 3개 평균", {})],
                               [("Zeroth 진짜의 오경보는 모든 칸에서 3% 미만. ", {}), R("FLEURS 진짜는 대부분 가짜로 판정")],
                               [B("두 실패는 묶여 있다  "), (f"B1 은 Qwen3-TTS 를 학습에서 빼면 FLEURS 오경보가 {f(qf['fa_fleurs_R1'])}% 로 내려가지만, 그 대신 Qwen3-TTS 를 {f(qf['miss_R1'])}% 놓친다", {})]], size=14, space=6)

# new generators scored with every training combination (LOG 28)
NF = S["newgen_folds"]
_nfall = list(NF["systems"]["b1"]["combos"].values())
_nfq = lambda has, c: [(v["cells"][c]["miss"]["mean"] if c != "fa" else v["fa_fleurs"]["mean"]) for v in _nfall if v["has_qwen"] == has]
_avg = lambda xs: sum(xs) / len(xs)
_nfc = lambda name, fold: NF["systems"][name]["combos"][NF["folds"][fold]]
_nq_ok = sum(v["holds"] for v in NF["predictions"].values())
_w = WM["systems"]["b1"]
_nfmx = lambda v: {"mms_tts_kor", "xtts_v2"} <= set(v["seen"])
_sup_in = [v for v in _nfall if not v["has_qwen"] and _nfmx(v)]
_sup_out = [v for v in _nfall if not v["has_qwen"] and not _nfmx(v)]
_supm = lambda vs: rng([v["cells"]["supertonic3"]["miss"]["mean"] for v in vs])
sl = slide("RESULTS", "Chatterbox 는 Qwen3-TTS 를 학습했을 때만 잡힙니다",
           f"5종 밖에서도 같은지 보려고, 학습에도 dev에도 넣지 않은 생성기 둘로 eval 문장을 다시 만들었습니다. Supertonic 3와 Chatterbox입니다. 5종을 모두 학습한 B1은 둘을 거의 다 잡았습니다. "
           f"그런데 학습 조합 31개를 모두 돌려 보면 선이 하나로 갈립니다. Qwen3-TTS를 학습에 넣은 {len(_nfq(True, 'fa'))}개 조합은 Chatterbox를 평균 {f(_avg(_nfq(True, 'chatterbox')))}%만 놓치지만 FLEURS 진짜의 평균 {f(_avg(_nfq(True, 'fa')))}%를 가짜로 부릅니다. "
           f"넣지 않은 {len(_nfq(False, 'fa'))}개 조합은 오경보가 거의 없는 대신 Chatterbox를 평균 {f(_avg(_nfq(False, 'chatterbox')))}% 놓칩니다. Chatterbox를 잡으면서 FLEURS 진짜를 통과시키는 조합은 한 코퍼스로 학습한 B1에 없습니다. "
           f"Supertonic 3는 다릅니다. Qwen3-TTS 없이도 MMS-TTS와 XTTS-v2를 함께 학습한 {len(_sup_in)}개 조합은 {_supm(_sup_in)}%만 놓쳤습니다. 다만 이 둘은 고주파 비율 하나로도 어느 정도 갈리는 생성기입니다. "
           f"두 코퍼스로 학습한 B1-C는 둘 다 낮지만, Qwen3-TTS를 빼면 다시 Chatterbox를 놓칩니다. 대규모 탐지 학습을 거친 특징을 쓰는 B3는 Qwen3-TTS 없이도 새 생성기를 잡습니다. "
           f"예측 다섯 개 중 {_nq_ok}개가 맞았고, 틀린 하나가 Supertonic 3입니다. 새 생성기의 음성은 표본을 들어 확인했습니다.")
chart(sl, 0.6, 1.8, 6.1, 3.45, [f"Qwen3-TTS 없이 학습 ({len(_nfq(False, 'fa'))}개 조합)", f"Qwen3-TTS 넣고 학습 ({len(_nfq(True, 'fa'))}개 조합)"],
      [("Chatterbox 미탐지 %", [_avg(_nfq(False, "chatterbox")), _avg(_nfq(True, "chatterbox"))]),
       ("Supertonic 3 미탐지 %", [_avg(_nfq(False, "supertonic3")), _avg(_nfq(True, "supertonic3"))]),
       ("FLEURS 진짜 오경보 %", [_avg(_nfq(False, "fa")), _avg(_nfq(True, "fa"))])],
      [FAKE, RGBColor.from_string("D9A096"), REAL], title="B1 의 학습 조합 31개, 조합 평균 (Zeroth 안의 미탐지)", vmax=110)
tbl(sl, 6.95, 1.8, 5.75, 3.45, ["모델과 학습 (%)", "Chatterbox 미탐지", "FLEURS 오경보", "Qwen3-TTS 미탐지"],
    [[lab, f(_nfc(k, fo)["cells"]["chatterbox"]["miss"]["mean"]), f(_nfc(k, fo)["fa_fleurs"]["mean"]), f(_nfc(k, fo)["miss_zeroth_known"]["qwen3_tts"])]
     for k, fo, lab in [("b1", "all", "B1, 5종 전부"), ("b1", "without_qwen3_tts", "B1, Qwen3-TTS 뺌"), ("b1_C", "all", "B1-C, 5종 전부"),
                        ("b1_C", "without_qwen3_tts", "B1-C, Qwen3-TTS 뺌"), ("b3", "all", "B3, 5종 전부"), ("b3", "without_qwen3_tts", "B3, Qwen3-TTS 뺌")]],
    widths=[1.95, 1.2, 1.5, 1.2], size=12, hl={(0, 2), (1, 1), (1, 3), (3, 1), (3, 3), (4, 2), (5, 3)})
text(sl, 0.6, 5.36, 12.1, 1.7, [
    [B("한 코퍼스로 학습한 B1  "), (f"Qwen3-TTS 를 넣으면 Chatterbox 를 {rng(_nfq(True, 'chatterbox'))}% 만 놓치지만 FLEURS 진짜의 {rng(_nfq(True, 'fa'))}% 를 가짜로 부른다. "
                               f"빼면 {rng(_nfq(False, 'chatterbox'))}% 를 놓치고 오경보는 {rng(_nfq(False, 'fa'))}%", {})],
    [B("Supertonic 3 는 다르다  "), (f"Qwen3-TTS 없이도 MMS-TTS 와 XTTS-v2 를 함께 학습한 {len(_sup_in)}개 조합은 {_supm(_sup_in)}% 만 놓친다 "
                                f"(오경보 {rng([v['fa_fleurs']['mean'] for v in _sup_in])}%). 나머지 {len(_sup_out)}개 조합은 {_supm(_sup_out)}%", {})],
    [B("두 코퍼스로 학습한 B1-C  "), (f"5종을 모두 학습하면 Chatterbox {f(_nfc('b1_C', 'all')['cells']['chatterbox']['miss']['mean'])}%, 오경보 {f(_nfc('b1_C', 'all')['fa_fleurs']['mean'])}% 로 둘 다 낮다. "
                                f"Qwen3-TTS 를 빼면 다시 {f(_nfc('b1_C', 'without_qwen3_tts')['cells']['chatterbox']['miss']['mean'])}% 를 놓친다", {})],
    [(f"예측 5개 중 {_nq_ok}개 적중. 워터마크만 넣은 진짜의 B1 오경보 {f(_w['fa']['human_rt'])} → {f(_w['fa']['human_wm'])}%. 다시 학습한 B2 는 Chatterbox 를 "
      f"{f(B2X['systems']['b2']['values']['new/chatterbox/miss']['mean'])}% 놓침. 새 생성기 음성은 표본 청취로 확인", {"color": MUTED, "size": 11})]], size=12, space=3)

# 9 results: two corpus
sl = slide("RESULTS", "두 코퍼스로 학습하면 넣은 코퍼스의 오경보는 사라집니다",
           f"조건 A는 Zeroth만, B는 FLEURS 진짜를 추가, C는 FLEURS 진짜와 가짜를 모두 추가한 것입니다. A의 미탐지가 낮은 것은 FLEURS를 통째로 가짜로 부르기 때문입니다. B는 오경보를 없애는 대신 가짜를 놓치고, C에서 둘 다 내려갑니다. 그러나 C에서도 Qwen3-TTS를 빼면 FLEURS 안의 EER이 {f(TF['held_out']['C']['qwen3_tts']['eer_fleurs'])}%입니다. 그리고 사라지는 것은 학습에 넣은 코퍼스의 오경보입니다. 넣지 않은 전화 음성 X2에서는 {f(EX['systems']['b1_C']['fa_logo']['human_minds14'])}%가 남습니다.")
arms = ["A", "B", "C"]
lab = ["A  Zeroth 만", "B  + FLEURS 진짜", "C  + FLEURS 진짜와 가짜"]
chart(sl, 0.6, 1.8, 6.0, 3.45, lab, [("FLEURS 진짜 오경보 %", [TF["all"][a]["fa_fleurs"] for a in arms]), ("FLEURS 조건 평균 미탐지 %", [TF["all"][a]["mean_miss_fleurs"] for a in arms])], [REAL, FAKE], title="B1 고정 특징", vmax=110)
chart(sl, 6.75, 1.8, 6.0, 3.45, lab, [("FLEURS 진짜 오경보 %", [TT["all"][a]["fa_fleurs"] for a in arms]), ("FLEURS 조건 평균 미탐지 %", [TT["all"][a]["mean_miss_fleurs"] for a in arms])], [REAL, FAKE], title="B2 미세 조정", vmax=110)
box(sl, 0.6, 5.38, 12.1, 1.45)
text(sl, 0.85, 5.42, 11.6, 1.37, [[B("처음 보는 생성기 문제는 남는다 (조건 C). "), (f"Qwen3-TTS 를 빼면 FLEURS 안 EER {f(TF['held_out']['C']['qwen3_tts']['eer_fleurs'])}% (B1), {f(TT['held_out']['C']['qwen3_tts']['eer_fleurs'])}% (B2)", {})],
                                 [(f"OpenVoice v2 를 빼면 미탐지 {f(TF['held_out']['C']['openvoice_v2']['miss_fleurs'])}% (B1), {f(TT['held_out']['C']['openvoice_v2']['miss_fleurs'])}% (B2).  5종 전부 학습, FLEURS eval, seed 3개 평균", {"color": MUTED, "size": 13})],
                                 [B("학습에 넣지 않은 코퍼스  "), (f"B1-C 의 진짜 오경보는 X1 {f(EX['systems']['b1_C']['fa_logo']['human_slr97'])}%, 전화 음성 X2 {f(EX['systems']['b1_C']['fa_logo']['human_minds14'])}%", {"size": 14})]],
     size=15, space=4, anchor=MSO_ANCHOR.MIDDLE)

# reject scores
RJM = ["maha", "knn", "conf"]
qrej = RJ["per_generator"]["maha"]["qwen3_tts"]
rjs = RJ["summary"]
sl = slide("RESULTS", "거부 점수는 처음 보는 조건의 진짜를 더 거부합니다",
           f"거부 점수는 입력이 학습 자료에서 얼마나 먼지를 재서, 멀면 판정을 보류하는 점수입니다. 세 가지를 썼습니다. 학습 자료 분포와의 거리인 maha, 가까운 이웃과의 거리인 knn, 판정 점수가 임계값에 얼마나 가까운지인 conf입니다. maha는 처음 보는 코퍼스의 진짜를 대부분 거부하지만, 학습에서 뺀 Qwen3-TTS의 가짜는 {f(qrej['reject/new_fake'])}%만 거부합니다. 코퍼스를 맞춰 FLEURS 문장으로 만든 가짜와 비교해도 같습니다. maha는 새 코퍼스의 음성이면 진짜와 가짜를 가리지 않고 거부합니다. 그래서 거부를 탐지에 붙이면 순위 값이 오히려 나빠집니다. 설정 24개를 바꿔도, 설정을 dev만으로 골라도 B1의 특징에서는 같았습니다.")
rr = [[lab] + [f(EX["reject"][m][f"reject/{k}"]) for m in RJM] for k, lab in
      [("zeroth", "Zeroth 진짜 (학습한 코퍼스)"), ("fleurs", "FLEURS 진짜"), ("human_slr97", "X1 진짜"), ("human_minds14", "X2 진짜")]]
rr += [[f"처음 보는 {NAME[g]} 가짜"] + [f(RJ["per_generator"][m][g]["reject/new_fake"]) for m in RJM] for g in GENS]
rr += [["FLEURS 문장의 뺀 생성기 가짜 (범위)"] + [rng([RJ["per_generator"][m][g]["reject/new_fake_fleurs"] for g in GENS]) for m in RJM]]
qi = 4 + GENS.index("qwen3_tts")
tbl(sl, 0.6, 1.8, 7.3, 4.5, ["거부된 비율 (%)", "maha", "knn", "conf"], rr, widths=[3.4, 1.3, 1.3, 1.3], size=13,
    hl={(1, 1), (2, 1), (3, 1), (qi, 1), (qi, 2), (qi, 3)})
box(sl, 8.2, 1.85, 4.5, 2.1)
text(sl, 8.45, 1.95, 4.0, 0.4, "거부를 탐지에 붙이면", size=14, bold=True, color=MUTED)
text(sl, 8.45, 2.35, 4.0, 0.7, [[(f"{f(rjs['maha']['rank_within_plain'])} → {f(rjs['maha']['rank_within_combined'])}", {"size": 30, "bold": True, "color": FAKE})]], size=30)
text(sl, 8.45, 3.1, 4.0, 0.8, f"순위 값 (maha). knn {f(rjs['knn']['rank_within_combined'])}, conf {f(rjs['conf']['rank_within_combined'])} 로 모두 나빠짐", size=13, color=MUTED)
box(sl, 8.2, 4.15, 4.5, 2.15, fill=WHITE, line=RULE)
_dq = AX["devsel"]["folds"]["niimms300m"]["qwen3_tts"]["eval"]
text(sl, 8.45, 4.25, 4.0, 2.0, [[B("설정과 특징을 바꿔도")], [("B1 특징: 24개 설정 모두 같은 방향", {"size": 13})],
                                [(f"B3 특징: dev 로 고른 설정은 뺀 Qwen3-TTS 가짜를 {f(_dq['reject_new_fake'])}% 만 거부", {"size": 13})],
                                [("eval 을 본 뒤에는 가르는 설정이 하나 있었음 (예측 실패)", {"size": 13, "color": MUTED})]], size=14, space=5)
text(sl, 0.6, 6.45, 12.1, 0.5, [[B("답  "), ("거부 점수는 둘을 구분하지 못한다. 새 코퍼스의 음성이면 진짜와 가짜를 가리지 않고 거부한다", {})]], size=15)

# extra corpora, reverberation, augmentation
exs = EX["systems"]
cellr = lambda src, k, part, g, c: src["systems"][k]["rate"][part][g][c]["mean"]
CMP = [("B1", AG, "b1"), ("B1+RN", AG, "b1_RN"), ("B1-C", TC, "b1_C"), ("B1-C+RN", TC, "b1_C_RN")]
sl = slide("RESULTS", "같은 녹음에 울림만 입혀도 판정이 뒤집힙니다",
           f"진짜 음성 코퍼스 두 곳을 더 넣어 오경보만 쟀습니다. X1은 같은 사람들이 세 방에서 녹음한 낭독이고 X2는 전화 음성입니다. B1은 X1의 {f(exs['b1']['fa_logo']['human_slr97'])}%, X2의 {f(exs['b1']['fa_logo']['human_minds14'])}%를 가짜로 부릅니다. 울림이 거의 없는 무향실 녹음에서 오경보가 가장 높았습니다. 그래서 같은 녹음에 계산한 울림만 입혀 다시 채점했습니다. 무향실 진짜의 오경보는 {f(cellr(AG, 'b1', 'logo', 'x1_anechoic', 'c0'))}%에서 {f(cellr(AG, 'b1', 'logo', 'x1_anechoic', 'rvb_l'))}%로 내려가고, 같은 울림에서 학습한 가짜의 미탐지는 {rng([cellr(AG, 'b1', 'seen', g, 'rvb_l') for g in GENS])}%로 올라갑니다. 탐지기가 본 것의 큰 부분이 울림입니다. 학습 때 울림과 잡음을 입힌 복사본을 섞으면 진짜의 오경보와 울림 속 미탐지는 줄지만, 처음 보는 Qwen3-TTS는 그대로이고, 원본 조건에서 뺀 OpenVoice v2와 MMS-TTS는 오히려 더 놓칩니다.")
text(sl, 0.6, 1.8, 5.6, 0.35, "진짜 음성의 오경보 (%).  X1 낭독 (세 방), X2 전화 음성", size=13, bold=True, color=MUTED)
tbl(sl, 0.6, 2.15, 5.6, 2.3, ["System", "Zeroth", "FLEURS", "X1", "X2"],
    [[SYSK[k].split(" ")[0]] + [f(exs[k]["fa_logo"][c]) for c in ("zeroth", "fleurs", "human_slr97", "human_minds14")] for k in ["b1", "b3", "b1_C", "nii_asis", "aasist_cal"]],
    widths=[1.6, 1, 1, 1, 1], size=12)
_RV3 = ["c0", "rvb_s", "rvb_l"]
text(sl, 0.6, 4.6, 5.6, 0.35, "같은 녹음에 계산한 울림만 입히면 (B1, %)", size=13, bold=True, color=MUTED)
tbl(sl, 0.6, 4.95, 5.6, 1.65, ["", "원본", "약한 울림", "강한 울림"], [
    ["X1 무향실 진짜 오경보"] + [f(cellr(AG, "b1", "logo", "x1_anechoic", c)) for c in _RV3],
    ["FLEURS 진짜 오경보"] + [f(cellr(AG, "b1", "logo", "fleurs", c)) for c in _RV3],
    ["학습한 5종 가짜 미탐지"] + [rng([cellr(AG, "b1", "seen", g, c) for g in GENS]) for c in _RV3]],
    widths=[2.3, 0.9, 1.15, 1.25], size=12, hl={(0, 1), (2, 3)})
text(sl, 6.5, 1.8, 6.2, 0.35, "학습 때 울림과 잡음을 섞으면 (%)", size=14, bold=True, color=MUTED)
tbl(sl, 6.5, 2.15, 6.2, 2.9, [""] + [c[0] for c in CMP], [
    ["FLEURS 진짜 오경보"] + [f(cellr(s_, k, "logo", "fleurs", "c0")) for _, s_, k in CMP],
    ["X1 무향실 진짜 오경보"] + [f(cellr(s_, k, "logo", "x1_anechoic", "c0")) for _, s_, k in CMP],
    ["5종 미탐지, 강한 울림"] + [rng([cellr(s_, k, "seen", g, "rvb_l") for g in GENS]) for _, s_, k in CMP],
    ["처음 보는 Qwen3-TTS 미탐지"] + [f(cellr(s_, k, "heldout", "qwen3_tts", "c0")) for _, s_, k in CMP],
    ["순위 값"] + [f(s_["systems"][k]["board"]["rank_within"]["mean"]) for _, s_, k in CMP]],
    widths=[2.0, 1.05, 1.05, 1.05, 1.05], size=12, hl={(3, 1), (3, 2), (3, 3), (3, 4)})
text(sl, 6.5, 5.25, 6.2, 1.4, [[B("+RN "), ("울림, 잡음, 둘 다 입힌 복사본을 학습에 추가", {})],
                               [(f"진짜의 오경보와 울림 속 미탐지는 줄지만 뺀 Qwen3-TTS 는 그대로이고, 원본 조건에서 뺀 OpenVoice v2 와 MMS-TTS 는 더 놓친다 "
                                 f"({f(cellr(AG, 'b1', 'heldout', 'openvoice_v2', 'c0'))} → {f(cellr(AG, 'b1_RN', 'heldout', 'openvoice_v2', 'c0'))}%, "
                                 f"{f(cellr(AG, 'b1', 'heldout', 'mms_tts_kor', 'c0'))} → {f(cellr(AG, 'b1_RN', 'heldout', 'mms_tts_kor', 'c0'))}%)", {"color": MUTED, "size": 13})]], size=14, space=5)
text(sl, 0.6, 6.75, 12.1, 0.3, "X1, X2, 울림, 잡음의 음성은 표본 청취로 확인", size=11, color=MUTED)

# fakes made from the recordings of the X1 speaker (LOG 29, EVAL_PLAN_X1FAKE.md)
XF = S["x1fake"]
XROOMS = [("AnechoicChamber", "무향실"), ("AirbnbStudio", "원룸"), ("DanceStudio", "무용실")]
xv = lambda name, key, fold="all": XF["systems"][name]["folds"][fold]["values"][key]["mean"]
xci = lambda name, key: XF["systems"][name]["folds"]["all"]["ci"][key]
_xbad = [k for k in XF["predictions"] if not XF["predictions"][k]["holds"]]
if not os.environ.get("KDF_SUMMARY"):
    assert _xbad == ["XF1", "XF3", "XF10"] and max(xv(k, f"openvoice_v2_x1/miss/{r}") for k in ("b1", "b1_C") for r, _ in XROOMS) == 0
XF_TITLE = "X1 의 가짜: 두 코퍼스 학습은 통했고, 울림 예측은 틀렸습니다"
XF_NOTES = (f"지금까지 X1에서는 진짜만 쟀습니다. 그래서 X1 화자의 녹음을 재료로 가짜를 만들어 X1 안에서 진짜와 견줬습니다. 화자 한 명이 문장 {XF['n']['sentences']}개를 세 방에서 세 번씩 읽은 녹음 "
            f"{XF['n']['paired_real']}개와, 그것으로 만든 다섯 생성기의 가짜입니다. 모델과 임계값은 그대로입니다. 결과는 세 가지입니다. 첫째, 두 코퍼스 학습은 학습에 넣지 않은 X1에서도 평균 균형 오류를 "
            f"{f(xv('b1', 'mean_balanced'))}%에서 {f(xv('b1_C', 'mean_balanced'))}%로 낮췄습니다. 줄어든 것은 대부분 진짜의 오경보입니다. 둘째, 울리는 방의 녹음을 변환한 가짜가 통과할 것이라는 예측은 틀렸습니다. "
            f"하나도 놓치지 않았습니다. 앞의 울림 결과는 가짜를 만든 뒤에 울림이 더해지는 경우로 한정합니다. 셋째, 참조 녹음을 복제하는 Qwen3-TTS는 학습에 넣었는데도 무용실 재료에서 "
            f"{f(xv('b1', 'qwen3_tts_x1/miss/DanceStudio'))}%를 놓쳤습니다. 예측 {len(XF['predictions'])}개 중 {len(XF['predictions']) - len(_xbad)}개가 맞았습니다. 화자가 한 명인 좁은 자료입니다.")
XF_POINTS = [[B("두 코퍼스 학습  "), (f"학습에 넣지 않은 X1 에서 평균 균형 오류 B1 {f(xv('b1', 'mean_balanced'))} → B1-C {f(xv('b1_C', 'mean_balanced'))}%, "
                                  f"B2 {f(xv('b2', 'mean_balanced'))} → B2-C {f(xv('b2_C', 'mean_balanced'))}% (대부분 진짜 오경보가 준 것)", {})],
             [B("틀린 예측  "), (f"울리는 방의 녹음을 변환한 가짜 (OpenVoice v2) 는 통과하지 못했다 (B1 미탐지 {f(xv('b1', 'openvoice_v2_x1/miss/DanceStudio'))}%). "
                               f"앞의 울림 결과는 '만든 뒤에 입힌 울림' 으로 한정", {})],
             [B("남은 실패  "), (f"Qwen3-TTS: 학습에 넣어도 무용실 재료에서 {f(xv('b1', 'qwen3_tts_x1/miss/DanceStudio'))}% 놓침, 빼면 {f(xv('b1', 'qwen3_tts_x1/miss/all', 'without_qwen3_tts'))}% 통과. "
                               f"+RN 은 XTTS-v2 를 {f(xv('b1_RN', 'xtts_v2_x1/miss/all'))}% 놓침", {})]]
XSHORT = {"knnvc": "kNN-VC", "openvoice_v2": "OpenVoice", "xtts_v2": "XTTS", "mms_tts_kor": "MMS", "qwen3_tts": "Qwen3"}
sl = slide("RESULTS", XF_TITLE, XF_NOTES)
chart(sl, 0.6, 1.8, 5.0, 3.25, [lab for _, lab in XROOMS],
      [(lab, [xv(k, f"qwen3_tts_x1/miss/{r}") for r, _ in XROOMS]) for k, lab in [("b1", "B1"), ("b1_C", "B1-C (두 코퍼스)"), ("b1_RN", "B1+RN (울림·잡음)")]],
      [FAKE, REAL, RGBColor.from_string("D9A096")], title="Qwen3-TTS X1 가짜의 방별 미탐지 (%)", vmax=110)
tbl(sl, 5.8, 1.8, 6.9, 3.25, ["5종 학습 (%)", "진짜 오경보"] + [XSHORT[g] for g in XF["generators"]] + ["평균 균형 오류"],
    [[lab, f(xv(k, "fa/all"))] + [f(xv(k, f"{g}_x1/miss/all")) for g in XF["generators"]] + [f(xv(k, "mean_balanced"))]
     for k, lab in [("b1", "B1"), ("b1_C", "B1-C"), ("b1_RN", "B1+RN"), ("b1_C_RN", "B1-C+RN"), ("b2", "B2"), ("b2_C", "B2-C"), ("nii_asis", "Z2a")]],
    widths=[1.08, 1.07, 0.8, 1.0, 0.62, 0.62, 0.71, 1.0], size=11)
text(sl, 0.6, 5.2, 12.1, 1.45, XF_POINTS or [""], size=12.5, space=4)
text(sl, 0.6, 6.75, 12.1, 0.3, f"X1: 화자 1명, 문장 {XF['n']['sentences']}개 × 방 3곳 × 읽기 3번. 가짜 음성은 표본 청취로 확인했고, 라이선스 때문에 수치만 싣는다", size=11, color=MUTED)

# 10 hypotheses
sl = slide("RESULTS", "미리 적은 가설 다섯 개 중 둘은 기각됐습니다",
           f"eval을 보기 전에 가설을 적었습니다. 처음에는 생성기 4종이었고 다섯 가설이 대체로 지지됐습니다. Qwen3-TTS를 추가하자 H4와 H5가 기각됐습니다. H4는 Qwen3-TTS를 학습에 넣은 네 조건에서 기각됐고, 뺀 조건에서는 {f(qf['fa_fleurs_R1'])}%였습니다. 다른 코퍼스에서 오경보가 없을 것이라는 예상과, EER은 낮게 나올 것이라는 예상이 틀렸습니다. 5종 판정은 4종 결과를 본 뒤의 것이고, 이후 실험은 모두 탐색적입니다.")
L4 = S["logo_frozen_4gen"]
fa4 = [LF["held_out"][g]["fa_fleurs_R1"] for g in GENS if g != "qwen3_tts"]
tbl(sl, 0.6, 1.85, 12.1, 3.6, ["가설 (채점 전에 고정)", "생성기 4종", "5종 (Qwen3-TTS 추가)"], [
    ["H1  뺀 생성기는 평균 20% 이상 놓친다", f"지지 ({f(L4['mean_miss_R1'])}%)", f"지지 ({f(LF['mean_miss_R1'])}%)"],
    ["H2  종류가 많을수록 덜 놓친다", "지지", f"지지 ({f(SC['1']['mean_miss_R1'])} → {f(SC['3']['mean_miss_R1'])}%)"],
    ["H3  진짜 기준 임계값이 미탐지를 줄인다", "지지", "일부만 지지"],
    ["H4  FLEURS 진짜의 오경보는 5% 이하", "부분 지지", f"기각 (5개 중 4개 조건, {f(min(fa4))}~{f(max(fa4))}%)"],
    ["H5  EER 은 낮은데 고정 임계값에서 놓친다", "지지", f"기각 (EER {f(SC['3']['per_generator']['qwen3_tts']['eer'])}%)"]],
    widths=[5.6, 2.6, 3.9], size=15, hl={(3, 2), (4, 2)})
box(sl, 0.6, 5.7, 12.1, 1.05, fill=WHITE, line=RULE)
_later = [BD["predictions"], EX["predictions"], S["reverb"]["predictions"], S["room"]["predictions"], AG["predictions"], TC["predictions"], AX["predictions"],
          NG["predictions"], B2X["predictions"], WM["predictions"], NF["predictions"], XF["predictions"]]
_np, _nh = sum(len(P) for P in _later), sum(v["holds"] for P in _later for v in P.values())
text(sl, 0.85, 5.7, 11.6, 1.05, [[B("이후 실험  "), (f"모두 탐색적이고 eval 을 다시 봄. 실험마다 채점 전에 예측을 적었고 {_np}개 중 {_nh}개가 맞음. 틀린 예측은 페이지에 그대로 실음", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)

# 12 conclusion
sl = slide("CONCLUSION", "결론과 한계",
           "다섯 가지를 말할 수 있습니다. 생성기를 늘리면 평균은 좋아지지만 최악은 남습니다. 한 코퍼스로 학습한 B1에서는 Qwen3-TTS와 Chatterbox를 잡는 학습 조합이 모두 다른 코퍼스의 진짜를 가짜로 부릅니다. 두 코퍼스 학습은 학습에 넣은 코퍼스의 오경보를 없애지만 처음 보는 생성기 문제는 남습니다. 거부 점수는 처음 보는 가짜보다 처음 보는 조건의 진짜에 더 크게 반응합니다. 그리고 같은 녹음에 울림만 입혀도 판정이 뒤집힙니다. 한계는 eval을 여러 번 본 것, 생성기 수, 계산으로 만든 울림, 청취 확인입니다.")
_cq = lambda has, c: rng(_nfq(has, c))
for i, (h, b) in enumerate([
        ("생성기를 늘리면 평균은 내려가고 최악은 남는다",
         f"평균 미탐지 {f(SC['1']['mean_miss_R1'])} → {f(SC['4']['mean_miss_R1'])}%, 최악 (Qwen3-TTS) 은 {f(min(SC[k]['worst_miss_R1'] for k in ks))}% 이상"),
        ("Qwen3-TTS 를 잡는 학습이 다른 코퍼스의 오경보를 만든다",
         f"B1 조합 31개: Qwen3-TTS 를 넣으면 FLEURS 오경보 {_cq(True, 'fa')}%, Chatterbox 미탐지 {_cq(True, 'chatterbox')}%. 빼면 {_cq(False, 'fa')}%, {_cq(False, 'chatterbox')}%"),
        ("두 코퍼스 학습은 넣은 코퍼스의 오경보를 없앤다",
         f"FLEURS 오경보 {f(TF['all']['C']['fa_fleurs'])}%, Chatterbox 미탐지 {f(_nfc('b1_C', 'all')['cells']['chatterbox']['miss']['mean'])}%. 넣지 않은 X2 는 {f(EX['systems']['b1_C']['fa_logo']['human_minds14'])}%, 뺀 Qwen3-TTS 는 EER {f(TF['held_out']['C']['qwen3_tts']['eer_fleurs'])}%"),
        ("거부 점수는 처음 보는 조건의 진짜에 더 크게 반응한다",
         f"maha: 새 코퍼스 진짜 {rng([EX['reject']['maha'][f'reject/{k}'] for k in ['fleurs', 'human_slr97', 'human_minds14']])}% 거부, 뺀 Qwen3-TTS 가짜 {f(qrej['reject/new_fake'])}%"),
        ("같은 녹음에 울림만 입혀도 판정이 뒤집힌다",
         f"무향실 진짜 오경보 {f(cellr(AG, 'b1', 'logo', 'x1_anechoic', 'c0'))} → {f(cellr(AG, 'b1', 'logo', 'x1_anechoic', 'rvb_l'))}%, 학습한 가짜 미탐지 {rng([cellr(AG, 'b1', 'seen', g, 'rvb_l') for g in GENS])}% (강한 울림)")]):
    y = 1.8 + i * 0.93
    box(sl, 0.6, y, 7.0, 0.84)
    text(sl, 0.8, y, 0.6, 0.84, str(i + 1), size=24, bold=True, color=FAKE, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, 1.45, y + 0.07, 6.05, 0.75, [[B(h)], [(b, {"color": MUTED, "size": 11})]], size=14, space=2)
box(sl, 7.95, 1.85, 4.75, 4.35, fill=WHITE, line=RULE)
text(sl, 8.2, 2.0, 4.3, 0.4, "한계", size=16, bold=True, color=MUTED)
text(sl, 8.2, 2.5, 4.3, 3.6, ["eval 을 여러 번 봤다. 사전 가설은 4종 채점뿐", "생성기는 학습 5종 + 평가 전용 2종. 그 밖은 말할 수 없다", "X1 의 가짜는 화자 1명뿐이고 X2 에는 가짜가 없다",
                              "울림과 잡음은 계산으로 만들었다", "kNN-VC 품질, MMS-TTS 와 Supertonic 3 의 지름길", "청취 확인 전의 값이 있다", "실제 범죄 음성은 다루지 않는다"], size=13, space=7)
text(sl, 0.6, 6.45, 12.1, 0.4, "github.com/JunYoungHur/kdf-challenge   코드, 평가셋, 결과, 실험 기록", size=14, color=MUTED)

op = os.environ.get("KDF_SLIDES_OUT") or os.path.join(ROOT, "site", "KDF_final_presentation.pptx")
prs.save(op)
print(len(prs.slides), "slides ->", op)
