# 두 코퍼스 학습 실험 계획

작성 2026-11-28. FLEURS eval 조건의 가짜를 한 번도 채점하지 않은 상태에서 쓴다.

## 0. 이 실험의 지위

**탐색적이다.** Zeroth eval 은 이미 두 번 채점했고 (4종, 5종), FLEURS eval 의 진짜 음성 오경보도 이미 봤다. 새로 보는 것은 FLEURS eval 조건의 가짜뿐이다. 따라서 아래 예측은 `docs/EVAL_PLAN.md` 의 H1~H5 와 같은 무게의 사전 가설이 아니며, dev 에서 본 경향이 eval 에서도 나오는지 확인하는 용도다. 설정은 채점 전에 여기 고정하고 채점은 한 번만 한다.

## 1. 질문

진짜 음성과 가짜 음성을 두 코퍼스로 학습하면, (a) 다른 코퍼스 진짜의 오경보와 (b) 다른 코퍼스 조건 가짜의 미탐지가 함께 내려가는가.

## 2. 데이터

- Zeroth: 기존 5종 격자 그대로. train 1,346, dev 174, eval 344 발화. c0 칸만 사용.
- FLEURS: dev 226 발화, test 382 발화. train 분할은 받지 않았다.
  - FLEURS dev 를 문장 단위로 반씩 나눈다 (seed 마다 다시 나눔). 절반 T 는 학습, 절반 V 는 임계값.
  - FLEURS test 는 측정 전용 (우리 eval).
- FLEURS 조건 가짜: 5종. 같은 문장, 참조는 다른 문장의 발화 하나. `data/make_gen_fleurs.py`, `data/make_gen_qwen_fleurs.py`.
- FLEURS 에는 화자 정보가 없어 dev 와 test 사이의 화자 겹침을 배제하지 못한다. 문장은 겹치지 않는다.

## 3. 학습 조건 (팔)

| 팔 | 학습의 진짜 | 학습의 가짜 |
|---|---|---|
| A | Zeroth | Zeroth 조건 |
| B | Zeroth + FLEURS T | Zeroth 조건 |
| C | Zeroth + FLEURS T | Zeroth 조건 + FLEURS T 조건 |

- 접힘: 5종 전부, 그리고 생성기를 하나씩 뺀 5개. 뺀 생성기는 두 조건 모두에서 학습에 넣지 않는다.
- 탐지기: 기존과 같음. XLS-R 300M 고정 특징, 표준화, L2 로지스틱 회귀 C=1.0.
- seed 2026, 2027, 2028. Zeroth 학습 화자 80% 추출과 FLEURS dev 분할을 함께 바꾼다.

## 4. 임계값

R1 하나만 쓴다. dev 의 진짜와 학습 생성기 가짜 사이의 EER 지점.

- 팔 A: Zeroth dev 만으로 정한다 (기존과 동일).
- 팔 B: 진짜는 Zeroth dev + FLEURS V, 가짜는 Zeroth dev.
- 팔 C: 진짜는 Zeroth dev + FLEURS V, 가짜는 Zeroth dev + FLEURS V 조건.

임계값 자료가 학습 자료의 조건과 같도록 맞춘 것이다.

## 5. 지표 (eval)

- 진짜 오경보: Zeroth eval, FLEURS eval
- 생성기별 미탐지: Zeroth 조건, FLEURS 조건
- 코퍼스 안 EER (임계값과 무관): 생성기별, 조건별
- 요약: 학습 생성기의 FLEURS 조건 미탐지 평균과 최악, 뺀 생성기의 미탐지

## 6. 예측 (dev 경향의 재확인)

- G1. 팔 A, 5종 학습: FLEURS eval 진짜 오경보 50% 이상.
- G2. 팔 B, 5종 학습: FLEURS 진짜 오경보 5% 이하, 그러나 FLEURS 조건 미탐지의 5종 평균 10% 이상.
- G3. 팔 C, 5종 학습: FLEURS 조건 미탐지의 5종 평균이 팔 B 보다 낮고, FLEURS 진짜 오경보는 5% 이하로 유지. dev 에서 확인하지 않은 예측이다.
- G4. Qwen3-TTS 를 뺀 접힘: 모든 팔에서 Qwen3-TTS 미탐지가 두 조건 모두 80% 이상.

## 7. 주장하지 않는 것

- 세 번째 코퍼스로의 일반화. 팔 C 는 FLEURS 를 보고 FLEURS 를 푸는 것이다.
- kNN-VC 의 FLEURS 조건 결과. dev 글자 오류율 23.4% 로 품질이 낮다.
- MMS-TTS 의 결과. 단순 통계만으로 갈리는 지름길이 있다.
- 학습용 FLEURS 는 113 문장 안팎으로 작다. 크기를 늘렸을 때의 효과는 모른다.

## 8. 미세 조정 탐지기로 반복 (2026-11-29 추가, 점수를 보기 전에 작성)

같은 팔, 접힘, seed, FLEURS dev 분할, 임계값 규칙을 미세 조정 탐지기 (`docs/EVAL_PLAN_FT.md` 의 설정, 학습률 1e-5) 로 반복한다. 팔 A 는 이미 학습한 모델의 점수를 쓴다 (FLEURS 오경보만 봤고 FLEURS 조건 가짜의 성적은 보지 않았다). 팔 B, C 는 36회 새로 학습한다. `scripts/run_finetune.py --arm B|C`, 채점은 `scripts/run_two_corpus.py --scores_dir results/ft` 한 번.

예측:

- G1f. 팔 A, 5종 학습: FLEURS 진짜 오경보 50% 이상 (이미 97.6 으로 본 값이라 확인용).
- G2f. 팔 B, 5종 학습: FLEURS 진짜 오경보 5% 이하, FLEURS 조건 미탐지 5종 평균 10% 이상.
- G3f. 팔 C, 5종 학습: FLEURS 조건 미탐지 평균이 팔 B 보다 낮고, FLEURS 진짜 오경보 5% 이하.
- G4f. Qwen3-TTS 를 뺀 접힘: 모든 팔에서 Qwen3-TTS 미탐지가 두 조건 모두 50% 이상.

## 변경 이력

- 2026-11-28 최초 작성
- 2026-11-29 eval 1회 채점. 설정 변경 없음. 결과와 판정은 `docs/LOG.md` (13)
- 2026-11-29 8절 추가 (미세 조정 탐지기로 반복). 1~7절은 변경 없음
- 2026-11-29 8절 eval 1회 채점. 설정 변경 없음. 결과와 판정은 `docs/LOG.md` (15)
