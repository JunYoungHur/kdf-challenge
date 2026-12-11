# KDF: Korean Deepfake-voice Detection Challenge

Speech Recognition Challenge 2026 (아주대학교 음성인식), Team 17, 허준영 (202126881)

한국어 생성 음성 탐지기가 **처음 보는 생성기**와 **처음 보는 녹음 조건의 진짜 음성**에서 어떻게 실패하는지 측정. "모른다" 고 알려 주는 거부 점수가 그 둘을 구분하는지 확인.

- Challenge 페이지: `site/Team_JunYoungHur_202126881.html` (수업 저장소에 제출한 것과 같은 파일)
- 실험 기록: `docs/LOG.md`
- 채점 전에 고정한 계획: `docs/EVAL_PLAN*.md` (가설, 설정, 예측. 틀린 예측 포함)
- 선행 연구: `docs/PRIOR_WORK.md`. 라이선스: `docs/LICENSES.md`

## 구조

```
common.py                      오디오 I/O, 고정 길이 자르기, 정규화, 통계 (진짜와 가짜가 같은 함수를 거친다)
data/make_split.py             Zeroth 화자 분할 (train / dev / eval)
data/make_gen*.py              생성기 5종 (coqui 환경: kNN-VC, OpenVoice v2, XTTS-v2, MMS-TTS / qwen 환경: Qwen3-TTS)
data/make_gen_fleurs.py, make_gen_qwen_fleurs.py   FLEURS 조건의 가짜
data/make_gen_new.py, add_newgen.py                평가에만 쓰는 생성기 2종 (Supertonic 3, Chatterbox Multilingual)
data/render.py                 라벨을 바꾸지 않는 처리: mulaw, alaw, vocos, bigvgan
data/build_protocol.py, add_real_corpus.py, add_fleurs_fakes.py   격자 조립
data/add_ext_real.py           추가 진짜 코퍼스 X1 (OpenSLR 97), X2 (MInDS-14)
data/add_reverb.py, add_room.py, add_aug.py        울림과 잡음 (평가용 렌더링, 학습용 복사본)
data/add_wm_check.py           워터마크 점검용 진짜 음성 복사본
data/x1_text.py, x1_select.py, make_gen_x1.py, add_x1_fakes.py, verify_x1_fakes.py   X1 의 녹음으로 만든 가짜 (문장 맞추기, 표본, 생성, 격자, 검증)
data/export_eval.py            공개 평가셋 내보내기 (kdf_eval_v2/)
models/features.py             XLS-R 300M 고정 특징
models/ood_scores.py           거부 점수: Mahalanobis, kNN
baseline/aasist_zero_shot.py   Z1: AASIST 공개 가중치
baseline/nii_antideepfake.py   Z2: NII AntiDeepfake 공개 가중치, B3 의 특징
scripts/run_logo.py            B1 학습과 채점: 생성기 하나씩 빼기
scripts/run_finetune.py        B2 XLS-R 미세 조정 (--arm A|B|C)
scripts/run_two_corpus.py      두 코퍼스 학습 채점
scripts/run_board.py           Leaderboard (순위 값, 구간), run_board_aux.py 보조 지표와 다중 비교 보정
scripts/run_reject.py          거부 점수, run_reject_sens.py 설정 민감도, run_reject_devsel.py dev 로 설정 고르기
scripts/run_ext.py             추가 진짜 코퍼스의 오경보
scripts/run_reverb.py, run_aug.py                  울림과 잡음 조건, 학습 때 섞기
scripts/run_newgen.py, run_newgen_folds.py, run_b2_extra.py, run_wm_check.py   새 생성기 2종 (5종 학습 모델, 학습 조합별), B2 의 추가 채점, 워터마크 점검
scripts/run_x1fake.py, score_ckpt.py              X1 의 가짜를 X1 안에서 채점, 저장한 B2 모델로 새 파일 채점
scripts/collect_summary.py     results/summary.json (보고서에 쓰는 모든 수치)
scripts/build_page.py, build_slides.py             Challenge 페이지와 발표 자료 생성
evaluation/score_submission.py   공개 평가셋과 제출 점수만으로 순위 값 계산
scripts/export_baseline_scores.py   B1, B1-C 의 점수와 임계값을 제출 형식으로 내보내기 (results/b1, results/b1_C)
evaluation/metrics.py          EER, 화자 단위 부트스트랩
evaluation/check_shortcut.py   칸별 비음향 통계 단독 EER
evaluation/check_intelligibility.py   음성 인식 글자 오류율
results/                       모든 수치의 원본 (json, txt, 점수 csv)
kdf_eval_v2/                   공개 평가셋 (FLAC 4,326개, protocol_eval.csv, NOTICE.md)
```

## 평가셋

`kdf_eval_v2/protocol_eval.csv` 의 열: `utt_id, path, corpus (zeroth|fleurs), label (human|generated), system, speaker, source_utt`.

- Zeroth 조건: 진짜 344 + 생성기 5종 각 344
- FLEURS 조건: 진짜 382 + 생성기 5종 370~381

XTTS-v2, MMS-TTS 출력은 비상업 용도 한정 (`kdf_eval_v2/NOTICE.md`). train, dev 음성은 용량 때문에 미포함, `data/` 의 스크립트로 재생성.

공개 평가셋에 넣지 않은 것: 추가 진짜 코퍼스 X1 (OpenSLR 97, CC BY-NC-ND 4.0, 재배포 불가) 과 그 울림·잡음 렌더링은 수치만 공개. 평가 전용 생성기 2종과 울림·잡음 렌더링은 `data/` 의 스크립트로 재생성.

## 제출 형식과 채점

제출물: `utt_id,score` 두 열의 csv (score 가 클수록 가짜). 학습 조건 6개 (5종 전부, 하나씩 뺀 5개) × seed 3개마다 점수 파일 하나. eval 채점 전에 dev 에서 정한 임계값을 함께 제출.

```
<제출 폴더>/scores_without_qwen3_tts_s2026.csv     utt_id,score
<제출 폴더>/thresholds.csv                          fold,seed,threshold
python evaluation/score_submission.py --scores_dir <제출 폴더>
```

`evaluation/score_submission.py` 는 공개 평가셋의 `kdf_eval_v2/protocol_eval.csv` 와 제출한 점수만 읽음. 학습 자료, 특징, dev 음성 불필요. 기준 모델의 점수와 임계값이 같은 형식으로 `results/b1`, `results/b1_C`, `results/ft` (B2), `results/ft_C` (B2-C) 에 있음. `python evaluation/score_submission.py --scores_dir results/b1` 은 아래 표의 B1 행 (26.9, 26.2~27.7) 을 그대로 재현. 학습 없이 쓰는 모델 하나는 `--scores 점수.csv --threshold 값` 으로 채점.

임계값은 참가자가 결정. 기준 모델은 dev 의 진짜와 학습한 생성기의 가짜가 같은 비율로 틀리는 지점 (R1) 을 사용. dev 음성은 저장소에 없으므로 `data/` 의 스크립트로 재생성 필요. `scripts/run_board.py` 는 dev 점수에서 임계값까지 직접 정해 순위표 전체를 계산하나, `kdf_data/` 를 모두 다시 만든 뒤에만 실행 가능.

순위 값: 생성기를 하나씩 뺀 다섯 번의 평균. 뺀 생성기의 가짜와 **같은 코퍼스의 진짜**를 놓고 잰 (미탐지 + 오경보) / 2 를 Zeroth 안과 FLEURS 안에서 평균. 임계값은 dev 에서 정해 고정. 50 이면 무작위 수준, 낮을수록 좋음.

## 재현

Windows 11, Python 3.11, `uv`, RTX 5090 에서 실행. 생성기는 의존성이 서로 맞지 않아 환경 분리 (`envs/coqui`, `envs/qwen`, `envs/supertonic`, `envs/chatterbox`).

```
python data/make_split.py --data_dir kdf_data
envs/coqui/Scripts/python.exe data/make_gen.py --data_dir kdf_data --systems knnvc openvoice_v2 xtts_v2 --splits train dev eval
envs/coqui/Scripts/python.exe data/make_gen_mms.py --data_dir kdf_data --splits train dev eval
envs/qwen/Scripts/python.exe data/make_gen_qwen.py --data_dir kdf_data --splits train dev eval
python data/render.py --data_dir kdf_data --splits train dev eval
python data/build_protocol.py --data_dir kdf_data --splits train dev eval
python models/features.py --data_dir kdf_data --splits train dev eval
python scripts/run_logo.py --data_dir kdf_data --split eval
python scripts/run_finetune.py --data_dir kdf_data
python scripts/run_two_corpus.py --data_dir kdf_data
python scripts/run_board.py --data_dir kdf_data
python scripts/run_reject.py --data_dir kdf_data
python scripts/collect_summary.py --data_dir kdf_data
python scripts/build_page.py
```

추가 실험 (추가 코퍼스, 울림과 잡음, 새 생성기) 의 명령은 각 `docs/EVAL_PLAN_*.md` 의 실행 절 참고. XTTS-v2 는 Coqui Public Model License 동의 필요 (`COQUI_TOS_AGREED=1`). 새 스크립트는 `--limit` 또는 `--smoke` 로 소규모 실행 가능.

## 결과 요약 (eval, seed 3개 평균)

수치의 원본: `results/summary.json`.

| System | 순위 값 | 95% 구간 | 최악 (뺀 생성기) |
|---|---|---|---|
| B1 XLS-R 고정 특징 + 로지스틱 회귀 | 26.9 | 26.2~27.7 | 49.5 (Qwen3-TTS) |
| B2 XLS-R 미세 조정 | 29.6 | 29.3~29.9 | 46.8 (Qwen3-TTS) |
| Z1b AASIST 공개 가중치, 임계값만 dev | 49.4 | 47.6~51.0 | 57.1 (OpenVoice v2) |
| B0 파일 통계만 + 로지스틱 회귀 | 49.9 | 48.1~51.5 | 51.9 (MMS-TTS) |
| Z1a AASIST 공개 가중치, 판정 그대로 | 50.2 | 48.7~51.7 | 54.6 (XTTS-v2) |
| 참고 · B2-C 두 코퍼스 학습 | 11.3 | 10.8~11.7 | 43.3 (Qwen3-TTS) |
| 참고 · B1-C 두 코퍼스 학습 | 12.4 | 12.1~12.6 | 49.9 (Qwen3-TTS) |
| 참고 · Z2a NII AntiDeepfake, 판정 그대로 | 15.5 | 15.1~15.9 | 49.1 (Qwen3-TTS) |
| 참고 · Z2b NII AntiDeepfake, 임계값만 dev | 16.1 | 14.7~17.4 | 34.8 (Qwen3-TTS) |
| 참고 · B3 NII 특징 + 로지스틱 회귀 | 21.4 | 20.5~22.5 | 48.2 (Qwen3-TTS) |

참고 행은 FLEURS 를 학습에 쓴 시스템이라 순위에서 제외.

1. 생성기를 늘려 학습하면 평균 미탐지는 내려가지만 최악 (Qwen3-TTS) 은 남음.
2. 한 코퍼스로만 학습하면 다른 코퍼스의 진짜를 가짜로 판정 (FLEURS 진짜 오경보 B1 78.8%, B2 97.6%). B1 에서는 Qwen3-TTS 를 학습에 넣었을 때만 발생. 빼면 오경보는 1.7% 로 내려가지만 Qwen3-TTS 를 99.7% 놓침.
3. 두 코퍼스로 학습하면 학습에 넣은 코퍼스의 오경보는 사라짐 (B1-C, FLEURS 0.3%). 넣지 않은 코퍼스는 X1 0.5%, 전화 음성 X2 17.4%. 처음 보는 생성기 문제는 미해결.
4. 거부 점수 (Mahalanobis) 는 처음 보는 코퍼스의 진짜를 97.7~100.0% 거부, 학습에서 뺀 Qwen3-TTS 의 가짜는 9.5% 만 거부. 둘을 구분하지 못함.
5. 평가에만 쓴 새 생성기 2종은 5종을 모두 학습한 B1 이 거의 다 탐지 (미탐지 Supertonic 3 0.0%, Chatterbox 1.2%). Chatterbox 는 Qwen3-TTS 를 학습에 넣은 조합에서만 탐지.
6. 세 번째 코퍼스 X1 의 녹음으로 만든 가짜에서도 두 코퍼스 학습의 이득 확인 (평균 균형 오류 B1 16.8% → B1-C 2.6%, B2 20.8% → B2-C 6.2%). Qwen3-TTS 는 학습에서 빼면 X1 에서도 99.2% 통과.

전체 결과와 표: Challenge 페이지.

## 한계

- eval 을 여러 번 봄. 사전 가설은 H1~H5 뿐, 이후 실험은 모두 탐색적. 실험마다 채점 전에 예측을 적고 틀린 것도 그대로 실음.
- 생성기: 학습 5종, 평가 전용 2종.
- 추가 코퍼스의 가짜는 X1 에만 있고 화자 1명, 문장 40개. X2 에는 가짜 없음.
- 울림과 잡음은 계산으로 생성.
- 생성 음성은 표본만 청취 확인.

자세한 내용: 페이지의 한계 절, `docs/LOG.md`.
