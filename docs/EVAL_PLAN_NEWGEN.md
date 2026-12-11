# 평가 전용 생성기 2종 추가 (탐색적, 사후)

작성 2026-12-10. 새 생성기의 점수를 하나도 보기 전에 고정한다. 이 문서를 쓰는 시점에 본 것은 시험 생성 20문장의 글자 오류율뿐이다.

## 0. 왜

지금까지의 결론은 생성기 5종에서 나왔고, "처음 보는 생성기" 의 결과는 Qwen3-TTS 한 종에 크게 기댄다. 또 eval 을 여러 번 봤다. 탐지기, 임계값, 거부 점수의 설정을 하나도 바꾸지 않은 채 새 생성기 2종을 평가에만 넣으면, 그 생성기에 대한 값은 "설정을 다 정한 뒤 처음 본 값" 이 된다.

## 1. 생성기

| 이름 | 모델 | 종류 | 라이선스 (코드 / 가중치) | 비고 |
|---|---|---|---|---|
| `chatterbox` | Chatterbox Multilingual (Resemble AI). pip `chatterbox-tts` 0.1.7 이 받는 가중치 (`ResembleAI/chatterbox` 의 `t3_mtl23ls_v2`, `s3gen`, `ve`) | 음성 복제 TTS. 음성 토큰 언어 모델 + S3Gen 디코더 | MIT / MIT | 모든 출력에 들리지 않는 워터마크 (PerTh) 가 들어간다. 배포된 그대로 쓰고 제거하지 않는다 |
| `supertonic3` | Supertonic 3 (Supertone). pip `supertonic` 1.3.1, `Supertone/supertonic-3` | 고정 목소리 TTS (프리셋 10개, 복제 없음). 흐름 정합 잠재 모델 + 오토인코더, ONNX | MIT / BigScience OpenRAIL-M | 문장마다 프리셋 하나 (발화 id 의 해시로 고름). 라이선스가 기계 생성물임을 밝히도록 요구한다 |

사용자가 2026-12-10 에 두 모델의 내려받기와 사용을 승인했다. 둘 다 한국어를 공식 지원한다고 모델 카드와 코드에 적혀 있다.

## 2. 자료

- 문장: 평가셋의 진짜와 같은 문장. Zeroth eval 표본 (진짜 c0 가 있는 것) 과 FLEURS eval 발화
- 복제 참조 (`chatterbox` 만): Zeroth 는 그 화자의 프롬프트 발화 (Qwen3-TTS 와 같음, 15초까지), FLEURS 는 다른 문장의 발화 하나 (기존 5종과 같은 짝)
- 가공: 기존 가짜와 같다 (`common.crop_start`, `common.standardize`). 진짜와 가짜가 같은 처리를 거친다. 파일은 `kdf_data/gen_new/`, 가공본과 목록은 `proc/`, `protocol_newgen.csv` (기존 `protocol*.csv` 는 건드리지 않는다)
- 학습, 임계값, 거부 점수의 기준 어디에도 쓰지 않는다

검증 (채점 전): 글자 오류율 (같은 문장의 사람 녹음과 비교), 칸마다 지름길 점검 (`evaluation/check_shortcut.py`), 청취 샘플 경로 5개씩. 청취 확인 전의 수치는 잠정으로 적는다.

워터마크: `chatterbox` 의 가짜에만 들어가는 처리다. 생성기가 실제로 내는 출력이므로 그대로 두고, 지름길 점검과 B0 (파일 통계만 쓰는 기준 행) 로 그 영향이 파일 통계에 보이는지 본다. 탐지기가 워터마크 자체에 반응하는지는 이 실험으로 가를 수 없다 (한계로 적는다).

## 3. 채점 (`scripts/run_newgen.py`)

시스템과 임계값은 순위표와 같다. **다섯 생성기를 모두 학습한 모델** (fold `all`) 을 쓴다. 임계값은 R1 (dev), 판정 그대로인 행은 모델의 기준값. seed 3개 평균.

| 행 | 가능 여부 |
|---|---|
| B0, Z1a, Z1b, B1, B1-C, Z2a, Z2b, B3 | 채점한다 |
| B2, B2-C (미세 조정) | **미실행**. 학습된 가중치를 저장하지 않아 새 파일을 채점하려면 다시 학습해야 한다 |

생성기 × 조건 (Zeroth 안, FLEURS 안) 마다: 미탐지율 (고정 임계값), 그 코퍼스 진짜의 오경보율 (이미 있는 값), 둘의 평균 (조건 안 균형 오류율), EER, minDCF. 미탐지율에는 부트스트랩 95% 구간 (Zeroth 화자, FLEURS 문장, 2,000회).

거부 점수 (B1 특징, 기존 설정: 축소 0.1, 이웃 10, 분위수 0.95, 다섯 생성기를 모두 학습한 모델): 새 생성기의 가짜가 거부된 비율, 같은 모델에서 FLEURS, X1, X2 진짜가 거부된 비율, AUROC (새 코퍼스의 진짜 대 새 생성기의 가짜).

비교를 위해 같은 표에 "다섯 생성기를 하나씩 뺐을 때" 의 기존 값 (LOG (16)) 을 나란히 둔다. 새로 계산하지 않는다.

## 4. 예측 (점수를 보기 전)

- NG1 B1 은 Zeroth 안에서 새 생성기 둘 중 적어도 하나를 50% 이상 놓친다
- NG2 B1 의 미탐지율은 새 생성기 둘 다 FLEURS 안에서가 Zeroth 안에서보다 낮다 (FLEURS 에서는 임계값이 밀려 거의 전부 가짜로 부르기 때문)
- NG3 B1-C (두 코퍼스 학습) 는 FLEURS 안에서 새 생성기 둘 중 적어도 하나를 50% 이상 놓친다
- NG4 Z2a (NII 공개 탐지기, 판정 그대로) 의 Zeroth 안 미탐지율은 새 생성기 둘 다 B1 보다 낮다
- NG5 Z1a, Z1b (AASIST) 의 조건 안 균형 오류율은 새 생성기 둘, 두 조건 모두에서 40 이상이다
- NG6 maha (B1 특징) 가 새 생성기의 Zeroth 안 가짜를 거부한 비율은 둘 다 X1 진짜, X2 진짜가 거부된 비율보다 낮다
- NG7 AUROC (X1 진짜 대 새 생성기의 Zeroth 안 가짜), (X2 진짜 대 같은 가짜) 는 maha 에서 새 생성기 둘 다 50 미만이다

읽는 법 (미리 정함): NG1 이 맞으면 "Qwen3-TTS 에서 본 실패가 한 생성기의 일이 아니다" 로 적는다. 틀리면 "새 생성기 둘은 다섯 종 학습으로 잡힌다. 처음 보는 생성기의 실패는 생성기에 따라 다르다" 로 적는다. NG6, NG7 이 맞으면 거부 점수의 결론이 새 생성기에서도 같다고 적고, 틀리면 틀린 생성기를 그대로 보고한다.

## 5. 실행

```
envs/supertonic/Scripts/python.exe data/make_gen_new.py --system supertonic3 --cond zeroth   (--limit 20 먼저)
envs/chatterbox/Scripts/python.exe data/make_gen_new.py --system chatterbox --cond zeroth --throttle 1.5
(fleurs 도 같게)
python evaluation/check_intelligibility.py --data_dir kdf_data --split eval --systems supertonic3 chatterbox --gen_new --out results/intelligibility_newgen_eval.json
python evaluation/check_intelligibility.py --data_dir kdf_data --split test --fleurs --systems supertonic3 chatterbox --gen_new --out results/intelligibility_newgen_fleurs_eval.json
python data/add_newgen.py --data_dir kdf_data                      # 가공, protocol_newgen.csv, 청취 샘플 경로
python evaluation/check_shortcut.py ...                            # 칸마다, results/shortcut_newgen_*.json
python models/features.py --data_dir kdf_data --protocol protocol_newgen.csv --suffix _newgen --splits eval --throttle 1.5
python baseline/nii_antideepfake.py --data_dir kdf_data --parts newgen_eval --out results/scores_nii_newgen.csv --throttle 1.5
python baseline/aasist_zero_shot.py --data_dir kdf_data --protocols protocol_newgen.csv --splits eval --out results/scores_aasist_newgen.csv --throttle 1.5
python scripts/run_newgen.py --data_dir kdf_data --smoke
python scripts/run_newgen.py --data_dir kdf_data                   # eval, 한 번
```

## 변경 이력

- 2026-12-10 최초 작성 (새 생성기의 점수를 보기 전)

## 7. 추가 (2026-12-11): Chatterbox 워터마크 점검

변경 이력: (25) 의 결과를 본 뒤에 추가한 점검이다. 아래 점수는 하나도 보기 전에 고정한다.

**질문.** Chatterbox 의 가짜가 잘 잡히는 것이 출력에 들어가는 워터마크 (귀에 들리지 않게 넣는 표식) 때문인가. 워터마크를 빼고 생성하지는 않는다 (배포본 그대로 쓴다는 원칙). 대신 같은 워터마크를 **진짜 음성**에 넣어 오경보가 오르는지 본다.

**자료** (`data/add_wm_check.py`, Chatterbox 환경의 `perth.PerthImplicitWatermarker`). Zeroth eval 진짜 c0 와 FLEURS eval 진짜 c0 의 가공본을 24 kHz 로 올린 뒤 (Chatterbox 가 워터마크를 넣는 표본화율)
- `*_rt`: 그대로 16 kHz 로 되돌림 (대조. 리샘플링 왕복만 거침)
- `*_wm`: 워터마크를 넣고 16 kHz 로 되돌림

둘 다 같은 `common.standardize` 를 거친다. 목록은 `kdf_data/protocol_wm.csv`. 파형 차이 수치 (wm 대 rt 의 신호 대 차이 비율) 와 청취 경로를 출력한다. 로컬에만 둔다.

**채점** (`scripts/run_wm_check.py`). 5종을 모두 학습한 탐지기, (25) 와 같은 임계값. 진짜 원본, `rt`, `wm` 의 오경보 (%). 시스템: B1, B1-C, B3, Z2a, Z2b, Z1a, Z1b, B0.

**예측.**
- WM1: B1 의 오경보는 Zeroth 에서 wm 이 rt 보다 5점 넘게 높지 않다
- WM2: Z2a 의 오경보는 Zeroth, FLEURS 모두에서 wm 이 rt 보다 5점 넘게 높지 않다
- WM3: B1-C 의 오경보는 Zeroth, FLEURS 모두에서 wm 이 rt 보다 5점 넘게 높지 않다

**읽는 법.** 셋이 맞으면 "워터마크만으로는 가짜로 판정되지 않는다" 까지만 말한다. 워터마크와 합성 흔적이 함께 있을 때의 효과는 이 점검으로 알 수 없다.

## 8. 추가 (2026-12-11): B2, B2-C 를 다시 학습해 미실행 칸 채우기

변경 이력: (25) 까지 B2, B2-C 는 가중치를 저장하지 않아 새 파일을 채점하지 못했다. 사용자 승인 (2026-12-11) 후 다시 학습한다. 아래 점수는 하나도 보기 전에 고정한다.

**학습.** `scripts/run_finetune.py` 의 설정 그대로 (학습률 1e-5, 3 epoch, 배치 16, 증강 없음). 5종을 모두 학습하는 조건만, seed 2026~2028, 조건 A (B2) 와 C (B2-C). 가중치는 `kdf_data/ckpt/` 에 저장하고 점수는 `results/ft2`, `results/ft2_C` 에 쓴다. 순위표의 B2, B2-C 행은 11월의 점수 그대로 두고 바꾸지 않는다. 다시 학습한 모델이 11월 모델과 얼마나 같은지는 기존 칸의 균형 오류 차이로 보고한다 (점검이지 예측이 아니다).

**채점** (`scripts/run_b2_extra.py`). 임계값은 다시 학습한 모델 자신의 dev 점수에서 규칙 R1 로 정한다.
- 새 생성기 2종 네 칸의 미탐지, 진짜 오경보
- X1, X2 진짜의 오경보
- 울림, 잡음 (`protocol_reverb.csv`): X1 무향실 진짜의 오경보 변화, Zeroth 가짜의 미탐지 변화
- 계산한 방 (`protocol_room.csv`) 의 점수는 저장만 하고 이번에는 분석하지 않는다 (미실행)

**예측.**
- NB1: B2 는 새 생성기 둘 다 Zeroth 안에서 5% 미만으로 놓친다
- NB2: B2-C 는 새 생성기 둘 다 FLEURS 안에서 10% 미만으로 놓치고, 그 임계값에서 FLEURS 진짜 오경보는 5% 미만이다
- NB3: B2 는 X1 진짜와 X2 진짜를 각각 20% 넘게 가짜로 판정한다 (B1 은 25.0%, 42.6%)
- NB4: B2-C 는 X1 진짜 오경보가 5% 미만이고 X2 진짜 오경보는 10% 를 넘는다 (B1-C 는 0.4%, 18.9%)
- NB5: 짧은 울림 (`rvb_s`) 을 입히면 B2 의 X1 무향실 진짜 오경보가 20점 넘게 내려간다 (B1 과 같은 방향)

**읽는 법.** NB1, NB2 가 맞으면 (25) 의 "새 2종은 잡힌다" 가 가장 강한 기준 모델에서도 같다. NB3~NB5 가 맞으면 추가 코퍼스와 울림의 결과가 B1 만의 것이 아니다. 틀린 예측은 그대로 적는다.

## 9. 추가 (2026-12-11): 새 생성기 2종을 학습 조합별 모델로 채점

변경 이력: (25) 는 5종을 모두 학습한 모델만 채점했다 (3절). (16) 에서 B1 은 Qwen3-TTS 를 학습에 넣었을 때만 처음 보는 생성기를 잘 잡았고, 그때만 FLEURS 진짜를 가짜로 불렀다. 그렇다면 (25) 에서 새 2종이 잡힌 것도 Qwen3-TTS 를 학습에 넣은 덕분인지 확인한다. 독립 검토 (2026-12-11) 의 제안이다. 탐색적이고 사후이며 eval 을 한 번 더 본다. 아래 점수는 하나도 보기 전에 고정한다.

**모델.** 특징을 저장해 둔 고정 특징 모델만 쓴다. B1 (XLS-R, 조건 A), B1-C (조건 C), B3 (NII MMS-300M 특징, 조건 A).
- 돌려 빼기 6개 조건 (5종 전부, 하나씩 뺀 5개): 세 모델 모두
- 학습 조합 31개 전부 (`scripts/run_subsets.py` 의 주 설정과 같은 뽑기): B1 만
- seed 2026~2028. 임계값은 조합마다 dev 에서 규칙 R1. 새 생성기에는 아무것도 맞추지 않는다
- B2 는 하나씩 뺀 조건의 가중치가 없어 넣지 않는다 (미실행)

**채점** (`scripts/run_newgen_folds.py`). 조합마다 새 생성기 네 칸 (2종 × Zeroth 안, FLEURS 안) 의 미탐지율, 같은 임계값에서 같은 코퍼스 진짜의 오경보율, EER. 미탐지율의 구간은 Zeroth 화자, FLEURS 문장 단위 부트스트랩 2,000회.

**예측.** 이미 본 값 ((16) 의 학습 조합 분석, (25) 의 5종 학습 모델) 에서 나온 예상이다.
- NQ1: B1 을 Qwen3-TTS 없이 나머지 넷으로 학습하면 Chatterbox 를 Zeroth 안에서 50% 넘게 놓친다
- NQ2: 같은 모델이 Supertonic 3 을 Zeroth 안에서 20% 넘게 놓친다
- NQ3: B1 의 하나씩 뺀 조건 중 Qwen3-TTS 가 학습에 든 넷에서는 새 생성기 둘 다 Zeroth 안에서 10% 미만으로 놓친다
- NQ4: B1 의 학습 조합 31개에서, Qwen3-TTS 가 없는 15개 조합의 평균 미탐지율 (Zeroth 안) 이 Qwen3-TTS 가 든 16개 조합의 평균보다 새 생성기 각각에서 30%p 이상 높다
- NQ5: B1-C 도 Qwen3-TTS 를 뺀 조건에서 Chatterbox 를 Zeroth 안에서 50% 넘게 놓친다
- B3 에는 예측을 두지 않는다 (기술만)

**읽는 법.** NQ1, NQ4 가 맞으면 새 생성기가 잡힌 것은 Qwen3-TTS 를 학습에 넣은 덕분이고, "처음 보는 생성기를 잡는 것" 과 "다른 코퍼스의 진짜를 통과시키는 것" 중 하나를 얻으면 다른 하나를 잃는다는 (16) 의 관찰이 학습에 한 번도 쓰지 않은 생성기에서도 성립한다. 틀리면 그 관찰은 Qwen3-TTS 하나에 대한 것으로 좁혀 적는다. 새 생성기의 음성은 아직 청취 확인 전이라 결과는 잠정이다.

**실행.**

```
python scripts/run_newgen_folds.py --data_dir kdf_data --smoke     # dev 행, 아는 생성기를 대역으로, 코드 확인 (결과 아님)
python scripts/run_newgen_folds.py --data_dir kdf_data             # eval, 한 번
```


**채점 후 기록 (2026-12-11).** 위의 예측과 읽는 법은 고치지 않았다. 판정은 5개 중 4개 맞음 (NQ2 틀림: 15.2%). 읽는 법대로면 NQ1, NQ4 가 맞아 "성립" 이지만, 조합별 값에서 Supertonic 3 은 Qwen3-TTS 없이도 MMS-TTS 와 XTTS-v2 를 함께 학습한 4개 조합에서 4.8~15.2% 만 놓쳤다. 그래서 결론은 읽는 법보다 좁혀 Chatterbox 에 한정해 적는다 (`docs/LOG.md` (28)).
