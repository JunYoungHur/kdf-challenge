# 선행 연구와 우리 위치

작성 2026-11-30. 아래 사실은 arXiv 초록 페이지, 공식 저장소, 모델 카드에서 확인했다. 확인은 요약 도구를 거쳤으므로 숫자를 그대로 인용하기 전에 원문에서 한 번 더 본다. "미확인" 표시는 원문에서 확인하지 못한 항목이다.

## 1. 처음 보는 생성기 (unseen attack)

| 연구 | 내용 | 우리와의 관계 |
|---|---|---|
| ASVspoof 2019 (Todisco et al., arXiv 1904.05441) | LA 학습/개발은 알려진 생성 시스템 6개, 평가는 13개 중 11개가 처음 보는 것 | 못 본 생성기를 평가에 넣는 틀의 출발점 |
| ASVspoof 5 (Wang et al., 2024, arXiv 2408.08739) | 공격이 train A01~A08, dev A09~A16, eval A17~A32 로 서로 겹치지 않음. 지표는 minDCF(주), actDCF, Cllr, EER. 기준 AASIST 는 EER 29.12% | 생성기 분리와, EER 외의 고정 임계값 지표를 쓰는 근거 |
| WaveFake (Frank & Schönherr, NeurIPS 2021 D&B, arXiv 2111.02813) | 보코더 하나를 빼고 학습하는 실험 포함 | 우리 "하나씩 빼기" 와 같은 방식. 대상이 보코더라는 점이 다름 |
| CodecFake (Wu et al., Interspeech 2024, arXiv 2406.07237) | ASVspoof 로 학습한 AASIST 가 코덱 기반 합성에서 EER 9.93~33.33%. 코덱 자료로 학습하면 0.40~8.33% | 우리의 Qwen3-TTS (코덱 언어모델 계열) 결과와 같은 방향 |
| Codecfake (Xie et al., 2024, arXiv 2405.04880) | 19LA 로 학습한 W2V2-AASIST 가 코덱 조건에서 평균 EER 41.583%, 코덱 자료 학습 시 0.177% | 위와 같음 |

## 2. 보코더 재합성을 가짜로 쓰는 것

| 연구 | 내용 |
|---|---|
| Wang & Yamagishi (ICASSP 2023, arXiv 2210.10570) | 진짜 음성을 보코더로 재합성해 **학습용** 가짜로 쓰는 방법 제안 |
| Sun et al. (CVPRW 2023, arXiv 2304.13085) | LibriSeVoc: 보코더 6종 재합성 데이터 |

보코더 재합성은 선행 연구에서 학습 자료를 확보하는 방법으로 쓰인다. 이 프로젝트의 v2 는 보코더 통과를 "라벨을 바꾸지 않는 처리" 로 두고, 가짜는 TTS 와 음성 변환 시스템의 출력으로 정의한다.

## 3. 다른 코퍼스의 진짜 음성 (코퍼스 혼동)

| 연구 | 내용 | 우리와의 관계 |
|---|---|---|
| ASVspoof 2021 DF (Liu et al., TASLP 2023, arXiv 2210.02437) | 최상위 시스템의 EER 이 진짜 음성 출처에 따라 0.33% (ASVspoof 2019) 대 23.39% (VCC 2018), 16.98% (VCC 2020). 저자들은 진짜 음성 점수의 이동으로 설명 | 우리 FLEURS 오경보와 같은 현상의 가장 강한 수치 근거 |
| In-the-Wild (Müller et al., Interspeech 2022, arXiv 2203.16263) | ASVspoof 로 학습한 모델이 실제 수집 음성에서 EER 1.229% → 37.154% (RawGAT-ST) | 벤치마크 안 성능이 밖으로 옮겨지지 않는다는 근거 |
| Bona fide cross testing (Kwok et al., Interspeech 2025, arXiv 2509.09204) | 진짜 음성 종류 9가지별로 EER 을 따로 보고 | 진짜 음성 쪽을 바꿔 가며 재는 우리 설계와 같은 방향 |
| Harder or Different? (Müller et al., Interspeech 2024, arXiv 2406.03512) | 일반화 격차는 "더 어려워서" 가 아니라 "달라서" 라는 분석 (검색 요약 기준, 원문 미확인) | 해석의 근거 후보 |
| SAFE Challenge (Trapeznikov et al., IH&MMSec 2025, arXiv 2510.03387) | 원본, 후처리, 세탁 세 과제. 최고 균형 정확도 0.87 / 0.80 / 0.66 | 후처리가 탐지를 무너뜨린다는 최근 근거 |
| Deepfake-Eval-2024 (Chandra et al., arXiv 2503.02857) | 공개 음성 탐지기의 AUC 가 실제 유통 자료에서 약 48% 하락 | 위와 같음 |

## 4. 지름길

Müller et al., "Speech is Silver, Silence is Golden" (ASVspoof 2021 Workshop, arXiv 2106.12914): 앞 무음 길이만으로 EER 15.1%. 무음을 자르면 EER 3.6% → 15.5%. 우리가 칸마다 비음향 통계의 단독 EER 을 재는 이유다.

## 5. 탐지기

- AASIST (Jung et al., arXiv 2110.01200, ICASSP 2022 제출)
- XLS-R + AASIST + RawBoost (Tak et al., arXiv 2202.12233, Odyssey 2022 제출): ASVspoof 2021 LA EER 0.82%, DF 2.85% (최고 seed)
- XLS-R (Babu et al., arXiv 2111.09296)

우리 기준 모델은 XLS-R 고정 특징 + 로지스틱 회귀, XLS-R 전체 미세 조정 두 가지다. AASIST 헤드와 RawBoost 증강은 쓰지 않았다.

## 6. 다국어, 한국어

- MLAAD (Müller et al., IJCNN 2024, arXiv 2401.09512): v11 기준 TTS 205종, 54개 언어. 한국어 30.2시간 포함. 한국어 진짜 음성은 없고 평가는 교차 데이터셋 방식이다. 어떤 모델이 한국어를 만들었는지는 미확인.
- SpeechFake (ACL 2025), LRLspoof (Interspeech 2026) 가 한국어를 다국어의 일부로 포함한다 (6-1절).
- 한국어 합성 음성 탐지 전용 공개 벤치마크나 챌린지는 **찾지 못했다**. 검색에서 나오지 않았다는 뜻이며, 없다는 증명은 아니다. KoDF 는 영상이다.
  - 2026-12-11 수정: 국내 경진대회 두 건을 확인했다 (6-3절). 하나는 영어 음성이고 하나는 평가 자료가 비공개다. **공개된** 한국어 전용 평가셋은 여전히 찾지 못했다. 페이지와 슬라이드의 문장도 그렇게 좁혔다.
- 중간 제출 페이지에 적었던 RADAR 2026, WildSpoof 는 이번에 다시 확인하지 않았다. 기말 페이지에서는 인용하지 않는다.

## 6-1. 최근 채택 논문 (2024~2026) 가운데 가까운 것

2026-11-30 에 1차 출처 (ISCA archive, ACL anthology, arXiv 의 채택 표시, Crossref) 에서 확인했다. 저자 이름의 첫 글자는 인용 전에 원문에서 다시 확인한다.

| 논문 | 학회 | 보고한 것 | 우리와의 관계 |
|---|---|---|---|
| Pascu et al., "Towards generalisable and calibrated audio deepfake detection with self-supervised representations" | Interspeech 2024 | 고정 SSL 특징 + 로지스틱 회귀. 8개 데이터셋 평균 EER 30.9% (RawNet2) → 8.8% | B1 과 같은 방식 |
| Müller et al., "Harder or Different?" (arXiv 2406.03512) | Interspeech 2024 | In-the-Wild 에서 격차 30.3%p = 어려움 0.1 + 다름 30.2 | 탐지기를 강하게 해도 결론이 같았던 것과 맞음 |
| Xie et al., "Does Current Deepfake Audio Detection Model Effectively Detect ALM-based Deepfake Audio?" (arXiv 2408.10853) | ISCSLP 2024 | 코덱 자료로 학습한 탐지기는 음성 언어모델 합성 대부분에서 EER 0%, 보코더 자료로 학습한 탐지기는 실패 | Qwen3-TTS 를 놓치는 것은 학습 범위의 문제 |
| Li et al., "Cross-Domain Audio Deepfake Detection: Dataset and Analysis" | EMNLP 2024 | zero-shot TTS 5종, 300시간 이상. 대상 도메인 자료 1분으로 적응 가능. 신경 코덱 압축이 탐지를 크게 해침 | 처음 보는 생성기, 코덱 |
| Huang et al., "SpeechFake" (arXiv 2507.21463) | ACL 2025 | 46개 언어, 도구 40종. 음성 변환으로 학습한 AASIST 가 음성 변환 2.18%, 보코더 자료 35.31%. 영어+중국어로만 학습한 W2V+AASIST 가 처음 보는 한국어에서 EER 0.03% | 생성기 종류의 이동. 한국어 포함 |
| Combei et al., "Unmasking real-world audio deepfakes: A data-centric approach" | Interspeech 2025 | XLS-R 2B + 로지스틱 회귀에 자료 선별을 더해 In-the-Wild EER 55% 상대 감소 | 모델보다 학습 자료 구성 |
| Stan et al., "TADA" | Interspeech 2025 | 고정 SSL + kNN 으로 처음 보는 생성기 탐지 F1 0.84 | 처음 보는 생성기를 "모른다" 고 하는 문제 |
| Jung et al., "SpoofCeleb" | IEEE OJSP 2025 | 실제 수집 음성 (VoxCeleb1) 기반 250만 발화, TTS 23종 | 깨끗하지 않은 진짜 음성 |
| Sahidullah et al., "Shortcut Learning in Binary Classifier Black Boxes" | IEEE JSTSP (채택) | 데이터셋 편향을 개입 실험과 혼합효과 모형으로 분석 | 지름길 점검 |
| Chen et al., "CodecFake+" (arXiv 2501.08238) | IEEE/ACM TASLP 2026 (채택) | 코덱 31종 재합성 학습 자료, 코덱 기반 생성 모델 17종 평가 | 코덱 계열 |
| Borodin et al., "LRLspoof" (arXiv 2603.02364) | Interspeech 2026 (채택) | 66개 언어, TTS 24종, 공개 탐지기 11종. 한국어 가짜 거부율이 ssl_aasist 2.08%, nes2net 1.84%, res2tcn 0.00% | 한국어, 임계값을 옮겨 쓰는 평가 |

채택이 확인되지 않은 preprint 중 가까운 것 (인용 시 preprint 로 표시):

- Huang, Mao, Qian, "A Data-Centric Approach to Generalizable Speech Deepfake Detection" (arXiv 2512.18210): 예산을 고정하면 한 출처 100% 보다 8개 출처 12.5% 씩이 낫다. 우리 "파일 수 고정, 생성기 종류 늘리기" 와 가장 가깝다.
- Dao et al. (arXiv 2603.18657): 여러 코퍼스로 학습해도 코퍼스 고유 편향 때문에 일관되게 좋아지지 않는다. 우리 두 코퍼스 학습과 가장 가깝다.
- Garg et al., "ShiftySpeech" (arXiv 2502.05674): 보코더 하나로 학습한 것이 여섯 개로 학습한 것보다 나은 경우 (평균 EER 9.14% 대 13.57~14.79%). 우리 결과와 방향이 다르다.

**확인한 범위에서 채택 논문에 없는 것.** 최악 기준의 하나씩 빼기 미탐지율을 주 지표로 보고한 것, 학습 파일 수를 고정한 생성기 수 실험 (preprint 에만 있음), 두 번째 코퍼스의 진짜와 가짜를 함께 둔 한국어 통제 실험. 다만 SpeechFake 와 LRLspoof 가 한국어를 다국어의 일부로 다루므로 "한국어는 다뤄진 적이 없다" 고 말하면 안 된다.

2026-12-08 수정: 이 목록에 있던 "Qwen3-TTS 평가" 를 뺐다. RVCBench (NeurIPS 2026, 6-2절) 가 Qwen3-TTS 출력을 공개 탐지기 9종으로 평가했다. 한국어 Qwen3-TTS 출력에 대한 탐지 평가는 찾지 못했다.

## 6-2. NeurIPS 에 실린 관련 연구 (2026-12-08 확인)

조사 에이전트의 검색 결과를 받아 원문 페이지에서 대조했다. 연 곳은 neurips.cc 의 2026 포스터 페이지, 2025·2026 논문 목록, 2026 Evaluations & Datasets (이전의 Datasets and Benchmarks) 목록, NeurIPS proceedings 목록 (2021 D&B, 2023, 2024), arXiv 초록과 본문 HTML 이다. 대조한 항목에서 조사 보고와 다른 것은 없었다. 숫자는 arXiv 본문 기준이라 학회 최종본과 다를 수 있다. 2026 년 논문은 proceedings 가 아직 없어 포스터 목록과 arXiv 의 채택 표시가 근거다. OpenReview 는 열리지 않았다.

### 합성 음성 탐지를 직접 다룬 논문

| 논문 | 실린 곳 | 보고한 것 | 우리와의 관계 | 직접 확인한 범위 |
|---|---|---|---|---|
| Frank & Schönherr, "WaveFake" | NeurIPS 2021 Datasets and Benchmarks (round 2) | 1절 참조 | 하나씩 빼고 학습하는 방식의 선례 | proceedings 페이지의 제목, 저자, 트랙 |
| Zhu, Koppisetti, Tran, Bharaj, "SLIM: Style-Linguistics Mismatch Model for Generalized Audio Deepfake Detection" (arXiv 2407.18517) | NeurIPS 2024 본 학회 | 1단계는 진짜 음성만으로 학습하고, 2단계 분류기만 ASVspoof 2019 LA 로 학습. In-the-Wild EER 은 앞단을 고정한 SLIM 12.9%, 앞단을 고정한 비교 모델 SSL-Fusion 24.2%, 미세 조정한 W2V-AASIST 17.5%, 미세 조정한 SLIM 12.5% | 처음 보는 생성기와 처음 보는 녹음 조건이 한 시험셋 (In-the-Wild, MLAAD-EN) 에 섞여 있다. 지표는 EER 과 F1 이고, 고정 임계값의 진짜 음성 오경보율은 본문에서 찾지 못했다 | proceedings 의 제목, 저자, 트랙. arXiv 본문의 결과 표 |
| Cui, Zhu, Meng, Zhang, "Adaptive Compression and Targeted Perturbation: A Unified Framework for Generalized Audio Deepfake Detection" (arXiv 2610.16049) | NeurIPS 2026 포스터 | Whisper 기반. ADD 2022, FakeOrReal, In-the-Wild 평균 EER 1.51%. 중국어와 영어 (SpeechFake BD) 로만 학습한 Whisper-base 를 처음 보는 5개 언어에 적용했을 때 한국어 EER 4.02% (제안 모듈을 빼면 4.50%), 언어당 10,000 발화 | NeurIPS 에서 찾은 유일한 한국어 수치. 한국어 자료는 SpeechFake MD (진짜는 CommonVoice) 로 우리 코퍼스, 생성기와 다르다. EER 만 보고한다 | 포스터 페이지의 제목, 저자, 초록. arXiv 의 "Accepted by NeurIPS 2026" 표시와 부록 A 의 표 |
| Tran, Wang, Liu, "Progressive Layer-wise Supervision: Deep-to-Shallow Supervision Annealing for Efficient and Robust Speech Deepfake Detection" | NeurIPS 2026 포스터 | XLS-R 의 층마다 손실을 걸고 가중을 깊은 층에서 얕은 층으로 옮긴다. 7번째 층에서 끊어도 평균 EER 9.25% 이하 (매개변수 315M 에서 101M). 12개 벤치마크 | B1, B2 와 같은 XLS-R. 어느 층을 쓰는지가 일반화에 영향을 준다는 근거다. B1 은 모든 층의 평균을, B2 는 마지막 층을 쓰며 층을 비교하지 않았다 (미실행) | 포스터 페이지의 제목, 저자, 초록. 본문은 보지 못함 |
| Jung, Kim, Kim, "Clustering-Free End-to-End Spoof Diarization with Encoder-Decoder Attractors" | NeurIPS 2026 포스터 | 한 발화 안의 위조 구간을 나누는 과제. PartialSpoof 에서 위조 구간 오류율 (JER) 16.01 ± 0.95% | 과제가 다르다. 참고만 | 포스터 페이지의 제목, 저자, 초록 |
| Jin, Liao, Yu, Pandya, Li, "RVCBench: Benchmarking Robustness of Voice Cloning Across Modern Audio Generation Models" (arXiv 2602.00443 v3) | NeurIPS 2026 Evaluations & Datasets 포스터 | 음성 복제 모델 18종, 14,370 발화. 공개 탐지기 9종을 재학습 없이 적용한 EER 의 중앙값 [사분위]: OZSpeech 0.67 [0.00, 1.00], OpenVoice 3.33 [0.67, 4.33], XTTS-v2 5.00 [1.33, 8.33], Qwen3-TTS 41.33 [28.67, 46.00]. 18종 중 Qwen3-TTS 가 가장 높다 | 우리 생성기 5종 중 3종이 겹친다 (OpenVoice 는 판을 확인하지 못함). Qwen3-TTS 가 가장 안 잡힌다는 점이 우리 결과와 같은 방향이다. 탐지 세트는 VCTK 와 Robocall 기반이고 본문에 한국어 평가 자료는 없다. 압축 조건은 음질과 화자 유사도 평가에 쓰인다 | E&D 목록과 포스터 페이지의 제목, 저자, 초록. arXiv 의 "Accepted at NeurIPS 2026" 표시와 v3 본문 표 1 |

- RVCBench 의 화자 수는 포스터 초록에 225, arXiv v3 초록에 204 로 다르게 적혀 있어 싣지 않았다.
- 2025 논문 목록에서 제목에 Deepfake, Spoof 가 든 논문은 영상, 이미지, 텍스트 쪽이었다 (직접 확인). 2022, 2023 년에 합성 음성 탐지를 직접 다룬 논문이 없다는 것은 조사 보고 기준이며 없다는 증명은 아니다.
- 워크숍 논문 (MLADDC, NeurIPS 2024 Audio Imagination 워크숍 등) 은 원문을 확인하지 않았으므로 인용하지 않는다.

### 인접 분야에서 평가 설계에 참고할 논문

"참고할 점" 은 조사 보고 기준이고 (Pereira et al. 행만 초록 기준), 마지막 열에 적은 것만 직접 봤다. 인용 전에 원문을 읽는다.

| 논문 | 실린 곳 | 참고할 점 | 직접 확인한 범위 |
|---|---|---|---|
| Yan et al., "DF40: Toward Next-Generation Deepfake Detection" | NeurIPS 2024 Datasets and Benchmarks | 위조 방법의 이동과 자료 도메인의 이동을 나눈 평가 규칙, 둘을 겹친 규칙. 우리 2 × 2 표와 같은 구조 | proceedings 목록의 제목, 저자, 트랙 |
| Pereira, Ransom, Mitchell, "When Are Predictions Enough? An Evaluation Protocol for Frozen Expert Composition" | NeurIPS 2026 Evaluations & Datasets 포스터 | DF40 의 고정 탐지기 21종을 생성기 하나씩 빼기로 평가한다. 고정 특징 위의 로지스틱 회귀, fold 단위 부트스트랩 구간. 얼굴 위조 쪽이지만 채점 방식이 B1 과 같다 | E&D 목록의 제목, 저자, 초록 (조사 보고에 없던 항목) |
| "Is Artificial Intelligence Generated Image Detection a Solved Problem?" (AIGIBench) | NeurIPS 2025 | 진짜와 가짜의 정확도를 따로 보고. 미탐지와 오경보를 따로 적는 근거 | 2025 논문 목록의 제목 |
| "BIAS-ID: A Framework for Analyzing Transformation Biases in AI-Generated Image Detectors" | NeurIPS 2026 | 라벨을 바꾸지 않는 변환이 점수를 얼마나 옮기는지를 진짜와 가짜에서 따로 측정. 우리 처리별 오경보 표와 같은 질문 | 2026 논문 목록의 제목 |
| "Dual Data Alignment Makes AI-Generated Image Detector Easier Generalizable" | NeurIPS 2025 | 진짜를 생성기의 복원 단계에 통과시켜 가짜와 맞춘 학습 자료. 우리 `m_<생성기>` 처리와 비교할 대상 | 2025 논문 목록의 제목 |
| "Human Texts Are Outliers: Detecting LLM-generated Texts via Out-of-distribution Detection" | NeurIPS 2025 | 탐지를 분포 밖 (OOD) 판별로 본 사례. 우리 거부 점수 분석과 같은 틀 | 2025 논문 목록의 제목 |
| Zhu et al., "GenImage"; Yan et al., "DeepfakeBench" | NeurIPS 2023 Datasets and Benchmarks | 생성기를 바꿔 가며 재는 평가, 통일된 벤치마크 | proceedings 목록의 제목, 저자, 트랙 |
| Liu et al., "AudioMarkBench: Benchmarking Robustness of Audio Watermarking" | NeurIPS 2024 Datasets and Benchmarks | 음성 워터마크의 후처리 강건성. 탐지와 다른 접근 | proceedings 목록의 제목, 저자, 트랙 |
| "CoreaSpeech: Korean Speech Corpus via JAMO-based Coreset Selection for Efficient and Robust Korean Speech Generation" | NeurIPS 2025 | 한국어 음성 코퍼스. 세 번째 진짜 코퍼스 후보가 될 수 있으나 라이선스와 공개 여부를 확인하지 않았다 | 2025 논문 목록의 제목 |

### 우리 설계에 주는 점

1. 위 음성 탐지 논문들의 주 지표는 EER 이다. dev 에서 고정한 임계값으로 진짜 음성 오경보를 따로 보고한 것은 확인한 범위에서 없다. 우리 순위표는 미탐지와 오경보를 코퍼스 안에서 따로 재서 합친다 (`docs/EVAL_PLAN_BOARD.md`).
2. 생성기의 이동과 자료의 이동을 나눈 뒤 겹쳐 보는 구조 (우리 2 × 2 표) 는 DF40 에 선례가 있다고 보고받았다. 인용하려면 원문 확인이 필요하다.
3. 공개 탐지기를 재학습 없이 적용한 기준 행을 RVCBench 는 9종 쓴다. 우리는 AASIST 1종이고 찍기 수준이다. 강한 공개 탐지기를 1종 더하는 것이 남은 보강이다 (미실행).
4. Qwen3-TTS 가 공개 탐지기에 가장 안 잡힌다는 RVCBench 의 결과는, Qwen3-TTS 를 빼고 학습하면 Zeroth 조건에서 B1 이 99.7%, B2 가 85.4% 를 놓치는 우리 결과 (`results/board_eval.txt`) 와 방향이 같다. 조건이 다르므로 (탐지기를 재학습하지 않은 설정, 영어 자료) 수치를 나란히 비교하지 않는다.
5. XLS-R 의 어느 층을 쓰는지가 일반화에 영향을 준다는 보고가 있다 (Tran et al.). 우리는 층을 비교하지 않았다 (미실행).

### 연 페이지

- https://neurips.cc/virtual/2026/poster/151194 , /150091 , /150333 , /139667
- https://neurips.cc/virtual/2026/loc/sydney/events/evaluations-datasets-2026
- https://neurips.cc/virtual/2026/papers.html , https://neurips.cc/virtual/2025/papers.html
- https://proceedings.neurips.cc/paper_files/paper/2023 , https://proceedings.neurips.cc/paper_files/paper/2024
- https://proceedings.neurips.cc/paper_files/paper/2024/hash/7d6930fd71740eae21224a5ffb70cb8c-Abstract-Conference.html (SLIM)
- https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/c74d97b01eae257e44aa9d5bade97baf-Abstract-round2.html (WaveFake)
- https://arxiv.org/abs/2602.00443 , https://arxiv.org/html/2602.00443v3 (RVCBench)
- https://arxiv.org/abs/2610.16049 , https://arxiv.org/html/2610.16049 (Adaptive Compression and Targeted Perturbation)
- https://arxiv.org/html/2407.18517 (SLIM)

## 6-3. 비슷한 성격의 챌린지가 같은 문제를 다루는 방식 (2026-12-11 확인)

확인 방법. 데이콘 두 대회는 대회 페이지 (개요, 평가, 데이터 탭) 를 브라우저로 직접 읽었다. ASVspoof 2019, ASVspoof 5, ADD 2023 은 arXiv 본문을 요약 도구로 읽었고, 본문이 잘려 요약으로만 확인한 항목은 "(요약)" 으로 표시했다. 인용 전에 원문에서 다시 본다.

- **ASVspoof 2019 LA** (arXiv 1911.01601, 1904.05441). 학습·개발은 6종 (TTS 4, 음성 변환 2), 평가는 13종 (TTS 7, 음성 변환 6) 이고 그 가운데 11종이 처음 보는 것이다. 공격의 세부는 평가 기간에 참가자에게 숨겼다. 주최 측 기준 모델은 CQCC-GMM, LFCC-GMM (요약) 이고 새 탐지 방법은 내지 않았다. 63개 팀. 공격별 결과와 가장 어려운 공격을 따로 보고한다 (요약)
- **ASVspoof 5** (arXiv 2408.08739, 2601.03944). 공격이 학습 8종, 개발 8종, 평가 16종으로 서로 겹치지 않는다. 주최 측 기준 모델은 공개된 RawNet2 (minDCF 0.8266, EER 36.04%) 와 AASIST (0.7106, 29.12%) 다. 참가자 최고는 closed 조건 EER 8.61%, open 조건 2.59%. 채점은 CodaLab 에서 진행 단계 (하루 4회까지, 일부 자료) 와 평가 단계 (제출 1회, 전체 자료) 로 나눴다. 53개 팀 (다른 논문에는 54). 평가 자료는 진짜 138,688 + 가짜 542,086 발화. 정리 논문은 다른 공격 기법으로의 일반화가 여전히 부족하다고 적는다 (요약)
- **ADD 2023** (arXiv 2305.13774). 생성 트랙과 탐지 트랙이 맞물린다. 탐지 트랙 평가 자료의 일부는 생성 트랙 참가자의 제출물이다. 평가를 두 차례로 나눠 가중 평균한다 (WEER = 0.4·EER_R1 + 0.6·EER_R2). 알고리즘 인식 트랙은 평가에만 "모르는 알고리즘" 분류 (10,469 발화) 를 둔다. 기준 모델은 GMM, LCNN (LFCC 또는 wav2vec2 특징)
- **SW중심대학 디지털 경진대회 AI 부문** (데이콘 236253, 2024-07, 940명). 영어 음성 5초. 학습 자료는 방음 환경의 진짜와 가짜 (파일당 목소리 1개), 평가 자료는 여러 환경에서 진짜 또는 가짜 목소리가 최대 2개 섞여 있다. 평가 환경의 라벨 없는 자료를 준다. 지표 표시는 AUC, Brier Score, ECE. 자료의 공개 범위는 확인하지 않았다
- **딥보이스 범죄 대응을 위한 AI 탐지 모델 경진대회** (데이콘 236749, 2026-08-26 ~ 09-30, 1,145명. 주최 행정안전부·한국지능정보사회진흥원, 주관 국립과학수사연구원). 학습 자료를 주지 않는다. 참가자가 직접 구성하고 2차 평가에서 "학습데이터 구성 보고서" 를 낸다. 평가 자료 1,200개 (4초~1분, 16 kHz, 여러 형식, 일부는 전화 채널) 는 공개하지 않고, 제출한 코드를 인터넷이 끊긴 서버에서 돌려 채점한다. 점수는 EER 과 ROC-AUC 의 가중합이고 순위표는 평가 자료 전체로 계산한다 (Public = Private). 품질 개선, 잡음 제거, 음량 조정처럼 음성 성분을 새로 생성하지 않는 후처리만 거친 실제 음성은 REAL 로 둔다. 음성의 언어는 안내에 적혀 있지 않다

우리 설계와 견주면.

1. **주최 측의 새 탐지 방법.** 위 다섯 가운데 주최 측이 새 방법을 낸 곳은 확인한 범위에서 없다. 이미 공개된 모델을 기준으로 주고, 성능 향상은 참가자가 보인다 (ASVspoof 5: 기준 EER 29~36%, 참가자 최고 2.59~8.61%). 우리는 참가자가 없어서 참고 행 (B1-C, B2-C, B3, Z2) 이 그 역할을 한다
2. **합성기가 아주 많다는 문제.** 어느 챌린지도 모든 합성기를 다루지 않는다. 유한한 목록을 학습용과 평가용으로 나누고 평가용을 숨기거나 (ASVspoof), 학습 자료를 아예 주지 않는다 (2026 데이콘). 잴 수 있는 것은 "이 목록의 처음 보는 생성기에서 얼마나 떨어지는가" 이고, 일반화된다는 주장은 하지 않는다. 우리의 하나씩 빼기 5종과 평가 전용 2종도 같은 방식이며 규모가 작다
3. **eval 을 여러 번 보는 문제.** ASVspoof 5 는 평가 단계 제출을 1회로 막고, 2026 데이콘 대회는 평가 자료를 공개하지 않는다. 우리 평가셋은 정답과 함께 공개되어 있어 막을 수단이 없다. 우리 참고 행도 eval 을 여러 번 본 뒤의 값이다
4. **우리가 따로 한 것.** 생성기의 이동과 녹음 조건의 이동을 칸으로 나눠 따로 재고, dev 에서 고정한 임계값의 오경보와 미탐지를 따로 보고한다. 두 데이콘 대회는 여러 변화를 섞은 평가 자료를 한 점수 (EER, AUC 계열) 로 잰다. 2026 데이콘 대회의 "새로 생성하지 않는 후처리는 REAL" 규칙은 우리의 "라벨을 바꾸지 않는 처리" 와 같은 방향이다

연 페이지: https://dacon.io/competitions/official/236253/overview/description , https://dacon.io/competitions/official/236749/overview/description , /overview/evaluation , /data , https://arxiv.org/html/2601.03944v1 , https://arxiv.org/html/2408.08739v1 , https://arxiv.org/html/1911.01601v4 , https://arxiv.org/abs/1904.05441 , https://arxiv.org/html/2305.13774

## 7. 우리 위치

새로운 방법은 없다. 기존 챌린지가 영어에서 보고한 두 문제(처음 보는 생성기, 다른 코퍼스의 진짜 음성)를 한국어 공개 자료로 작게 재현하고, 두 문제를 **한 격자 안에서 분리해** 잰 것이다.

- 생성기 5종을 하나씩 빼서 평균과 최악을 함께 본다.
- 두 번째 코퍼스(FLEURS)에 진짜와 가짜를 모두 만들어, 오경보와 미탐지를 같은 코퍼스 안에서 본다.
- 탐지기를 바꿔도(고정 특징, 미세 조정) 결론이 유지되는지 본다.

## 8. 사용 자원

| 자원 | 출처 | 라이선스 |
|---|---|---|
| kNN-VC | Baas et al., Interspeech 2023, arXiv 2305.18975 | MIT |
| OpenVoice v2 | Qin et al., arXiv 2312.01479 | MIT |
| XTTS-v2 | Casanova et al., Interspeech 2024, arXiv 2406.04904 | Coqui Public Model License (비상업) |
| MMS-TTS | Pratap et al., arXiv 2305.13516 | CC BY-NC 4.0 |
| Qwen3-TTS | Qwen Team, 기술 보고서 2026, arXiv 2601.15621 | Apache 2.0 |
| Zeroth-Korean | openslr.org/40 | CC BY 4.0 |
| FLEURS | Conneau et al., arXiv 2205.12446 | CC BY 4.0 |
