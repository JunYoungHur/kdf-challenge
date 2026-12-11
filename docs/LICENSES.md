# LICENSES

외부 자원마다 한 줄. 라이선스는 각 배포 페이지 기준이며 공개 전에 다시 확인한다.

| 자원 | 용도 | 라이선스 | 재배포 |
|---|---|---|---|
| Zeroth-Korean | 진짜 음성 | CC BY 4.0 | 가능, 출처 표시 |
| FLEURS ko_kr | 두 번째 진짜 음성 | CC BY 4.0 | 가능, 출처 표시 |
| kNN-VC | 생성기 (음성 변환) | MIT | 가능 |
| OpenVoice v2 | 생성기 (음성 변환) | MIT | 가능 |
| XTTS-v2 | 생성기 (TTS, 음성 복제) | Coqui CPML, 비상업 | 출력물 비상업 한정, 약관 고지 필요 |
| MMS-TTS kor | 생성기 (TTS) | CC-BY-NC 4.0 | 비상업 한정, 출처 표시 |
| Qwen3-TTS 12Hz 1.7B Base | 생성기 (TTS, 음성 복제) | Apache-2.0, 모델 카드 기준, 공개 전 재확인 | 출처 표시 |
| Supertonic 3 (`supertonic` 1.3.1, Supertone) | 평가 전용 생성기 (TTS, 정해진 목소리 10개) | 코드 MIT, 가중치 OpenRAIL-M. 사용자 승인 2026-12-10 | 출력물에 기계 생성임을 밝혀야 함. 공개 전 약관 재확인 |
| Chatterbox Multilingual (`chatterbox-tts` 0.1.7, Resemble AI) | 평가 전용 생성기 (TTS, 음성 복제) | MIT. 사용자 승인 2026-12-10 | 가능. 출력에 PerTh 워터마크가 들어가며 제거하지 않음 |
| Vocos mel 24k | 렌더링 | MIT | 가능 |
| BigVGAN v2 22k | 렌더링 | MIT | 가능 |
| XLS-R 300M | 탐지기 뼈대 | Apache 2.0 | 가중치 재배포 안 함 |
| AASIST | 기준 모델 | MIT | 가중치 재배포 안 함 |
| Whisper large-v3-turbo | 생성 검증 | MIT | 가중치 재배포 안 함 |
| uroman | MMS 입력 로마자화 | 자체 허가형 라이선스, 확인 필요 | 재배포 안 함 |
| NII AntiDeepfake MMS-300M (`nii-yamagishilab/mms-300m-anti-deepfake`) | 공개 탐지기 참고 행 (Z2a, Z2b) 과 B3 의 고정 특징 | CC BY-NC-SA 4.0, 연구·교육 목적 | 가중치 재배포 안 함. 비상업 한정 |
| Deeply Korean read speech corpus 공개 표본 (OpenSLR 97) | 추가 진짜 음성 X1, 오경보만 측정 | CC BY-NC-ND 4.0 | 불가. 원본도 가공 파일도 로컬에만 둔다. 공개 평가셋에 넣지 않는다 |
| MInDS-14 ko-KR (`PolyAI/minds14`) | 추가 진짜 음성 X2, 오경보만 측정 | CC BY 4.0 | 가능, 출처 표시 |

## 2026-12-09 에 받은 파일 (승인 후)

라이선스는 2026-12-08 에 각 배포 페이지에서 확인했다. 크기와 sha256 은 `results/download_ext.log`.

| 파일 (`kdf-v2/` 기준) | 출처 | 크기 (바이트) | sha256 | 비고 |
|---|---|---|---|---|
| `third_party/nii_mms300m_anti_deepfake/model.safetensors` | Hugging Face `nii-yamagishilab/mms-300m-anti-deepfake`, revision `7928e119e09f616b2ce698892e00ca22dbaa40bf` | 1,269,622,944 | `9bd5d9785bf72f91dfca8508651354946c4b307921cb358505e1b94035102224` | 배포 페이지에 표시된 값과 일치. 같은 폴더의 `config.json`, `MODEL_CARD.md` 는 같은 저장소의 사본. 공식 추론 코드는 fairseq 0.12.2 가 필요해 쓰지 않았고, 구조가 같은 `transformers.Wav2Vec2Model` 에 옮겨 실었다 (비공식 이식, `baseline/nii_antideepfake.py`) |
| `kdf_data/ext_raw/slr97/KoreanReadSpeechCorpus.tar.gz` | https://www.openslr.org/resources/97/ | 281,297,310 | `b4f1811c404f8cf5cbe83c96aa8af8470cccb8e66c6cbd6129df5f0548d7b028` | 배포 측이 공개한 체크섬은 없다. wav 1,697개 (16 kHz 단일 채널 PCM16). 화자 그룹 하나 (sub1001), 방 3종. 설명 페이지 기준 거리 한 가지, iPhone X. 발화별 정보 파일은 들어 있지 않다 |
| `kdf_data/ext_raw/minds14/ko-KR_train-00000-of-00001.parquet` | Hugging Face 데이터셋 `PolyAI/minds14`, revision `40ce77cb32a384e4d50a568e1ec39ac804019d33` | 34,163,604 | `c2c1521e82803365dc31a7e27b8c9c337cf781d81f5e64712b12c1746af9fe4d` | 배포 페이지에 표시된 값과 일치. 592 발화, 전부 8 kHz μ-law |

2026-12-08 의 검토 기록에서 고친 것: OpenSLR 97 공개 표본을 "방 3종, 거리 3종, 휴대폰 2종" 으로 적었으나, 그것은 전체판의 구성이다. 공개 표본은 방 3종, 거리 한 가지, 휴대폰 한 종이다.

## 2026-12-09 잔향 가설 실험 (`docs/EVAL_PLAN_REVERB.md`)

새로 받은 외부 자원은 없다. 잔향과 잡음은 `data/add_reverb.py` 가 계산으로 만든다 (실제 방의 충격 응답이나 잡음 녹음을 쓰지 않음).

OpenSLR 97 (X1) 에 잔향·잡음을 입힌 파일 (`kdf_data/proc/human_slr97/{rvb_s,rvb_l,noise30,noise20}/`, 청취용 사본 `kdf_data/listen_reverb/` 의 X1 파일) 은 X1 의 가공물이다. CC BY-NC-ND 4.0 은 비상업 목적의 가공물을 만드는 것은 허용하고 공유하는 것은 허용하지 않는다. 그래서 이 파일들은 X1 원본과 같이 로컬에만 두고 공개 저장소·평가셋에 넣지 않는다. 수치만 쓴다.
## 2026-12-09 방 울림 재확인 (`docs/EVAL_PLAN_ROOM.md`)

새로 받은 외부 자원은 없다. 방의 충격 응답은 `data/add_room.py` 가 계산으로 만든다 (실제로 잰 충격 응답을 쓰지 않음).

OpenSLR 97 (X1) 에 방 울림을 입힌 파일 (`kdf_data/proc/human_slr97/{room_s,room_m,room_l}/`, 청취용 사본 `kdf_data/listen_room/` 의 X1 파일) 은 X1 의 가공물이다. (19) 의 처리본과 같이 로컬에만 두고 저장소, 공개 평가셋에 넣지 않는다 (수치만 싣는다).
## 2026-12-09 학습 증강 실험 (`docs/EVAL_PLAN_AUG.md`)

새로 받은 외부 자원은 없다. 증강 복사본 (`kdf_data/proc/<system>/{aug_r,aug_n,aug_rn}/`) 은 `data/add_aug.py` 가 Zeroth (CC BY 4.0) train, dev 와 우리 생성물에 계산으로 만든 울림·잡음을 입힌 것이다. X1, X2 는 증강에 쓰지 않았다 (테스트에만 쓰고 수치만 싣는다).
FLEURS (CC BY 4.0) dev 의 진짜와 FLEURS 조건 생성물에도 같은 증강 복사본을 만들었다 (`kdf_data/proc/*_fleurs/{aug_r,aug_n,aug_rn}/`, `docs/EVAL_PLAN_AUG.md` 8절). 새로 받은 자원은 없다.

## 2026-12-11 X1 의 음성으로 만든 가짜 (`docs/EVAL_PLAN_X1FAKE.md`)

새로 받은 외부 자원은 없다. 생성기 다섯 종 (kNN-VC, OpenVoice v2, XTTS-v2, MMS-TTS, Qwen3-TTS) 은 이미 받아 둔 것을 그대로 쓴다 (라이선스는 위 표와 같다).

OpenSLR 97 (X1) 의 녹음을 재료로 만든 가짜 음성 (`kdf_data/gen_x1/`, `kdf_data/proc/<생성기>_x1/`), 복제 참조로 쓴 X1 녹음의 사본 (`kdf_data/x1_ref/`), 청취용 사본 (`kdf_data/listen_x1fake/`) 은 X1 의 가공물이다. CC BY-NC-ND 4.0 은 비상업 목적의 가공물을 만드는 것은 허용하고 공유하는 것은 허용하지 않으므로, 로컬에만 두고 저장소와 공개 평가셋에 넣지 않는다 (수치만 싣는다). 대본 문장이 그대로 들어 있는 `kdf_data/x1_text.csv`, `kdf_data/x1_manifest.csv`, `kdf_data/protocol_x1fake.csv` 도 싣지 않는다. 음성 변환의 목표 목소리는 Zeroth (CC BY 4.0) eval 화자의 녹음이다.
