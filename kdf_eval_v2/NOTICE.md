# KDF v2 evaluation set: sources and licences

Research and education use only. Non-commercial.

| Part | Source | Licence |
|---|---|---|
| Real speech, Zeroth condition | Zeroth-Korean (Atlas Guide / goodatlas) | CC BY 4.0 |
| Real speech, FLEURS condition | FLEURS ko_kr test (Google) | CC BY 4.0 |
| knnvc | kNN-VC | MIT (model) |
| openvoice_v2 | OpenVoice v2 (MyShell) | MIT (model) |
| xtts_v2 | XTTS-v2 (Coqui) | Coqui Public Model License: outputs for non-commercial use only |
| mms_tts_kor | MMS-TTS kor (Meta) | CC BY-NC 4.0 |
| qwen3_tts | Qwen3-TTS 12Hz 1.7B Base (Alibaba) | Apache-2.0 (model card) |

Generated files imitate the voices of the corpus speakers. They exist to evaluate detectors of
generated speech and must not be used to impersonate anyone or to train speech generators.
Every file went through the same processing: 4.0375 s crop, DC removal, RMS -23 dB, 20 ms fades,
dither, 16 kHz PCM16 (stored here as FLAC).
