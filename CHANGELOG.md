# BatiAI Changelog

본 fork 가 `antirez/llama.cpp-deepseek-v4-flash` 대비 추가/변경한 내용.

## v0.1.0 — 2026-05-03 (initial BatiAI release)

### Added
- `BATIAI_README.md` — BatiAI 브랜딩 README + 사용 가이드 (한글)
- `ATTRIBUTION.md` — 상세 크레딧 (ggml-org + antirez + BatiAI 3-layer)
- `BATIAI_CHANGELOG.md` — 본 파일

### Patched
- `convert_hf_to_gguf.py` — transformers 5.5+ 호환 fallback
  - `PreTrainedConfig.max_position_embeddings` AttributeError 우회
  - 패치 위치: 파일 상단 import 직후, class attribute 보강
  - 영향: DeepSeek V4-Flash safetensors → Q8_0 GGUF 변환 성공

### Known Issues (future work)
- `llama-imatrix` — V4-Flash 모델 컨텍스트 로딩 시 segfault (CUDA / CPU 모두)
- `llama-quantize` — V4-Flash 의 `tid2eid` (i32 expert routing tensor) 처리 못 함
  → Q-quants (Q3_K_M / Q4_K_M / Q5_K_M / Q6_K) 변환 실패
  → 현재 Q8_0 만 안전하게 가능

위 두 이슈는 ggml-org master 가 V4-Flash 를 완전 머지하면 자연 해소됩니다.
그 시점에 본 fork 의 V4 지원은 archive 됩니다.

## Upstream sync

- 2026-05-02: forked from `antirez/llama.cpp-deepseek-v4-flash @ 2f2d440` ("Speed up DeepSeek V4 prompt replay")
