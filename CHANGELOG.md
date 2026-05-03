# bati.cpp Changelog

본 라이브러리가 upstream 대비 추가/변경한 내용. semver 따름.

## v0.1.0 — 2026-05-03 (initial release)

### Added
- `README.md` — BatiAI 브랜딩 + 사용 가이드 (한글 primary)
- `ATTRIBUTION.md` — 3-layer 크레딧 (ggml-org → antirez → BatiAI)
- `CHANGELOG.md` — 본 파일
- `UPSTREAM_README.md` — 원본 llama.cpp README 보존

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

위 두 이슈는 ggml-org master 가 V4-Flash 를 완전 머지하면 자연 해소되며, 그 시점에 본 라이브러리의 V4 지원은 readonly archive 로 전환됩니다.

## Upstream sync log

- **2026-05-02**: forked from [`antirez/llama.cpp-deepseek-v4-flash @ 2f2d440`](https://github.com/antirez/llama.cpp-deepseek-v4-flash/commit/2f2d440) ("Speed up DeepSeek V4 prompt replay")
- (upstream antirez 자체가 ggml-org/llama.cpp 의 fork — V4 architecture 코드 포함)
