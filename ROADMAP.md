# Roadmap — bati.cpp

본 라이브러리의 단/중/장기 계획. CHANGELOG 는 *지난 일*, ROADMAP 은 *앞으로 할 일*.

---

## v0.2.0 — GLM-5.1 + V4-Flash IQ-quants (계획 중)

### 1. GLM-5.1 architecture 추가

**대상**: [`zai-org/GLM-5.1`](https://huggingface.co/zai-org/GLM-5.1) (744B-A40B MoE, MIT)

**왜**:
- SWE-Bench Pro 1위 오픈소스 (frontier-class)
- ggml-org/llama.cpp master 미지원 (4주 경과)
- unsloth 가 자체 fork 로 양자화 했지만 unsloth-fork 의존성

**작업**:
1. unsloth GLM-5.1 GGUF 의 fork 코드 위치 파악 ([unsloth/GLM-5.1-GGUF](https://huggingface.co/unsloth/GLM-5.1-GGUF))
2. unsloth fork 의 GLM-5 architecture 패치 분석 → 우리 bati.cpp 에 포팅
3. `convert_hf_to_gguf.py` 에 `Glm5MoeForCausalLM` 등록
4. `src/llama-arch.cpp` 에 LLM_ARCH_GLM5 enum + tensor mapping
5. inference path (model loader, attention, FFN routing)
6. 빌드·테스트 → BF16 / Q8_0 / IQ3 / IQ4 변환 가능 확인
7. `batiai/batiai-models` 파이프라인에 GLM-5.1 등록 → 양자화 + HF 배포
8. `batiai/GLM-5.1-GGUF` HF 레포 발행 (IQ3, IQ4 권장)
9. **macOS / Linux 모두 빌드 + 추론 검증**

**디스크 추정**:
- 원본 다운로드: ~750GB (FP8 mixed)
- BF16 (또는 Q8_0 직접): ~750GB
- 양자화 quants: 220GB (Q2 dynamic) ~ 380GB (IQ4)
- 피크 디스크 사용량: ~1.5TB → data1+data2 분산 저장 필요

**ETA**: 1-2주 (V4-Flash 마무리 후 즉시 시작)

### 2. DeepSeek V4-Flash IQ3 / IQ4 / Q5 추가

v0.1.0 은 Q8_0 only. fork 의 imatrix segfault + i32 routing tensor 이슈가 블로커.

**해결 방향**:
- [ ] fork 의 `llama-imatrix` segfault 분석 (gdb backtrace 따라 model loader 디버그)
- [ ] V4 의 `tid2eid` (i32) 텐서를 K-quants 가 skip 하도록 패치
- [ ] 또는 ggml-org master 가 V4 머지하면 mainline 의 imatrix 사용

ETA: GLM 작업과 병행 (DeepSeek V4 master 머지 도착 시 mainline 으로 자연 전환)

---

## v0.3.0 — 추가 frontier 모델

후보 (출시 + master 미지원 + MIT/Apache 라이센스 + 양자화 가치):

| 모델 | 사이즈 | 라이센스 | 우선순위 | 비고 |
|---|---|---|---|---|
| Laguna XS.2 (Poolside) | 33B-A3B | Apache 2.0 | 🟢 높음 | SWA + 작은 사이즈 + 양호한 라이센스 |
| MiMo-V2.5 (Xiaomi, omni-modal) | 310B-A15B | MIT | 🟡 중간 | 멀티모달 (vision+audio+text) → 큰 작업 |
| DeepSeek V4-Pro | 1.6T-A49B | MIT | 🟡 중간 | Mac 사용성 낮음 (Q2 도 400GB) |
| Bailing V2.5 (Ant Ling-2.6-flash) | TBD | TBD | 🔴 낮음 | 정보 부족 |

각 후보는 별도 v0.x 로 점진 추가.

---

## v1.0.0 — BatiAI 양자화 표준 통합 (장기)

`bati.cpp` 가 BatiAI 의 inference 표준이 되는 시점:

- [ ] `batiai/sign` 도구 통합 (현재 `batiai-models` 에 분리되어 있음)
- [ ] BatiAI imatrix calibration profile (한국어 + 도구 호출 특화 데이터셋)
- [ ] Apple Silicon Metal kernel 자체 최적화 (unified memory pattern)
- [ ] BatiFlow 와 직접 IPC (no Ollama 중개)
- [ ] 자체 양자화 algorithm 실험 (Mac 4-bit + 외부 메모리 swap)
- [ ] `bati-cli` (uvx-style 단일 실행 파일, 사용자 빌드 불필요)

ETA: 2026년 하반기 ~ 2027 상반기

---

## 안 하는 것 (out of scope)

- llama.cpp 의 모든 기능 동기화 (mainline 이 더 빠름, fork 동기화는 보수적으로)
- Windows/x86 우선 최적화 (Mac/Apple Silicon 우선)
- closed-source proprietary 모델 (오픈 라이센스만)
- BatiFlow 가 안 쓸 모델 (자원 분산 방지)

---

## 외부 영향 모니터링

- [ggml-org/llama.cpp 의 DeepSeek V4 PR](https://github.com/ggml-org/llama.cpp/issues/22319) — 머지되는 즉시 V4 deprecation 시작
- [ggml-org/llama.cpp 의 GLM-5 PR](https://github.com/ggml-org/llama.cpp/pulls?q=GLM-5) — 머지 시 GLM 도 마찬가지
- HuggingFace 신규 모델 ([HF Daily Papers](https://huggingface.co/papers))
- [`batiai/batiai-models`](https://github.com/batiai/batiai-models) 의 multi-arch-watcher 로 자동 감지

---

마지막 업데이트: 2026-05-03 (v0.1.0 시점)
