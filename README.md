# bati.cpp

> **BatiAI 의 inference 라이브러리.** llama.cpp 기반, Mac / Apple Silicon 우선,
> frontier 신모델 early access + BatiAI 양자화 표준.

<p align="center">
  <a href="https://flow.bati.ai"><img src="https://img.shields.io/badge/BatiFlow-macOS%20AI%20Automation-blue?style=for-the-badge&logo=apple" alt="BatiFlow"></a>
  <a href="https://huggingface.co/batiai"><img src="https://img.shields.io/badge/HuggingFace-batiai-yellow?style=for-the-badge" alt="HuggingFace batiai"></a>
  <a href="https://ollama.com/batiai"><img src="https://img.shields.io/badge/Ollama-batiai-green?style=for-the-badge" alt="Ollama batiai"></a>
</p>

<p align="center">
  <a href="https://github.com/batiai/bati.cpp/releases"><img src="https://img.shields.io/github/v/release/batiai/bati.cpp?style=flat-square&color=blueviolet" alt="Release"></a>
  <img src="https://img.shields.io/badge/license-MIT-brightgreen?style=flat-square" alt="MIT License">
  <img src="https://img.shields.io/badge/llama.cpp-fork-orange?style=flat-square" alt="llama.cpp fork">
</p>

---

## ⚡ TL;DR

**`ggml-org/llama.cpp` 가 신규 frontier 모델을 정식 지원할 때까지의 빈 시간**을 메우는 BatiAI 자체 inference 라이브러리.
정식 지원 도착하면 자연스럽게 mainline 으로 마이그레이션. 그동안 power user 가 신모델을 가장 먼저 검증할 수 있도록 제공.

**현재 (v0.1.0 — 2026-05-03)**: DeepSeek V4-Flash 284B 추론 가능
**다음 (v0.2.0 계획)**: GLM-5.1 744B 추가 + V4-Flash IQ3/IQ4 추가

---

## 🎯 지원 매트릭스

| 모델 | 사이즈 | bati.cpp 상태 | mainline llama.cpp | BatiAI HF |
|---|---|---|---|---|
| **DeepSeek V4-Flash** | 284B-A13B | ✅ **v0.1.0 (Q8_0)** | ❌ 미지원 | [Q8_0 282GB](https://huggingface.co/batiai/DeepSeek-V4-Flash-GGUF) |
| **GLM-5.1** (Zhipu Z.ai) | 744B-A40B | 🟡 **v0.2.0 계획** | ❌ 미지원 | (예정) |
| DeepSeek V4-Pro | 1.6T-A49B | 🔍 검토 중 | ❌ 미지원 | (검토) |
| MiMo-V2.5 (omni-modal) | 310B-A15B + ViT/Audio | 🔍 검토 중 | ❌ 미지원 | (검토) |
| Laguna XS.2 | 33B-A3B (SWA) | 🔍 검토 중 | ❌ 미지원 | (검토) |
| 그 외 표준 모델 (Qwen, Gemma, Mistral, Granite, Nemotron, Kimi K2.6 …) | — | mainline 권장 | ✅ 지원 | [batiai org](https://huggingface.co/batiai) |

> 표준 모델은 [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) + Ollama 로 충분.
> bati.cpp 는 **mainline 미지원 frontier** 만 다룹니다.

---

## 🚀 빠른 시작 — DeepSeek V4-Flash

### Linux + CUDA

```bash
# 1. bati.cpp 빌드
git clone https://github.com/batiai/bati.cpp.git
cd bati.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target llama-cli llama-gguf-split

# 2. V4-Flash Q8_0 다운로드 + 머지 (282GB, 96GB+ VRAM 필요)
hf download batiai/DeepSeek-V4-Flash-GGUF --local-dir ./v4-flash
build/bin/llama-gguf-split --merge \
    ./v4-flash/deepseek-ai-DeepSeek-V4-Flash-Q8_0-00001-of-00007.gguf \
    ./v4-flash/merged-Q8_0.gguf

# 3. 추론
build/bin/llama-cli \
    -m ./v4-flash/merged-Q8_0.gguf \
    -ngl 99 -c 4096 \
    -cnv
```

### macOS + Metal (Apple Silicon)

```bash
git clone https://github.com/batiai/bati.cpp.git
cd bati.cpp
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# V4-Flash Q8_0 282GB → 현재 M3 Ultra 512GB unified memory 만 권장
# (IQ3/IQ4 ~80-110GB 는 v0.2.0 에서 추가 → 128GB MacBook Pro M4 Max 도 가능)
```

### 빌드 옵션 자세히

원본 [`UPSTREAM_README.md`](./UPSTREAM_README.md) 의 빌드 섹션 참조 (CMake flags, OpenBLAS,
Vulkan, 등 모든 백엔드 지원).

---

## 🗺️ 로드맵

### ✅ v0.1.0 — 2026-05-03 (initial release)

- [`antirez/llama.cpp-deepseek-v4-flash`](https://github.com/antirez/llama.cpp-deepseek-v4-flash) 패치 통합 (DeepSeek V4 architecture: CSA + HCA hybrid attention, FP4 routed expert dequant)
- transformers 5.5+ 호환 패치 (`PreTrainedConfig.max_position_embeddings` fallback)
- BatiAI 브랜드 정체성 + 3-layer attribution
- DeepSeek V4-Flash Q8_0 변환·추론 지원

### 🔜 v0.2.0 — GLM-5.1 추가 (계획)

대상: [`zai-org/GLM-5.1`](https://huggingface.co/zai-org/GLM-5.1) (744B-A40B MoE, MIT 라이센스)

작업 항목:
- [`unsloth/GLM-5.1-GGUF`](https://huggingface.co/unsloth/GLM-5.1-GGUF) 의 fork 패치 분석·포팅
- bati.cpp 에 GLM-5 architecture handler 추가
- BatiAI 변환·서명 → `batiai/GLM-5.1-GGUF` HF 배포
- DeepSeek V4-Flash 의 IQ3_XXS / IQ4_XS / Q5_K_M 추가 (imatrix 이슈 해소 필요)

ETA: ggml-org master 가 GLM-5 를 흡수하기 전 제공이 목표 (1-2주 내).

### 🔮 v0.3.0+ — 향후

- DeepSeek V4-Pro (1.6T) — Mac 도전 가치 검토
- MiMo-V2.5 omni-modal (vision + audio + text)
- Laguna XS.2 (Apache 2.0, SWA-based 33B)
- BatiAI imatrix calibration profile (한국어 + 도구 호출 특화)
- Apple Silicon Metal kernel 추가 최적화 (unified memory 활용)

### Migration policy

`ggml-org/llama.cpp` master 가 특정 모델을 흡수하면, 그 모델의 bati.cpp 코드는
**v0.x deprecation note** 로 표시되고 README 의 지원 매트릭스에서 mainline 으로 화살표 이동.
사용자는 mainline llama.cpp + Ollama 로 자연 마이그레이션 (BatiAI HF 레포의 IQ3/IQ4 + Ollama tags
도 동시에 추가됨). bati.cpp 자체는 다음 frontier 모델로 계속 진화.

---

## 🧬 정체성 + 가치 제안

| | bati.cpp | mainline llama.cpp | unsloth fork | antirez fork |
|---|---|---|---|---|
| 표준 모델 추론 | ✅ (덜 권장) | **✅ 권장** | ✅ | ❌ |
| 신규 frontier 추론 | **✅ early** | 🐢 1-2주 지연 | ✅ early | ✅ early (V4 only) |
| BatiAI 양자화 표준 | **✅ 통합** | — | — | — |
| Mac 우선 정책 | **✅ Apple Silicon focus** | platform-agnostic | — | — |
| 한국어 / 한국 사용자 친화 | **✅** | English-first | English | English |
| 장기 운영 / 자체 자산 | **✅ BatiAI 보유** | ggml-org | unsloth Inc | individual |

---

## 📜 라이센스 + 크레딧

본 라이브러리는 다음 프로젝트를 기반으로 합니다 (모두 **MIT**):

- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** — Georgi Gerganov + community.
  llama.cpp 자체 (inference engine, GGUF 포맷, 양자화 프레임워크).
- **[antirez/llama.cpp-deepseek-v4-flash](https://github.com/antirez/llama.cpp-deepseek-v4-flash)** — Salvatore Sanfilippo (antirez).
  DeepSeek V4-Flash architecture 패치 — bati.cpp v0.1.0 의 V4 지원이 antirez 의 작업에 기반함.

상세 attribution: [`ATTRIBUTION.md`](./ATTRIBUTION.md). BatiAI 추가분도 모두 MIT.

---

## 💬 문의 + 기여

- **이슈/모델 요청**: [GitHub Issues](https://github.com/batiai/bati.cpp/issues)
- **일반 BatiAI 문의**: [batiflow-releases issues](https://github.com/batiai/batiflow-releases/issues)
- **이메일**: jk@bati.ai
- **Pull Request**: 환영! 새 모델 architecture 패치, Mac 최적화, 버그 수정 모두.

---

## 🌐 BatiAI 생태계

| 리소스 | 역할 |
|---|---|
| [`batiai/bati.cpp`](https://github.com/batiai/bati.cpp) | **이 저장소** — inference 라이브러리 |
| [`batiai/batiai-models`](https://github.com/batiai/batiai-models) | 양자화 + 배포 파이프라인 + 벤치마크 |
| [`batiai` org on HuggingFace](https://huggingface.co/batiai) | 22+ 양자화 모델 GGUF |
| [`batiai` on Ollama](https://ollama.com/batiai) | 18+ ollama tags |
| [BatiFlow](https://flow.bati.ai) | 무료 macOS AI 자동화 앱 (이 inference 라이브러리 사용처) |
| [Bati CIS](https://cis.bati.ai) | K-Beauty Commerce Intelligence (enterprise) |

---

<sub>Made by **BatiAI** · 한국 + Mac 사용자를 위한 on-device AI · 2026-</sub>
