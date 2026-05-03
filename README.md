# BatiAI Frontier — llama.cpp Fork for Frontier-Class Open Models

> **BatiAI 의 frontier-class 오픈 모델 (DeepSeek V4 등) 추론용 llama.cpp fork**.
> ggml-org master 가 신규 frontier 아키텍처를 지원할 때까지 BatiAI 사용자에게
> early access 를 제공하기 위한 인터림 솔루션.

<p align="center">
  <a href="https://flow.bati.ai"><img src="https://img.shields.io/badge/BatiFlow-macOS%20AI%20Automation-blue?style=for-the-badge&logo=apple"></a>
  <a href="https://huggingface.co/batiai"><img src="https://img.shields.io/badge/HuggingFace-batiai-yellow?style=for-the-badge"></a>
</p>

## 지원 모델 (frontier early access)

| 모델 | 사이즈 | 상태 | BatiAI HF 레포 |
|---|---|---|---|
| **DeepSeek V4-Flash** | 284B-A13B MoE | ✅ Q8_0 변환·추론 | [batiai/DeepSeek-V4-Flash-GGUF](https://huggingface.co/batiai/DeepSeek-V4-Flash-GGUF) |
| (예정) DeepSeek V4-Pro | 1.6T-A49B | 검토 중 | — |

## 왜 별도 fork 인가

ggml-org/llama.cpp **master** 는 신규 모델 아키텍처가 머지되기까지 보통 1-2주가 걸립니다.
이 기간 동안 BatiAI 의 frontier 사용자가 모델을 활용할 수 있도록 본 fork 를 운영합니다.
ggml-org master 가 해당 아키텍처를 머지하면 본 fork 의 해당 지원 부분은 archive 되고
사용자는 mainline llama.cpp + Ollama 로 자연 마이그레이션 됩니다.

## 빠른 시작

### Linux (CUDA)

```bash
git clone https://github.com/batiai/llama.cpp-frontier.git
cd llama.cpp-frontier
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target llama-cli llama-quantize llama-gguf-split

# DeepSeek V4-Flash Q8_0 다운로드 + 머지 + 추론
hf download batiai/DeepSeek-V4-Flash-GGUF --local-dir ./v4-flash
build/bin/llama-gguf-split --merge \
    ./v4-flash/deepseek-ai-DeepSeek-V4-Flash-Q8_0-00001-of-00007.gguf \
    ./v4-flash/merged-Q8_0.gguf

build/bin/llama-cli -m ./v4-flash/merged-Q8_0.gguf -cnv -ngl 99 -c 4096
```

### Mac (Metal, Apple Silicon)

```bash
git clone https://github.com/batiai/llama.cpp-frontier.git
cd llama.cpp-frontier
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# (DeepSeek V4-Flash Q8_0 282GB → M3 Ultra 512GB 만 추천)
```

## 패치 내역 (BatiAI 추가분)

상세는 [BATIAI_CHANGELOG.md](./BATIAI_CHANGELOG.md) 참조.

- `convert_hf_to_gguf.py` — transformers 5.5+ 호환 패치
  (`PreTrainedConfig.max_position_embeddings` fallback)

## 라이센스 + 크레딧

본 fork 는 다음 두 프로젝트를 기반으로 합니다 (모두 MIT 라이센스):

- **ggml-org/llama.cpp** — 원본 llama.cpp
  https://github.com/ggml-org/llama.cpp
- **antirez/llama.cpp-deepseek-v4-flash** — DeepSeek V4-Flash 아키텍처 패치 (Salvatore Sanfilippo)
  https://github.com/antirez/llama.cpp-deepseek-v4-flash

본 fork 의 모든 코드는 원작자들의 MIT 라이센스를 상속합니다.
BatiAI 추가분도 MIT 로 배포됩니다.

## 향후 계획

- ggml-org/llama.cpp master 가 DeepSeek V4 머지 → 본 fork 의 V4 지원 부분 archive,
  사용자는 mainline + Ollama 로 자연 마이그레이션 (HF 레포의 IQ3/IQ4/Q5 + Ollama tags 추가)
- 신규 frontier 모델 출시 시 같은 패턴 (early access fork → master 머지 → mainline 전환)
- BatiAI 가 frontier 모델의 첫 검증된 quantization 제공자가 되는 위치 확보

## 문의

- 기술/모델 이슈: [GitHub Issues](https://github.com/batiai/llama.cpp-frontier/issues)
- 일반: [batiflow-releases issues](https://github.com/batiai/batiflow-releases/issues)
- 이메일: jk@bati.ai

---

**원본 llama.cpp 의 README 는 [README.md](./README.md) 에 있습니다 (영문, 상세 빌드 옵션 포함).**
