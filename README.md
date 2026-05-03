# bati.cpp

> **BatiAI's inference library.** A `llama.cpp` fork focused on Apple Silicon, frontier-class
> open models with early access, and BatiAI's quantization standard.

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

`bati.cpp` fills the gap **between a frontier model's release and `ggml-org/llama.cpp` master
merging support for it**. Power users get early access through this fork; once mainline merges,
users migrate naturally to mainline + Ollama.

- **Now (v0.1.0 — 2026-05-03)**: DeepSeek V4-Flash 284B Q8_0 inference
- **Next (v0.2.0 planned)**: Add GLM-5.1 744B + V4-Flash IQ3/IQ4 quants

---

## 🎯 Model Support Matrix

| Model | Size | bati.cpp status | mainline llama.cpp | BatiAI HF |
|---|---|---|---|---|
| **DeepSeek V4-Flash** | 284B-A13B | ✅ **v0.1.0 (Q8_0)** | ❌ pending | [Q8_0 282GB](https://huggingface.co/batiai/DeepSeek-V4-Flash-GGUF) |
| **GLM-5.1** (Zhipu Z.ai) | 744B-A40B | 🟡 **v0.2.0 planned** | ❌ pending | (planned) |
| DeepSeek V4-Pro | 1.6T-A49B | 🔍 evaluating | ❌ pending | (evaluating) |
| MiMo-V2.5 (omni-modal) | 310B-A15B + ViT/Audio | 🔍 evaluating | ❌ pending | (evaluating) |
| Laguna XS.2 | 33B-A3B (SWA) | 🔍 evaluating | ❌ pending | (evaluating) |
| Standard models (Qwen, Gemma, Mistral, Granite, Nemotron, Kimi K2.6, …) | — | use mainline | ✅ supported | [batiai org](https://huggingface.co/batiai) |

> Standard models work fine with [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) +
> Ollama. `bati.cpp` only handles **frontier models that mainline doesn't yet support**.

---

## 🚀 Quick Start — DeepSeek V4-Flash

### Linux + CUDA

```bash
# 1. Build bati.cpp
git clone https://github.com/batiai/bati.cpp.git
cd bati.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target llama-cli llama-gguf-split

# 2. Download V4-Flash Q8_0 + merge shards (282GB; needs 96GB+ VRAM)
hf download batiai/DeepSeek-V4-Flash-GGUF --local-dir ./v4-flash
build/bin/llama-gguf-split --merge \
    ./v4-flash/deepseek-ai-DeepSeek-V4-Flash-Q8_0-00001-of-00007.gguf \
    ./v4-flash/merged-Q8_0.gguf

# 3. Inference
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

# V4-Flash Q8_0 (282GB) currently fits only Mac Studio M3 Ultra 512GB.
# IQ3/IQ4 (~80-110GB) coming in v0.2.0 will run on M4 Max 128GB.
```

### Build Options

For full build options (CMake flags, OpenBLAS, Vulkan, additional backends), see
[`UPSTREAM_README.md`](./UPSTREAM_README.md).

---

## 🗺️ Roadmap

### ✅ v0.1.0 — 2026-05-03 (initial release)

- Integrate [`antirez/llama.cpp-deepseek-v4-flash`](https://github.com/antirez/llama.cpp-deepseek-v4-flash) patches
  (DeepSeek V4 architecture: CSA + HCA hybrid attention, FP4 routed expert dequantization)
- transformers 5.5+ compatibility patch (`PreTrainedConfig.max_position_embeddings` fallback)
- BatiAI brand identity + 3-layer attribution
- DeepSeek V4-Flash Q8_0 conversion + inference

### 🔜 v0.2.0 — GLM-5.1 + V4-Flash IQ-quants (planned)

Target: [`zai-org/GLM-5.1`](https://huggingface.co/zai-org/GLM-5.1) (744B-A40B MoE, MIT) +
DeepSeek V4-Flash IQ3_XXS / IQ4_XS / Q5_K_M.

See [`ROADMAP.md`](./ROADMAP.md) for the detailed plan.

### 🔮 v0.3.0+ — future frontier models

- DeepSeek V4-Pro (1.6T) — Mac viability under review
- MiMo-V2.5 omni-modal (vision + audio + text)
- Laguna XS.2 (Apache 2.0, SWA-based 33B)
- BatiAI imatrix calibration profile (Korean + tool-call optimized)
- Apple Silicon Metal kernel optimization (unified memory patterns)

### Migration policy

Once `ggml-org/llama.cpp` master merges support for a model, that model's `bati.cpp` code is
marked deprecated and the support matrix above shows an arrow to mainline. Users naturally
migrate to mainline + Ollama (the BatiAI HF repo simultaneously gains IQ3/IQ4 quants and
Ollama tags). `bati.cpp` itself continues evolving with the next frontier models.

---

## 🧬 Why `bati.cpp` exists

| | bati.cpp | mainline llama.cpp | unsloth fork | antirez fork |
|---|---|---|---|---|
| Standard model inference | ✅ (use mainline if you can) | **✅ recommended** | ✅ | ❌ |
| New frontier inference | **✅ early access** | 🐢 1-2 weeks lag | ✅ early | ✅ early (V4 only) |
| BatiAI quantization standard | **✅ integrated** | — | — | — |
| Apple Silicon focus | **✅ first-class** | platform-agnostic | — | — |
| Korean / Asian user friendly | **✅** | English-first | English | English |
| Long-term maintained asset | **✅ BatiAI-owned** | ggml-org | unsloth Inc | individual |

---

## 📜 License + Credits

Built on top of these projects (all **MIT** licensed):

- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** — Georgi Gerganov + community.
  The llama.cpp inference engine, GGUF format, quantization framework.
- **[antirez/llama.cpp-deepseek-v4-flash](https://github.com/antirez/llama.cpp-deepseek-v4-flash)** —
  Salvatore Sanfilippo (antirez). DeepSeek V4-Flash architecture patches; the V4 support in
  `bati.cpp` v0.1.0 is built on antirez's reference implementation.

Detailed attribution: [`ATTRIBUTION.md`](./ATTRIBUTION.md). All BatiAI additions are MIT.

---

## 💬 Contact + Contributing

- **Issues & model requests**: [GitHub Issues](https://github.com/batiai/bati.cpp/issues)
- **General BatiAI questions**: [batiflow-releases issues](https://github.com/batiai/batiflow-releases/issues)
- **Email**: jk@bati.ai
- **Pull Requests welcome**: new model architecture patches, Mac optimizations, bug fixes.

---

## 🌐 BatiAI Ecosystem

| Repo / Site | Role |
|---|---|
| [`batiai/bati.cpp`](https://github.com/batiai/bati.cpp) | **This repo** — inference library |
| [`batiai/batiai-models`](https://github.com/batiai/batiai-models) | Quantization + deployment pipeline + benchmarks |
| [`batiai` on HuggingFace](https://huggingface.co/batiai) | 22+ quantized GGUF model repos |
| [`batiai` on Ollama](https://ollama.com/batiai) | 18+ Ollama tags |
| [BatiFlow](https://flow.bati.ai) | Free macOS AI automation app (uses this inference library) |
| [Bati CIS](https://cis.bati.ai) | K-Beauty Commerce Intelligence (enterprise) |

---

<sub>Made by **BatiAI** · On-device AI for Apple Silicon · 2026-</sub>
