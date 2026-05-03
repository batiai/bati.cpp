# Attribution

This repository (`batiai/llama.cpp-frontier`) is a derivative work based on:

## 1. ggml-org/llama.cpp

- **Repository**: https://github.com/ggml-org/llama.cpp
- **License**: MIT
- **Authors**: Georgi Gerganov, ggml-org contributors, and the llama.cpp community
- **Role**: Original llama.cpp codebase — inference engine, GGUF format,
  quantization framework, and existing model architectures

## 2. antirez/llama.cpp-deepseek-v4-flash

- **Repository**: https://github.com/antirez/llama.cpp-deepseek-v4-flash
- **License**: MIT
- **Author**: Salvatore Sanfilippo (antirez)
- **Role**: DeepSeek V4-Flash architecture support patches (CSA + HCA hybrid attention,
  FP4 routed expert dequantization, custom GGUF type registration). The bulk of
  V4-Flash compatibility in this fork comes from antirez's reference implementation.

## BatiAI Additions

`batiai/llama.cpp-frontier` adds:

- **transformers 5.5+ compatibility patch** — `convert_hf_to_gguf.py` fix for
  `PreTrainedConfig.max_position_embeddings` AttributeError
- **BatiAI metadata signing** — quantized GGUFs include `general.author=BatiAI`,
  `general.url=https://flow.bati.ai`, and BatiAI description string via
  `scripts/sign-batiai.py` in the [batiai/batiai-models](https://github.com/batiai/batiai-models)
  repository (separate)
- **README rebrand** — BatiAI use case framing, Mac targeting, BatiFlow integration notes

All BatiAI additions are released under the same MIT license as upstream.

## How to Re-credit

When citing or referencing this fork, please attribute all three layers:

> Based on llama.cpp (ggml-org/llama.cpp) with DeepSeek V4-Flash patches
> from antirez/llama.cpp-deepseek-v4-flash and BatiAI additions
> from batiai/llama.cpp-frontier.

## Upstream Migration Path

When ggml-org/llama.cpp master merges DeepSeek V4 support, this fork's V4 support
will be archived and users will migrate to mainline llama.cpp. The relevant
DeepSeek V4 PR/issue is tracked at:

- https://github.com/ggml-org/llama.cpp/issues/22319
- https://github.com/ggml-org/llama.cpp/discussions/22376

This fork's purpose is to provide BatiAI users with early access during the
window between model release and upstream merge, not to maintain a permanent
fork.
