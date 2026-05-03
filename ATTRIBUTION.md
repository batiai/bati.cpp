# Attribution

`batiai/bati.cpp` is a derivative work based on the following projects.

## 1. ggml-org/llama.cpp

- **Repository**: https://github.com/ggml-org/llama.cpp
- **License**: MIT
- **Authors**: Georgi Gerganov, ggml-org contributors, and the llama.cpp community
- **Role**: Original llama.cpp codebase — inference engine, GGUF format,
  quantization framework, and existing model architectures.

## 2. antirez/llama.cpp-deepseek-v4-flash

- **Repository**: https://github.com/antirez/llama.cpp-deepseek-v4-flash
- **License**: MIT
- **Author**: Salvatore Sanfilippo (antirez)
- **Role**: DeepSeek V4-Flash architecture support patches (CSA + HCA hybrid
  attention, FP4 routed expert dequantization, custom GGUF type registration).
  The bulk of V4-Flash compatibility in `bati.cpp` comes from antirez's
  reference implementation.

## BatiAI Additions

`batiai/bati.cpp` adds:

- **transformers 5.5+ compatibility patch** — `convert_hf_to_gguf.py` fix for
  `PreTrainedConfig.max_position_embeddings` AttributeError, enabling
  DeepSeek V4-Flash conversion on modern transformers versions.
- **BatiAI brand identity** — README, CHANGELOG, and project framing as
  the long-term BatiAI inference library (not just a temporary fork).
- **Companion repo coordination** — BatiAI metadata signing
  (`general.author=BatiAI`, `general.url=https://flow.bati.ai`) is applied
  via `scripts/sign-batiai.py` in the separate
  [batiai/batiai-models](https://github.com/batiai/batiai-models) pipeline
  repository.

All BatiAI additions are released under the same MIT license as upstream.

## How to Re-credit

When citing or referencing `bati.cpp`, please attribute all three layers:

> Based on `ggml-org/llama.cpp` with DeepSeek V4-Flash patches from
> `antirez/llama.cpp-deepseek-v4-flash` and BatiAI additions from
> `batiai/bati.cpp`.

## Upstream Migration

When `ggml-org/llama.cpp` master merges DeepSeek V4 support, the V4-specific
codepaths in `bati.cpp` will be marked deprecated and users will migrate to
mainline llama.cpp + Ollama. Tracking issues:

- https://github.com/ggml-org/llama.cpp/issues/22319
- https://github.com/ggml-org/llama.cpp/discussions/22376

`bati.cpp` is **not a temporary fork** but rather a long-term BatiAI inference
library. After V4 archives, the repo continues with Mac/Apple Silicon
optimizations, BatiAI imatrix calibration profiles, and future frontier-model
early access.
