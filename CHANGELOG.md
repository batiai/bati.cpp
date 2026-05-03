# bati.cpp Changelog

What this library has added/changed compared to upstream. Follows semver.

## v0.1.0 — 2026-05-03 (initial release)

### Added
- `README.md` — BatiAI brand identity + usage guide
- `ATTRIBUTION.md` — three-layer credit chain (ggml-org → antirez → BatiAI)
- `CHANGELOG.md` — this file
- `ROADMAP.md` — short/mid/long-term plan
- `UPSTREAM_README.md` — original llama.cpp README preserved

### Patched
- `convert_hf_to_gguf.py` — transformers 5.5+ compatibility fallback
  - Works around `PreTrainedConfig.max_position_embeddings` `AttributeError`
  - Patch site: top of file, right after imports — adds a class-level fallback
  - Effect: enables DeepSeek V4-Flash safetensors → Q8_0 GGUF conversion to succeed

### Known Issues (future work)
- `llama-imatrix` — segfaults during V4-Flash model context init (both CUDA and CPU)
- `llama-quantize` — fails on V4-Flash `tid2eid` (i32 expert routing tensor) when targeting K-quants
  → Q-quants (Q3_K_M / Q4_K_M / Q5_K_M / Q6_K) currently fail
  → Q8_0 is the only safe path right now

These two issues are tracked for v0.2.0 (see `ROADMAP.md`). They will also resolve naturally once
`ggml-org/llama.cpp` master fully merges V4-Flash support, at which point `bati.cpp`'s V4 support
moves to read-only archive.

## Upstream sync log

- **2026-05-02**: forked from [`antirez/llama.cpp-deepseek-v4-flash @ 2f2d440`](https://github.com/antirez/llama.cpp-deepseek-v4-flash/commit/2f2d440) ("Speed up DeepSeek V4 prompt replay")
- (antirez's fork itself derives from `ggml-org/llama.cpp` plus V4 architecture patches)
