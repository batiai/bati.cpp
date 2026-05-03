# Roadmap — bati.cpp

Short-, mid-, long-term plans. CHANGELOG records *what happened*; ROADMAP records *what's next*.

---

## v0.2.0 — GLM-5.1 + V4-Flash IQ-quants (in planning)

### 1. DeepSeek V4-Flash IQ3 / IQ4 / Q5 (priority)

v0.1.0 ships Q8_0 only because of two fork limitations:
- `llama-imatrix` segfaults during V4 model context init (CUDA + CPU)
- `llama-quantize` can't process V4's `tid2eid` (i32 expert routing tensor) when targeting K-quants

**Resolution targets**:
- [ ] Patch `src/llama-quant.cpp` to skip i32 routing tensors instead of attempting requantization
- [ ] Investigate `llama-imatrix` segfault (gdb backtrace through model loader to find the V4-specific path)
- [ ] Fall back to using mainline `llama-imatrix` once `ggml-org/llama.cpp` master adds V4

Once unblocked: ship IQ3_XXS (~80GB), IQ4_XS (~110GB), Q5_K_M (~140GB) in `batiai/DeepSeek-V4-Flash-GGUF`. Will reduce required hardware from "M3 Ultra 512GB only" to "MacBook Pro M4 Max 128GB OK".

ETA: 1-2 days of focused investigation.

### 2. GLM-5.1 architecture port

**Target**: [`zai-org/GLM-5.1`](https://huggingface.co/zai-org/GLM-5.1) (744B-A40B MoE, MIT)

**Why**:
- #1 SWE-Bench Pro open-source model (frontier-class)
- `ggml-org/llama.cpp` master does not yet support it
- Released April 7, 2026 — no certainty of when (or if) it will land in mainline

**Tasks**:
1. Analyze the GLM-5 architecture patches used by `unsloth/GLM-5.1-GGUF`
2. Port the GLM-5 architecture handler to `bati.cpp`:
   - Register `Glm5MoeForCausalLM` in `convert_hf_to_gguf.py`
   - Add `LLM_ARCH_GLM5` enum + tensor mapping in `src/llama-arch.cpp`
   - Implement inference path (model loader, attention, FFN routing)
3. Verify build + conversion: BF16 / Q8_0 / IQ3 / IQ4
4. Hook into `batiai/batiai-models` pipeline for quantization + HF deploy
5. Publish `batiai/GLM-5.1-GGUF` (recommend IQ3 / IQ4)
6. Verify on macOS + Linux

**Disk estimate**:
- Source download: ~750GB (FP8 mixed)
- Q8_0 intermediate: ~750GB
- IQ3 / IQ4 output: 220-380GB
- Peak: ~1.5TB → split across data1+data2

ETA: 1-2 weeks (after V4-Flash IQ-quants resolved).

---

## v0.3.0 — additional frontier models

Candidates (released + master not supporting + MIT/Apache + worth quantizing):

| Model | Size | License | Priority | Notes |
|---|---|---|---|---|
| Laguna XS.2 (Poolside) | 33B-A3B | Apache 2.0 | 🟢 high | SWA + small size + permissive license |
| MiMo-V2.5 (Xiaomi, omni-modal) | 310B-A15B | MIT | 🟡 mid | Multimodal (vision + audio + text) — large work |
| DeepSeek V4-Pro | 1.6T-A49B | MIT | 🟡 mid | Mac usability low (Q2 also ~400GB) |
| Bailing V2.5 (Ant Ling-2.6-flash) | TBD | TBD | 🔴 low | Insufficient public info |

Each candidate is added incrementally as a separate v0.x.

---

## v1.0.0 — BatiAI quantization standard integrated (long-term)

When `bati.cpp` becomes BatiAI's default inference toolchain:

- [ ] Integrate the `batiai/sign` tool (currently lives in `batiai-models` repo)
- [ ] BatiAI imatrix calibration profile (Korean + tool-call optimized dataset)
- [ ] Apple Silicon Metal kernel hand-optimizations (unified memory access patterns)
- [ ] Direct IPC with BatiFlow (skip Ollama as middleman)
- [ ] Experimental quantization algorithms (Mac 4-bit + external memory swap)
- [ ] `bati-cli` (uvx-style single-binary distribution; no user-side build required)

ETA: 2026 H2 ~ 2027 H1.

---

## Out of scope

- Mirroring all `llama.cpp` features (mainline is faster; we sync upstream conservatively)
- Windows/x86 first-class optimization (Mac/Apple Silicon takes priority)
- Closed-source proprietary models (open licenses only)
- Models that BatiFlow won't use (stay focused; avoid resource sprawl)

---

## External signals to monitor

- [`ggml-org/llama.cpp` DeepSeek V4 issue](https://github.com/ggml-org/llama.cpp/issues/22319) — once merged, `bati.cpp` V4 deprecation begins
- [`ggml-org/llama.cpp` GLM-5 PRs](https://github.com/ggml-org/llama.cpp/pulls?q=GLM-5) — same migration trigger for GLM
- HuggingFace ([HF Daily Papers](https://huggingface.co/papers)) for new frontier model releases
- [`batiai/batiai-models`](https://github.com/batiai/batiai-models) `multi-arch-watcher` auto-detects all of the above

---

Last updated: 2026-05-03 (v0.1.0 timeframe)
