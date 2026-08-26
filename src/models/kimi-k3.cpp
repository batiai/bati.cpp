#include "models.h"
#include <cstdio>

#include "llama-memory-recurrent.h"

// Kimi K3 attention residuals.
//
// v          = [ block_residual..., prefix_sum ]            (B+1 candidates)
// k          = rms_norm(v)                                   ← no norm weight here
// score_w    = norm.weight * proj.weight                     ← elementwise, both [n_embd]
// scores     = sum(k * score_w, dim=-1)                      ← one scalar per candidate
// out        = softmax(scores) @ v                           ← weighted mean of the *raw* v
//
// Two details are easy to get wrong and neither shows up as a crash:
//   - the norm weight belongs to the score, not to the candidates. Using build_norm()
//     would multiply it into v and change the output.
//   - the weighted mean runs over the unnormalised candidates, not over k.
ggml_tensor * llm_build_kimi_k3::build_attn_res(
            ggml_tensor * prefix_sum,
  const std::vector<ggml_tensor *> & block_residual,
            ggml_tensor * norm_w,
            ggml_tensor * proj_w,
                    int   il,
         const char * tag) {
    char nm[64];
    #define K3_CB(t, suffix) do { snprintf(nm, sizeof(nm), "%s_%s", tag, suffix); cb((t), nm, il); } while (0)
    // Nothing collected yet — the reference skips the mixture entirely.
    if (block_residual.empty()) {
        return prefix_sum;
    }

    const int64_t n_cand = (int64_t) block_residual.size() + 1;

    std::vector<ggml_tensor *> cand;
    cand.reserve(n_cand);
    for (ggml_tensor * t : block_residual) {
        cand.push_back(t);
    }
    cand.push_back(prefix_sum);

    // proj is Linear(n_embd, 1) so it arrives as [n_embd, 1]; flatten before combining.
    // The norm weight is stored F32 while the projection keeps the model's weight type, and
    // ggml has no mixed-type elementwise multiply — cast before combining them.
    ggml_tensor * proj_1d = ggml_reshape_1d(ctx0, proj_w, proj_w->ne[0]);
    if (proj_1d->type != norm_w->type) {
        proj_1d = ggml_cast(ctx0, proj_1d, norm_w->type);
    }
    ggml_tensor * score_w = ggml_mul(ctx0, norm_w, proj_1d);
    K3_CB(score_w, "score_w");

    // per-candidate score: sum over the embedding axis of (rms_norm(c) * score_w)
    ggml_tensor * scores = nullptr;
    for (int64_t i = 0; i < n_cand; ++i) {
        char idx[24];
        snprintf(idx, sizeof(idx), "cand%d", (int) i);
        K3_CB(cand[i], idx);
        ggml_tensor * k = ggml_rms_norm(ctx0, cand[i], hparams.f_norm_rms_eps);
        snprintf(idx, sizeof(idx), "k%d", (int) i);
        K3_CB(k, idx);
        ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, score_w));   // [1, n_tokens]
        scores = (scores == nullptr) ? s : ggml_concat(ctx0, scores, s, 0);  // [i+1, n_tokens]
    }
    K3_CB(scores, "scores");

    ggml_tensor * probs = ggml_soft_max(ctx0, scores);                       // over candidates
    K3_CB(probs, "probs");

    // weighted mean over the raw candidates
    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < n_cand; ++i) {
        ggml_tensor * w = ggml_view_2d(ctx0, probs, 1, probs->ne[1], probs->nb[1], i * probs->nb[0]);
        ggml_tensor * term = ggml_mul(ctx0, cand[i], w);                     // broadcasts over n_embd
        out = (out == nullptr) ? term : ggml_add(ctx0, out, term);
    }
    K3_CB(out, "out");
    #undef K3_CB

    return out;
}

// SiTU-GLU. `up` is clipped too, which is what separates this from a plain SwiGLU.
ggml_tensor * llm_build_kimi_k3::build_situ_ffn(
            ggml_tensor * cur,
            ggml_tensor * up_w,
            ggml_tensor * gate_w,
            ggml_tensor * down_w,
                    int   il) {
    const float beta        = hparams.situ_beta        > 0.0f ? hparams.situ_beta        : 1.0f;
    const float linear_beta = hparams.situ_linear_beta;

    ggml_tensor * gate = ggml_mul_mat(ctx0, gate_w, cur);
    ggml_tensor * up   = ggml_mul_mat(ctx0, up_w,   cur);
    cb(gate, "situ_in_gate", il);
    cb(up,   "situ_in_up",   il);

    // beta * tanh(gate / beta) * sigmoid(gate)
    ggml_tensor * t = ggml_tanh(ctx0, ggml_scale(ctx0, gate, 1.0f / beta));
    ggml_tensor * a = ggml_mul(ctx0, ggml_scale(ctx0, t, beta), ggml_sigmoid(ctx0, gate));
    cb(a, "situ_gate", il);

    if (linear_beta > 0.0f) {
        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f / linear_beta)), linear_beta);
        cb(up, "situ_up", il);
    }

    ggml_tensor * out = ggml_mul(ctx0, a, up);
    cb(out, "situ_out", il);
    return ggml_mul_mat(ctx0, down_w, out);
}
llm_build_kimi_k3::llm_build_kimi_k3(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    // Checkpoints collected by the attention-residual mechanism. This is forward-pass state,
    // not KV cache — it is rebuilt for every batch.
    std::vector<ggml_tensor *> block_residual;
    const uint32_t res_block = hparams.attn_res_block_size;
    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.embed_tokens", -1);

    // Note: Kimi MLA does NOT use RoPE (rotary_emb=None in vLLM)
    // So we don't need inp_pos

    auto * inp_kv = !hparams.is_mla() ? build_inp_mem_hybrid() : nullptr;
    auto * inp_k = hparams.is_mla() ? build_inp_mem_hybrid_k() : nullptr;
    auto * inp_rs = hparams.is_mla() ? inp_k->get_recr() : inp_kv->get_recr();
    auto * inp_attn_kv = !hparams.is_mla() ? inp_kv->get_attn() : nullptr;
    auto * inp_attn_k = hparams.is_mla() ? inp_k->get_attn() : nullptr;

    // Output ids for selecting which tokens to output
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Kimi dimension constants
    const int64_t n_head = hparams.n_head();
    const int64_t head_dim = hparams.n_embd_head_kda;
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t d_inner = n_head * head_dim;  // 32 * 128 = 4096
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // Verify batch consistency for recurrent layers
    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // MLA params
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t kv_lora_rank = hparams.n_lora_kv;
    // qk_rope_head_dim = 64 (from Kimi config) which is hparams.n_rot
    // Confirmed from tensor shape: wkv_a_mqa [2304, 576] = [n_embd, kv_lora_rank + qk_rope_head_dim]
    const int64_t n_embd_head_qk_rope = hparams.n_rot();  // config.qk_rope_head_dim
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;  // 192 - 64 = 128
    // Attention scale for MLA
    const float kq_scale_mla = 1.0f / sqrtf((float)n_embd_head_k_mla);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // The running accumulator the reference calls `prefix_sum`. It is reset to null every
        // res_block layers, and while null a sublayer output starts a fresh accumulation
        // instead of being added to anything.
        ggml_tensor * prefix_sum = inpL;
        ggml_tensor * hidden     = inpL;

        if (res_block > 0) {
            hidden = build_attn_res(prefix_sum, block_residual,
                                    layer.attn_res_norm, layer.attn_res_proj, il, "ares_attn");

            if ((uint32_t) il % res_block == 0) {
                block_residual.push_back(prefix_sum);
                prefix_sum = nullptr;
            }
        }

        // Attention Norm
        cur = build_norm(hidden, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            // === KDA Layer (Kimi Delta Attention) with Recurrent State ===
            // Reference: vLLM kda.py
            const auto * mctx_cur = inp_rs->mctx;
            const auto kv_head = mctx_cur->get_head();

            // Get conv states from r_l tensor (Q, K, V each have separate state)
            ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
            cb(conv_states_all, "conv_states_all", il);
            ggml_tensor * conv_state_all = build_rs(inp_rs, conv_states_all, hparams.n_embd_r(), n_seqs);
            ggml_tensor * Qcur = causal_conv1d(gf, ctx0, conv_states_all, conv_state_all, 0, cur, layer.wq, layer.ssm_q_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, n_tokens, kv_head);
            ggml_tensor * Kcur = causal_conv1d(gf, ctx0, conv_states_all, conv_state_all, 1, cur, layer.wk, layer.ssm_k_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, n_tokens, kv_head);
            ggml_tensor * Vcur = causal_conv1d(gf, ctx0, conv_states_all, conv_state_all, 2, cur, layer.wv, layer.ssm_v_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, n_tokens, kv_head);

            // K3 decay: g = g_min * sigmoid(exp(A) * (f_b(f_a(x)) + dt_bias))
            //
            // Kimi-Linear used g = -exp(A) * softplus(z). Both the tech report (Fig. 3) and the
            // FlashKDA gold reference give K3 the sigmoid form with a lower bound instead, and
            // the sign now lives in g_min rather than in A — which is why convert leaves A_log
            // unnegated for this architecture.
            ggml_tensor * f_a = ggml_mul_mat(ctx0, layer.ssm_f_a, cur);
            ggml_tensor * g1 = ggml_mul_mat(ctx0, layer.ssm_f_b, f_a);
            cb(g1, "g1 f_b(f_a(cur))", il);
            g1 = ggml_add(ctx0, g1, layer.ssm_dt_b);
            cb(g1, "kda_z", il);
            g1 = ggml_reshape_3d(ctx0, g1, head_dim, n_head, n_tokens);

            // A is channel-wise here: [head_dim] broadcast across heads, not [n_head] across channels
            ggml_tensor * A = ggml_exp(ctx0, ggml_reshape_3d(ctx0, layer.ssm_a, head_dim, 1, 1));
            g1 = ggml_mul(ctx0, g1, A);
            g1 = ggml_sigmoid(ctx0, g1);
            g1 = ggml_scale(ctx0, g1, hparams.kda_gate_lower_bound);
            cb(g1, "kda_g1", il);

            g1 = ggml_reshape_4d(ctx0, g1, head_dim, n_head, n_seq_tokens, n_seqs);

            // Compute beta (mixing coefficient)
            ggml_tensor * beta = ggml_mul_mat(ctx0, layer.ssm_beta, cur);
            beta = ggml_reshape_4d(ctx0, beta, 1, n_head, n_seq_tokens, n_seqs);
            cb(beta, "kda_beta", il);

            beta = ggml_sigmoid(ctx0, beta);

            // Reshape for KDA recurrence
            // {n_embd, n_tokens} -> {n_embd, n_seq_tokens, n_seqs}
            cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], n_seq_tokens, n_seqs);

            // Get SSM state and compute KDA recurrence using ggml_kda_scan
            ggml_tensor * ssm_states_all = mctx_cur->get_s_l(il);
            ggml_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
            state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head, n_seqs);

            const float eps_norm = hparams.f_norm_rms_eps;

            Qcur = ggml_l2_norm(ctx0, Qcur, eps_norm);
            Kcur = ggml_l2_norm(ctx0, Kcur, eps_norm);

            // Choose between build_delta_net_chunking and build_delta_net_recurrent based on n_tokens
            auto attn_out = build_delta_net(Qcur, Kcur, Vcur, g1, beta, state, il);

            ggml_tensor * output = ggml_cont(ctx0, attn_out.first);
            ggml_tensor * new_state = attn_out.second;
            cb(output, "attn_output", il);
            cb(new_state, "new_state", il);

            // Update the recurrent states
            ggml_build_forward_expand(gf,
                                     ggml_cpy(ctx0, new_state,
                                              ggml_view_1d(ctx0, ssm_states_all, hparams.n_embd_s() * n_seqs,
                                                           kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

            // Output gate. K3 sets use_full_rank_gate, so this is a single projection where
            // Kimi-Linear used a low-rank g_a/g_b pair.
            ggml_tensor * cur_2d = ggml_reshape_2d(ctx0, cur, cur->ne[0], n_seq_tokens * n_seqs);
            ggml_tensor * g2 = ggml_mul_mat(ctx0, layer.wqkv_gate, cur_2d);
            cb(g2, "kda_gate", il);
            g2 = ggml_reshape_3d(ctx0, g2, head_dim, n_head, n_seq_tokens * n_seqs);

            // Apply o_norm with sigmoid gating
            // Note: Kimi model uses sigmoid gating, not SiLU (despite FusedRMSNormGated default being swish)
            // Formula: output = RMSNorm(x) * sigmoid(g)
            ggml_tensor * attn_out_final = ggml_reshape_3d(ctx0, output, head_dim, n_head,  n_seq_tokens * n_seqs);
            ggml_tensor * normed = build_norm(attn_out_final, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
            cb(normed, "kda_normed", il);
            ggml_tensor * gate = ggml_sigmoid(ctx0, g2);
            ggml_tensor * gated = ggml_mul(ctx0, normed, gate);

            // Output projection
            gated = ggml_cont_2d(ctx0, gated, d_inner, n_tokens);
            cur = ggml_mul_mat(ctx0, layer.wo, gated);
            cb(cur, "kda_out", il);

        } else {
            // === MLA Layer (Multi-head Latent Attention) without KV Cache ===
            // Reference: vLLM mla.py
            // Step 1: Q projection and reshape
            // vLLM Kimi: q = q_proj(hidden_states), then view as [n_tokens, n_head, qk_head_dim]
            // Note: Kimi MLA does NOT use RoPE (rotary_emb=None in vLLM)
            // K3 compresses Q through a LoRA pair (q_lora_rank = 1536); Kimi-Linear's config
            // left it uncompressed, so this branch has to follow whichever tensors exist.
            ggml_tensor * Qcur = nullptr;
            if (layer.wq_a) {
                ggml_tensor * q_a = ggml_mul_mat(ctx0, layer.wq_a, cur);
                q_a = build_norm(q_a, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
                Qcur = ggml_mul_mat(ctx0, layer.wq_b, q_a);
            } else {
                Qcur = ggml_mul_mat(ctx0, layer.wq, cur);
            }

            // Step 2: KV compression
            // kv_cmpr_pe = kv_a_proj_with_mqa(hidden_states) -> [kv_lora_rank + qk_rope_head_dim, n_tokens]
            ggml_tensor * kv_cmpr_pe = ggml_mul_mat(ctx0, layer.wkv_a_mqa, cur);

            // Split: kv_cmpr = kv_lora[:kv_lora_rank], k_pe = kv_lora[kv_lora_rank:]
            ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
            ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
            // Note: Kimi MLA does NOT apply RoPE (rotary_emb=None in vLLM)
            // k_pe is used directly without RoPE
            // Normalize kv_c
            kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

            if (layer.wk_b && layer.wv_b) { // MLA KV cache enabled
                // extract q_nope
                ggml_tensor * q_nope =
                    ggml_view_3d(ctx0, Qcur, n_embd_head_qk_nope, n_head, n_tokens, ggml_row_size(Qcur->type, n_embd_head_k_mla),
                                 ggml_row_size(Qcur->type, n_embd_head_k_mla) * n_head, 0);
                cb(q_nope, "q_nope", il);

                // and {n_embd_head_qk_rope, n_head, n_tokens}
                ggml_tensor * q_pe = ggml_view_3d(
                    ctx0, Qcur, n_embd_head_qk_rope, n_head, n_tokens, ggml_row_size(Qcur->type, n_embd_head_k_mla),
                    ggml_row_size(Qcur->type, n_embd_head_k_mla) * n_head, ggml_row_size(Qcur->type, n_embd_head_qk_nope));
                cb(q_pe, "q_pe", il);

                // {n_embd_head_qk_nope, n_tokens, n_head}
                q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
                cb(q_nope, "q_nope_perm", il);

                // {n_embd_head_qk_nope, kv_lora_rank, n_head} x {n_embd_head_qk_nope, n_tokens, n_head}
                ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
                cb(q_nope_absorbed, "q_nope_absorbed", il);

                // {kv_lora_rank, n_head, n_tokens}
                q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
                cb(q_nope_absorbed, "q_nope_absorbed_perm", il);

                // {n_embd_head_qk_rope + kv_lora_rank, n_head, n_tokens}
                // note: rope must go first for in-place context shifting in build_rope_shift()
                Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
                cb(Qcur, "Qcur", il);

                kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
                cb(kv_cmpr, "kv_cmpr_reshape", il);

                // {n_embd_head_qk_rope + kv_lora_rank, 1, n_tokens}
                ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
                cb(Kcur, "Kcur", il);

                // {kv_lora_rank, 1, n_tokens}
                ggml_tensor * Vcur = kv_cmpr;
                cb(Vcur, "Vcur", il);

                cur = build_attn(inp_attn_k, layer.wo, NULL, layer.wo_s, Qcur, Kcur, Vcur, nullptr, nullptr, layer.wv_b, kq_scale_mla, il);
                cb(cur, "mla_out", il);
            } else { // MLA KV cache disabled. Fall back to MHA KV cache.
                Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_k_mla, n_head, n_tokens);
                cb(Qcur, "mla_Q", il);
                // KV decompression: kv = kv_b_proj(kv_c_normed)
                ggml_tensor * kv = ggml_mul_mat(ctx0, layer.wkv_b, kv_cmpr);
                const int64_t kv_per_head = n_embd_head_qk_nope + n_embd_head_v_mla;

                // Split kv into k_nope and v
                ggml_tensor * k_nope = ggml_view_3d(ctx0, kv, n_embd_head_qk_nope, n_head, n_tokens,
                    ggml_row_size(kv->type, kv_per_head),
                    ggml_row_size(kv->type, kv_per_head * n_head), 0);
                ggml_tensor * Vcur = ggml_view_3d(ctx0, kv, n_embd_head_v_mla, n_head, n_tokens,
                    ggml_row_size(kv->type, kv_per_head),
                    ggml_row_size(kv->type, kv_per_head * n_head),
                    ggml_row_size(kv->type, n_embd_head_qk_nope));
                Vcur = ggml_cont(ctx0, Vcur);
                cb(Vcur, "mla_V", il);

                // Concatenate k_nope + k_pe (broadcast k_pe to all heads)
                // K = [k_nope, k_pe] where k_nope is [qk_nope_head_dim, n_head, n_tokens]
                // and k_pe is [qk_rope_head_dim, 1, n_tokens] broadcast to all heads
                // Need to broadcast k_pe from [qk_rope, 1, n_tokens] to [qk_rope, n_head, n_tokens]
                ggml_tensor * k_pe_target = ggml_new_tensor_3d(ctx0, k_pe->type, n_embd_head_qk_rope, n_head, n_tokens);
                ggml_tensor * k_pe_repeated = ggml_repeat(ctx0, k_pe, k_pe_target);
                ggml_tensor * Kcur = ggml_concat(ctx0, k_pe_repeated, k_nope, 0);
                cb(Kcur, "mla_K", il);

                // Direct softmax attention (with MHA KV cache)
                // Use build_attn with inp_attn for proper mask handling
                cur = build_attn(inp_attn_kv, layer.wo, NULL, layer.wo_s, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale_mla, il);
                cb(cur, "mla_out", il);
            }
        }

        // On last layer, select only the output tokens
        if (il == n_layer - 1 && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            if (prefix_sum) {
                prefix_sum = ggml_get_rows(ctx0, prefix_sum, inp_out_ids);
            }
            // the checkpoints feed the final mixture, so they have to be narrowed too
            for (auto & t : block_residual) {
                t = ggml_get_rows(ctx0, t, inp_out_ids);
            }
        }

        // Accumulate into prefix_sum (or start a new accumulation if it was just reset)
        prefix_sum = (prefix_sum == nullptr) ? cur : ggml_add(ctx0, prefix_sum, cur);
        cb(prefix_sum, "prefix_sum_attn", il);

        ggml_tensor * ffn_inp = prefix_sum;
        if (res_block > 0) {
            ffn_inp = build_attn_res(prefix_sum, block_residual,
                                     layer.ffn_res_norm, layer.ffn_res_proj, il, "ares_ffn");
        }
        cb(ffn_inp, "ffn_inp", il);

        // FFN Norm
        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            // Dense FFN layer — SiTU-GLU, not SwiGLU
            cur = build_situ_ffn(cur, layer.ffn_up, layer.ffn_gate, layer.ffn_down, il);
            cb(cur, "ffn_out", il);
        } else {
            // MoE layer
            // Kimi uses moe_renormalize=True and routed_scaling_factor (stored as expert_weights_scale) = 2.446
            // LatentMoE: routing is decided in hidden space, but the experts themselves run in
            // a narrower latent space. W-down projects in, the experts compute there, W-up
            // projects back — which is why the expert tensors are latent-sized, not n_embd-sized.
            // The router reads hidden space while the experts live in latent space, so the
            // logits have to be computed here and handed in — build_moe_ffn would otherwise
            // apply ffn_gate_inp to the latent tensor and the dimensions would not line up.
            ggml_tensor * router_logits = build_lora_mm(layer.ffn_gate_inp, cur);
            cb(router_logits, "ffn_moe_logits", il);

            ggml_tensor * latent = ggml_mul_mat(ctx0, layer.ffn_latent_down, cur);
            if (layer.ffn_latent_norm) {
                latent = build_norm(latent, layer.ffn_latent_norm, NULL, LLM_NORM_RMS, il);
            }
            cb(latent, "ffn_latent_in", il);

            ggml_tensor * moe_latent = build_moe_ffn(latent,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                hparams.n_expert,
                hparams.n_expert_used,
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                router_logits);
            cb(moe_latent, "ffn_moe_latent", il);

            ggml_tensor * moe_out = ggml_mul_mat(ctx0, layer.ffn_latent_up, moe_latent);
            cb(moe_out, "ffn_moe_out", il);

            // Shared expert
            {
                ggml_tensor * ffn_shexp = build_situ_ffn(cur,
                        layer.ffn_up_shexp, layer.ffn_gate_shexp, layer.ffn_down_shexp, il);
                cb(ffn_shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(cur, "ffn_out", il);
            }
        }
        prefix_sum = (prefix_sum == nullptr) ? cur : ggml_add(ctx0, prefix_sum, cur);
        cur = prefix_sum;

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    // One last mixture over every checkpoint, before the final norm
    if (res_block > 0) {
        cur = build_attn_res(cur, block_residual,
                             model.output_attn_res_norm, model.output_attn_res_proj, -1, "ares_out");
    }

    // Final Norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // Output
    cur = ggml_mul_mat(ctx0, model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
