#include "model_qwen35moe.hpp"

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ornith {

namespace {

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x) {
    return x > 20.0f ? x : std::log1pf(std::exp(x));
}

void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
    float32x4_t sum4 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        sum4 = vfmaq_f32(sum4, v, v);
    }
    float ss = vaddvq_f32(sum4);
    for (; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(y + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
    for (; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void apply_partial_neox_rope(float* vec, int n_heads, int head_dim, int n_rot, int32_t pos, float freq_base) {
    const int half = n_rot / 2;
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));

    // Precompute cos/sin for the 32 rotated pairs once
    float cos_tab[64];
    float sin_tab[64];
    float freq = 1.0f;
    for (int ic = 0; ic < half; ++ic) {
        const float theta = static_cast<float>(pos) * freq;
        cos_tab[ic] = std::cos(theta);
        sin_tab[ic] = std::sin(theta);
        freq *= theta_scale;
    }

    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + h * head_dim;
        for (int ic = 0; ic < half; ++ic) {
            const float x0 = vh[ic];
            const float x1 = vh[ic + half];
            const float c = cos_tab[ic];
            const float s = sin_tab[ic];
            vh[ic]        = x0 * c - x1 * s;
            vh[ic + half] = x0 * s + x1 * c;
        }
    }
}

} // namespace

void Qwen35MoeState::init(const ModelParams& p, int32_t init_kv_cap, int32_t max_ctx_in) {
    max_ctx = max_ctx_in;
    n_head_kv = static_cast<int32_t>(p.n_head_kv);
    head_dim = static_cast<int32_t>(p.n_embd_head_k);

    uint32_t n_ssm = 0, n_attn = 0;
    for (uint32_t il = 0; il < p.n_layer; ++il) {
        if (p.is_recurrent(il)) ++n_ssm;
        else ++n_attn;
    }

    delta.resize(n_ssm);
    const size_t conv_elems = static_cast<size_t>((p.ssm_d_conv - 1) * (p.ssm_d_state * p.ssm_n_group * 2 + p.ssm_d_inner));
    const size_t ssm_elems  = static_cast<size_t>(p.ssm_dt_rank * p.ssm_d_state * p.ssm_d_state);
    for (auto& d : delta) {
        d.conv_state.assign(conv_elems, 0.0f);
        d.ssm_state.assign(ssm_elems, 0.0f);
    }

    kv.resize(n_attn);
    const int32_t cap = std::min(init_kv_cap, max_ctx);
    const size_t blocks_per_tok = static_cast<size_t>(n_head_kv * (head_dim / QK6_0));
    for (auto& kvc : kv) {
        kvc.capacity = cap;
        kvc.k_cache.resize(static_cast<size_t>(cap) * blocks_per_tok);
        kvc.v_cache.resize(static_cast<size_t>(cap) * blocks_per_tok);
    }

    n_past = 0;
    cached_tokens.clear();
    checkpoints.clear();
}

void Qwen35MoeState::reset() {
    for (auto& d : delta) {
        std::fill(d.conv_state.begin(), d.conv_state.end(), 0.0f);
        std::fill(d.ssm_state.begin(), d.ssm_state.end(), 0.0f);
    }
    n_past = 0;
    cached_tokens.clear();
    checkpoints.clear();
}

void Qwen35MoeState::ensure_kv_capacity(int32_t needed_len) {
    if (kv.empty() || needed_len <= kv[0].capacity) return;
    int32_t new_cap = kv[0].capacity;
    while (new_cap < needed_len) {
        new_cap = std::min(max_ctx, new_cap * 2);
        if (new_cap == kv[0].capacity) break;
    }
    if (new_cap < needed_len) new_cap = needed_len;
    const size_t blocks_per_tok = static_cast<size_t>(n_head_kv * (head_dim / QK6_0));
    for (auto& kvc : kv) {
        kvc.k_cache.resize(static_cast<size_t>(new_cap) * blocks_per_tok);
        kvc.v_cache.resize(static_cast<size_t>(new_cap) * blocks_per_tok);
        kvc.capacity = new_cap;
    }
}

void Qwen35MoeState::save_checkpoint(const std::vector<int32_t>& prompt_tokens) {
    if (max_checkpoints <= 0 || n_past <= 0) return;
    // Avoid duplicate checkpoint at same n_past
    for (const auto& ck : checkpoints) {
        if (ck.n_past == n_past && ck.tokens == prompt_tokens) return;
    }
    CheckpointSnapshot snap;
    snap.n_past = n_past;
    snap.tokens = prompt_tokens;
    snap.delta_states = delta;
    if (static_cast<int32_t>(checkpoints.size()) >= max_checkpoints) {
        checkpoints.erase(checkpoints.begin());
    }
    checkpoints.push_back(std::move(snap));
}

int32_t Qwen35MoeState::match_prefix_and_restore(const std::vector<int32_t>& tokens) {
    // 1. Exact/prefix match with current live state
    size_t lcp_live = 0;
    const size_t min_live = std::min(cached_tokens.size(), tokens.size());
    while (lcp_live < min_live && cached_tokens[lcp_live] == tokens[lcp_live]) {
        ++lcp_live;
    }
    // If the live state is a strict prefix of new tokens (not equal, or equal minus last token to recompute logits),
    // notice we must leave at least 1 token to evaluate so logits get produced!
    if (lcp_live == cached_tokens.size() && lcp_live > 0) {
        if (lcp_live == tokens.size()) {
            // Check if a checkpoint exists at tokens.size() - 1; otherwise replay from checkpoint or 0
            lcp_live = tokens.size() - 1;
        }
        if (lcp_live == cached_tokens.size()) {
            return static_cast<int32_t>(lcp_live);
        }
    }

    // 2. Otherwise find deepest checkpoint whose tokens are a strict prefix of `tokens` (leaving >= 1 token to eval)
    int best_idx = -1;
    int32_t best_len = 0;
    for (int i = 0; i < static_cast<int>(checkpoints.size()); ++i) {
        const auto& ck = checkpoints[i];
        if (ck.tokens.size() < tokens.size() &&
            std::equal(ck.tokens.begin(), ck.tokens.end(), tokens.begin())) {
            if (static_cast<int32_t>(ck.tokens.size()) > best_len) {
                best_len = static_cast<int32_t>(ck.tokens.size());
                best_idx = i;
            }
        }
    }
    if (best_idx >= 0) {
        delta = checkpoints[best_idx].delta_states;
        n_past = checkpoints[best_idx].n_past;
        cached_tokens = checkpoints[best_idx].tokens;
        // Drop any checkpoints deeper than restored n_past because in-place KV writes will overwrite them.
        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(),
                           [&](const CheckpointSnapshot& ck) { return ck.n_past > n_past; }),
            checkpoints.end());
        return n_past;
    }

    reset();
    return 0;
}

bool Qwen35MoeModel::load(const std::string& gguf_path, bool warm_hot, bool pin_hot, int prefetch_threads) {
    if (!gguf_.load(gguf_path, warm_hot, pin_hot)) {
        return false;
    }

    token_embd_  = &gguf_.require("token_embd.weight");
    output_norm_ = &gguf_.require("output_norm.weight");
    output_      = &gguf_.require("output.weight");

    const auto& p = gguf_.params();
    layers_.resize(p.n_layer);
    layer_sub_idx_.resize(p.n_layer);

    int ssm_idx = 0, attn_idx = 0;
    for (uint32_t il = 0; il < p.n_layer; ++il) {
        LayerWeights& lw = layers_[il];
        const std::string pfx = "blk." + std::to_string(il) + ".";
        lw.is_recurrent = p.is_recurrent(il);
        lw.attn_norm = &gguf_.require(pfx + "attn_norm.weight");
        lw.post_attention_norm = &gguf_.require(pfx + "post_attention_norm.weight");

        if (lw.is_recurrent) {
            layer_sub_idx_[il] = ssm_idx++;
            lw.attn_qkv    = &gguf_.require(pfx + "attn_qkv.weight");
            lw.attn_gate   = &gguf_.require(pfx + "attn_gate.weight");
            lw.ssm_alpha   = &gguf_.require(pfx + "ssm_alpha.weight");
            lw.ssm_beta    = &gguf_.require(pfx + "ssm_beta.weight");
            lw.ssm_conv1d  = &gguf_.require(pfx + "ssm_conv1d.weight");
            lw.ssm_dt_bias = &gguf_.require(pfx + "ssm_dt.bias");
            lw.ssm_a       = &gguf_.require(pfx + "ssm_a");
            lw.ssm_norm    = &gguf_.require(pfx + "ssm_norm.weight");
            lw.ssm_out     = &gguf_.require(pfx + "ssm_out.weight");
        } else {
            layer_sub_idx_[il] = attn_idx++;
            lw.attn_q      = &gguf_.require(pfx + "attn_q.weight");
            lw.attn_k      = &gguf_.require(pfx + "attn_k.weight");
            lw.attn_v      = &gguf_.require(pfx + "attn_v.weight");
            lw.attn_output = &gguf_.require(pfx + "attn_output.weight");
            lw.attn_q_norm = &gguf_.require(pfx + "attn_q_norm.weight");
            lw.attn_k_norm = &gguf_.require(pfx + "attn_k_norm.weight");
        }

        lw.ffn_gate_inp       = &gguf_.require(pfx + "ffn_gate_inp.weight");
        lw.ffn_gate_exps      = &gguf_.require(pfx + "ffn_gate_exps.weight");
        lw.ffn_up_exps        = &gguf_.require(pfx + "ffn_up_exps.weight");
        lw.ffn_down_exps      = &gguf_.require(pfx + "ffn_down_exps.weight");
        lw.ffn_gate_inp_shexp = &gguf_.require(pfx + "ffn_gate_inp_shexp.weight");
        lw.ffn_gate_shexp     = &gguf_.require(pfx + "ffn_gate_shexp.weight");
        lw.ffn_up_shexp       = &gguf_.require(pfx + "ffn_up_shexp.weight");
        lw.ffn_down_shexp     = &gguf_.require(pfx + "ffn_down_shexp.weight");
    }

    prefetcher_.start(prefetch_threads);
    return true;
}

void Qwen35MoeModel::run_deltanet_layer(M4ThreadPool& pool, const LayerWeights& lw, DeltaState& ds,
                                          const float* x_in, float* x_out, int32_t n_tokens) {
    const auto& p = gguf_.params();
    const int n_embd     = static_cast<int>(p.n_embd);       // 2048
    const int head_k_dim = static_cast<int>(p.ssm_d_state);  // 128
    const int num_k_h    = static_cast<int>(p.ssm_n_group);  // 16
    const int num_v_h    = static_cast<int>(p.ssm_dt_rank);  // 32
    const int head_v_dim = static_cast<int>(p.ssm_d_inner) / num_v_h; // 128
    const int conv_dim   = head_k_dim * num_k_h * 2 + head_v_dim * num_v_h; // 8192
    const int d_conv_m1  = static_cast<int>(p.ssm_d_conv) - 1; // 3
    const int z_dim      = head_v_dim * num_v_h; // 4096
    const int gqa_ratio  = num_v_h / num_k_h;    // 2

    normed_.resize(static_cast<size_t>(n_tokens) * n_embd);
    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_embd / QK_K));
    const float* anorm_w = static_cast<const float*>(lw.attn_norm->data);

    if (n_tokens == 1) {
        rms_norm(x_in, anorm_w, normed_.data(), n_embd, p.rms_eps);
        quantize_row_q8_K(normed_.data(), x_q8_buf_.data(), n_embd);
    } else {
        pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                rms_norm(x_in + t * n_embd, anorm_w, normed_.data() + t * n_embd, n_embd, p.rms_eps);
                quantize_row_q8_K(normed_.data() + t * n_embd, x_q8_buf_.data() + t * (n_embd / QK_K), n_embd);
            }
        });
    }

    qkv_buf_.resize(static_cast<size_t>(n_tokens) * conv_dim);
    z_buf_.resize(static_cast<size_t>(n_tokens) * z_dim);
    alpha_buf_.resize(static_cast<size_t>(n_tokens) * num_v_h);
    beta_buf_.resize(static_cast<size_t>(n_tokens) * num_v_h);

    if (n_tokens == 1) {
        MatVecTarget targets[4] = {
            {lw.attn_qkv,  qkv_buf_.data()},
            {lw.attn_gate, z_buf_.data()},
            {lw.ssm_alpha, alpha_buf_.data()},
            {lw.ssm_beta,  beta_buf_.data()},
        };
        matvec_multi_quant(pool, targets, 4, x_q8_buf_.data(), normed_.data());
    } else {
        matmul_quant(pool, *lw.attn_qkv,  normed_.data(), x_q8_buf_.data(), qkv_buf_.data(),   n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.attn_gate, normed_.data(), x_q8_buf_.data(), z_buf_.data(),     n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.ssm_alpha, normed_.data(), x_q8_buf_.data(), alpha_buf_.data(), n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.ssm_beta,  normed_.data(), x_q8_buf_.data(), beta_buf_.data(),  n_tokens, scratch_gemm_);
    }

    const float* conv_w = static_cast<const float*>(lw.ssm_conv1d->data);
    const float* dt_b   = static_cast<const float*>(lw.ssm_dt_bias->data);
    const float* ssm_a  = static_cast<const float*>(lw.ssm_a->data);

    conv_out_.resize(static_cast<size_t>(n_tokens) * conv_dim);

    // Causal Conv1d + SiLU across all 8192 channels in parallel
    pool.parallel_for(conv_dim, 64, [&](int, int64_t c0, int64_t c1) {
        for (int64_t ch = c0; ch < c1; ++ch) {
            float* cs = ds.conv_state.data() + ch * d_conv_m1;
            const float* cw = conv_w + ch * 4;
            float s0 = cs[0], s1 = cs[1], s2 = cs[2];
            for (int32_t t = 0; t < n_tokens; ++t) {
                const float x_cur = qkv_buf_[t * conv_dim + ch];
                const float acc = s0 * cw[0] + s1 * cw[1] + s2 * cw[2] + x_cur * cw[3];
                conv_out_[t * conv_dim + ch] = silu_f32(acc);
                s0 = s1;
                s1 = s2;
                s2 = x_cur;
            }
            cs[0] = s0; cs[1] = s1; cs[2] = s2;
        }
    });

    // DeltaNet recurrence across the 32 independent value heads in parallel
    dn_out_.resize(static_cast<size_t>(n_tokens) * z_dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_k_dim));
    const float eps_l2 = 1e-12f;

    pool.parallel_for(num_v_h, 1, [&](int, int64_t h0, int64_t h1) {
        float v_new[128];
        float v_prime[128];
        float out_val[128];

        for (int64_t h = h0; h < h1; ++h) {
            // repeat_type = 1 (when ssm_beta_alpha is separate): head_idx_kq = head_idx % num_k_h
            const int64_t hk = h % num_k_h;
            float* S = ds.ssm_state.data() + h * head_v_dim * head_v_dim;

            for (int32_t t = 0; t < n_tokens; ++t) {
                const float* row = conv_out_.data() + t * conv_dim;
                const float* q_t = row + hk * head_k_dim;
                const float* k_t = row + num_k_h * head_k_dim + hk * head_k_dim;
                const float* v_t = row + 2 * num_k_h * head_k_dim + h * head_v_dim;

                const float g_val    = softplus_f32(alpha_buf_[t * num_v_h + h] + dt_b[h]) * ssm_a[h];
                const float beta_val = sigmoid_f32(beta_buf_[t * num_v_h + h]);
                const float decay    = std::exp(std::min(g_val, 50.0f));

                float32x4_t v_qsq = vdupq_n_f32(0.0f);
                float32x4_t v_ksq = vdupq_n_f32(0.0f);
                float32x4_t v_kq  = vdupq_n_f32(0.0f);
                for (int i = 0; i < head_k_dim; i += 4) {
                    const float32x4_t vq4 = vld1q_f32(q_t + i);
                    const float32x4_t vk4 = vld1q_f32(k_t + i);
                    v_qsq = vfmaq_f32(v_qsq, vq4, vq4);
                    v_ksq = vfmaq_f32(v_ksq, vk4, vk4);
                    v_kq  = vfmaq_f32(v_kq,  vk4, vq4);
                }
                const float q_inv = 1.0f / std::sqrt(vaddvq_f32(v_qsq) + eps_l2);
                const float k_inv = 1.0f / std::sqrt(vaddvq_f32(v_ksq) + eps_l2);
                const float attn_score = vaddvq_f32(v_kq) * (k_inv * q_inv * scale);

                // S is stored [row + col * head_v_dim], so iterating col outer -> contiguous vector ops on row!
                std::memset(v_prime, 0, sizeof(v_prime));
                std::memset(out_val, 0, sizeof(out_val));
                for (int col = 0; col < head_k_dim; ++col) {
                    const float32x4_t vk = vdupq_n_f32(k_t[col]);
                    const float32x4_t vq = vdupq_n_f32(q_t[col]);
                    const float* Scol = S + col * head_v_dim;
                    for (int r = 0; r < head_v_dim; r += 4) {
                        float32x4_t vs = vld1q_f32(Scol + r);
                        vst1q_f32(v_prime + r, vfmaq_f32(vld1q_f32(v_prime + r), vs, vk));
                        vst1q_f32(out_val + r, vfmaq_f32(vld1q_f32(out_val + r), vs, vq));
                    }
                }

                float* out_t = dn_out_.data() + t * z_dim + h * head_v_dim;
                const float k_scale_bd = beta_val * decay * k_inv;
                const float q_scale_d  = decay * q_inv * scale;
                const float32x4_t vbeta = vdupq_n_f32(beta_val);
                const float32x4_t vkbd  = vdupq_n_f32(-k_scale_bd);
                const float32x4_t vqsd  = vdupq_n_f32(q_scale_d);
                const float32x4_t vas   = vdupq_n_f32(attn_score);
                for (int r = 0; r < head_v_dim; r += 4) {
                    const float32x4_t vn = vfmaq_f32(vmulq_f32(vld1q_f32(v_t + r), vbeta), vld1q_f32(v_prime + r), vkbd);
                    vst1q_f32(v_new + r, vn);
                    vst1q_f32(out_t + r, vfmaq_f32(vmulq_f32(vld1q_f32(out_val + r), vqsd), vn, vas));
                }

                const float32x4_t vdec = vdupq_n_f32(decay);
                const float32x4_t vmin = vdupq_n_f32(-1e6f);
                const float32x4_t vmax = vdupq_n_f32(1e6f);
                for (int col = 0; col < head_k_dim; ++col) {
                    const float32x4_t vkn = vdupq_n_f32(k_t[col] * k_inv);
                    float* Scol = S + col * head_v_dim;
                    for (int r = 0; r < head_v_dim; r += 4) {
                        float32x4_t vs = vfmaq_f32(vmulq_f32(vdec, vld1q_f32(Scol + r)),
                                                   vld1q_f32(v_new + r), vkn);
                        vs = vminq_f32(vmaxq_f32(vs, vmin), vmax);
                        vst1q_f32(Scol + r, vs);
                    }
                }
            }
        }
        (void)gqa_ratio;
    });

    // Per-head RMSNorm * SiLU(z)
    const float* ssm_nw = static_cast<const float*>(lw.ssm_norm->data);
    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (z_dim / QK_K));
    if (n_tokens == 1) {
        float* drow = dn_out_.data();
        const float* zrow = z_buf_.data();
        for (int h = 0; h < num_v_h; ++h) {
            float* dh = drow + h * head_v_dim;
            const float* zh = zrow + h * head_v_dim;
            rms_norm(dh, ssm_nw, dh, head_v_dim, p.rms_eps);
            for (int i = 0; i < head_v_dim; ++i) dh[i] *= silu_f32(zh[i]);
        }
        quantize_row_q8_K(drow, x_q8_buf_.data(), z_dim);
    } else {
        pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float* drow = dn_out_.data() + t * z_dim;
                const float* zrow = z_buf_.data() + t * z_dim;
                for (int h = 0; h < num_v_h; ++h) {
                    float* dh = drow + h * head_v_dim;
                    const float* zh = zrow + h * head_v_dim;
                    rms_norm(dh, ssm_nw, dh, head_v_dim, p.rms_eps);
                    for (int i = 0; i < head_v_dim; ++i) dh[i] *= silu_f32(zh[i]);
                }
                quantize_row_q8_K(drow, x_q8_buf_.data() + t * (z_dim / QK_K), z_dim);
            }
        });
    }

    matmul_quant(pool, *lw.ssm_out, dn_out_.data(), x_q8_buf_.data(), x_out, n_tokens, scratch_gemm_);

    const size_t total_elems = static_cast<size_t>(n_tokens) * n_embd;
    if (n_tokens == 1) {
        for (size_t i = 0; i < total_elems; ++i) x_out[i] += x_in[i];
    } else {
        pool.parallel_for(static_cast<int64_t>(total_elems), 1024, [&](int, int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) x_out[i] += x_in[i];
        });
    }
}

void Qwen35MoeModel::run_attention_layer(M4ThreadPool& pool, const LayerWeights& lw, FullKVCache& kv,
                                           const float* x_in, float* x_out, int32_t n_tokens, int32_t pos_start) {
    const auto& p = gguf_.params();
    const int n_embd   = static_cast<int>(p.n_embd);        // 2048
    const int n_head   = static_cast<int>(p.n_head);        // 16
    const int n_kv     = static_cast<int>(p.n_head_kv);     // 2
    const int head_dim = static_cast<int>(p.n_embd_head_k); // 256
    const int q_dim    = n_head * head_dim;                 // 4096
    const int kv_dim   = n_kv * head_dim;                   // 512
    const int gqa_grp  = n_head / n_kv;                     // 8
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    normed_.resize(static_cast<size_t>(n_tokens) * n_embd);
    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_embd / QK_K));
    const float* anorm_w = static_cast<const float*>(lw.attn_norm->data);
    if (n_tokens == 1) {
        rms_norm(x_in, anorm_w, normed_.data(), n_embd, p.rms_eps);
        quantize_row_q8_K(normed_.data(), x_q8_buf_.data(), n_embd);
    } else {
        pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                rms_norm(x_in + t * n_embd, anorm_w, normed_.data() + t * n_embd, n_embd, p.rms_eps);
                quantize_row_q8_K(normed_.data() + t * n_embd, x_q8_buf_.data() + t * (n_embd / QK_K), n_embd);
            }
        });
    }

    qkv_buf_.resize(static_cast<size_t>(n_tokens) * q_dim * 2); // Qaux = 8192
    k_buf_.resize(static_cast<size_t>(n_tokens) * kv_dim);
    v_buf_.resize(static_cast<size_t>(n_tokens) * kv_dim);

    if (n_tokens == 1) {
        MatVecTarget targets[3] = {
            {lw.attn_q, qkv_buf_.data()},
            {lw.attn_k, k_buf_.data()},
            {lw.attn_v, v_buf_.data()},
        };
        matvec_multi_quant(pool, targets, 3, x_q8_buf_.data(), normed_.data());
    } else {
        matmul_quant(pool, *lw.attn_q, normed_.data(), x_q8_buf_.data(), qkv_buf_.data(), n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.attn_k, normed_.data(), x_q8_buf_.data(), k_buf_.data(),   n_tokens, scratch_gemm_);
        matmul_quant(pool, *lw.attn_v, normed_.data(), x_q8_buf_.data(), v_buf_.data(),   n_tokens, scratch_gemm_);
    }

    q_buf_.resize(static_cast<size_t>(n_tokens) * q_dim);
    z_buf_.resize(static_cast<size_t>(n_tokens) * q_dim);

    const float* qn_w = static_cast<const float*>(lw.attn_q_norm->data);
    const float* kn_w = static_cast<const float*>(lw.attn_k_norm->data);
    const size_t blocks_per_head = static_cast<size_t>(head_dim / QK6_0);
    const size_t blocks_per_tok  = static_cast<size_t>(n_kv) * blocks_per_head;

    pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            const float* aux = qkv_buf_.data() + t * q_dim * 2;
            float* q_dst = q_buf_.data() + t * q_dim;
            float* g_dst = z_buf_.data() + t * q_dim;

            for (int h = 0; h < n_head; ++h) {
                const float* src_q = aux + h * 2 * head_dim;
                const float* src_g = src_q + head_dim;
                rms_norm(src_q, qn_w, q_dst + h * head_dim, head_dim, p.rms_eps);
                std::memcpy(g_dst + h * head_dim, src_g, static_cast<size_t>(head_dim) * sizeof(float));
            }

            float* k_dst = k_buf_.data() + t * kv_dim;
            for (int h = 0; h < n_kv; ++h) {
                rms_norm(k_dst + h * head_dim, kn_w, k_dst + h * head_dim, head_dim, p.rms_eps);
            }

            apply_partial_neox_rope(q_dst, n_head, head_dim, static_cast<int>(p.n_rot), pos_start + static_cast<int32_t>(t), p.rope_freq_base);
            apply_partial_neox_rope(k_dst, n_kv,   head_dim, static_cast<int>(p.n_rot), pos_start + static_cast<int32_t>(t), p.rope_freq_base);

            const int32_t pos = pos_start + static_cast<int32_t>(t);
            const float* v_src = v_buf_.data() + t * kv_dim;
            for (int h = 0; h < n_kv; ++h) {
                quantize_row_q6_0(k_dst + h * head_dim,
                                  kv.k_cache.data() + pos * blocks_per_tok + h * blocks_per_head,
                                  head_dim);
                quantize_row_q6_0(v_src + h * head_dim,
                                  kv.v_cache.data() + pos * blocks_per_tok + h * blocks_per_head,
                                  head_dim);
            }
        }
    });

    // GQA-grouped Flash Attention (unpacks each Q6_0 KV row ONCE for all 8 grouped Q heads!)
    auto eval_gqa_range = [&](int h_kv, int32_t kp_begin, int32_t kp_end,
                              const float* const* q_ptrs, int gqa_grp_n,
                              float* const* out_ptrs, float* m_max, float* l_sum) {
        float k_f32[256];
        float v_f32[256];
        for (int32_t kp = kp_begin; kp <= kp_end; ++kp) {
            const BlockQ6_0* k_row = kv.k_cache.data() + kp * blocks_per_tok + h_kv * blocks_per_head;
            const BlockQ6_0* v_row = kv.v_cache.data() + kp * blocks_per_tok + h_kv * blocks_per_head;
            dequant_row_q6_0(k_row, k_f32, head_dim);
            dequant_row_q6_0(v_row, v_f32, head_dim);
            for (int g = 0; g < gqa_grp_n; ++g) {
                const float s = vec_dot_f32(q_ptrs[g], k_f32, head_dim) * kq_scale;
                float* og = out_ptrs[g];
                if (s > m_max[g]) {
                    const float corr = (m_max[g] == -INFINITY) ? 0.0f : std::exp(m_max[g] - s);
                    l_sum[g] = l_sum[g] * corr + 1.0f;
                    m_max[g] = s;
                    const float32x4_t vc = vdupq_n_f32(corr);
                    for (int d = 0; d < head_dim; d += 4) {
                        const float32x4_t vv = vld1q_f32(v_f32 + d);
                        const float32x4_t vo = vld1q_f32(og + d);
                        vst1q_f32(og + d, (corr == 0.0f) ? vv : vfmaq_f32(vv, vo, vc));
                    }
                } else {
                    const float w = std::exp(s - m_max[g]);
                    l_sum[g] += w;
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (int d = 0; d < head_dim; d += 4) {
                        vst1q_f32(og + d, vfmaq_f32(vld1q_f32(og + d), vld1q_f32(v_f32 + d), vw));
                    }
                }
            }
        }
    };

    attn_out_.resize(static_cast<size_t>(n_tokens) * q_dim);
    if (n_tokens == 1 && pos_start >= 256) {
        // Flash-Decoding for long contexts: split KV across 4 chunks per KV head (8 parallel workers!)
        constexpr int kSplits = 4;
        const int32_t total_kv = pos_start + 1;
        attn_split_m_.assign(static_cast<size_t>(n_head) * kSplits, -INFINITY);
        attn_split_l_.assign(static_cast<size_t>(n_head) * kSplits, 0.0f);
        attn_split_o_.assign(static_cast<size_t>(n_head) * kSplits * head_dim, 0.0f);

        pool.parallel_for(static_cast<int64_t>(n_kv) * kSplits, 1, [&](int, int64_t t0, int64_t t1) {
            const float* q_ptrs[16];
            float* out_ptrs[16];
            float m_max[16], l_sum[16];
            for (int64_t task = t0; task < t1; ++task) {
                const int h_kv = static_cast<int>(task / kSplits);
                const int sp   = static_cast<int>(task % kSplits);
                const int32_t kp0 = (total_kv * sp) / kSplits;
                const int32_t kp1 = (total_kv * (sp + 1)) / kSplits - 1;
                if (kp0 > kp1) continue;
                for (int g = 0; g < gqa_grp; ++g) {
                    const int h = h_kv * gqa_grp + g;
                    q_ptrs[g]   = q_buf_.data() + h * head_dim;
                    out_ptrs[g] = attn_split_o_.data() + (static_cast<size_t>(h) * kSplits + sp) * head_dim;
                    m_max[g] = -INFINITY;
                    l_sum[g] = 0.0f;
                }
                eval_gqa_range(h_kv, kp0, kp1, q_ptrs, gqa_grp, out_ptrs, m_max, l_sum);
                for (int g = 0; g < gqa_grp; ++g) {
                    const int h = h_kv * gqa_grp + g;
                    attn_split_m_[h * kSplits + sp] = m_max[g];
                    attn_split_l_[h * kSplits + sp] = l_sum[g];
                }
            }
        });

        pool.parallel_for(n_head, 1, [&](int, int64_t h0, int64_t h1) {
            for (int64_t h = h0; h < h1; ++h) {
                float gm = -INFINITY;
                for (int sp = 0; sp < kSplits; ++sp) gm = std::max(gm, attn_split_m_[h * kSplits + sp]);
                float* out = attn_out_.data() + h * head_dim;
                const float* gvec = z_buf_.data() + h * head_dim;
                std::memset(out, 0, static_cast<size_t>(head_dim) * sizeof(float));
                float gl = 0.0f;
                for (int sp = 0; sp < kSplits; ++sp) {
                    const float ls = attn_split_l_[h * kSplits + sp];
                    if (ls <= 0.0f) continue;
                    const float alpha = std::exp(attn_split_m_[h * kSplits + sp] - gm);
                    gl += ls * alpha;
                    const float* part = attn_split_o_.data() + (static_cast<size_t>(h) * kSplits + sp) * head_dim;
                    const float32x4_t va = vdupq_n_f32(alpha);
                    for (int d = 0; d < head_dim; d += 4) {
                        vst1q_f32(out + d, vfmaq_f32(vld1q_f32(out + d), vld1q_f32(part + d), va));
                    }
                }
                const float inv_l = 1.0f / gl;
                for (int d = 0; d < head_dim; ++d) {
                    out[d] = (out[d] * inv_l) * sigmoid_f32(gvec[d]);
                }
            }
        });
    } else {
        const int64_t total_tkv = static_cast<int64_t>(n_tokens) * n_kv;
        pool.parallel_for(total_tkv, 1, [&](int, int64_t idx0, int64_t idx1) {
            const float* q_ptrs[16];
            float* out_ptrs[16];
            float m_max[16], l_sum[16];
            for (int64_t idx = idx0; idx < idx1; ++idx) {
                const int32_t t    = static_cast<int32_t>(idx / n_kv);
                const int h_kv     = static_cast<int>(idx % n_kv);
                const int32_t max_pos = pos_start + t;
                for (int g = 0; g < gqa_grp; ++g) {
                    const int h = h_kv * gqa_grp + g;
                    q_ptrs[g]   = q_buf_.data() + t * q_dim + h * head_dim;
                    out_ptrs[g] = attn_out_.data() + t * q_dim + h * head_dim;
                    std::memset(out_ptrs[g], 0, static_cast<size_t>(head_dim) * sizeof(float));
                    m_max[g] = -INFINITY;
                    l_sum[g] = 0.0f;
                }
                eval_gqa_range(h_kv, 0, max_pos, q_ptrs, gqa_grp, out_ptrs, m_max, l_sum);
                for (int g = 0; g < gqa_grp; ++g) {
                    const int h = h_kv * gqa_grp + g;
                    const float inv_l = 1.0f / l_sum[g];
                    const float* gv = z_buf_.data() + t * q_dim + h * head_dim;
                    float* og = out_ptrs[g];
                    for (int d = 0; d < head_dim; ++d) {
                        og[d] = (og[d] * inv_l) * sigmoid_f32(gv[d]);
                    }
                }
            }
        });
    }

    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (q_dim / QK_K));
    if (n_tokens == 1) {
        quantize_row_q8_K(attn_out_.data(), x_q8_buf_.data(), q_dim);
    } else {
        pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                quantize_row_q8_K(attn_out_.data() + t * q_dim, x_q8_buf_.data() + t * (q_dim / QK_K), q_dim);
            }
        });
    }

    matmul_quant(pool, *lw.attn_output, attn_out_.data(), x_q8_buf_.data(), x_out, n_tokens, scratch_gemm_);

    const size_t total_elems = static_cast<size_t>(n_tokens) * n_embd;
    if (n_tokens == 1) {
        for (size_t i = 0; i < total_elems; ++i) x_out[i] += x_in[i];
    } else {
        pool.parallel_for(static_cast<int64_t>(total_elems), 1024, [&](int, int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) x_out[i] += x_in[i];
        });
    }
}

void Qwen35MoeModel::run_moe_layer(M4ThreadPool& pool, int layer_idx, const LayerWeights& lw,
                                     const float* x_in, float* x_out, int32_t n_tokens) {
    (void)layer_idx;
    const auto& p = gguf_.params();
    const int n_embd   = static_cast<int>(p.n_embd);        // 2048
    const int n_exp    = static_cast<int>(p.n_expert);      // 256
    const int n_used   = static_cast<int>(p.n_expert_used); // 8
    const int n_ff_exp = static_cast<int>(p.n_ff_exp);      // 512
    const int n_ff_sh  = static_cast<int>(p.n_ff_shexp);    // 512

    normed_.resize(static_cast<size_t>(n_tokens) * n_embd);
    x_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_embd / QK_K));
    const float* fnorm_w = static_cast<const float*>(lw.post_attention_norm->data);
    if (n_tokens == 1) {
        rms_norm(x_in, fnorm_w, normed_.data(), n_embd, p.rms_eps);
        quantize_row_q8_K(normed_.data(), x_q8_buf_.data(), n_embd);
    } else {
        pool.parallel_for(n_tokens, 4, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                rms_norm(x_in + t * n_embd, fnorm_w, normed_.data() + t * n_embd, n_embd, p.rms_eps);
                quantize_row_q8_K(normed_.data() + t * n_embd, x_q8_buf_.data() + t * (n_embd / QK_K), n_embd);
            }
        });
    }

    router_logits_.resize(static_cast<size_t>(n_tokens) * n_exp);
    matmul_quant(pool, *lw.ffn_gate_inp, normed_.data(), nullptr, router_logits_.data(), n_tokens, scratch_gemm_);

    const size_t gate_exp_stride = lw.ffn_gate_exps->nbytes / n_exp;
    const size_t up_exp_stride   = lw.ffn_up_exps->nbytes   / n_exp;
    const size_t down_exp_stride = lw.ffn_down_exps->nbytes / n_exp;
    const int64_t nb_embd = n_embd / QK_K;   // 8
    const int64_t nb_ff   = n_ff_exp / QK_K; // 2

    const uint8_t* gate_base = static_cast<const uint8_t*>(lw.ffn_gate_exps->data);
    const uint8_t* up_base   = static_cast<const uint8_t*>(lw.ffn_up_exps->data);
    const uint8_t* down_base = static_cast<const uint8_t*>(lw.ffn_down_exps->data);

    const size_t gate_row_bytes = gguf_tensor_nbytes(lw.ffn_gate_exps->type, n_embd, 1, 1, 1);
    const size_t up_row_bytes   = gguf_tensor_nbytes(lw.ffn_up_exps->type, n_embd, 1, 1, 1);
    const size_t down_row_bytes = gguf_tensor_nbytes(lw.ffn_down_exps->type, n_ff_exp, 1, 1, 1);
    const uint8_t* sg_base = static_cast<const uint8_t*>(lw.ffn_gate_shexp->data);
    const uint8_t* su_base = static_cast<const uint8_t*>(lw.ffn_up_shexp->data);
    const uint8_t* sd_base = static_cast<const uint8_t*>(lw.ffn_down_shexp->data);
    const size_t sg_rb = gguf_tensor_nbytes(lw.ffn_gate_shexp->type, n_embd, 1, 1, 1);
    const size_t su_rb = gguf_tensor_nbytes(lw.ffn_up_shexp->type,   n_embd, 1, 1, 1);
    const size_t sd_rb = gguf_tensor_nbytes(lw.ffn_down_shexp->type, n_ff_sh, 1, 1, 1);

    if (n_tokens == 1) {
        const float* rl = router_logits_.data();
        float rmax = rl[0];
        for (int e = 1; e < n_exp; ++e) rmax = std::max(rmax, rl[e]);
        float probs[256];
        float psum = 0.0f;
        for (int e = 0; e < n_exp; ++e) {
            probs[e] = std::exp(rl[e] - rmax);
            psum += probs[e];
        }
        const float inv_psum = 1.0f / psum;
        for (int e = 0; e < n_exp; ++e) probs[e] *= inv_psum;

        int top_ids[8];
        float top_w[8];
        int order[256];
        for (int e = 0; e < n_exp; ++e) order[e] = e;
        std::partial_sort(order, order + n_used, order + n_exp, [&](int a, int b) {
            return probs[a] > probs[b];
        });
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            top_ids[k] = order[k];
            top_w[k]   = probs[order[k]];
            wsum += top_w[k];
        }
        const float inv_wsum = 1.0f / wsum;
        for (int k = 0; k < n_used; ++k) top_w[k] *= inv_wsum;

        if (prefetcher_.enabled()) {
            const void* addrs[24];
            size_t lens[24];
            for (int k = 0; k < n_used; ++k) {
                addrs[3 * k + 0] = gate_base + top_ids[k] * gate_exp_stride;
                lens[3 * k + 0]  = gate_exp_stride;
                addrs[3 * k + 1] = up_base + top_ids[k] * up_exp_stride;
                lens[3 * k + 1]  = up_exp_stride;
                addrs[3 * k + 2] = down_base + top_ids[k] * down_exp_stride;
                lens[3 * k + 2]  = down_exp_stride;
            }
            prefetcher_.prefetch_ranges(addrs, lens, 3 * n_used);
        }

        const BlockQ8_K* x_q8 = x_q8_buf_.data();
        const float* x_nrm = normed_.data();

        shexp_gate_buf_.resize(n_ff_sh);
        exp_hidden_.resize(static_cast<size_t>(n_used) * n_ff_exp);
        exp_q8_buf_.resize(static_cast<size_t>(n_used) * nb_ff);
        shexp_q8_buf_.resize(n_ff_sh / QK_K);

        // 4-row-tiled fused pass 1: 4 rows of (gate, up) per tile across all 8 experts + shared expert
        const int64_t n_tiles_exp = (n_ff_exp / 4);
        const int64_t n_tiles_sh  = (n_ff_sh / 4);
        const int64_t total_tiles = static_cast<int64_t>(n_used) * n_tiles_exp + n_tiles_sh;

        pool.parallel_for(total_tiles, 4, [&](int, int64_t ti0, int64_t ti1) {
            float g4[4], u4[4];
            for (int64_t tile = ti0; tile < ti1; ++tile) {
                if (tile < static_cast<int64_t>(n_used) * n_tiles_exp) {
                    const int k = static_cast<int>(tile / n_tiles_exp);
                    const int r = static_cast<int>((tile % n_tiles_exp) * 4);
                    const int e = top_ids[k];
                    dot_4rows_q8(lw.ffn_gate_exps->type, gate_base + e * gate_exp_stride + r * gate_row_bytes, x_q8, n_embd, g4);
                    dot_4rows_q8(lw.ffn_up_exps->type,   up_base   + e * up_exp_stride   + r * up_row_bytes,   x_q8, n_embd, u4);
                    float* dst = exp_hidden_.data() + static_cast<size_t>(k) * n_ff_exp + r;
                    for (int j = 0; j < 4; ++j) dst[j] = silu_f32(g4[j]) * u4[j];
                } else {
                    const int r = static_cast<int>((tile - static_cast<int64_t>(n_used) * n_tiles_exp) * 4);
                    dot_4rows_q8(lw.ffn_gate_shexp->type, sg_base + r * sg_rb, x_q8, n_embd, g4);
                    dot_4rows_q8(lw.ffn_up_shexp->type,   su_base + r * su_rb, x_q8, n_embd, u4);
                    for (int j = 0; j < 4; ++j) shexp_gate_buf_[r + j] = silu_f32(g4[j]) * u4[j];
                }
            }
        });

        for (int k = 0; k < n_used; ++k) {
            quantize_row_q8_K(exp_hidden_.data() + k * n_ff_exp, exp_q8_buf_.data() + k * nb_ff, n_ff_exp);
        }
        quantize_row_q8_K(shexp_gate_buf_.data(), shexp_q8_buf_.data(), n_ff_sh);

        const float shexp_gate_scalar = sigmoid_f32(
            vec_dot_f32(static_cast<const float*>(lw.ffn_gate_inp_shexp->data), x_nrm, n_embd));

        // 4-row-tiled fused pass 2: weighted down_exps across all 8 experts + shared expert + residual
        pool.parallel_for(n_embd / 4, 4, [&](int, int64_t ti0, int64_t ti1) {
            float d4[4];
            for (int64_t tile = ti0; tile < ti1; ++tile) {
                const int64_t r = tile * 4;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < n_used; ++k) {
                    const int e = top_ids[k];
                    dot_4rows_q8(lw.ffn_down_exps->type,
                                 down_base + e * down_exp_stride + r * down_row_bytes,
                                 exp_q8_buf_.data() + k * nb_ff, n_ff_exp, d4);
                    for (int j = 0; j < 4; ++j) acc[j] += top_w[k] * d4[j];
                }
                dot_4rows_q8(lw.ffn_down_shexp->type, sd_base + r * sd_rb, shexp_q8_buf_.data(), n_ff_sh, d4);
                for (int j = 0; j < 4; ++j) {
                    x_out[r + j] = x_in[r + j] + acc[j] + shexp_gate_scalar * d4[j];
                }
            }
        });
        return;
    }

    // Batched Prefill MoE (n_tokens > 1): group tokens by expert_id so each touched expert is loaded ONCE!
    if (static_cast<int>(exp_buckets_.size()) != n_exp) exp_buckets_.resize(n_exp);
    for (int e = 0; e < n_exp; ++e) exp_buckets_[e].clear();
    active_experts_.clear();

    const int64_t total_slots = static_cast<int64_t>(n_tokens) * n_used;
    exp_hidden_.resize(static_cast<size_t>(total_slots) * n_ff_exp);
    exp_q8_buf_.resize(static_cast<size_t>(total_slots) * nb_ff);

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* rl = router_logits_.data() + t * n_exp;
        float rmax = rl[0];
        for (int e = 1; e < n_exp; ++e) rmax = std::max(rmax, rl[e]);
        float probs[256];
        float psum = 0.0f;
        for (int e = 0; e < n_exp; ++e) {
            probs[e] = std::exp(rl[e] - rmax);
            psum += probs[e];
        }
        const float inv_psum = 1.0f / psum;
        for (int e = 0; e < n_exp; ++e) probs[e] *= inv_psum;

        int order[256];
        for (int e = 0; e < n_exp; ++e) order[e] = e;
        std::partial_sort(order, order + n_used, order + n_exp, [&](int a, int b) {
            return probs[a] > probs[b];
        });
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) wsum += probs[order[k]];
        const float inv_wsum = 1.0f / wsum;

        for (int k = 0; k < n_used; ++k) {
            const int e = order[k];
            if (exp_buckets_[e].empty()) active_experts_.push_back(e);
            exp_buckets_[e].push_back({t, probs[e] * inv_wsum, t * n_used + k});
        }
    }

    // Shared expert across all n_tokens using batched matmul (Apple AMX for n_tokens >= 16!)
    shexp_gate_buf_.resize(static_cast<size_t>(n_tokens) * n_ff_sh);
    shexp_up_buf_.resize(static_cast<size_t>(n_tokens) * n_ff_sh);
    shexp_out_buf_.resize(static_cast<size_t>(n_tokens) * n_embd);
    shexp_q8_buf_.resize(static_cast<size_t>(n_tokens) * (n_ff_sh / QK_K));
    matmul_quant(pool, *lw.ffn_gate_shexp, normed_.data(), x_q8_buf_.data(), shexp_gate_buf_.data(), n_tokens, scratch_gemm_);
    matmul_quant(pool, *lw.ffn_up_shexp,   normed_.data(), x_q8_buf_.data(), shexp_up_buf_.data(),   n_tokens, scratch_gemm_);
    for (int32_t t = 0; t < n_tokens; ++t) {
        float* gb = shexp_gate_buf_.data() + t * n_ff_sh;
        const float* ub = shexp_up_buf_.data() + t * n_ff_sh;
        for (int r = 0; r < n_ff_sh; ++r) gb[r] = silu_f32(gb[r]) * ub[r];
        quantize_row_q8_K(gb, shexp_q8_buf_.data() + t * (n_ff_sh / QK_K), n_ff_sh);
    }
    matmul_quant(pool, *lw.ffn_down_shexp, shexp_gate_buf_.data(), shexp_q8_buf_.data(), shexp_out_buf_.data(), n_tokens, scratch_gemm_);

    // Copy residual + gated shared expert into x_out first
    const float* sh_gate_w = static_cast<const float*>(lw.ffn_gate_inp_shexp->data);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float g_sc = sigmoid_f32(vec_dot_f32(sh_gate_w, normed_.data() + t * n_embd, n_embd));
        const float* xin = x_in + t * n_embd;
        const float* sho = shexp_out_buf_.data() + t * n_embd;
        float* xout = x_out + t * n_embd;
        for (int r = 0; r < n_embd; ++r) xout[r] = xin[r] + g_sc * sho[r];
    }

    // Precompute flat per-expert Q8 pointer slices once (zero heap allocations inside worker threads!)
    const int n_act = static_cast<int>(active_experts_.size());
    exp_slice_off_.resize(n_act + 1);
    exp_q8_ptrs_.resize(total_slots);
    int32_t cur_off = 0;
    for (int a = 0; a < n_act; ++a) {
        exp_slice_off_[a] = cur_off;
        const auto& bucket = exp_buckets_[active_experts_[a]];
        for (const auto& item : bucket) {
            exp_q8_ptrs_[cur_off++] = x_q8_buf_.data() + item.tok * nb_embd;
        }
    }
    exp_slice_off_[n_act] = cur_off;

    // Pass 1 (expert-grouped + multi-token block-outer weight unpacking): zero per-tile vector allocs!
    constexpr int kExpTokTile = 64;
    const int64_t n_tiles_exp = n_ff_exp / 4;
    pool.parallel_for(static_cast<int64_t>(n_act) * n_tiles_exp, 2, [&](int, int64_t ti0, int64_t ti1) {
        float g_out[kExpTokTile * 4];
        float u_out[kExpTokTile * 4];
        for (int64_t tile = ti0; tile < ti1; ++tile) {
            const int a = static_cast<int>(tile / n_tiles_exp);
            const int e = active_experts_[a];
            const int r = static_cast<int>((tile % n_tiles_exp) * 4);
            const auto& bucket = exp_buckets_[e];
            const int nbk = static_cast<int>(bucket.size());
            const BlockQ8_K* const* q8_slice = exp_q8_ptrs_.data() + exp_slice_off_[a];
            const uint8_t* g_ptr = gate_base + e * gate_exp_stride + r * gate_row_bytes;
            const uint8_t* u_ptr = up_base   + e * up_exp_stride   + r * up_row_bytes;

            for (int t0 = 0; t0 < nbk; t0 += kExpTokTile) {
                const int nt = std::min(kExpTokTile, nbk - t0);
                gemm_4rows_tokens(lw.ffn_gate_exps->type, g_ptr, q8_slice + t0, nt, n_embd, g_out);
                gemm_4rows_tokens(lw.ffn_up_exps->type,   u_ptr, q8_slice + t0, nt, n_embd, u_out);
                for (int b = 0; b < nt; ++b) {
                    float* dst = exp_hidden_.data() + static_cast<size_t>(bucket[t0 + b].slot) * n_ff_exp + r;
                    for (int j = 0; j < 4; ++j) {
                        dst[j] = silu_f32(g_out[b * 4 + j]) * u_out[b * 4 + j];
                    }
                }
            }
        }
    });

    pool.parallel_for(total_slots, 8, [&](int, int64_t s0, int64_t s1) {
        for (int64_t s = s0; s < s1; ++s) {
            quantize_row_q8_K(exp_hidden_.data() + s * n_ff_exp, exp_q8_buf_.data() + s * nb_ff, n_ff_exp);
        }
    });

    for (int a = 0; a < n_act; ++a) {
        const auto& bucket = exp_buckets_[active_experts_[a]];
        int32_t off = exp_slice_off_[a];
        for (const auto& item : bucket) {
            exp_q8_ptrs_[off++] = exp_q8_buf_.data() + item.slot * nb_ff;
        }
    }

    // Pass 2 (expert-grouped + multi-token): no zero-fill needed because every slot is uniquely written!
    exp_down_acc_.resize(static_cast<size_t>(total_slots) * n_embd);
    const int64_t n_tiles_down = n_embd / 4;
    pool.parallel_for(static_cast<int64_t>(n_act) * n_tiles_down, 2, [&](int, int64_t ti0, int64_t ti1) {
        float d_out[kExpTokTile * 4];
        for (int64_t tile = ti0; tile < ti1; ++tile) {
            const int a = static_cast<int>(tile / n_tiles_down);
            const int e = active_experts_[a];
            const int r = static_cast<int>((tile % n_tiles_down) * 4);
            const auto& bucket = exp_buckets_[e];
            const int nbk = static_cast<int>(bucket.size());
            const BlockQ8_K* const* q8_slice = exp_q8_ptrs_.data() + exp_slice_off_[a];
            const uint8_t* d_ptr = down_base + e * down_exp_stride + r * down_row_bytes;

            for (int t0 = 0; t0 < nbk; t0 += kExpTokTile) {
                const int nt = std::min(kExpTokTile, nbk - t0);
                gemm_4rows_tokens(lw.ffn_down_exps->type, d_ptr, q8_slice + t0, nt, n_ff_exp, d_out);
                for (int b = 0; b < nt; ++b) {
                    const float w = bucket[t0 + b].weight;
                    float* dst = exp_down_acc_.data() + static_cast<size_t>(bucket[t0 + b].slot) * n_embd + r;
                    for (int j = 0; j < 4; ++j) dst[j] = w * d_out[b * 4 + j];
                }
            }
        }
    });

    pool.parallel_for(static_cast<int64_t>(n_tokens) * n_embd, 64, [&](int, int64_t i0, int64_t i1) {
        for (int64_t idx = i0; idx < i1; ++idx) {
            const int32_t t = static_cast<int32_t>(idx / n_embd);
            const int r = static_cast<int>(idx % n_embd);
            float sum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                sum += exp_down_acc_[static_cast<size_t>(t * n_used + k) * n_embd + r];
            }
            x_out[idx] += sum;
        }
    });
}

void Qwen35MoeModel::forward(M4ThreadPool& pool,
                             Qwen35MoeState& state,
                             const int32_t* tokens,
                             int32_t n_tokens,
                             std::vector<float>& out_logits) {
    if (n_tokens <= 0) return;
    const auto& p = gguf_.params();
    const int n_embd = static_cast<int>(p.n_embd);

    state.ensure_kv_capacity(state.n_past + n_tokens);

    hidden_.resize(static_cast<size_t>(n_tokens) * n_embd);
    layer_mid_.resize(static_cast<size_t>(n_tokens) * n_embd);

    // Token embedding lookup (token_embd.weight is Q4_K, [2048, 248320])
    const size_t embd_row_bytes = gguf_tensor_nbytes(token_embd_->type, n_embd, 1, 1, 1);
    const uint8_t* embd_base = static_cast<const uint8_t*>(token_embd_->data);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const uint8_t* row = embd_base + static_cast<size_t>(tokens[t]) * embd_row_bytes;
        float* dst = hidden_.data() + t * n_embd;
        if (token_embd_->type == TensorType::Q4_K) {
            dequant_row_q4_K(reinterpret_cast<const BlockQ4_K*>(row), dst, n_embd);
        } else if (token_embd_->type == TensorType::Q6_K) {
            dequant_row_q6_K(reinterpret_cast<const BlockQ6_K*>(row), dst, n_embd);
        } else if (token_embd_->type == TensorType::F32) {
            std::memcpy(dst, row, static_cast<size_t>(n_embd) * sizeof(float));
        }
    }

    const int32_t pos_start = state.n_past;
    for (uint32_t il = 0; il < p.n_layer; ++il) {
        const auto& lw = layers_[il];
        const int sub = layer_sub_idx_[il];
        if (lw.is_recurrent) {
            run_deltanet_layer(pool, lw, state.delta[sub], hidden_.data(), layer_mid_.data(), n_tokens);
        } else {
            run_attention_layer(pool, lw, state.kv[sub], hidden_.data(), layer_mid_.data(), n_tokens, pos_start);
        }
        run_moe_layer(pool, static_cast<int>(il), lw, layer_mid_.data(), hidden_.data(), n_tokens);
    }

    state.n_past += n_tokens;
    for (int32_t t = 0; t < n_tokens; ++t) {
        state.cached_tokens.push_back(tokens[t]);
    }

    // Final output norm + logits ONLY for the last token
    const float* last_h = hidden_.data() + static_cast<size_t>(n_tokens - 1) * n_embd;
    normed_.resize(n_embd);
    rms_norm(last_h, static_cast<const float*>(output_norm_->data), normed_.data(), n_embd, p.rms_eps);

    x_q8_buf_.resize(n_embd / QK_K);
    quantize_row_q8_K(normed_.data(), x_q8_buf_.data(), n_embd);

    out_logits.resize(p.n_vocab);
    matvec_quant(pool, *output_, x_q8_buf_.data(), normed_.data(), out_logits.data());
}

} // namespace ornith
