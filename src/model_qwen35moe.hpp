#pragma once

#include "gguf.hpp"
#include "m4_pool.hpp"
#include "quant_m4.hpp"

#include <cstdint>
#include <vector>

namespace ornith {

struct LayerWeights {
    bool is_recurrent = false;

    const TensorInfo* attn_norm = nullptr;
    const TensorInfo* post_attention_norm = nullptr;

    // Recurrent (DeltaNet)
    const TensorInfo* attn_qkv = nullptr;
    const TensorInfo* attn_gate = nullptr;
    const TensorInfo* ssm_alpha = nullptr;
    const TensorInfo* ssm_beta = nullptr;
    const TensorInfo* ssm_conv1d = nullptr;
    const TensorInfo* ssm_dt_bias = nullptr;
    const TensorInfo* ssm_a = nullptr;
    const TensorInfo* ssm_norm = nullptr;
    const TensorInfo* ssm_out = nullptr;

    // Full GQA Attention
    const TensorInfo* attn_q = nullptr;
    const TensorInfo* attn_k = nullptr;
    const TensorInfo* attn_v = nullptr;
    const TensorInfo* attn_output = nullptr;
    const TensorInfo* attn_q_norm = nullptr;
    const TensorInfo* attn_k_norm = nullptr;

    // MoE + Shared Expert
    const TensorInfo* ffn_gate_inp = nullptr;
    const TensorInfo* ffn_gate_exps = nullptr;
    const TensorInfo* ffn_up_exps = nullptr;
    const TensorInfo* ffn_down_exps = nullptr;
    const TensorInfo* ffn_gate_inp_shexp = nullptr;
    const TensorInfo* ffn_gate_shexp = nullptr;
    const TensorInfo* ffn_up_shexp = nullptr;
    const TensorInfo* ffn_down_shexp = nullptr;
};

struct DeltaState {
    std::vector<float> conv_state; // [8192 * 3]
    std::vector<float> ssm_state;  // [32 * 128 * 128]
};

struct FullKVCache {
    // [capacity, n_head_kv, n_blocks_per_head] stored in Q6_0
    std::vector<BlockQ6_0> k_cache;
    std::vector<BlockQ6_0> v_cache;
    int32_t capacity = 0;
};

struct CheckpointSnapshot {
    int32_t n_past = 0;
    std::vector<int32_t> tokens;
    std::vector<DeltaState> delta_states; // 30 layers (~62.9 MiB)
};

class Qwen35MoeState {
public:
    void init(const ModelParams& p, int32_t init_kv_cap = 4096, int32_t max_ctx = 131072);
    void reset();
    void ensure_kv_capacity(int32_t needed_len);

    // Checkpoint management (DeltaNet states are fixed-size; KV prefix stays valid up to n_past)
    void save_checkpoint(const std::vector<int32_t>& prompt_tokens);
    int32_t match_prefix_and_restore(const std::vector<int32_t>& tokens);

    int32_t n_past = 0;
    int32_t max_ctx = 131072;
    int32_t n_head_kv = 2;
    int32_t head_dim = 256;
    std::vector<int32_t> cached_tokens;

    std::vector<DeltaState> delta; // indexed by ssm_layer_idx [0..29]
    std::vector<FullKVCache> kv;   // indexed by attn_layer_idx [0..9]
    std::vector<CheckpointSnapshot> checkpoints;
    int32_t max_checkpoints = 8;
};

class Qwen35MoeModel {
public:
    bool load(const std::string& gguf_path, bool warm_hot = true, bool pin_hot = false, int prefetch_threads = 2);

    const ModelParams& params() const { return gguf_.params(); }
    const TokenizerData& tokenizer() const { return gguf_.tokenizer(); }
    const GGUFFile& gguf() const { return gguf_; }

    // Evaluate a sequence of tokens starting at state.n_past and compute logits ONLY for the last token.
    // Returns logits of size n_vocab in out_logits.
    void forward(M4ThreadPool& pool,
                 Qwen35MoeState& state,
                 const int32_t* tokens,
                 int32_t n_tokens,
                 std::vector<float>& out_logits);

private:
    void run_deltanet_layer(M4ThreadPool& pool, const LayerWeights& lw, DeltaState& ds,
                            const float* x_in, float* x_out, int32_t n_tokens);

    void run_attention_layer(M4ThreadPool& pool, const LayerWeights& lw, FullKVCache& kv,
                             const float* x_in, float* x_out, int32_t n_tokens, int32_t pos_start);

    void run_moe_layer(M4ThreadPool& pool, int layer_idx, const LayerWeights& lw,
                       const float* x_in, float* x_out, int32_t n_tokens);

    GGUFFile gguf_;
    AsyncExpertPrefetcher prefetcher_;

    const TensorInfo* token_embd_ = nullptr;
    const TensorInfo* output_norm_ = nullptr;
    const TensorInfo* output_ = nullptr;

    std::vector<LayerWeights> layers_;
    std::vector<int> layer_sub_idx_; // index into delta[] or kv[]

    // Reusable scratch buffers (zero allocations during decode!)
    std::vector<float> hidden_;
    std::vector<float> layer_mid_;
    std::vector<float> normed_;
    std::vector<float> scratch_gemm_;
    std::vector<float> qkv_buf_;
    std::vector<float> z_buf_;
    std::vector<float> alpha_buf_;
    std::vector<float> beta_buf_;
    std::vector<float> conv_out_;
    std::vector<float> dn_out_;
    std::vector<float> q_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> attn_out_;
    std::vector<float> router_logits_;
    std::vector<float> exp_hidden_;
    std::vector<float> shexp_gate_buf_;
    std::vector<float> shexp_up_buf_;
    std::vector<float> shexp_out_buf_;
    std::vector<float> exp_out_buf_;
    std::vector<BlockQ8_K> x_q8_buf_;
    std::vector<BlockQ8_K> exp_q8_buf_;
    std::vector<BlockQ8_K> shexp_q8_buf_;

    // Pre-allocated MoE batch grouping buffers (zero allocation in forward)
    struct ExpAssign {
        int32_t tok;
        float weight;
        int32_t slot; // index in [0, n_tokens * 8)
    };
    std::vector<std::vector<ExpAssign>> exp_buckets_;
    std::vector<int32_t> active_experts_;
    std::vector<int32_t> exp_slice_off_;
    std::vector<const BlockQ8_K*> exp_q8_ptrs_;
    std::vector<int32_t> tok_top_ids_;
    std::vector<float> tok_top_w_;
    std::vector<float> exp_down_acc_;
    std::vector<float> attn_split_m_;
    std::vector<float> attn_split_l_;
    std::vector<float> attn_split_o_;
};

} // namespace ornith
