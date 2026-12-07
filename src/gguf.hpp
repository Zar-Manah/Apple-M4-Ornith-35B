#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>

namespace ornith {

enum class TensorType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    Q6_0 = 133,
};

struct TensorInfo {
    std::string name;
    uint32_t ndim = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    TensorType type = TensorType::F32;
    uint64_t offset = 0;     // relative to data_offset
    size_t nbytes = 0;
    const void* data = nullptr;
    bool is_expert = false;
};

struct ModelParams {
    uint32_t n_layer = 40;
    uint32_t n_embd = 2048;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t n_embd_head_k = 256;
    uint32_t n_embd_head_v = 256;
    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_exp = 512;
    uint32_t n_ff_shexp = 512;
    uint32_t ssm_d_conv = 4;
    uint32_t ssm_d_state = 128;
    uint32_t ssm_n_group = 16;
    uint32_t ssm_dt_rank = 32;
    uint32_t ssm_d_inner = 4096;
    uint32_t full_attn_interval = 4;
    uint32_t n_rot = 64;
    uint32_t n_vocab = 248320;
    uint32_t n_ctx_train = 262144;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;
    int32_t eos_token_id = 248046;
    int32_t bos_token_id = 248044;
    int32_t pad_token_id = 248044;

    bool is_recurrent(uint32_t il) const {
        return ((il + 1) % full_attn_interval) != 0;
    }
};

struct TokenizerData {
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    std::string chat_template;
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    bool load(const std::string& path, bool warm_hot = true, bool pin_hot = false);
    void close();

    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& require(const std::string& name) const;

    const ModelParams& params() const { return params_; }
    const TokenizerData& tokenizer() const { return tok_; }
    const void* mmap_base() const { return mmap_addr_; }
    size_t file_size() const { return file_size_; }
    size_t data_offset() const { return data_offset_; }
    size_t hot_bytes() const { return hot_bytes_; }
    size_t expert_bytes() const { return expert_bytes_; }

private:
    int fd_ = -1;
    void* mmap_addr_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    size_t hot_bytes_ = 0;
    size_t expert_bytes_ = 0;

    ModelParams params_;
    TokenizerData tok_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> index_;
};

size_t gguf_tensor_nbytes(TensorType type, uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t ne3);

} // namespace ornith
