#include "gguf.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ornith {

namespace {

enum class GGUFValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    template <typename T>
    T read() {
        if (ptr + sizeof(T) > end) {
            throw std::runtime_error("GGUF unexpected EOF");
        }
        T val;
        std::memcpy(&val, ptr, sizeof(T));
        ptr += sizeof(T);
        return val;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (ptr + len > end) {
            throw std::runtime_error("GGUF string EOF");
        }
        std::string s(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return s;
    }

    void skip_str() {
        uint64_t len = read<uint64_t>();
        if (ptr + len > end) {
            throw std::runtime_error("GGUF string skip EOF");
        }
        ptr += len;
    }

    void skip_val(GGUFValType t) {
        switch (t) {
            case GGUFValType::UINT8:
            case GGUFValType::INT8:
            case GGUFValType::BOOL:
                ptr += 1; break;
            case GGUFValType::UINT16:
            case GGUFValType::INT16:
                ptr += 2; break;
            case GGUFValType::UINT32:
            case GGUFValType::INT32:
            case GGUFValType::FLOAT32:
                ptr += 4; break;
            case GGUFValType::UINT64:
            case GGUFValType::INT64:
            case GGUFValType::FLOAT64:
                ptr += 8; break;
            case GGUFValType::STRING:
                skip_str(); break;
            case GGUFValType::ARRAY: {
                auto et = static_cast<GGUFValType>(read<uint32_t>());
                uint64_t n = read<uint64_t>();
                for (uint64_t i = 0; i < n; ++i) {
                    skip_val(et);
                }
                break;
            }
        }
        if (ptr > end) {
            throw std::runtime_error("GGUF value skip EOF");
        }
    }

    uint64_t read_u_any(GGUFValType t) {
        switch (t) {
            case GGUFValType::UINT8:  return read<uint8_t>();
            case GGUFValType::INT8:   return static_cast<uint64_t>(read<int8_t>());
            case GGUFValType::UINT16: return read<uint16_t>();
            case GGUFValType::INT16:  return static_cast<uint64_t>(read<int16_t>());
            case GGUFValType::UINT32: return read<uint32_t>();
            case GGUFValType::INT32:  return static_cast<uint64_t>(read<int32_t>());
            case GGUFValType::UINT64: return read<uint64_t>();
            case GGUFValType::INT64:  return static_cast<uint64_t>(read<int64_t>());
            default: skip_val(t); return 0;
        }
    }

    float read_f_any(GGUFValType t) {
        if (t == GGUFValType::FLOAT32) return read<float>();
        if (t == GGUFValType::FLOAT64) return static_cast<float>(read<double>());
        skip_val(t);
        return 0.0f;
    }
};

} // namespace

size_t gguf_tensor_nbytes(TensorType type, uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t ne3) {
    const uint64_t n_rows = ne1 * ne2 * ne3;
    switch (type) {
        case TensorType::F32:  return static_cast<size_t>(ne0 * n_rows * 4);
        case TensorType::F16:  return static_cast<size_t>(ne0 * n_rows * 2);
        case TensorType::Q4_0: return static_cast<size_t>((ne0 / 32) * 18 * n_rows);
        case TensorType::Q8_0: return static_cast<size_t>((ne0 / 32) * 34 * n_rows);
        case TensorType::Q3_K: return static_cast<size_t>((ne0 / 256) * 110 * n_rows);
        case TensorType::Q4_K: return static_cast<size_t>((ne0 / 256) * 144 * n_rows);
        case TensorType::Q6_K: return static_cast<size_t>((ne0 / 256) * 210 * n_rows);
        case TensorType::Q6_0: return static_cast<size_t>((ne0 / 32) * 26 * n_rows);
        default:
            throw std::runtime_error("Unsupported tensor type in Local-Ornith-35B-Apple-M4-Engine");
    }
}

GGUFFile::~GGUFFile() {
    close();
}

void GGUFFile::close() {
    if (mmap_addr_ && mmap_addr_ != MAP_FAILED) {
        munmap(mmap_addr_, file_size_);
    }
    mmap_addr_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    tensors_.clear();
    index_.clear();
}

bool GGUFFile::load(const std::string& path, bool warm_hot, bool pin_hot) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: failed to open %s\n", path.c_str());
        return false;
    }

    struct stat st{};
    if (fstat(fd_, &st) != 0) {
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);

#ifdef __APPLE__
    fcntl(fd_, F_RDAHEAD, 1);
#endif

    mmap_addr_ = mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (mmap_addr_ == MAP_FAILED) {
        mmap_addr_ = nullptr;
        close();
        return false;
    }

    const uint8_t* base = static_cast<const uint8_t*>(mmap_addr_);
    // Read header (first 64 MB cap for metadata scan is already covered by mmap)
    Cursor cur{base, base + file_size_};

    uint8_t magic[4];
    for (int i = 0; i < 4; ++i) magic[i] = cur.read<uint8_t>();
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: invalid GGUF magic\n");
        close();
        return false;
    }

    uint32_t version = cur.read<uint32_t>();
    if (version != 3) {
        std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: unsupported GGUF version %u\n", version);
        close();
        return false;
    }

    uint64_t n_tensors = cur.read<uint64_t>();
    uint64_t n_kv      = cur.read<uint64_t>();
    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = cur.read_str();
        auto vtype = static_cast<GGUFValType>(cur.read<uint32_t>());

        if (key == "general.alignment") {
            alignment = cur.read_u_any(vtype);
        } else if (key == "general.architecture") {
            std::string arch = cur.read_str();
            if (arch != "qwen35moe") {
                std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: expected qwen35moe, got %s\n", arch.c_str());
                close();
                return false;
            }
        } else if (key == "qwen35moe.block_count") {
            params_.n_layer = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.embedding_length") {
            params_.n_embd = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.attention.head_count") {
            params_.n_head = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.attention.head_count_kv") {
            params_.n_head_kv = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.attention.key_length") {
            params_.n_embd_head_k = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.attention.value_length") {
            params_.n_embd_head_v = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.expert_count") {
            params_.n_expert = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.expert_used_count") {
            params_.n_expert_used = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.expert_feed_forward_length") {
            params_.n_ff_exp = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.expert_shared_feed_forward_length") {
            params_.n_ff_shexp = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.ssm.conv_kernel") {
            params_.ssm_d_conv = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.ssm.state_size") {
            params_.ssm_d_state = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.ssm.group_count") {
            params_.ssm_n_group = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.ssm.time_step_rank") {
            params_.ssm_dt_rank = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.ssm.inner_size") {
            params_.ssm_d_inner = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.full_attention_interval") {
            params_.full_attn_interval = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.rope.dimension_count") {
            params_.n_rot = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.context_length") {
            params_.n_ctx_train = static_cast<uint32_t>(cur.read_u_any(vtype));
        } else if (key == "qwen35moe.rope.freq_base") {
            params_.rope_freq_base = cur.read_f_any(vtype);
        } else if (key == "qwen35moe.attention.layer_norm_rms_epsilon") {
            params_.rms_eps = cur.read_f_any(vtype);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            params_.eos_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "tokenizer.ggml.bos_token_id") {
            params_.bos_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "tokenizer.ggml.padding_token_id") {
            params_.pad_token_id = static_cast<int32_t>(cur.read_u_any(vtype));
        } else if (key == "tokenizer.chat_template" && vtype == GGUFValType::STRING) {
            tok_.chat_template = cur.read_str();
        } else if (key == "tokenizer.ggml.tokens" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            (void)et;
            tok_.tokens.reserve(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) {
                tok_.tokens.push_back(cur.read_str());
            }
            params_.n_vocab = static_cast<uint32_t>(n);
        } else if (key == "tokenizer.ggml.token_type" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            tok_.token_types.reserve(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) {
                tok_.token_types.push_back(static_cast<int32_t>(cur.read_u_any(et)));
            }
        } else if (key == "tokenizer.ggml.merges" && vtype == GGUFValType::ARRAY) {
            auto et = static_cast<GGUFValType>(cur.read<uint32_t>());
            uint64_t n = cur.read<uint64_t>();
            (void)et;
            tok_.merges.reserve(static_cast<size_t>(n));
            for (uint64_t j = 0; j < n; ++j) {
                tok_.merges.push_back(cur.read_str());
            }
        } else {
            cur.skip_val(vtype);
        }
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    index_.reserve(static_cast<size_t>(n_tensors));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = cur.read_str();
        ti.ndim = cur.read<uint32_t>();
        for (uint32_t d = 0; d < ti.ndim && d < 4; ++d) {
            ti.dims[d] = cur.read<uint64_t>();
        }
        for (uint32_t d = 4; d < ti.ndim; ++d) {
            (void)cur.read<uint64_t>();
        }
        ti.type = static_cast<TensorType>(cur.read<uint32_t>());
        ti.offset = cur.read<uint64_t>();
        ti.nbytes = gguf_tensor_nbytes(ti.type, ti.dims[0], ti.dims[1], ti.dims[2], ti.dims[3]);
        ti.is_expert = (ti.name.find("_exps.") != std::string::npos);

        index_[ti.name] = tensors_.size();
        tensors_.push_back(std::move(ti));
    }

    size_t hdr_bytes = static_cast<size_t>(cur.ptr - base);
    data_offset_ = ((hdr_bytes + alignment - 1) / alignment) * alignment;

    hot_bytes_ = 0;
    expert_bytes_ = 0;
    const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));

    for (auto& ti : tensors_) {
        ti.data = base + data_offset_ + ti.offset;
        if (ti.is_expert) {
            expert_bytes_ += ti.nbytes;
            // Mark expert pages random-access so macOS does not waste SSD I/O on useless sequential readahead across unrelated experts
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(ti.data) & ~(page_sz - 1);
            const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ti.data) + ti.nbytes + page_sz - 1) & ~(page_sz - 1);
            madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_RANDOM);
        } else {
            hot_bytes_ += ti.nbytes;
            if (warm_hot) {
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(ti.data) & ~(page_sz - 1);
                const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ti.data) + ti.nbytes + page_sz - 1) & ~(page_sz - 1);
                madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
                // Fault in hot backbone pages (~1.6 GB) cleanly once at startup
                volatile uint8_t sink = 0;
                const volatile uint8_t* vp = reinterpret_cast<const volatile uint8_t*>(p0);
                for (size_t off = 0; off < (p1 - p0); off += page_sz) {
                    sink ^= vp[off];
                }
                (void)sink;
                if (pin_hot) {
                    mlock(reinterpret_cast<const void*>(p0), p1 - p0);
                }
            }
        }
    }

    return true;
}

const TensorInfo* GGUFFile::find(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const TensorInfo& GGUFFile::require(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (!t) {
        throw std::runtime_error("Missing required tensor: " + name);
    }
    return *t;
}

} // namespace ornith
