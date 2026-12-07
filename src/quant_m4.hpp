#pragma once

#include "gguf.hpp"
#include "m4_pool.hpp"

#include <cstdint>
#include <cstddef>

namespace ornith {

constexpr int QK_K = 256;
constexpr int K_SCALE_SIZE = 12;
constexpr int QK6_0 = 32;

#pragma pack(push, 1)
struct BlockQ3_K {
    uint8_t hmask[QK_K / 8]; // 32
    uint8_t qs[QK_K / 4];    // 64
    uint8_t scales[12];      // 12
    uint16_t d;              // 2 -> total 110 bytes
};

struct BlockQ4_K {
    uint16_t d;                    // 2
    uint16_t dmin;                 // 2
    uint8_t scales[K_SCALE_SIZE];  // 12
    uint8_t qs[QK_K / 2];          // 128 -> total 144 bytes
};

struct BlockQ6_K {
    uint8_t ql[QK_K / 2];      // 128
    uint8_t qh[QK_K / 4];      // 64
    int8_t  scales[QK_K / 16]; // 16
    uint16_t d;                // 2 -> total 210 bytes
};

struct BlockQ6_0 {
    uint16_t d;
    uint8_t qh[QK6_0 / 4]; // 8
    uint8_t qs[QK6_0 / 2]; // 16 -> total 26 bytes
};

struct BlockQ8_K {
    float   d;
    float   sum;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16]; // 16
};
#pragma pack(pop)

static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K size mismatch");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size mismatch");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size mismatch");
static_assert(sizeof(BlockQ6_0) == 26,  "BlockQ6_0 size mismatch");
static_assert(sizeof(BlockQ8_K) == 296, "BlockQ8_K size mismatch");

float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

void dequant_row_q3_K(const BlockQ3_K* x, float* y, int64_t k);
void dequant_row_q4_K(const BlockQ4_K* x, float* y, int64_t k);
void dequant_row_q6_K(const BlockQ6_K* x, float* y, int64_t k);
void dequant_row_q6_0(const BlockQ6_0* x, float* y, int64_t k);
void quantize_row_q6_0(const float* x, BlockQ6_0* y, int64_t k);
void quantize_row_q8_K_scalar(const float* x, BlockQ8_K* y, int64_t k);

void quantize_row_q8_K(const float* x, BlockQ8_K* y, int64_t k);

float vec_dot_q3_K_q8_K(const BlockQ3_K* x, const BlockQ8_K* y, int64_t k);
float vec_dot_q4_K_q8_K(const BlockQ4_K* x, const BlockQ8_K* y, int64_t k);
float vec_dot_q6_K_q8_K(const BlockQ6_K* x, const BlockQ8_K* y, int64_t k);
float vec_dot_f32(const float* x, const float* y, int64_t k);

// 4-row unrolled GEMV primitives (loads BlockQ8_K once into NEON registers for 4 consecutive rows)
void gemv_4rows_q3_K(const BlockQ3_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]);
void gemv_4rows_q4_K(const BlockQ4_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]);
void gemv_4rows_q6_K(const BlockQ6_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]);

// Unpacks 4 weight rows ONCE and computes dot products against K_tok tokens simultaneously (up to 4 tokens/pass)
void gemm_4rows_tokens(TensorType tp,
                       const void* row0_ptr,
                       const BlockQ8_K* const* q8_ptrs,
                       int n_tok,
                       int64_t cols,
                       float* out_stride4); // writes out_stride4[t * 4 + r]

// Generic 1-row and 4-row dispatchers over raw row pointers
inline float dot_row_q8(TensorType tp, const void* row_ptr, const BlockQ8_K* q8, int64_t cols) {
    if (tp == TensorType::Q4_K) return vec_dot_q4_K_q8_K(static_cast<const BlockQ4_K*>(row_ptr), q8, cols);
    if (tp == TensorType::Q3_K) return vec_dot_q3_K_q8_K(static_cast<const BlockQ3_K*>(row_ptr), q8, cols);
    if (tp == TensorType::Q6_K) return vec_dot_q6_K_q8_K(static_cast<const BlockQ6_K*>(row_ptr), q8, cols);
    return 0.0f;
}

inline void dot_4rows_q8(TensorType tp, const void* row0_ptr, const BlockQ8_K* q8, int64_t cols, float out[4]) {
    const int64_t nb = cols / QK_K;
    if (tp == TensorType::Q4_K) {
        gemv_4rows_q4_K(static_cast<const BlockQ4_K*>(row0_ptr), q8, nb, out);
    } else if (tp == TensorType::Q3_K) {
        gemv_4rows_q3_K(static_cast<const BlockQ3_K*>(row0_ptr), q8, nb, out);
    } else if (tp == TensorType::Q6_K) {
        gemv_4rows_q6_K(static_cast<const BlockQ6_K*>(row0_ptr), q8, nb, out);
    }
}

void matvec_quant(M4ThreadPool& pool,
                  const TensorInfo& W,
                  const BlockQ8_K* x_q8,
                  const float* x_f32,
                  float* y_out);

struct MatVecTarget {
    const TensorInfo* W;
    float* y_out;
};

// Fused multi-matrix matvec sharing the exact same input vector (1 barrier instead of N!)
void matvec_multi_quant(M4ThreadPool& pool,
                        const MatVecTarget* targets,
                        int n_targets,
                        const BlockQ8_K* x_q8,
                        const float* x_f32);

void matmul_quant(M4ThreadPool& pool,
                  const TensorInfo& W,
                  const float* X,
                  const BlockQ8_K* X_q8,
                  float* Y,
                  int64_t n_tokens,
                  std::vector<float>& scratch);

float vec_dot_f32_q6_0(const float* q, const BlockQ6_0* k_row, int64_t head_dim);
void vec_mad_f32_q6_0(float* out, float weight, const BlockQ6_0* v_row, int64_t head_dim);

bool verify_quant_kernels();

} // namespace ornith
