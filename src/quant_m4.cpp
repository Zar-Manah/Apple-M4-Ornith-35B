#include "quant_m4.hpp"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace ornith {

float fp16_to_fp32(uint16_t h) {
    __fp16 f16;
    std::memcpy(&f16, &h, sizeof(uint16_t));
    return static_cast<float>(f16);
}

uint16_t fp32_to_fp16(float f) {
    __fp16 f16 = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &f16, sizeof(uint16_t));
    return h;
}

static inline void store_i8x16_scaled_f32(int8x16_t q, float scale, float* dst) {
    const float32x4_t vs = vdupq_n_f32(scale);
    const int16x8_t qlo = vmovl_s8(vget_low_s8(q));
    const int16x8_t qhi = vmovl_s8(vget_high_s8(q));
    vst1q_f32(dst +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))),  vs));
    vst1q_f32(dst +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vs));
    vst1q_f32(dst +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))),  vs));
    vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vs));
}

static inline void store_i8x16_affine_f32(int8x16_t q, float scale, float minus_min, float* dst) {
    const float32x4_t vs = vdupq_n_f32(scale);
    const float32x4_t vb = vdupq_n_f32(minus_min);
    const int16x8_t qlo = vmovl_s8(vget_low_s8(q));
    const int16x8_t qhi = vmovl_s8(vget_high_s8(q));
    vst1q_f32(dst +  0, vfmaq_f32(vb, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))),  vs));
    vst1q_f32(dst +  4, vfmaq_f32(vb, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vs));
    vst1q_f32(dst +  8, vfmaq_f32(vb, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))),  vs));
    vst1q_f32(dst + 12, vfmaq_f32(vb, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vs));
}

static inline void unpack_q3_K_block(const BlockQ3_K& blk, int8_t w[QK_K], int8_t scale[16]) {
    constexpr uint32_t kmask1 = 0x03030303;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[3], utmp[4];
    std::memcpy(aux, blk.scales, 12);
    utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
    utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
    utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
    utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);
    const int8x16_t sv = vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(utmp))), vdupq_n_s8(32));
    vst1q_s8(scale, sv);

    const uint8x16_t m3b = vdupq_n_u8(0x3);
    const uint8x16_t m0 = vdupq_n_u8(1), m1 = vdupq_n_u8(2), m2 = vdupq_n_u8(4), m3 = vdupq_n_u8(8);
    uint8x16_t qh0 = vld1q_u8(blk.hmask);
    uint8x16_t qh1 = vld1q_u8(blk.hmask + 16);
    const uint8_t* q3 = blk.qs;
    for (int j = 0; j < 2; ++j) {
        const uint8x16_t q3_0 = vld1q_u8(q3);
        const uint8x16_t q3_1 = vld1q_u8(q3 + 16);
        q3 += 32;
        int8_t* dst = w + j * 128;
        vst1q_s8(dst +   0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3_0, m3b)),                vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh0), 2))));
        vst1q_s8(dst +  16, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3_1, m3b)),                vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh1), 2))));
        vst1q_s8(dst +  32, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_0, 2), m3b)), vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh0), 1))));
        vst1q_s8(dst +  48, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_1, 2), m3b)), vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh1), 1))));
        vst1q_s8(dst +  64, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_0, 4), m3b)), vreinterpretq_s8_u8(vbicq_u8(m2, qh0))));
        vst1q_s8(dst +  80, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_1, 4), m3b)), vreinterpretq_s8_u8(vbicq_u8(m2, qh1))));
        vst1q_s8(dst +  96, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_0, 6), m3b)), vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh0), 1))));
        vst1q_s8(dst + 112, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_1, 6), m3b)), vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh1), 1))));
        if (j == 0) {
            qh0 = vshrq_n_u8(qh0, 4);
            qh1 = vshrq_n_u8(qh1, 4);
        }
    }
}

static inline void unpack_q4_K_block(const BlockQ4_K& blk, int8_t w[QK_K], uint8_t sc[8], uint8_t mn[8]) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, blk.scales, 12);
    uint32x2_t mins8 = vdup_n_u32(0);
    mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
    mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[0] &= kmask1;
    std::memcpy(sc, utmp, 8);
    vst1_u8(mn, vreinterpret_u8_u32(mins8));

    const uint8x16_t m4b = vdupq_n_u8(0xf);
    const uint8_t* q4 = blk.qs;
    for (int j = 0; j < 4; ++j) {
        const uint8x16_t q4_0 = vld1q_u8(q4);
        const uint8x16_t q4_1 = vld1q_u8(q4 + 16);
        q4 += 32;
        int8_t* dst = w + j * 64;
        vst1q_s8(dst +  0, vreinterpretq_s8_u8(vandq_u8(q4_0, m4b)));
        vst1q_s8(dst + 16, vreinterpretq_s8_u8(vandq_u8(q4_1, m4b)));
        vst1q_s8(dst + 32, vreinterpretq_s8_u8(vshrq_n_u8(q4_0, 4)));
        vst1q_s8(dst + 48, vreinterpretq_s8_u8(vshrq_n_u8(q4_1, 4)));
    }
}

static inline void unpack_q6_K_block_u6(const BlockQ6_K& blk, int8_t w[QK_K]) {
    const uint8x16_t m4b  = vdupq_n_u8(0xF);
    const uint8x16_t mone = vdupq_n_u8(3);
    const uint8_t* ql = blk.ql;
    const uint8_t* qh = blk.qh;
    for (int j = 0; j < 2; ++j) {
        const uint8x16_t qh0 = vld1q_u8(qh);
        const uint8x16_t qh1 = vld1q_u8(qh + 16);
        qh += 32;
        const uint8x16_t ql0 = vld1q_u8(ql);
        const uint8x16_t ql1 = vld1q_u8(ql + 16);
        const uint8x16_t ql2 = vld1q_u8(ql + 32);
        const uint8x16_t ql3 = vld1q_u8(ql + 48);
        ql += 64;
        int8_t* dst = w + j * 128;
        vst1q_s8(dst +   0, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(mone, qh0), 4))));
        vst1q_s8(dst +  16, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(mone, qh1), 4))));
        vst1q_s8(dst +  32, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m4b), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh0, 2)), 4))));
        vst1q_s8(dst +  48, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m4b), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh1, 2)), 4))));
        vst1q_s8(dst +  64, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh0, 4)), 4))));
        vst1q_s8(dst +  80, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh1, 4)), 4))));
        vst1q_s8(dst +  96, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh0, 6)), 4))));
        vst1q_s8(dst + 112, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh1, 6)), 4))));
    }
}

static inline void unpack_q6_0_block(const BlockQ6_0& blk, int8x16_t& lo16, int8x16_t& hi16) {
    const uint8x8_t vh = vld1_u8(blk.qh);
    const uint8x8x2_t vz = vzip_u8(vand_u8(vh, vdup_n_u8(0x0F)), vshr_n_u8(vh, 4));
    const uint8x16_t h16 = vcombine_u8(vz.val[0], vz.val[1]);
    const uint8x16_t qs  = vld1q_u8(blk.qs);
    const uint8x16_t u0  = vorrq_u8(vandq_u8(qs, vdupq_n_u8(0x0F)), vshlq_n_u8(vandq_u8(h16, vdupq_n_u8(0x03)), 4));
    const uint8x16_t u1  = vorrq_u8(vshrq_n_u8(qs, 4),             vshlq_n_u8(vandq_u8(h16, vdupq_n_u8(0x0C)), 2));
    const int8x16_t off32 = vdupq_n_s8(32);
    lo16 = vsubq_s8(vreinterpretq_s8_u8(u0), off32);
    hi16 = vsubq_s8(vreinterpretq_s8_u8(u1), off32);
}

void dequant_row_q3_K(const BlockQ3_K* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    int8_t w[QK_K], sc[16];
    for (int64_t i = 0; i < nb; ++i) {
        const float d_all = fp16_to_fp32(x[i].d);
        unpack_q3_K_block(x[i], w, sc);
        for (int s = 0; s < 16; ++s) {
            store_i8x16_scaled_f32(vld1q_s8(w + s * 16), d_all * sc[s], y + s * 16);
        }
        y += QK_K;
    }
}

void dequant_row_q4_K(const BlockQ4_K* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    int8_t w[QK_K];
    uint8_t sc[8], mn[8];
    for (int64_t i = 0; i < nb; ++i) {
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        unpack_q4_K_block(x[i], w, sc, mn);
        for (int s = 0; s < 8; ++s) {
            const float dl = d * sc[s];
            const float ml = -min * mn[s];
            store_i8x16_affine_f32(vld1q_s8(w + s * 32 +  0), dl, ml, y + s * 32 +  0);
            store_i8x16_affine_f32(vld1q_s8(w + s * 32 + 16), dl, ml, y + s * 32 + 16);
        }
        y += QK_K;
    }
}

void dequant_row_q6_K(const BlockQ6_K* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    int8_t w[QK_K];
    const int8x16_t off32 = vdupq_n_s8(32);
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        unpack_q6_K_block_u6(x[i], w);
        for (int s = 0; s < 16; ++s) {
            const int8x16_t q = vsubq_s8(vld1q_s8(w + s * 16), off32);
            store_i8x16_scaled_f32(q, d * x[i].scales[s], y + s * 16);
        }
        y += QK_K;
    }
}

void dequant_row_q6_0(const BlockQ6_0* x, float* y, int64_t k) {
    const int64_t nb = k / QK6_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        int8x16_t lo16, hi16;
        unpack_q6_0_block(x[i], lo16, hi16);
        store_i8x16_scaled_f32(lo16, d, y + 0);
        store_i8x16_scaled_f32(hi16, d, y + QK6_0 / 2);
        y += QK6_0;
    }
}

void quantize_row_q6_0(const float* x, BlockQ6_0* y, int64_t k) {
    const int64_t nb = k / QK6_0;
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        float vmax = 0.0f;
        for (int j = 0; j < QK6_0; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) {
                amax = ax;
                vmax = x[j];
            }
        }
        const float d = vmax / -32.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        std::memset(y[i].qh, 0, sizeof(y[i].qh));
        for (int l = 0; l < QK6_0 / 2; ++l) {
            int v0 = static_cast<int>(std::lround(x[l] * id)) + 32;
            int v1 = static_cast<int>(std::lround(x[l + QK6_0 / 2] * id)) + 32;
            v0 = std::clamp(v0, 0, 63);
            v1 = std::clamp(v1, 0, 63);
            y[i].qs[l] = static_cast<uint8_t>((v0 & 0xF) | ((v1 & 0xF) << 4));
            y[i].qh[l / 2] |= static_cast<uint8_t>(((v0 >> 4) << (4 * (l % 2) + 0)) |
                                                   ((v1 >> 4) << (4 * (l % 2) + 2)));
        }
        x += QK6_0;
    }
}

void quantize_row_q8_K_scalar(const float* x, BlockQ8_K* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        float maxv = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) {
                amax = ax;
                maxv = x[j];
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            y[i].sum = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        const float iscale = -127.0f / maxv;
        int32_t total_sum = 0;
        for (int j = 0; j < QK_K / 16; ++j) {
            int32_t s = 0;
            for (int ii = 0; ii < 16; ++ii) {
                int v = static_cast<int>(std::lround(iscale * x[j * 16 + ii]));
                v = std::min(127, std::max(-128, v));
                y[i].qs[j * 16 + ii] = static_cast<int8_t>(v);
                s += v;
            }
            y[i].bsums[j] = static_cast<int16_t>(s);
            total_sum += s;
        }
        y[i].d = 1.0f / iscale;
        y[i].sum = y[i].d * static_cast<float>(total_sum);
        x += QK_K;
    }
}

void quantize_row_q8_K(const float* x, BlockQ8_K* y, int64_t k) {
    const int64_t nb = k / QK_K;
    const int32x4_t v_min128 = vdupq_n_s32(-128);
    const int32x4_t v_max127 = vdupq_n_s32(127);

    for (int64_t i = 0; i < nb; ++i) {
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < QK_K; j += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + j)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + j + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            y[i].sum = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }

        float maxv = x[0];
        for (int j = 0; j < QK_K; ++j) {
            if (std::fabs(x[j]) == amax) {
                maxv = x[j];
                break;
            }
        }
        const float iscale = -127.0f / maxv;
        const float32x4_t visc = vdupq_n_f32(iscale);

        int32_t total_sum = 0;
        for (int j = 0; j < QK_K; j += 16) {
            float32x4_t f0 = vmulq_f32(vld1q_f32(x + j +  0), visc);
            float32x4_t f1 = vmulq_f32(vld1q_f32(x + j +  4), visc);
            float32x4_t f2 = vmulq_f32(vld1q_f32(x + j +  8), visc);
            float32x4_t f3 = vmulq_f32(vld1q_f32(x + j + 12), visc);

            int32x4_t i0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f0), v_min128), v_max127);
            int32x4_t i1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f1), v_min128), v_max127);
            int32x4_t i2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f2), v_min128), v_max127);
            int32x4_t i3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(f3), v_min128), v_max127);

            int16x8_t h01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t b   = vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23));
            vst1q_s8(y[i].qs + j, b);

            const int32_t bsum = vaddvq_s16(vaddq_s16(h01, h23));
            y[i].bsums[j >> 4] = static_cast<int16_t>(bsum);
            total_sum += bsum;
        }
        y[i].d = 1.0f / iscale;
        y[i].sum = y[i].d * static_cast<float>(total_sum);
        x += QK_K;
    }
}

// Fast block-level kernels using single horizontal vaddvq_s32 per 256-element block!
static inline int32_t q3_block_dot(const BlockQ3_K& blk, const int8x16_t ys[16]) {
    constexpr uint32_t kmask1 = 0x03030303;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    const uint8x16_t m3b   = vdupq_n_u8(0x3);
    const int32x4_t  vzero = vdupq_n_s32(0);
    const uint8x16_t m0 = vdupq_n_u8(1), m1 = vdupq_n_u8(2), m2 = vdupq_n_u8(4), m3 = vdupq_n_u8(8);

    uint32_t aux[3], utmp[4];
    std::memcpy(aux, blk.scales, 12);
    utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
    utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
    utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
    utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);
    int8_t* scale = reinterpret_cast<int8_t*>(utmp);
    for (int j = 0; j < 16; ++j) scale[j] -= 32;

    uint8x16_t qh0 = vld1q_u8(blk.hmask);
    uint8x16_t qh1 = vld1q_u8(blk.hmask + 16);
    const uint8_t* q3 = blk.qs;
    int32x4_t acc0 = vzero;
    int32x4_t acc1 = vzero;
    int ys_idx = 0;

    for (int j = 0; j < 2; ++j) {
        const uint8x16_t q3_0 = vld1q_u8(q3);
        const uint8x16_t q3_1 = vld1q_u8(q3 + 16);
        q3 += 32;

        const int8x16_t b0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3_0, m3b)),
                                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh0), 2)));
        const int8x16_t b1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3_1, m3b)),
                                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh1), 2)));
        const int8x16_t b2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_0, 2), m3b)),
                                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh0), 1)));
        const int8x16_t b3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_1, 2), m3b)),
                                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh1), 1)));

        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b0, ys[ys_idx + 0]), scale[0]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b1, ys[ys_idx + 1]), scale[1]);
        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b2, ys[ys_idx + 2]), scale[2]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b3, ys[ys_idx + 3]), scale[3]);
        ys_idx += 4;
        scale += 4;

        const int8x16_t b4 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_0, 4), m3b)),
                                      vreinterpretq_s8_u8(vbicq_u8(m2, qh0)));
        const int8x16_t b5 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_1, 4), m3b)),
                                      vreinterpretq_s8_u8(vbicq_u8(m2, qh1)));
        const int8x16_t b6 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_0, 6), m3b)),
                                      vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh0), 1)));
        const int8x16_t b7 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3_1, 6), m3b)),
                                      vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh1), 1)));

        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b4, ys[ys_idx + 0]), scale[0]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b5, ys[ys_idx + 1]), scale[1]);
        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b6, ys[ys_idx + 2]), scale[2]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b7, ys[ys_idx + 3]), scale[3]);
        ys_idx += 4;
        scale += 4;

        if (j == 0) {
            qh0 = vshrq_n_u8(qh0, 4);
            qh1 = vshrq_n_u8(qh1, 4);
        }
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

static inline float q4_block_dot(const BlockQ4_K& blk, const int8x16_t ys[16], const int16x8_t& q8sums, float yd) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr uint32_t kmask3 = 0x03030303;
    const uint8x16_t m4b   = vdupq_n_u8(0xf);
    const int32x4_t  mzero = vdupq_n_s32(0);

    const float d    = yd * fp16_to_fp32(blk.d);
    const float dmin = yd * fp16_to_fp32(blk.dmin);

    uint32_t utmp[4];
    std::memcpy(utmp, blk.scales, 12);
    uint32x2_t mins8 = vdup_n_u32(0);
    mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
    mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[0] &= kmask1;

    const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
    const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16(q8sums),  vget_low_s16(mins)),
                                     vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));

    const uint8_t* scales = reinterpret_cast<const uint8_t*>(utmp);
    const uint8_t* q4 = blk.qs;
    int32x4_t acc0 = mzero;
    int32x4_t acc1 = mzero;
    for (int j = 0; j < 4; ++j) {
        const uint8x16_t q4_0 = vld1q_u8(q4);
        const uint8x16_t q4_1 = vld1q_u8(q4 + 16);
        q4 += 32;
        const int32x4_t p1 = vdotq_s32(
            vdotq_s32(mzero, vreinterpretq_s8_u8(vandq_u8(q4_0, m4b)), ys[4 * j + 0]),
            vreinterpretq_s8_u8(vandq_u8(q4_1, m4b)), ys[4 * j + 1]);
        const int32x4_t p2 = vdotq_s32(
            vdotq_s32(mzero, vreinterpretq_s8_u8(vshrq_n_u8(q4_0, 4)), ys[4 * j + 2]),
            vreinterpretq_s8_u8(vshrq_n_u8(q4_1, 4)), ys[4 * j + 3]);
        acc0 = vmlaq_n_s32(acc0, p1, scales[2 * j + 0]);
        acc1 = vmlaq_n_s32(acc1, p2, scales[2 * j + 1]);
    }
    return d * static_cast<float>(vaddvq_s32(vaddq_s32(acc0, acc1))) - dmin * static_cast<float>(vaddvq_s32(prod));
}

static inline float q6_block_dot(const BlockQ6_K& blk, const int8x16_t ys[16],
                                 const int16x8_t& q8s0, const int16x8_t& q8s1, float yd) {
    const uint8x16_t m4b   = vdupq_n_u8(0xF);
    const uint8x16_t mone  = vdupq_n_u8(3);
    const int32x4_t  vzero = vdupq_n_s32(0);

    const float d_all = fp16_to_fp32(blk.d);
    const int8_t* scale = blk.scales;
    const int8x16_t scv = vld1q_s8(scale);
    const int16x8_t sc0 = vmovl_s8(vget_low_s8(scv));
    const int16x8_t sc1 = vmovl_s8(vget_high_s8(scv));

    const int32x4_t prod = vaddq_s32(
        vaddq_s32(vmull_s16(vget_low_s16(q8s0), vget_low_s16(sc0)),
                  vmull_s16(vget_high_s16(q8s0), vget_high_s16(sc0))),
        vaddq_s32(vmull_s16(vget_low_s16(q8s1), vget_low_s16(sc1)),
                  vmull_s16(vget_high_s16(q8s1), vget_high_s16(sc1))));
    const int32_t isum_mins = vaddvq_s32(prod);

    const uint8_t* q6 = blk.ql;
    const uint8_t* qh = blk.qh;
    int32x4_t acc0 = vzero;
    int32x4_t acc1 = vzero;
    int ys_idx = 0;

    for (int j = 0; j < 2; ++j) {
        const uint8x16_t qh0 = vld1q_u8(qh);
        const uint8x16_t qh1 = vld1q_u8(qh + 16);
        qh += 32;

        const uint8x16_t ql0 = vld1q_u8(q6);
        const uint8x16_t ql1 = vld1q_u8(q6 + 16);
        const uint8x16_t ql2 = vld1q_u8(q6 + 32);
        const uint8x16_t ql3 = vld1q_u8(q6 + 48);
        q6 += 64;

        const int8x16_t b0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(mone, qh0), 4)));
        const int8x16_t b1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(mone, qh1), 4)));
        const int8x16_t b2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m4b), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh0, 2)), 4)));
        const int8x16_t b3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m4b), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh1, 2)), 4)));

        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b0, ys[ys_idx + 0]), scale[0]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b1, ys[ys_idx + 1]), scale[1]);
        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b2, ys[ys_idx + 2]), scale[2]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b3, ys[ys_idx + 3]), scale[3]);
        ys_idx += 4;
        scale += 4;

        const int8x16_t b4 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh0, 4)), 4)));
        const int8x16_t b5 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh1, 4)), 4)));
        const int8x16_t b6 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh0, 6)), 4)));
        const int8x16_t b7 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3, 4), vshlq_n_u8(vandq_u8(mone, vshrq_n_u8(qh1, 6)), 4)));

        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b4, ys[ys_idx + 0]), scale[0]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b5, ys[ys_idx + 1]), scale[1]);
        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, b6, ys[ys_idx + 2]), scale[2]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, b7, ys[ys_idx + 3]), scale[3]);
        ys_idx += 4;
        scale += 4;
    }
    return d_all * yd * static_cast<float>(vaddvq_s32(vaddq_s32(acc0, acc1)) - 32 * isum_mins);
}

static inline void load_q8_block(const BlockQ8_K& blk, int8x16_t ys[16]) {
    const int8_t* q8 = blk.qs;
    for (int k = 0; k < 16; ++k) ys[k] = vld1q_s8(q8 + k * 16);
}

float vec_dot_q3_K_q8_K(const BlockQ3_K* x, const BlockQ8_K* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float sum = 0.0f;
    int8x16_t ys[16];
    for (int64_t i = 0; i < nb; ++i) {
        load_q8_block(y[i], ys);
        sum += y[i].d * fp16_to_fp32(x[i].d) * static_cast<float>(q3_block_dot(x[i], ys));
    }
    return sum;
}

float vec_dot_q4_K_q8_K(const BlockQ4_K* x, const BlockQ8_K* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float sum = 0.0f;
    int8x16_t ys[16];
    for (int64_t i = 0; i < nb; ++i) {
        load_q8_block(y[i], ys);
        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));
        sum += q4_block_dot(x[i], ys, q8sums, y[i].d);
    }
    return sum;
}

float vec_dot_q6_K_q8_K(const BlockQ6_K* x, const BlockQ8_K* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float sum = 0.0f;
    int8x16_t ys[16];
    for (int64_t i = 0; i < nb; ++i) {
        load_q8_block(y[i], ys);
        const int16x8_t q8s0 = vld1q_s16(y[i].bsums);
        const int16x8_t q8s1 = vld1q_s16(y[i].bsums + 8);
        sum += q6_block_dot(x[i], ys, q8s0, q8s1, y[i].d);
    }
    return sum;
}

void gemv_4rows_q3_K(const BlockQ3_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]) {
    const BlockQ3_K* r1 = row0 + nb;
    const BlockQ3_K* r2 = row0 + 2 * nb;
    const BlockQ3_K* r3 = row0 + 3 * nb;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int8x16_t ys[16];
    for (int64_t i = 0; i < nb; ++i) {
        load_q8_block(y[i], ys);
        const float yd = y[i].d;
        s0 += yd * fp16_to_fp32(row0[i].d) * static_cast<float>(q3_block_dot(row0[i], ys));
        s1 += yd * fp16_to_fp32(r1[i].d)   * static_cast<float>(q3_block_dot(r1[i], ys));
        s2 += yd * fp16_to_fp32(r2[i].d)   * static_cast<float>(q3_block_dot(r2[i], ys));
        s3 += yd * fp16_to_fp32(r3[i].d)   * static_cast<float>(q3_block_dot(r3[i], ys));
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

void gemv_4rows_q4_K(const BlockQ4_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]) {
    const BlockQ4_K* r1 = row0 + nb;
    const BlockQ4_K* r2 = row0 + 2 * nb;
    const BlockQ4_K* r3 = row0 + 3 * nb;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int8x16_t ys[16];
    for (int64_t i = 0; i < nb; ++i) {
        load_q8_block(y[i], ys);
        const float yd = y[i].d;
        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));
        s0 += q4_block_dot(row0[i], ys, q8sums, yd);
        s1 += q4_block_dot(r1[i],   ys, q8sums, yd);
        s2 += q4_block_dot(r2[i],   ys, q8sums, yd);
        s3 += q4_block_dot(r3[i],   ys, q8sums, yd);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

void gemv_4rows_q6_K(const BlockQ6_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]) {
    const BlockQ6_K* r1 = row0 + nb;
    const BlockQ6_K* r2 = row0 + 2 * nb;
    const BlockQ6_K* r3 = row0 + 3 * nb;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int8x16_t ys[16];
    for (int64_t i = 0; i < nb; ++i) {
        load_q8_block(y[i], ys);
        const float yd = y[i].d;
        const int16x8_t q8s0 = vld1q_s16(y[i].bsums);
        const int16x8_t q8s1 = vld1q_s16(y[i].bsums + 8);
        s0 += q6_block_dot(row0[i], ys, q8s0, q8s1, yd);
        s1 += q6_block_dot(r1[i],   ys, q8s0, q8s1, yd);
        s2 += q6_block_dot(r2[i],   ys, q8s0, q8s1, yd);
        s3 += q6_block_dot(r3[i],   ys, q8s0, q8s1, yd);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// Unpack-once block-outer multi-token 4-row GEMM primitives (dramatically faster prefill on Q3_K, Q4_K, Q6_K)
static inline int32_t dot16_i8_sc16(const int8_t w[QK_K], const int8_t sc[16], const int8x16_t ys[16]) {
    const int32x4_t vzero = vdupq_n_s32(0);
    int32x4_t acc0 = vzero;
    int32x4_t acc1 = vzero;
    int32x4_t acc2 = vzero;
    int32x4_t acc3 = vzero;
    for (int s = 0; s < 16; s += 4) {
        acc0 = vmlaq_n_s32(acc0, vdotq_s32(vzero, vld1q_s8(w + (s + 0) * 16), ys[s + 0]), sc[s + 0]);
        acc1 = vmlaq_n_s32(acc1, vdotq_s32(vzero, vld1q_s8(w + (s + 1) * 16), ys[s + 1]), sc[s + 1]);
        acc2 = vmlaq_n_s32(acc2, vdotq_s32(vzero, vld1q_s8(w + (s + 2) * 16), ys[s + 2]), sc[s + 2]);
        acc3 = vmlaq_n_s32(acc3, vdotq_s32(vzero, vld1q_s8(w + (s + 3) * 16), ys[s + 3]), sc[s + 3]);
    }
    return vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
}

static void gemm_4rows_ntok_q3_K(const BlockQ3_K* row0,
                                 const BlockQ8_K* const* q8_ptrs,
                                 int n_tok,
                                 int64_t nb,
                                 float* out_stride4) {
    constexpr int kTile = 32;
    int8_t w[4][QK_K];
    int8_t sc[4][16];
    float bd[4];
    int8x16_t ys[16];

    for (int t0 = 0; t0 < n_tok; t0 += kTile) {
        const int nt = std::min(kTile, n_tok - t0);
        float sums[kTile][4] = {};
        for (int64_t i = 0; i < nb; ++i) {
            for (int r = 0; r < 4; ++r) {
                const BlockQ3_K& blk = row0[r * nb + i];
                bd[r] = fp16_to_fp32(blk.d);
                unpack_q3_K_block(blk, w[r], sc[r]);
            }
            for (int tt = 0; tt < nt; ++tt) {
                const BlockQ8_K& qb = q8_ptrs[t0 + tt][i];
                const float yd = qb.d;
                const int8_t* yptr = qb.qs;
                for (int s = 0; s < 16; ++s) ys[s] = vld1q_s8(yptr + s * 16);
                for (int r = 0; r < 4; ++r) {
                    sums[tt][r] += yd * bd[r] * static_cast<float>(dot16_i8_sc16(w[r], sc[r], ys));
                }
            }
        }
        for (int tt = 0; tt < nt; ++tt) {
            for (int r = 0; r < 4; ++r) out_stride4[(t0 + tt) * 4 + r] = sums[tt][r];
        }
    }
}

static void gemm_4rows_ntok_q4_K(const BlockQ4_K* row0,
                                 const BlockQ8_K* const* q8_ptrs,
                                 int n_tok,
                                 int64_t nb,
                                 float* out_stride4) {
    constexpr int kTile = 32;
    const int32x4_t mzero = vdupq_n_s32(0);
    int8_t w[4][QK_K];
    uint8_t sc[4][8], mn[4][8];
    int16x8_t mins_v[4];
    float bd[4], bdm[4];
    int8x16_t ys[16];

    for (int t0 = 0; t0 < n_tok; t0 += kTile) {
        const int nt = std::min(kTile, n_tok - t0);
        float sums[kTile][4] = {};
        for (int64_t i = 0; i < nb; ++i) {
            for (int r = 0; r < 4; ++r) {
                const BlockQ4_K& blk = row0[r * nb + i];
                bd[r]  = fp16_to_fp32(blk.d);
                bdm[r] = fp16_to_fp32(blk.dmin);
                unpack_q4_K_block(blk, w[r], sc[r], mn[r]);
                mins_v[r] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn[r])));
            }
            for (int tt = 0; tt < nt; ++tt) {
                const BlockQ8_K& qb = q8_ptrs[t0 + tt][i];
                const float yd = qb.d;
                const int16x8_t q8sums = vpaddq_s16(vld1q_s16(qb.bsums), vld1q_s16(qb.bsums + 8));
                const int8_t* yptr = qb.qs;
                for (int s = 0; s < 16; ++s) ys[s] = vld1q_s8(yptr + s * 16);
                for (int r = 0; r < 4; ++r) {
                    int32x4_t acc0 = mzero;
                    int32x4_t acc1 = mzero;
                    for (int s = 0; s < 8; s += 2) {
                        const int32x4_t p0 = vdotq_s32(
                            vdotq_s32(mzero, vld1q_s8(w[r] + (s + 0) * 32 + 0), ys[2 * (s + 0) + 0]),
                            vld1q_s8(w[r] + (s + 0) * 32 + 16), ys[2 * (s + 0) + 1]);
                        const int32x4_t p1 = vdotq_s32(
                            vdotq_s32(mzero, vld1q_s8(w[r] + (s + 1) * 32 + 0), ys[2 * (s + 1) + 0]),
                            vld1q_s8(w[r] + (s + 1) * 32 + 16), ys[2 * (s + 1) + 1]);
                        acc0 = vmlaq_n_s32(acc0, p0, static_cast<int32_t>(sc[r][s + 0]));
                        acc1 = vmlaq_n_s32(acc1, p1, static_cast<int32_t>(sc[r][s + 1]));
                    }
                    const int32x4_t prod = vaddq_s32(
                        vmull_s16(vget_low_s16(q8sums),  vget_low_s16(mins_v[r])),
                        vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins_v[r])));
                    const float d  = yd * bd[r];
                    const float dm = yd * bdm[r];
                    sums[tt][r] += d * static_cast<float>(vaddvq_s32(vaddq_s32(acc0, acc1))) -
                                   dm * static_cast<float>(vaddvq_s32(prod));
                }
            }
        }
        for (int tt = 0; tt < nt; ++tt) {
            for (int r = 0; r < 4; ++r) out_stride4[(t0 + tt) * 4 + r] = sums[tt][r];
        }
    }
}

static void gemm_4rows_ntok_q6_K(const BlockQ6_K* row0,
                                 const BlockQ8_K* const* q8_ptrs,
                                 int n_tok,
                                 int64_t nb,
                                 float* out_stride4) {
    constexpr int kTile = 32;
    int8_t w[4][QK_K];
    const int8_t* sc_ptr[4];
    int16x8_t sc0[4], sc1[4];
    float bd[4];
    int8x16_t ys[16];

    for (int t0 = 0; t0 < n_tok; t0 += kTile) {
        const int nt = std::min(kTile, n_tok - t0);
        float sums[kTile][4] = {};
        for (int64_t i = 0; i < nb; ++i) {
            for (int r = 0; r < 4; ++r) {
                const BlockQ6_K& blk = row0[r * nb + i];
                bd[r]     = fp16_to_fp32(blk.d);
                sc_ptr[r] = blk.scales;
                const int8x16_t scv = vld1q_s8(blk.scales);
                sc0[r] = vmovl_s8(vget_low_s8(scv));
                sc1[r] = vmovl_s8(vget_high_s8(scv));
                unpack_q6_K_block_u6(blk, w[r]);
            }
            for (int tt = 0; tt < nt; ++tt) {
                const BlockQ8_K& qb = q8_ptrs[t0 + tt][i];
                const float yd = qb.d;
                const int16x8_t q8s0 = vld1q_s16(qb.bsums);
                const int16x8_t q8s1 = vld1q_s16(qb.bsums + 8);
                const int8_t* yptr = qb.qs;
                for (int s = 0; s < 16; ++s) ys[s] = vld1q_s8(yptr + s * 16);
                for (int r = 0; r < 4; ++r) {
                    const int32x4_t prod = vaddq_s32(
                        vaddq_s32(vmull_s16(vget_low_s16(q8s0), vget_low_s16(sc0[r])),
                                  vmull_s16(vget_high_s16(q8s0), vget_high_s16(sc0[r]))),
                        vaddq_s32(vmull_s16(vget_low_s16(q8s1), vget_low_s16(sc1[r])),
                                  vmull_s16(vget_high_s16(q8s1), vget_high_s16(sc1[r]))));
                    const int32_t dot_i = dot16_i8_sc16(w[r], sc_ptr[r], ys);
                    sums[tt][r] += bd[r] * yd * static_cast<float>(dot_i - 32 * vaddvq_s32(prod));
                }
            }
        }
        for (int tt = 0; tt < nt; ++tt) {
            for (int r = 0; r < 4; ++r) out_stride4[(t0 + tt) * 4 + r] = sums[tt][r];
        }
    }
}

void gemm_4rows_tokens(TensorType tp,
                       const void* row0_ptr,
                       const BlockQ8_K* const* q8_ptrs,
                       int n_tok,
                       int64_t cols,
                       float* out_stride4) {
    if (n_tok <= 0) return;
    if (n_tok == 1) {
        dot_4rows_q8(tp, row0_ptr, q8_ptrs[0], cols, out_stride4);
        return;
    }
    const int64_t nb = cols / QK_K;
    if (tp == TensorType::Q3_K) {
        gemm_4rows_ntok_q3_K(static_cast<const BlockQ3_K*>(row0_ptr), q8_ptrs, n_tok, nb, out_stride4);
    } else if (tp == TensorType::Q4_K) {
        gemm_4rows_ntok_q4_K(static_cast<const BlockQ4_K*>(row0_ptr), q8_ptrs, n_tok, nb, out_stride4);
    } else if (tp == TensorType::Q6_K) {
        gemm_4rows_ntok_q6_K(static_cast<const BlockQ6_K*>(row0_ptr), q8_ptrs, n_tok, nb, out_stride4);
    }
}

float vec_dot_f32(const float* x, const float* y, int64_t k) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 8 <= k; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(x + i),     vld1q_f32(y + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(x + i + 4), vld1q_f32(y + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < k; ++i) s += x[i] * y[i];
    return s;
}

static void eval_row_range(const TensorInfo& W, const BlockQ8_K* x_q8, const float* x_f32,
                           float* y_out, int64_t r0, int64_t r1) {
    const int64_t cols = static_cast<int64_t>(W.dims[0]);
    const int64_t nb   = cols / QK_K;
    if (W.type == TensorType::Q4_K) {
        const BlockQ4_K* base = static_cast<const BlockQ4_K*>(W.data);
        int64_t r = r0;
        for (; r + 4 <= r1; r += 4) gemv_4rows_q4_K(base + r * nb, x_q8, nb, y_out + r);
        for (; r < r1; ++r) y_out[r] = vec_dot_q4_K_q8_K(base + r * nb, x_q8, cols);
    } else if (W.type == TensorType::Q6_K) {
        const BlockQ6_K* base = static_cast<const BlockQ6_K*>(W.data);
        int64_t r = r0;
        for (; r + 4 <= r1; r += 4) gemv_4rows_q6_K(base + r * nb, x_q8, nb, y_out + r);
        for (; r < r1; ++r) y_out[r] = vec_dot_q6_K_q8_K(base + r * nb, x_q8, cols);
    } else if (W.type == TensorType::Q3_K) {
        const BlockQ3_K* base = static_cast<const BlockQ3_K*>(W.data);
        int64_t r = r0;
        for (; r + 4 <= r1; r += 4) gemv_4rows_q3_K(base + r * nb, x_q8, nb, y_out + r);
        for (; r < r1; ++r) y_out[r] = vec_dot_q3_K_q8_K(base + r * nb, x_q8, cols);
    } else if (W.type == TensorType::F32) {
        const float* base = static_cast<const float*>(W.data);
        for (int64_t r = r0; r < r1; ++r) y_out[r] = vec_dot_f32(base + r * cols, x_f32, cols);
    }
}

void matvec_quant(M4ThreadPool& pool,
                  const TensorInfo& W,
                  const BlockQ8_K* x_q8,
                  const float* x_f32,
                  float* y_out) {
    const int64_t rows = static_cast<int64_t>(W.dims[1]);
    pool.parallel_for(rows, 16, [&](int, int64_t r0, int64_t r1) {
        eval_row_range(W, x_q8, x_f32, y_out, r0, r1);
    });
}

void matvec_multi_quant(M4ThreadPool& pool,
                        const MatVecTarget* targets,
                        int n_targets,
                        const BlockQ8_K* x_q8,
                        const float* x_f32) {
    int64_t total_rows = 0;
    for (int t = 0; t < n_targets; ++t) total_rows += static_cast<int64_t>(targets[t].W->dims[1]);

    pool.parallel_for(total_rows, 16, [&](int, int64_t g0, int64_t g1) {
        int64_t off = 0;
        for (int t = 0; t < n_targets; ++t) {
            const int64_t rows = static_cast<int64_t>(targets[t].W->dims[1]);
            const int64_t lo = std::max<int64_t>(0, g0 - off);
            const int64_t hi = std::min<int64_t>(rows, g1 - off);
            if (lo < hi) {
                eval_row_range(*targets[t].W, x_q8, x_f32, targets[t].y_out, lo, hi);
            }
            off += rows;
            if (off >= g1) break;
        }
    });
}

void matmul_quant(M4ThreadPool& pool,
                  const TensorInfo& W,
                  const float* X,
                  const BlockQ8_K* X_q8,
                  float* Y,
                  int64_t n_tokens,
                  std::vector<float>& scratch) {
    if (n_tokens == 1) {
        matvec_quant(pool, W, X_q8, X, Y);
        return;
    }

    const int64_t cols = static_cast<int64_t>(W.dims[0]);
    const int64_t rows = static_cast<int64_t>(W.dims[1]);
    const int64_t nb   = cols / QK_K;

    if (n_tokens >= 16 && W.type != TensorType::F32) {
        constexpr int64_t kTileRows = 512;
        if (scratch.size() < static_cast<size_t>(kTileRows * cols)) {
            scratch.resize(static_cast<size_t>(kTileRows * cols));
        }
        for (int64_t r0 = 0; r0 < rows; r0 += kTileRows) {
            const int64_t tile_r = std::min(kTileRows, rows - r0);
            pool.parallel_for(tile_r, 8, [&](int, int64_t i0, int64_t i1) {
                for (int64_t i = i0; i < i1; ++i) {
                    const int64_t r = r0 + i;
                    float* dst = scratch.data() + i * cols;
                    if (W.type == TensorType::Q4_K) {
                        dequant_row_q4_K(static_cast<const BlockQ4_K*>(W.data) + r * nb, dst, cols);
                    } else if (W.type == TensorType::Q6_K) {
                        dequant_row_q6_K(static_cast<const BlockQ6_K*>(W.data) + r * nb, dst, cols);
                    } else if (W.type == TensorType::Q3_K) {
                        dequant_row_q3_K(static_cast<const BlockQ3_K*>(W.data) + r * nb, dst, cols);
                    }
                }
            });
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(n_tokens), static_cast<int>(tile_r), static_cast<int>(cols),
                        1.0f, X, static_cast<int>(cols),
                        scratch.data(), static_cast<int>(cols),
                        0.0f, Y + r0, static_cast<int>(rows));
        }
        return;
    }

    if (W.type == TensorType::F32) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(n_tokens), static_cast<int>(rows), static_cast<int>(cols),
                    1.0f, X, static_cast<int>(cols),
                    static_cast<const float*>(W.data), static_cast<int>(cols),
                    0.0f, Y, static_cast<int>(rows));
        return;
    }

    if (W.type == TensorType::Q4_K) {
        const BlockQ4_K* base = static_cast<const BlockQ4_K*>(W.data);
        pool.parallel_for(rows, 8, [&](int, int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const BlockQ4_K* wrow = base + r * nb;
                for (int64_t t = 0; t < n_tokens; ++t) {
                    Y[t * rows + r] = vec_dot_q4_K_q8_K(wrow, X_q8 + t * nb, cols);
                }
            }
        });
    } else if (W.type == TensorType::Q6_K) {
        const BlockQ6_K* base = static_cast<const BlockQ6_K*>(W.data);
        pool.parallel_for(rows, 8, [&](int, int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const BlockQ6_K* wrow = base + r * nb;
                for (int64_t t = 0; t < n_tokens; ++t) {
                    Y[t * rows + r] = vec_dot_q6_K_q8_K(wrow, X_q8 + t * nb, cols);
                }
            }
        });
    } else if (W.type == TensorType::Q3_K) {
        const BlockQ3_K* base = static_cast<const BlockQ3_K*>(W.data);
        pool.parallel_for(rows, 8, [&](int, int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const BlockQ3_K* wrow = base + r * nb;
                for (int64_t t = 0; t < n_tokens; ++t) {
                    Y[t * rows + r] = vec_dot_q3_K_q8_K(wrow, X_q8 + t * nb, cols);
                }
            }
        });
    }
}

static inline float dot_i8x16_f32(int8x16_t v, const float* q) {
    const int16x8_t lo = vmovl_s8(vget_low_s8(v));
    const int16x8_t hi = vmovl_s8(vget_high_s8(v));
    float32x4_t acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vld1q_f32(q +  0));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(q +  4));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vld1q_f32(q +  8));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(q + 12));
    return vaddvq_f32(acc);
}

static inline void mad_i8x16_f32(int8x16_t v, const float32x4_t vwd, float* out) {
    const int16x8_t lo = vmovl_s8(vget_low_s8(v));
    const int16x8_t hi = vmovl_s8(vget_high_s8(v));
    vst1q_f32(out +  0, vfmaq_f32(vld1q_f32(out +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vwd));
    vst1q_f32(out +  4, vfmaq_f32(vld1q_f32(out +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vwd));
    vst1q_f32(out +  8, vfmaq_f32(vld1q_f32(out +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vwd));
    vst1q_f32(out + 12, vfmaq_f32(vld1q_f32(out + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vwd));
}

float vec_dot_f32_q6_0(const float* q, const BlockQ6_0* k_row, int64_t head_dim) {
    const int64_t nb = head_dim / QK6_0;
    float total = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(k_row[i].d);
        int8x16_t lo16, hi16;
        unpack_q6_0_block(k_row[i], lo16, hi16);
        total += d * (dot_i8x16_f32(lo16, q) + dot_i8x16_f32(hi16, q + QK6_0 / 2));
        q += QK6_0;
    }
    return total;
}

void vec_mad_f32_q6_0(float* out, float weight, const BlockQ6_0* v_row, int64_t head_dim) {
    const int64_t nb = head_dim / QK6_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float32x4_t vwd = vdupq_n_f32(weight * fp16_to_fp32(v_row[i].d));
        int8x16_t lo16, hi16;
        unpack_q6_0_block(v_row[i], lo16, hi16);
        mad_i8x16_f32(lo16, vwd, out);
        mad_i8x16_f32(hi16, vwd, out + QK6_0 / 2);
        out += QK6_0;
    }
}

bool verify_quant_kernels() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::uniform_int_distribution<int> bdist(0, 255);

    constexpr int K = 2048;
    constexpr int NB = K / QK_K;
    std::vector<float> x(K), w_f32(K);
    for (auto& v : x) v = dist(rng);

    std::vector<BlockQ8_K> x_q8_ref(NB), x_q8_neon(NB);
    quantize_row_q8_K_scalar(x.data(), x_q8_ref.data(), K);
    quantize_row_q8_K(x.data(), x_q8_neon.data(), K);
    for (int i = 0; i < NB; ++i) {
        if (std::fabs(x_q8_ref[i].d - x_q8_neon[i].d) > 1e-6f) return false;
        for (int j = 0; j < QK_K; ++j) {
            if (x_q8_ref[i].qs[j] != x_q8_neon[i].qs[j]) return false;
        }
    }

    std::vector<float> x_deq(K);
    for (int i = 0; i < NB; ++i) {
        for (int j = 0; j < QK_K; ++j) x_deq[i * QK_K + j] = x_q8_neon[i].d * static_cast<float>(x_q8_neon[i].qs[j]);
    }

    // Q3_K 1-row + 4-row check
    std::vector<BlockQ3_K> q3(4 * NB);
    for (auto& b : q3) {
        for (auto& c : b.hmask) c = static_cast<uint8_t>(bdist(rng));
        for (auto& c : b.qs)    c = static_cast<uint8_t>(bdist(rng));
        for (auto& c : b.scales) c = static_cast<uint8_t>(bdist(rng));
        b.d = fp32_to_fp16(0.05f);
    }
    float out4[4];
    gemv_4rows_q3_K(q3.data(), x_q8_neon.data(), NB, out4);
    for (int r = 0; r < 4; ++r) {
        dequant_row_q3_K(q3.data() + r * NB, w_f32.data(), K);
        float ref_f = vec_dot_f32(w_f32.data(), x_deq.data(), K);
        float d1 = vec_dot_q3_K_q8_K(q3.data() + r * NB, x_q8_neon.data(), K);
        if (std::fabs(ref_f - d1) > 1e-3f) { std::fprintf(stderr, "q3 fail r=%d ref=%f d1=%f\n", r, ref_f, d1); return false; }
        if (std::fabs(d1 - out4[r]) > 1e-4f) { std::fprintf(stderr, "q3 4row fail r=%d d1=%f out4=%f\n", r, d1, out4[r]); return false; }
    }

    // Q4_K 1-row + 4-row check
    std::vector<BlockQ4_K> q4(4 * NB);
    for (auto& b : q4) {
        b.d = fp32_to_fp16(0.04f);
        b.dmin = fp32_to_fp16(0.02f);
        for (auto& c : b.scales) c = static_cast<uint8_t>(bdist(rng));
        for (auto& c : b.qs) c = static_cast<uint8_t>(bdist(rng));
    }
    gemv_4rows_q4_K(q4.data(), x_q8_neon.data(), NB, out4);
    for (int r = 0; r < 4; ++r) {
        dequant_row_q4_K(q4.data() + r * NB, w_f32.data(), K);
        float ref_f = vec_dot_f32(w_f32.data(), x_deq.data(), K);
        float d1 = vec_dot_q4_K_q8_K(q4.data() + r * NB, x_q8_neon.data(), K);
        if (std::fabs(ref_f - d1) > 1e-3f) { std::fprintf(stderr, "q4 fail r=%d ref=%f d1=%f\n", r, ref_f, d1); return false; }
        if (std::fabs(d1 - out4[r]) > 1e-4f) { std::fprintf(stderr, "q4 4row fail r=%d d1=%f out4=%f\n", r, d1, out4[r]); return false; }
    }

    // Q6_K 1-row + 4-row check
    std::vector<BlockQ6_K> q6(4 * NB);
    for (auto& b : q6) {
        b.d = fp32_to_fp16(0.03f);
        for (auto& c : b.ql) c = static_cast<uint8_t>(bdist(rng));
        for (auto& c : b.qh) c = static_cast<uint8_t>(bdist(rng));
        for (auto& c : b.scales) c = static_cast<int8_t>(bdist(rng) % 63 - 31);
    }
    gemv_4rows_q6_K(q6.data(), x_q8_neon.data(), NB, out4);
    for (int r = 0; r < 4; ++r) {
        dequant_row_q6_K(q6.data() + r * NB, w_f32.data(), K);
        float ref_f = vec_dot_f32(w_f32.data(), x_deq.data(), K);
        float d1 = vec_dot_q6_K_q8_K(q6.data() + r * NB, x_q8_neon.data(), K);
        if (std::fabs(ref_f - d1) > 1e-3f) { std::fprintf(stderr, "q6 fail r=%d ref=%f d1=%f\n", r, ref_f, d1); return false; }
        if (std::fabs(d1 - out4[r]) > 1e-4f) { std::fprintf(stderr, "q6 4row fail r=%d d1=%f out4=%f\n", r, d1, out4[r]); return false; }
    }

    // Multi-token gemm_4rows_tokens check across Q3_K, Q4_K, Q6_K (9 tokens)
    constexpr int kTestTok = 9;
    std::vector<BlockQ8_K> tx_q8(kTestTok * NB);
    const BlockQ8_K* tptrs[kTestTok];
    for (int t = 0; t < kTestTok; ++t) {
        for (int j = 0; j < K; ++j) w_f32[j] = dist(rng);
        quantize_row_q8_K(w_f32.data(), tx_q8.data() + t * NB, K);
        tptrs[t] = tx_q8.data() + t * NB;
    }
    std::vector<float> mout(kTestTok * 4);
    for (auto tp : {TensorType::Q3_K, TensorType::Q4_K, TensorType::Q6_K}) {
        const void* ptr = (tp == TensorType::Q3_K) ? static_cast<const void*>(q3.data()) :
                          (tp == TensorType::Q4_K) ? static_cast<const void*>(q4.data()) :
                                                     static_cast<const void*>(q6.data());
        gemm_4rows_tokens(tp, ptr, tptrs, kTestTok, K, mout.data());
        for (int t = 0; t < kTestTok; ++t) {
            dot_4rows_q8(tp, ptr, tptrs[t], K, out4);
            for (int r = 0; r < 4; ++r) {
                if (std::fabs(mout[t * 4 + r] - out4[r]) > 1e-4f) {
                    std::fprintf(stderr, "gemm_4rows_tokens fail tp=%d t=%d r=%d mout=%f out4=%f\n",
                                 static_cast<int>(tp), t, r, mout[t * 4 + r], out4[r]);
                    return false;
                }
            }
        }
    }

    // Q6_0 KV dot + mad check
    std::vector<BlockQ6_0> q60(K / QK6_0);
    quantize_row_q6_0(x.data(), q60.data(), K);
    dequant_row_q6_0(q60.data(), w_f32.data(), K);
    float q60_ref = vec_dot_f32(w_f32.data(), x.data(), K);
    float q60_dot = vec_dot_f32_q6_0(x.data(), q60.data(), K);
    if (std::fabs(q60_ref - q60_dot) > 1e-3f) return false;
    std::vector<float> mad_out(K, 0.25f);
    vec_mad_f32_q6_0(mad_out.data(), 0.75f, q60.data(), K);
    for (int j = 0; j < K; ++j) {
        if (std::fabs(mad_out[j] - (0.25f + 0.75f * w_f32[j])) > 1e-5f) return false;
    }

    return true;
}

} // namespace ornith
