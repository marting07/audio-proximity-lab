#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define AUDIOPROX_NEON 1
#endif

namespace kernels {
#ifdef AUDIOPROX_NEON
constexpr bool available = true;
#else
constexpr bool available = false;
#endif
inline bool select(const std::string& name) {
    if (name == "auto") return available;
    if (name == "portable") return false;
    if (name == "neon" && available) return true;
    throw std::invalid_argument("Unsupported SIMD kernel");
}

#ifdef AUDIOPROX_NEON
template<int words>
inline int short_bits(const uint64_t* x, const uint64_t* y) {
    uint8x16_t counts = vdupq_n_u8(0);
    for (int i = 0; i + 1 < words; i += 2) {
        auto d = veorq_u64(vld1q_u64(x+i), vld1q_u64(y+i));
        counts = vaddq_u8(counts, vcntq_u8(vreinterpretq_u8_u64(d)));
    }
    int result = vaddlvq_u8(counts);
    if constexpr (words % 2) result += __builtin_popcountll(x[words-1] ^ y[words-1]);
    return result;
}
#endif

inline int bits(const uint64_t* x, const uint64_t* y, int n, bool neon) {
    int sum = 0, j = 0;
#ifdef AUDIOPROX_NEON
    if (neon) {
        if (n == 6) return short_bits<6>(x, y);
        if (n == 9) return short_bits<9>(x, y);
        // Each byte lane can safely accumulate 31 counts of at most eight.
        while (j + 1 < n) {
            int end = j + std::min(62, n - j);
            uint8x16_t accum = vdupq_n_u8(0);
            for (; j + 1 < end; j += 2) {
                auto diff = veorq_u64(vld1q_u64(x + j), vld1q_u64(y + j));
                accum = vaddq_u8(accum, vcntq_u8(vreinterpretq_u8_u64(diff)));
            }
            sum += vaddlvq_u8(accum);
        }
    }
#endif
    for (; j < n; ++j) sum += __builtin_popcountll(x[j] ^ y[j]);
    return sum;
}

inline int quantized(const uint8_t* x, const uint8_t* y, int n, bool neon) {
    int sum = 0, j = 0;
#ifdef AUDIOPROX_NEON
    if (neon) {
        uint32x4_t accum = vdupq_n_u32(0);
        for (; j <= n - 16; j += 16) {
            auto d = vabdq_u8(vld1q_u8(x + j), vld1q_u8(y + j));
            auto lo = vget_low_u8(d), hi = vget_high_u8(d);
            accum = vpadalq_u16(accum, vmull_u8(lo, lo));
            accum = vpadalq_u16(accum, vmull_u8(hi, hi));
        }
        sum = int(vaddvq_u32(accum));
    }
#endif
    for (; j < n; ++j) {
        int d = int(x[j]) - int(y[j]);
        sum += d * d;
    }
    return sum;
}

inline double l2(const double* x, const double* y, int n, bool neon) {
    double lanes[8] = {};
    int j = 0;
#ifdef AUDIOPROX_NEON
    if (neon) {
        float64x2_t acc[4] = {};
        for (; j <= n - 8; j += 8) {
            for (int r = 0; r < 4; ++r) {
                auto d = vsubq_f64(vld1q_f64(x + j + 2*r), vld1q_f64(y + j + 2*r));
                acc[r] = vaddq_f64(acc[r], vmulq_f64(d, d));
            }
        }
        for (int r = 0; r < 4; ++r) vst1q_f64(lanes + 2*r, acc[r]);
    } else
#endif
    {
        for (; j <= n - 8; j += 8) {
            for (int r = 0; r < 8; ++r) {
                double d = x[j+r] - y[j+r];
                lanes[r] += d*d;
            }
        }
    }
    double sum = std::accumulate(lanes, lanes+8, 0.0);
    for (; j < n; ++j) {
        double d = x[j] - y[j];
        sum += d*d;
    }
    return std::sqrt(sum);
}
}  // namespace kernels
