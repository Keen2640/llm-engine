#include "llm/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "llm/common.h"
#include "llm/threads.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LLM_HAVE_AVX2_KERNEL 1
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#define LLM_HAVE_NEON_KERNEL 1
#include <arm_neon.h>
#endif

namespace llm {

const char* quant_name(QuantType t) { return t == QuantType::Q8_0 ? "q8_0" : "q4_0"; }

// ---- quantize / dequantize (ggml's reference rounding) ------------------------------------------

void quantize_row_q8_0(const float* x, BlockQ8_0* y, std::size_t n) {
  LLM_CHECK(n % kQBlock == 0, "Q8_0 rows must be a multiple of 32 values");
  for (std::size_t b = 0; b < n / kQBlock; ++b, x += kQBlock) {
    float amax = 0.0f;
    for (std::size_t j = 0; j < kQBlock; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[b].d = fp32_to_fp16(d);
    for (std::size_t j = 0; j < kQBlock; ++j) y[b].qs[j] = static_cast<int8_t>(std::round(x[j] * id));
  }
}

void quantize_row_q4_0(const float* x, BlockQ4_0* y, std::size_t n) {
  LLM_CHECK(n % kQBlock == 0, "Q4_0 rows must be a multiple of 32 values");
  for (std::size_t b = 0; b < n / kQBlock; ++b, x += kQBlock) {
    float amax = 0.0f, max = 0.0f;  // the value with the largest magnitude, sign kept (first one on ties)
    for (std::size_t j = 0; j < kQBlock; ++j)
      if (amax < std::fabs(x[j])) {
        amax = std::fabs(x[j]);
        max = x[j];
      }
    const float d = max / -8.0f;  // so that `max` maps to q = 0, i.e. value -8 * d
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[b].d = fp32_to_fp16(d);
    for (std::size_t j = 0; j < kQBlock / 2; ++j) {
      const int q0 = std::min(15, static_cast<int>(x[j] * id + 8.5f));  // truncation, as in ggml
      const int q1 = std::min(15, static_cast<int>(x[j + kQBlock / 2] * id + 8.5f));
      y[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

void dequantize_row_q8_0(const BlockQ8_0* x, float* y, std::size_t n) {
  for (std::size_t b = 0; b < n / kQBlock; ++b) {
    const float d = fp16_to_fp32(x[b].d);
    for (std::size_t j = 0; j < kQBlock; ++j) y[b * kQBlock + j] = d * static_cast<float>(x[b].qs[j]);
  }
}

void dequantize_row_q4_0(const BlockQ4_0* x, float* y, std::size_t n) {
  for (std::size_t b = 0; b < n / kQBlock; ++b) {
    const float d = fp16_to_fp32(x[b].d);
    for (std::size_t j = 0; j < kQBlock / 2; ++j) {
      y[b * kQBlock + j] = d * static_cast<float>((x[b].qs[j] & 0x0F) - 8);
      y[b * kQBlock + j + kQBlock / 2] = d * static_cast<float>((x[b].qs[j] >> 4) - 8);
    }
  }
}

// ---- QMatrix ------------------------------------------------------------------------------------

std::size_t QMatrix::row_bytes() const {
  return (in_ / kQBlock) * (type_ == QuantType::Q8_0 ? sizeof(BlockQ8_0) : sizeof(BlockQ4_0));
}

QMatrix QMatrix::quantize(TensorView<const float> W, QuantType type) {
  LLM_CHECK(W.shape().rank() == 2 && W.is_contiguous(), "quantize needs a contiguous 2-D weight");
  QMatrix m;
  m.type_ = type;
  m.in_ = W.shape()[0];
  m.out_ = W.shape()[1];
  LLM_CHECK(m.in_ % kQBlock == 0, "row width " + std::to_string(m.in_) + " is not a multiple of 32");
  m.data_.resize(checked_mul(m.out_, m.row_bytes()));
  for (std::size_t o = 0; o < m.out_; ++o) {
    uint8_t* dst = m.data_.data() + o * m.row_bytes();
    if (type == QuantType::Q8_0)
      quantize_row_q8_0(W.row(o), reinterpret_cast<BlockQ8_0*>(dst), m.in_);
    else
      quantize_row_q4_0(W.row(o), reinterpret_cast<BlockQ4_0*>(dst), m.in_);
  }
  return m;
}

QMatrix QMatrix::from_blocks(QuantType type, std::size_t in, std::size_t out, const void* bytes,
                             std::size_t n_bytes) {
  QMatrix m;
  m.type_ = type;
  m.in_ = in;
  m.out_ = out;
  LLM_CHECK(in % kQBlock == 0, "row width " + std::to_string(in) + " is not a multiple of 32");
  LLM_CHECK(n_bytes == checked_mul(out, m.row_bytes()), "quantized tensor has the wrong number of bytes");
  m.data_.assign(static_cast<const uint8_t*>(bytes), static_cast<const uint8_t*>(bytes) + n_bytes);
  return m;
}

void QMatrix::dequantize_row(std::size_t o, float* dst) const {
  LLM_CHECK(o < out_, "row out of range");
  if (type_ == QuantType::Q8_0)
    dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(row(o)), dst, in_);
  else
    dequantize_row_q4_0(reinterpret_cast<const BlockQ4_0*>(row(o)), dst, in_);
}

// ---- integer dot products ------------------------------------------------------------------------
// Each kernel computes the dot product of one weight row (nb blocks) with up to 4 quantized token
// vectors at once, so a weight block is loaded (and for Q4_0 unpacked) once per 4 tokens.

namespace {

// xs[k] are token k's Q8_0 blocks and xd[k] their scales, already converted to float32 (once per
// token, instead of once per weight row).
using DotFn = void (*)(const uint8_t* w, const BlockQ8_0* const* xs, const float* const* xd, std::size_t kn,
                       std::size_t nb, float* r);

void dot_ref_q8(const uint8_t* wr, const BlockQ8_0* const* xs, const float* const* xd, std::size_t kn,
                std::size_t nb, float* r) {
  const auto* w = reinterpret_cast<const BlockQ8_0*>(wr);
  for (std::size_t k = 0; k < kn; ++k) {
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      int32_t s = 0;
      for (std::size_t j = 0; j < kQBlock; ++j) s += int32_t(w[b].qs[j]) * int32_t(xs[k][b].qs[j]);
      acc += static_cast<float>(s) * (fp16_to_fp32(w[b].d) * xd[k][b]);
    }
    r[k] = acc;
  }
}

void dot_ref_q4(const uint8_t* wr, const BlockQ8_0* const* xs, const float* const* xd, std::size_t kn,
                std::size_t nb, float* r) {
  const auto* w = reinterpret_cast<const BlockQ4_0*>(wr);
  for (std::size_t k = 0; k < kn; ++k) {
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      int32_t s = 0;
      for (std::size_t j = 0; j < kQBlock / 2; ++j) {
        s += ((w[b].qs[j] & 0x0F) - 8) * int32_t(xs[k][b].qs[j]);
        s += ((w[b].qs[j] >> 4) - 8) * int32_t(xs[k][b].qs[j + kQBlock / 2]);
      }
      acc += static_cast<float>(s) * (fp16_to_fp32(w[b].d) * xd[k][b]);
    }
    r[k] = acc;
  }
}

#ifdef LLM_HAVE_AVX2_KERNEL

// 32 int8 x 32 int8 -> 8 float partial sums. maddubs needs one unsigned operand, so move x's sign
// onto y and use |x| (|q| <= 127, so the pairwise int16 sums can't saturate).
__attribute__((target("avx2,fma,f16c"))) inline __m256 mul_sum_i8(__m256i x, __m256i y) {
  const __m256i ax = _mm256_sign_epi8(x, x);
  const __m256i sy = _mm256_sign_epi8(y, x);
  const __m256i dot16 = _mm256_maddubs_epi16(ax, sy);
  return _mm256_cvtepi32_ps(_mm256_madd_epi16(dot16, _mm256_set1_epi16(1)));
}

__attribute__((target("avx2,fma,f16c"))) inline float hsum8(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

template <bool Q4>
__attribute__((target("avx2,fma,f16c"))) void dot_avx2(const uint8_t* wr, const BlockQ8_0* const* xs,
                                                       const float* const* xd, std::size_t kn, std::size_t nb,
                                                       float* r) {
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (std::size_t b = 0; b < nb; ++b) {
    __m256i wv;
    float dw;
    if constexpr (Q4) {
      const auto& w = reinterpret_cast<const BlockQ4_0*>(wr)[b];
      const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qs));
      const __m256i both = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);  // low nibbles, then high
      wv = _mm256_sub_epi8(_mm256_and_si256(both, _mm256_set1_epi8(0x0F)), _mm256_set1_epi8(8));
      dw = _cvtsh_ss(w.d);  // F16C: one instruction instead of the portable bit-twiddling
    } else {
      const auto& w = reinterpret_cast<const BlockQ8_0*>(wr)[b];
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qs));
      dw = _cvtsh_ss(w.d);
    }
    for (std::size_t k = 0; k < kn; ++k) {
      const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[k][b].qs));
      acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(dw * xd[k][b]), mul_sum_i8(wv, xv), acc[k]);
    }
  }
  for (std::size_t k = 0; k < kn; ++k) r[k] = hsum8(acc[k]);
}

#endif

#ifdef LLM_HAVE_NEON_KERNEL

// 32 int8 x 32 int8 -> 4 int32 partial sums with base NEON (no dot-product extension needed):
// widening multiplies to int16 (two products add up to at most 2 * 127 * 127 < 32767), then
// pairwise widening adds to int32.
inline int32x4_t dot_i8(int8x16_t w0, int8x16_t w1, int8x16_t x0, int8x16_t x1) {
  int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
  p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
  int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
  p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
  return vpadalq_s16(vpaddlq_s16(p0), p1);
}

// AArch64 converts FP16 in hardware (fcvt): read the scale as __fp16.
inline float h2f(const uint16_t& h) {
  __fp16 v;
  std::memcpy(&v, &h, sizeof v);
  return static_cast<float>(v);
}

template <bool Q4>
void dot_neon(const uint8_t* wr, const BlockQ8_0* const* xs, const float* const* xd, std::size_t kn,
              std::size_t nb, float* r) {
  float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  for (std::size_t b = 0; b < nb; ++b) {
    int8x16_t w0, w1;
    float dw;
    if constexpr (Q4) {
      const auto& w = reinterpret_cast<const BlockQ4_0*>(wr)[b];
      const uint8x16_t v = vld1q_u8(w.qs);
      const int8x16_t eight = vdupq_n_s8(8);
      w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F))), eight);
      w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight);
      dw = h2f(w.d);
    } else {
      const auto& w = reinterpret_cast<const BlockQ8_0*>(wr)[b];
      w0 = vld1q_s8(w.qs);
      w1 = vld1q_s8(w.qs + 16);
      dw = h2f(w.d);
    }
    for (std::size_t k = 0; k < kn; ++k) {
      const BlockQ8_0& xb = xs[k][b];
      const int32x4_t s = dot_i8(w0, w1, vld1q_s8(xb.qs), vld1q_s8(xb.qs + 16));
      acc[k] = vfmaq_n_f32(acc[k], vcvtq_f32_s32(s), dw * xd[k][b]);
    }
  }
  for (std::size_t k = 0; k < kn; ++k) r[k] = vaddvq_f32(acc[k]);
}

#endif

DotFn pick(MatmulImpl impl, QuantType t) {
  const bool q4 = t == QuantType::Q4_0;
#ifdef LLM_HAVE_AVX2_KERNEL
  if (impl == MatmulImpl::Avx2) return q4 ? dot_avx2<true> : dot_avx2<false>;
#endif
#ifdef LLM_HAVE_NEON_KERNEL
  if (impl == MatmulImpl::Neon) return q4 ? dot_neon<true> : dot_neon<false>;
#endif
  return q4 ? dot_ref_q4 : dot_ref_q8;
}

}  // namespace

void matmul_q_with(MatmulImpl impl, const QMatrix& W, TensorView<const float> x, TensorView<float> y) {
  LLM_CHECK(!W.empty(), "matmul_q: empty weight");
  LLM_CHECK(x.shape().rank() == 2 && y.shape().rank() == 2 && x.is_contiguous() && y.is_contiguous(),
            "matmul_q needs contiguous 2-D tensors");
  const std::size_t in = W.in(), out = W.out(), n = x.shape()[1];
  LLM_CHECK(x.shape()[0] == in,
            "matmul_q: x width " + std::to_string(x.shape()[0]) + " != W input " + std::to_string(in));
  LLM_CHECK(y.shape()[0] == out && y.shape()[1] == n, "matmul_q: y must be {" + std::to_string(out) + ", " +
                                                          std::to_string(n) + "}, got " +
                                                          y.shape().to_string());
  LLM_CHECK(matmul_supported(impl),
            std::string("matmul kernel '") + matmul_name(impl) + "' is not supported on this CPU");
  const std::size_t nb = in / kQBlock;
  // quantize every token vector once (it's reused against every weight row)
  std::vector<BlockQ8_0> xq(checked_mul(n, nb));
  std::vector<float> xd(n * nb);
  // per token, so a long prompt quantizes in parallel too (otherwise this serial step caps the scaling)
  parallel_for(n, [&](std::size_t t0, std::size_t t1) {
    for (std::size_t t = t0; t < t1; ++t) {
      quantize_row_q8_0(x.row(t), xq.data() + t * nb, in);
      for (std::size_t b = 0; b < nb; ++b) xd[t * nb + b] = fp16_to_fp32(xq[t * nb + b].d);
    }
  });

  const DotFn dot = pick(impl, W.type());
  // rows per tile: ~256 KiB of quantized weights, which stay in L2 while every token block uses them
  const std::size_t tile = std::max<std::size_t>(1, (256 * 1024) / W.row_bytes());
  float* yd = y.data();
  // threads split the output rows (the quantized activations above are shared, read-only)
  parallel_for(
      out,
      [&](std::size_t r0, std::size_t r1) {
        for (std::size_t o0 = r0; o0 < r1; o0 += tile) {
          const std::size_t o1 = std::min(r1, o0 + tile);
          for (std::size_t t = 0; t < n; t += 4) {
            const std::size_t kn = std::min<std::size_t>(4, n - t);
            const BlockQ8_0* xs[4];
            const float* xds[4];
            for (std::size_t k = 0; k < kn; ++k) {
              xs[k] = xq.data() + (t + k) * nb;
              xds[k] = xd.data() + (t + k) * nb;
            }
            for (std::size_t o = o0; o < o1; ++o) {
              float r[4];
              dot(W.row(o), xs, xds, kn, nb, r);
              for (std::size_t k = 0; k < kn; ++k) yd[(t + k) * out + o] = r[k];
            }
          }
        }
      },
      16);
}

void matmul_q(const QMatrix& W, TensorView<const float> x, TensorView<float> y) {
  matmul_q_with(matmul_default(), W, x, y);
}

}  // namespace llm
