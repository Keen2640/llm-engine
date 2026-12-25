// Matrix multiplication kernels: y[:, t] = W x[:, t].
//
// W holds `out` rows of `in` floats and x holds `n` token vectors of `in` floats, both contiguous,
// so every output element is a dot product of two contiguous rows. That makes the reference
// loop simple, and it makes the SIMD kernel simple too:
//
//  * register blocking: each W row is loaded once per block of 4 tokens and multiplied into 4
//    accumulators, so a block does 4 FMAs per W load instead of 1;
//  * cache blocking: W is walked in tiles of rows small enough to stay in L2 while every token
//    block passes over them, so for a long prompt W is read from memory once per tile, not once
//    per token;
//  * a single token (decoding) is a matrix-vector product, bound by memory bandwidth; there the
//    kernel streams W once with 4 independent accumulators per row to hide FMA latency.
//
// The AVX2 kernel is compiled with a target attribute and chosen at run time, so one binary runs
// on any x86-64 CPU and takes the fast path where it can. On AArch64, NEON is part of the base
// architecture, so the NEON kernel (same blocking, 4-wide registers) is always available there.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "llm/common.h"
#include "llm/ops.h"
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

namespace {

void check_shapes(TensorView<const float> W, TensorView<const float> x, TensorView<float> y) {
  LLM_CHECK(W.shape().rank() == 2 && x.shape().rank() == 2 && y.shape().rank() == 2,
            "matmul needs 2-D tensors");
  const std::size_t in = W.shape()[0], out = W.shape()[1], n = x.shape()[1];
  LLM_CHECK(x.shape()[0] == in,
            "matmul: x width " + std::to_string(x.shape()[0]) + " != W input " + std::to_string(in));
  LLM_CHECK(y.shape()[0] == out && y.shape()[1] == n, "matmul: y must be {" + std::to_string(out) + ", " +
                                                          std::to_string(n) + "}, got " +
                                                          y.shape().to_string());
  LLM_CHECK(W.is_contiguous() && x.is_contiguous() && y.is_contiguous(), "matmul needs contiguous tensors");
}

void matmul_reference(const float* W, const float* x, float* y, std::size_t in, std::size_t out, std::size_t n,
                      std::size_t r0, std::size_t r1) {
  for (std::size_t t = 0; t < n; ++t) {
    const float* xt = x + t * in;
    for (std::size_t o = r0; o < r1; ++o) {
      const float* w = W + o * in;
      float acc = 0.0f;
      for (std::size_t i = 0; i < in; ++i) acc += w[i] * xt[i];
      y[t * out + o] = acc;
    }
  }
}

#ifdef LLM_HAVE_AVX2_KERNEL

__attribute__((target("avx2,fma"))) inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

// One W row against one token: 4 accumulators so consecutive FMAs don't wait on each other.
__attribute__((target("avx2,fma"))) float dot1(const float* w, const float* x, std::size_t in) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  std::size_t i = 0;
  for (; i + 32 <= in; i += 32) {
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), _mm256_loadu_ps(x + i + 16), a2);
    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), _mm256_loadu_ps(x + i + 24), a3);
  }
  for (; i + 8 <= in; i += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
  float acc = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  for (; i < in; ++i) acc += w[i] * x[i];
  return acc;
}

// One W row against 4 tokens: the W values are loaded once and used 4 times.
__attribute__((target("avx2,fma"))) void dot4(const float* w, const float* x0, const float* x1,
                                              const float* x2, const float* x3, std::size_t in, float* r) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  std::size_t i = 0;
  for (; i + 8 <= in; i += 8) {
    const __m256 wv = _mm256_loadu_ps(w + i);
    a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), a0);
    a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), a1);
    a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + i), a2);
    a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + i), a3);
  }
  r[0] = hsum(a0);
  r[1] = hsum(a1);
  r[2] = hsum(a2);
  r[3] = hsum(a3);
  for (; i < in; ++i) {
    r[0] += w[i] * x0[i];
    r[1] += w[i] * x1[i];
    r[2] += w[i] * x2[i];
    r[3] += w[i] * x3[i];
  }
}

#endif  // LLM_HAVE_AVX2_KERNEL

#ifdef LLM_HAVE_NEON_KERNEL

// One W row against one token: 4 accumulators of 4 lanes, 16 floats per step.
float dot1_neon(const float* w, const float* x, std::size_t in) {
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
  std::size_t i = 0;
  for (; i + 16 <= in; i += 16) {
    a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
    a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    a2 = vfmaq_f32(a2, vld1q_f32(w + i + 8), vld1q_f32(x + i + 8));
    a3 = vfmaq_f32(a3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
  }
  for (; i + 4 <= in; i += 4) a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
  float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
  for (; i < in; ++i) acc += w[i] * x[i];
  return acc;
}

// One W row against 4 tokens: each W load feeds 4 FMAs. Two steps per iteration (8 floats) keep
// 8 independent accumulators in flight, enough to cover FMA latency on common cores.
void dot4_neon(const float* w, const float* x0, const float* x1, const float* x2, const float* x3,
               std::size_t in, float* r) {
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  std::size_t i = 0;
  for (; i + 8 <= in; i += 8) {
    const float32x4_t w0 = vld1q_f32(w + i), w1 = vld1q_f32(w + i + 4);
    a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + i));
    a1 = vfmaq_f32(a1, w0, vld1q_f32(x1 + i));
    a2 = vfmaq_f32(a2, w0, vld1q_f32(x2 + i));
    a3 = vfmaq_f32(a3, w0, vld1q_f32(x3 + i));
    b0 = vfmaq_f32(b0, w1, vld1q_f32(x0 + i + 4));
    b1 = vfmaq_f32(b1, w1, vld1q_f32(x1 + i + 4));
    b2 = vfmaq_f32(b2, w1, vld1q_f32(x2 + i + 4));
    b3 = vfmaq_f32(b3, w1, vld1q_f32(x3 + i + 4));
  }
  for (; i + 4 <= in; i += 4) {
    const float32x4_t w0 = vld1q_f32(w + i);
    a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + i));
    a1 = vfmaq_f32(a1, w0, vld1q_f32(x1 + i));
    a2 = vfmaq_f32(a2, w0, vld1q_f32(x2 + i));
    a3 = vfmaq_f32(a3, w0, vld1q_f32(x3 + i));
  }
  r[0] = vaddvq_f32(vaddq_f32(a0, b0));
  r[1] = vaddvq_f32(vaddq_f32(a1, b1));
  r[2] = vaddvq_f32(vaddq_f32(a2, b2));
  r[3] = vaddvq_f32(vaddq_f32(a3, b3));
  for (; i < in; ++i) {
    r[0] += w[i] * x0[i];
    r[1] += w[i] * x1[i];
    r[2] += w[i] * x2[i];
    r[3] += w[i] * x3[i];
  }
}

#endif  // LLM_HAVE_NEON_KERNEL

// The blocking shared by the SIMD kernels: L2-sized tiles of W rows, 4 tokens at a time, and a
// plain matrix-vector loop for a single token. Dot1/Dot4 are the architecture's dot products.
template <float (*Dot1)(const float*, const float*, std::size_t),
          void (*Dot4)(const float*, const float*, const float*, const float*, const float*, std::size_t,
                       float*)>
void matmul_blocked(const float* W, const float* x, float* y, std::size_t in, std::size_t out,
                    std::size_t n, std::size_t r0, std::size_t r1) {  // output rows [r0, r1)
  if (n == 1) {  // decoding: matrix-vector, stream W once
    for (std::size_t o = r0; o < r1; ++o) y[o] = Dot1(W + o * in, x, in);
    return;
  }
  // Rows per tile: about 256 KiB of W, so a tile stays in L2 while all token blocks use it.
  const std::size_t tile = std::max<std::size_t>(1, (256 * 1024) / (in * sizeof(float)));
  const std::size_t n4 = n - n % 4;
  for (std::size_t o0 = r0; o0 < r1; o0 += tile) {
    const std::size_t o1 = std::min(r1, o0 + tile);
    for (std::size_t t = 0; t < n4; t += 4) {
      const float* x0 = x + t * in;
      for (std::size_t o = o0; o < o1; ++o) {
        float r[4];
        Dot4(W + o * in, x0, x0 + in, x0 + 2 * in, x0 + 3 * in, in, r);
        for (std::size_t k = 0; k < 4; ++k) y[(t + k) * out + o] = r[k];
      }
    }
    for (std::size_t t = n4; t < n; ++t)  // leftover tokens (n not a multiple of 4)
      for (std::size_t o = o0; o < o1; ++o) y[t * out + o] = Dot1(W + o * in, x + t * in, in);
  }
}

}  // namespace

bool matmul_supported(MatmulImpl impl) {
  switch (impl) {
    case MatmulImpl::Reference:
      return true;
    case MatmulImpl::Avx2:
#ifdef LLM_HAVE_AVX2_KERNEL
      // F16C (half-precision conversion, used by the quantized kernel) ships with every AVX2 CPU
      return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
      return false;
#endif
    case MatmulImpl::Neon:
#ifdef LLM_HAVE_NEON_KERNEL
      return true;  // AArch64 always has NEON (Advanced SIMD)
#else
      return false;
#endif
  }
  return false;
}

const char* matmul_name(MatmulImpl impl) {
  switch (impl) {
    case MatmulImpl::Avx2:
      return "avx2";
    case MatmulImpl::Neon:
      return "neon";
    case MatmulImpl::Reference:
      break;
  }
  return "reference";
}

MatmulImpl matmul_default() {
  static const MatmulImpl chosen = [] {
    const char* env = std::getenv("LLM_MATMUL");
    if (env && std::strcmp(env, "reference") == 0) return MatmulImpl::Reference;
    for (auto impl : {MatmulImpl::Avx2, MatmulImpl::Neon})
      if (matmul_supported(impl)) return impl;
    return MatmulImpl::Reference;
  }();
  return chosen;
}

void matmul_with(MatmulImpl impl, TensorView<const float> W, TensorView<const float> x, TensorView<float> y) {
  check_shapes(W, x, y);
  LLM_CHECK(matmul_supported(impl),
            std::string("matmul kernel '") + matmul_name(impl) + "' is not supported on this CPU");
  const std::size_t in = W.shape()[0], out = W.shape()[1], n = x.shape()[1];
  const float *wd = W.data(), *xd = x.data();
  float* yd = y.data();
  // threads split the output rows: each row is still computed exactly as with one thread
  parallel_for(
      out,
      [&](std::size_t r0, std::size_t r1) {
#ifdef LLM_HAVE_AVX2_KERNEL
        if (impl == MatmulImpl::Avx2) return matmul_blocked<dot1, dot4>(wd, xd, yd, in, out, n, r0, r1);
#endif
#ifdef LLM_HAVE_NEON_KERNEL
        if (impl == MatmulImpl::Neon) return matmul_blocked<dot1_neon, dot4_neon>(wd, xd, yd, in, out, n, r0, r1);
#endif
        matmul_reference(wd, xd, yd, in, out, n, r0, r1);
      },
      16);
}

void matmul(TensorView<const float> W, TensorView<const float> x, TensorView<float> y) {
  matmul_with(matmul_default(), W, x, y);
}

}  // namespace llm
