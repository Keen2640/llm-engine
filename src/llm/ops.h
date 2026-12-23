// Reference CPU kernels for a Qwen2-style transformer, in float32.
//
// These are the *correct-first* versions: plain loops, clear indexing, shapes
// validated once up front. Later SIMD / quantized kernels are tested against
// them, and they are tested against an independent NumPy reference
// (tests/ref/gen_ops.py).
//
// Layout follows ggml: shape[0] is the innermost dimension. A weight matrix
// with `out` rows of `in` values has shape {in, out}; a batch of n token
// vectors of width d has shape {d, n}.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "llm/tensor.h"

namespace llm {

// y[:, t] = W x[:, t] for every token t.  W: {in, out}, x: {in, n}, y: {out, n}.
// Uses the fastest kernel this CPU supports (see MatmulImpl); results agree with the reference
// loop to float32 rounding (the sum order differs).
void matmul(TensorView<const float> W, TensorView<const float> x, TensorView<float> y);

enum class MatmulImpl {
  Reference,  // plain triple loop, one dot product at a time: the correctness baseline
  Avx2,       // x86-64 AVX2 + FMA, register-blocked over 4 tokens, cache-blocked over W rows
  Neon,       // AArch64 NEON, same blocking with 4-wide registers
};
// Every kernel, for tests and benchmarks that want to try them all.
inline constexpr MatmulImpl kMatmulImpls[] = {MatmulImpl::Reference, MatmulImpl::Avx2, MatmulImpl::Neon};
// Run a specific kernel (tests and benchmarks). Throws if the CPU doesn't support it.
void matmul_with(MatmulImpl impl, TensorView<const float> W, TensorView<const float> x, TensorView<float> y);
bool matmul_supported(MatmulImpl impl);
// The kernel matmul() uses: the best supported one, unless LLM_MATMUL=reference is set.
MatmulImpl matmul_default();
const char* matmul_name(MatmulImpl impl);

// Per token: y = x / sqrt(mean(x^2) + eps) * weight.  x, y: {d, n}; weight: {d}. y may alias x.
void rms_norm(TensorView<const float> x, TensorView<const float> weight, float eps, TensorView<float> y);

// In place, per row of x ({d, n}): numerically stable softmax (subtracts the row max).
void softmax(TensorView<float> x);

// In place: x = x * sigmoid(x).
void silu(TensorView<float> x);

// out = silu(gate) * up, elementwise (the SwiGLU feed-forward gate). Shapes must match; out may alias gate.
void swiglu(TensorView<const float> gate, TensorView<const float> up, TensorView<float> out);

// Rotary position embedding, "NeoX" / Hugging Face Qwen2 style: within each head, element i
// is rotated together with element i + head_dim/2 by angle pos * theta^(-2i/head_dim).
// x: {head_dim, n_heads, n_tokens}, in place; positions: one per token.
void rope_neox(TensorView<float> x, const std::vector<int64_t>& positions, double theta);

}  // namespace llm
