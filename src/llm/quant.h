// Block quantization in ggml's Q8_0 and Q4_0 formats, and a matmul that works on quantized weights.
//
// Both formats split a row into blocks of 32 values with one FP16 scale `d` per block:
//   Q8_0: value = d * q,        q in [-127, 127]  (34 bytes per 32 values: 8.5 bits/value)
//   Q4_0: value = d * (q - 8),  q in [0, 15]      (18 bytes per 32 values: 4.5 bits/value)
// In Q4_0 the low nibbles of the 16 bytes hold values 0..15 of the block and the high nibbles
// values 16..31. These are the exact byte layouts of GGUF files, so quantized tensors from a file
// are used as they are, and quantize_row_* matches ggml's reference rounding bit for bit (tested
// against the `gguf` Python package).
//
// The matmul quantizes each token vector to Q8_0 as well and computes every block's dot product
// in integers (int8 x int8 -> int32), then scales by d_w * d_x, the same scheme as llama.cpp. The
// weights stay quantized in memory, so a decoding step reads 4x (Q8_0) or 7x (Q4_0) fewer bytes
// than with float32 weights.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "llm/ops.h"
#include "llm/tensor.h"

namespace llm {

constexpr std::size_t kQBlock = 32;

struct BlockQ8_0 {
  uint16_t d;  // FP16 scale
  int8_t qs[kQBlock];
};
struct BlockQ4_0 {
  uint16_t d;  // FP16 scale
  uint8_t qs[kQBlock / 2];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must match ggml's layout");
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block must match ggml's layout");

enum class QuantType { Q8_0, Q4_0 };
const char* quant_name(QuantType t);

// n must be a multiple of 32.
void quantize_row_q8_0(const float* x, BlockQ8_0* y, std::size_t n);
void quantize_row_q4_0(const float* x, BlockQ4_0* y, std::size_t n);
void dequantize_row_q8_0(const BlockQ8_0* x, float* y, std::size_t n);
void dequantize_row_q4_0(const BlockQ4_0* x, float* y, std::size_t n);

// A weight matrix with `out` rows of `in` values (ggml shape {in, out}), stored as quantized blocks.
class QMatrix {
 public:
  QMatrix() = default;
  static QMatrix quantize(TensorView<const float> W, QuantType type);
  // Wrap blocks copied from a file: `bytes` must hold out * row_bytes().
  static QMatrix from_blocks(QuantType type, std::size_t in, std::size_t out, const void* bytes, std::size_t n_bytes);

  QuantType type() const { return type_; }
  std::size_t in() const { return in_; }
  std::size_t out() const { return out_; }
  bool empty() const { return data_.empty(); }
  std::size_t row_bytes() const;
  std::size_t n_bytes() const { return data_.size(); }
  const uint8_t* row(std::size_t o) const { return data_.data() + o * row_bytes(); }
  void dequantize_row(std::size_t o, float* dst) const;

 private:
  QuantType type_ = QuantType::Q8_0;
  std::size_t in_ = 0, out_ = 0;
  std::vector<uint8_t> data_;
};

// y[:, t] = W x[:, t] with quantized W.  x: {in, n}, y: {out, n}. `impl` picks the integer dot
// product: Reference (plain loops), Avx2 or Neon; the default is the best this CPU supports.
void matmul_q(const QMatrix& W, TensorView<const float> x, TensorView<float> y);
void matmul_q_with(MatmulImpl impl, const QMatrix& W, TensorView<const float> x, TensorView<float> y);

}  // namespace llm
