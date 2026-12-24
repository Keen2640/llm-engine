// Q8_0 / Q4_0: bit-exact against llama.cpp's Python implementation (tests/ref/gen_quant.py), and the
// quantized matmul kernels against a float64 dot product of the dequantized values.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "fixtures.h"
#include "llm/quant.h"
#include "test.h"

using llm::BlockQ4_0;
using llm::BlockQ8_0;
using llm::QMatrix;
using llm::QuantType;
using llm::Shape;
using llm::Tensor;

namespace {
std::vector<uint8_t> raw(const char* name) {
  std::ifstream f(std::string(LLM_FIXTURES_DIR) + "/" + name, std::ios::binary);
  LLM_CHECK(f.good(), std::string("missing fixture ") + name + " (run tests/ref/gen_quant.py)");
  return {std::istreambuf_iterator<char>(f), {}};
}
const auto& fx() {
  static const auto f = fixtures::load("quant.bin");
  return f;
}
}  // namespace

TEST(quantize_q8_0_is_bit_exact_with_ggml) {
  const auto& x = fx().at("x");
  const std::size_t n = x.dims[0], rows = x.dims[1];
  std::vector<BlockQ8_0> q(rows * n / 32);
  for (std::size_t r = 0; r < rows; ++r) llm::quantize_row_q8_0(x.data.data() + r * n, q.data() + r * n / 32, n);
  const auto want = raw("q8_0.blocks");
  EXPECT_EQ(want.size(), q.size() * sizeof(BlockQ8_0));
  EXPECT_TRUE(std::memcmp(want.data(), q.data(), want.size()) == 0);
  std::vector<float> deq(rows * n);
  for (std::size_t r = 0; r < rows; ++r) llm::dequantize_row_q8_0(q.data() + r * n / 32, deq.data() + r * n, n);
  EXPECT_TRUE(deq == fx().at("q8_deq").data);
}

TEST(quantize_q4_0_is_bit_exact_with_ggml) {
  const auto& x = fx().at("x");
  const std::size_t n = x.dims[0], rows = x.dims[1];
  std::vector<BlockQ4_0> q(rows * n / 32);
  for (std::size_t r = 0; r < rows; ++r) llm::quantize_row_q4_0(x.data.data() + r * n, q.data() + r * n / 32, n);
  const auto want = raw("q4_0.blocks");
  EXPECT_EQ(want.size(), q.size() * sizeof(BlockQ4_0));
  EXPECT_TRUE(std::memcmp(want.data(), q.data(), want.size()) == 0);
  std::vector<float> deq(rows * n);
  for (std::size_t r = 0; r < rows; ++r) llm::dequantize_row_q4_0(q.data() + r * n / 32, deq.data() + r * n, n);
  EXPECT_TRUE(deq == fx().at("q4_deq").data);
}

TEST(quantize_rejects_rows_that_are_not_whole_blocks) {
  std::vector<float> x(40, 1.0f);
  std::vector<BlockQ8_0> q(2);
  EXPECT_THROW(llm::quantize_row_q8_0(x.data(), q.data(), 40), llm::Error);
  EXPECT_THROW(QMatrix::quantize(Tensor{Shape{40, 2}}.view(), QuantType::Q4_0), llm::Error);
}

TEST(qmatrix_from_blocks_checks_its_size) {
  std::vector<uint8_t> bytes(34 * 3);
  EXPECT_THROW(QMatrix::from_blocks(QuantType::Q8_0, 64, 3, bytes.data(), bytes.size()), llm::Error);  // needs 2 blocks/row
  const QMatrix m = QMatrix::from_blocks(QuantType::Q8_0, 32, 3, bytes.data(), bytes.size());
  EXPECT_EQ(m.row_bytes(), std::size_t{34});
}

// Every kernel computes sum_b d_w d_x sum_j qw_j qx_j. Check it against that formula evaluated in
// float64 from the dequantized weights and the Q8_0-quantized activations, on shapes covering
// 1-4 tokens per register block, leftover tokens, one row, and a row that is one block wide.
TEST(matmul_q_kernels_match_the_block_formula) {
  uint32_t seed = 99;
  auto rnd = [&] {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>(seed >> 8) / 16777216.0f * 2.0f - 1.0f;
  };
  const std::size_t shapes[][3] = {{32, 1, 1}, {64, 5, 3}, {96, 7, 4}, {128, 9, 6}, {896, 33, 9}, {4864, 3, 2}};
  for (auto type : {QuantType::Q8_0, QuantType::Q4_0})
    for (const auto& s : shapes) {
      const std::size_t in = s[0], out = s[1], n = s[2], nb = in / 32;
      Tensor W{Shape{in, out}}, x{Shape{in, n}};
      for (float& v : W.values()) v = rnd();
      for (float& v : x.values()) v = rnd();
      const QMatrix q = QMatrix::quantize(W.view(), type);
      std::vector<float> wd(in);
      std::vector<BlockQ8_0> xq(nb);
      std::vector<double> want(out * n), mag(out * n);
      for (std::size_t t = 0; t < n; ++t) {
        llm::quantize_row_q8_0(x.view().row(t), xq.data(), in);
        std::vector<float> xd(in);
        llm::dequantize_row_q8_0(xq.data(), xd.data(), in);
        for (std::size_t o = 0; o < out; ++o) {
          q.dequantize_row(o, wd.data());
          for (std::size_t i = 0; i < in; ++i) {
            want[t * out + o] += double(wd[i]) * xd[i];
            mag[t * out + o] += std::fabs(double(wd[i]) * xd[i]);
          }
        }
      }
      for (auto impl : llm::kMatmulImpls) {
        if (!llm::matmul_supported(impl)) continue;
        Tensor y{Shape{out, n}};
        llm::matmul_q_with(impl, q, x.view(), y.view());
        for (std::size_t i = 0; i < out * n; ++i) EXPECT_TRUE(std::fabs(y.values()[i] - want[i]) <= 1e-5 * mag[i] + 1e-6);
      }
    }
}

TEST(matmul_q_error_vs_float_weights_is_small) {
  // Not a kernel test: how far 8- and 4-bit weights move a 896-wide dot product, relative to
  // the float32 result, on random data. Q8_0 should be ~100x closer than Q4_0.
  uint32_t seed = 7;
  auto rnd = [&] {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>(seed >> 8) / 16777216.0f * 2.0f - 1.0f;
  };
  const std::size_t in = 896, out = 64, n = 4;
  Tensor W{Shape{in, out}}, x{Shape{in, n}}, ref{Shape{out, n}};
  for (float& v : W.values()) v = rnd();
  for (float& v : x.values()) v = rnd();
  llm::matmul_with(llm::MatmulImpl::Reference, W.view(), x.view(), ref.view());
  double err8 = 0, err4 = 0, norm = 0;
  for (auto type : {QuantType::Q8_0, QuantType::Q4_0}) {
    Tensor y{Shape{out, n}};
    llm::matmul_q(QMatrix::quantize(W.view(), type), x.view(), y.view());
    for (std::size_t i = 0; i < out * n; ++i) {
      const double d = y.values()[i] - ref.values()[i];
      (type == QuantType::Q8_0 ? err8 : err4) += d * d;
      if (type == QuantType::Q8_0) norm += double(ref.values()[i]) * ref.values()[i];
    }
  }
  const double rel8 = std::sqrt(err8 / norm), rel4 = std::sqrt(err4 / norm);
  EXPECT_TRUE(rel8 < 0.01);
  EXPECT_TRUE(rel4 < 0.15);
  EXPECT_TRUE(rel4 > 5 * rel8);
}
