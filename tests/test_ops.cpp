// Reference ops vs NumPy (tests/ref/gen_ops.py). Tolerances are relative + absolute;
// worst_error() <= 1 means every element is within tolerance.
#include <cmath>
#include <vector>

#include "fixtures.h"
#include "llm/ops.h"
#include "test.h"

using llm::Shape;
using llm::Tensor;

namespace {
const auto& fx() {
  static const auto f = fixtures::load("ops.bin");
  return f;
}
const fixtures::Array& get(const char* name) { return fx().at(name); }
}  // namespace

TEST(matmul_matches_numpy) {
  for (const char* c : {"mm_small", "mm_mid", "mm_wide"}) {
    const std::string p = c;
    const Tensor W = get((p + ".W").c_str()).tensor(), x = get((p + ".x").c_str()).tensor();
    const auto& want = get((p + ".y").c_str());
    Tensor y{Shape(want.dims)};
    llm::matmul(W.view(), x.view(), y.view());
    EXPECT_TRUE(fixtures::worst_error(y.values(), want.data, 1e-5, 1e-5) <= 1.0);
  }
}

TEST(matmul_rejects_mismatched_shapes) {
  Tensor W{Shape{4, 3}}, x{Shape{5, 2}}, y{Shape{3, 2}};
  EXPECT_THROW(llm::matmul(W.view(), x.view(), y.view()), llm::Error);  // x width 5 != 4
  Tensor x2{Shape{4, 2}}, y2{Shape{3, 3}};
  EXPECT_THROW(llm::matmul(W.view(), x2.view(), y2.view()), llm::Error);  // y has wrong token count
}

TEST(rms_norm_matches_numpy_and_can_run_in_place) {
  Tensor x = get("rms.x").tensor();
  const Tensor w = get("rms.w").tensor();
  const float eps = get("rms.eps").data[0];
  Tensor y{x.shape()};
  llm::rms_norm(x.view(), w.view(), eps, y.view());
  EXPECT_TRUE(fixtures::worst_error(y.values(), get("rms.y").data, 1e-5, 1e-6) <= 1.0);
  llm::rms_norm(x.view(), w.view(), eps, x.view());  // aliasing input and output is allowed
  EXPECT_TRUE(fixtures::worst_error(x.values(), get("rms.y").data, 1e-5, 1e-6) <= 1.0);
  Tensor bad_w{Shape{5}};
  EXPECT_THROW(llm::rms_norm(x.view(), bad_w.view(), eps, y.view()), llm::Error);
}

TEST(softmax_matches_numpy_including_huge_logits) {
  Tensor x = get("softmax.x").tensor();
  llm::softmax(x.view());
  EXPECT_TRUE(fixtures::worst_error(x.values(), get("softmax.y").data, 1e-5, 1e-7) <= 1.0);
  for (std::size_t t = 0; t < x.shape()[1]; ++t) {  // every row is a probability distribution
    double s = 0;
    for (std::size_t i = 0; i < x.shape()[0]; ++i) s += x.view().at(i, t);
    EXPECT_NEAR(s, 1.0, 1e-5);
  }
}

TEST(silu_and_swiglu_match_numpy) {
  Tensor g = get("swiglu.gate").tensor();
  const Tensor u = get("swiglu.up").tensor();
  Tensor out{g.shape()};
  llm::swiglu(g.view(), u.view(), out.view());
  EXPECT_TRUE(fixtures::worst_error(out.values(), get("swiglu.y").data, 1e-5, 1e-6) <= 1.0);
  llm::silu(g.view());
  EXPECT_TRUE(fixtures::worst_error(g.values(), get("silu.y").data, 1e-5, 1e-6) <= 1.0);
  Tensor wrong{Shape{3}};
  EXPECT_THROW(llm::swiglu(wrong.view(), u.view(), out.view()), llm::Error);
}

TEST(rope_matches_huggingface_formulation) {
  // fixture shape is {head_dim, n_heads, n_tokens}
  Tensor x = get("rope.x").tensor();
  std::vector<int64_t> pos;
  for (float p : get("rope.pos").data) pos.push_back(static_cast<int64_t>(p));
  llm::rope_neox(x.view(), pos, get("rope.theta").data[0]);
  EXPECT_TRUE(fixtures::worst_error(x.values(), get("rope.y").data, 1e-5, 1e-6) <= 1.0);
}

TEST(rope_properties) {
  // Position 0 is the identity; every rotation preserves the length of each (i, i + d/2) pair.
  Tensor x{Shape{8, 2, 2}};
  for (std::size_t i = 0; i < 32; ++i) x.values()[i] = static_cast<float>(i) * 0.25f - 3.0f;
  const std::vector<float> orig = x.values();
  llm::rope_neox(x.view(), {0, 1000}, 1e6);
  for (std::size_t i = 0; i < 16; ++i) EXPECT_NEAR(x.values()[i], orig[i], 0.0);  // token 0 untouched
  for (std::size_t h = 0; h < 2; ++h)
    for (std::size_t i = 0; i < 4; ++i) {
      const auto v = x.view();
      const double before = std::hypot(orig[16 + h * 8 + i], orig[16 + h * 8 + i + 4]);
      EXPECT_NEAR(std::hypot(v.at(i, h, 1), v.at(i + 4, h, 1)), before, 1e-5);
    }
  EXPECT_THROW(llm::rope_neox(x.view(), {0}, 1e6), llm::Error);         // one position per token
  EXPECT_THROW(llm::rope_neox(x.view(), {0, -1}, 1e6), llm::Error);     // negative position
}
