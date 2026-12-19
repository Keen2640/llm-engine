#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "gguf_writer.h"
#include "llm/common.h"
#include "llm/gguf.h"
#include "llm/tensor.h"
#include "test.h"

using llm::Shape;
using llm::Tensor;
using llm::TensorView;

TEST(shape_elements_strides_and_text) {
  const Shape s{4, 3, 2};
  EXPECT_EQ(s.rank(), std::size_t{3});
  EXPECT_EQ(s.n_elements(), std::size_t{24});
  const auto st = s.contiguous_strides();
  EXPECT_EQ(st[0], std::size_t{1});
  EXPECT_EQ(st[1], std::size_t{4});
  EXPECT_EQ(st[2], std::size_t{12});
  EXPECT_EQ(s.to_string(), std::string("[4 x 3 x 2]"));
  EXPECT_TRUE(s == (Shape{4, 3, 2}));
  EXPECT_TRUE(s != (Shape{4, 3}));
  EXPECT_THROW(s[3], llm::Error);
}

TEST(shape_rejects_bad_dims) {
  EXPECT_EQ(Shape{}.rank(), std::size_t{0});  // `{}` is the default ctor: an empty "no shape yet" state
  EXPECT_THROW(Shape(std::vector<std::size_t>{}), llm::Error);  // an explicit rank-0 shape is rejected
  EXPECT_THROW((Shape{1, 2, 3, 4, 5}), llm::Error);
  EXPECT_THROW((Shape{4, 0}), llm::Error);
  const std::size_t big = std::size_t{1} << 40;
  EXPECT_THROW((Shape{big, big}), llm::Error);  // 2^80 elements overflows size_t
}

TEST(view_at_is_bounds_checked) {
  std::vector<float> buf(6);
  for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<float>(i);
  const TensorView<float> v(buf.data(), Shape{3, 2}, buf.size());  // 2 rows of 3
  EXPECT_EQ(v.at(0, 0), 0.0f);
  EXPECT_EQ(v.at(2, 1), 5.0f);  // row 1, col 2 -> 1*3 + 2
  v.at(1, 1) = 42.0f;
  EXPECT_EQ(buf[4], 42.0f);
  EXPECT_THROW(v.at(3, 0), llm::Error);
  EXPECT_THROW(v.at(0, 2), llm::Error);
  EXPECT_THROW(v.at(0, 0, 1), llm::Error);  // trailing index beyond rank must be 0
  EXPECT_THROW(TensorView<float>(buf.data(), Shape{4, 2}, buf.size()), llm::Error);  // buffer too small
}

TEST(view_rows_slices_and_reshape) {
  Tensor t(Shape{4, 3});
  for (std::size_t i = 0; i < 12; ++i) t.values()[i] = static_cast<float>(i);
  const auto v = t.view();
  EXPECT_EQ(v.row(2)[0], 8.0f);
  EXPECT_EQ(v.row(2)[3], 11.0f);
  EXPECT_THROW(v.row(3), llm::Error);

  const auto rows = v.slice(1, 1, 3);  // rows 1..2
  EXPECT_EQ(rows.shape(), (Shape{4, 2}));
  EXPECT_EQ(rows.at(0, 0), 4.0f);
  EXPECT_TRUE(rows.is_contiguous());

  const auto cols = v.slice(0, 1, 3);  // columns 1..2 of every row: strided, not contiguous
  EXPECT_EQ(cols.shape(), (Shape{2, 3}));
  EXPECT_EQ(cols.at(1, 2), 10.0f);
  EXPECT_TRUE(!cols.is_contiguous());
  EXPECT_THROW(cols.reshape(Shape{6}), llm::Error);
  EXPECT_THROW(v.slice(0, 2, 2), llm::Error);
  EXPECT_THROW(v.slice(1, 0, 4), llm::Error);

  const auto flat = v.reshape(Shape{12});
  EXPECT_EQ(flat.at(11), 11.0f);
  EXPECT_THROW(v.reshape(Shape{5, 2}), llm::Error);
  const TensorView<const float> cv = v;  // mutable -> const view
  EXPECT_EQ(cv.at(3, 2), 11.0f);
}

// ---- half precision ----

namespace {
// Independent reference: decode binary16 arithmetically in double.
double fp16_reference(uint16_t h) {
  const int sign = (h >> 15) ? -1 : 1;
  const int exp = (h >> 10) & 0x1F;
  const int mant = h & 0x3FF;
  if (exp == 0) return sign * std::ldexp(mant, -24);
  if (exp == 31) return mant ? std::numeric_limits<double>::quiet_NaN() : sign * HUGE_VAL;
  return sign * std::ldexp(1024 + mant, exp - 25);
}
}  // namespace

TEST(fp16_to_fp32_exact_for_all_65536_values) {
  int mismatches = 0;
  for (uint32_t h = 0; h <= 0xFFFF; ++h) {
    const float got = llm::fp16_to_fp32(static_cast<uint16_t>(h));
    const double want = fp16_reference(static_cast<uint16_t>(h));
    if (std::isnan(want)) {
      if (!std::isnan(got)) ++mismatches;
    } else if (static_cast<double>(got) != want || std::signbit(got) != std::signbit(want)) {
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0);
}

TEST(fp32_to_fp16_round_trips_every_half) {
  int mismatches = 0;
  for (uint32_t h = 0; h <= 0xFFFF; ++h) {
    const auto hh = static_cast<uint16_t>(h);
    if ((hh & 0x7C00u) == 0x7C00u && (hh & 0x3FFu)) {  // NaN: must stay NaN
      if (!std::isnan(llm::fp16_to_fp32(llm::fp32_to_fp16(llm::fp16_to_fp32(hh))))) ++mismatches;
      continue;
    }
    if (llm::fp32_to_fp16(llm::fp16_to_fp32(hh)) != hh) ++mismatches;
  }
  EXPECT_EQ(mismatches, 0);
}

TEST(fp32_to_fp16_rounds_to_nearest_even_between_every_pair) {
  // For every pair of adjacent positive finite halves, the exact midpoint must round to
  // the one with an even mantissa, and anything just above / below it to the nearer one.
  int mismatches = 0;
  for (uint16_t lo = 0; lo < 0x7BFF; ++lo) {
    const uint16_t hi = static_cast<uint16_t>(lo + 1);
    const double a = fp16_reference(lo), b = fp16_reference(hi);
    const float mid = static_cast<float>((a + b) / 2);  // exact: needs at most 12 significant bits
    const uint16_t even = (lo & 1u) ? hi : lo;
    if (llm::fp32_to_fp16(mid) != even) ++mismatches;
    if (llm::fp32_to_fp16(std::nextafter(mid, 0.0f)) != lo) ++mismatches;
    if (llm::fp32_to_fp16(std::nextafter(mid, 1e9f)) != hi) ++mismatches;
  }
  EXPECT_EQ(mismatches, 0);
}

TEST(fp32_to_fp16_overflow_underflow_and_specials) {
  EXPECT_EQ(llm::fp32_to_fp16(65504.0f), uint16_t{0x7BFF});  // largest half
  EXPECT_EQ(llm::fp32_to_fp16(65519.0f), uint16_t{0x7BFF});
  EXPECT_EQ(llm::fp32_to_fp16(65520.0f), uint16_t{0x7C00});  // halfway to 65536: ties-to-even -> inf
  EXPECT_EQ(llm::fp32_to_fp16(1e10f), uint16_t{0x7C00});
  EXPECT_EQ(llm::fp32_to_fp16(-1e10f), uint16_t{0xFC00});
  EXPECT_EQ(llm::fp32_to_fp16(std::ldexp(1.0f, -24)), uint16_t{0x0001});  // smallest subnormal
  EXPECT_EQ(llm::fp32_to_fp16(std::ldexp(1.0f, -25)), uint16_t{0x0000});  // halfway to it: ties to even zero
  EXPECT_EQ(llm::fp32_to_fp16(std::ldexp(1.5f, -25)), uint16_t{0x0001});
  EXPECT_EQ(llm::fp32_to_fp16(1e-30f), uint16_t{0x0000});
  EXPECT_EQ(llm::fp32_to_fp16(-0.0f), uint16_t{0x8000});
  EXPECT_TRUE(std::isnan(llm::fp16_to_fp32(llm::fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()))));
}

TEST(bf16_widening_and_rows) {
  EXPECT_EQ(llm::bf16_to_fp32(0x3F80), 1.0f);
  EXPECT_EQ(llm::bf16_to_fp32(0xC040), -3.0f);
  const uint16_t h[3] = {0x3C00, 0xC000, 0x3555};  // 1, -2, ~0.333
  float out[3];
  llm::fp16_to_fp32_row(h, out, 3);
  EXPECT_EQ(out[0], 1.0f);
  EXPECT_EQ(out[1], -2.0f);
  EXPECT_NEAR(out[2], 1.0 / 3, 1e-3);
}

TEST(gguf_tensors_as_views) {
  testgguf::Writer w;
  w.header(2, 0);
  w.tensor_info("norm", {4}, 0, 0);       // F32
  w.tensor_info("emb", {2, 3}, 1, 32);    // F16, 3 rows of 2
  w.pad_to(32);
  for (float x : {0.5f, 1.5f, 2.5f, 3.5f}) w.put(x);
  w.pad_to(32);
  const uint16_t halves[6] = {0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600};  // 1,2,3,4,5,6
  for (uint16_t x : halves) w.put(x);
  const llm::GGUFFile f = llm::GGUFFile::parse(w.buf.data(), w.buf.size());

  const auto norm = llm::f32_view(f.tensor("norm"));
  EXPECT_EQ(norm.shape(), (Shape{4}));
  EXPECT_EQ(norm.at(3), 3.5f);
  EXPECT_THROW(norm.at(4), llm::Error);

  const auto emb = llm::half_view(f.tensor("emb"));
  EXPECT_EQ(emb.shape(), (Shape{2, 3}));
  float row[2];
  llm::fp16_to_fp32_row(emb.row(2), row, 2);
  EXPECT_EQ(row[0], 5.0f);
  EXPECT_EQ(row[1], 6.0f);
  EXPECT_THROW(llm::f32_view(f.tensor("emb")), llm::Error);   // wrong type
  EXPECT_THROW(llm::half_view(f.tensor("norm")), llm::Error);
}
