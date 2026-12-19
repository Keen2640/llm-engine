#include "llm/tensor.h"

#include <cmath>
#include <sstream>

namespace llm {

void Shape::assign(const std::size_t* dims, std::size_t n) {
  LLM_CHECK(n >= 1 && n <= kMaxDims, "tensor rank must be 1-4, got " + std::to_string(n));
  rank_ = n;
  n_elements_ = 1;
  for (std::size_t d = 0; d < n; ++d) {
    LLM_CHECK(dims[d] > 0, "tensor dimensions must be positive");
    dims_[d] = dims[d];
    n_elements_ = checked_mul(n_elements_, dims[d]);
  }
}

std::array<std::size_t, kMaxDims> Shape::contiguous_strides() const {
  std::array<std::size_t, kMaxDims> s{};
  std::size_t acc = 1;
  for (std::size_t d = 0; d < rank_; ++d) {
    s[d] = acc;
    acc *= dims_[d];  // cannot overflow: bounded by n_elements_, checked in assign()
  }
  return s;
}

std::string Shape::to_string() const {
  std::ostringstream os;
  os << "[";
  for (std::size_t d = 0; d < rank_; ++d) os << (d ? " x " : "") << dims_[d];
  os << "]";
  return os.str();
}

float fp16_to_fp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;  // signed zero
    } else {
      // Subnormal half: normalise into a float32 normal number.
      int e = -1;
      do {
        ++e;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      mant &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (mant << 13);  // infinity or NaN (payload kept)
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

uint16_t fp32_to_fp16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof x);
  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x7FFFFFu;

  if (exp == 0xFF) {  // infinity or NaN; keep NaN quiet and non-zero
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x200u | (mant >> 13)) : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;  // re-biased exponent
  if (e >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> infinity
  if (e <= 0) {
    // Result is subnormal (or underflows to zero): shift the full significand
    // (with its implicit 1) right and round to nearest even.
    if (e < -10) return sign;
    const uint32_t m = mant | 0x800000u;
    const unsigned shift = static_cast<unsigned>(14 - e);
    uint32_t half = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;  // may carry into the exponent: correct
  return static_cast<uint16_t>(sign | half);
}

void fp16_to_fp32_row(const uint16_t* src, float* dst, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

void bf16_to_fp32_row(const uint16_t* src, float* dst, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(src[i]);
}

}  // namespace llm
