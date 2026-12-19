// Shapes, bounds-checked tensor views, and half-precision conversion.
//
// Conventions follow GGUF/ggml: shape[0] is the fastest-varying (innermost)
// dimension, so a weight matrix with `rows` rows of `cols` values has
// shape {cols, rows}. Strides are counted in elements, not bytes.
//
// A TensorView never owns memory: it points into a memory-mapped model file
// or into a Tensor (which owns a std::vector). Element access is
// bounds-checked through at(); hot loops get raw pointers from row() once the
// indices have been validated, so the checks cost nothing per element.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

#include "llm/common.h"

namespace llm {

constexpr std::size_t kMaxDims = 4;

class Shape {
 public:
  Shape() = default;
  Shape(std::initializer_list<std::size_t> dims) { assign(dims.begin(), dims.size()); }
  explicit Shape(const std::vector<std::size_t>& dims) { assign(dims.data(), dims.size()); }

  std::size_t rank() const { return rank_; }
  std::size_t operator[](std::size_t d) const {
    LLM_CHECK(d < rank_, "dimension index out of range");
    return dims_[d];
  }
  // Product of all dims; overflow-checked at construction.
  std::size_t n_elements() const { return n_elements_; }
  // Contiguous strides in elements: stride[0] = 1, stride[d] = stride[d-1] * dims[d-1].
  std::array<std::size_t, kMaxDims> contiguous_strides() const;

  bool operator==(const Shape& o) const {
    if (rank_ != o.rank_) return false;
    for (std::size_t d = 0; d < rank_; ++d)
      if (dims_[d] != o.dims_[d]) return false;
    return true;
  }
  bool operator!=(const Shape& o) const { return !(*this == o); }
  std::string to_string() const;

 private:
  void assign(const std::size_t* dims, std::size_t n);
  std::array<std::size_t, kMaxDims> dims_{};
  std::size_t rank_ = 0;
  std::size_t n_elements_ = 0;
};

inline std::ostream& operator<<(std::ostream& os, const Shape& s) { return os << s.to_string(); }

template <typename T>
class TensorView {
 public:
  TensorView() = default;
  // Contiguous view over `n_available` elements starting at `data`.
  TensorView(T* data, const Shape& shape, std::size_t n_available) : data_(data), shape_(shape) {
    LLM_CHECK(data != nullptr || shape.n_elements() == 0, "null data for a non-empty tensor");
    LLM_CHECK(shape.n_elements() <= n_available, "tensor shape " + shape.to_string() + " needs " +
                                                     std::to_string(shape.n_elements()) + " elements, buffer has " +
                                                     std::to_string(n_available));
    strides_ = shape.contiguous_strides();
  }

  const Shape& shape() const { return shape_; }
  std::size_t stride(std::size_t d) const {
    LLM_CHECK(d < shape_.rank(), "dimension index out of range");
    return strides_[d];
  }
  T* data() const { return data_; }
  bool is_contiguous() const { return strides_ == shape_.contiguous_strides(); }

  // Bounds-checked element access (unused trailing indices must be 0).
  T& at(std::size_t i0, std::size_t i1 = 0, std::size_t i2 = 0, std::size_t i3 = 0) const {
    const std::size_t idx[kMaxDims] = {i0, i1, i2, i3};
    std::size_t off = 0;
    for (std::size_t d = 0; d < kMaxDims; ++d) {
      const std::size_t extent = d < shape_.rank() ? shape_[d] : 1;
      LLM_CHECK(idx[d] < extent, "index " + std::to_string(idx[d]) + " out of range for dim " + std::to_string(d) +
                                     " of " + shape_.to_string());
      if (d < shape_.rank()) off += idx[d] * strides_[d];
    }
    return data_[off];
  }

  // Pointer to the start of row `i` of a 2-D view (shape {cols, rows}); the row has shape[0] elements
  // spaced stride(0) apart (1 when contiguous).
  T* row(std::size_t i) const {
    LLM_CHECK(shape_.rank() == 2, "row() needs a 2-D tensor, got " + shape_.to_string());
    LLM_CHECK(i < shape_[1], "row " + std::to_string(i) + " out of range for " + shape_.to_string());
    return data_ + i * strides_[1];
  }

  // View of [begin, end) along dimension `dim`; shares memory and strides.
  TensorView slice(std::size_t dim, std::size_t begin, std::size_t end) const {
    LLM_CHECK(dim < shape_.rank(), "slice dimension out of range");
    LLM_CHECK(begin < end && end <= shape_[dim], "slice [" + std::to_string(begin) + ", " + std::to_string(end) +
                                                     ") out of range for dim " + std::to_string(dim) + " of " +
                                                     shape_.to_string());
    TensorView v = *this;
    std::vector<std::size_t> dims(shape_.rank());
    for (std::size_t d = 0; d < shape_.rank(); ++d) dims[d] = shape_[d];
    dims[dim] = end - begin;
    v.shape_ = Shape(dims);
    v.data_ = data_ + begin * strides_[dim];
    return v;
  }

  // Same memory, different shape; requires a contiguous view and the same element count.
  TensorView reshape(const Shape& s) const {
    LLM_CHECK(is_contiguous(), "reshape needs a contiguous view");
    LLM_CHECK(s.n_elements() == shape_.n_elements(),
              "cannot reshape " + shape_.to_string() + " to " + s.to_string());
    return TensorView(data_, s, s.n_elements());
  }

  operator TensorView<const T>() const {  // NOLINT: implicit mutable -> const view is intended
    TensorView<const T> v;
    v.data_ = data_;
    v.shape_ = shape_;
    v.strides_ = strides_;
    return v;
  }

 private:
  template <typename U>
  friend class TensorView;
  T* data_ = nullptr;
  Shape shape_;
  std::array<std::size_t, kMaxDims> strides_{};
};

// Owning float32 tensor for activations and test data.
class Tensor {
 public:
  Tensor() = default;
  explicit Tensor(const Shape& shape, float fill = 0.0f) : shape_(shape), data_(shape.n_elements(), fill) {}
  const Shape& shape() const { return shape_; }
  TensorView<float> view() { return TensorView<float>(data_.data(), shape_, data_.size()); }
  TensorView<const float> view() const { return TensorView<const float>(data_.data(), shape_, data_.size()); }
  std::vector<float>& values() { return data_; }
  const std::vector<float>& values() const { return data_; }

 private:
  Shape shape_;
  std::vector<float> data_;
};

// ---- half precision -----------------------------------------------------------

// IEEE 754 binary16 -> binary32, exact for every input (subnormals, infinities, NaN payloads).
float fp16_to_fp32(uint16_t h);
// binary32 -> binary16 with round-to-nearest-even; overflow becomes infinity, NaN stays NaN.
uint16_t fp32_to_fp16(float f);
// bfloat16 is the top 16 bits of a float32, so widening is exact.
inline float bf16_to_fp32(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

// Convert `n` half-precision values to float32 (e.g. an F16 weight row from a GGUF file).
void fp16_to_fp32_row(const uint16_t* src, float* dst, std::size_t n);
void bf16_to_fp32_row(const uint16_t* src, float* dst, std::size_t n);

}  // namespace llm
