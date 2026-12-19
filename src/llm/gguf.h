// GGUF model-file reader (format versions 2 and 3, as written by llama.cpp's tooling).
//
// Layout:  header | metadata key/values | tensor infos | padding to `general.alignment` | tensor data
//
// The file is memory-mapped and never copied; tensors are views into the mapping.
// Every count, length, shape and offset comes from the file, so all of them are
// bounds-checked against the mapping and all size arithmetic is overflow-checked:
// a truncated or corrupt file throws llm::Error, it never reads out of bounds.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "llm/tensor.h"

namespace llm {

// Metadata value types (gguf_type).
enum class GGUFType : uint32_t {
  UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5, FLOAT32 = 6,
  BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

// Tensor storage types (ggml_type) that this reader can size. Quantized types store
// `block_size` elements in `block_bytes` bytes.
enum class TensorType : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
  Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15, BF16 = 30,
};

struct TypeTraits {
  const char* name;
  std::size_t block_size;   // elements per block (1 for plain floats)
  std::size_t block_bytes;  // bytes per block
};

// Throws llm::Error for types this reader doesn't know.
const TypeTraits& type_traits(TensorType type);
const char* type_name(GGUFType type);

struct GGUFValue {
  GGUFType type = GGUFType::UINT8;
  uint64_t u = 0;       // unsigned integers
  int64_t i = 0;        // signed integers
  double f = 0.0;       // floats
  bool b = false;
  std::string s;
  GGUFType elem_type = GGUFType::UINT8;  // for arrays
  std::vector<GGUFValue> array;

  // Typed accessors; throw llm::Error on a type mismatch.
  uint64_t as_uint() const;
  int64_t as_int() const;
  double as_float() const;
  const std::string& as_string() const;
  std::string to_string(std::size_t max_items = 8) const;  // for display
};

struct TensorInfo {
  std::string name;
  std::vector<uint64_t> shape;  // ggml order: shape[0] is the fastest-varying dimension
  TensorType type = TensorType::F32;
  uint64_t offset = 0;          // relative to the start of the data section
  std::size_t n_elements = 0;
  std::size_t n_bytes = 0;
  const uint8_t* data = nullptr;  // points into the mapped file
};

// Shape of a GGUF tensor as an llm::Shape (same ggml dimension order).
Shape shape_of(const TensorInfo& t);
// Zero-copy, bounds-checked float view of an F32 tensor; throws for other types
// or if the mapped data is not 4-byte aligned.
TensorView<const float> f32_view(const TensorInfo& t);
// Raw 16-bit view of an F16 or BF16 tensor (convert rows with fp16_to_fp32_row / bf16_to_fp32_row).
TensorView<const uint16_t> half_view(const TensorInfo& t);

class MappedFile;  // RAII mmap of a whole file

class GGUFFile {
 public:
  static GGUFFile open(const std::string& path);
  // Parse an in-memory buffer (tests, fuzzing). The buffer must outlive the GGUFFile.
  static GGUFFile parse(const uint8_t* data, std::size_t size);

  GGUFFile(GGUFFile&&) noexcept;
  GGUFFile& operator=(GGUFFile&&) noexcept;
  ~GGUFFile();

  uint32_t version() const { return version_; }
  std::size_t alignment() const { return alignment_; }
  std::size_t data_offset() const { return data_offset_; }
  std::size_t file_size() const { return size_; }

  const std::map<std::string, GGUFValue>& metadata() const { return metadata_; }
  const GGUFValue* find(const std::string& key) const;
  const GGUFValue& get(const std::string& key) const;  // throws if missing

  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  const TensorInfo* find_tensor(const std::string& name) const;
  const TensorInfo& tensor(const std::string& name) const;  // throws if missing

 private:
  GGUFFile() = default;
  void parse_all();

  std::unique_ptr<MappedFile> mapping_;
  const uint8_t* base_ = nullptr;
  std::size_t size_ = 0;
  uint32_t version_ = 0;
  std::size_t alignment_ = 32;
  std::size_t data_offset_ = 0;
  std::map<std::string, GGUFValue> metadata_;
  std::vector<TensorInfo> tensors_;
  std::map<std::string, std::size_t> tensor_index_;
};

}  // namespace llm
