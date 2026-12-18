#include "llm/gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <sstream>
#include <utility>

#include "llm/common.h"

namespace llm {

// ---------------------------------------------------------------------------
// Memory mapping

class MappedFile {
 public:
  explicit MappedFile(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw Error("cannot open " + path + ": " + std::strerror(errno));
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
      ::close(fd_);
      throw Error("cannot stat " + path);
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ > 0) {
      void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
      if (p == MAP_FAILED) {
        ::close(fd_);
        throw Error("cannot mmap " + path + ": " + std::strerror(errno));
      }
      data_ = static_cast<const uint8_t*>(p);
    }
  }
  ~MappedFile() {
    if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) ::close(fd_);
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  int fd_ = -1;
  const uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// Type tables

const TypeTraits& type_traits(TensorType type) {
  static const TypeTraits f32{"F32", 1, 4}, f16{"F16", 1, 2}, bf16{"BF16", 1, 2};
  static const TypeTraits q4_0{"Q4_0", 32, 18}, q4_1{"Q4_1", 32, 20}, q5_0{"Q5_0", 32, 22},
      q5_1{"Q5_1", 32, 24}, q8_0{"Q8_0", 32, 34}, q8_1{"Q8_1", 32, 36};
  static const TypeTraits q2_k{"Q2_K", 256, 84}, q3_k{"Q3_K", 256, 110}, q4_k{"Q4_K", 256, 144},
      q5_k{"Q5_K", 256, 176}, q6_k{"Q6_K", 256, 210}, q8_k{"Q8_K", 256, 292};
  switch (type) {
    case TensorType::F32: return f32;
    case TensorType::F16: return f16;
    case TensorType::BF16: return bf16;
    case TensorType::Q4_0: return q4_0;
    case TensorType::Q4_1: return q4_1;
    case TensorType::Q5_0: return q5_0;
    case TensorType::Q5_1: return q5_1;
    case TensorType::Q8_0: return q8_0;
    case TensorType::Q8_1: return q8_1;
    case TensorType::Q2_K: return q2_k;
    case TensorType::Q3_K: return q3_k;
    case TensorType::Q4_K: return q4_k;
    case TensorType::Q5_K: return q5_k;
    case TensorType::Q6_K: return q6_k;
    case TensorType::Q8_K: return q8_k;
  }
  throw Error("unsupported tensor type " + std::to_string(static_cast<uint32_t>(type)));
}

const char* type_name(GGUFType type) {
  switch (type) {
    case GGUFType::UINT8: return "u8";
    case GGUFType::INT8: return "i8";
    case GGUFType::UINT16: return "u16";
    case GGUFType::INT16: return "i16";
    case GGUFType::UINT32: return "u32";
    case GGUFType::INT32: return "i32";
    case GGUFType::FLOAT32: return "f32";
    case GGUFType::BOOL: return "bool";
    case GGUFType::STRING: return "str";
    case GGUFType::ARRAY: return "arr";
    case GGUFType::UINT64: return "u64";
    case GGUFType::INT64: return "i64";
    case GGUFType::FLOAT64: return "f64";
  }
  return "?";
}

// ---------------------------------------------------------------------------
// Value accessors

uint64_t GGUFValue::as_uint() const {
  switch (type) {
    case GGUFType::UINT8: case GGUFType::UINT16: case GGUFType::UINT32: case GGUFType::UINT64: return u;
    case GGUFType::INT8: case GGUFType::INT16: case GGUFType::INT32: case GGUFType::INT64:
      LLM_CHECK(i >= 0, "negative value read as unsigned");
      return static_cast<uint64_t>(i);
    default: throw Error(std::string("metadata value is ") + type_name(type) + ", not an integer");
  }
}

int64_t GGUFValue::as_int() const {
  switch (type) {
    case GGUFType::INT8: case GGUFType::INT16: case GGUFType::INT32: case GGUFType::INT64: return i;
    case GGUFType::UINT8: case GGUFType::UINT16: case GGUFType::UINT32: case GGUFType::UINT64:
      LLM_CHECK(u <= static_cast<uint64_t>(INT64_MAX), "unsigned value too large for int64");
      return static_cast<int64_t>(u);
    default: throw Error(std::string("metadata value is ") + type_name(type) + ", not an integer");
  }
}

double GGUFValue::as_float() const {
  if (type == GGUFType::FLOAT32 || type == GGUFType::FLOAT64) return f;
  throw Error(std::string("metadata value is ") + type_name(type) + ", not a float");
}

const std::string& GGUFValue::as_string() const {
  if (type != GGUFType::STRING) throw Error(std::string("metadata value is ") + type_name(type) + ", not a string");
  return s;
}

std::string GGUFValue::to_string(std::size_t max_items) const {
  std::ostringstream os;
  switch (type) {
    case GGUFType::UINT8: case GGUFType::UINT16: case GGUFType::UINT32: case GGUFType::UINT64: os << u; break;
    case GGUFType::INT8: case GGUFType::INT16: case GGUFType::INT32: case GGUFType::INT64: os << i; break;
    case GGUFType::FLOAT32: case GGUFType::FLOAT64: os << f; break;
    case GGUFType::BOOL: os << (b ? "true" : "false"); break;
    case GGUFType::STRING: os << '"' << s << '"'; break;
    case GGUFType::ARRAY:
      os << type_name(elem_type) << "[" << array.size() << "] [";
      for (std::size_t k = 0; k < array.size() && k < max_items; ++k) os << (k ? ", " : "") << array[k].to_string(0);
      if (array.size() > max_items) os << ", ...";
      os << "]";
      break;
  }
  return os.str();
}

// ---------------------------------------------------------------------------
// Bounds-checked little-endian reader

namespace {

constexpr uint32_t kMagic = 0x46554747;  // "GGUF" read as a little-endian uint32
constexpr int kMaxArrayDepth = 2;        // arrays may nest one level (arrays of arrays)

class Reader {
 public:
  Reader(const uint8_t* data, std::size_t size) : data_(data), size_(size) {}

  std::size_t pos() const { return pos_; }
  std::size_t remaining() const { return size_ - pos_; }

  const uint8_t* take(std::size_t n, const char* what) {
    if (n > remaining()) {
      std::ostringstream os;
      os << "truncated file: need " << n << " bytes for " << what << " at offset " << pos_ << ", have "
         << remaining();
      throw Error(os.str());
    }
    const uint8_t* p = data_ + pos_;
    pos_ += n;
    return p;
  }

  template <typename T>
  T read(const char* what) {
    T v;
    std::memcpy(&v, take(sizeof(T), what), sizeof(T));  // memcpy: the file gives no alignment guarantee
    return v;
  }

  std::string read_string(const char* what) {
    const uint64_t len = read<uint64_t>(what);
    LLM_CHECK(len <= remaining(), std::string("string length exceeds file size for ") + what);
    const uint8_t* p = take(static_cast<std::size_t>(len), what);
    return std::string(reinterpret_cast<const char*>(p), static_cast<std::size_t>(len));
  }

 private:
  const uint8_t* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
};

// Smallest encoded size of one value of a type: lets us reject absurd counts
// before allocating anything for them.
std::size_t min_encoded_size(GGUFType t) {
  switch (t) {
    case GGUFType::UINT8: case GGUFType::INT8: case GGUFType::BOOL: return 1;
    case GGUFType::UINT16: case GGUFType::INT16: return 2;
    case GGUFType::UINT32: case GGUFType::INT32: case GGUFType::FLOAT32: return 4;
    case GGUFType::UINT64: case GGUFType::INT64: case GGUFType::FLOAT64: return 8;
    case GGUFType::STRING: return 8;   // length prefix
    case GGUFType::ARRAY: return 12;   // element type + count
  }
  return 1;
}

GGUFType read_type(Reader& r) {
  const uint32_t t = r.read<uint32_t>("value type");
  LLM_CHECK(t <= static_cast<uint32_t>(GGUFType::FLOAT64), "unknown metadata value type " + std::to_string(t));
  return static_cast<GGUFType>(t);
}

GGUFValue read_value(Reader& r, GGUFType type, int depth) {
  GGUFValue v;
  v.type = type;
  switch (type) {
    case GGUFType::UINT8: v.u = r.read<uint8_t>("u8"); break;
    case GGUFType::UINT16: v.u = r.read<uint16_t>("u16"); break;
    case GGUFType::UINT32: v.u = r.read<uint32_t>("u32"); break;
    case GGUFType::UINT64: v.u = r.read<uint64_t>("u64"); break;
    case GGUFType::INT8: v.i = r.read<int8_t>("i8"); break;
    case GGUFType::INT16: v.i = r.read<int16_t>("i16"); break;
    case GGUFType::INT32: v.i = r.read<int32_t>("i32"); break;
    case GGUFType::INT64: v.i = r.read<int64_t>("i64"); break;
    case GGUFType::FLOAT32: v.f = static_cast<double>(r.read<float>("f32")); break;
    case GGUFType::FLOAT64: v.f = r.read<double>("f64"); break;
    case GGUFType::BOOL: {
      const uint8_t b = r.read<uint8_t>("bool");
      LLM_CHECK(b <= 1, "bool value must be 0 or 1");
      v.b = b == 1;
      break;
    }
    case GGUFType::STRING: v.s = r.read_string("string value"); break;
    case GGUFType::ARRAY: {
      LLM_CHECK(depth < kMaxArrayDepth, "arrays nested too deeply");
      v.elem_type = read_type(r);
      const uint64_t n = r.read<uint64_t>("array length");
      LLM_CHECK(n <= r.remaining() / min_encoded_size(v.elem_type), "array length exceeds file size");
      v.array.reserve(static_cast<std::size_t>(n));
      for (uint64_t k = 0; k < n; ++k) v.array.push_back(read_value(r, v.elem_type, depth + 1));
      break;
    }
  }
  return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// GGUFFile

GGUFFile::GGUFFile(GGUFFile&&) noexcept = default;
GGUFFile& GGUFFile::operator=(GGUFFile&&) noexcept = default;
GGUFFile::~GGUFFile() = default;

GGUFFile GGUFFile::open(const std::string& path) {
  GGUFFile f;
  f.mapping_ = std::make_unique<MappedFile>(path);
  f.base_ = f.mapping_->data();
  f.size_ = f.mapping_->size();
  try {
    f.parse_all();
  } catch (const Error& e) {
    throw Error(path + ": " + e.what());
  }
  return f;
}

GGUFFile GGUFFile::parse(const uint8_t* data, std::size_t size) {
  GGUFFile f;
  f.base_ = data;
  f.size_ = size;
  f.parse_all();
  return f;
}

void GGUFFile::parse_all() {
  Reader r(base_, size_);
  const uint32_t magic = r.read<uint32_t>("magic");
  LLM_CHECK(magic == kMagic, "not a GGUF file (bad magic)");
  version_ = r.read<uint32_t>("version");
  LLM_CHECK(version_ == 2 || version_ == 3, "unsupported GGUF version " + std::to_string(version_));
  const uint64_t n_tensors = r.read<uint64_t>("tensor count");
  const uint64_t n_kv = r.read<uint64_t>("metadata count");
  // Each key/value needs at least a key length (8) + type (4); each tensor info at least 24 bytes.
  LLM_CHECK(n_kv <= r.remaining() / 12, "metadata count exceeds file size");
  LLM_CHECK(n_tensors <= r.remaining() / 24, "tensor count exceeds file size");

  for (uint64_t k = 0; k < n_kv; ++k) {
    std::string key = r.read_string("metadata key");
    const GGUFType type = read_type(r);
    GGUFValue value = read_value(r, type, 0);
    LLM_CHECK(metadata_.count(key) == 0, "duplicate metadata key " + key);
    metadata_.emplace(std::move(key), std::move(value));
  }

  if (const GGUFValue* a = find("general.alignment")) {
    const uint64_t align = a->as_uint();
    LLM_CHECK(align > 0 && (align & (align - 1)) == 0 && align <= 4096,
              "general.alignment must be a power of two <= 4096");
    alignment_ = static_cast<std::size_t>(align);
  }

  tensors_.reserve(static_cast<std::size_t>(n_tensors));
  for (uint64_t k = 0; k < n_tensors; ++k) {
    TensorInfo t;
    t.name = r.read_string("tensor name");
    const uint32_t n_dims = r.read<uint32_t>("tensor dims");
    LLM_CHECK(n_dims >= 1 && n_dims <= llm::kMaxDims, "tensor " + t.name + " has " + std::to_string(n_dims) + " dims");
    std::size_t n_elements = 1;
    for (uint32_t d = 0; d < n_dims; ++d) {
      const uint64_t dim = r.read<uint64_t>("tensor shape");
      LLM_CHECK(dim > 0, "tensor " + t.name + " has a zero-sized dimension");
      t.shape.push_back(dim);
      n_elements = checked_mul(n_elements, static_cast<std::size_t>(dim));
    }
    t.type = static_cast<TensorType>(r.read<uint32_t>("tensor type"));
    const TypeTraits& traits = type_traits(t.type);
    LLM_CHECK(t.shape[0] % traits.block_size == 0,
              "tensor " + t.name + ": first dimension is not a multiple of the " + traits.name + " block size");
    t.offset = r.read<uint64_t>("tensor offset");
    LLM_CHECK(t.offset % alignment_ == 0, "tensor " + t.name + " data is not aligned");
    t.n_elements = n_elements;
    t.n_bytes = checked_mul(n_elements / traits.block_size, traits.block_bytes);
    LLM_CHECK(tensor_index_.count(t.name) == 0, "duplicate tensor name " + t.name);
    tensor_index_.emplace(t.name, tensors_.size());
    tensors_.push_back(std::move(t));
  }

  // Each tensor's range is checked below; a file with no tensors (e.g. vocab-only)
  // may legitimately end right after its tensor infos, before any padding.
  data_offset_ = align_up(r.pos(), alignment_);
  for (TensorInfo& t : tensors_) {
    const std::size_t begin = checked_add(data_offset_, static_cast<std::size_t>(t.offset));
    const std::size_t end = checked_add(begin, t.n_bytes);
    LLM_CHECK(end <= size_, "tensor " + t.name + " data extends past the end of the file");
    t.data = base_ + begin;
  }
}

const GGUFValue* GGUFFile::find(const std::string& key) const {
  auto it = metadata_.find(key);
  return it == metadata_.end() ? nullptr : &it->second;
}

const GGUFValue& GGUFFile::get(const std::string& key) const {
  const GGUFValue* v = find(key);
  if (!v) throw Error("missing metadata key " + key);
  return *v;
}

Shape shape_of(const TensorInfo& t) {
  std::vector<std::size_t> dims(t.shape.begin(), t.shape.end());
  return Shape(dims);
}

TensorView<const float> f32_view(const TensorInfo& t) {
  LLM_CHECK(t.type == TensorType::F32, "tensor " + t.name + " is " + type_traits(t.type).name + ", not F32");
  LLM_CHECK(reinterpret_cast<std::uintptr_t>(t.data) % alignof(float) == 0, "tensor " + t.name + " is misaligned");
  return TensorView<const float>(reinterpret_cast<const float*>(t.data), shape_of(t), t.n_bytes / sizeof(float));
}

TensorView<const uint16_t> half_view(const TensorInfo& t) {
  LLM_CHECK(t.type == TensorType::F16 || t.type == TensorType::BF16,
            "tensor " + t.name + " is " + type_traits(t.type).name + ", not F16/BF16");
  LLM_CHECK(reinterpret_cast<std::uintptr_t>(t.data) % alignof(uint16_t) == 0, "tensor " + t.name + " is misaligned");
  return TensorView<const uint16_t>(reinterpret_cast<const uint16_t*>(t.data), shape_of(t), t.n_bytes / 2);
}

const TensorInfo* GGUFFile::find_tensor(const std::string& name) const {
  auto it = tensor_index_.find(name);
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& GGUFFile::tensor(const std::string& name) const {
  const TensorInfo* t = find_tensor(name);
  if (!t) throw Error("missing tensor " + name);
  return *t;
}

}  // namespace llm
