// Builds synthetic GGUF files in memory for tests: valid ones, and ones with
// specific corruptions. Writes the same layout llama.cpp does.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "llm/gguf.h"

namespace testgguf {

class Writer {
 public:
  std::vector<uint8_t> buf;

  template <typename T>
  void put(T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
  }
  void str(const std::string& s) {
    put<uint64_t>(s.size());
    buf.insert(buf.end(), s.begin(), s.end());
  }
  void header(uint64_t n_tensors, uint64_t n_kv, uint32_t version = 3, uint32_t magic = 0x46554747) {
    put<uint32_t>(magic);
    put<uint32_t>(version);
    put<uint64_t>(n_tensors);
    put<uint64_t>(n_kv);
  }
  void kv_u32(const std::string& k, uint32_t v) { str(k); put<uint32_t>(4); put<uint32_t>(v); }
  void kv_i32(const std::string& k, int32_t v) { str(k); put<uint32_t>(5); put<int32_t>(v); }
  void kv_f32(const std::string& k, float v) { str(k); put<uint32_t>(6); put<float>(v); }
  void kv_bool(const std::string& k, bool v) { str(k); put<uint32_t>(7); put<uint8_t>(v ? 1 : 0); }
  void kv_str(const std::string& k, const std::string& v) { str(k); put<uint32_t>(8); str(v); }
  void kv_u64(const std::string& k, uint64_t v) { str(k); put<uint32_t>(10); put<uint64_t>(v); }
  void kv_f64(const std::string& k, double v) { str(k); put<uint32_t>(12); put<double>(v); }
  void kv_str_array(const std::string& k, const std::vector<std::string>& items) {
    str(k);
    put<uint32_t>(9);
    put<uint32_t>(8);
    put<uint64_t>(items.size());
    for (const auto& s : items) str(s);
  }
  void tensor_info(const std::string& name, const std::vector<uint64_t>& shape, uint32_t type, uint64_t offset) {
    str(name);
    put<uint32_t>(static_cast<uint32_t>(shape.size()));
    for (uint64_t d : shape) put<uint64_t>(d);
    put<uint32_t>(type);
    put<uint64_t>(offset);
  }
  void pad_to(std::size_t alignment) {
    while (buf.size() % alignment != 0) buf.push_back(0);
  }
  void bytes(std::size_t n, uint8_t fill) { buf.insert(buf.end(), n, fill); }
};

inline std::string write_temp(const std::vector<uint8_t>& data, const std::string& name) {
  const char* tmp = std::getenv("TMPDIR");
  std::string path = std::string(tmp ? tmp : "/tmp") + "/llm_test_" + name + ".gguf";
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  return path;
}

}  // namespace testgguf
