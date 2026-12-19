// Loads tests/fixtures/*.bin written by tests/ref/gen_ops.py ("LTF1": named float32 arrays).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "llm/common.h"
#include "llm/tensor.h"

namespace fixtures {

struct Array {
  std::vector<std::size_t> dims;  // innermost first (ggml order)
  std::vector<float> data;
  llm::Tensor tensor() const {
    llm::Tensor t{llm::Shape(dims)};
    t.values() = data;
    return t;
  }
};

inline std::map<std::string, Array> load(const std::string& file) {
  std::ifstream f(std::string(LLM_FIXTURES_DIR) + "/" + file, std::ios::binary);
  LLM_CHECK(f.good(), "cannot open fixture " + file + " (regenerate with tests/ref/gen_ops.py)");
  auto rd = [&](void* p, std::size_t n) {
    f.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
    LLM_CHECK(f.good(), "truncated fixture " + file);
  };
  uint32_t magic = 0, n = 0;
  rd(&magic, 4);
  rd(&n, 4);
  LLM_CHECK(magic == 0x3146544Cu, "bad fixture magic");
  std::map<std::string, Array> out;
  for (uint32_t k = 0; k < n; ++k) {
    uint32_t len = 0, nd = 0;
    rd(&len, 4);
    std::string name(len, '\0');
    rd(name.data(), len);
    rd(&nd, 4);
    Array a;
    std::size_t count = 1;
    for (uint32_t d = 0; d < nd; ++d) {
      uint64_t dim = 0;
      rd(&dim, 8);
      a.dims.push_back(static_cast<std::size_t>(dim));
      count = llm::checked_mul(count, static_cast<std::size_t>(dim));
    }
    a.data.resize(count);
    rd(a.data.data(), count * sizeof(float));
    out.emplace(name, std::move(a));
  }
  return out;
}

// Largest |got - want| / (atol + rtol * |want|); <= 1 means every element is within tolerance.
inline double worst_error(const std::vector<float>& got, const std::vector<float>& want, double rtol, double atol) {
  LLM_CHECK(got.size() == want.size(), "size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double e = std::fabs(double(got[i]) - double(want[i])) / (atol + rtol * std::fabs(double(want[i])));
    worst = std::isnan(e) ? 1e30 : std::max(worst, e);
  }
  return worst;
}

}  // namespace fixtures
