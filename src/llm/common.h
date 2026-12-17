// Core error handling shared by every part of the engine.
//
// Loading a model means trusting byte offsets, shapes and counts read from a
// file. Every such assumption is checked with LLM_CHECK, which throws
// llm::Error carrying the failed condition and its source location, so a
// corrupt file fails loudly instead of reading out of bounds.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace llm {

class Error : public std::runtime_error {
 public:
  explicit Error(const std::string& what) : std::runtime_error(what) {}
};

[[noreturn]] void fail(const char* file, int line, const char* condition, const std::string& message);

// Overflow-checked size arithmetic for sizes computed from untrusted headers.
inline std::size_t checked_mul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw Error("size overflow in multiplication");
  }
  return a * b;
}

inline std::size_t checked_add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw Error("size overflow in addition");
  }
  return a + b;
}

// Round `value` up to a multiple of `alignment` (a power of two), checking for overflow.
inline std::size_t align_up(std::size_t value, std::size_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw Error("alignment must be a power of two");
  }
  return checked_add(value, alignment - 1) & ~(alignment - 1);
}

}  // namespace llm

#define LLM_CHECK(cond, msg)                                 \
  do {                                                       \
    if (!(cond)) ::llm::fail(__FILE__, __LINE__, #cond, msg); \
  } while (0)
