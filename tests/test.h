// Minimal, dependency-free unit-test harness (no network needed to build tests).
//
//   TEST(suite_name) { EXPECT_EQ(a, b); EXPECT_THROW(expr, llm::Error); }
//
// Each TEST registers itself before main(); main runs them all, reports every
// failure with file:line, and exits non-zero if any failed. A filter argument
// runs only tests whose name contains it: `llm_tests gguf`.
#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace test {

struct Case {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}

inline int& failures() {
  static int n = 0;
  return n;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

inline void report(const char* file, int line, const std::string& msg) {
  ++failures();
  std::cerr << "  FAIL " << file << ":" << line << ": " << msg << "\n";
}

}  // namespace test

#define TEST_CONCAT_(a, b) a##b
#define TEST_CONCAT(a, b) TEST_CONCAT_(a, b)
#define TEST(name)                                                                      \
  static void TEST_CONCAT(test_fn_, name)();                                            \
  static ::test::Registrar TEST_CONCAT(test_reg_, name)(#name, TEST_CONCAT(test_fn_, name)); \
  static void TEST_CONCAT(test_fn_, name)()

#define EXPECT_TRUE(cond) \
  do { if (!(cond)) ::test::report(__FILE__, __LINE__, "expected true: " #cond); } while (0)

#define EXPECT_EQ(a, b)                                                               \
  do {                                                                                \
    /* copies, not references: `a` may be a member of a temporary that dies here */   \
    const auto va_ = (a);                                                             \
    const auto vb_ = (b);                                                             \
    if (!(va_ == vb_)) {                                                              \
      std::ostringstream os_;                                                         \
      os_ << #a " == " #b " (got " << va_ << " vs " << vb_ << ")";                    \
      ::test::report(__FILE__, __LINE__, os_.str());                                  \
    }                                                                                 \
  } while (0)

#define EXPECT_NEAR(a, b, tol)                                                        \
  do {                                                                                \
    const double va_ = static_cast<double>(a), vb_ = static_cast<double>(b);          \
    if (!(std::fabs(va_ - vb_) <= (tol))) {                                           \
      std::ostringstream os_;                                                         \
      os_ << #a " ~= " #b " (got " << va_ << " vs " << vb_ << ", tol " << (tol) << ")"; \
      ::test::report(__FILE__, __LINE__, os_.str());                                  \
    }                                                                                 \
  } while (0)

#define EXPECT_THROW(expr, Exception)                                                 \
  do {                                                                                \
    bool thrown_ = false;                                                             \
    try { (void)(expr); } catch (const Exception&) { thrown_ = true; } catch (...) {} \
    if (!thrown_) ::test::report(__FILE__, __LINE__, "expected " #Exception " from " #expr); \
  } while (0)
