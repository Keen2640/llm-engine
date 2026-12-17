#include <cstring>

#include "test.h"

int main(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : nullptr;
  int ran = 0;
  for (const auto& c : test::registry()) {
    if (filter && c.name.find(filter) == std::string::npos) continue;
    const int before = test::failures();
    try {
      c.fn();
    } catch (const std::exception& e) {
      test::report(c.name.c_str(), 0, std::string("unexpected exception: ") + e.what());
    }
    std::cout << (test::failures() == before ? "  ok   " : "  FAIL ") << c.name << "\n";
    ++ran;
  }
  std::cout << ran << " tests, " << test::failures() << " failures\n";
  return test::failures() == 0 && ran > 0 ? 0 : 1;
}
