#include <cstddef>
#include <limits>
#include <string>

#include "llm/common.h"
#include "test.h"

TEST(check_passes_when_true) { LLM_CHECK(1 + 1 == 2, "math"); }

TEST(check_throws_with_condition_and_location) {
  bool caught = false;
  try {
    LLM_CHECK(2 < 1, "bad header");
  } catch (const llm::Error& e) {
    caught = true;
    const std::string msg = e.what();
    EXPECT_TRUE(msg.find("bad header") != std::string::npos);
    EXPECT_TRUE(msg.find("2 < 1") != std::string::npos);
    EXPECT_TRUE(msg.find("test_common.cpp") != std::string::npos);
  }
  EXPECT_TRUE(caught);
}

TEST(checked_mul_detects_overflow) {
  const std::size_t big = std::numeric_limits<std::size_t>::max() / 2 + 1;
  EXPECT_EQ(llm::checked_mul(3, 7), std::size_t{21});
  EXPECT_EQ(llm::checked_mul(0, big), std::size_t{0});
  EXPECT_THROW(llm::checked_mul(big, 2), llm::Error);
}

TEST(checked_add_detects_overflow) {
  EXPECT_EQ(llm::checked_add(40, 2), std::size_t{42});
  EXPECT_THROW(llm::checked_add(std::numeric_limits<std::size_t>::max(), 1), llm::Error);
}

TEST(align_up_rounds_to_power_of_two) {
  EXPECT_EQ(llm::align_up(0, 32), std::size_t{0});
  EXPECT_EQ(llm::align_up(1, 32), std::size_t{32});
  EXPECT_EQ(llm::align_up(32, 32), std::size_t{32});
  EXPECT_EQ(llm::align_up(33, 32), std::size_t{64});
  EXPECT_THROW(llm::align_up(10, 24), llm::Error);  // not a power of two
  EXPECT_THROW(llm::align_up(std::numeric_limits<std::size_t>::max(), 32), llm::Error);
}
