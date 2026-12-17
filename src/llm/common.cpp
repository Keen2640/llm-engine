#include "llm/common.h"

#include <sstream>

namespace llm {

void fail(const char* file, int line, const char* condition, const std::string& message) {
  std::ostringstream os;
  os << message << " (check `" << condition << "` failed at " << file << ":" << line << ")";
  throw Error(os.str());
}

}  // namespace llm
