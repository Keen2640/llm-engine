// Command-line entry point. Grows with the engine: today it reports its version;
// later `llm run --model model.gguf --prompt ...`.
#include <cstdio>
#include <cstring>

#include "llm/version.h"

int main(int argc, char** argv) {
  if (argc > 1 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-v") == 0)) {
    std::printf("llm-engine %s\n", llm::kVersion);
    return 0;
  }
  std::printf("llm-engine %s: a from-scratch LLM inference engine\nusage: llm --version\n", llm::kVersion);
  return argc > 1 ? 2 : 0;
}
