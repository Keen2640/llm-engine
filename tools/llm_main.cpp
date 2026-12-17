// Command-line entry point.
//   llm --version
//   llm inspect model.gguf     metadata and tensor table of a GGUF file
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <string>

#include "llm/gguf.h"
#include "llm/version.h"

namespace {

int usage() {
  std::printf("llm-engine %s: a from-scratch LLM inference engine\n\n", llm::kVersion);
  std::printf("usage:\n  llm --version\n  llm inspect <model.gguf>\n");
  return 2;
}

int inspect(const char* path) {
  const llm::GGUFFile f = llm::GGUFFile::open(path);
  std::printf("GGUF v%u, %zu bytes, alignment %zu, tensor data at offset %zu\n\n", f.version(), f.file_size(),
              f.alignment(), f.data_offset());
  std::printf("metadata (%zu keys):\n", f.metadata().size());
  for (const auto& [key, value] : f.metadata()) std::printf("  %-48s %s\n", key.c_str(), value.to_string().c_str());

  std::map<std::string, std::size_t> bytes_by_type;
  std::size_t total = 0;
  std::printf("\ntensors (%zu):\n", f.tensors().size());
  for (const auto& t : f.tensors()) {
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? " x " : "") + std::to_string(t.shape[d]);
    const char* type = llm::type_traits(t.type).name;
    std::printf("  %-40s %-6s [%s]  %zu bytes\n", t.name.c_str(), type, shape.c_str(), t.n_bytes);
    bytes_by_type[type] += t.n_bytes;
    total += t.n_bytes;
  }
  std::printf("\ntensor bytes by type:");
  for (const auto& [type, bytes] : bytes_by_type) std::printf("  %s %.1f MiB", type.c_str(), double(bytes) / 1048576.0);
  std::printf("\ntotal: %.1f MiB\n", double(total) / 1048576.0);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-v") == 0)) {
      std::printf("llm-engine %s\n", llm::kVersion);
      return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "inspect") == 0) return inspect(argv[2]);
    return argc == 1 ? (usage(), 0) : usage();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
