// Command-line entry point.
//   llm --version
//   llm inspect model.gguf          metadata and tensor table of a GGUF file
//   llm tokenize model.gguf "text"  token ids and pieces
//   llm generate model.gguf "prompt" [n]   greedy decoding, with prefill/decode timing
//   llm dump model.gguf "prompt" out.bin   activations after every layer + logits + a greedy
//                                           continuation, for tests/ref/check_qwen2.py
//   generate / dump --quant q8_0|q4_0       quantize float weights while loading
//   any command --threads N                  thread count (default LLM_THREADS, else all hardware threads)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <exception>
#include <map>
#include <string>
#include <vector>

#include <chrono>

#include "llm/common.h"
#include "llm/gguf.h"
#include "llm/model.h"
#include "llm/threads.h"
#include "llm/tokenizer.h"
#include "llm/version.h"

namespace {

llm::LoadOptions g_load;  // set by --quant

int usage() {
  std::printf("llm-engine %s: a from-scratch LLM inference engine\n\n", llm::kVersion);
  std::printf("usage:\n  llm --version\n  llm inspect <model.gguf>\n  llm tokenize <model.gguf> <text>\n  llm generate <model.gguf> <prompt> [n_tokens=32]\n  llm dump <model.gguf> <prompt> <out.bin> [n_greedy=16]\n\n"
              "generate and dump take --quant q8_0|q4_0 to quantize float weights while loading;\n"
              "--threads N sets the number of threads (default: LLM_THREADS, else every hardware thread)\n");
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

int tokenize(const char* path, const std::string& text) {
  const llm::GGUFFile f = llm::GGUFFile::open(path);
  const llm::Tokenizer tok = llm::Tokenizer::from_gguf(f);
  const auto ids = tok.encode(text);
  std::printf("%zu tokens\n", ids.size());
  for (auto id : ids) {
    const std::string piece = tok.decode({id});
    std::printf("  %6d  ", id);
    for (char ch : piece) {  // show control characters visibly
      const auto c = static_cast<unsigned char>(ch);
      if (c == '\n') std::printf("\\n");
      else if (c == '\t') std::printf("\\t");
      else if (c < 0x20) std::printf("\\x%02x", c);
      else std::printf("%c", c);
    }
    std::printf("\n");
  }
  return tok.decode(ids) == text ? 0 : 1;  // non-zero if the round trip ever fails
}

int generate(const char* path, const std::string& prompt, std::size_t n) {
  using clock = std::chrono::steady_clock;
  const llm::GGUFFile f = llm::GGUFFile::open(path);
  const llm::Tokenizer tok = llm::Tokenizer::from_gguf(f);
  const llm::Qwen2Model model = llm::Qwen2Model::load(f, g_load);
  const auto& c = model.config();
  std::fprintf(stderr, "qwen2: %zu layers, d=%zu, %zu heads (%zu kv), vocab %zu, %.1fM params, %.0f MiB of weights (%s)\n",
               c.n_layer, c.d_model, c.n_head, c.n_kv_head, c.vocab, double(model.n_params()) / 1e6,
               double(model.weight_bytes()) / 1048576.0, g_load.quantize ? llm::quant_name(g_load.quant) : "as stored");
  std::fprintf(stderr, "threads: %zu\n", llm::num_threads());
  const auto ids = tok.encode(prompt);
  llm::KVCache cache(c, ids.size() + n);
  const auto t0 = clock::now();
  llm::Tensor logits = model.forward(ids, cache);
  const auto t1 = clock::now();
  std::vector<int32_t> out{llm::argmax(logits.view().row(ids.size() - 1), c.vocab)};
  std::printf("%s", prompt.c_str());
  std::printf("%s", tok.decode({out.back()}).c_str());
  std::fflush(stdout);
  while (out.size() < n && out.back() != tok.eos_id()) {
    logits = model.forward({out.back()}, cache);
    out.push_back(llm::argmax(logits.view().row(0), c.vocab));
    std::printf("%s", tok.decode({out.back()}).c_str());
    std::fflush(stdout);
  }
  const auto t2 = clock::now();
  const double prefill = std::chrono::duration<double>(t1 - t0).count();
  const double decode = std::chrono::duration<double>(t2 - t1).count();
  std::fprintf(stderr, "\n\nprefill: %zu tokens in %.1f ms (%.1f tok/s)\ndecode:  %zu tokens in %.1f ms (%.1f tok/s)\n",
               ids.size(), prefill * 1e3, double(ids.size()) / prefill, out.size() - 1, decode * 1e3,
               out.size() > 1 ? double(out.size() - 1) / decode : 0.0);
  return 0;
}

// Named float32 arrays in the "LTF1" layout that tests/ref/gen_ops.py reads (dims innermost-first).
class LtfWriter {
 public:
  void add(const std::string& name, const std::vector<std::size_t>& dims, const float* data) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    put<uint32_t>(static_cast<uint32_t>(name.size()));
    buf_.append(name);
    put<uint32_t>(static_cast<uint32_t>(dims.size()));
    for (auto d : dims) put<uint64_t>(d);
    buf_.append(reinterpret_cast<const char*>(data), n * sizeof(float));
    ++count_;
  }
  void save(const char* path) const {
    std::string head;
    const uint32_t h[2] = {0x3146544C, count_};
    head.append(reinterpret_cast<const char*>(h), sizeof h);
    std::ofstream out(path, std::ios::binary);
    out << head << buf_;
    if (!out) throw llm::Error(std::string("cannot write ") + path);
  }

 private:
  template <class T> void put(T v) { buf_.append(reinterpret_cast<const char*>(&v), sizeof v); }  // little-endian hosts
  std::string buf_;
  uint32_t count_ = 0;
};

int dump(const char* path, const std::string& prompt, const char* out_path, std::size_t n_greedy) {
  const llm::GGUFFile f = llm::GGUFFile::open(path);
  const llm::Tokenizer tok = llm::Tokenizer::from_gguf(f);
  const llm::Qwen2Model model = llm::Qwen2Model::load(f, g_load);
  const auto& c = model.config();
  const auto ids = tok.encode(prompt);
  LtfWriter w;
  std::vector<float> ids_f(ids.begin(), ids.end());
  w.add("prompt", {ids.size()}, ids_f.data());
  llm::KVCache cache(c, ids.size() + n_greedy);
  const llm::Tensor logits = model.forward(ids, cache, [&](const std::string& name, const llm::Tensor& x) {
    w.add(name, {x.shape()[0], x.shape()[1]}, x.values().data());
  });
  w.add("logits", {c.vocab, ids.size()}, logits.values().data());
  cache.reset();
  const auto gen = model.generate_greedy(ids, n_greedy, cache);
  std::vector<float> gen_f(gen.begin(), gen.end());
  w.add("greedy", {gen.size()}, gen_f.data());
  w.save(out_path);
  std::printf("%zu prompt tokens, %zu layers, greedy: %s\n", ids.size(), c.n_layer, tok.decode(gen).c_str());
  return 0;
}

}  // namespace

int main(int argc_in, char** argv_in) {
  try {
    // pull out "--quant TYPE" wherever it is, then dispatch on the positional arguments
    std::vector<char*> args;
    for (int i = 0; i < argc_in; ++i) {
      if (std::strcmp(argv_in[i], "--threads") == 0 && i + 1 < argc_in) {
        const long n = std::strtol(argv_in[++i], nullptr, 10);
        LLM_CHECK(n > 0 && n <= 256, "--threads must be between 1 and 256");
        llm::set_num_threads(static_cast<std::size_t>(n));
      } else if (std::strcmp(argv_in[i], "--quant") == 0 && i + 1 < argc_in) {
        const std::string q = argv_in[++i];
        LLM_CHECK(q == "q8_0" || q == "q4_0", "--quant must be q8_0 or q4_0, got '" + q + "'");
        g_load.quantize = true;
        g_load.quant = q == "q8_0" ? llm::QuantType::Q8_0 : llm::QuantType::Q4_0;
      } else {
        args.push_back(argv_in[i]);
      }
    }
    const int argc = static_cast<int>(args.size());
    char** argv = args.data();
    if (argc == 2 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-v") == 0)) {
      std::printf("llm-engine %s\n", llm::kVersion);
      return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "inspect") == 0) return inspect(argv[2]);
    if (argc == 4 && std::strcmp(argv[1], "tokenize") == 0) return tokenize(argv[2], argv[3]);
    if ((argc == 4 || argc == 5) && std::strcmp(argv[1], "generate") == 0)
      return generate(argv[2], argv[3], argc == 5 ? static_cast<std::size_t>(std::stoul(argv[4])) : 32);
    if ((argc == 5 || argc == 6) && std::strcmp(argv[1], "dump") == 0)
      return dump(argv[2], argv[3], argv[4], argc == 6 ? static_cast<std::size_t>(std::stoul(argv[5])) : 16);
    return argc == 1 ? (usage(), 0) : usage();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
