// Matmul benchmark: every kernel, float32 and quantized (Q8_0, Q4_0), on the matrix shapes of Qwen2.5-0.5B, for one token (decoding)
// and for a 64-token prompt (prefill).
//
//   llm_bench [reps=5]
//
// Prints the median time of `reps` runs, GFLOP/s (2 * in * out * n / time) and the speed-up over
// the reference loop. Inputs are random; each kernel's output is checked against the reference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <string>
#include <vector>

#include "llm/ops.h"
#include "llm/quant.h"
#include "llm/tensor.h"

namespace {

double median_seconds(int reps, const std::function<void()>& f) {
  std::vector<double> t;
  f();  // warm-up: page in the buffers
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 5;
  struct Case {
    const char* name;
    std::size_t in, out;
  };
  // Qwen2.5-0.5B: d_model 896, 2 KV heads x 64, feed-forward 4864, vocabulary 151936
  const Case cases[] = {{"attn q/o 896x896", 896, 896},       {"attn k/v 896x128", 896, 128},
                        {"ffn gate/up 896x4864", 896, 4864},  {"ffn down 4864x896", 4864, 896},
                        {"logits 896x151936", 896, 151936}};
  std::printf("%-22s %4s  %-10s %10s %9s %8s\n", "shape (in x out)", "n", "kernel", "median ms", "GFLOP/s", "speed-up");
  uint32_t seed = 1;
  auto rnd = [&] {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>(seed >> 8) / 16777216.0f - 0.5f;
  };
  for (const auto& c : cases) {
    llm::Tensor W{llm::Shape{c.in, c.out}};
    for (float& v : W.values()) v = rnd();
    const llm::QMatrix W8 = llm::QMatrix::quantize(W.view(), llm::QuantType::Q8_0);
    const llm::QMatrix W4 = llm::QMatrix::quantize(W.view(), llm::QuantType::Q4_0);
    for (std::size_t n : {std::size_t{1}, std::size_t{64}}) {
      if (c.out > 100000 && n > 1) continue;  // logits are only needed for the last prompt token
      llm::Tensor x{llm::Shape{c.in, n}}, ref{llm::Shape{c.out, n}}, y{llm::Shape{c.out, n}};
      for (float& v : x.values()) v = rnd();
      double ref_s = 0.0;
      for (auto impl : llm::kMatmulImpls) {
        if (!llm::matmul_supported(impl)) continue;
        llm::Tensor& out = impl == llm::MatmulImpl::Reference ? ref : y;
        const double s = median_seconds(reps, [&] { llm::matmul_with(impl, W.view(), x.view(), out.view()); });
        if (impl == llm::MatmulImpl::Reference) ref_s = s;
        double worst = 0.0;
        for (std::size_t i = 0; i < out.values().size(); ++i)
          worst = std::max(worst, double(std::fabs(out.values()[i] - ref.values()[i])));
        const double gflops = 2.0 * double(c.in) * double(c.out) * double(n) / s / 1e9;
        std::printf("%-22s %4zu  %-10s %10.3f %9.2f %7.1fx%s\n", c.name, n, llm::matmul_name(impl), s * 1e3, gflops,
                    ref_s / s, worst > 1e-3 ? "  MISMATCH" : "");
        if (worst > 1e-3) return 1;
      }
      // quantized weights with the best kernel; their error vs float32 is quantization, not a bug,
      // so it is reported as a relative error (and only a grossly wrong result fails)
      for (const llm::QMatrix* q : {&W8, &W4}) {
        const auto impl = llm::matmul_default();
        const double s = median_seconds(reps, [&] { llm::matmul_q_with(impl, *q, x.view(), y.view()); });
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < y.values().size(); ++i) {
          const double d = double(y.values()[i]) - ref.values()[i];
          num += d * d;
          den += double(ref.values()[i]) * ref.values()[i];
        }
        const double rel = std::sqrt(num / den);
        const std::string name = std::string(llm::quant_name(q->type())) + " " + llm::matmul_name(impl);
        const double gflops = 2.0 * double(c.in) * double(c.out) * double(n) / s / 1e9;
        std::printf("%-22s %4zu  %-10s %10.3f %9.2f %7.1fx  rel. error %.1e\n", c.name, n, name.c_str(), s * 1e3, gflops,
                    ref_s / s, rel);
        if (rel > (q == &W8 ? 0.02 : 0.2)) return 1;
      }
    }
  }
  return 0;
}
