// The thread pool, and the promise that threading never changes results: matmuls and the model's
// logits must be bit-identical at every thread count.
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "fixtures.h"
#include "llm/gguf.h"
#include "llm/model.h"
#include "llm/ops.h"
#include "llm/quant.h"
#include "llm/threads.h"
#include "test.h"

using llm::Shape;
using llm::Tensor;

namespace {
struct ThreadsGuard {  // restore the default pool size after a test
  ~ThreadsGuard() { llm::set_num_threads(0); }
};
Tensor random_tensor(const Shape& s, uint32_t seed) {
  Tensor t{s};
  for (float& v : t.values()) {
    seed = seed * 1664525u + 1013904223u;
    v = static_cast<float>(seed >> 8) / 16777216.0f * 2.0f - 1.0f;
  }
  return t;
}
}  // namespace

TEST(parallel_for_runs_every_index_exactly_once) {
  ThreadsGuard g;
  for (std::size_t threads : {1u, 2u, 3u, 4u, 7u}) {
    llm::set_num_threads(threads);
    EXPECT_EQ(llm::num_threads(), threads);
    for (std::size_t n : {0u, 1u, 2u, 3u, 7u, 100u, 1001u}) {
      std::vector<std::atomic<int>> hits(n);
      llm::parallel_for(n, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) hits[i]++;
      });
      bool once = true;
      for (auto& h : hits) once = once && h == 1;
      EXPECT_TRUE(once);
    }
  }
}

TEST(parallel_for_respects_the_minimum_chunk) {
  ThreadsGuard g;
  llm::set_num_threads(4);
  std::atomic<int> chunks{0};
  std::atomic<std::size_t> smallest{1000};
  llm::parallel_for(
      40,
      [&](std::size_t b, std::size_t e) {
        chunks++;
        std::size_t cur = smallest;
        while (e - b < cur && !smallest.compare_exchange_weak(cur, e - b)) {
        }
      },
      16);
  EXPECT_EQ(chunks.load(), 2);  // 40 values, at least 16 each: 2 chunks, not 4
  EXPECT_TRUE(smallest.load() >= 16);
}

TEST(parallel_for_rethrows_and_the_pool_keeps_working) {
  ThreadsGuard g;
  llm::set_num_threads(4);
  EXPECT_THROW(llm::parallel_for(8,
                                 [](std::size_t b, std::size_t) {
                                   if (b >= 4) throw std::runtime_error("chunk failed");
                                 }),
               std::runtime_error);
  std::atomic<std::size_t> sum{0};
  llm::parallel_for(100, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i) sum += i;
  });
  EXPECT_EQ(sum.load(), std::size_t{4950});
}

TEST(nested_parallel_for_runs_inline) {
  ThreadsGuard g;
  llm::set_num_threads(4);
  std::vector<std::atomic<int>> hits(64);
  llm::parallel_for(8, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i)
      llm::parallel_for(8, [&](std::size_t b2, std::size_t e2) {
        for (std::size_t j = b2; j < e2; ++j) hits[i * 8 + j]++;
      });
  });
  bool once = true;
  for (auto& h : hits) once = once && h == 1;
  EXPECT_TRUE(once);
}

TEST(matmul_results_do_not_depend_on_thread_count) {
  ThreadsGuard g;
  const Tensor W = random_tensor(Shape{896, 300}, 1), x1 = random_tensor(Shape{896, 1}, 2),
               x9 = random_tensor(Shape{896, 9}, 3);
  const llm::QMatrix q8 = llm::QMatrix::quantize(W.view(), llm::QuantType::Q8_0);
  const llm::QMatrix q4 = llm::QMatrix::quantize(W.view(), llm::QuantType::Q4_0);
  auto run_all = [&] {
    std::vector<std::vector<float>> out;
    for (const Tensor* x : {&x1, &x9}) {
      for (auto impl : llm::kMatmulImpls) {
        if (!llm::matmul_supported(impl)) continue;
        Tensor y{Shape{300, x->shape()[1]}};
        llm::matmul_with(impl, W.view(), x->view(), y.view());
        out.push_back(y.values());
        for (const llm::QMatrix* q : {&q8, &q4}) {
          llm::matmul_q_with(impl, *q, x->view(), y.view());
          out.push_back(y.values());
        }
      }
    }
    return out;
  };
  llm::set_num_threads(1);
  const auto one = run_all();
  for (std::size_t threads : {2u, 3u, 4u}) {
    llm::set_num_threads(threads);
    EXPECT_TRUE(run_all() == one);
  }
}

TEST(model_logits_do_not_depend_on_thread_count) {
  ThreadsGuard g;
  const llm::GGUFFile f = llm::GGUFFile::open(std::string(LLM_FIXTURES_DIR) + "/tiny_qwen2.gguf");
  const llm::Qwen2Model m = llm::Qwen2Model::load(f);
  const std::vector<int32_t> prompt = {5, 300, 17, 412, 99, 640, 2, 250};
  auto logits = [&] {
    llm::KVCache cache(m.config(), 32);
    std::vector<float> all = m.forward(prompt, cache).values();
    const auto step = m.forward({7}, cache).values();  // and one cached decoding step
    all.insert(all.end(), step.begin(), step.end());
    return all;
  };
  llm::set_num_threads(1);
  const auto one = logits();
  for (std::size_t threads : {2u, 3u, 4u}) {
    llm::set_num_threads(threads);
    EXPECT_TRUE(logits() == one);
  }
}
