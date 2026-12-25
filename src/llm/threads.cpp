#include "llm/threads.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "llm/common.h"

namespace llm {

namespace {

thread_local bool t_in_worker = false;

// Workers sleep on a condition variable until the job generation changes, run their chunk, and
// count down `pending_`; the caller runs chunk 0 itself and then waits for the count to reach 0.
class Pool {
 public:
  explicit Pool(std::size_t n) : n_(n) {
    for (std::size_t i = 1; i < n_; ++i) workers_.emplace_back([this, i] { work(i); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++gen_;
    }
    start_.notify_all();
    for (auto& w : workers_) w.join();
  }
  std::size_t size() const { return n_; }

  void run(std::size_t chunks, const std::function<void(std::size_t)>& chunk_fn) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      job_ = &chunk_fn;
      chunks_ = chunks;
      pending_ = chunks - 1;
      error_ = nullptr;
      ++gen_;
    }
    start_.notify_all();
    std::exception_ptr mine;
    t_in_worker = true;  // a parallel_for inside chunk 0 must run serially too, not re-enter the pool
    try {
      chunk_fn(0);
    } catch (...) {
      mine = std::current_exception();
    }
    t_in_worker = false;
    std::unique_lock<std::mutex> lock(mu_);
    done_.wait(lock, [this] { return pending_ == 0; });
    job_ = nullptr;
    if (mine) std::rethrow_exception(mine);
    if (error_) std::rethrow_exception(error_);
  }

 private:
  void work(std::size_t index) {
    t_in_worker = true;
    std::size_t seen = 0;
    for (;;) {
      const std::function<void(std::size_t)>* job;
      std::size_t chunks;
      {
        std::unique_lock<std::mutex> lock(mu_);
        start_.wait(lock, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
        job = job_;
        chunks = chunks_;
      }
      if (index >= chunks) continue;  // this job has fewer chunks than threads
      std::exception_ptr err;
      try {
        (*job)(index);
      } catch (...) {
        err = std::current_exception();
      }
      std::lock_guard<std::mutex> lock(mu_);
      if (err && !error_) error_ = err;
      if (--pending_ == 0) done_.notify_one();
    }
  }

  std::size_t n_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable start_, done_;
  const std::function<void(std::size_t)>* job_ = nullptr;
  std::size_t chunks_ = 0, pending_ = 0, gen_ = 0;
  bool stop_ = false;
  std::exception_ptr error_;
};

std::size_t default_threads() {
  if (const char* env = std::getenv("LLM_THREADS")) {
    const long v = std::strtol(env, nullptr, 10);
    if (v > 0) return static_cast<std::size_t>(v);
  }
  return std::max(1u, std::thread::hardware_concurrency());
}

std::mutex g_pool_mu;  // guards creating/replacing the pool (parallel_for itself is not re-entrant)
std::unique_ptr<Pool> g_pool;
std::size_t g_requested = 0;

Pool& pool() {
  std::lock_guard<std::mutex> lock(g_pool_mu);
  if (!g_pool) g_pool = std::make_unique<Pool>(g_requested ? g_requested : default_threads());
  return *g_pool;
}

}  // namespace

void set_num_threads(std::size_t n) {
  LLM_CHECK(!t_in_worker, "set_num_threads called from a worker thread");
  std::lock_guard<std::mutex> lock(g_pool_mu);
  g_requested = n;
  g_pool.reset();  // recreated with the new size on next use
}

std::size_t num_threads() { return pool().size(); }

void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn,
                  std::size_t min_chunk) {
  if (n == 0) return;
  min_chunk = std::max<std::size_t>(1, min_chunk);
  if (t_in_worker) return fn(0, n);  // no nesting: an inner loop runs on its own thread
  Pool& p = pool();
  // round down, so that every chunk really gets at least min_chunk items
  const std::size_t chunks = std::min(p.size(), std::max<std::size_t>(1, n / min_chunk));
  if (chunks <= 1) return fn(0, n);
  // chunk k covers [k*n/chunks, (k+1)*n/chunks): sizes differ by at most one
  p.run(chunks, [&](std::size_t k) { fn(k * n / chunks, (k + 1) * n / chunks); });
}

}  // namespace llm
