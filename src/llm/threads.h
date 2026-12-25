// A small fixed thread pool for data-parallel loops.
//
// parallel_for(n, fn) splits [0, n) into one contiguous chunk per thread and calls fn(begin, end)
// on each, the calling thread taking the first chunk. Work is split by index only, never by timing,
// so every output element is computed by exactly one thread in the same order as with one thread:
// results are bit-identical for any thread count (the tests check this).
//
// The pool size comes from set_num_threads(), else the LLM_THREADS environment variable, else the
// number of hardware threads. A parallel_for called from inside a worker runs serially (no nesting),
// and an exception thrown by fn is rethrown in the caller after all chunks have finished.
#pragma once

#include <cstddef>
#include <functional>

namespace llm {

void set_num_threads(std::size_t n);  // 0 = default (LLM_THREADS or the hardware thread count)
std::size_t num_threads();

// fn(begin, end) over [0, n), split into at most num_threads() chunks of at least `min_chunk`.
void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn,
                  std::size_t min_chunk = 1);

}  // namespace llm
