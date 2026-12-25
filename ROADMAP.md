# Roadmap

A from-scratch LLM inference engine in C++17: no ML frameworks in the engine.
Test model: **Qwen2.5-0.5B-Instruct** (Apache-2.0, small enough for CPU work).
Python/NumPy appear only in tests, as an independent reference.

Each step lands as one pull request with unit tests, a ticked box here and a
dated entry in `docs/ENGINEERING_LOG.md`. Every number in the README is
measured in this repo with the command to reproduce it.

## Foundations
- [x] Build system, error handling with checked size arithmetic, test harness, CLI, CI (GCC + Clang, ASan + UBSan)

## Phase 1: load a model
- [x] GGUF reader: mmap, header, metadata key/values, tensor infos, alignment; tested on synthetic GGUF files built in the tests, including truncated and corrupt files
- [x] Tensor and shape utilities with bounds-checked views over mapped memory (+ exact FP16/BF16 conversion)
- [x] Reference ops: matmul, RMSNorm, RoPE, softmax, SiLU/SwiGLU; tested against NumPy
- [x] Byte-level BPE tokenizer (merges, special tokens); tested on fixtures

## Phase 2: generate text
- [x] Qwen2 forward pass on CPU with a KV cache; greedy decoding (verified on a tiny random Qwen2 against NumPy)
- [x] Layer-by-layer correctness against a reference implementation on the real Qwen2.5-0.5B-Instruct weights (+ tokenizer vs Hugging Face `tokenizers`, HF → GGUF converter)

## Phase 3: make it fast
- [x] SIMD (AVX2 + FMA, chosen at run time) and cache-blocked matmul, benchmarked against the reference version
- [x] NEON version of the matmul kernel (tested natively on GitHub's ARM runner, plus qemu locally)
- [x] Q8_0 and Q4_0 quantization with dequantization inside the matmul; accuracy and speed numbers
- [x] Multithreading across rows/heads; scaling numbers (bit-identical results at any thread count; ThreadSanitizer in CI)
- [ ] Benchmarks vs llama.cpp on the same machine: tokens/s, time to first token, memory
- [ ] Q4_K (per-sub-block scales and minimums): close most of Q4_0's +19% perplexity gap at the same size

## Phase 4: serve it
- [ ] Paged KV cache (fixed-size blocks, block table)
- [ ] Continuous batching scheduler
- [ ] OpenAI-compatible streaming HTTP server

## Phase 5: GPU and beyond
- [ ] Metal kernels: matmul, fused attention, RMSNorm, RoPE (needs a Mac)
- [ ] Speculative decoding with a draft model
