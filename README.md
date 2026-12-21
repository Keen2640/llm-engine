# llm-engine

A large-language-model inference engine written from scratch in C++17: model
loading, tokenizer, math kernels, KV cache, batching and serving, with no ML
frameworks. The goal is to run a real open model (Qwen2.5-0.5B-Instruct)
correctly first, then fast, measured against llama.cpp.

**Status:** loads GGUF models, tokenizes, and runs the Qwen2 transformer on the CPU with a KV cache and greedy decoding (`llm generate`). Verified on a tiny random Qwen2 against an independent NumPy implementation; next is checking against the real Qwen2.5-0.5B weights. See [ROADMAP.md](ROADMAP.md)
for what's done and what's next, and [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md)
for decisions, bugs and measurements along the way.

## Build and test

Needs CMake ≥ 3.20 and a C++17 compiler (GCC or Clang).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/llm --version
./build/llm inspect path/to/model.gguf   # metadata + tensor table
./build/llm tokenize path/to/model.gguf "Hello world"   # token ids and pieces
./build/llm generate path/to/model.gguf "Once upon a time" 32   # greedy decoding
```

Debug build with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DLLM_SANITIZE=ON
cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
```

Run a subset of unit tests by name: `./build/llm_tests align`.

## Design rules

- **Untrusted input is checked.** Model files supply offsets, shapes and counts;
  every size computed from them uses overflow-checked arithmetic, and every
  assumption is an `LLM_CHECK` that fails with the condition and location.
- **Warnings are errors**, and CI builds with GCC and Clang, with and without sanitizers.
- **Numbers are measured, not claimed.** Benchmarks come with the command that produced them.

## Layout

```
src/llm/     engine library
tools/       command-line tool (llm)
tests/       unit tests (tiny built-in harness, no dependencies)
docs/        engineering log
```

## License

MIT
