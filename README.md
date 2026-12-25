# llm-engine

A large-language-model inference engine written from scratch in C++17: model
loading, tokenizer, math kernels, KV cache, batching and serving, with no ML
frameworks. The goal is to run a real open model (Qwen2.5-0.5B-Instruct)
correctly first, then fast, measured against llama.cpp.

**Status:** runs Qwen2.5-0.5B-Instruct on the CPU (float32 reference path, KV cache, greedy
decoding) and matches an independent float64 reference layer by layer on the real weights:
worst relative error 2.9e-5 across 24 layers on five prompts, every top-1 prediction and every
greedy token identical, and the tokenizer identical to Hugging Face's on 2,671 texts
([results](results/qwen2.5-0.5b-reference-check.json)). Speed work has started: an AVX2 matmul chosen at run
time makes decoding 3.4x faster (1.4 → 4.8 tok/s, single thread, float32 weights) and a 75-token prefill 16x faster
([benchmark](results/matmul-avx2.json)). On ARM a NEON kernel does the same, 6-10x faster than the plain
loop on GitHub's ARM runner ([benchmark](results/matmul-neon.json)); CI tests both architectures. Q8_0 and Q4_0 weights
(ggml's formats, bit-exact with llama.cpp's quantizer) cut weights from 1,885 to 501 / 265 MiB and make decoding
2.5x / 2.9x faster; Q8_0 costs +0.3% perplexity, Q4_0 +19% ([results](results/quantization.json)). A thread pool splits matmul rows and attention heads across cores with bit-identical results at
any thread count: on 4 cores, Q4_0 decoding runs at 34.8 tok/s and a 75-token prefill at 182 tok/s
([results](results/threads.json)). A same-machine benchmark against llama.cpp comes next. See [ROADMAP.md](ROADMAP.md)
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
./build/llm dump path/to/model.gguf "prompt" out.bin 16   # activations after every layer
./build/llm generate path/to/model.gguf "Once upon a time" 32 --quant q8_0   # 8-bit weights (or q4_0)
./build/llm generate path/to/model.gguf "Once upon a time" 32 --threads 4   # thread count (default: all cores)
./build/llm_bench 5   # matmul kernels on Qwen2.5-0.5B's shapes (LLM_MATMUL=reference forces the plain loop)
```

Debug build with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DLLM_SANITIZE=ON
cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
```

Run a subset of unit tests by name: `./build/llm_tests align`.

## Checking against the real model

The reference is a float64 NumPy transcription of Hugging Face's Qwen2 code that reads the
original checkpoint itself (no PyTorch, no engine code). `tools/hf_to_gguf.py` converts the
checkpoint for the engine, keeping the BF16 weights bit for bit.

```bash
pip install numpy gguf==0.19.0 tokenizers==0.22.1
H=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main
mkdir -p models/qwen && for f in config.json tokenizer.json model.safetensors; do curl -L -o models/qwen/$f $H/$f; done
python3 tools/hf_to_gguf.py models/qwen models/qwen/qwen2.5-0.5b-instruct-bf16.gguf
./build/llm dump models/qwen/qwen2.5-0.5b-instruct-bf16.gguf "The capital of France is" dump.bin 16
python3 tests/ref/check_qwen2.py --hf models/qwen dump.bin           # per-layer error, top-1, greedy
python3 tests/ref/check_tokenizer.py build/llm models/qwen/qwen2.5-0.5b-instruct-bf16.gguf models/qwen/tokenizer.json
```

`check_qwen2.py --gguf FILE` instead reads the reference weights from any GGUF file with
llama.cpp's `gguf` package; CI runs it on the tiny test model.

## Design rules

- **Untrusted input is checked.** Model files supply offsets, shapes and counts;
  every size computed from them uses overflow-checked arithmetic, and every
  assumption is an `LLM_CHECK` that fails with the condition and location.
- **Warnings are errors**, and CI builds with GCC and Clang, with and without sanitizers.
- **Numbers are measured, not claimed.** Benchmarks come with the command that produced them.

## Layout

```
src/llm/     engine library
tools/       command-line tool (llm), Hugging Face → GGUF converter
tests/       unit tests (tiny built-in harness, no dependencies)
docs/        engineering log
results/     measured results, with the commands that produced them
```

## License

MIT
