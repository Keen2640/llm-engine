# Engineering log

Decisions, bugs and measurements, newest last.

## 2026-12-17: foundations

**What:** CMake build, `llm::Error` + `LLM_CHECK`, overflow-checked size helpers
(`checked_mul`, `checked_add`, `align_up`), a dependency-free test harness, the
`llm` CLI, and CI on GCC and Clang with ASan + UBSan.

**Why these first:** the next step parses GGUF files, where every offset and
tensor size comes from the file. A corrupt or hostile header can make
`n_elements * type_size` wrap around and turn into an out-of-bounds read. The
size helpers and sanitizer builds exist so that the parser is built on checked
arithmetic from day one rather than retrofitted.

**No external test framework:** GoogleTest would need a network fetch at
configure time. A ~70-line harness (`tests/test.h`) keeps builds offline and
fast; it can be swapped later if the tests outgrow it.

**Hit along the way:** the Clang sanitizer build failed to link locally because
the container lacked `libclang-rt-18-dev` (the ASan runtime). CI installs it
explicitly so the Clang sanitizer job can't fail for the same reason.

**Verified:** `ctest` passes in three local configurations: GCC Release, GCC
Debug + ASan/UBSan, Clang Debug + ASan/UBSan (5 unit tests + CLI version check).

## 2026-12-17: GGUF reader

**What:** `llm::GGUFFile` maps a GGUF file (v2/v3) and parses the header,
metadata (all 13 value types, including nested arrays such as the tokenizer
vocab), the tensor table and the aligned data section. Tensors are zero-copy
views into the mapping. Knows the sizes of F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/
Q8_0/Q8_1 and the K-quants (Q2_K–Q8_K). New CLI: `llm inspect model.gguf`.

**Treating the file as hostile:** every count, length, shape and offset comes
from the file, so each is validated before use: string and array lengths
against the remaining bytes (before allocating), tensor counts against the
minimum encoded size, shapes with overflow-checked multiplication, offsets
against `general.alignment`, the first dimension against the quant block size,
and every tensor's byte range against the file size. Fields are read with
`memcpy`, since the file gives no alignment guarantee for them.

**Tests:** 10 GGUF tests on synthetic files built by `tests/gguf_writer.h`.
The strongest one cuts a 1008-byte sample file at **every possible length** and
requires each of the 1008 prefixes to throw `llm::Error`. Under ASan that
proves no truncation point reads out of bounds. Others cover hostile counts
(2^60 metadata entries, a 2^40-byte string, a 2^40-element array), a
2^40 x 2^40 tensor whose element count overflows, misaligned offsets, unknown
types, duplicate keys/tensors and bad alignment values.

**Bugs found on the way:**
- *Use-after-free in the test harness, caught by ASan.* `EXPECT_EQ` bound a
  `const auto&` to its argument. In `EXPECT_EQ(parse(buf).tensor("t").n_bytes, 16)`
  that reference pointed into a temporary `GGUFFile` that died at the end of the
  declaration, so the comparison read freed memory. The macro now copies its
  operands.
- *Too strict on files with no tensors.* The reader required the aligned data
  offset to lie inside the file even when there are no tensors, so a valid
  metadata-only file (e.g. vocab-only) that ends right after its header was
  rejected. Each tensor's range is checked individually instead.

**Verified:** `ctest` passes in GCC Release, GCC Debug + ASan/UBSan and Clang
Debug + ASan/UBSan (15 unit tests + 2 CLI tests).

```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DLLM_SANITIZE=ON && cmake --build build-asan && ctest --test-dir build-asan
```

## 2026-12-18: tensor views and half precision

**What:** `llm::Shape` (rank 1-4, ggml order, overflow-checked element
count), `TensorView<T>` (non-owning, strided, bounds-checked `at()`, `row()`,
`slice()`, `reshape()`, implicit mutable-to-const conversion), an owning
`Tensor` for activations, and FP16/BF16 to FP32 conversion. The GGUF reader
gains `f32_view()` / `half_view()`, so an F32 weight in a mapped model file
becomes a bounds-checked view with no copy.

**Design choice: checks at the edges, not in the inner loop.** `at()` checks
every index and is for tests and setup code. Kernels validate shapes once and
then walk raw pointers from `row()`, so bounds checking costs nothing per
element. Views carry strides so `slice()` can express "columns 1-2 of every
row" without copying; `reshape()` refuses non-contiguous views instead of
silently reading the wrong elements.

**Half precision tested exhaustively, not by examples:**
- all 65,536 FP16 bit patterns decode to exactly the value an independent
  arithmetic decoder (in double) gives, sign of zero included;
- every non-NaN FP16 value survives FP16 -> FP32 -> FP16 unchanged;
- for every pair of adjacent positive halves, the exact midpoint rounds to the
  even one and the floats just below and above it round down and up
  (31,743 pairs x 3 = 95,229 checks of round-to-nearest-even);
- edge cases: 65520 rounds to infinity (a tie with an even neighbor that
  overflows), the 2^-25 tie rounds to zero, NaN stays NaN.

**Hit along the way:**
- `kMaxDims` was defined both in the GGUF reader and the new header. The
  compiler caught the ambiguity; there's now one definition.
- `EXPECT_THROW((Shape{}), ...)` failed because `Shape{}` is
  value-initialization, which calls the default constructor, not the
  initializer-list one (a well-known C++ brace-init rule). The empty default
  state is intended, for empty views; the test now checks an explicit
  rank-0 vector instead.

**Verified:** 25 unit tests + 2 CLI tests pass in GCC Release, GCC Debug +
ASan/UBSan and Clang Debug + ASan/UBSan. The exhaustive half-precision tests
take about 3 ms (`./build/llm_tests fp`).

## 2026-12-19: reference ops vs NumPy

**What:** float32 reference kernels in `src/llm/ops.{h,cpp}`: `matmul`
(W {in, out} times a batch of tokens), `rms_norm`, `softmax` (stable:
subtracts the row max), `silu`, `swiglu`, and `rope_neox` (rotary position
embedding as Qwen2 uses it: element i rotates with element i + head_dim/2,
theta = 1e6). Plain loops by design: these are the ground truth the fast
SIMD/quantized kernels will be tested against later.

**Independent reference:** `tests/ref/gen_ops.py` implements the same math in
NumPy (in float64), RoPE written the Hugging Face way (`rotate_half` +
concatenated cos/sin) rather than mirroring the C++ loop. It writes inputs and
expected outputs to `tests/fixtures/ops.bin` (118 KB) so the C++ tests run
without Python; a CI job re-runs NumPy and checks the committed fixtures
still match (`python3 tests/ref/gen_ops.py --check`).

**Measured agreement with NumPy** (max absolute error over all outputs):

| op | max abs error |
|---|---|
| matmul 8→5, 3 tokens | 5.96e-08 |
| matmul 96→64, 7 tokens | 1.19e-06 |
| matmul 896→8, 2 tokens | 2.38e-06 |
| rms_norm (d = 896) | 4.77e-07 |
| softmax (incl. logits around ±600) | 3.73e-09 |
| swiglu | 1.91e-06 |
| rope (positions up to 4095) | 2.38e-07 |

All are at float32 rounding level. Two choices that keep them there: RMSNorm
accumulates the sum of squares in double (896 squares in float lose digits),
and RoPE computes angles in double, since `4095 * inv_freq` in float would
shift high positions.

**Testing the tests:** with two classic bugs planted (RoPE pairing neighbors
2i/2i+1 GPT-J style instead of i/i+d/2, and RMSNorm missing its square root),
the NumPy comparison caught both: 3 tests failed. With the code restored, all
32 unit tests pass in GCC Release, GCC Debug + ASan/UBSan and Clang Debug +
ASan/UBSan.

## 2026-12-20: byte-level BPE tokenizer (Phase 1 done)

**What:** `llm::Tokenizer` loads a byte-level BPE vocabulary from GGUF
metadata (`tokenizer.ggml.model = "gpt2"`, `.pre = "qwen2"`, `.tokens`,
`.token_type`, `.merges`, the special-token ids), exactly the keys a real
Qwen2 GGUF uses. Pipeline: split on special tokens (`<|im_start|>` etc.,
longest match first), pre-tokenize with Qwen2's regex, map bytes to
printable code points (GPT-2's table), then merge the lowest-ranked adjacent
pair until none applies. `decode()` inverts it byte for byte; invalid UTF-8
still encodes because every byte is a base token. New CLI: `llm tokenize`.

**The pre-tokenizer is a hand-written scanner, not a regex library.**
Qwen2's pattern has seven alternatives, and two of them only behave as they
do because of backtracking: `\s*[\r\n]+` ends at the *last* newline inside a
whitespace run, and `\s+(?!\S)` leaves the final space of a run for the next
word (`"a  b"` -> `"a", " ", " b"`). Each alternative is implemented with a
comment saying which regex behavior it reproduces. Contractions are
case-insensitive, which includes `ſ` (U+017F), since it case-folds to `s`.

**Unicode tables generated from the reference engine.** `\p{L}`, `\p{N}` and
`\s` come from the same Python `regex` module the reference pre-tokenizer
uses, written to `src/llm/unicode_data.inc` as sorted ranges and
binary-searched. So "what is a letter" cannot drift between the two.

**Reference and fixtures:** `tests/ref/gen_tokenizer.py` trains a 400-merge
BPE on a fixed multilingual corpus, writes it as a GGUF file (loaded in C++
through our own reader), and records ids and pre-tokenizer splits for 33
cases: CJK, Devanagari, Arabic, Cyrillic, emoji with skin-tone modifiers,
combining accents, NBSP / ideographic space, CRLF, tabs, digit runs, chat
special tokens, control bytes. The C++ tokenizer matches every id and every
split, and round-trips every case exactly. CI re-runs the generator and
requires byte-identical output (pinned `regex==2026.11.23`).

**A test that couldn't fail.** I planted two pre-tokenizer bugs to test the
tests: dropping the `\s+(?!\S)` backtracking was caught, but dropping the
`ſ` case-fold was *not*. My case `"ſ'ſ 'ſ"` never needed the rule (another
alternative produces the same pieces). A new case, `"x'ſt"`, does: with the
rule it splits `'ſ` | `t`, without it stays `'ſt`. Even then, the id
comparison didn't fail, because with a small vocabulary different splits
can produce identical ids when no merge crosses the boundary. So the
reference now also records **pre-tokenizer splits**, compared on their own;
both planted bugs are caught there.

**Also caught:** a CLI test assumed "Hello world" is 2 tokens (true for real
Qwen2, not for a 400-merge test vocabulary); the expected count now comes
from the reference (8).

**Verified:** 40 unit tests + 4 CLI tests pass in GCC Release, GCC Debug +
ASan/UBSan and Clang Debug + ASan/UBSan.

## 2026-12-21: Qwen2 forward pass, KV cache, greedy decoding

**What:** `llm::Qwen2Model` loads a Qwen2 GGUF (config from `qwen2.*`
metadata, weights by llama.cpp's tensor names, F16/BF16 converted to float32
on load) and runs the transformer: RMSNorm, Q/K/V projections with biases,
RoPE, grouped-query causal attention, output projection, SwiGLU feed-forward,
final norm, and logits through the tied token embedding when there's no
`output.weight` (as in Qwen2.5-0.5B). `KVCache` stores each layer's keys and
values per position, so decoding a new token attends to the cache instead of
recomputing the prefix. `generate_greedy()` and the new `llm generate` CLI.

**Testing without the real weights (yet):** `tests/ref/gen_qwen2.py` builds a
tiny random Qwen2 with the real architecture (2 layers, d = 64, 4 query heads
sharing 2 KV heads, Q/K/V biases, tied embeddings, F16 feed-forward weights)
in a real GGUF file that also carries the tokenizer, and runs an independent
NumPy forward pass written from the Hugging Face Qwen2 code (float64,
`np.repeat` for GQA, an explicit causal mask, greedy decoding by full
recompute, no cache).

**Making the test able to fail:** the first random model just echoed its last
input token 12 times (tied embeddings dominate when layer weights are
small), which would hide cache and attention bugs. With layer weights scaled
up, the 12-token continuation varies. Greedy decoding is fragile when the top
two logits are close, so I measured the smallest top-2 gap over the 12
steps: 0.085, against float32 differences around 1e-5, so a mismatch means a
real bug, not rounding.

**Results:** logits at all 8 prompt positions match NumPy within 1.27e-05
(logits up to 13.5); prefilling 5 tokens and decoding the rest one at a time
through the cache gives the same logits as one full pass; the 12 greedy
tokens match exactly.

**Planted bugs, all caught:**

| bug | caught by |
|---|---|
| RoPE positions forget the cache offset (`pos = t`, not `start + t`) | KV-cache test, greedy test |
| wrong GQA head mapping (`h % n_kv` instead of `h / group`) | all three model tests |
| no causal mask | all three model tests |

The RoPE offset bug passes a single full-prompt pass (the offset is 0 there)
and only shows up once the cache is used, which is why the incremental test
exists. My first GQA attempt didn't compile (`-Werror` on an unused
variable), so the test run used the *previous* binary; I re-ran it with a
build that succeeded before trusting the result.

**Verified:** 46 unit tests + 5 CLI tests pass in GCC Release, GCC Debug +
ASan/UBSan and Clang Debug + ASan/UBSan. No speed numbers yet: the only
timings so far come from a tiny random model in debug builds, which say
nothing about real performance.

## 2026-12-22: correct on the real Qwen2.5-0.5B weights (Phase 2 done)

**Goal:** show the engine computes what Qwen2.5-0.5B-Instruct actually computes,
layer by layer, not just that its output looks plausible.

**First surprise: the official GGUF is a different model.** The engine produced
"The capital of France is Paris. It is the largest city in Europe and the second"
on Qwen's own `qwen2.5-0.5b-instruct-fp16.gguf`, but my reference on the
Hugging Face checkpoint said "third", and layer 0 was already 6% off. Comparing
the weights directly (llama.cpp's `gguf` reader against `model.safetensors`):
embeddings match to 3e-8, biases exactly, but norm and projection weights differ
by 20-70%, and the GGUF has an untied `output.weight` (630M params) where the
HF checkpoint ties it to the embeddings (494M). The repos' commit histories
show neither file was re-uploaded, so the GGUF was simply built from another
checkpoint. Lesson: say which weights a number is about. Both files' sha256
hashes match the ones Hugging Face lists, and they're in the results file.

**So there are two checks.** Each one reads its weights without the engine's code:

1. *HF checkpoint:* `tools/hf_to_gguf.py` (new, NumPy + stdlib) converts
   `model.safetensors` to GGUF, keeping the BF16 bits; norms and biases go to F32.
   Its tokenizer metadata (151,936 tokens, 151,387 merges, token types, BOS/EOS)
   is identical to the official GGUF's, once `<|...|>` tokens count as control
   tokens like llama.cpp's converter does (Qwen's tokenizer.json doesn't mark its
   fill-in-the-middle tokens special). The reference reads the safetensors file.
2. *Official GGUF:* the reference reads the same file with llama.cpp's `gguf`
   package (0.19.0), not with the engine's parser.

`llm dump` writes the engine's activations (embeddings, the residual stream
after each of the 24 blocks, the final norm), the logits and a greedy
continuation. `tests/ref/check_qwen2.py` runs a float64 transcription of
Hugging Face's `modeling_qwen2.py` with no KV cache and compares each one.

**Results** (`results/qwen2.5-0.5b-reference-check.json`), HF checkpoint, five prompts:

| prompt | tokens | worst layer rel. error | top-1 | greedy |
|---|---|---|---|---|
| "The capital of France is" | 5 | 1.9e-5 | 5/5 | 16/16 |
| chat template + a coding question | 31 | 6.1e-6 | 31/31 | 24/24 |
| 75-token paragraph | 75 | 3.1e-6 | 75/75 | 24/24 |
| "人工智能是" | 2 | 2.9e-5 | 2/2 | 24/24 |
| code | 12 | 1.5e-5 | 12/12 | 24/24 |

Official GGUF: worst 7.5e-6, 5/5 top-1, 16/16 greedy. Relative error is
‖engine − reference‖ / ‖reference‖ over all tokens. The tolerance is 1e-4.

The error isn't flat. Layers 3-20 sit near 2e-7, then it jumps to ~2e-5 at
layer 21. Layer 2 onward carries a residual stream with a few huge entries
(max |x| ≈ 1,570 against ~6 at layer 0, the "massive activation" effect seen
in many LLMs). That inflates ‖reference‖ and makes the relative error look
small. When the late layers cancel those entries, the max drops back to ~50 and
the same absolute float32 error shows up as a bigger relative one. Max
absolute differences stay between 1e-4 and 3e-3 throughout.

**Planted bugs:**

| bug | result |
|---|---|
| RoPE theta 1e4 instead of 1e6 | caught: layer 0 at 2.9e-2, greedy 2/16 |
| RMSNorm epsilon 1e-5 instead of 1e-6 | caught: layer 0 at 2.8e-2, *greedy still 16/16* |

The epsilon bug is why the check is per layer: comparing generated text alone
would have passed it.

**Tokenizer vs Hugging Face `tokenizers` 0.22.1** on the real vocabulary:
29/29 hand-picked cases (chat markup, FIM tokens, CJK, Korean, Greek/Cyrillic/
Arabic, emoji with ZWJ and skin tones, ſ/ß/ﬁ, zero-width and no-break spaces,
300 repeated letters, CRLF, an empty string), then every unique non-empty line
of this repo's sources and the ember-gs docs: 2,642/2,642 lines, 47,292
tokens, identical, and every one round-trips.

**Also:** `forward()` takes an optional activation hook (no cost when unset;
a unit test checks the hook sees every layer, doesn't change the logits, and
reports the normalized tensor for "norm"). CI now builds the CLI, dumps the
tiny model and runs `check_qwen2.py --gguf` on it, so the checker itself is
tested on every push. The real model also runs clean under ASan + UBSan.

**Verified:** 47 unit tests + 6 CLI tests pass in GCC Release, GCC Debug +
ASan/UBSan and Clang Debug + ASan/UBSan.

**For scale, not a benchmark:** the naive float32 path runs 5-token
prefill at about 2 tok/s and decodes at 1.4-2.2 tok/s on this 4-core cloud
VM, with all weights expanded to float32. Phase 3 (SIMD, quantization,
threads) starts from here, and every speed-up must keep `check_qwen2.py` passing.

## 2026-12-22 (second entry): AVX2 matmul, 3.4x faster decoding, 16x faster prefill

**Goal:** first step of Phase 3. Make the matmul fast without giving up any of
the correctness checks from this morning.

**What I built** (`src/llm/matmul.cpp`): every output is a dot product of a
contiguous W row and a contiguous token vector, so the kernel is about reuse
and latency, not data layout.
- *Register blocking:* each W row is loaded once per block of 4 tokens and fed
  to 4 FMA accumulators, so 4 FMAs per W load instead of 1.
- *Cache blocking:* W is walked in tiles of about 256 KiB of rows, which stay
  in L2 while every token block passes over them.
- *Decoding (1 token):* a matrix-vector product with 4 independent
  accumulators per row, so FMAs don't wait on each other.
- *Selection:* the AVX2 + FMA code is compiled with `target("avx2,fma")` and
  chosen at run time with `__builtin_cpu_supports`, so the same binary still
  runs on CPUs without AVX2. `LLM_MATMUL=reference` forces the old loop for
  comparisons.

**Tests:**
- Every kernel is checked against the NumPy fixtures.
- The SIMD kernel is checked against the reference loop on edge-case shapes:
  widths that aren't a multiple of 8 or 32, token counts that aren't a
  multiple of 4, one row, and a width of 70,000, where a cache tile holds a
  single row. The bound is float32 rounding relative to Σ|wᵢxᵢ|.
- Planted bug: dropping the 4-token kernel's scalar tail loop fails 436 checks.
- `llm_bench 1` runs as a ctest in non-sanitizer builds, comparing kernels on
  the real model's shapes.

**Kernel speed** (`build/llm_bench 5`, single thread, Xeon @ 2.3 GHz,
`results/matmul-avx2.json`):

| shape (in × out) | 1 token | 64 tokens |
|---|---|---|
| 896 × 896 (attention q/o) | 4.3x, 13 GFLOP/s | 14.7x, 53 GFLOP/s |
| 896 × 128 (attention k/v) | 11.7x, 49 GFLOP/s | 14.5x, 59 GFLOP/s |
| 896 × 4864 (ffn gate/up) | 4.2x, 14 GFLOP/s | 14.2x, 44 GFLOP/s |
| 4864 × 896 (ffn down) | 6.2x, 11 GFLOP/s | 7.9x, 24 GFLOP/s |
| 896 × 151936 (logits) | 3.2x, 4 GFLOP/s | (not needed) |

**End to end, Qwen2.5-0.5B** (`llm generate`, `LLM_MATMUL=reference` vs default):
- Decode: 1.4 → 4.8 tok/s.
- 5-token prefill: 1.5 → 16.3 tok/s.
- 75-token prefill: 2.3 → 38.3 tok/s.

**Why decoding gains less:** one token needs every weight once, and the
weights are float32 in memory, about 2 GB per token. The logits matmul alone
reads 545 MB in 67 ms, about 8 GB/s. That's the memory bus, not arithmetic, so
more FLOPs won't help. Q8_0 / Q4_0 weights (fewer bytes per token) and threads
(more bandwidth from more cores) are the next two items, and that's the order
of the roadmap.

**Weak spot:** for ffn down (in = 4864) the 64-token kernel reaches only 24
GFLOP/s. A block of 4 token vectors is 78 KB, more than the 48 KB L1, so the
x loads miss. Tiling along `in` as well would fix that. I'm leaving it until
the quantized kernels, which change the inner loop anyway.

**Correctness held, and improved:** `check_qwen2.py` on the same five prompts
passes with the AVX2 kernel, with every top-1 and greedy token identical. The
worst layer error *dropped* from 2.9e-5 to 7.3e-6, because 8-lane partial sums
round less than one long sequential float32 sum. That's the expected direction
for blocked summation and a good sign the kernel isn't hiding anything.

**Verified:** 49 unit tests + 7 CLI/bench tests (GCC Release), 49 + 6 under
GCC and Clang with ASan/UBSan.

## 2026-12-23: NEON matmul for AArch64, tested on a real ARM runner

**Goal:** the same fast path on ARM (Apple Silicon, Graviton, phones), so the
engine isn't an x86-only result.

**What I built:**
- `src/llm/matmul.cpp` has a NEON kernel next to the AVX2 one. The
  matrix-vector path for one token uses 4 accumulators of 4 lanes, 16 floats per
  step. The 4-token kernel does two 4-wide steps per iteration, so 8 independent
  FMAs are in flight, which is enough to cover FMA latency on common cores.
- The cache blocking (L2-sized tiles of W rows, 4 tokens per W load) moved into
  one template, `matmul_blocked<Dot1, Dot4>`. Both architectures now share it,
  so only the two dot products differ.
- NEON is part of base AArch64, so there is no run-time check: on ARM, `matmul()`
  always uses it.

**Testing without an ARM machine, then on one:**
- Locally I cross-compiled with `aarch64-linux-gnu-g++` 13 and ran the whole
  suite under `qemu-aarch64` (CMake's `CMAKE_CROSSCOMPILING_EMULATOR`, so
  `ctest` just works). All 49 unit tests and 7 CLI/bench tests pass. The
  kernel tests now run every kernel the CPU supports.
- CI now has two jobs on GitHub's `ubuntu-24.04-arm` runners: GCC Release, and
  Clang Debug with ASan/UBSan. The release job runs `llm_bench 5` and posts the
  table in the job summary.
- I also ran the real Qwen2.5-0.5B through the ARM build under qemu:
  `check_qwen2.py` passes with a worst layer error of 7.3e-6, 5/5 top-1 and
  8/8 greedy tokens identical, the same as AVX2.

**A planted bug that didn't fail, and why:** my first planted bug skipped the
NEON 4-token kernel's 4-wide remainder loop. No test failed, and that was
correct: the scalar tail loop after it still covers those elements, so the
result didn't change. Dropping the scalar tail instead fails 436 checks. A
planted bug only proves something if the code is actually wrong.

**Kernel speed on the ARM runner** (single thread, `results/matmul-neon.json`):

| shape (in × out) | 1 token | 64 tokens |
|---|---|---|
| 896 × 896 (attention q/o) | 7.1x, 24 GFLOP/s | 10.0x, 33 GFLOP/s |
| 896 × 128 (attention k/v) | 7.2x, 24 GFLOP/s | 10.0x, 33 GFLOP/s |
| 896 × 4864 (ffn gate/up) | 6.0x, 19 GFLOP/s | 9.6x, 32 GFLOP/s |
| 4864 × 896 (ffn down) | 6.0x, 17 GFLOP/s | 9.8x, 31 GFLOP/s |
| 896 × 151936 (logits) | 4.1x, 13 GFLOP/s | (not needed) |

**Comparing the two machines** (different hardware, so this is about shape, not
which is faster):
- *Prefill:* NEON's 64-token kernel is flat at about 31-33 GFLOP/s across all
  shapes. On x86, AVX2 dropped to 24 GFLOP/s on ffn down, where 4 token vectors
  overflow L1. This core keeps up, consistent with a larger L1 data cache.
- *Decoding:* single-token matmuls do relatively better on the ARM runner. The
  logits matmul (545 MB of weights) takes 21 ms against 67 ms on the x86 VM,
  about 26 GB/s vs 8 GB/s. Decoding is memory-bound, so the runner's memory
  bandwidth shows directly.
- I'm not timing end-to-end generation on the runner: that would mean
  downloading the 1 GB model in CI, and the kernel table already covers what
  changed.

**Next:** Q8_0 / Q4_0 quantization, which cuts the bytes per token, the actual
limit on decoding on both machines.

## 2026-12-24: Q8_0 and Q4_0 quantization, 2.5-2.9x faster decoding

**Goal:** decoding is memory-bound on float32 weights (about 2 GB read per
token), so store fewer bytes per weight. Measure what that costs in accuracy
as carefully as what it gains in speed.

**What I built** (`src/llm/quant.{h,cpp}`):
- **Formats:** ggml's Q8_0 and Q4_0, byte for byte. Both use blocks of 32
  values with one FP16 scale. Q8_0 is 34 bytes per block (8.5 bits per
  weight); Q4_0 is 18 bytes (4.5 bits), with values 0-15 in the low nibbles
  and 16-31 in the high nibbles.
- **Exactness:** `quantize_row_*` reproduces ggml's reference rounding,
  checked bit for bit against llama.cpp's own Python implementation (the
  `gguf` package, `tests/ref/gen_quant.py`). The fixture covers an all-zero
  block, a block with tied ± maxima, subnormal FP16 scales, large values and
  exact halves. It matched on the first build.
- **Kernels:** `matmul_q` quantizes each token vector to Q8_0 once, then does
  every block's dot product in integers and scales it by `d_w * d_x`, like
  llama.cpp.
  - *AVX2:* `maddubs` after moving x's sign onto y, so the int16 pair sums can't
    saturate. Q4_0 is unpacked with one shift and mask into 32 int8 values.
  - *NEON:* base NEON only, using `vmull_s8` / `vmlal_s8` to int16, then
    `vpadalq_s16`. It doesn't need the dot-product extension.
  - *Scalar:* a reference loop.
  - All three are tested against the block formula evaluated in float64.
- **Loading:** a weight matrix is either float32 or quantized, either from the
  file (Q8_0 / Q4_0 tensors are used as they are) or quantized while loading
  with `--quant q8_0|q4_0`. The embedding is quantized too: with tied
  embeddings it's also the output matrix, the single largest one at 136M
  values, and token lookup just dequantizes one row. Norms and biases stay
  float32.

**A slow first version:** the first quantized kernel was *slower* than float32
AVX2 for prompts (14 vs 40 GFLOP/s on 896×896). Every block's two FP16 scales
went through my portable, branchy `fp16_to_fp32`, once per block per token
per row. Two changes fixed it:
- Convert the activation scales to float once per token, not once per row.
- Convert the weight scales in hardware: `_cvtsh_ss` (F16C, present on every
  AVX2 CPU and now required for the AVX2 kernel) and `__fp16` on AArch64.

Single-token matmuls on the big shapes became 2.5-4.5x faster, and the
64-token kernel now beats float32 too.

**Kernel speed** (`build/llm_bench 5`, one thread, `results/quantization.json`):

| shape, 1 token | float32 AVX2 | Q8_0 | Q4_0 |
|---|---|---|---|
| 896 × 4864 (ffn gate/up) | 1.88 ms | 0.50 ms | 0.41 ms |
| 4864 × 896 (ffn down) | 1.72 ms | 0.39 ms | 0.39 ms |
| 896 × 151936 (logits) | 55.7 ms | 23.2 ms | 14.9 ms |

The small attention matmuls (896 × 128) are faster in float32: they fit in
cache, so they're compute-bound and the integer path's extra work shows. For
64 tokens on ffn gate/up: float32 37 GFLOP/s, Q8_0 44, Q4_0 42.

**End to end, Qwen2.5-0.5B** (`llm generate … 32 [--quant]`, median of 3 runs):

| weights | in memory | decode | 75-token prefill |
|---|---|---|---|
| float32 | 1,885 MiB | 5.0 tok/s | 31.8 tok/s |
| Q8_0 | 501 MiB | 12.3 tok/s | 42.2 tok/s |
| Q4_0 | 265 MiB | 14.7 tok/s | 40.7 tok/s |

This VM is shared and noisy: the three Q4_0 decode runs were 16.9, 14.7 and
11.0 tok/s. Q4_0 reads half the bytes of Q8_0 but isn't twice as fast, because
the nibble unpacking costs compute and the attention, norms and the KV cache
don't shrink.

**Accuracy**, on 566 tokens of real text (`results/quality_text.txt`, the
start of ember-gs's FLEET.md; `tests/ref/quant_quality.py`):

| weights | perplexity | KL vs float32 | same top-1 as float32 |
|---|---|---|---|
| float32 | 37.20 | — | — |
| Q8_0 | 37.30 (+0.3%) | 0.0027 | 96.5% |
| Q4_0 | 44.40 (+19%) | 0.207 | 75.4% |

- **Q8_0** is nearly free.
- **Q4_0** isn't. Its single scale per 32 values, with no offset, is the
  crudest 4-bit format. That's why llama.cpp moved to K-quants (Q4_K) with
  per-sub-block scales and offsets, and it's a natural next step here.
- **Against the float64 reference:** Q8_0 is off by 1.2% after layer 0 and
  5.5% at the logits; Q4_0 by 11% and 48%. These are no longer floating-point
  rounding errors; they're the model changing. That's why the right metric for
  quantization is perplexity and KL on real text, not per-layer error.

**Testing on the tiny model:**
- `tiny_qwen2_q8_0.gguf` is generated with llama.cpp's quantizer. Loading it
  must give *bit-identical* logits to quantizing the float file while loading,
  and it does.
- My first error bounds for that model failed: Q8_0 was 3.8% and Q4_0 43% off.
  Rather than loosen them blindly, I quantized only the weights in float64
  NumPy: 3.1% and 43%. The extra 0.7 points for Q8_0 come from also
  quantizing activations. The tiny model was scaled up on purpose so that
  small changes show, so the bounds now come from that measurement.

**Verified:** 57 unit tests plus 7 CLI/bench tests (GCC Release), and 57 plus
6 under GCC and Clang with ASan/UBSan. The ARM runner in CI tests the NEON
quantized kernel natively.

## 2026-12-25: multithreading, 34.8 tok/s with Q4_0 on 4 cores

**Goal:** use every core, without making results depend on the thread count.

**What I built** (`src/llm/threads.{h,cpp}`):
- **Pool:** a small fixed thread pool behind one call, `parallel_for(n, fn, min_chunk)`. It splits `[0, n)` into one contiguous chunk per thread, and the calling thread runs the first chunk.
- **No nesting:** a call from inside a chunk runs inline.
- **Errors:** an exception in any chunk is rethrown in the caller after every chunk has finished.
- **Size:** `--threads N`, else `LLM_THREADS`, else every hardware thread.

What runs in parallel:
- **Every matmul** (float and quantized), split by output rows with at least 16 rows per chunk. Each row is still computed by one thread, in the same order.
- **Attention,** split over (token, query head) pairs, each chunk with its own scores buffer.
- **Activation quantization** for quantized matmuls, split by token (see below).

**Determinism is a test, not a hope.** Because work is split by index, never
dynamically, every output is computed exactly as with one thread:
- Matmuls (every kernel, float, Q8_0 and Q4_0, 1 and 9 tokens) and the tiny
  model's logits (a prompt plus a cached decoding step) must be bit-identical
  at 1, 2, 3 and 4 threads.
- On the real model, `llm dump` at 1 and 4 threads gives byte-identical files,
  for float32 and Q8_0.
- `check_qwen2.py` passes at 4 threads with every top-1 and greedy token
  identical.

**What broke:**
- **Chunk count:** my first version rounded the number of chunks *up*
  (40 rows, at least 16 each, came out as 3 chunks of 13), breaking the
  minimum-chunk promise in the header. The test for it failed on the first
  run, and rounding down fixed it.
- **Re-entering the pool:** the calling thread runs chunk 0 itself, so a
  `parallel_for` inside chunk 0 would re-enter the pool. It now marks itself as
  a worker while it runs its chunk, so nested calls run inline. A test checks
  nesting.

**ThreadSanitizer:**
- A new `LLM_TSAN` build option, and a `gcc-tsan` CI job that runs the whole
  suite with `LLM_THREADS=4`.
- It's clean.
- To show it would catch a race, I moved attention's scores buffer out of the
  per-chunk lambda so threads shared it. TSan reported the data race on that
  exact line (`model.cpp:215`).

**Scaling** (Qwen2.5-0.5B, 4 physical cores, `llm generate … --threads N`,
median of 3 runs, `results/threads.json`):

| weights | decode 1 / 2 / 4 threads | 75-token prefill 1 / 2 / 4 threads |
|---|---|---|
| float32 | 6.0 / 11.0 / 18.2 tok/s (3.0x) | 44 / 78 / 159 tok/s (3.6x) |
| Q8_0 | 12.6 / 21.6 / 31.0 (2.5x) | 56 / 106 / 177 (3.1x) |
| Q4_0 | 11.9 / 23.0 / 34.8 (2.9x) | 53 / 100 / 182 (3.4x) |

- **Prefill scales almost linearly.** It's compute-bound, and every matmul has
  plenty of rows.
- **Decoding scales less**, and Q8_0 least. It's bound by memory bandwidth,
  which 4 cores share. Q8_0 reads twice the bytes of Q4_0 per token, so it
  saturates the bus first.
- **Amdahl, measured:** the first threaded Q8_0 prefill reached only 142 tok/s
  at 4 threads, below float32. The activations were still quantized on one
  thread before each matmul. Quantizing them in parallel by token took it to
  177 tok/s (Q4_0: 142 → 182).

**Where decoding speed stands** on this VM (the VM changes between days, so
compare within a row of the log): one thread, float32, plain loops was about
1.4 tok/s on Dec 22. Today with AVX2, Q4_0 and 4 threads it's 34.8 tok/s, with
logits that still match the float32 reference at Q8_0 within the quantization
error measured on Dec 24.

**Verified:**
- 63 unit tests plus 7 CLI/bench tests in GCC Release
- 63 plus 6 under ASan/UBSan (GCC and Clang) with `LLM_THREADS=4`
- the full suite under ThreadSanitizer with `LLM_THREADS=4`

**Next:** the same-machine benchmark against llama.cpp.
