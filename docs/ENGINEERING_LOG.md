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
