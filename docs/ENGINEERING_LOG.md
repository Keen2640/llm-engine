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
