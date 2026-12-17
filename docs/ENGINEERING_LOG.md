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
