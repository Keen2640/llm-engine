cmake_minimum_required(VERSION 3.20)
project(llm_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LLM_WERROR "Treat warnings as errors" ON)
option(LLM_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(LLM_TSAN "Build with ThreadSanitizer (data races in the thread pool and parallel kernels)" OFF)
option(LLM_BUILD_TESTS "Build the unit tests" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Warnings and sanitizers apply to everything this project builds.
add_library(llm_options INTERFACE)
target_compile_options(llm_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
if(LLM_WERROR)
  target_compile_options(llm_options INTERFACE -Werror)
endif()
if(LLM_TSAN)
  target_compile_options(llm_options INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(llm_options INTERFACE -fsanitize=thread)
endif()
if(LLM_SANITIZE)
  target_compile_options(llm_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(llm_options INTERFACE -fsanitize=address,undefined)
endif()

configure_file(src/llm/version.h.in ${CMAKE_CURRENT_BINARY_DIR}/generated/llm/version.h @ONLY)

add_library(llm
  src/llm/common.cpp
  src/llm/gguf.cpp
  src/llm/tensor.cpp
  src/llm/ops.cpp
  src/llm/matmul.cpp
  src/llm/quant.cpp
  src/llm/threads.cpp
  src/llm/tokenizer.cpp
  src/llm/model.cpp
)
target_include_directories(llm PUBLIC src ${CMAKE_CURRENT_BINARY_DIR}/generated)
find_package(Threads REQUIRED)
target_link_libraries(llm PUBLIC llm_options Threads::Threads)

add_executable(llm_cli tools/llm_main.cpp)
set_target_properties(llm_cli PROPERTIES OUTPUT_NAME llm)
target_link_libraries(llm_cli PRIVATE llm)

add_executable(llm_bench tools/bench_matmul.cpp)
target_link_libraries(llm_bench PRIVATE llm)

if(LLM_BUILD_TESTS)
  enable_testing()
  add_executable(llm_tests
    tests/test_main.cpp
    tests/test_common.cpp
    tests/test_gguf.cpp
    tests/test_tensor.cpp
    tests/test_ops.cpp
    tests/test_quant.cpp
    tests/test_threads.cpp
    tests/test_tokenizer.cpp
    tests/test_model.cpp
  )
  target_link_libraries(llm_tests PRIVATE llm)
  target_compile_definitions(llm_tests PRIVATE LLM_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  add_test(NAME unit COMMAND llm_tests)
  add_test(NAME cli_version COMMAND llm_cli --version)
  set_tests_properties(cli_version PROPERTIES PASS_REGULAR_EXPRESSION "llm-engine ${PROJECT_VERSION}")
  add_test(NAME cli_inspect_missing_file COMMAND llm_cli inspect /nonexistent/model.gguf)
  set_tests_properties(cli_inspect_missing_file PROPERTIES WILL_FAIL TRUE)
  add_test(NAME cli_tokenize COMMAND llm_cli tokenize ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tokenizer.gguf "Hello world")
  set_tests_properties(cli_tokenize PROPERTIES PASS_REGULAR_EXPRESSION "8 tokens")
  add_test(NAME cli_generate COMMAND llm_cli generate ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny_qwen2.gguf "Hello" 4)
  set_tests_properties(cli_generate PROPERTIES PASS_REGULAR_EXPRESSION "decode: +3 tokens")  # count from the Python reference (tokenizer_cases.txt)
  add_test(NAME cli_dump COMMAND llm_cli dump ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny_qwen2.gguf "Hello" ${CMAKE_CURRENT_BINARY_DIR}/dump.bin 4)
  set_tests_properties(cli_dump PROPERTIES PASS_REGULAR_EXPRESSION "4 prompt tokens, 2 layers")
  if(NOT LLM_SANITIZE)  # every kernel vs the reference on the real model's shapes (exits 1 on a mismatch)
    add_test(NAME bench_matmul_agrees COMMAND llm_bench 1)
  endif()
endif()
