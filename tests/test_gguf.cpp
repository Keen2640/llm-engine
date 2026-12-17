#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_writer.h"
#include "llm/common.h"
#include "llm/gguf.h"
#include "test.h"

using llm::GGUFFile;
using llm::TensorType;
using testgguf::Writer;

namespace {

// A small but realistic file: every scalar metadata type, a string array (like a
// tokenizer vocab), and F32 / F16 / Q8_0 / Q4_K tensors with real payload bytes.
std::vector<uint8_t> sample_file(uint32_t alignment = 32) {
  Writer w;
  w.header(/*n_tensors=*/4, /*n_kv=*/9);
  w.kv_str("general.architecture", "qwen2");
  w.kv_u32("qwen2.block_count", 24);
  w.kv_i32("test.negative", -7);
  w.kv_u64("qwen2.context_length", 32768);
  w.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_f64("test.f64", 0.125);
  w.kv_bool("test.flag", true);
  w.kv_str_array("tokenizer.ggml.tokens", {"<|endoftext|>", "hello", " world"});
  w.kv_u32("general.alignment", alignment);
  // F32 [3, 2] = 24 bytes at 0; F16 [8] = 16 bytes; Q8_0 [64, 2] = 4 blocks * 34 = 136 bytes; Q4_K [256] = 144
  const uint64_t off_f16 = llm::align_up(24, alignment);
  const uint64_t off_q8 = llm::align_up(off_f16 + 16, alignment);
  const uint64_t off_q4k = llm::align_up(off_q8 + 136, alignment);
  w.tensor_info("token_embd.weight", {3, 2}, 0, 0);
  w.tensor_info("output_norm.weight", {8}, 1, off_f16);
  w.tensor_info("blk.0.attn_q.weight", {64, 2}, 8, off_q8);
  w.tensor_info("blk.0.ffn_down.weight", {256}, 12, off_q4k);
  w.pad_to(alignment);
  const float f32[6] = {1, 2, 3, 4, 5, 6};
  for (float v : f32) w.put(v);
  w.pad_to(alignment);
  w.bytes(16, 0x3c);
  w.pad_to(alignment);
  w.bytes(136, 0x11);
  w.pad_to(alignment);
  w.bytes(144, 0x22);
  return w.buf;
}

}  // namespace

TEST(gguf_reads_header_metadata_and_tensors) {
  const auto buf = sample_file();
  const GGUFFile f = GGUFFile::parse(buf.data(), buf.size());
  EXPECT_EQ(f.version(), 3u);
  EXPECT_EQ(f.alignment(), std::size_t{32});
  EXPECT_EQ(f.metadata().size(), std::size_t{9});
  EXPECT_EQ(f.get("general.architecture").as_string(), std::string("qwen2"));
  EXPECT_EQ(f.get("qwen2.block_count").as_uint(), uint64_t{24});
  EXPECT_EQ(f.get("test.negative").as_int(), int64_t{-7});
  EXPECT_EQ(f.get("qwen2.context_length").as_uint(), uint64_t{32768});
  EXPECT_NEAR(f.get("qwen2.attention.layer_norm_rms_epsilon").as_float(), 1e-6, 1e-12);
  EXPECT_NEAR(f.get("test.f64").as_float(), 0.125, 0.0);
  EXPECT_TRUE(f.get("test.flag").b);
  const auto& vocab = f.get("tokenizer.ggml.tokens");
  EXPECT_EQ(vocab.array.size(), std::size_t{3});
  EXPECT_EQ(vocab.array[2].as_string(), std::string(" world"));
  EXPECT_TRUE(f.find("missing.key") == nullptr);
  EXPECT_THROW(f.get("missing.key"), llm::Error);
  EXPECT_THROW(f.get("general.architecture").as_uint(), llm::Error);  // type mismatch
}

TEST(gguf_tensor_shapes_sizes_and_data) {
  const auto buf = sample_file();
  const GGUFFile f = GGUFFile::parse(buf.data(), buf.size());
  EXPECT_EQ(f.tensors().size(), std::size_t{4});
  EXPECT_EQ(f.data_offset() % 32, std::size_t{0});

  const auto& emb = f.tensor("token_embd.weight");
  EXPECT_EQ(emb.n_elements, std::size_t{6});
  EXPECT_EQ(emb.n_bytes, std::size_t{24});
  float got[6];
  std::memcpy(got, emb.data, sizeof(got));
  EXPECT_EQ(got[0], 1.0f);
  EXPECT_EQ(got[5], 6.0f);

  EXPECT_EQ(f.tensor("output_norm.weight").n_bytes, std::size_t{16});
  const auto& q8 = f.tensor("blk.0.attn_q.weight");
  EXPECT_EQ(q8.n_elements, std::size_t{128});
  EXPECT_EQ(q8.n_bytes, std::size_t{136});  // 4 blocks of 32 values, 34 bytes each
  EXPECT_EQ(q8.data[0], uint8_t{0x11});
  EXPECT_EQ(q8.data[135], uint8_t{0x11});
  const auto& q4k = f.tensor("blk.0.ffn_down.weight");
  EXPECT_EQ(q4k.n_bytes, std::size_t{144});  // one 256-value super-block
  EXPECT_EQ(q4k.data[143], uint8_t{0x22});
  EXPECT_TRUE(q4k.data + q4k.n_bytes == buf.data() + buf.size());
  EXPECT_THROW(f.tensor("nope"), llm::Error);
}

TEST(gguf_custom_alignment) {
  const auto buf = sample_file(64);
  const GGUFFile f = GGUFFile::parse(buf.data(), buf.size());
  EXPECT_EQ(f.alignment(), std::size_t{64});
  EXPECT_EQ(f.data_offset() % 64, std::size_t{0});
  EXPECT_EQ(f.tensor("output_norm.weight").offset % 64, uint64_t{0});
}

TEST(gguf_open_maps_a_real_file) {
  const auto buf = sample_file();
  const std::string path = testgguf::write_temp(buf, "open");
  const GGUFFile f = GGUFFile::open(path);
  EXPECT_EQ(f.file_size(), buf.size());
  EXPECT_EQ(f.tensor("blk.0.attn_q.weight").data[0], uint8_t{0x11});
  std::remove(path.c_str());
  EXPECT_THROW(GGUFFile::open("/nonexistent/model.gguf"), llm::Error);
}

TEST(gguf_every_truncation_is_rejected_cleanly) {
  // Cut the file at every possible length: each prefix must throw llm::Error,
  // never crash or read out of bounds (run under ASan in CI).
  const auto buf = sample_file();
  int rejected = 0;
  for (std::size_t n = 0; n < buf.size(); ++n) {
    std::vector<uint8_t> cut(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(n));
    try {
      GGUFFile::parse(cut.data(), cut.size());
    } catch (const llm::Error&) {
      ++rejected;
    }
  }
  EXPECT_EQ(rejected, static_cast<int>(buf.size()));
}

TEST(gguf_rejects_bad_magic_and_version) {
  Writer bad_magic;
  bad_magic.header(0, 0, 3, 0x12345678);
  EXPECT_THROW(GGUFFile::parse(bad_magic.buf.data(), bad_magic.buf.size()), llm::Error);
  Writer v1;
  v1.header(0, 0, 1);
  EXPECT_THROW(GGUFFile::parse(v1.buf.data(), v1.buf.size()), llm::Error);
  Writer ok;  // version 2, no tensors, no padding after the header: valid (e.g. a vocab-only file)
  ok.header(0, 0, 2);
  EXPECT_EQ(GGUFFile::parse(ok.buf.data(), ok.buf.size()).version(), 2u);
}

TEST(gguf_rejects_hostile_counts_and_lengths) {
  Writer huge_count;  // claims 2^60 metadata entries
  huge_count.header(0, uint64_t{1} << 60);
  EXPECT_THROW(GGUFFile::parse(huge_count.buf.data(), huge_count.buf.size()), llm::Error);

  Writer huge_string;  // key length larger than the file
  huge_string.header(0, 1);
  huge_string.put<uint64_t>(uint64_t{1} << 40);
  EXPECT_THROW(GGUFFile::parse(huge_string.buf.data(), huge_string.buf.size()), llm::Error);

  Writer huge_array;  // array of 2^40 strings in a tiny file
  huge_array.header(0, 1);
  huge_array.str("k");
  huge_array.put<uint32_t>(9);
  huge_array.put<uint32_t>(8);
  huge_array.put<uint64_t>(uint64_t{1} << 40);
  EXPECT_THROW(GGUFFile::parse(huge_array.buf.data(), huge_array.buf.size()), llm::Error);

  Writer bad_type;  // value type 99
  bad_type.header(0, 1);
  bad_type.str("k");
  bad_type.put<uint32_t>(99);
  EXPECT_THROW(GGUFFile::parse(bad_type.buf.data(), bad_type.buf.size()), llm::Error);
}

namespace {
std::vector<uint8_t> one_tensor(const std::vector<uint64_t>& shape, uint32_t type, uint64_t offset,
                                std::size_t payload) {
  Writer w;
  w.header(1, 0);
  w.tensor_info("t", shape, type, offset);
  w.pad_to(32);
  w.bytes(payload, 0);
  return w.buf;
}
}  // namespace

TEST(gguf_rejects_bad_tensor_infos) {
  auto parse = [](const std::vector<uint8_t>& b) { return GGUFFile::parse(b.data(), b.size()); };
  EXPECT_EQ(parse(one_tensor({4}, 0, 0, 16)).tensor("t").n_bytes, std::size_t{16});  // control: valid
  EXPECT_THROW(parse(one_tensor({4}, 0, 0, 15)), llm::Error);                      // data past end of file
  EXPECT_THROW(parse(one_tensor({4}, 0, 8, 64)), llm::Error);                      // misaligned offset
  EXPECT_THROW(parse(one_tensor({4}, 77, 0, 64)), llm::Error);                     // unknown tensor type
  EXPECT_THROW(parse(one_tensor({48}, 8, 0, 64)), llm::Error);                     // 48 not a multiple of Q8_0's 32
  EXPECT_THROW(parse(one_tensor({4, 0}, 0, 0, 64)), llm::Error);                   // zero-sized dimension
  EXPECT_THROW(parse(one_tensor({1, 1, 1, 1, 1}, 0, 0, 64)), llm::Error);          // 5 dims
  const uint64_t big = uint64_t{1} << 40;                                          // 2^80 elements overflows
  EXPECT_THROW(parse(one_tensor({big, big}, 0, 0, 64)), llm::Error);
}

TEST(gguf_rejects_duplicates_and_bad_alignment) {
  Writer dup_kv;
  dup_kv.header(0, 2);
  dup_kv.kv_u32("a", 1);
  dup_kv.kv_u32("a", 2);
  EXPECT_THROW(GGUFFile::parse(dup_kv.buf.data(), dup_kv.buf.size()), llm::Error);

  Writer dup_tensor;
  dup_tensor.header(2, 0);
  dup_tensor.tensor_info("t", {4}, 0, 0);
  dup_tensor.tensor_info("t", {4}, 0, 32);
  dup_tensor.pad_to(32);
  dup_tensor.bytes(64, 0);
  EXPECT_THROW(GGUFFile::parse(dup_tensor.buf.data(), dup_tensor.buf.size()), llm::Error);

  Writer bad_align;
  bad_align.header(0, 1);
  bad_align.kv_u32("general.alignment", 24);
  EXPECT_THROW(GGUFFile::parse(bad_align.buf.data(), bad_align.buf.size()), llm::Error);
}

TEST(gguf_value_display) {
  const auto buf = sample_file();
  const GGUFFile f = GGUFFile::parse(buf.data(), buf.size());
  EXPECT_EQ(f.get("tokenizer.ggml.tokens").to_string(2), std::string("str[3] [\"<|endoftext|>\", \"hello\", ...]"));
  EXPECT_EQ(f.get("test.flag").to_string(), std::string("true"));
}
