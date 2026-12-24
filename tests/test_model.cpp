// Qwen2 forward pass vs the NumPy reference (tests/ref/gen_qwen2.py) on a tiny random model
// with the real architecture: GQA, Q/K/V biases, RoPE, SwiGLU, tied embeddings, F16 weights.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "fixtures.h"
#include "gguf_writer.h"
#include "llm/gguf.h"
#include "llm/model.h"
#include "llm/ops.h"
#include "llm/tokenizer.h"
#include "test.h"

namespace {

const llm::GGUFFile& file() {
  static const llm::GGUFFile f = llm::GGUFFile::open(std::string(LLM_FIXTURES_DIR) + "/tiny_qwen2.gguf");
  return f;
}
const llm::Qwen2Model& model() {
  static const llm::Qwen2Model m = llm::Qwen2Model::load(file());
  return m;
}
const std::map<std::string, fixtures::Array>& ref() {
  static const auto r = fixtures::load("tiny_qwen2_ref.bin");
  return r;
}
std::vector<int32_t> ids(const char* name) {
  std::vector<int32_t> out;
  for (float v : ref().at(name).data) out.push_back(static_cast<int32_t>(v));
  return out;
}
double max_abs_diff(const llm::Tensor& got, std::size_t first_col, const std::vector<float>& want, std::size_t vocab,
                    std::size_t want_col) {
  double worst = 0.0;
  for (std::size_t i = 0; i < vocab; ++i)
    worst = std::max(worst, std::fabs(double(got.view().at(i, first_col)) - want[want_col * vocab + i]));
  return worst;
}

}  // namespace

TEST(model_config_from_gguf) {
  const auto& c = model().config();
  EXPECT_EQ(c.n_layer, std::size_t{2});
  EXPECT_EQ(c.d_model, std::size_t{64});
  EXPECT_EQ(c.n_head, std::size_t{4});
  EXPECT_EQ(c.n_kv_head, std::size_t{2});
  EXPECT_EQ(c.head_dim, std::size_t{16});
  EXPECT_EQ(c.ffn, std::size_t{128});
  EXPECT_EQ(c.vocab, std::size_t{659});
  EXPECT_NEAR(c.rope_theta, 1e6, 0.5);
}

TEST(model_logits_match_reference_at_every_position) {
  const auto prompt = ids("prompt");
  llm::KVCache cache(model().config(), 64);
  const llm::Tensor logits = model().forward(prompt, cache);
  EXPECT_EQ(logits.shape(), (llm::Shape{659, prompt.size()}));
  EXPECT_EQ(cache.size(), prompt.size());
  EXPECT_TRUE(fixtures::worst_error(logits.values(), ref().at("logits").data, 1e-4, 1e-4) <= 1.0);
}

TEST(model_kv_cache_matches_full_recompute) {
  // Prefill 5 tokens, then feed the rest one at a time through the cache: every position's
  // logits must equal the single full-sequence pass (i.e. the cache and positions are right).
  const auto prompt = ids("prompt");
  const auto& want = ref().at("logits").data;
  llm::KVCache cache(model().config(), 64);
  const std::vector<int32_t> head(prompt.begin(), prompt.begin() + 5);
  const llm::Tensor first = model().forward(head, cache);
  double worst = 0.0;
  for (std::size_t t = 0; t < 5; ++t) worst = std::max(worst, max_abs_diff(first, t, want, 659, t));
  for (std::size_t t = 5; t < prompt.size(); ++t) {
    const llm::Tensor step = model().forward({prompt[t]}, cache);
    worst = std::max(worst, max_abs_diff(step, 0, want, 659, t));
  }
  EXPECT_EQ(cache.size(), prompt.size());
  EXPECT_TRUE(worst < 1e-3);
}

TEST(model_greedy_decoding_matches_reference) {
  llm::KVCache cache(model().config(), 64);
  const auto got = model().generate_greedy(ids("prompt"), 12, cache);
  EXPECT_TRUE(got == ids("greedy"));
  EXPECT_EQ(cache.size(), std::size_t{8 + 11});  // the last generated token isn't fed back
  cache.reset();
  EXPECT_TRUE(model().generate_greedy(ids("prompt"), 12, cache) == ids("greedy"));  // reset reuses the cache
}

TEST(model_activation_hook_sees_every_layer_without_changing_logits) {
  const auto prompt = ids("prompt");
  const auto& c = model().config();
  std::vector<std::string> names;
  std::vector<llm::Tensor> acts;
  llm::KVCache with_hook(c, 64), without(c, 64);
  const llm::Tensor a = model().forward(prompt, with_hook, [&](const std::string& name, const llm::Tensor& x) {
    names.push_back(name);
    acts.push_back(x);  // a copy: the engine reuses its buffers
  });
  const llm::Tensor b = model().forward(prompt, without);
  std::string joined;
  for (const auto& n : names) joined += n + " ";
  EXPECT_EQ(joined, std::string("embed layer.0 layer.1 norm "));
  for (const auto& t : acts) EXPECT_EQ(t.shape(), (llm::Shape{c.d_model, prompt.size()}));
  EXPECT_TRUE(a.values() == b.values());
  // "embed" is the tokens' embedding rows, "norm" is RMSNorm(last layer) with output_norm.weight
  const auto emb = llm::f32_view(file().tensor("token_embd.weight"));
  for (std::size_t i = 0; i < c.d_model; ++i)
    EXPECT_EQ(acts[0].view().at(i, 0), emb.data()[static_cast<std::size_t>(prompt[0]) * c.d_model + i]);
  llm::Tensor w(llm::Shape{c.d_model}), normed(llm::Shape{c.d_model, prompt.size()});
  const auto wv = llm::f32_view(file().tensor("output_norm.weight"));
  std::copy(wv.data(), wv.data() + c.d_model, w.values().data());
  llm::rms_norm(acts[2].view(), w.view(), c.rms_eps, normed.view());
  EXPECT_TRUE(normed.values() == acts[3].values());
}

TEST(model_rejects_bad_inputs) {
  llm::KVCache small(model().config(), 4);
  EXPECT_THROW(model().forward(ids("prompt"), small), llm::Error);  // 8 tokens > capacity 4
  llm::KVCache cache(model().config(), 8);
  EXPECT_THROW(model().forward({659}, cache), llm::Error);         // token id out of range
  EXPECT_THROW(model().forward({}, cache), llm::Error);
  EXPECT_EQ(cache.size(), std::size_t{0});

  testgguf::Writer w;  // a llama file is not a qwen2 file
  w.header(0, 1);
  w.kv_str("general.architecture", "llama");
  const auto f = llm::GGUFFile::parse(w.buf.data(), w.buf.size());
  EXPECT_THROW(llm::Qwen2Model::load(f), llm::Error);
}

TEST(model_and_tokenizer_from_one_file) {
  // The fixture carries its tokenizer too, the way real GGUF model files do.
  const auto tok = llm::Tokenizer::from_gguf(file());
  EXPECT_EQ(tok.vocab_size(), model().config().vocab);
  llm::KVCache cache(model().config(), 64);
  const auto out = model().generate_greedy(tok.encode("Hello world"), 5, cache);
  EXPECT_EQ(out.size(), std::size_t{5});
  EXPECT_TRUE(!tok.decode(out).empty());
}

// ---- quantized weights ---------------------------------------------------------------------------

namespace {
llm::Tensor logits_of(const llm::Qwen2Model& m, const std::vector<int32_t>& prompt) {
  llm::KVCache cache(m.config(), 64);
  return m.forward(prompt, cache);
}
double rel_error(const llm::Tensor& a, const std::vector<float>& want) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = double(a.values()[i]) - want[i];
    num += d * d;
    den += double(want[i]) * want[i];
  }
  return std::sqrt(num / den);
}
}  // namespace

TEST(model_q8_0_file_matches_quantizing_at_load_time_exactly) {
  // tiny_qwen2_q8_0.gguf holds blocks quantized by llama.cpp's Python code; quantizing the float
  // file while loading must give the same blocks, so the logits must be bit-identical.
  const llm::GGUFFile qf = llm::GGUFFile::open(std::string(LLM_FIXTURES_DIR) + "/tiny_qwen2_q8_0.gguf");
  EXPECT_TRUE(qf.tensor("blk.0.attn_q.weight").type == llm::TensorType::Q8_0);
  const llm::Qwen2Model from_file = llm::Qwen2Model::load(qf);
  llm::LoadOptions opt;
  opt.quantize = true;
  opt.quant = llm::QuantType::Q8_0;
  const llm::Qwen2Model at_load = llm::Qwen2Model::load(file(), opt);
  const auto prompt = ids("prompt");
  EXPECT_TRUE(logits_of(from_file, prompt).values() == logits_of(at_load, prompt).values());
  EXPECT_EQ(from_file.n_params(), model().n_params());
}

TEST(model_quantized_logits_stay_close_and_weights_shrink) {
  const auto prompt = ids("prompt");
  const auto& want = ref().at("logits").data;
  double err[2];
  std::size_t bytes[2];
  for (int k = 0; k < 2; ++k) {
    llm::LoadOptions opt;
    opt.quantize = true;
    opt.quant = k == 0 ? llm::QuantType::Q8_0 : llm::QuantType::Q4_0;
    const llm::Qwen2Model m = llm::Qwen2Model::load(file(), opt);
    err[k] = rel_error(logits_of(m, prompt), want);
    bytes[k] = m.weight_bytes();
  }
  // The tiny model was scaled up on purpose so small changes show (see gen_qwen2.py), so these
  // errors are large. Quantizing only its weights in float64 NumPy (gguf's quantizer) gives 3.1%
  // (Q8_0) and 43% (Q4_0); the engine measures 3.8% and 42.7%, the difference being that it also
  // quantizes activations to Q8_0, as llama.cpp does. The real model's numbers are in results/.
  EXPECT_TRUE(err[0] < 0.06);
  EXPECT_TRUE(err[1] < 0.6);
  EXPECT_TRUE(err[1] > 5 * err[0]);
  const std::size_t f32 = model().weight_bytes();
  EXPECT_TRUE(bytes[0] * 3 < f32);  // matrices at 8.5 bits instead of 32 (norms and biases stay float)
  EXPECT_TRUE(bytes[1] < bytes[0]);
}
