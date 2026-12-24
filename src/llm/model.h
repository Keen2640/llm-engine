// Qwen2 decoder-only transformer on the CPU, float32 (reference path).
//
// Per layer:  x += Wo · attention(RoPE(Wq·norm(x) + bq), RoPE(Wk·norm(x) + bk), Wv·norm(x) + bv)
//             x += Wdown · (silu(Wgate·norm(x)) * Wup·norm(x))
// with grouped-query attention (several query heads share one key/value head), a causal
// mask, and a KV cache so each new token attends to stored keys/values instead of
// recomputing the whole prefix. Output logits use the tied token embedding when the
// file has no separate output.weight (as in Qwen2.5-0.5B).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "llm/quant.h"
#include "llm/tensor.h"

namespace llm {

class GGUFFile;

struct Qwen2Config {
  std::size_t n_layer = 0, d_model = 0, n_head = 0, n_kv_head = 0, head_dim = 0, ffn = 0, vocab = 0, context = 0;
  double rope_theta = 1e6;
  float rms_eps = 1e-6f;
  static Qwen2Config from_gguf(const GGUFFile& f);
};

// Keys and values for every layer and position seen so far: [layer][position][kv_head * head_dim].
class KVCache {
 public:
  KVCache(const Qwen2Config& c, std::size_t max_tokens);
  std::size_t size() const { return n_; }
  std::size_t capacity() const { return max_; }
  void reset() { n_ = 0; }

 private:
  friend class Qwen2Model;
  float* k(std::size_t layer, std::size_t pos) { return k_.data() + (layer * max_ + pos) * width_; }
  float* v(std::size_t layer, std::size_t pos) { return v_.data() + (layer * max_ + pos) * width_; }
  std::size_t max_, width_, n_ = 0;
  std::vector<float> k_, v_;
};

// Called with intermediate activations during forward(), for layer-by-layer comparison against a
// reference: "embed" (token embeddings), "layer.N" (residual stream after block N) and "norm"
// (after the final RMSNorm), each of shape {d_model, n_tokens}.
using ActivationHook = std::function<void(const std::string& name, const Tensor& x)>;

// A weight matrix, either float32 or quantized blocks (exactly one is set).
struct Weight {
  Tensor f;
  QMatrix q;
  bool quantized() const { return !q.empty(); }
  std::size_t n_bytes() const { return quantized() ? q.n_bytes() : f.values().size() * sizeof(float); }
};

struct LoadOptions {
  // Quantize float weight matrices (F32/F16/BF16 in the file) to this type while loading. Matrices
  // the file already stores as Q8_0 / Q4_0 are always used as they are. Norms and biases stay float32.
  bool quantize = false;
  QuantType quant = QuantType::Q8_0;
};

class Qwen2Model {
 public:
  // Copies weights out of the mapped file into float32 (F16/BF16 are converted); the file may be closed after.
  static Qwen2Model load(const GGUFFile& f, const LoadOptions& opt = {});

  const Qwen2Config& config() const { return cfg_; }
  std::size_t n_params() const;
  std::size_t weight_bytes() const;  // bytes of weights held in memory

  // Run `tokens` at positions cache.size() .. cache.size()+n-1, append their keys/values to the
  // cache, and return logits for each of them: shape {vocab, n}.
  Tensor forward(const std::vector<int32_t>& tokens, KVCache& cache, const ActivationHook& hook = {}) const;

  // Greedy decoding: feed the prompt (one batched forward pass), then pick the argmax token n times.
  std::vector<int32_t> generate_greedy(const std::vector<int32_t>& prompt, std::size_t n, KVCache& cache) const;

 private:
  struct Layer {
    Tensor attn_norm, bq, bk, bv, ffn_norm;
    Weight wq, wk, wv, wo, w_gate, w_up, w_down;
  };
  Qwen2Config cfg_;
  Tensor out_norm_;
  Weight embed_, out_;  // `out_` is unset when the output projection is tied to `embed_`
  std::vector<Layer> layers_;
};

int32_t argmax(const float* v, std::size_t n);

}  // namespace llm
