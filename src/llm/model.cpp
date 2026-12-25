#include "llm/model.h"

#include <algorithm>
#include <cmath>

#include "llm/common.h"
#include "llm/gguf.h"
#include "llm/ops.h"
#include "llm/threads.h"

namespace llm {

namespace {

std::size_t meta(const GGUFFile& f, const std::string& key) { return static_cast<std::size_t>(f.get(key).as_uint()); }

// Load a weight as float32 with an expected ggml shape, converting half precision.
Tensor load_weight(const GGUFFile& f, const std::string& name, const Shape& want) {
  const TensorInfo& t = f.tensor(name);
  const Shape got = shape_of(t);
  LLM_CHECK(got == want, "tensor " + name + " has shape " + got.to_string() + ", expected " + want.to_string());
  Tensor out(want);
  float* dst = out.values().data();
  const std::size_t n = want.n_elements();
  if (t.type == TensorType::F32) {
    const auto v = f32_view(t);
    std::copy(v.data(), v.data() + n, dst);
  } else if (t.type == TensorType::F16) {
    fp16_to_fp32_row(half_view(t).data(), dst, n);
  } else if (t.type == TensorType::BF16) {
    bf16_to_fp32_row(half_view(t).data(), dst, n);
  } else {
    throw Error("tensor " + name + " is " + type_traits(t.type).name + "; quantized weights are not supported yet");
  }
  return out;
}

// A weight matrix: quantized blocks straight from the file, or float32 (quantized now if asked).
Weight load_matrix(const GGUFFile& f, const std::string& name, const Shape& want, const LoadOptions& opt) {
  const TensorInfo& t = f.tensor(name);
  Weight w;
  if (t.type == TensorType::Q8_0 || t.type == TensorType::Q4_0) {
    const Shape got = shape_of(t);
    LLM_CHECK(got == want, "tensor " + name + " has shape " + got.to_string() + ", expected " + want.to_string());
    w.q = QMatrix::from_blocks(t.type == TensorType::Q8_0 ? QuantType::Q8_0 : QuantType::Q4_0, want[0], want[1],
                               t.data, t.n_bytes);
    return w;
  }
  w.f = load_weight(f, name, want);
  if (opt.quantize) {
    w.q = QMatrix::quantize(w.f.view(), opt.quant);
    w.f = Tensor();  // keep only the quantized copy
  }
  return w;
}

}  // namespace

Qwen2Config Qwen2Config::from_gguf(const GGUFFile& f) {
  const std::string& arch = f.get("general.architecture").as_string();
  LLM_CHECK(arch == "qwen2", "model architecture is '" + arch + "', expected qwen2");
  Qwen2Config c;
  c.n_layer = meta(f, "qwen2.block_count");
  c.d_model = meta(f, "qwen2.embedding_length");
  c.n_head = meta(f, "qwen2.attention.head_count");
  c.n_kv_head = meta(f, "qwen2.attention.head_count_kv");
  c.ffn = meta(f, "qwen2.feed_forward_length");
  c.context = meta(f, "qwen2.context_length");
  if (const GGUFValue* v = f.find("qwen2.rope.freq_base")) c.rope_theta = v->as_float();
  if (const GGUFValue* v = f.find("qwen2.attention.layer_norm_rms_epsilon")) c.rms_eps = static_cast<float>(v->as_float());
  LLM_CHECK(c.n_layer > 0 && c.d_model > 0 && c.n_head > 0 && c.n_kv_head > 0 && c.ffn > 0, "zero-sized model dimension");
  LLM_CHECK(c.d_model % c.n_head == 0, "embedding_length must be a multiple of head_count");
  LLM_CHECK(c.n_head % c.n_kv_head == 0, "head_count must be a multiple of head_count_kv (grouped-query attention)");
  c.head_dim = c.d_model / c.n_head;
  LLM_CHECK(c.head_dim % 2 == 0, "head dimension must be even for RoPE");
  c.vocab = static_cast<std::size_t>(shape_of(f.tensor("token_embd.weight"))[1]);
  return c;
}

KVCache::KVCache(const Qwen2Config& c, std::size_t max_tokens)
    : max_(max_tokens), width_(c.n_kv_head * c.head_dim),
      k_(checked_mul(checked_mul(c.n_layer, max_tokens), c.n_kv_head * c.head_dim)),
      v_(k_.size()) {
  LLM_CHECK(max_tokens > 0, "KV cache needs room for at least one token");
}

Qwen2Model Qwen2Model::load(const GGUFFile& f, const LoadOptions& opt) {
  Qwen2Model m;
  m.cfg_ = Qwen2Config::from_gguf(f);
  const auto& c = m.cfg_;
  const std::size_t q_dim = c.n_head * c.head_dim, kv_dim = c.n_kv_head * c.head_dim;
  m.embed_ = load_matrix(f, "token_embd.weight", Shape{c.d_model, c.vocab}, opt);
  m.out_norm_ = load_weight(f, "output_norm.weight", Shape{c.d_model});
  if (f.find_tensor("output.weight")) m.out_ = load_matrix(f, "output.weight", Shape{c.d_model, c.vocab}, opt);
  for (std::size_t i = 0; i < c.n_layer; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    Layer L;
    L.attn_norm = load_weight(f, p + "attn_norm.weight", Shape{c.d_model});
    L.wq = load_matrix(f, p + "attn_q.weight", Shape{c.d_model, q_dim}, opt);
    L.bq = load_weight(f, p + "attn_q.bias", Shape{q_dim});
    L.wk = load_matrix(f, p + "attn_k.weight", Shape{c.d_model, kv_dim}, opt);
    L.bk = load_weight(f, p + "attn_k.bias", Shape{kv_dim});
    L.wv = load_matrix(f, p + "attn_v.weight", Shape{c.d_model, kv_dim}, opt);
    L.bv = load_weight(f, p + "attn_v.bias", Shape{kv_dim});
    L.wo = load_matrix(f, p + "attn_output.weight", Shape{q_dim, c.d_model}, opt);
    L.ffn_norm = load_weight(f, p + "ffn_norm.weight", Shape{c.d_model});
    L.w_gate = load_matrix(f, p + "ffn_gate.weight", Shape{c.d_model, c.ffn}, opt);
    L.w_up = load_matrix(f, p + "ffn_up.weight", Shape{c.d_model, c.ffn}, opt);
    L.w_down = load_matrix(f, p + "ffn_down.weight", Shape{c.ffn, c.d_model}, opt);
    m.layers_.push_back(std::move(L));
  }
  return m;
}

namespace {
std::size_t elems(const Weight& w) { return w.quantized() ? w.q.in() * w.q.out() : w.f.shape().n_elements(); }
bool has(const Weight& w) { return w.quantized() || !w.f.values().empty(); }
// y = W x, on whichever form the weight is stored in
void mm(const Weight& w, TensorView<const float> x, TensorView<float> y) {
  if (w.quantized()) matmul_q(w.q, x, y);
  else matmul(w.f.view(), x, y);
}
}  // namespace

std::size_t Qwen2Model::n_params() const {
  std::size_t n = elems(embed_) + out_norm_.shape().n_elements() + (has(out_) ? elems(out_) : 0);
  for (const auto& L : layers_) {
    for (const Tensor* t : {&L.attn_norm, &L.bq, &L.bk, &L.bv, &L.ffn_norm}) n += t->shape().n_elements();
    for (const Weight* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down}) n += elems(*w);
  }
  return n;
}

std::size_t Qwen2Model::weight_bytes() const {
  std::size_t n = embed_.n_bytes() + out_norm_.values().size() * sizeof(float) + (has(out_) ? out_.n_bytes() : 0);
  for (const auto& L : layers_) {
    for (const Tensor* t : {&L.attn_norm, &L.bq, &L.bk, &L.bv, &L.ffn_norm}) n += t->values().size() * sizeof(float);
    for (const Weight* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down}) n += w->n_bytes();
  }
  return n;
}

namespace {
void add_bias(Tensor& x, const Tensor& b) {  // x: {d, n}, b: {d}
  const std::size_t d = b.values().size();
  float* p = x.values().data();
  for (std::size_t t = 0; t < x.shape()[1]; ++t)
    for (std::size_t i = 0; i < d; ++i) p[t * d + i] += b.values()[i];
}
void add_into(Tensor& x, const Tensor& y) {
  for (std::size_t i = 0; i < x.values().size(); ++i) x.values()[i] += y.values()[i];
}
}  // namespace

Tensor Qwen2Model::forward(const std::vector<int32_t>& tokens, KVCache& cache, const ActivationHook& hook) const {
  const auto& c = cfg_;
  const std::size_t T = tokens.size(), start = cache.size();
  LLM_CHECK(T > 0, "forward() needs at least one token");
  LLM_CHECK(start + T <= cache.capacity(), "KV cache is full: " + std::to_string(start + T) + " tokens > capacity " +
                                               std::to_string(cache.capacity()));
  LLM_CHECK(cache.width_ == c.n_kv_head * c.head_dim, "KV cache was made for a different model");
  const std::size_t q_dim = c.n_head * c.head_dim, kv_dim = c.n_kv_head * c.head_dim;
  const std::size_t group = c.n_head / c.n_kv_head;
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));

  Tensor x(Shape{c.d_model, T});
  for (std::size_t t = 0; t < T; ++t) {
    LLM_CHECK(tokens[t] >= 0 && static_cast<std::size_t>(tokens[t]) < c.vocab, "token id out of range");
    const auto id = static_cast<std::size_t>(tokens[t]);
    if (embed_.quantized()) {
      embed_.q.dequantize_row(id, x.view().row(t));
    } else {
      const float* e = embed_.f.view().row(id);
      std::copy(e, e + c.d_model, x.view().row(t));
    }
  }
  if (hook) hook("embed", x);
  std::vector<int64_t> pos(T);
  for (std::size_t t = 0; t < T; ++t) pos[t] = static_cast<int64_t>(start + t);

  Tensor h(Shape{c.d_model, T}), q(Shape{q_dim, T}), k(Shape{kv_dim, T}), v(Shape{kv_dim, T});
  Tensor attn(Shape{q_dim, T}), proj(Shape{c.d_model, T});
  Tensor gate(Shape{c.ffn, T}), up(Shape{c.ffn, T});

  for (std::size_t l = 0; l < c.n_layer; ++l) {
    const Layer& L = layers_[l];
    // --- attention ---
    rms_norm(x.view(), L.attn_norm.view(), c.rms_eps, h.view());
    mm(L.wq, h.view(), q.view());
    mm(L.wk, h.view(), k.view());
    mm(L.wv, h.view(), v.view());
    add_bias(q, L.bq);
    add_bias(k, L.bk);
    add_bias(v, L.bv);
    rope_neox(q.view().reshape(Shape{c.head_dim, c.n_head, T}), pos, c.rope_theta);
    rope_neox(k.view().reshape(Shape{c.head_dim, c.n_kv_head, T}), pos, c.rope_theta);
    for (std::size_t t = 0; t < T; ++t) {
      std::copy(k.view().row(t), k.view().row(t) + kv_dim, cache.k(l, start + t));
      std::copy(v.view().row(t), v.view().row(t) + kv_dim, cache.v(l, start + t));
    }
    // every (token, query head) pair is independent: split them across threads, each chunk with
    // its own scores buffer (the per-pair arithmetic is unchanged, so results don't depend on threads)
    parallel_for(T * c.n_head, [&](std::size_t p0, std::size_t p1) {
      std::vector<float> scores(start + T);
      for (std::size_t p = p0; p < p1; ++p) {
        const std::size_t t = p / c.n_head, hq = p % c.n_head;
        const std::size_t n_ctx = start + t + 1;  // causal: token t sees positions 0..start+t
        const float* qh = q.view().row(t) + hq * c.head_dim;
        const std::size_t kvh = hq / group;  // grouped-query attention
        float mx = -INFINITY;
        for (std::size_t s = 0; s < n_ctx; ++s) {
          const float* ks = cache.k(l, s) + kvh * c.head_dim;
          float dot = 0.0f;
          for (std::size_t i = 0; i < c.head_dim; ++i) dot += qh[i] * ks[i];
          scores[s] = dot * scale;
          mx = std::max(mx, scores[s]);
        }
        double sum = 0.0;
        for (std::size_t s = 0; s < n_ctx; ++s) {
          scores[s] = std::exp(scores[s] - mx);
          sum += scores[s];
        }
        float* out = attn.view().row(t) + hq * c.head_dim;
        std::fill(out, out + c.head_dim, 0.0f);
        for (std::size_t s = 0; s < n_ctx; ++s) {
          const float w = static_cast<float>(scores[s] / sum);
          const float* vs = cache.v(l, s) + kvh * c.head_dim;
          for (std::size_t i = 0; i < c.head_dim; ++i) out[i] += w * vs[i];
        }
      }
    });
    mm(L.wo, attn.view(), proj.view());
    add_into(x, proj);
    // --- feed-forward (SwiGLU) ---
    rms_norm(x.view(), L.ffn_norm.view(), c.rms_eps, h.view());
    mm(L.w_gate, h.view(), gate.view());
    mm(L.w_up, h.view(), up.view());
    swiglu(gate.view(), up.view(), gate.view());
    mm(L.w_down, gate.view(), proj.view());
    add_into(x, proj);
    if (hook) hook("layer." + std::to_string(l), x);
  }
  cache.n_ = start + T;

  rms_norm(x.view(), out_norm_.view(), c.rms_eps, h.view());
  if (hook) hook("norm", h);
  Tensor logits(Shape{c.vocab, T});
  mm(has(out_) ? out_ : embed_, h.view(), logits.view());
  return logits;
}

int32_t argmax(const float* v, std::size_t n) {
  return static_cast<int32_t>(std::max_element(v, v + n) - v);  // first maximum on ties
}

std::vector<int32_t> Qwen2Model::generate_greedy(const std::vector<int32_t>& prompt, std::size_t n, KVCache& cache) const {
  std::vector<int32_t> out;
  if (n == 0) return out;
  Tensor logits = forward(prompt, cache);
  int32_t next = argmax(logits.view().row(prompt.size() - 1), cfg_.vocab);
  out.push_back(next);
  while (out.size() < n) {
    logits = forward({next}, cache);  // one token at a time, reusing the cache
    next = argmax(logits.view().row(0), cfg_.vocab);
    out.push_back(next);
  }
  return out;
}

}  // namespace llm
