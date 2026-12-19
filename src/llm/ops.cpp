#include "llm/ops.h"

#include <algorithm>
#include <cmath>

#include "llm/common.h"

namespace llm {

namespace {
void require_contiguous(const char* op, bool ok) { LLM_CHECK(ok, std::string(op) + " needs contiguous tensors"); }
}  // namespace

void matmul(TensorView<const float> W, TensorView<const float> x, TensorView<float> y) {
  LLM_CHECK(W.shape().rank() == 2 && x.shape().rank() == 2 && y.shape().rank() == 2, "matmul needs 2-D tensors");
  const std::size_t in = W.shape()[0], out = W.shape()[1], n = x.shape()[1];
  LLM_CHECK(x.shape()[0] == in, "matmul: x width " + std::to_string(x.shape()[0]) + " != W input " + std::to_string(in));
  LLM_CHECK(y.shape()[0] == out && y.shape()[1] == n, "matmul: y must be {" + std::to_string(out) + ", " +
                                                          std::to_string(n) + "}, got " + y.shape().to_string());
  require_contiguous("matmul", W.is_contiguous() && x.is_contiguous() && y.is_contiguous());
  for (std::size_t t = 0; t < n; ++t) {
    const float* xt = x.row(t);
    float* yt = y.row(t);
    for (std::size_t o = 0; o < out; ++o) {
      const float* w = W.row(o);
      float acc = 0.0f;
      for (std::size_t i = 0; i < in; ++i) acc += w[i] * xt[i];
      yt[o] = acc;
    }
  }
}

void rms_norm(TensorView<const float> x, TensorView<const float> weight, float eps, TensorView<float> y) {
  LLM_CHECK(x.shape().rank() == 2 && x.shape() == y.shape(), "rms_norm: x and y must be the same 2-D shape");
  const std::size_t d = x.shape()[0], n = x.shape()[1];
  LLM_CHECK(weight.shape() == Shape{d}, "rms_norm: weight must be {" + std::to_string(d) + "}");
  require_contiguous("rms_norm", x.is_contiguous() && y.is_contiguous() && weight.is_contiguous());
  const float* w = weight.data();
  for (std::size_t t = 0; t < n; ++t) {
    const float* xt = x.row(t);
    float* yt = y.row(t);
    double ss = 0.0;  // double: a sum of 896+ squares loses digits in float
    for (std::size_t i = 0; i < d; ++i) ss += static_cast<double>(xt[i]) * xt[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
    for (std::size_t i = 0; i < d; ++i) yt[i] = xt[i] * scale * w[i];
  }
}

void softmax(TensorView<float> x) {
  LLM_CHECK(x.shape().rank() == 2, "softmax needs a 2-D tensor");
  require_contiguous("softmax", x.is_contiguous());
  const std::size_t d = x.shape()[0];
  for (std::size_t t = 0; t < x.shape()[1]; ++t) {
    float* r = x.row(t);
    const float mx = *std::max_element(r, r + d);  // subtract the max so exp() never overflows
    double sum = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
      r[i] = std::exp(r[i] - mx);
      sum += r[i];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (std::size_t i = 0; i < d; ++i) r[i] *= inv;
  }
}

void silu(TensorView<float> x) {
  require_contiguous("silu", x.is_contiguous());
  float* p = x.data();
  for (std::size_t i = 0; i < x.shape().n_elements(); ++i) p[i] = p[i] / (1.0f + std::exp(-p[i]));
}

void swiglu(TensorView<const float> gate, TensorView<const float> up, TensorView<float> out) {
  LLM_CHECK(gate.shape() == up.shape() && gate.shape() == out.shape(), "swiglu: shapes must match");
  require_contiguous("swiglu", gate.is_contiguous() && up.is_contiguous() && out.is_contiguous());
  const float* g = gate.data();
  const float* u = up.data();
  float* o = out.data();
  for (std::size_t i = 0; i < gate.shape().n_elements(); ++i) o[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
}

void rope_neox(TensorView<float> x, const std::vector<int64_t>& positions, double theta) {
  LLM_CHECK(x.shape().rank() == 3, "rope needs {head_dim, n_heads, n_tokens}");
  require_contiguous("rope", x.is_contiguous());
  const std::size_t hd = x.shape()[0], n_heads = x.shape()[1], n_tok = x.shape()[2];
  LLM_CHECK(hd % 2 == 0, "rope: head_dim must be even");
  LLM_CHECK(positions.size() == n_tok, "rope: need one position per token");
  LLM_CHECK(theta > 0, "rope: theta must be positive");
  const std::size_t half = hd / 2;
  std::vector<double> inv_freq(half);
  for (std::size_t i = 0; i < half; ++i)
    inv_freq[i] = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(hd));
  std::vector<float> c(half), s(half);
  for (std::size_t t = 0; t < n_tok; ++t) {
    LLM_CHECK(positions[t] >= 0, "rope: negative position");
    for (std::size_t i = 0; i < half; ++i) {
      const double a = static_cast<double>(positions[t]) * inv_freq[i];  // double: large positions keep precision
      c[i] = static_cast<float>(std::cos(a));
      s[i] = static_cast<float>(std::sin(a));
    }
    for (std::size_t h = 0; h < n_heads; ++h) {
      float* v = &x.at(0, h, t);
      for (std::size_t i = 0; i < half; ++i) {
        const float a = v[i], b = v[i + half];
        v[i] = a * c[i] - b * s[i];
        v[i + half] = b * c[i] + a * s[i];
      }
    }
  }
}

}  // namespace llm
