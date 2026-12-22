"""Layer-by-layer check of the C++ engine on a real Qwen2 model.

`llm dump` writes the engine's activations after every layer, its logits and a greedy
continuation. This script runs a float64 NumPy transcription of Hugging Face's Qwen2 forward
pass (modeling_qwen2.py) on the same prompt and compares them. The reference reads the weights
itself, never through the engine:

  --hf DIR     the original Hugging Face checkpoint (config.json + model.safetensors, BF16),
               for an engine run on `tools/hf_to_gguf.py`'s conversion of it;
  --gguf FILE  any GGUF file, read with llama.cpp's own Python package (`pip install gguf`),
               for an engine run on that same file (e.g. Qwen's official fp16 GGUF).

    llm dump model.gguf "The capital of France is" engine.bin 16
    python3 tests/ref/check_qwen2.py --hf <dir> engine.bin

No PyTorch needed. Exits non-zero if a layer's relative error exceeds --tol, a top-1 prediction
differs, or the greedy continuation differs.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_ops  # noqa: E402  (LTF1 reader)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from hf_to_gguf import LAYER_NAMES  # noqa: E402  (Hugging Face <-> GGUF tensor names)


def load_safetensors(path):
    raw = Path(path).read_bytes()
    (n,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8 : 8 + n])
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        buf = raw[base + a : base + b]
        if info["dtype"] == "BF16":  # bfloat16 = the top 16 bits of a float32
            arr = (np.frombuffer(buf, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F16":
            arr = np.frombuffer(buf, "<f2").astype(np.float32)
        elif info["dtype"] == "F32":
            arr = np.frombuffer(buf, "<f4").copy()
        else:
            raise SystemExit(f"{name}: unsupported dtype {info['dtype']}")
        out[name] = arr.reshape(info["shape"])
    return out


def load_hf(hf_dir):
    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    return cfg, load_safetensors(Path(hf_dir) / "model.safetensors")


def load_gguf(path):
    """Weights and config from a GGUF file, renamed to Hugging Face's names."""
    from gguf import GGUFReader  # llama.cpp's reader: independent of the engine's C++ parser

    r = GGUFReader(path)
    meta = lambda k: r.fields[k].contents()  # noqa: E731
    cfg = dict(num_hidden_layers=meta("qwen2.block_count"), hidden_size=meta("qwen2.embedding_length"),
               num_attention_heads=meta("qwen2.attention.head_count"),
               num_key_value_heads=meta("qwen2.attention.head_count_kv"),
               rms_norm_eps=meta("qwen2.attention.layer_norm_rms_epsilon"), rope_theta=meta("qwen2.rope.freq_base"))
    back = {v: k for k, v in LAYER_NAMES.items()}
    fixed = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
             "output.weight": "lm_head.weight"}
    W = {}
    for t in r.tensors:
        if t.name in fixed:
            name = fixed[t.name]
        else:
            _, i, rest = t.name.split(".", 2)
            name = f"model.layers.{i}.{back[rest]}"
        if t.tensor_type.name not in ("F32", "F16", "BF16"):
            raise SystemExit(f"{t.name} is {t.tensor_type.name}; only unquantized files are supported")
        a = np.asarray(t.data)
        if t.tensor_type.name == "BF16":
            a = (a.view("<u2").astype(np.uint32) << 16).view(np.float32)
        W[name] = a.reshape([int(d) for d in t.shape[::-1]])
    return cfg, W


class Qwen2Ref:
    """Hugging Face Qwen2 forward pass in float64 (no KV cache: every call recomputes the prefix)."""

    def __init__(self, cfg, W):
        self.L, self.d = cfg["num_hidden_layers"], cfg["hidden_size"]
        self.nh, self.nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = self.d // self.nh
        self.eps, self.theta = cfg["rms_norm_eps"], cfg["rope_theta"]
        self.W = {k: v.astype(np.float64) for k, v in W.items()}
        tied = "lm_head.weight" not in self.W
        self.lm_head = self.W["model.embed_tokens.weight"] if tied else self.W["lm_head.weight"]

    def rms_norm(self, x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * w

    def rope(self, x, pos):  # rotate_half convention (llama.cpp calls it NEOX)
        hd = self.hd
        inv = 1.0 / (self.theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        ang = pos[:, None] * inv[None, :]
        emb = np.concatenate([ang, ang], -1)[:, None, :]
        rot = np.concatenate([-x[..., hd // 2 :], x[..., : hd // 2]], -1)
        return x * np.cos(emb) + rot * np.sin(emb)

    def forward(self, ids, record=None):
        W, T = self.W, len(ids)
        pos = np.arange(T, dtype=np.float64)
        mask = np.triu(np.full((T, T), -np.inf), 1)
        x = W["model.embed_tokens.weight"][ids]
        if record is not None:
            record["embed"] = x
        for i in range(self.L):
            p = f"model.layers.{i}."
            h = self.rms_norm(x, W[p + "input_layernorm.weight"])
            q = (h @ W[p + "self_attn.q_proj.weight"].T + W[p + "self_attn.q_proj.bias"]).reshape(T, self.nh, self.hd)
            k = (h @ W[p + "self_attn.k_proj.weight"].T + W[p + "self_attn.k_proj.bias"]).reshape(T, self.nkv, self.hd)
            v = (h @ W[p + "self_attn.v_proj.weight"].T + W[p + "self_attn.v_proj.bias"]).reshape(T, self.nkv, self.hd)
            q, k = self.rope(q, pos), self.rope(k, pos)
            rep = self.nh // self.nkv
            k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
            att = np.einsum("thd,shd->hts", q, k) / np.sqrt(self.hd) + mask
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            o = np.einsum("hts,shd->thd", att, v).reshape(T, self.d)
            x = x + o @ W[p + "self_attn.o_proj.weight"].T
            h = self.rms_norm(x, W[p + "post_attention_layernorm.weight"])
            g = h @ W[p + "mlp.gate_proj.weight"].T
            x = x + ((g / (1 + np.exp(-g))) * (h @ W[p + "mlp.up_proj.weight"].T)) @ W[p + "mlp.down_proj.weight"].T
            if record is not None:
                record[f"layer.{i}"] = x
        x = self.rms_norm(x, W["model.norm.weight"])
        if record is not None:
            record["norm"] = x
        return x @ self.lm_head.T


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", help="Hugging Face checkpoint directory (config.json + model.safetensors)")
    src.add_argument("--gguf", help="GGUF file to read the reference weights from")
    ap.add_argument("--tol", type=float, default=1e-4, help="max relative error per layer (default 1e-4)")
    ap.add_argument("--json", help="also write the per-layer numbers here")
    ap.add_argument("dump", help="output of `llm dump`")
    args = ap.parse_args()

    eng = gen_ops.decode(Path(args.dump).read_bytes())
    ids = eng["prompt"].astype(np.int64)
    ref = Qwen2Ref(*(load_hf(args.hf) if args.hf else load_gguf(args.gguf)))
    rec = {}
    logits = ref.forward(ids, rec)
    rec["logits"] = logits

    rows, worst = [], 0.0
    print(f"{len(ids)} prompt tokens; relative error = |engine - reference| / |reference| over all tokens")
    print(f"{'activation':<10} {'rel. error':>11} {'max |diff|':>11} {'max |ref|':>10}")
    for name in ["embed"] + [f"layer.{i}" for i in range(ref.L)] + ["norm", "logits"]:
        e, r = eng[name].astype(np.float64), rec[name]
        row = dict(name=name, rel=rel_err(e, r), max_abs=float(np.abs(e - r).max()), max_ref=float(np.abs(r).max()))
        rows.append(row)
        worst = max(worst, row["rel"])
        print(f"{name:<10} {row['rel']:>11.2e} {row['max_abs']:>11.2e} {row['max_ref']:>10.1f}")

    top_e, top_r = eng["logits"].argmax(-1), logits.argmax(-1)
    agree = int((top_e == top_r).sum())
    print(f"top-1 next token agrees at {agree}/{len(ids)} prompt positions")

    # greedy continuation, recomputing the whole prefix each step (no cache: also checks the engine's KV cache)
    seq = list(ids)
    for _ in range(len(eng["greedy"])):
        seq.append(int(np.argmax(ref.forward(np.array(seq))[-1])))
    ref_greedy = seq[len(ids) :]
    eng_greedy = eng["greedy"].astype(int).tolist()
    same = next((i for i, (a, b) in enumerate(zip(eng_greedy, ref_greedy)) if a != b), len(ref_greedy))
    print(f"greedy continuation: {same}/{len(ref_greedy)} tokens identical")
    if eng_greedy != ref_greedy:
        print("  engine:   ", eng_greedy, "\n  reference:", ref_greedy)

    if args.json:
        Path(args.json).write_text(json.dumps(dict(prompt=ids.tolist(), layers=rows, top1_agree=agree,
                                                   greedy_engine=eng_greedy, greedy_reference=ref_greedy), indent=1) + "\n")
    ok = worst <= args.tol and agree == len(ids) and eng_greedy == ref_greedy
    print("OK" if ok else f"FAIL (worst relative error {worst:.2e}, tolerance {args.tol:.0e})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
