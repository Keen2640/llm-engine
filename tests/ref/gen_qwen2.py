"""A tiny random Qwen2 model and its NumPy reference outputs, for the C++ forward-pass tests.

Writes tests/fixtures/tiny_qwen2.gguf: a real GGUF file with Qwen2's architecture metadata
and tensor names (as llama.cpp's converter writes them), the tokenizer from gen_tokenizer.py,
and randomly initialised weights:
  2 layers, d_model 64, 4 query heads + 2 key/value heads (grouped-query attention, head
  dim 16), feed-forward 128, Q/K/V biases, RoPE theta 1e6, tied input/output embeddings,
  feed-forward weights stored as F16 (the rest F32).
Also tests/fixtures/tiny_qwen2_q8_0.gguf: the same model with every weight matrix stored as Q8_0
blocks (quantized by llama.cpp's `gguf` package), to test loading quantized files.
And tests/fixtures/tiny_qwen2_ref.bin ("LTF1" arrays): the prompt, logits at every prompt
position, and a 12-token greedy continuation, all from the NumPy forward pass below, which
follows the Hugging Face Qwen2 implementation (float64).

    python3 tests/ref/gen_qwen2.py            # regenerate
    python3 tests/ref/gen_qwen2.py --check    # verify committed files match
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_ops  # noqa: E402  (LTF1 writer)
import gen_tokenizer as tk  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GGUF_OUT = ROOT / "tests" / "fixtures" / "tiny_qwen2.gguf"
GGUF_Q8_OUT = ROOT / "tests" / "fixtures" / "tiny_qwen2_q8_0.gguf"
REF_OUT = ROOT / "tests" / "fixtures" / "tiny_qwen2_ref.bin"

CFG = dict(n_layer=2, d=64, n_head=4, n_kv=2, ffn=128, theta=1_000_000.0, eps=1e-6, ctx=128)
HD = CFG["d"] // CFG["n_head"]


def make_weights(vocab):
    rng = np.random.default_rng(7)
    r = lambda *s, sc=0.25: (rng.standard_normal(s) * sc).astype(np.float32)  # noqa: E731
    W = {"token_embd.weight": r(vocab, CFG["d"], sc=0.5), "output_norm.weight": 1 + r(CFG["d"], sc=0.1)}
    for i in range(CFG["n_layer"]):
        p = f"blk.{i}."
        W[p + "attn_norm.weight"] = 1 + r(CFG["d"], sc=0.1)
        W[p + "attn_q.weight"] = r(CFG["n_head"] * HD, CFG["d"])
        W[p + "attn_q.bias"] = r(CFG["n_head"] * HD, sc=0.2)
        W[p + "attn_k.weight"] = r(CFG["n_kv"] * HD, CFG["d"])
        W[p + "attn_k.bias"] = r(CFG["n_kv"] * HD, sc=0.2)
        W[p + "attn_v.weight"] = r(CFG["n_kv"] * HD, CFG["d"])
        W[p + "attn_v.bias"] = r(CFG["n_kv"] * HD, sc=0.2)
        W[p + "attn_output.weight"] = r(CFG["d"], CFG["n_head"] * HD)
        W[p + "ffn_norm.weight"] = 1 + r(CFG["d"], sc=0.1)
        # F16 storage: round now, so the reference uses exactly the values the file holds
        W[p + "ffn_gate.weight"] = r(CFG["ffn"], CFG["d"]).astype(np.float16)
        W[p + "ffn_up.weight"] = r(CFG["ffn"], CFG["d"]).astype(np.float16)
        W[p + "ffn_down.weight"] = r(CFG["d"], CFG["ffn"]).astype(np.float16)
    return W


# ---- reference forward pass (Hugging Face Qwen2, float64) ------------------------------

def rms_norm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + CFG["eps"]) * w


def rope(x, pos):  # x: [tokens, heads, HD]
    inv = 1.0 / (CFG["theta"] ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    ang = pos[:, None] * inv[None, :]
    emb = np.concatenate([ang, ang], -1)[:, None, :]
    rot = np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)
    return x * np.cos(emb) + rot * np.sin(emb)


def forward(W, ids):
    f = {k: v.astype(np.float64) for k, v in W.items()}
    T = len(ids)
    pos = np.arange(T, dtype=np.float64)
    x = f["token_embd.weight"][ids]
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for i in range(CFG["n_layer"]):
        p = f"blk.{i}."
        h = rms_norm(x, f[p + "attn_norm.weight"])
        q = (h @ f[p + "attn_q.weight"].T + f[p + "attn_q.bias"]).reshape(T, CFG["n_head"], HD)
        k = (h @ f[p + "attn_k.weight"].T + f[p + "attn_k.bias"]).reshape(T, CFG["n_kv"], HD)
        v = (h @ f[p + "attn_v.weight"].T + f[p + "attn_v.bias"]).reshape(T, CFG["n_kv"], HD)
        q, k = rope(q, pos), rope(k, pos)
        rep = CFG["n_head"] // CFG["n_kv"]  # grouped-query attention: each KV head serves `rep` query heads
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        att = np.einsum("thd,shd->hts", q, k) / np.sqrt(HD) + mask
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", att, v).reshape(T, CFG["n_head"] * HD)
        x = x + o @ f[p + "attn_output.weight"].T
        h = rms_norm(x, f[p + "ffn_norm.weight"])
        g = h @ f[p + "ffn_gate.weight"].T
        x = x + ((g / (1 + np.exp(-g))) * (h @ f[p + "ffn_up.weight"].T)) @ f[p + "ffn_down.weight"].T
    x = rms_norm(x, f["output_norm.weight"])
    return x @ f["token_embd.weight"].T  # tied embeddings: no output.weight tensor


# ---- GGUF writer (model + tokenizer) -------------------------------------------------------

def gguf(W, tokens, types, merges, q8=False):
    kvs = []
    def s(x):
        b = x.encode("utf-8"); return struct.pack("<Q", len(b)) + b
    def kv(k, t, payload): kvs.append(s(k) + struct.pack("<I", t) + payload)
    u32 = lambda k, v: kv(k, 4, struct.pack("<I", v))  # noqa: E731
    f32 = lambda k, v: kv(k, 6, struct.pack("<f", v))  # noqa: E731
    kv("general.architecture", 8, s("qwen2"))
    kv("general.name", 8, s("tiny-random-qwen2 (test fixture)"))
    u32("general.alignment", 32)
    u32("qwen2.block_count", CFG["n_layer"])
    u32("qwen2.context_length", CFG["ctx"])
    u32("qwen2.embedding_length", CFG["d"])
    u32("qwen2.feed_forward_length", CFG["ffn"])
    u32("qwen2.attention.head_count", CFG["n_head"])
    u32("qwen2.attention.head_count_kv", CFG["n_kv"])
    f32("qwen2.rope.freq_base", CFG["theta"])
    f32("qwen2.attention.layer_norm_rms_epsilon", CFG["eps"])
    kv("tokenizer.ggml.model", 8, s("gpt2"))
    kv("tokenizer.ggml.pre", 8, s("qwen2"))
    kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(s(t) for t in tokens))
    kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(types)) + struct.pack(f"<{len(types)}i", *types))
    kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(s(f"{a} {b}") for a, b in merges))
    u32("tokenizer.ggml.eos_token_id", tokens.index("<|im_end|>"))

    infos, blobs, off = [], [], 0
    for name, a in W.items():
        if q8 and a.ndim == 2:
            from gguf import GGMLQuantizationType, quants  # only needed for the quantized fixture
            data = quants.quantize(a.astype(np.float32), GGMLQuantizationType.Q8_0).tobytes()
            ttype = 8
        else:
            data = np.ascontiguousarray(a).tobytes()
            ttype = 1 if a.dtype == np.float16 else 0
        dims = a.shape[::-1]  # ggml order: innermost first
        infos.append(s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ttype, off))
        pad = (-len(data)) % 32
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    head = struct.pack("<IIQQ", 0x46554747, 3, len(W), len(kvs)) + b"".join(kvs) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    return head + b"".join(blobs)


def build():
    merges = tk.train(tk.CORPUS)
    tokens, types = tk.build_vocab(merges)
    W = make_weights(len(tokens))
    prompt = np.array([5, 300, 17, 412, 99, 640, 2, 250], dtype=np.int64)
    logits = forward(W, prompt)
    seq = list(prompt)
    for _ in range(12):  # greedy decoding, full recompute each step (no cache: an independent check of the C++ cache)
        seq.append(int(np.argmax(forward(W, np.array(seq))[-1])))
    ref = {
        "prompt": prompt.astype(np.float32),
        "logits": logits.astype(np.float32),  # [T, vocab]
        "greedy": np.array(seq[len(prompt):], dtype=np.float32),
    }
    return {GGUF_OUT: gguf(W, tokens, types, merges), GGUF_Q8_OUT: gguf(W, tokens, types, merges, q8=True),
            REF_OUT: gen_ops.encode(ref)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = build()
    if args.check:
        for path in (GGUF_OUT, GGUF_Q8_OUT):
            if not path.exists() or path.read_bytes() != files[path]:
                sys.exit(f"{path.name} is out of date")
        old, new = gen_ops.decode(REF_OUT.read_bytes()), gen_ops.decode(files[REF_OUT])
        if set(old) != set(new) or any(not np.allclose(old[k], new[k], rtol=1e-6, atol=1e-6) for k in new):
            sys.exit("tiny_qwen2_ref.bin differs from a fresh NumPy run")
        print("tiny Qwen2 fixtures up to date")
    else:
        for p, data in files.items():
            p.write_bytes(data)
            print(f"wrote {p.relative_to(ROOT)} ({len(data)} bytes)")
        r = gen_ops.decode(files[REF_OUT])
        print("greedy continuation:", r["greedy"].astype(int).tolist())
