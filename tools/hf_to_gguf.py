"""Convert a Hugging Face Qwen2 checkpoint (config.json, tokenizer.json, model.safetensors) to GGUF.

Weights keep their original BF16 bits (the engine reads BF16), so the GGUF holds exactly the
numbers Hugging Face publishes; norms and biases are stored as F32. Tensor names and metadata
keys follow llama.cpp's converter, so the file also loads in llama.cpp.

    python3 tools/hf_to_gguf.py <hf_dir> out.gguf

Only the Python standard library and NumPy; no PyTorch.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

ALIGN = 32
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5  # llama.cpp token types

LAYER_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.q_proj.bias": "attn_q.bias",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.k_proj.bias": "attn_k.bias",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.v_proj.bias": "attn_v.bias",
    "self_attn.o_proj.weight": "attn_output.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def gguf_name(hf):
    if hf == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf == "model.norm.weight":
        return "output_norm.weight"
    if hf == "lm_head.weight":
        return "output.weight"
    parts = hf.split(".")  # model.layers.N.<rest>
    if parts[:2] == ["model", "layers"]:
        return f"blk.{parts[2]}.{LAYER_NAMES['.'.join(parts[3:])]}"
    raise SystemExit(f"unexpected tensor {hf}")


def read_safetensors(path):
    """Yield (name, dtype, shape, raw little-endian bytes) without converting anything."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8 : 8 + n])
    for name, info in header.items():
        if name != "__metadata__":
            a, b = info["data_offsets"]
            yield name, info["dtype"], info["shape"], raw[8 + n + a : 8 + n + b]


def vocab(tok_json, n_vocab):
    model = tok_json["model"]
    tokens = [None] * n_vocab
    types = [UNUSED] * n_vocab
    for piece, i in model["vocab"].items():
        tokens[i], types[i] = piece, NORMAL
    for t in tok_json["added_tokens"]:
        # like llama.cpp's converter: <|...|> tokens are control tokens even when tokenizer.json
        # does not mark them special (Qwen's fill-in-the-middle tokens)
        control = t["special"] or (t["content"].startswith("<|") and t["content"].endswith("|>"))
        tokens[t["id"]], types[t["id"]] = t["content"], CONTROL if control else USER_DEFINED
    for i in range(n_vocab):  # the embedding matrix is padded past the tokenizer's vocabulary
        if tokens[i] is None:
            tokens[i] = f"[PAD{i}]"
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    return tokens, types, merges


class Writer:
    def __init__(self):
        self.kvs, self.tensors = [], []

    @staticmethod
    def s(x):
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv(self, key, vtype, payload):
        self.kvs.append(self.s(key) + struct.pack("<I", vtype) + payload)

    def u32(self, k, v):
        self.kv(k, 4, struct.pack("<I", v))

    def f32(self, k, v):
        self.kv(k, 6, struct.pack("<f", v))

    def str(self, k, v):
        self.kv(k, 8, self.s(v))

    def bool(self, k, v):
        self.kv(k, 7, struct.pack("<?", v))

    def strs(self, k, vs):
        self.kv(k, 9, struct.pack("<IQ", 8, len(vs)) + b"".join(self.s(v) for v in vs))

    def i32s(self, k, vs):
        self.kv(k, 9, struct.pack("<IQ", 5, len(vs)) + struct.pack(f"<{len(vs)}i", *vs))

    def tensor(self, name, ggml_type, shape, data):
        self.tensors.append((name, ggml_type, shape[::-1], data))  # ggml dims: innermost first

    def save(self, path):
        infos, off = [], 0
        for name, ttype, dims, data in self.tensors:
            infos.append(self.s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) +
                         struct.pack("<IQ", ttype, off))
            off += len(data) + (-len(data)) % ALIGN
        head = struct.pack("<IIQQ", 0x46554747, 3, len(self.tensors), len(self.kvs)) + b"".join(self.kvs) + b"".join(infos)
        with open(path, "wb") as f:
            f.write(head + b"\0" * ((-len(head)) % ALIGN))
            for _, _, _, data in self.tensors:
                f.write(data + b"\0" * ((-len(data)) % ALIGN))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), sys.argv[2]
    cfg = json.loads((src / "config.json").read_text())
    if cfg["model_type"] != "qwen2":
        sys.exit(f"model_type is {cfg['model_type']}, expected qwen2")
    w = Writer()
    w.str("general.architecture", "qwen2")
    w.str("general.name", src.name)
    w.u32("general.alignment", ALIGN)
    w.u32("qwen2.block_count", cfg["num_hidden_layers"])
    w.u32("qwen2.context_length", cfg["max_position_embeddings"])
    w.u32("qwen2.embedding_length", cfg["hidden_size"])
    w.u32("qwen2.feed_forward_length", cfg["intermediate_size"])
    w.u32("qwen2.attention.head_count", cfg["num_attention_heads"])
    w.u32("qwen2.attention.head_count_kv", cfg["num_key_value_heads"])
    w.f32("qwen2.rope.freq_base", cfg["rope_theta"])
    w.f32("qwen2.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])

    tokens, types, merges = vocab(json.loads((src / "tokenizer.json").read_text()), cfg["vocab_size"])
    w.str("tokenizer.ggml.model", "gpt2")
    w.str("tokenizer.ggml.pre", "qwen2")
    w.strs("tokenizer.ggml.tokens", tokens)
    w.i32s("tokenizer.ggml.token_type", types)
    w.strs("tokenizer.ggml.merges", merges)
    w.u32("tokenizer.ggml.eos_token_id", cfg["eos_token_id"])
    w.u32("tokenizer.ggml.bos_token_id", cfg["bos_token_id"])
    w.bool("tokenizer.ggml.add_bos_token", False)

    n_bytes = 0
    for name, dtype, shape, data in sorted(read_safetensors(src / "model.safetensors"), key=lambda t: t[0]):
        gname = gguf_name(name)
        if len(shape) == 1:  # norms and biases: small, keep full precision
            if dtype == "BF16":
                data = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).astype("<u4").tobytes()
            elif dtype == "F16":
                data = np.frombuffer(data, "<f2").astype("<f4").tobytes()
            w.tensor(gname, 0, shape, data)
        else:
            w.tensor(gname, {"F32": 0, "F16": 1, "BF16": 30}[dtype], shape, data)
        n_bytes += len(data)
    w.save(out)
    print(f"wrote {out}: {len(w.tensors)} tensors, {n_bytes / 2**20:.1f} MiB of weights, {len(tokens)} tokens")


if __name__ == "__main__":
    main()
