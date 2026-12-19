"""Generate reference inputs/outputs for the C++ ops tests with NumPy.

The C++ engine and this file are independent implementations of the same math;
the tests compare them. RoPE follows the Hugging Face Qwen2 formulation
(rotate_half over the two halves of each head, theta = 1e6).

    python3 tests/ref/gen_ops.py                 # (re)write tests/fixtures/ops.bin
    python3 tests/ref/gen_ops.py --check         # verify the committed file matches NumPy

File format ("LTF1"): u32 magic, u32 n_arrays, then per array:
u32 name_len, name bytes, u32 ndim, u64 dims[ndim] (innermost first, like ggml), f32 data.
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "ops.bin"
rng = np.random.default_rng(20261219)


def rand(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def build():
    arrays = {}

    # matmul: W has `out` rows of `in` values; x has n tokens of `in` values; y = x @ W.T
    for name, (n_in, n_out, n_tok) in {"mm_small": (8, 5, 3), "mm_mid": (96, 64, 7), "mm_wide": (896, 8, 2)}.items():
        W = rand(n_out, n_in, scale=0.1)
        x = rand(n_tok, n_in)
        y = (x.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)
        arrays[f"{name}.W"], arrays[f"{name}.x"], arrays[f"{name}.y"] = W, x, y

    # RMSNorm per token: y = x / sqrt(mean(x^2) + eps) * w
    eps = 1e-6
    x = rand(4, 896, scale=3.0)
    w = rand(896, scale=0.5) + 1.0
    xd = x.astype(np.float64)
    y = xd / np.sqrt((xd * xd).mean(axis=1, keepdims=True) + eps) * w.astype(np.float64)
    arrays["rms.x"], arrays["rms.w"], arrays["rms.y"] = x, w, y.astype(np.float32)
    arrays["rms.eps"] = np.array([eps], dtype=np.float32)

    # Softmax per row, including large magnitudes that overflow a naive exp
    x = np.concatenate([rand(3, 50, scale=4.0), np.full((1, 50), 0.0, np.float32), rand(1, 50, scale=200.0)])
    xd = x.astype(np.float64)
    e = np.exp(xd - xd.max(axis=1, keepdims=True))
    arrays["softmax.x"], arrays["softmax.y"] = x, (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    # SiLU and SwiGLU
    g = rand(2, 300, scale=4.0)
    u = rand(2, 300)
    gd = g.astype(np.float64)
    silu = gd / (1.0 + np.exp(-gd))
    arrays["swiglu.gate"], arrays["swiglu.up"] = g, u
    arrays["silu.y"] = silu.astype(np.float32)
    arrays["swiglu.y"] = (silu * u.astype(np.float64)).astype(np.float32)

    # RoPE, Hugging Face Qwen2 style: per head, rotate_half(x) = concat(-x[d/2:], x[:d/2])
    head_dim, n_heads, theta = 64, 3, 1_000_000.0
    positions = np.array([0, 1, 7, 513, 4095], dtype=np.int64)
    x = rand(len(positions), n_heads, head_dim)
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = positions[:, None].astype(np.float64) * inv_freq[None, :]  # [tok, d/2]
    emb = np.concatenate([ang, ang], axis=-1)  # [tok, d]
    cos, sin = np.cos(emb)[:, None, :], np.sin(emb)[:, None, :]
    xd = x.astype(np.float64)
    rot = np.concatenate([-xd[..., head_dim // 2 :], xd[..., : head_dim // 2]], axis=-1)
    arrays["rope.x"], arrays["rope.y"] = x, (xd * cos + rot * sin).astype(np.float32)
    arrays["rope.pos"] = positions.astype(np.float32)
    arrays["rope.theta"] = np.array([theta], dtype=np.float32)
    return arrays


def encode(arrays):
    out = bytearray(struct.pack("<II", 0x3146544C, len(arrays)))  # "LTF1"
    for name, a in arrays.items():
        a = np.ascontiguousarray(a, dtype="<f4")
        dims = a.shape[::-1]  # numpy is outermost-first; ggml order is innermost-first
        out += struct.pack("<I", len(name)) + name.encode() + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims) + a.tobytes()
    return bytes(out)


def decode(data):
    magic, n = struct.unpack_from("<II", data, 0)
    assert magic == 0x3146544C, "bad magic"
    off, res = 8, {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", data, off); off += 4
        name = data[off : off + ln].decode(); off += ln
        (nd,) = struct.unpack_from("<I", data, off); off += 4
        dims = struct.unpack_from(f"<{nd}Q", data, off); off += 8 * nd
        count = int(np.prod(dims))
        res[name] = np.frombuffer(data, "<f4", count, off).reshape(dims[::-1]); off += 4 * count
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare the committed fixtures to a fresh NumPy run")
    args = ap.parse_args()
    fresh = build()
    if args.check:
        committed = decode(OUT.read_bytes())
        bad = [k for k in fresh if k not in committed or committed[k].shape != fresh[k].shape
               or not np.allclose(committed[k], fresh[k], rtol=1e-6, atol=1e-7)]
        if bad or set(committed) != set(fresh):
            sys.exit(f"fixtures differ from NumPy: {bad or sorted(set(committed) ^ set(fresh))}")
        print(f"fixtures match NumPy ({len(fresh)} arrays)")
    else:
        OUT.write_bytes(encode(fresh))
        print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(fresh)} arrays)")
