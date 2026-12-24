"""Q8_0 / Q4_0 test fixtures from llama.cpp's own Python implementation (the `gguf` package).

Writes tests/fixtures/quant.bin ("LTF1": the input rows and their dequantized values) and
tests/fixtures/q8_0.blocks / q4_0.blocks (the exact quantized bytes). The C++ quantizer must
produce the same bytes, and dequantize to the same floats.

    pip install gguf==0.19.0
    python3 tests/ref/gen_quant.py            # regenerate
    python3 tests/ref/gen_quant.py --check    # verify committed files match
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf import quants

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_ops  # noqa: E402  (LTF1 writer)

FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def rows():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((6, 128)).astype(np.float32)
    x[1] *= 40.0                      # large values
    x[2] *= 1e-6                      # tiny: the FP16 scale is subnormal
    x[3, :32] = 0.0                   # an all-zero block (scale 0)
    x[3, 32:64] = rng.choice([-1.0, 1.0], 32).astype(np.float32) * 0.5  # ties for the largest |x|
    x[4, 64:96] = np.linspace(-1, 1, 32, dtype=np.float32)              # values landing on rounding edges
    x[5] = np.round(x[5] * 8) / 8     # coarse values: many exact halves
    return x


def build():
    x = rows()
    q8 = quants.quantize(x, T.Q8_0)
    q4 = quants.quantize(x, T.Q4_0)
    arrays = {"x": x, "q8_deq": quants.dequantize(q8, T.Q8_0), "q4_deq": quants.dequantize(q4, T.Q4_0)}
    return {
        FIX / "quant.bin": gen_ops.encode(arrays),
        FIX / "q8_0.blocks": q8.tobytes(),
        FIX / "q4_0.blocks": q4.tobytes(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = build()
    if args.check:
        stale = [p.name for p, data in files.items() if not p.exists() or p.read_bytes() != data]
        if stale:
            sys.exit("out of date: " + ", ".join(stale))
        print("quant fixtures up to date")
    else:
        for p, data in files.items():
            p.write_bytes(data)
            print(f"wrote {p.relative_to(FIX.parents[1])} ({len(data)} bytes)")
