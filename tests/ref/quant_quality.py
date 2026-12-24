"""How much quantization changes the model's predictions, on real text.

Takes `llm dump` outputs for the same text from the float32 engine and from quantized runs
(--quant q8_0 / q4_0) and reports, over every position of the text:
  * perplexity of the text itself (teacher forcing: how well each version predicts the next token)
  * mean KL divergence KL(p_float32 || p_quant) of the next-token distributions
  * top-1 agreement: how often the quantized model's most likely next token is the float32 one

    llm dump model.gguf "$(cat text.txt)" f32.bin 0
    llm dump model.gguf "$(cat text.txt)" q8.bin 0 --quant q8_0
    python3 tests/ref/quant_quality.py f32.bin q8.bin [q4.bin ...] [--json out.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_ops  # noqa: E402  (LTF1 reader)


def log_softmax(z):
    z = z.astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="float32 dump")
    ap.add_argument("quant", nargs="+", help="quantized dumps")
    ap.add_argument("--json")
    args = ap.parse_args()
    base = gen_ops.decode(Path(args.base).read_bytes())
    ids = base["prompt"].astype(int)
    lp0 = log_softmax(base["logits"])[:-1]  # position t predicts token t+1
    nxt = ids[1:]
    ppl = lambda lp: float(np.exp(-lp[np.arange(len(nxt)), nxt].mean()))  # noqa: E731
    rows = [dict(name=Path(args.base).stem, perplexity=ppl(lp0), kl=0.0, top1_agree=1.0)]
    for path in args.quant:
        q = gen_ops.decode(Path(path).read_bytes())
        assert (q["prompt"].astype(int) == ids).all(), f"{path} is for a different text"
        lp = log_softmax(q["logits"])[:-1]
        kl = float((np.exp(lp0) * (lp0 - lp)).sum(-1).mean())
        agree = float((lp.argmax(-1) == lp0.argmax(-1)).mean())
        rows.append(dict(name=Path(path).stem, perplexity=ppl(lp), kl=kl, top1_agree=agree))
    print(f"{len(ids)} tokens of text, {len(nxt)} predictions")
    print(f"{'weights':<10} {'perplexity':>10} {'KL vs f32':>10} {'top-1 = f32':>12}")
    for r in rows:
        print(f"{r['name']:<10} {r['perplexity']:>10.3f} {r['kl']:>10.4f} {100 * r['top1_agree']:>11.1f}%")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(tokens=int(len(ids)), runs=rows), indent=1) + "\n")


if __name__ == "__main__":
    main()
