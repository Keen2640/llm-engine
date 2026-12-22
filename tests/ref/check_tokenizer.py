"""Check the engine's tokenizer against Hugging Face's `tokenizers` library on a real vocabulary.

Encodes every line of a corpus with both: `llm tokenize model.gguf <text>` (vocabulary and merges
read from the GGUF file) and the Rust `tokenizers` library loading the checkpoint's own
tokenizer.json. Ids must match exactly, and decoding must give back the input.

    pip install tokenizers==0.22.1
    python3 tests/ref/check_tokenizer.py build/rel/llm model.gguf <hf_dir>/tokenizer.json [corpus.txt]

Without a corpus file it uses the built-in one below (one case per entry; "\\n" means a newline).
"""

import subprocess
import sys

CASES = [
    "Hello world",
    "The capital of France is",
    "  leading spaces, trailing spaces   ",
    "tabs\tand\nnewlines\n\n\nand\r\nCRLF",
    "numbers 1 12 123 1234 12345 3.14159 -42 1e10 0x1F",
    "I'm you're he's we'll they'd don't CAN'T",
    "e-mail: someone@example.com, url: https://example.com/a?b=c&d=e#f",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "for (int i = 0; i < n; ++i) { sum += a[i] * b[i]; }",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n",
    "<|endoftext|><|fim_prefix|>x<|fim_suffix|>y<|fim_middle|>",
    "人工智能是计算机科学的一个分支。",
    "日本語のテキスト、カタカナとひらがな。",
    "한국어 문장입니다.",
    "Ελληνικά και русский текст и عربى",
    "emoji: 🙂👍🏽🇺🇸 👨‍👩‍👧 ✅",
    "accents: naïve café résumé Zürich ſ ß ﬁ",
    "math: ∑ x² ≤ ∞, α→β, ½ ⅓",
    "zero\u200bwidth\u00a0nbsp\u2003em-space",
    "!!!??? ... --- *** ### $$$ %%% ^^^",
    "    \n    \n\t\t\n",
    "a" * 300,
    "The quick brown fox jumps over the lazy dog. " * 8,
    "ERCOT's real-time price hit $5,000/MWh at 7:45 p.m. on Aug. 10, 2023.",
    "mixedCase camelCase snake_case kebab-case SCREAMING_CASE",
    "C:\\Users\\name\\file.txt and /usr/local/bin/llm --flag=value",
    '{"key": [1, 2, {"nested": true}], "s": "a\\"b"}',
    "Ṫḧïṡ ïṡ ẅëïṙḋ ṫëẍṫ",
    "",
]


def engine_ids(llm, model, text):
    out = subprocess.run([llm, "tokenize", model, text], capture_output=True)
    lines = out.stdout.decode("utf-8", "replace").splitlines()  # a piece can be part of a UTF-8 character
    n = int(lines[0].split()[0])
    ids = [int(line.split()[0]) for line in lines[1 : 1 + n]]
    return ids, out.returncode == 0  # the CLI exits non-zero if decode(encode(text)) != text


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    from tokenizers import Tokenizer

    llm, model, tok_json = sys.argv[1:4]
    cases = CASES
    if len(sys.argv) == 5:
        cases = [line.replace("\\n", "\n") for line in open(sys.argv[4], encoding="utf-8").read().splitlines()]
    hf = Tokenizer.from_file(tok_json)
    bad, n_tokens = 0, 0
    for text in cases:
        want = hf.encode(text, add_special_tokens=False).ids
        got, roundtrip = engine_ids(llm, model, text)
        n_tokens += len(want)
        if got != want or not roundtrip:
            bad += 1
            print(f"MISMATCH {text[:60]!r}\n  engine: {got[:24]}\n  hf:     {want[:24]}  round trip ok: {roundtrip}")
    print(f"{len(cases) - bad}/{len(cases)} texts identical ({n_tokens} tokens)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
