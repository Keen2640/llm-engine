"""Reference byte-level BPE tokenizer (Qwen2 style) and fixtures for the C++ tokenizer tests.

Writes:
  tests/fixtures/tokenizer.gguf        a tokenizer-only GGUF file with the same metadata keys as a
                                       real Qwen2 GGUF (tokenizer.ggml.model = "gpt2", .pre = "qwen2",
                                       .tokens, .token_type, .merges, special token ids)
  tests/fixtures/tokenizer_cases.txt   one case per line: hex(UTF-8 text) <TAB> space-separated ids
  tests/fixtures/pretokenize_cases.txt one case per line: hex(text) <TAB> comma-separated hex(pieces);
                                       checked separately because different splits can give equal ids
  src/llm/unicode_data.inc             code-point ranges for \\p{L}, \\p{N} and \\s, taken from the same
                                       `regex` engine the reference pre-tokenizer uses

The vocabulary is a small BPE (400 merges) trained here on a fixed corpus, so the tests run
offline; the algorithm is the one GPT-2 / Qwen2 use: byte -> unicode mapping, regex
pre-tokenization, then repeatedly merging the lowest-ranked adjacent pair.

    python3 tests/ref/gen_tokenizer.py            # regenerate everything
    python3 tests/ref/gen_tokenizer.py --check    # verify committed files match
"""

import argparse
import struct
import sys
from collections import Counter
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures"
INC = ROOT / "src" / "llm" / "unicode_data.inc"

# Qwen2's pre-tokenizer pattern (tokenizer.json, "Split" pre-tokenizer)
PAT = regex.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
N_MERGES = 400


def bytes_to_unicode():
    """GPT-2's reversible byte -> printable unicode character map."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()

CORPUS = """
The quick brown fox jumps over the lazy dog. It's 2026, and they'll say we've tested what's here.
Tokenizers split text into pieces; byte-level BPE never fails on unknown characters.
I'm writing an inference engine in C++17: GGUF loading, RMSNorm, RoPE, softmax and SwiGLU.
Numbers like 12345 and 3.14159 are split digit by digit. Prices: $19.99, €5, ¥300.
Whitespace matters:    four spaces, a tab\there, and line breaks
like this one.\r\nWindows line endings too.
多语言文本也需要正确处理。日本語のテキストも。한국어 문장도 있습니다.
नमस्ते दुनिया. مرحبا بالعالم. Привет, мир! Γειά σου κόσμε.
Emoji are bytes too: 🚀🔥👍🏽 and café, naïve, résumé.
def forward(x): return rms_norm(x) * weight  # code is text as well
""" * 3


def pretokenize(text):
    return PAT.findall(text)


def train(corpus):
    words = Counter("".join(B2U[b] for b in piece.encode("utf-8")) for piece in pretokenize(corpus))
    splits = {w: list(w) for w in words}
    merges = []
    for _ in range(N_MERGES):
        pairs = Counter()
        for w, f in words.items():
            s = splits[w]
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], [-ord(c) for c in kv[0][0] + "\x00" + kv[0][1]]))[0]
        merges.append(best)
        for w in words:
            s, out, i = splits[w], [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best:
                    out.append(s[i] + s[i + 1]); i += 2
                else:
                    out.append(s[i]); i += 1
            splits[w] = out
    return merges


def build_vocab(merges):
    tokens = [B2U[b] for b in range(256)]
    for a, b in merges:
        if a + b not in tokens:
            tokens.append(a + b)
    types = [1] * len(tokens)  # 1 = normal
    for s in SPECIALS:
        tokens.append(s)
        types.append(3)  # 3 = control
    return tokens, types


class Ref:
    def __init__(self, tokens, merges):
        self.ids = {t: i for i, t in enumerate(tokens)}
        self.ranks = {m: r for r, m in enumerate(merges)}

    def bpe(self, word):
        s = list(word)
        while len(s) > 1:
            pairs = [(self.ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(s, s[1:]))]
            r, _ = min(pairs)
            if r == 1 << 30:
                break
            a, b = next(p for p in zip(s, s[1:]) if self.ranks.get(p) == r)
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(s[i]); i += 1
            s = out
        return [self.ids[x] for x in s]

    def encode(self, text):
        out = []
        for part in regex.split("(" + "|".join(regex.escape(s) for s in SPECIALS) + ")", text):
            if not part:
                continue
            if part in SPECIALS:
                out.append(self.ids[part])
                continue
            for piece in pretokenize(part):
                out += self.bpe("".join(B2U[b] for b in piece.encode("utf-8")))
        return out


CASES = [
    "Hello world", "The quick brown fox jumps over the lazy dog.", "",
    "it's I'LL they'Re we'VE she'd 'm", "don't", "ſ'ſ 'ſ",
    "x'ſt y'St z'st",       # long s case-folds to s, so "'ſ" is a contraction and splits from "t"
    "12345", "3.14159", "$19.99 and €5", "x2y3",
    "a  b   c", "trailing spaces   ", "   leading", "tab\tseparated\t\tvalues", "\t\n",
    "line one\nline two\n\n\nthree", "crlf\r\nline", "space before newline  \n  next",
    "多语言文本也需要正确处理。", "한국어 문장도", "नमस्ते दुनिया", "مرحبا بالعالم", "Привет, мир!",
    "🚀🔥👍🏽 emoji", "café naïve résumé", "e\u0301 combining accent", "non\u00a0breaking\u3000space",
    "def forward(x): return rms_norm(x) * weight",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>",
    "unseen words: zygote quixotic xylophone", "!!!???...,,,", "\x00\x01 control bytes",
]


def unicode_ranges():
    """Code-point ranges per class, straight from the regex engine used by the reference."""
    classes = {"LETTER": regex.compile(r"\p{L}"), "NUMBER": regex.compile(r"\p{N}"), "SPACE": regex.compile(r"\s")}
    out = {}
    for name, rx in classes.items():
        ranges, start = [], None
        for cp in range(0x110000 + 1):
            hit = cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF) and rx.match(chr(cp)) is not None
            if hit and start is None:
                start = cp
            elif not hit and start is not None:
                ranges.append((start, cp - 1)); start = None
        out[name] = ranges
    return out


def write_inc():
    lines = ["// Generated by tests/ref/gen_tokenizer.py from the Python `regex` module. Do not edit.",
             f"// regex {regex.__version__}: \\p{{L}}, \\p{{N}} and \\s as code-point ranges [lo, hi].", ""]
    for name, ranges in unicode_ranges().items():
        lines.append(f"static const uint32_t k{name.title()}Ranges[][2] = {{")
        for i in range(0, len(ranges), 6):
            lines.append("    " + " ".join(f"{{0x{a:X}, 0x{b:X}}}," for a, b in ranges[i:i + 6]))
        lines.append("};")
        lines.append("")
    return "\n".join(lines)


def gguf(tokens, types, merges):
    w = bytearray(struct.pack("<IIQQ", 0x46554747, 3, 0, 7))
    def s(x):
        b = x.encode("utf-8"); w.extend(struct.pack("<Q", len(b)) + b)
    def kv_str(k, v): s(k); w.extend(struct.pack("<I", 8)); s(v)
    def kv_u32(k, v): s(k); w.extend(struct.pack("<II", 4, v))
    def kv_str_arr(k, arr):
        s(k); w.extend(struct.pack("<IIQ", 9, 8, len(arr)))
        for x in arr: s(x)
    def kv_i32_arr(k, arr):
        s(k); w.extend(struct.pack("<IIQ", 9, 5, len(arr)) + struct.pack(f"<{len(arr)}i", *arr))
    kv_str("tokenizer.ggml.model", "gpt2")
    kv_str("tokenizer.ggml.pre", "qwen2")
    kv_str_arr("tokenizer.ggml.tokens", tokens)
    kv_i32_arr("tokenizer.ggml.token_type", types)
    kv_str_arr("tokenizer.ggml.merges", [f"{a} {b}" for a, b in merges])
    kv_u32("tokenizer.ggml.eos_token_id", tokens.index("<|im_end|>"))
    kv_u32("tokenizer.ggml.padding_token_id", tokens.index("<|endoftext|>"))
    return bytes(w)


def build():
    merges = train(CORPUS)
    tokens, types = build_vocab(merges)
    ref = Ref(tokens, merges)
    cases = []
    for c in CASES:
        ids = ref.encode(c)
        dec = bytes(b for i in ids for b in (tokens[i].encode() if types[i] == 3 else
                                              bytes({v: k for k, v in B2U.items()}[ch] for ch in tokens[i])))
        assert dec.decode("utf-8") == c, f"reference round trip failed for {c!r}"
        cases.append(f"{c.encode('utf-8').hex()}\t{' '.join(map(str, ids))}")
    pre = []
    for c in CASES:
        for part in regex.split("(" + "|".join(regex.escape(x) for x in SPECIALS) + ")", c):
            if part and part not in SPECIALS:
                pre.append(f"{part.encode('utf-8').hex()}\t{','.join(p.encode('utf-8').hex() for p in pretokenize(part))}")
    return {
        FIX / "pretokenize_cases.txt": ("\n".join(pre) + "\n").encode(),
        FIX / "tokenizer.gguf": gguf(tokens, types, merges),
        FIX / "tokenizer_cases.txt": ("\n".join(cases) + "\n").encode(),
        INC: (write_inc() + "\n").encode(),
    }, len(tokens), len(merges)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files, n_tok, n_merge = build()
    if args.check:
        bad = [str(p.relative_to(ROOT)) for p, data in files.items() if not p.exists() or p.read_bytes() != data]
        if bad:
            sys.exit(f"out of date (rerun tests/ref/gen_tokenizer.py): {bad}")
        print(f"tokenizer fixtures up to date ({n_tok} tokens, {n_merge} merges, {len(CASES)} cases)")
    else:
        for p, data in files.items():
            p.write_bytes(data)
            print(f"wrote {p.relative_to(ROOT)} ({len(data)} bytes)")
        print(f"{n_tok} tokens, {n_merge} merges, {len(CASES)} cases")
