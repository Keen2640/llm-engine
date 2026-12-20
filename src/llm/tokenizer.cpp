#include "llm/tokenizer.h"

#include <algorithm>
#include <climits>

#include "llm/common.h"
#include "llm/gguf.h"

namespace llm {

// ---------------------------------------------------------------------------
// Unicode classes

namespace {
#include "llm/unicode_data.inc"

template <std::size_t N>
bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
  std::size_t lo = 0, hi = N;
  while (lo < hi) {  // binary search over sorted, disjoint ranges
    const std::size_t mid = (lo + hi) / 2;
    if (cp < r[mid][0]) hi = mid;
    else if (cp > r[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}
}  // namespace

bool is_letter(uint32_t cp) { return in_ranges(kLetterRanges, cp); }
bool is_number(uint32_t cp) { return in_ranges(kNumberRanges, cp); }
bool is_space(uint32_t cp) { return in_ranges(kSpaceRanges, cp); }

namespace {

// One decoded code point and the byte range it came from. Invalid UTF-8 bytes become
// single "code points" >= 0x110000 that belong to no class, so they still encode.
struct CodePoint {
  uint32_t cp;
  std::size_t begin, end;
};

std::vector<CodePoint> decode_utf8(const std::string& s) {
  std::vector<CodePoint> out;
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  const std::size_t n = s.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = p[i];
    std::size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
    uint32_t cp = 0;
    bool ok = len > 0 && i + len <= n;
    if (ok) {
      cp = len == 1 ? c : len == 2 ? (c & 0x1Fu) : len == 3 ? (c & 0x0Fu) : (c & 0x07u);
      for (std::size_t k = 1; k < len; ++k) {
        if ((p[i + k] & 0xC0) != 0x80) { ok = false; break; }
        cp = (cp << 6) | (p[i + k] & 0x3Fu);
      }
      static const uint32_t min_for_len[5] = {0, 0, 0x80, 0x800, 0x10000};
      ok = ok && cp >= min_for_len[len] && cp <= 0x10FFFF && !(cp >= 0xD800 && cp <= 0xDFFF);
    }
    if (!ok) {
      out.push_back({0x110000u + c, i, i + 1});  // invalid byte: its own unclassified unit
      ++i;
    } else {
      out.push_back({cp, i, i + len});
      i += len;
    }
  }
  return out;
}

bool is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }
// "other" = [^\s\p{L}\p{N}]
bool is_other(uint32_t cp) { return !is_space(cp) && !is_letter(cp) && !is_number(cp); }

bool ci_eq(uint32_t cp, char lower) {
  if (cp == static_cast<uint32_t>(lower) || cp == static_cast<uint32_t>(lower - 'a' + 'A')) return true;
  return lower == 's' && cp == 0x17F;  // LATIN SMALL LETTER LONG S case-folds to 's'
}

// Length (in code points) of the match of each alternative of the Qwen2 pattern at position i,
// or 0 if it doesn't match there. Alternatives are tried in order, as the regex engine does:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]*
//   | \s*[\r\n]+ | \s+(?!\S) | \s+
std::size_t match_at(const std::vector<CodePoint>& c, std::size_t i) {
  const std::size_t n = c.size();
  auto cp = [&](std::size_t k) { return k < n ? c[k].cp : 0xFFFFFFFFu; };

  // 1. contractions
  if (cp(i) == '\'') {
    static const char* suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const char* s : suffixes) {
      std::size_t k = 0;
      while (s[k] && ci_eq(cp(i + 1 + k), s[k])) ++k;
      if (!s[k]) return 1 + k;
    }
  }
  // 2. optional non-newline/letter/number prefix, then letters
  {
    std::size_t j = i;
    const uint32_t c0 = cp(i);
    if (i < n && !is_newline(c0) && !is_letter(c0) && !is_number(c0) && is_letter(cp(i + 1))) j = i + 1;
    if (is_letter(cp(j))) {
      while (j < n && is_letter(cp(j))) ++j;
      return j - i;
    }
  }
  // 3. a single number character
  if (i < n && is_number(cp(i))) return 1;
  // 4. optional space, then "other" characters, then any newlines
  {
    std::size_t j = i;
    if (cp(j) == ' ' && j + 1 < n && is_other(cp(j + 1))) ++j;
    if (j < n && is_other(cp(j))) {
      while (j < n && is_other(cp(j))) ++j;
      while (j < n && is_newline(cp(j))) ++j;
      return j - i;
    }
  }
  if (!(i < n && is_space(cp(i)))) return 0;  // cannot happen: every code point is L, N, space or other
  std::size_t end = i;  // end of the whitespace run
  while (end < n && is_space(cp(end))) ++end;
  // 5. \s*[\r\n]+ : backtracking makes this end at the end of the *last* newline run inside the whitespace
  for (std::size_t k = end; k > i; --k) {
    if (is_newline(cp(k - 1))) return k - i;
  }
  // 6. \s+(?!\S) : the whole run at end of text; otherwise all but its last character
  if (end == n) return end - i;
  if (end - i >= 2) return end - i - 1;
  // 7. \s+
  return end - i;
}

}  // namespace

std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) {
  const auto cps = decode_utf8(text);
  std::vector<std::string> words;
  std::size_t i = 0;
  while (i < cps.size()) {
    std::size_t len = match_at(cps, i);
    if (len == 0) len = 1;  // defensive: never loop forever
    words.push_back(text.substr(cps[i].begin, cps[i + len - 1].end - cps[i].begin));
    i += len;
  }
  return words;
}

// ---------------------------------------------------------------------------
// Loading

namespace {

std::string utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s += static_cast<char>(cp);
  } else if (cp < 0x800) {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    s += static_cast<char>(0xE0 | (cp >> 12));
    s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}

// GPT-2's map from bytes to printable code points: printable Latin-1 bytes map to themselves,
// the rest to 256, 257, ... in byte order.
void build_byte_map(std::string (&b2s)[256], std::unordered_map<std::string, uint8_t>& s2b) {
  auto printable = [](int b) { return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF); };
  uint32_t next = 256;
  for (int b = 0; b < 256; ++b) {
    const uint32_t cp = printable(b) ? static_cast<uint32_t>(b) : next++;
    b2s[b] = utf8(cp);
    s2b[b2s[b]] = static_cast<uint8_t>(b);
  }
}

}  // namespace

Tokenizer Tokenizer::from_gguf(const GGUFFile& f) {
  const std::string& model = f.get("tokenizer.ggml.model").as_string();
  LLM_CHECK(model == "gpt2", "unsupported tokenizer model '" + model + "' (expected byte-level BPE 'gpt2')");
  if (const GGUFValue* pre = f.find("tokenizer.ggml.pre")) {
    LLM_CHECK(pre->as_string() == "qwen2", "unsupported pre-tokenizer '" + pre->as_string() + "' (expected qwen2)");
  }
  Tokenizer t;
  build_byte_map(t.byte_to_sym_, t.sym_to_byte_);

  const GGUFValue& toks = f.get("tokenizer.ggml.tokens");
  LLM_CHECK(toks.type == GGUFType::ARRAY && toks.elem_type == GGUFType::STRING, "tokenizer.ggml.tokens must be strings");
  LLM_CHECK(toks.array.size() < static_cast<std::size_t>(INT32_MAX), "vocabulary too large");
  t.tokens_.reserve(toks.array.size());
  for (const auto& v : toks.array) t.tokens_.push_back(v.s);
  t.special_.assign(t.tokens_.size(), false);
  if (const GGUFValue* types = f.find("tokenizer.ggml.token_type")) {
    LLM_CHECK(types->array.size() == t.tokens_.size(), "token_type length != vocabulary size");
    for (std::size_t i = 0; i < t.tokens_.size(); ++i) {
      const int64_t ty = types->array[i].as_int();
      t.special_[i] = ty == 3 || ty == 4;  // CONTROL or USER_DEFINED: matched literally in the input
    }
  }
  for (std::size_t i = 0; i < t.tokens_.size(); ++i) {
    const auto id = static_cast<int32_t>(i);
    t.ids_.emplace(t.tokens_[i], id);  // first occurrence wins for duplicates
    if (t.special_[i]) t.special_ids_.push_back(id);
  }
  std::sort(t.special_ids_.begin(), t.special_ids_.end(),
            [&](int32_t a, int32_t b) { return t.tokens_[static_cast<std::size_t>(a)].size() > t.tokens_[static_cast<std::size_t>(b)].size(); });
  for (int b = 0; b < 256; ++b)
    LLM_CHECK(t.ids_.count(t.byte_to_sym_[b]), "vocabulary is missing the base token for byte " + std::to_string(b));

  const GGUFValue& merges = f.get("tokenizer.ggml.merges");
  for (std::size_t r = 0; r < merges.array.size(); ++r) {
    const std::string& m = merges.array[r].as_string();
    // "left right": a literal space can't occur inside a symbol (byte 0x20 maps to U+0120), so the first space separates them
    const std::size_t sp = m.find(' ');
    LLM_CHECK(sp != std::string::npos && sp > 0 && sp + 1 < m.size(), "malformed merge rule: " + m);
    t.merge_rank_.emplace(m.substr(0, sp) + '\x01' + m.substr(sp + 1), static_cast<int32_t>(r));
  }
  if (const GGUFValue* eos = f.find("tokenizer.ggml.eos_token_id")) t.eos_id_ = static_cast<int32_t>(eos->as_uint());
  return t;
}

const std::string& Tokenizer::token_text(int32_t id) const {
  LLM_CHECK(id >= 0 && static_cast<std::size_t>(id) < tokens_.size(), "token id out of range: " + std::to_string(id));
  return tokens_[static_cast<std::size_t>(id)];
}

// ---------------------------------------------------------------------------
// Encoding

void Tokenizer::encode_word(const std::string& word, std::vector<int32_t>& out) const {
  if (auto it = cache_.find(word); it != cache_.end()) {
    out.insert(out.end(), it->second.begin(), it->second.end());
    return;
  }
  std::vector<std::string> sym;
  sym.reserve(word.size());
  for (char ch : word) sym.push_back(byte_to_sym_[static_cast<unsigned char>(ch)]);
  // GPT-2 merge loop: find the lowest-ranked adjacent pair, merge every occurrence, repeat.
  while (sym.size() > 1) {
    int32_t best = INT32_MAX;
    for (std::size_t i = 0; i + 1 < sym.size(); ++i) {
      auto it = merge_rank_.find(sym[i] + '\x01' + sym[i + 1]);
      if (it != merge_rank_.end() && it->second < best) best = it->second;
    }
    if (best == INT32_MAX) break;
    std::vector<std::string> next;
    next.reserve(sym.size());
    for (std::size_t i = 0; i < sym.size(); ++i) {
      if (i + 1 < sym.size()) {
        auto it = merge_rank_.find(sym[i] + '\x01' + sym[i + 1]);
        if (it != merge_rank_.end() && it->second == best) {
          next.push_back(sym[i] + sym[i + 1]);
          ++i;
          continue;
        }
      }
      next.push_back(sym[i]);
    }
    sym.swap(next);
  }
  std::vector<int32_t> ids;
  for (const auto& s : sym) {
    auto it = ids_.find(s);
    LLM_CHECK(it != ids_.end(), "merged symbol is not in the vocabulary");  // only with an inconsistent vocab
    ids.push_back(it->second);
  }
  out.insert(out.end(), ids.begin(), ids.end());
  if (cache_.size() < 100000) cache_.emplace(word, std::move(ids));
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
  std::vector<int32_t> out;
  std::size_t pos = 0, piece = 0;
  auto flush = [&](std::size_t end) {
    if (end > piece)
      for (const auto& w : pre_tokenize(text.substr(piece, end - piece))) encode_word(w, out);
  };
  while (pos < text.size()) {
    int32_t hit = -1;
    for (int32_t id : special_ids_) {  // longest special token first
      const std::string& s = tokens_[static_cast<std::size_t>(id)];
      if (!s.empty() && text.compare(pos, s.size(), s) == 0) { hit = id; break; }
    }
    if (hit >= 0) {
      flush(pos);
      out.push_back(hit);
      pos += tokens_[static_cast<std::size_t>(hit)].size();
      piece = pos;
    } else {
      ++pos;
    }
  }
  flush(text.size());
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t id : ids) {
    const std::string& t = token_text(id);
    if (special_[static_cast<std::size_t>(id)]) {
      out += t;
      continue;
    }
    std::size_t i = 0;
    while (i < t.size()) {  // each symbol is one UTF-8 encoded code point
      const auto c = static_cast<unsigned char>(t[i]);
      const std::size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : 3;
      auto it = sym_to_byte_.find(t.substr(i, len));
      LLM_CHECK(it != sym_to_byte_.end(), "token " + std::to_string(id) + " has a non byte-level symbol");
      out += static_cast<char>(it->second);
      i += len;
    }
  }
  return out;
}

}  // namespace llm
