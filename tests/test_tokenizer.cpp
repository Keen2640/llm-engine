// Tokenizer vs the Python reference (tests/ref/gen_tokenizer.py): same vocabulary (loaded
// from a GGUF file through our reader), same ids for every case, exact round trips.
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gguf_writer.h"
#include "llm/gguf.h"
#include "llm/tokenizer.h"
#include "test.h"

namespace {

const llm::GGUFFile& vocab_file() {
  static const llm::GGUFFile f = llm::GGUFFile::open(std::string(LLM_FIXTURES_DIR) + "/tokenizer.gguf");
  return f;
}
const llm::Tokenizer& tok() {
  static const llm::Tokenizer t = llm::Tokenizer::from_gguf(vocab_file());
  return t;
}

std::string from_hex(const std::string& h) {
  std::string out;
  for (std::size_t i = 0; i + 1 < h.size(); i += 2) out += static_cast<char>(std::stoi(h.substr(i, 2), nullptr, 16));
  return out;
}

struct Case {
  std::string text;
  std::vector<int32_t> ids;
};

std::vector<Case> cases() {
  std::ifstream f(std::string(LLM_FIXTURES_DIR) + "/tokenizer_cases.txt");
  std::vector<Case> out;
  std::string line;
  while (std::getline(f, line)) {
    const auto tab = line.find('\t');
    Case c{from_hex(line.substr(0, tab)), {}};
    std::istringstream ids(line.substr(tab + 1));
    for (int32_t id; ids >> id;) c.ids.push_back(id);
    out.push_back(std::move(c));
  }
  return out;
}

std::string join(const std::vector<int32_t>& v) {
  std::string s;
  for (auto x : v) s += std::to_string(x) + " ";
  return s;
}

}  // namespace

TEST(tokenizer_loads_from_gguf) {
  EXPECT_EQ(tok().vocab_size(), std::size_t{659});  // 256 bytes + 400 merges + 3 specials
  EXPECT_EQ(tok().token_text(tok().eos_id()), std::string("<|im_end|>"));
  EXPECT_THROW(tok().token_text(659), llm::Error);
}

TEST(tokenizer_matches_reference_on_every_case) {
  const auto all = cases();
  EXPECT_EQ(all.size(), std::size_t{33});
  int mismatches = 0;
  for (const auto& c : all) {
    const auto got = tok().encode(c.text);
    if (got != c.ids) {
      ++mismatches;
      std::cerr << "  mismatch for \"" << c.text << "\"\n    want " << join(c.ids) << "\n    got  " << join(got) << "\n";
    }
  }
  EXPECT_EQ(mismatches, 0);
}

TEST(tokenizer_round_trips_exactly) {
  for (const auto& c : cases()) EXPECT_EQ(tok().decode(tok().encode(c.text)), c.text);
  // invalid UTF-8 still encodes (every byte is a token) and decodes back to the same bytes
  const std::string junk = std::string("\xff\xfe ok \xc3", 6) + std::string("\xe2\x82", 2) + "\x80";
  EXPECT_EQ(tok().decode(tok().encode(junk)), junk);
}

TEST(tokenizer_special_tokens_are_atomic) {
  const auto ids = tok().encode("<|im_start|>user\nHi<|im_end|>");
  EXPECT_EQ(tok().token_text(ids.front()), std::string("<|im_start|>"));
  EXPECT_EQ(tok().token_text(ids.back()), std::string("<|im_end|>"));
  // a broken special token is just text
  const auto plain = tok().encode("<|im_sta");
  for (auto id : plain) EXPECT_TRUE(tok().token_text(id) != "<|im_start|>");
}

TEST(pre_tokenizer_splits) {
  using V = std::vector<std::string>;
  auto pt = llm::Tokenizer::pre_tokenize;
  EXPECT_TRUE(pt("Hello world") == (V{"Hello", " world"}));
  EXPECT_TRUE(pt("a  b") == (V{"a", " ", " b"}));          // \s+(?!\S) leaves one space for the next word
  EXPECT_TRUE(pt("end   ") == (V{"end", "   "}));           // trailing whitespace stays together
  EXPECT_TRUE(pt("x \n\n y") == (V{"x", " \n\n", " y"}));   // \s*[\r\n]+ ends at the last newline
  EXPECT_TRUE(pt("12345") == (V{"1", "2", "3", "4", "5"})); // digits one by one
  EXPECT_TRUE(pt("it's I'LL") == (V{"it", "'s", " I", "'LL"}));
  EXPECT_TRUE(pt("hi!!\n") == (V{"hi", "!!\n"}));          // punctuation swallows following newlines
  EXPECT_TRUE(pt("x'\xC5\xBFt") == (V{"x", "'\xC5\xBF", "t"}));  // long s folds to s: "'ſ" is a contraction
  EXPECT_TRUE(pt("") == V{});
}

TEST(pre_tokenizer_matches_reference_regex_on_every_case) {
  // Compared on their own: two different splits can still produce identical ids with a small vocabulary.
  std::ifstream f(std::string(LLM_FIXTURES_DIR) + "/pretokenize_cases.txt");
  int n = 0, mismatches = 0;
  for (std::string line; std::getline(f, line); ++n) {
    const auto tab = line.find('\t');
    std::vector<std::string> want;
    std::istringstream pieces(line.substr(tab + 1));
    for (std::string p; std::getline(pieces, p, ',');) want.push_back(from_hex(p));
    const auto text = from_hex(line.substr(0, tab));
    if (llm::Tokenizer::pre_tokenize(text) != want) {
      ++mismatches;
      std::cerr << "  pre-tokenize mismatch for \"" << text << "\"\n";
    }
  }
  EXPECT_TRUE(n >= 33);
  EXPECT_EQ(mismatches, 0);
}

TEST(unicode_classes) {
  EXPECT_TRUE(llm::is_letter('a') && llm::is_letter(0x4E2D) && llm::is_letter(0x17F));  // a, 中, ſ
  EXPECT_TRUE(!llm::is_letter('1') && !llm::is_letter(0x301));                           // digit, combining accent
  EXPECT_TRUE(llm::is_number('7') && llm::is_number(0x0967) && llm::is_number(0x2163));  // 7, Devanagari 1, Roman IV
  EXPECT_TRUE(llm::is_space(' ') && llm::is_space('\t') && llm::is_space(0xA0) && llm::is_space(0x3000));
  EXPECT_TRUE(!llm::is_space('x') && !llm::is_space(0x200B));                            // zero-width space isn't \s
}

TEST(tokenizer_rejects_unsupported_files) {
  testgguf::Writer w;
  w.header(0, 3);
  w.kv_str("tokenizer.ggml.model", "llama");  // SentencePiece, not byte-level BPE
  w.kv_str_array("tokenizer.ggml.tokens", {"a"});
  w.kv_str_array("tokenizer.ggml.merges", {});
  const auto f = llm::GGUFFile::parse(w.buf.data(), w.buf.size());
  EXPECT_THROW(llm::Tokenizer::from_gguf(f), llm::Error);

  testgguf::Writer missing_bytes;  // gpt2 model but the 256 byte tokens are absent
  missing_bytes.header(0, 3);
  missing_bytes.kv_str("tokenizer.ggml.model", "gpt2");
  missing_bytes.kv_str_array("tokenizer.ggml.tokens", {"a", "b"});
  missing_bytes.kv_str_array("tokenizer.ggml.merges", {});
  const auto g = llm::GGUFFile::parse(missing_bytes.buf.data(), missing_bytes.buf.size());
  EXPECT_THROW(llm::Tokenizer::from_gguf(g), llm::Error);
}
