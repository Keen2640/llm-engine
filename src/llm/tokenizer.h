// Byte-level BPE tokenizer, Qwen2 / GPT-2 style, loaded from GGUF metadata.
//
//   text --split on special tokens--> pieces
//        --pre-tokenize (Qwen2 regex, hand-written scanner)--> words
//        --bytes to printable unicode (GPT-2 map)--> symbols
//        --merge the lowest-ranked adjacent pair until none applies--> token ids
//
// Byte-level means every possible input, even invalid UTF-8, encodes: each of the
// 256 bytes is a base token. decode() reverses the mapping exactly.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llm {

class GGUFFile;

// Unicode classes used by the pre-tokenizer (tables generated from the reference regex engine).
bool is_letter(uint32_t cp);
bool is_number(uint32_t cp);
bool is_space(uint32_t cp);

class Tokenizer {
 public:
  static Tokenizer from_gguf(const GGUFFile& f);

  std::vector<int32_t> encode(const std::string& text) const;
  std::string decode(const std::vector<int32_t>& ids) const;

  std::size_t vocab_size() const { return tokens_.size(); }
  const std::string& token_text(int32_t id) const;
  int32_t eos_id() const { return eos_id_; }

  // Pre-tokenizer on its own (exposed for tests): the Qwen2 split of `text` into words.
  static std::vector<std::string> pre_tokenize(const std::string& text);

 private:
  void encode_word(const std::string& word, std::vector<int32_t>& out) const;

  std::vector<std::string> tokens_;            // as stored: byte-level unicode strings, or special text
  std::vector<bool> special_;                  // control / user-defined tokens matched literally
  std::unordered_map<std::string, int32_t> ids_;
  std::unordered_map<std::string, int32_t> merge_rank_;  // key: left + '\x01' + right
  std::vector<int32_t> special_ids_;           // longest first, for literal matching
  std::string byte_to_sym_[256];               // byte -> its unicode symbol (UTF-8)
  std::unordered_map<std::string, uint8_t> sym_to_byte_;
  int32_t eos_id_ = -1;
  mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;
};

}  // namespace llm
