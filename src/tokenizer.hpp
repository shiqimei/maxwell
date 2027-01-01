#pragma once
// 100% Pure C++20 ByteLevel BPE Tokenizer for MiniCPM5-2B (reads HuggingFace tokenizer.json directly).
// Zero Python, zero external JSON/regex dependencies!

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mrl {

class BpeTokenizer {
 public:
  void load(const std::string& tokenizer_json_path) {
    init_byte_tables();
    std::ifstream ifs(tokenizer_json_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("BpeTokenizer: cannot open " + tokenizer_json_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();

    parse_added_tokens(src);
    parse_vocab(src);
    parse_merges(src);

    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }

  size_t vocab_size() const { return id_to_tok_.size(); }

  std::vector<int> encode(const std::string& text, bool add_bos = false) const {
    std::vector<int> out;
    if (add_bos) out.push_back(bos_id_);
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
      // Check longest-matching special token at pos
      int matched_id = -1;
      size_t matched_len = 0;
      if (text[pos] == '<') {
        for (const auto& [st, sid] : special_tokens_) {
          if (pos + st.size() <= n && text.compare(pos, st.size(), st) == 0) {
            matched_id = sid;
            matched_len = st.size();
            break;
          }
        }
      }
      if (matched_id >= 0) {
        out.push_back(matched_id);
        pos += matched_len;
        continue;
      }
      // Find next '<' that could start a special token
      size_t next_sp = n;
      size_t scan = pos;
      while (scan < n) {
        size_t lt = text.find('<', scan);
        if (lt == std::string::npos) break;
        bool is_sp = false;
        for (const auto& [st, _] : special_tokens_) {
          if (lt + st.size() <= n && text.compare(lt, st.size(), st) == 0) { is_sp = true; break; }
        }
        if (is_sp) { next_sp = lt; break; }
        scan = lt + 1;
      }
      encode_plain_segment(text.substr(pos, next_sp - pos), out);
      pos = next_sp;
    }
    return out;
  }

  std::string decode(const std::vector<int>& ids, bool skip_special = true) const {
    std::string raw;
    for (int id : ids) {
      if (id < 0 || static_cast<size_t>(id) >= id_to_tok_.size()) continue;
      if (skip_special && special_id_set_.count(id)) continue;
      const std::string& tok = id_to_tok_[id];
      if (special_id_set_.count(id)) {
        raw += tok;
      } else {
        decode_byte_level(tok, raw);
      }
    }
    return raw;
  }

  // Exact MiniCPM5-2B chat template (supports enable_thinking=true for Frontier Agentic RL!)
  std::vector<int> apply_chat_template(const std::string& sys_prompt, const std::string& user_prompt,
                                       bool enable_thinking = true) const {
    if (sys_prompt.empty()) return apply_user_only_template(user_prompt, enable_thinking);
    std::string tail = enable_thinking ? "<|im_start|>assistant\n<think>\n"
                                       : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::string s = "<s><|im_start|>system\n" + sys_prompt +
                    "<|im_end|>\n<|im_start|>user\n" + user_prompt +
                    "<|im_end|>\n" + tail;
    return encode(s, /*add_bos=*/false);
  }

  std::vector<int> apply_user_only_template(const std::string& user_prompt, bool enable_thinking = false) const {
    std::string tail = enable_thinking ? "<|im_start|>assistant\n<think>\n"
                                       : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::string s = "<s><|im_start|>user\n" + user_prompt + "<|im_end|>\n" + tail;
    return encode(s, /*add_bos=*/false);
  }

  std::vector<int> encode_user_turn_suffix(const std::string& user_content, bool enable_thinking = false) const {
    std::string tail = enable_thinking ? "<|im_start|>assistant\n<think>\n"
                                       : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::string s = "<|im_end|>\n<|im_start|>user\n" + user_content + "<|im_end|>\n" + tail;
    return encode(s, /*add_bos=*/false);
  }

  // Exact MiniCPM5-2B native <tool_response> multi-turn continuation (matches chat_template.jinja)
  std::vector<int> encode_tool_response_suffix(const std::string& tool_output, bool enable_thinking = true) const {
    std::string tail = enable_thinking ? "<|im_start|>assistant\n<think>\n"
                                       : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::string s = "<|im_end|>\n<|im_start|>user\n<tool_response>\n" + tool_output +
                    "\n</tool_response><|im_end|>\n" + tail;
    return encode(s, /*add_bos=*/false);
  }

 private:
  int bos_id_ = 0;
  std::array<std::string, 256> byte_to_utf8_;
  std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
  std::unordered_map<std::string, int> vocab_;
  std::vector<std::string> id_to_tok_;
  std::unordered_map<std::string, int> merge_rank_;
  std::vector<std::pair<std::string, int>> special_tokens_;
  std::unordered_set<int> special_id_set_;

  static std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
  }

  void init_byte_tables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
      uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
      byte_to_utf8_[b] = cp_to_utf8(cp);
      cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
  }

  void decode_byte_level(const std::string& tok, std::string& out) const {
    size_t i = 0, n = tok.size();
    while (i < n) {
      uint8_t c = static_cast<uint8_t>(tok[i]);
      uint32_t cp = 0;
      if (c < 0x80) { cp = c; i += 1; }
      else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
        cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3F);
        i += 2;
      } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
        cp = ((c & 0x0F) << 12) | ((static_cast<uint8_t>(tok[i + 1]) & 0x3F) << 6) |
             (static_cast<uint8_t>(tok[i + 2]) & 0x3F);
        i += 3;
      } else { i += 1; continue; }
      auto it = cp_to_byte_.find(cp);
      if (it != cp_to_byte_.end()) out.push_back(static_cast<char>(it->second));
    }
  }

  // Parse a JSON string literal starting at src[pos] == '"'
  static std::string parse_json_str(const std::string& src, size_t& pos) {
    if (pos >= src.size() || src[pos] != '"') throw std::runtime_error("Expected JSON string");
    pos++;
    std::string out;
    while (pos < src.size()) {
      char c = src[pos++];
      if (c == '"') return out;
      if (c != '\\') { out.push_back(c); continue; }
      if (pos >= src.size()) break;
      char e = src[pos++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (pos + 4 <= src.size()) {
            uint32_t cp = static_cast<uint32_t>(std::stoul(src.substr(pos, 4), nullptr, 16));
            pos += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() && src[pos] == '\\' && src[pos + 1] == 'u') {
              uint32_t lo = static_cast<uint32_t>(std::stoul(src.substr(pos + 2, 4), nullptr, 16));
              pos += 6;
              cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
            }
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
          }
          break;
        }
        default: out.push_back(e); break;
      }
    }
    return out;
  }

  static void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
  }

  static int parse_int(const std::string& s, size_t& p) {
    skip_ws(s, p);
    int sign = 1;
    if (p < s.size() && s[p] == '-') { sign = -1; p++; }
    int v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') { v = v * 10 + (s[p] - '0'); p++; }
    return sign * v;
  }

  void ensure_id_slot(int id, const std::string& tok) {
    if (id < 0) return;
    if (static_cast<size_t>(id) >= id_to_tok_.size()) id_to_tok_.resize(id + 1);
    id_to_tok_[id] = tok;
    vocab_[tok] = id;
  }

  void parse_added_tokens(const std::string& src) {
    size_t p = src.find("\"added_tokens\"");
    if (p == std::string::npos) return;
    p = src.find('[', p);
    if (p == std::string::npos) return;
    p++;
    while (p < src.size()) {
      skip_ws(src, p);
      if (src[p] == ']') break;
      if (src[p] == ',') { p++; continue; }
      if (src[p] != '{') { p++; continue; }
      size_t obj_end = src.find('}', p);
      if (obj_end == std::string::npos) break;
      std::string obj = src.substr(p, obj_end - p + 1);
      size_t ip = obj.find("\"id\"");
      size_t cp = obj.find("\"content\"");
      if (ip != std::string::npos && cp != std::string::npos) {
        size_t iv = obj.find(':', ip) + 1;
        int id = parse_int(obj, iv);
        size_t cv = obj.find('"', obj.find(':', cp) + 1);
        std::string content = parse_json_str(obj, cv);
        ensure_id_slot(id, content);
        special_tokens_.emplace_back(content, id);
        special_id_set_.insert(id);
        if (content == "<s>") bos_id_ = id;
      }
      p = obj_end + 1;
    }
  }

  void parse_vocab(const std::string& src) {
    size_t mp = src.find("\"model\"");
    if (mp == std::string::npos) throw std::runtime_error("BpeTokenizer: missing model section");
    size_t vp = src.find("\"vocab\"", mp);
    if (vp == std::string::npos) throw std::runtime_error("BpeTokenizer: missing vocab section");
    size_t p = src.find('{', vp);
    if (p == std::string::npos) throw std::runtime_error("BpeTokenizer: malformed vocab");
    p++;
    vocab_.reserve(140000);
    while (p < src.size()) {
      skip_ws(src, p);
      if (src[p] == '}') break;
      if (src[p] == ',') { p++; continue; }
      std::string tok = parse_json_str(src, p);
      skip_ws(src, p);
      if (p < src.size() && src[p] == ':') p++;
      int id = parse_int(src, p);
      ensure_id_slot(id, tok);
    }
  }

  void parse_merges(const std::string& src) {
    size_t mp = src.find("\"merges\"");
    if (mp == std::string::npos) return;
    size_t p = src.find('[', mp);
    if (p == std::string::npos) return;
    p++;
    merge_rank_.reserve(140000);
    int rank = 0;
    while (p < src.size()) {
      skip_ws(src, p);
      if (src[p] == ']') break;
      if (src[p] == ',') { p++; continue; }
      if (src[p] == '[') {
        p++;
        skip_ws(src, p);
        std::string a = parse_json_str(src, p);
        skip_ws(src, p);
        if (p < src.size() && src[p] == ',') p++;
        skip_ws(src, p);
        std::string b = parse_json_str(src, p);
        skip_ws(src, p);
        if (p < src.size() && src[p] == ']') p++;
        merge_rank_[a + "\x01" + b] = rank++;
      } else if (src[p] == '"') {
        std::string pair = parse_json_str(src, p);
        size_t sp = pair.find(' ');
        if (sp != std::string::npos) {
          merge_rank_[pair.substr(0, sp) + "\x01" + pair.substr(sp + 1)] = rank++;
        }
      } else {
        p++;
      }
    }
  }

  static bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
  static bool is_ascii_digit(unsigned char c) { return (c >= '0' && c <= '9'); }
  static bool is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

  // Pre-tokenizer matching MiniCPM5: \p{N}{1,3} + cl100k-style word/punct/newline chunks
  void encode_plain_segment(const std::string& seg, std::vector<int>& out) const {
    size_t i = 0, n = seg.size();
    while (i < n) {
      unsigned char c = static_cast<unsigned char>(seg[i]);
      size_t start = i;
      // 1. Digits in chunks of up to 3 (\p{N}{1,3})
      if (is_ascii_digit(c)) {
        size_t cnt = 0;
        while (i < n && is_ascii_digit(static_cast<unsigned char>(seg[i])) && cnt < 3) { i++; cnt++; }
      }
      // 2. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
      else if (c == '\'' && i + 1 < n && is_ascii_letter(static_cast<unsigned char>(seg[i + 1]))) {
        char nx = static_cast<char>(std::tolower(static_cast<unsigned char>(seg[i + 1])));
        if (nx == 's' || nx == 't' || nx == 'm' || nx == 'd') {
          i += 2;
        } else if (i + 2 < n && ((nx == 'r' && std::tolower(static_cast<unsigned char>(seg[i + 2])) == 'e') ||
                                 (nx == 'v' && std::tolower(static_cast<unsigned char>(seg[i + 2])) == 'e') ||
                                 (nx == 'l' && std::tolower(static_cast<unsigned char>(seg[i + 2])) == 'l'))) {
          i += 3;
        } else {
          i++;
          while (i < n && is_ascii_letter(static_cast<unsigned char>(seg[i]))) i++;
        }
      }
      // 3. Optional leading non-alnum (e.g. space) + letters
      else if (is_ascii_letter(c) || c >= 0x80 ||
               (c != '\r' && c != '\n' && i + 1 < n &&
                (is_ascii_letter(static_cast<unsigned char>(seg[i + 1])) || static_cast<unsigned char>(seg[i + 1]) >= 0x80))) {
        if (!is_ascii_letter(c) && c < 0x80) i++;
        while (i < n && (is_ascii_letter(static_cast<unsigned char>(seg[i])) || static_cast<unsigned char>(seg[i]) >= 0x80)) i++;
      }
      // 4. Newlines (with optional leading spaces)
      else if (c == '\r' || c == '\n') {
        while (i < n && (seg[i] == '\r' || seg[i] == '\n')) i++;
      }
      // 5. Spaces & tabs
      else if (is_ws(c)) {
        while (i < n && (seg[i] == ' ' || seg[i] == '\t' || seg[i] == '\v' || seg[i] == '\f')) i++;
        if (i < n && (seg[i] == '\r' || seg[i] == '\n')) {
          while (i < n && (seg[i] == '\r' || seg[i] == '\n')) i++;
        } else if (i - start > 1 && i < n && !is_ws(static_cast<unsigned char>(seg[i]))) {
          // Leave final space attached to next token (\s+(?!\S))
          i--;
        }
      }
      // 6. Punctuation run (with optional leading space)
      else {
        while (i < n && !is_ws(static_cast<unsigned char>(seg[i])) &&
               !is_ascii_letter(static_cast<unsigned char>(seg[i])) &&
               !is_ascii_digit(static_cast<unsigned char>(seg[i])) &&
               static_cast<unsigned char>(seg[i]) < 0x80) {
          i++;
        }
        while (i < n && (seg[i] == '\r' || seg[i] == '\n')) i++;
      }
      if (i == start) i++;  // Strict progress guarantee on any byte sequence
      bpe_encode_piece(seg, start, i, out);
    }
  }

  void bpe_encode_piece(const std::string& seg, size_t start, size_t end, std::vector<int>& out) const {
    if (start >= end) return;
    std::vector<std::string> syms;
    syms.reserve(end - start);
    for (size_t k = start; k < end; ++k) {
      syms.push_back(byte_to_utf8_[static_cast<uint8_t>(seg[k])]);
    }
    while (syms.size() > 1) {
      int best_rank = std::numeric_limits<int>::max();
      size_t best_idx = std::string::npos;
      for (size_t j = 0; j + 1 < syms.size(); ++j) {
        auto it = merge_rank_.find(syms[j] + "\x01" + syms[j + 1]);
        if (it != merge_rank_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_idx = j;
        }
      }
      if (best_idx == std::string::npos) break;
      syms[best_idx] += syms[best_idx + 1];
      syms.erase(syms.begin() + best_idx + 1);
    }
    for (const auto& s : syms) {
      auto it = vocab_.find(s);
      if (it != vocab_.end()) out.push_back(it->second);
    }
  }
};

}  // namespace mrl
