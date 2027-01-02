#pragma once
// 100% Pure C++20 OpenAI Responses API (`/v1/responses`) + Chat Completions (`/v1/chat/completions`) Server
// Features:
//   - Full OpenAI Responses RFC SSE events (`response.created`, `response.output_item.added`,
//     `response.function_call_arguments.delta/done`, `response.output_text.delta/done`, `response.completed`)
//   - Stateful `previous_response_id` multi-turn history cache
//   - Automatic Pi Agent System Prompt KV Cache Pre-Warming (`PREFIX_WARM` + `GEN_PREFIX`, 5-10x faster TTFT!)
//   - HTTP `Transfer-Encoding: chunked` & `Content-Length` support for Node/Bun/Pi `fetch()`

#include <cctype>
#include <cstdlib>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "raas_sandbox.hpp"
#include "raas_service.hpp"
#include "tokenizer.hpp"

namespace mrl::raas {

namespace http_json {

inline std::string escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 16);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

inline std::string parse_str_at(const std::string& s, size_t& pos) {
  if (pos >= s.size() || s[pos] != '"') return "";
  pos++;
  std::string out;
  while (pos < s.size()) {
    char c = s[pos++];
    if (c == '"') return out;
    if (c != '\\') { out.push_back(c); continue; }
    if (pos >= s.size()) break;
    char e = s[pos++];
    switch (e) {
      case '"': out.push_back('"'); break;
      case '\\': out.push_back('\\'); break;
      case '/': out.push_back('/'); break;
      case 'n': out.push_back('\n'); break;
      case 'r': out.push_back('\r'); break;
      case 't': out.push_back('\t'); break;
      default: out.push_back(e); break;
    }
  }
  return out;
}

inline std::string extract_str_field(const std::string& obj, const std::string& key, size_t from = 0) {
  std::string pat = "\"" + key + "\"";
  size_t p = obj.find(pat, from);
  if (p == std::string::npos) return "";
  p = obj.find(':', p + pat.size());
  if (p == std::string::npos) return "";
  p++;
  while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) p++;
  if (p < obj.size() && obj[p] == '"') return parse_str_at(obj, p);
  // Handle array-of-parts content: [{"type":"input_text","text":"..."}]
  if (p < obj.size() && obj[p] == '[') {
    size_t tp = obj.find("\"text\"", p);
    if (tp != std::string::npos) return extract_str_field(obj, "text", tp);
  }
  return "";
}

struct ChatMsg {
  std::string role;
  std::string content;
};

// Parse an array of JSON objects at `"key": [ {...}, ... ]`
inline std::vector<std::string> extract_obj_array(const std::string& body, const std::string& key) {
  std::vector<std::string> objs;
  size_t mp = body.find("\"" + key + "\"");
  if (mp == std::string::npos) return objs;
  size_t col = body.find(':', mp + key.size() + 2);
  if (col == std::string::npos) return objs;
  size_t p = col + 1;
  while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) p++;
  if (p >= body.size() || body[p] != '[') return objs;
  p++;
  while (p < body.size()) {
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) p++;
    if (p >= body.size() || body[p] == ']') break;
    if (body[p] != '{') { p++; continue; }
    int depth = 0;
    bool in_str = false;
    size_t start = p;
    while (p < body.size()) {
      char c = body[p++];
      if (in_str) {
        if (c == '\\' && p < body.size()) p++;
        else if (c == '"') in_str = false;
      } else {
        if (c == '"') in_str = true;
        else if (c == '{') depth++;
        else if (c == '}') { if (--depth == 0) break; }
      }
    }
    objs.push_back(body.substr(start, p - start));
  }
  return objs;
}

inline std::vector<ChatMsg> parse_chat_messages(const std::string& body) {
  std::vector<ChatMsg> msgs;
  for (const auto& obj : extract_obj_array(body, "messages")) {
    ChatMsg m;
    m.role = extract_str_field(obj, "role");
    m.content = extract_str_field(obj, "content");
    if (!m.role.empty()) msgs.push_back(std::move(m));
  }
  return msgs;
}

// Parse OpenAI Responses API `instructions` + `input` (string OR array of message / function_call / function_call_output)
inline std::vector<ChatMsg> parse_responses_input(const std::string& body) {
  std::vector<ChatMsg> msgs;
  std::string instr = extract_str_field(body, "instructions");
  if (!instr.empty()) msgs.push_back({"system", instr});

  auto objs = extract_obj_array(body, "input");
  if (!objs.empty()) {
    for (const auto& obj : objs) {
      std::string type = extract_str_field(obj, "type");
      if (type == "function_call_output") {
        std::string out = extract_str_field(obj, "output");
        msgs.push_back({"tool", out});
      } else if (type == "function_call") {
        std::string name = extract_str_field(obj, "name");
        std::string args = extract_str_field(obj, "arguments");
        msgs.push_back({"assistant", "<tool_call>\n{\"name\": \"" + name + "\", \"arguments\": " + (args.empty() ? "{}" : args) + "}\n</tool_call>"});
      } else {
        std::string role = extract_str_field(obj, "role");
        std::string content = extract_str_field(obj, "content");
        if (role == "developer") role = "system";
        if (!role.empty() && !content.empty()) msgs.push_back({role, content});
      }
    }
  } else {
    std::string inp_str = extract_str_field(body, "input");
    if (!inp_str.empty()) msgs.push_back({"user", inp_str});
  }
  return msgs;
}

struct ParsedToolCall {
  std::string name;
  std::string args_json;
};

inline bool parse_tool_call(const std::string& raw_reply, ParsedToolCall& tc, std::string& clean_text) {
  // 1. MiniCPM5 native XML/CDATA tool call: <tool_call>...name="bash">...name="command"><![CDATA[...]]>
  size_t np = raw_reply.find("name=\"");
  if (np != std::string::npos && (raw_reply.find("<tool_call>") != std::string::npos || raw_reply.find("<![CDATA[") != std::string::npos)) {
    size_t ne = raw_reply.find('"', np + 6);
    if (ne != std::string::npos) {
      std::string tname = raw_reply.substr(np + 6, ne - (np + 6));
      size_t cp = raw_reply.find("<![CDATA[", ne);
      if (cp != std::string::npos) {
        size_t ce = raw_reply.find("]]>", cp + 9);
        std::string val = (ce != std::string::npos) ? raw_reply.substr(cp + 9, ce - (cp + 9)) : raw_reply.substr(cp + 9);
        // Find parameter name (e.g. name="command" or name="path")
        std::string pname = (tname == "bash") ? "command" : "path";
        size_t pp = raw_reply.find("name=\"", ne + 1);
        if (pp != std::string::npos && pp < cp) {
          size_t pe = raw_reply.find('"', pp + 6);
          if (pe != std::string::npos && pe < cp) pname = raw_reply.substr(pp + 6, pe - (pp + 6));
        }
        tc.name = tname;
        tc.args_json = "{\"" + escape(pname) + "\":\"" + escape(val) + "\"}";
        clean_text.clear();
        return true;
      }
    }
  }
  // 2. JSON <tool_call>{"name":...,"arguments":...}</tool_call>
  size_t p1 = raw_reply.find("<tool_call>");
  if (p1 != std::string::npos) {
    size_t p2 = raw_reply.find("</tool_call>", p1 + 11);
    std::string inner = (p2 != std::string::npos) ? raw_reply.substr(p1 + 11, p2 - (p1 + 11)) : raw_reply.substr(p1 + 11);
    tc.name = extract_str_field(inner, "name");
    size_t ap = inner.find("\"arguments\"");
    if (ap != std::string::npos) {
      size_t ob = inner.find('{', ap);
      if (ob != std::string::npos) {
        int depth = 0;
        bool in_str = false;
        size_t q = ob;
        while (q < inner.size()) {
          char c = inner[q++];
          if (in_str) {
            if (c == '\\' && q < inner.size()) q++;
            else if (c == '"') in_str = false;
          } else {
            if (c == '"') in_str = true;
            else if (c == '{') depth++;
            else if (c == '}') { if (--depth == 0) break; }
          }
        }
        tc.args_json = inner.substr(ob, q - ob);
      }
    }
    if (!tc.name.empty()) {
      if (tc.args_json.empty()) tc.args_json = "{}";
      clean_text.clear();
      return true;
    }
  }
  // 3. Fallback: lift ```bash ... ``` into Pi `bash` tool_call
  std::string cmd;
  if (extract_bash_block(raw_reply, cmd)) {
    tc.name = "bash";
    tc.args_json = "{\"command\":\"" + escape(cmd) + "\"}";
    clean_text.clear();
    return true;
  }
  return false;
}

inline std::string decode_chunked(const std::string& raw) {
  std::string out;
  size_t pos = 0;
  while (pos < raw.size()) {
    size_t rn = raw.find("\r\n", pos);
    if (rn == std::string::npos) break;
    size_t sz = 0;
    try { sz = std::stoull(raw.substr(pos, rn - pos), nullptr, 16); } catch (...) { break; }
    if (sz == 0) break;
    pos = rn + 2;
    if (pos + sz > raw.size()) break;
    out.append(raw, pos, sz);
    pos += sz + 2;
  }
  return out;
}

}  // namespace http_json

class OpenAIHttpServer {
 public:
  OpenAIHttpServer(int port, std::vector<WorkerRPC*> workers, const BpeTokenizer& tok)
      : port_(port), workers_(std::move(workers)), tok_(tok) {}

  void set_metrics_callback(std::function<std::string(bool)> cb) { metrics_cb_ = std::move(cb); }
  void set_api_callback(std::function<std::pair<std::string, std::string>(const std::string&)> cb) { api_cb_ = std::move(cb); }
  void set_get_stream_callback(std::function<bool(int, const std::string&, const std::string&)> cb) { get_stream_cb_ = std::move(cb); }
  void set_post_api_callback(std::function<std::string(const std::string&, const std::string&)> cb) { post_api_cb_ = std::move(cb); }
  void set_post_stream_callback(std::function<bool(int, const std::string&, const std::string&)> cb) { post_stream_cb_ = std::move(cb); }
  void set_delete_api_callback(std::function<std::string(const std::string&)> cb) { delete_api_cb_ = std::move(cb); }

  void run_forever() {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      throw std::runtime_error("OpenAIHttpServer bind() failed on :" + std::to_string(port_));
    }
    listen(srv, 64);
    std::cout << "[OpenAI-HTTP-C++20] Serving /v1/responses (RFC) & /v1/chat/completions on http://127.0.0.1:"
              << port_ << "/v1 (" << workers_.size() << " Metal GPU nodes, Auto Prefix-KV Warm)\n" << std::flush;

    while (true) {
      int cfd = accept(srv, nullptr, nullptr);
      if (cfd < 0) continue;
      std::thread([this, cfd] { handle_client(cfd); }).detach();
    }
  }

 private:
  void maybe_warm_system_prefix(const std::string& sys_prefix_str) {
    if (sys_prefix_str.size() < 64) return;
    std::lock_guard<std::mutex> lk(pref_mu_);
    if (warmed_sys_str_ == sys_prefix_str) return;
    auto pref_ids = tok_.encode(sys_prefix_str, /*add_bos=*/false);
    if (pref_ids.size() < 32) return;
    for (auto* w : workers_) {
      double ms = w->prefix_warm(pref_ids);
      std::cout << "  [PrefixKV-Warm] node=" << w->name << " cached " << pref_ids.size()
                << " system prompt tokens in " << static_cast<int>(ms) << "ms (L00..33 pinned!)\n" << std::flush;
    }
    warmed_sys_str_ = sys_prefix_str;
  }

  std::pair<std::vector<int>, std::string> build_prompt(const std::vector<http_json::ChatMsg>& msgs, bool has_tools) {
    std::string sys_block = "<s>";
    std::string rest;
    bool has_sys = false;
    for (const auto& m : msgs) {
      if (m.role == "system" && !has_sys) {
        has_sys = true;
        std::string sc = m.content;
        if (has_tools) {
          sc += "\nTo invoke a tool, emit:\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"...\"}}\n</tool_call>\n";
        }
        sys_block += "<|im_start|>system\n" + sc + "<|im_end|>\n";
      } else if (m.role == "tool") {
        rest += "<|im_start|>user\n<tool_response>\n" + m.content + "\n</tool_response><|im_end|>\n";
      } else {
        rest += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
      }
    }
    if (!has_sys && has_tools) {
      sys_block += "<|im_start|>system\nTo invoke a tool, emit:\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"...\"}}\n</tool_call>\n<|im_end|>\n";
    }
    rest += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    maybe_warm_system_prefix(sys_block);
    auto ids = tok_.encode(sys_block + rest, /*add_bos=*/false);
    // High safety cap (8192) so Pi Agent's native Auto-Compaction always triggers cleanly first!
    if (ids.size() > 8192) ids.erase(ids.begin(), ids.begin() + (ids.size() - 8192));
    return {std::move(ids), sys_block};
  }

  void handle_client(int cfd) {
    std::string req;
    char buf[8192];
    size_t content_len = 0;
    bool is_chunked = false;
    size_t hdr_end = std::string::npos;

    while (true) {
      ssize_t n = recv(cfd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      req.append(buf, static_cast<size_t>(n));
      if (hdr_end == std::string::npos) {
        hdr_end = req.find("\r\n\r\n");
        if (hdr_end != std::string::npos) {
          std::string hdrs = req.substr(0, hdr_end);
          std::string low = hdrs;
          for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          size_t cl = low.find("content-length:");
          if (cl != std::string::npos) content_len = std::stoull(hdrs.substr(cl + 15));
          if (low.find("transfer-encoding: chunked") != std::string::npos) is_chunked = true;
        }
      }
      if (hdr_end != std::string::npos) {
        if (is_chunked) {
          if (req.find("0\r\n\r\n", hdr_end + 4) != std::string::npos) break;
        } else if (req.size() >= hdr_end + 4 + content_len) {
          break;
        }
      }
    }

    if (hdr_end == std::string::npos) { close(cfd); return; }
    std::string first_line = req.substr(0, req.find("\r\n"));
    std::string body = is_chunked
        ? http_json::decode_chunked(req.substr(hdr_end + 4))
        : req.substr(hdr_end + 4, content_len);

    if (first_line.find("GET /v1/models") == 0) {
      send_http(cfd, "200 OK", "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":\"MiniCPM5-2B\",\"object\":\"model\",\"owned_by\":\"maxwell\"}]}");
      close(cfd);
      return;
    }
    if (first_line.find("GET /metrics.json") == 0) {
      std::string out = metrics_cb_ ? metrics_cb_(false) : "{}";
      send_http(cfd, "200 OK", "application/json", out);
      close(cfd);
      return;
    }
    if (first_line.find("GET /metrics") == 0) {
      std::string out = metrics_cb_ ? metrics_cb_(true) : "# maxwell metrics unavailable\n";
      send_http(cfd, "200 OK", "text/plain; version=0.0.4", out);
      close(cfd);
      return;
    }
    if ((first_line.rfind("GET ", 0) == 0 || first_line.rfind("HEAD ", 0) == 0) && api_cb_) {
      size_t off = (first_line[0] == 'H') ? 5 : 4;
      size_t sp = first_line.find(' ', off);
      std::string path = (sp != std::string::npos) ? first_line.substr(off, sp - off) : "/";
      if (path == "/" || path == "/index.html") {
        // API-only server: redirect browsers to the standalone Web UI (web/, Vite) on the same host.
        std::string host = "localhost";
        {
          std::string lower = req.substr(0, req.find("\r\n\r\n"));
          for (auto& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          size_t hp = lower.find("\r\nhost:");
          if (hp != std::string::npos) {
            size_t b = req.find_first_not_of(" \t", hp + 7);
            size_t e = req.find("\r\n", b);
            if (b != std::string::npos) host = req.substr(b, e == std::string::npos ? std::string::npos : e - b);
          }
          size_t colon = host.rfind(':');
          if (colon != std::string::npos && host.find(']', colon) == std::string::npos) host.resize(colon);
        }
        const char* wp = std::getenv("MAXWELL_WEB_PORT");
        std::string loc = "http://" + host + ":" + std::string(wp && *wp ? wp : "5174") + "/";
        std::string body = "Maxwell RaaS API server (REST: /api/*, /metrics, /v1/*). Web UI: " + loc + "\n";
        std::string resp = "HTTP/1.1 302 Found\r\nLocation: " + loc +
                           "\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: " + std::to_string(body.size()) +
                           "\r\nConnection: close\r\n\r\n" + body;
        (void)send(cfd, resp.data(), resp.size(), 0);
        close(cfd);
        return;
      }
      if (path.rfind("/api/", 0) == 0) {
        if (get_stream_cb_) {
          // Extract Last-Event-ID header (case-insensitive) for Cloud Agents v1 stream resume!
          std::string last_ev_id;
          size_t hp = 0;
          while ((hp = req.find('\n', hp)) != std::string::npos && hp < hdr_end) {
            hp++;
            size_t le = req.find('\r', hp);
            if (le == std::string::npos || le > hdr_end) le = req.find('\n', hp);
            if (le == std::string::npos || le > hdr_end) break;
            std::string hl = req.substr(hp, le - hp);
            std::string lo = hl;
            for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (lo.rfind("last-event-id:", 0) == 0) {
              std::string val = hl.substr(14);
              size_t a = val.find_first_not_of(" \t");
              if (a != std::string::npos) last_ev_id = val.substr(a);
              break;
            }
          }
          if (get_stream_cb_(cfd, path, last_ev_id)) {
            close(cfd);
            return;
          }
        }
        auto [ctype, payload] = api_cb_(path);
        if (!payload.empty()) {
          send_http(cfd, "200 OK", ctype.c_str(), payload);
        } else {
          send_http(cfd, "404 Not Found", "application/json", "{\"error\":\"not found\"}");
        }
        close(cfd);
        return;
      }
    }

    if (first_line.rfind("DELETE /api/", 0) == 0 && delete_api_cb_) {
      size_t sp = first_line.find(' ', 7);
      std::string p = (sp != std::string::npos) ? first_line.substr(7, sp - 7) : "";
      std::string out = delete_api_cb_(p);
      send_http(cfd, "200 OK", "application/json", out);
      close(cfd);
      return;
    }

    if (first_line.rfind("POST /api/", 0) == 0) {
      size_t sp = first_line.find(' ', 5);
      std::string p = (sp != std::string::npos) ? first_line.substr(5, sp - 5) : "";
      if (post_stream_cb_ && post_stream_cb_(cfd, p, body)) {
        close(cfd);
        return;
      }
      if (post_api_cb_) {
        std::string out = post_api_cb_(p, body);
        send_http(cfd, "200 OK", "application/json", out);
        close(cfd);
        return;
      }
    }

    bool is_responses = (first_line.find("POST /v1/responses") == 0);
    bool is_chat = (first_line.find("POST /v1/chat/completions") == 0);
    if (!is_responses && !is_chat) {
      send_http(cfd, "404 Not Found", "application/json", "{\"error\":\"not found\"}");
      close(cfd);
      return;
    }

    bool want_stream = (body.find("\"stream\":true") != std::string::npos ||
                        body.find("\"stream\": true") != std::string::npos);
    bool has_tools = (body.find("\"tools\"") != std::string::npos);
    int max_tokens = 256;
    for (const char* k : {"\"max_output_tokens\"", "\"max_tokens\"", "\"max_completion_tokens\""}) {
      size_t p = body.find(k);
      if (p != std::string::npos) {
        size_t col = body.find(':', p);
        if (col != std::string::npos) {
          try { max_tokens = std::clamp(std::stoi(body.substr(col + 1)), 16, 512); } catch (...) {}
          break;
        }
      }
    }
    float temp = 0.0f;
    size_t tp = body.find("\"temperature\"");
    if (tp != std::string::npos) {
      size_t col = body.find(':', tp);
      if (col != std::string::npos) {
        try { temp = std::clamp(std::stof(body.substr(col + 1)), 0.0f, 1.5f); } catch (...) {}
      }
    }

    std::vector<http_json::ChatMsg> msgs;
    if (is_responses) {
      std::string prev_id = http_json::extract_str_field(body, "previous_response_id");
      if (!prev_id.empty()) {
        std::lock_guard<std::mutex> lk(hist_mu_);
        auto it = resp_history_.find(prev_id);
        if (it != resp_history_.end()) msgs = it->second;
      }
      auto cur = http_json::parse_responses_input(body);
      msgs.insert(msgs.end(), cur.begin(), cur.end());
    } else {
      msgs = http_json::parse_chat_messages(body);
    }

    auto [prompt_ids, _sys] = build_prompt(msgs, has_tools);
    size_t idx = rr_.fetch_add(1) % workers_.size();
    auto t0 = std::chrono::steady_clock::now();
    auto out_ids = workers_[idx]->gen_prefix(prompt_ids, max_tokens, temp);
    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::string raw_reply = tok_.decode(out_ids, /*skip_special=*/false);
    std::string reply = tok_.decode(out_ids, /*skip_special=*/true);

    http_json::ParsedToolCall tc;
    std::string clean_text = reply;
    bool got_tool = has_tools && http_json::parse_tool_call(raw_reply, tc, clean_text);
    uint64_t cid = req_id_.fetch_add(1);
    std::string resp_id = "resp_mrl_" + std::to_string(cid);
    std::string call_id = "call_mrl_" + std::to_string(cid);
    std::string item_id = (got_tool ? "fc_mrl_" : "msg_mrl_") + std::to_string(cid);

    if (is_responses) {
      std::lock_guard<std::mutex> lk(hist_mu_);
      auto saved = msgs;
      saved.push_back({"assistant", reply});
      resp_history_[resp_id] = std::move(saved);
    }

    std::cout << "  [" << (is_responses ? "Responses" : "Chat") << " #" << cid << "] node=" << workers_[idx]->name
              << " ptok=" << prompt_ids.size() << " gtok=" << out_ids.size()
              << " " << static_cast<int>(dt_ms) << "ms"
              << (got_tool ? (" -> TOOL(" + tc.name + ")") : " -> TEXT") << "\n" << std::flush;

    if (is_responses) {
      serve_responses_rfc(cfd, want_stream, resp_id, item_id, call_id, got_tool, tc, clean_text,
                          prompt_ids.size(), out_ids.size());
    } else {
      serve_chat_completions(cfd, want_stream, cid, call_id, got_tool, tc, clean_text,
                             prompt_ids.size(), out_ids.size());
    }
    close(cfd);
  }

  static void serve_responses_rfc(int cfd, bool want_stream, const std::string& resp_id,
                                  const std::string& item_id, const std::string& call_id,
                                  bool got_tool, const http_json::ParsedToolCall& tc,
                                  const std::string& clean_text, size_t ptok, size_t gtok) {
    std::string usage = "{\"input_tokens\":" + std::to_string(ptok) + ",\"output_tokens\":" +
                        std::to_string(gtok) + ",\"total_tokens\":" + std::to_string(ptok + gtok) + "}";
    std::string out_item;
    if (got_tool) {
      out_item = "{\"id\":\"" + item_id + "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" +
                 call_id + "\",\"name\":\"" + http_json::escape(tc.name) + "\",\"arguments\":\"" +
                 http_json::escape(tc.args_json) + "\"}";
    } else {
      out_item = "{\"id\":\"" + item_id + "\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\","
                 "\"content\":[{\"type\":\"output_text\",\"text\":\"" + http_json::escape(clean_text) + "\",\"annotations\":[]}]}";
    }
    std::string completed_resp = "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"status\":\"completed\","
                                 "\"model\":\"MiniCPM5-2B\",\"output\":[" + out_item + "],\"usage\":" + usage + "}";

    if (!want_stream) {
      send_http(cfd, "200 OK", "application/json", completed_resp);
      return;
    }

    std::ostringstream sse;
    sse << "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    std::string base_resp = "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"MiniCPM5-2B\",\"output\":[]}";
    sse << "event: response.created\ndata: {\"type\":\"response.created\",\"response\":" << base_resp << "}\n\n";
    sse << "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":" << base_resp << "}\n\n";

    if (got_tool) {
      std::string init_item = "{\"id\":\"" + item_id + "\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"" +
                              call_id + "\",\"name\":\"" + http_json::escape(tc.name) + "\",\"arguments\":\"\"}";
      sse << "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":" << init_item << "}\n\n";
      sse << "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"" << item_id
          << "\",\"output_index\":0,\"delta\":\"" << http_json::escape(tc.args_json) << "\"}\n\n";
      sse << "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"" << item_id
          << "\",\"output_index\":0,\"arguments\":\"" << http_json::escape(tc.args_json) << "\"}\n\n";
      sse << "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":" << out_item << "}\n\n";
    } else {
      std::string init_item = "{\"id\":\"" + item_id + "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}";
      std::string part = "{\"type\":\"output_text\",\"text\":\"" + http_json::escape(clean_text) + "\",\"annotations\":[]}";
      sse << "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":" << init_item << "}\n\n";
      sse << "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"" << item_id
          << "\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}\n\n";
      sse << "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"" << item_id
          << "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" << http_json::escape(clean_text) << "\"}\n\n";
      sse << "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"" << item_id
          << "\",\"output_index\":0,\"content_index\":0,\"text\":\"" << http_json::escape(clean_text) << "\"}\n\n";
      sse << "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"" << item_id
          << "\",\"output_index\":0,\"content_index\":0,\"part\":" << part << "}\n\n";
      sse << "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":" << out_item << "}\n\n";
    }
    sse << "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" << completed_resp << "}\n\n";
    std::string resp = sse.str();
    (void)send(cfd, resp.data(), resp.size(), 0);
  }

  static void serve_chat_completions(int cfd, bool want_stream, uint64_t cid, const std::string& call_id,
                                     bool got_tool, const http_json::ParsedToolCall& tc,
                                     const std::string& clean_text, size_t ptok, size_t gtok) {
    if (want_stream) {
      std::ostringstream sse;
      sse << "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
      if (!clean_text.empty()) {
        sse << "data: {\"id\":\"chatcmpl-" << cid << "\",\"object\":\"chat.completion.chunk\",\"model\":\"MiniCPM5-2B\","
            << "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\""
            << http_json::escape(clean_text) << "\"},\"finish_reason\":null}]}\n\n";
      }
      if (got_tool) {
        sse << "data: {\"id\":\"chatcmpl-" << cid << "\",\"object\":\"chat.completion.chunk\",\"model\":\"MiniCPM5-2B\","
            << "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\""
            << call_id << "\",\"type\":\"function\",\"function\":{\"name\":\"" << http_json::escape(tc.name)
            << "\",\"arguments\":\"" << http_json::escape(tc.args_json) << "\"}}]},\"finish_reason\":null}]}\n\n";
        sse << "data: {\"id\":\"chatcmpl-" << cid << "\",\"object\":\"chat.completion.chunk\",\"model\":\"MiniCPM5-2B\","
            << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":"
            << ptok << ",\"completion_tokens\":" << gtok << ",\"total_tokens\":" << (ptok + gtok) << "}}\n\n";
      } else {
        sse << "data: {\"id\":\"chatcmpl-" << cid << "\",\"object\":\"chat.completion.chunk\",\"model\":\"MiniCPM5-2B\","
            << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":"
            << ptok << ",\"completion_tokens\":" << gtok << ",\"total_tokens\":" << (ptok + gtok) << "}}\n\n";
      }
      sse << "data: [DONE]\n\n";
      std::string resp = sse.str();
      (void)send(cfd, resp.data(), resp.size(), 0);
    } else {
      std::ostringstream js;
      js << "{\"id\":\"chatcmpl-" << cid << "\",\"object\":\"chat.completion\",\"model\":\"MiniCPM5-2B\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"";
      if (got_tool) {
        js << ",\"content\":" << (clean_text.empty() ? "null" : ("\"" + http_json::escape(clean_text) + "\""))
           << ",\"tool_calls\":[{\"id\":\"" << call_id << "\",\"type\":\"function\",\"function\":{\"name\":\""
           << http_json::escape(tc.name) << "\",\"arguments\":\"" << http_json::escape(tc.args_json) << "\"}}]}"
           << ",\"finish_reason\":\"tool_calls\"";
      } else {
        js << ",\"content\":\"" << http_json::escape(clean_text) << "\"},\"finish_reason\":\"stop\"";
      }
      js << "}],\"usage\":{\"prompt_tokens\":" << ptok << ",\"completion_tokens\":" << gtok
         << ",\"total_tokens\":" << (ptok + gtok) << "}}";
      send_http(cfd, "200 OK", "application/json", js.str());
    }
  }

  static void send_http(int cfd, const char* status, const char* ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << "\r\nContent-Type: " << ctype
        << "\r\nContent-Length: " << body.size() << "\r\nConnection: close\r\n\r\n" << body;
    std::string resp = oss.str();
    (void)send(cfd, resp.data(), resp.size(), 0);
  }

  int port_;
  std::vector<WorkerRPC*> workers_;
  const BpeTokenizer& tok_;
  std::atomic<size_t> rr_{0};
  std::atomic<uint64_t> req_id_{1};
  std::mutex pref_mu_;
  std::string warmed_sys_str_;
  std::mutex hist_mu_;
  std::unordered_map<std::string, std::vector<http_json::ChatMsg>> resp_history_;
  std::function<std::string(bool)> metrics_cb_;
  std::function<std::pair<std::string, std::string>(const std::string&)> api_cb_;
  std::function<bool(int, const std::string&, const std::string&)> get_stream_cb_;
  std::function<std::string(const std::string&, const std::string&)> post_api_cb_;
  std::function<bool(int, const std::string&, const std::string&)> post_stream_cb_;
  std::function<std::string(const std::string&)> delete_api_cb_;
};

}  // namespace mrl::raas
