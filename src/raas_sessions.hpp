#pragma once
// Pure C++20 Interactive Agentic Chat Sessions Manager (Codex-aligned).
// - Persistent per-session sandbox workspace (/tmp/maxwell_sess/<id>) across multi-turn chats.
// - Runs REAL live GPU inference on MiniCPM5-2B with warmed Prefix KV Cache + REAL bash / web_search / web_fetch tools!

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "raas_sandbox.hpp"
#include "raas_service.hpp"
#include "raas_store.hpp"
#include "tokenizer.hpp"

namespace mrl::raas {

struct SessionToolTrace {
  std::string name;  // "bash" | "web_search" | "web_fetch"
  std::string arg;
  int exit_code = 0;
  std::string output;
  double wall_ms = 0.0;
};

struct SessionMessage {
  std::string role;  // "user" | "assistant"
  std::string thinking;
  std::string content;
  std::vector<SessionToolTrace> tools;
  std::string checkpoint_id;
  int tokens = 0;
  double wall_ms = 0.0;
  int64_t ts_ms = 0;
};

struct ChatSession {
  std::string id;
  std::string title;
  std::string work_dir;
  std::string checkpoint_id;
  std::string branch;
  int64_t created_ms = 0;
  int64_t updated_ms = 0;
  std::vector<SessionMessage> messages;
};

class SessionManager {
 public:
  explicit SessionManager(std::string store_dir = "/tmp/maxwell/sessions")
      : store_dir_(std::move(store_dir)) {
    std::error_code ec;
    std::filesystem::create_directories(store_dir_, ec);
  }

  static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
  }

  ChatSession create_session(const std::string& title, const std::string& ckpt_id, const std::string& branch) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t ts = now_ms();
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(ts) ^ (++seq_ * 1099511628211ULL);
    char buf[24];
    std::snprintf(buf, sizeof(buf), "sess_%08llx", static_cast<unsigned long long>(h & 0xffffffffULL));
    ChatSession s;
    s.id = buf;
    s.title = title.empty() ? "New session" : title;
    s.work_dir = "/tmp/maxwell_sess/" + s.id;
    s.checkpoint_id = ckpt_id;
    s.branch = branch;
    s.created_ms = ts;
    s.updated_ms = ts;
    std::error_code ec;
    std::filesystem::create_directories(s.work_dir, ec);
    sessions_[s.id] = s;
    order_.push_back(s.id);
    return s;
  }

  bool delete_session(const std::string& id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return false;
    std::error_code ec;
    if (!it->second.work_dir.empty()) std::filesystem::remove_all(it->second.work_dir, ec);
    sessions_.erase(it);
    order_.erase(std::remove(order_.begin(), order_.end(), id), order_.end());
    return true;
  }

  std::string list_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream oss;
    oss << "{\"sessions\":[";
    bool first = true;
    for (auto it = order_.rbegin(); it != order_.rend(); ++it) {
      auto sit = sessions_.find(*it);
      if (sit == sessions_.end()) continue;
      const auto& s = sit->second;
      if (!first) oss << ",";
      first = false;
      oss << "{\"id\":\"" << store_json_esc(s.id)
          << "\",\"title\":\"" << store_json_esc(s.title)
          << "\",\"work_dir\":\"" << store_json_esc(s.work_dir)
          << "\",\"checkpoint_id\":\"" << store_json_esc(s.checkpoint_id)
          << "\",\"branch\":\"" << store_json_esc(s.branch)
          << "\",\"turns\":" << s.messages.size()
          << ",\"created_ms\":" << s.created_ms
          << ",\"updated_ms\":" << s.updated_ms << "}";
    }
    oss << "]}";
    return oss.str();
  }

  std::string session_json(const std::string& id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return "{\"error\":\"session not found\"}";
    return serialize_session_locked(it->second);
  }

  // Run a real multi-turn agentic reply on live GPU (with bash + web_search + web_fetch tools!)
  std::string send_message(const std::string& id, const std::string& user_content,
                           const std::string& sys_prompt, const BpeTokenizer& tok,
                           WorkerRPC& worker, SandboxService& sb,
                           const std::string& ckpt_id, const std::string& branch,
                           int max_steps = 6, float temp = 0.6f) {
    std::string work_dir;
    std::vector<SessionMessage> history_copy;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = sessions_.find(id);
      if (it == sessions_.end()) return "{\"error\":\"session not found\"}";
      auto& s = it->second;
      if (s.messages.empty() && s.title == "New session") {
        std::string t = user_content;
        for (char& c : t) if (c == '\n' || c == '\r') c = ' ';
        if (t.size() > 52) { t.resize(52); t += "..."; }
        s.title = t;
      }
      SessionMessage um;
      um.role = "user";
      um.content = user_content;
      um.ts_ms = now_ms();
      s.messages.push_back(std::move(um));
      s.checkpoint_id = ckpt_id;
      s.branch = branch;
      s.updated_ms = now_ms();
      work_dir = s.work_dir;
      history_copy = s.messages;
    }

    auto t0 = std::chrono::steady_clock::now();
    // Build full multi-turn conversation prompt for MiniCPM5-2B
    std::vector<int> prompt_ids;
    {
      std::ostringstream conv;
      for (size_t i = 0; i < history_copy.size(); ++i) {
        const auto& m = history_copy[i];
        if (i + 1 == history_copy.size()) {
          // Last user message passed directly via apply_chat_template
          if (i == 0) {
            prompt_ids = tok.apply_chat_template(sys_prompt, m.content, /*enable_thinking=*/true);
          } else {
            conv << m.content;
            prompt_ids = tok.apply_chat_template(sys_prompt, conv.str(), /*enable_thinking=*/true);
          }
        } else {
          conv << "[" << m.role << "]: " << m.content << "\n\n";
        }
      }
    }

    SessionMessage am;
    am.role = "assistant";
    am.checkpoint_id = ckpt_id;
    std::string combined_think;
    std::string final_content;
    int total_gen_toks = 0;

    for (int step = 0; step < max_steps; ++step) {
      auto out_ids = worker.gen_prefix(prompt_ids, 1024, temp);
      total_gen_toks += static_cast<int>(out_ids.size());
      std::string raw = tok.decode(out_ids, /*skip_special=*/false);
      // Strip trailing <|im_end|> / </s>
      for (const char* sp : {"<|im_end|>", "</s>", "<|endoftext|>"}) {
        size_t p = raw.find(sp);
        if (p != std::string::npos) raw.resize(p);
      }

      // Extract <think>...</think> reasoning cleanly
      std::string step_think, step_vis = raw;
      size_t te = raw.rfind("</think>");
      if (te != std::string::npos) {
        size_t ts = raw.find("<think>");
        size_t a = (ts != std::string::npos) ? (ts + 7) : 0;
        if (te > a) step_think = raw.substr(a, te - a);
        step_vis = raw.substr(te + 8);
      }
      auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string();
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
      };
      step_think = trim(step_think);
      step_vis = trim(step_vis);
      if (!step_think.empty()) {
        if (!combined_think.empty()) combined_think += "\n\n---\n\n";
        combined_think += step_think;
      }

      ToolCall tc;
      if (extract_tool_call(raw, tc)) {
        ExecResult er;
        if (tc.name == "web_search") {
          er = sb.submit_web_search(tc.arg).get();
        } else if (tc.name == "web_fetch") {
          er = sb.submit_web_fetch(tc.arg).get();
        } else {
          er = sb.submit_exec(work_dir, tc.arg).get();
        }
        std::string tout = er.stdout_str;
        if (!er.stderr_str.empty()) {
          if (!tout.empty()) tout += "\n";
          tout += er.stderr_str;
        }
        if (tout.empty()) tout = "(exit " + std::to_string(er.exit_code) + ")";
        SessionToolTrace tr;
        tr.name = tc.name;
        tr.arg = tc.arg;
        tr.exit_code = er.exit_code;
        tr.output = tout;
        tr.wall_ms = er.wall_ms;
        am.tools.push_back(std::move(tr));

        // Append assistant tokens + <tool_response> suffix for next step!
        prompt_ids.insert(prompt_ids.end(), out_ids.begin(), out_ids.end());
        auto suf = tok.encode_tool_response_suffix(tout, /*enable_thinking=*/true);
        prompt_ids.insert(prompt_ids.end(), suf.begin(), suf.end());
        continue;
      }

      final_content = step_vis.empty() ? "(empty response)" : step_vis;
      break;
    }

    if (final_content.empty()) {
      final_content = "Reached max tool steps (" + std::to_string(max_steps) + "). See tool outputs above.";
    }
    am.thinking = std::move(combined_think);
    am.content = std::move(final_content);
    am.tokens = total_gen_toks;
    am.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    am.ts_ms = now_ms();

    std::lock_guard<std::mutex> lk(mu_);
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return "{\"error\":\"session deleted\"}";
    it->second.messages.push_back(std::move(am));
    it->second.updated_ms = now_ms();
    std::string js = serialize_session_locked(it->second);
    // Persist real user trajectory (NEVER sent to ReplayQueue / RL Trainer — strictly user_session lane!)
    if (!store_dir_.empty()) {
      std::ofstream tf(store_dir_ + "/user_trajectories.jsonl", std::ios::app);
      if (tf) {
        tf << "{\"lane\":\"user_session\",\"recorded_ms\":" << now_ms() << ",\"session\":" << js << "}\n";
      }
      std::ofstream sf(store_dir_ + "/" + id + ".json");
      if (sf) sf << js;
    }
    return js;
  }

 private:
  static std::string serialize_session_locked(const ChatSession& s) {
    std::ostringstream oss;
    oss << "{\"id\":\"" << store_json_esc(s.id)
        << "\",\"title\":\"" << store_json_esc(s.title)
        << "\",\"work_dir\":\"" << store_json_esc(s.work_dir)
        << "\",\"checkpoint_id\":\"" << store_json_esc(s.checkpoint_id)
        << "\",\"branch\":\"" << store_json_esc(s.branch)
        << "\",\"created_ms\":" << s.created_ms
        << ",\"updated_ms\":" << s.updated_ms
        << ",\"messages\":[";
    for (size_t i = 0; i < s.messages.size(); ++i) {
      const auto& m = s.messages[i];
      if (i > 0) oss << ",";
      oss << "{\"role\":\"" << store_json_esc(m.role)
          << "\",\"thinking\":\"" << store_json_esc(m.thinking)
          << "\",\"content\":\"" << store_json_esc(m.content)
          << "\",\"checkpoint_id\":\"" << store_json_esc(m.checkpoint_id)
          << "\",\"tokens\":" << m.tokens
          << ",\"wall_ms\":" << std::fixed << std::setprecision(1) << m.wall_ms
          << ",\"ts_ms\":" << m.ts_ms
          << ",\"tools\":[";
      for (size_t j = 0; j < m.tools.size(); ++j) {
        const auto& tr = m.tools[j];
        if (j > 0) oss << ",";
        oss << "{\"name\":\"" << store_json_esc(tr.name)
            << "\",\"arg\":\"" << store_json_esc(tr.arg)
            << "\",\"exit_code\":" << tr.exit_code
            << ",\"output\":\"" << store_json_esc(tr.output)
            << "\",\"wall_ms\":" << std::fixed << std::setprecision(1) << tr.wall_ms << "}";
      }
      oss << "]}";
    }
    oss << "]}";
    return oss.str();
  }

  std::string store_dir_;
  mutable std::mutex mu_;
  uint64_t seq_ = 0;
  std::unordered_map<std::string, ChatSession> sessions_;
  std::vector<std::string> order_;
};

}  // namespace mrl::raas
