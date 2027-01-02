#pragma once
// Pure C++20 Cloud-Agents-v1-Aligned Interactive Sessions Manager.
// - Durable Sessions + Async Runs + Resumable GET .../stream SSE with `id:` & `Last-Event-ID`!
// - Cloud Agents v1 SSE Event Types: status | thinking | assistant | tool_call | heartbeat | result | error | done
// - Persists real user trajectories to <store_dir>/user_trajectories.jsonl (NEVER enters RL ReplayQueue/Trainer!).

#include <sys/socket.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "raas_sandbox.hpp"
#include "raas_service.hpp"
#include "raas_store.hpp"
#include "tokenizer.hpp"

namespace mrl::raas {

struct SessionToolTrace {
  std::string call_id;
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
  double think_ms = 0.0;  // summed per step: step start (incl. prefill) until </think> closes
  int64_t ts_ms = 0;
};

struct SseEvent {
  std::string id;     // opaque "<ts_ms>-<seq>"
  std::string event;  // "thinking" | "assistant" | "tool_call" | "result" | "error" | "done"
  std::string data;   // JSON payload
};

struct SessionRun {
  std::string id;
  std::string session_id;
  std::string status = "running";  // "running" | "completed" | "cancelled" | "error"
  int64_t created_ms = 0;
  int64_t finished_ms = 0;
  std::atomic<bool> cancel_requested{false};
  std::mutex mu;
  std::condition_variable cv;
  std::vector<SseEvent> events;
  bool finished = false;
  uint64_t ev_seq = 0;

  void push_event(const std::string& ev, const std::string& json_data) {
    std::lock_guard<std::mutex> lk(mu);
    std::string eid = std::to_string(created_ms) + "-" + std::to_string(ev_seq++);
    events.push_back({std::move(eid), ev, json_data});
    cv.notify_all();
  }

  void mark_finished(const std::string& final_status) {
    std::lock_guard<std::mutex> lk(mu);
    status = final_status;
    finished = true;
    finished_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count();
    cv.notify_all();
  }
};

struct ChatSession {
  std::string id;
  std::string title;
  std::string work_dir;
  std::string checkpoint_id;
  std::string branch;
  std::string active_run_id;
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
    load_existing_sessions();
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
    if (!store_dir_.empty()) {
      std::ofstream sf(store_dir_ + "/" + s.id + ".json");
      if (sf) sf << serialize_session_locked(s);
    }
    return s;
  }

  bool delete_session(const std::string& id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return false;
    std::error_code ec;
    if (!it->second.work_dir.empty()) std::filesystem::remove_all(it->second.work_dir, ec);
    if (!store_dir_.empty()) std::filesystem::remove(store_dir_ + "/" + id + ".json", ec);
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
      std::string run_st = "idle";
      if (!s.active_run_id.empty()) {
        auto rit = runs_.find(s.active_run_id);
        if (rit != runs_.end()) run_st = rit->second->status;
      }
      oss << "{\"id\":\"" << store_json_esc(s.id)
          << "\",\"title\":\"" << store_json_esc(s.title)
          << "\",\"work_dir\":\"" << store_json_esc(s.work_dir)
          << "\",\"checkpoint_id\":\"" << store_json_esc(s.checkpoint_id)
          << "\",\"branch\":\"" << store_json_esc(s.branch)
          << "\",\"active_run_id\":\"" << store_json_esc(s.active_run_id)
          << "\",\"status\":\"" << store_json_esc(run_st)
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

  std::string run_json(const std::string& run_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = runs_.find(run_id);
    if (it == runs_.end()) return "{\"error\":\"run not found\"}";
    const auto& r = *it->second;
    std::ostringstream oss;
    oss << "{\"id\":\"" << store_json_esc(r.id)
        << "\",\"sessionId\":\"" << store_json_esc(r.session_id)
        << "\",\"status\":\"" << store_json_esc(r.status)
        << "\",\"createdMs\":" << r.created_ms
        << ",\"finishedMs\":" << r.finished_ms << "}";
    return oss.str();
  }

  bool cancel_run(const std::string& run_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = runs_.find(run_id);
    if (it == runs_.end()) return false;
    it->second->cancel_requested.store(true);
    return true;
  }

  // Cloud Agents v1: POST /api/sessions/{id}/runs -> enqueue async run immediately!
  std::string start_run(const std::string& sid, const std::string& user_content,
                        const std::string& sys_prompt, const BpeTokenizer& tok,
                        WorkerRPC& worker, SandboxService& sb,
                        const std::string& ckpt_id, const std::string& branch,
                        int max_steps = 32, float temp = 0.6f) {
    std::shared_ptr<SessionRun> run;
    std::string work_dir;
    std::vector<SessionMessage> history_copy;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = sessions_.find(sid);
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

      run = std::make_shared<SessionRun>();
      run->created_ms = now_ms();
      char rbuf[28];
      uint64_t rh = 14695981039346656037ULL ^ static_cast<uint64_t>(run->created_ms) ^ (++seq_ * 1099511628211ULL);
      std::snprintf(rbuf, sizeof(rbuf), "run_%08llx", static_cast<unsigned long long>(rh & 0xffffffffULL));
      run->id = rbuf;
      run->session_id = sid;
      runs_[run->id] = run;
      s.active_run_id = run->id;
      work_dir = s.work_dir;
      history_copy = s.messages;
    }

    // Launch background worker thread so POST /runs returns immediately & GET /stream is resumable!
    std::thread([this, run, sid, work_dir, history_copy = std::move(history_copy),
                 sys_prompt, &tok, &worker, &sb, ckpt_id, max_steps, temp]() mutable {
      auto t0 = std::chrono::steady_clock::now();
    // Build exact native MiniCPM5-2B multi-turn chat template (<|im_start|>user / <|im_start|>assistant)!
    std::vector<int> prompt_ids;
    {
      std::ostringstream tpl;
      tpl << "<s>";
      if (!sys_prompt.empty()) {
        tpl << "<|im_start|>system\n" << sys_prompt << "<|im_end|>\n";
      }
      for (const auto& m : history_copy) {
        tpl << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
      }
      tpl << "<|im_start|>assistant\n<think>\n";
      prompt_ids = tok.encode(tpl.str(), false);
    }

      SessionMessage am;
      am.role = "assistant";
      am.checkpoint_id = ckpt_id;
      std::string combined_think;
      std::string final_content;
      int total_gen_toks = 0;
      int call_seq = 0;
      double think_ms = 0.0;
      auto ms_since = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
      };

      try {
        for (int step = 0; step < max_steps; ++step) {
          if (run->cancel_requested.load()) break;
          std::vector<int> step_ids;
          size_t prev_think_len = 0, prev_vis_len = 0;
          const auto step_t0 = std::chrono::steady_clock::now();
          bool think_closed = false;
          auto on_tok = [&](int tid) {
            step_ids.push_back(tid);
            std::string cur = tok.decode(step_ids, /*skip_special=*/false);
            size_t te = cur.rfind("</think>");
            if (te == std::string::npos) {
              std::string th = cur;
              if (th.rfind("<think>", 0) == 0) th = th.substr(7);
              if (th.size() > prev_think_len) {
                std::string delta = th.substr(prev_think_len);
                prev_think_len = th.size();
                run->push_event("thinking", "{\"text\":\"" + store_json_esc(delta) + "\"}");
              }
            } else {
              if (!think_closed) {
                think_closed = true;
                think_ms += ms_since(step_t0);
              }
              std::string vis = cur.substr(te + 8);
              size_t fn = vis.find("<function");
              if (fn != std::string::npos) vis.resize(fn);
              if (vis.size() > prev_vis_len) {
                std::string delta = vis.substr(prev_vis_len);
                prev_vis_len = vis.size();
                run->push_event("assistant", "{\"text\":\"" + store_json_esc(delta) + "\"}");
              }
            }
          };

          static constexpr int kMaxCtx = 131072;
          static constexpr int kMaxStepOut = 32768;
          int step_budget = std::min(kMaxStepOut, std::max(256, kMaxCtx - static_cast<int>(prompt_ids.size()) - 16));
          auto out_ids = worker.gen_prefix_stream(prompt_ids, step_budget, temp, on_tok);
          total_gen_toks += static_cast<int>(out_ids.size());
          std::string raw = tok.decode(out_ids, /*skip_special=*/false);
          for (const char* sp : {"<|im_end|>", "</s>", "<|endoftext|>"}) {
            size_t p = raw.find(sp);
            if (p != std::string::npos) raw.resize(p);
          }

          std::string step_think, step_vis;
          size_t te = raw.rfind("</think>");
          if (te != std::string::npos) {
            size_t ts = raw.find("<think>");
            size_t a = (ts != std::string::npos) ? (ts + 7) : 0;
            if (te > a) step_think = raw.substr(a, te - a);
            step_vis = raw.substr(te + 8);
          } else {
            // Generation hit max_new before closing </think> -> keep it in thinking, not raw content!
            size_t ts = raw.find("<think>");
            step_think = (ts != std::string::npos) ? raw.substr(ts + 7) : raw;
            step_vis = "(Thinking hit max token limit before final answer.)";
          }
          auto trim = [](std::string s) {
            size_t a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) return std::string();
            size_t b = s.find_last_not_of(" \t\r\n");
            return s.substr(a, b - a + 1);
          };
          step_think = trim(step_think);
          step_vis = trim(step_vis);
          if (!think_closed && !step_think.empty()) think_ms += ms_since(step_t0);
          if (!step_think.empty()) {
            if (!combined_think.empty()) combined_think += "\n\n---\n\n";
            combined_think += step_think;
          }

          if (run->cancel_requested.load()) break;

          ToolCall tc;
          if (extract_tool_call(raw, tc)) {
            std::string call_id = "call_" + std::to_string(++call_seq);
            run->push_event("tool_call",
                            "{\"callId\":\"" + call_id + "\",\"name\":\"" + store_json_esc(tc.name) +
                                "\",\"status\":\"running\",\"args\":\"" + store_json_esc(tc.arg) + "\"}");
            ExecResult er;
            if (tc.name == "web_search") er = sb.submit_web_search(tc.arg).get();
            else if (tc.name == "web_fetch") er = sb.submit_web_fetch(tc.arg).get();
            else er = sb.submit_exec(work_dir, tc.arg).get();

            std::string tout = er.stdout_str;
            if (!er.stderr_str.empty()) {
              if (!tout.empty()) tout += "\n";
              tout += er.stderr_str;
            }
            if (tout.empty()) tout = "(exit " + std::to_string(er.exit_code) + ")";

            SessionToolTrace tr;
            tr.call_id = call_id;
            tr.name = tc.name;
            tr.arg = tc.arg;
            tr.exit_code = er.exit_code;
            tr.output = tout;
            tr.wall_ms = er.wall_ms;
            {
              std::ostringstream tj;
              tj << "{\"callId\":\"" << call_id
                 << "\",\"name\":\"" << store_json_esc(tr.name)
                 << "\",\"status\":\"completed\",\"args\":\"" << store_json_esc(tr.arg)
                 << "\",\"result\":{\"exitCode\":" << tr.exit_code
                 << ",\"output\":\"" << store_json_esc(tr.output)
                 << "\",\"wallMs\":" << std::fixed << std::setprecision(1) << tr.wall_ms << "}}";
              run->push_event("tool_call", tj.str());
            }
            am.tools.push_back(std::move(tr));

            prompt_ids.insert(prompt_ids.end(), out_ids.begin(), out_ids.end());
            auto suf = tok.encode_tool_response_suffix(tout, /*enable_thinking=*/true);
            prompt_ids.insert(prompt_ids.end(), suf.begin(), suf.end());
            continue;
          }

          final_content = step_vis.empty() ? "(empty response)" : step_vis;
          break;
        }

        bool cancelled = run->cancel_requested.load();
        if (final_content.empty()) {
          final_content = cancelled ? "(cancelled)" : "Reached max tool steps. See tool outputs above.";
        }
        am.thinking = std::move(combined_think);
        am.content = std::move(final_content);
        am.tokens = total_gen_toks;
        am.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        am.think_ms = think_ms;
        am.ts_ms = now_ms();

        std::string sess_js;
        {
          std::lock_guard<std::mutex> lk(mu_);
          auto it = sessions_.find(sid);
          if (it != sessions_.end()) {
            it->second.messages.push_back(am);
            it->second.updated_ms = now_ms();
            sess_js = serialize_session_locked(it->second);
            if (!store_dir_.empty()) {
              std::ofstream tf(store_dir_ + "/user_trajectories.jsonl", std::ios::app);
              if (tf) tf << "{\"lane\":\"user_session\",\"recorded_ms\":" << now_ms() << ",\"session\":" << sess_js << "}\n";
              std::ofstream sf(store_dir_ + "/" + sid + ".json");
              if (sf) sf << sess_js;
            }
          }
        }

        std::string final_st = cancelled ? "cancelled" : "completed";
        std::ostringstream resj;
        resj << "{\"runId\":\"" << store_json_esc(run->id)
             << "\",\"status\":\"" << final_st
             << "\",\"text\":\"" << store_json_esc(am.content)
             << "\",\"durationMs\":" << static_cast<int64_t>(am.wall_ms)
             << ",\"tokens\":" << am.tokens << "}";
        run->push_event("result", resj.str());
        run->push_event("done", "{}");
        run->mark_finished(final_st);
      } catch (const std::exception& e) {
        run->push_event("error", "{\"code\":\"inference_error\",\"message\":\"" + store_json_esc(e.what()) + "\"}");
        run->push_event("done", "{}");
        run->mark_finished("error");
      }
    }).detach();

    std::ostringstream oss;
    oss << "{\"run\":{\"id\":\"" << store_json_esc(run->id)
        << "\",\"sessionId\":\"" << store_json_esc(sid)
        << "\",\"status\":\"running\",\"createdMs\":" << run->created_ms << "}}";
    return oss.str();
  }

  // Cloud Agents v1: GET /api/sessions/{id}/runs/{runId}/stream (or GET /api/sessions/{id}/stream)
  // Supports `Last-Event-ID` resume + sticky `status` framing event + 15s `heartbeat`!
  bool stream_run(int cfd, const std::string& sid, std::string run_id, const std::string& last_event_id) {
    std::shared_ptr<SessionRun> run;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto sit = sessions_.find(sid);
      if (sit == sessions_.end()) return false;
      if (run_id.empty()) run_id = sit->second.active_run_id;
      auto rit = runs_.find(run_id);
      if (rit == runs_.end()) return false;
      run = rit->second;
    }

    auto send_all = [cfd](const std::string& s) -> bool {
      size_t sent = 0;
      while (sent < s.size()) {
        ssize_t n = send(cfd, s.data() + sent, s.size() - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
      }
      return true;
    };

    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "X-Maxwell-Stream-Retention-Seconds: 3600\r\n"
        "Connection: close\r\n\r\n";
    if (!send_all(hdr)) return true;

    // Resolve resume cursor from Last-Event-ID
    size_t cursor = 0;
    std::string init_status;
    {
      std::lock_guard<std::mutex> lk(run->mu);
      init_status = run->status;
      if (!last_event_id.empty()) {
        for (size_t i = 0; i < run->events.size(); ++i) {
          if (run->events[i].id == last_event_id) {
            cursor = i + 1;
            break;
          }
        }
      }
    }

    // Sticky framing `status` event (no id, re-sent on every connect/reconnect per Cloud Agents v1!)
    if (!send_all("event: status\ndata: {\"runId\":\"" + store_json_esc(run->id) +
                  "\",\"status\":\"" + store_json_esc(init_status) + "\"}\n\n")) {
      return true;
    }

    while (true) {
      std::vector<SseEvent> batch;
      bool done_now = false;
      {
        std::unique_lock<std::mutex> lk(run->mu);
        if (cursor >= run->events.size() && !run->finished) {
          run->cv.wait_for(lk, std::chrono::seconds(15), [&] {
            return cursor < run->events.size() || run->finished;
          });
        }
        while (cursor < run->events.size()) {
          batch.push_back(run->events[cursor++]);
        }
        done_now = run->finished && cursor >= run->events.size();
      }
      if (batch.empty() && !done_now) {
        if (!send_all("event: heartbeat\ndata: {}\n\n")) break;
        continue;
      }
      bool ok = true;
      for (const auto& ev : batch) {
        std::string frame = "id: " + ev.id + "\nevent: " + ev.event + "\ndata: " + ev.data + "\n\n";
        if (!send_all(frame)) { ok = false; break; }
      }
      if (!ok || done_now) break;
    }
    return true;
  }

 private:
  static std::string j_str(const std::string& js, const std::string& key) {
    std::string pat = "\"" + key + "\":\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return "";
    size_t q = p + pat.size();
    std::string out;
    while (q < js.size()) {
      char c = js[q++];
      if (c == '"') break;
      if (c == '\\' && q < js.size()) {
        char e = js[q++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return out;
  }

  static double j_num(const std::string& js, const std::string& key) {
    std::string pat = "\"" + key + "\":";
    size_t p = js.find(pat);
    if (p == std::string::npos) return 0.0;
    try { return std::stod(js.substr(p + pat.size())); } catch (...) { return 0.0; }
  }

  static std::vector<std::string> j_obj_array(const std::string& js, const std::string& key) {
    std::vector<std::string> res;
    std::string pat = "\"" + key + "\":[";
    size_t p = js.find(pat);
    if (p == std::string::npos) return res;
    p += pat.size();
    while (p < js.size()) {
      while (p < js.size() && (js[p] == ' ' || js[p] == ',' || js[p] == '\n' || js[p] == '\r' || js[p] == '\t')) p++;
      if (p >= js.size() || js[p] == ']') break;
      if (js[p] != '{') { p++; continue; }
      size_t start = p;
      int depth = 0;
      bool in_s = false;
      while (p < js.size()) {
        char c = js[p++];
        if (in_s) {
          if (c == '\\' && p < js.size()) p++;
          else if (c == '"') in_s = false;
        } else {
          if (c == '"') in_s = true;
          else if (c == '{') depth++;
          else if (c == '}' && --depth == 0) break;
        }
      }
      res.push_back(js.substr(start, p - start));
    }
    return res;
  }

  void load_existing_sessions() {
    if (store_dir_.empty()) return;
    std::error_code ec;
    std::vector<ChatSession> loaded;
    for (const auto& entry : std::filesystem::directory_iterator(store_dir_, ec)) {
      if (!entry.is_regular_file()) continue;
      std::string fn = entry.path().filename().string();
      if (fn.rfind("sess_", 0) != 0 || fn.size() < 10 || fn.compare(fn.size() - 5, 5, ".json") != 0) continue;
      std::ifstream ifs(entry.path());
      if (!ifs) continue;
      std::string js((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
      if (js.empty()) continue;
      ChatSession s;
      s.id = j_str(js, "id");
      if (s.id.empty()) continue;
      s.title = j_str(js, "title");
      s.work_dir = j_str(js, "work_dir");
      s.checkpoint_id = j_str(js, "checkpoint_id");
      s.branch = j_str(js, "branch");
      s.created_ms = static_cast<int64_t>(j_num(js, "created_ms"));
      s.updated_ms = static_cast<int64_t>(j_num(js, "updated_ms"));
      for (const auto& mjs : j_obj_array(js, "messages")) {
        SessionMessage m;
        m.role = j_str(mjs, "role");
        m.thinking = j_str(mjs, "thinking");
        m.content = j_str(mjs, "content");
        m.checkpoint_id = j_str(mjs, "checkpoint_id");
        m.tokens = static_cast<int>(j_num(mjs, "tokens"));
        m.wall_ms = j_num(mjs, "wall_ms");
        m.ts_ms = static_cast<int64_t>(j_num(mjs, "ts_ms"));
        for (const auto& tjs : j_obj_array(mjs, "tools")) {
          SessionToolTrace tr;
          tr.call_id = j_str(tjs, "callId");
          tr.name = j_str(tjs, "name");
          tr.arg = j_str(tjs, "arg");
          tr.exit_code = static_cast<int>(j_num(tjs, "exit_code"));
          tr.output = j_str(tjs, "output");
          tr.wall_ms = j_num(tjs, "wall_ms");
          m.tools.push_back(std::move(tr));
        }
        s.messages.push_back(std::move(m));
      }
      loaded.push_back(std::move(s));
    }
    std::sort(loaded.begin(), loaded.end(), [](const ChatSession& a, const ChatSession& b) {
      return a.updated_ms < b.updated_ms;
    });
    for (auto& s : loaded) {
      std::string sid = s.id;
      sessions_[sid] = std::move(s);
      order_.push_back(std::move(sid));
    }
  }

  std::string serialize_session_locked(const ChatSession& s) const {
    std::string run_st = "idle";
    if (!s.active_run_id.empty()) {
      auto rit = runs_.find(s.active_run_id);
      if (rit != runs_.end()) run_st = rit->second->status;
    }
    std::ostringstream oss;
    oss << "{\"id\":\"" << store_json_esc(s.id)
        << "\",\"title\":\"" << store_json_esc(s.title)
        << "\",\"work_dir\":\"" << store_json_esc(s.work_dir)
        << "\",\"checkpoint_id\":\"" << store_json_esc(s.checkpoint_id)
        << "\",\"branch\":\"" << store_json_esc(s.branch)
        << "\",\"active_run_id\":\"" << store_json_esc(s.active_run_id)
        << "\",\"status\":\"" << store_json_esc(run_st)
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
          << ",\"think_ms\":" << std::fixed << std::setprecision(1) << m.think_ms
          << ",\"ts_ms\":" << m.ts_ms
          << ",\"tools\":[";
      for (size_t j = 0; j < m.tools.size(); ++j) {
        const auto& tr = m.tools[j];
        if (j > 0) oss << ",";
        oss << "{\"callId\":\"" << store_json_esc(tr.call_id)
            << "\",\"name\":\"" << store_json_esc(tr.name)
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
  std::unordered_map<std::string, std::shared_ptr<SessionRun>> runs_;
  std::vector<std::string> order_;
};

}  // namespace mrl::raas
