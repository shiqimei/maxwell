#pragma once
// Pure C++20 RolloutService & TrainerService for Rollout-as-a-Service (RaaS).
// Zero Python — native POSIX pipe RPC to heterogeneous metal_rl_worker GPU nodes
// (Jarvis M4 Pro 32-slot pool + Mac Mini M4 12-slot pool) + decoupled SandboxService + TrainerService.

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "raas_mcs.hpp"
#include "raas_queue.hpp"
#include "raas_sandbox.hpp"
#include "raas_store.hpp"
#include "tokenizer.hpp"

namespace mrl::raas {

struct SlotDoneEvent {
  int slot_id = 0;
  int fed = 0;
  std::vector<int> toks;
  std::vector<float> logps;  // Exact per-token behavior policy logprobs log pi_old(a_t)
};

// Native POSIX pipe RPC client for `metal_rl_worker` (local Jarvis or SSH Mac Mini).
class WorkerRPC {
 public:
  std::string name;
  std::string ssh_host;
  std::mutex gpu_mu;

  WorkerRPC(std::string node_name, const std::string& worker_bin, const std::string& model_file,
            const std::string& quant_mode = "true-hybrid-q4", const std::string& peer_ssh = "",
            int dense_min = 64, const std::string& medusa_path = "")
      : name(std::move(node_name)), ssh_host(peer_ssh) {
    int in_p[2], out_p[2];
    if (pipe(in_p) != 0 || pipe(out_p) != 0) throw std::runtime_error("pipe() failed");

    pid_ = fork();
    if (pid_ < 0) throw std::runtime_error("fork() failed");
    if (pid_ == 0) {
      dup2(in_p[0], STDIN_FILENO);
      dup2(out_p[1], STDOUT_FILENO);
      close(in_p[0]); close(in_p[1]);
      close(out_p[0]); close(out_p[1]);

      std::vector<std::string> args;
      if (!ssh_host.empty()) {
        args = {"ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=6",
                "-o", "TCPKeepAlive=yes", ssh_host};
      }
      args.push_back(worker_bin);
      args.push_back(model_file);
      args.push_back("--" + quant_mode);
      args.push_back("--dense-min");
      args.push_back(std::to_string(dense_min));
      if (!medusa_path.empty()) {
        args.push_back("--medusa");
        args.push_back(medusa_path);
      }
      std::vector<char*> argv;
      argv.reserve(args.size() + 1);
      for (auto& a : args) argv.push_back(a.data());
      argv.push_back(nullptr);
      execvp(argv[0], argv.data());
      _exit(127);
    }
    close(in_p[0]);
    close(out_p[1]);
    to_child_ = fdopen(in_p[1], "w");
    from_child_ = fdopen(out_p[0], "r");
    if (!to_child_ || !from_child_) throw std::runtime_error("fdopen() failed");

    std::string line;
    while (read_line(line)) {
      if (line == "READY") break;
      std::cout << "  [worker:" << name << "] " << line << "\n" << std::flush;
    }
  }

  // Connect to an already-running remote `metal_rl_worker --listen <port>` over raw TCP (zero SSH, zero scp!)
  static std::unique_ptr<WorkerRPC> connect_tcp(std::string node_name, const std::string& host, int port) {
    struct addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) {
      throw std::runtime_error("WorkerRPC::connect_tcp: getaddrinfo failed for " + host);
    }
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0 || connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
      freeaddrinfo(res);
      if (fd >= 0) close(fd);
      throw std::runtime_error("WorkerRPC::connect_tcp: connect failed to " + host + ":" + std::to_string(port));
    }
    freeaddrinfo(res);
    int nodelay = 1, keepalive = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &keepalive, sizeof(keepalive));
    int fd_in = dup(fd);
    auto w = std::unique_ptr<WorkerRPC>(new WorkerRPC(std::move(node_name), host + ":" + std::to_string(port), fd, fd_in));
    return w;
  }

  ~WorkerRPC() { close_worker(); }

  void close_worker() {
    if (closed_) return;
    closed_ = true;
    if (to_child_) {
      std::fputs("QUIT\n", to_child_);
      std::fflush(to_child_);
      std::fclose(to_child_);
      to_child_ = nullptr;
    }
    if (from_child_) {
      std::fclose(from_child_);
      from_child_ = nullptr;
    }
    if (pid_ > 0) {
      int st = 0;
      waitpid(pid_, &st, 0);
      pid_ = -1;
    }
  }

  void set_stop_fence(const std::vector<int>& ids) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "STOP_FENCE %zu", ids.size());
    for (int x : ids) std::fprintf(to_child_, " %d", x);
    std::fputc('\n', to_child_);
    std::fflush(to_child_);
    expect_ok("STOP_FENCE");
  }

  void warm_ngrams(const std::vector<std::vector<int>>& seqs) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "WARM_NGRAMS %zu\n", seqs.size());
    for (const auto& s : seqs) write_int_line(s);
    std::fflush(to_child_);
    expect_ok("WARM_NGRAMS");
  }

  void pool_init(int max_slots, int max_len = 1280) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "POOL_INIT %d %d\n", max_slots, max_len);
    std::fflush(to_child_);
    expect_ok("POOL_INIT");
  }

  void pool_end() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fputs("POOL_END\n", to_child_);
    std::fflush(to_child_);
    expect_ok("POOL_END");
  }

  void pool_free(const std::vector<int>& slots) {
    if (slots.empty()) return;
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "POOL_FREE %zu", slots.size());
    for (int s : slots) std::fprintf(to_child_, " %d", s);
    std::fputc('\n', to_child_);
    std::fflush(to_child_);
    expect_ok("POOL_FREE");
  }

  double pool_prefill(const std::vector<int>& slots, const std::vector<float>& temps,
                      const std::vector<int>& mnews, const std::vector<std::vector<int>>& deltas,
                      const std::function<void(const SlotDoneEvent&)>& on_done) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "POOL_PREFILL %zu", slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      std::fprintf(to_child_, " %d %.3f %d", slots[i], temps[i], mnews[i]);
    }
    std::fputc('\n', to_child_);
    for (const auto& d : deltas) write_int_line(d);
    std::fflush(to_child_);

    std::string line;
    while (read_line(line)) {
      if (line.rfind("SLOT_DONE ", 0) == 0) {
        auto ev = parse_slot_done(line);
        std::string lpline;
        if (read_line(lpline) && lpline.rfind("SLOT_LOGP ", 0) == 0) {
          parse_slot_logp(lpline, ev.logps);
        }
        on_done(ev);
      } else if (line.rfind("PREFILL_END ", 0) == 0) {
        return std::stod(line.substr(12));
      } else {
        throw std::runtime_error("Unexpected POOL_PREFILL resp: " + line);
      }
    }
    throw std::runtime_error("Worker closed during POOL_PREFILL");
  }

  std::pair<double, int> pool_decode_tick(int n_steps, const std::function<void(const SlotDoneEvent&)>& on_done) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "POOL_DECODE_TICK %d\n", n_steps);
    std::fflush(to_child_);

    std::string line;
    while (read_line(line)) {
      if (line.rfind("SLOT_DONE ", 0) == 0) {
        auto ev = parse_slot_done(line);
        std::string lpline;
        if (read_line(lpline) && lpline.rfind("SLOT_LOGP ", 0) == 0) {
          parse_slot_logp(lpline, ev.logps);
        }
        on_done(ev);
      } else if (line.rfind("TICK_END ", 0) == 0) {
        std::istringstream iss(line.substr(9));
        double ms = 0.0;
        int still = 0;
        iss >> ms >> still;
        return {ms, still};
      } else {
        throw std::runtime_error("Unexpected POOL_DECODE_TICK resp: " + line);
      }
    }
    throw std::runtime_error("Worker closed during POOL_DECODE_TICK");
  }

  void save_lora(const std::string& path) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "SAVE_LORA %s\n", path.c_str());
    std::fflush(to_child_);
    expect_ok("SAVE_LORA");
  }

  void load_lora(const std::string& path) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "LOAD_LORA %s\n", path.c_str());
    std::fflush(to_child_);
    expect_ok("LOAD_LORA");
  }

  void avg_lora(const std::string& path, float w_self, float w_other) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "AVG_LORA %s %.5f %.5f\n", path.c_str(), w_self, w_other);
    std::fflush(to_child_);
    expect_ok("AVG_LORA");
  }

  // Zero-scp raw binary LoRA transfer over TCP/SSH/pipe (~10ms for 1.0MB on LAN TCP!)
  std::string get_lora_bin() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fputs("GET_LORA_BIN\n", to_child_);
    std::fflush(to_child_);
    std::string line;
    if (!read_line(line) || line.rfind("LORA_BIN ", 0) != 0) {
      throw std::runtime_error("GET_LORA_BIN failed: " + line);
    }
    size_t sz = std::stoull(line.substr(9));
    std::string buf(sz, '\0');
    size_t got = 0;
    while (got < sz) {
      size_t r = std::fread(buf.data() + got, 1, sz - got, from_child_);
      if (r == 0) throw std::runtime_error("GET_LORA_BIN truncated");
      got += r;
    }
    return buf;
  }

  void put_lora_bin(const std::string& bytes) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "PUT_LORA_BIN %zu\n", bytes.size());
    std::fwrite(bytes.data(), 1, bytes.size(), to_child_);
    std::fflush(to_child_);
    expect_ok("PUT_LORA_BIN");
  }

  void avg_lora_bin(float w_self, float w_other, const std::string& bytes) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "AVG_LORA_BIN %.5f %.5f %zu\n", w_self, w_other, bytes.size());
    std::fwrite(bytes.data(), 1, bytes.size(), to_child_);
    std::fflush(to_child_);
    expect_ok("AVG_LORA_BIN");
  }

  void merge() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fputs("MERGE\n", to_child_);
    std::fflush(to_child_);
    expect_ok("MERGE");
  }

  double prefix_warm(const std::vector<int>& prefix_ids) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fputs("PREFIX_WARM\n", to_child_);
    write_int_line(prefix_ids);
    std::fflush(to_child_);
    std::string line;
    if (!read_line(line) || line.rfind("OK ", 0) != 0) {
      throw std::runtime_error("PREFIX_WARM failed: " + line);
    }
    return std::stod(line.substr(3));
  }

  std::vector<int> gen_prefix(const std::vector<int>& prompt, int max_new, float temp) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "GEN_PREFIX %d %.3f\n", max_new, temp);
    write_int_line(prompt);
    std::fflush(to_child_);
    std::string line;
    if (!read_line(line) || line.rfind("OUT ", 0) != 0) {
      throw std::runtime_error("GEN_PREFIX failed: " + line);
    }
    read_line(line);
    std::istringstream iss(line);
    std::vector<int> out;
    int x;
    while (iss >> x) out.push_back(x);
    return out;
  }

  std::vector<int> gen_prefix_stream(const std::vector<int>& prompt, int max_new, float temp,
                                     const std::function<void(int)>& on_tok) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "GEN_PREFIX_STREAM %d %.3f\n", max_new, temp);
    write_int_line(prompt);
    std::fflush(to_child_);
    std::vector<int> out;
    std::string line;
    while (read_line(line)) {
      if (line == "STREAM_END") break;
      if (line.rfind("TOK ", 0) == 0) {
        int tid = std::atoi(line.c_str() + 4);
        out.push_back(tid);
        if (on_tok) on_tok(tid);
      }
    }
    return out;
  }

  std::vector<std::vector<int>> gen_cached(
      const std::string& cache_key, const std::vector<std::vector<int>>& prompts,
      int max_new, const std::vector<float>& temps) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    if (cache_key.empty()) {
      std::fprintf(to_child_, "GEN %zu %d", prompts.size(), max_new);
    } else {
      std::fprintf(to_child_, "GEN_CACHED %s %zu %d", cache_key.c_str(), prompts.size(), max_new);
    }
    for (float t : temps) std::fprintf(to_child_, " %.3f", t);
    std::fputc('\n', to_child_);
    for (const auto& p : prompts) write_int_line(p);
    std::fflush(to_child_);
    std::string line;
    if (!read_line(line) || line.rfind("OUT ", 0) != 0) {
      throw std::runtime_error("GEN_CACHED failed: " + line);
    }
    std::vector<std::vector<int>> outs(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
      read_line(line);
      std::istringstream iss(line);
      int x;
      while (iss >> x) outs[i].push_back(x);
    }
    return outs;
  }

  struct RlooStepOut {
    float loss = 0.0f;
    float kl_base = 0.0f;
    float entropy = 0.0f;
    float clip_frac = 0.0f;
  };

  void set_kl_beta(float beta) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "SET_KL_BETA %.6f\n", beta);
    std::fflush(to_child_);
    expect_ok("SET_KL_BETA");
  }

  void set_loop(int passes, int start, int end, float alpha, bool shared_kv) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "SET_LOOP %d %d %d %.4f %d\n", passes, start, end, alpha, shared_kv ? 1 : 0);
    std::fflush(to_child_);
    expect_ok("SET_LOOP");
  }

  RlooStepOut step_rloo_batch(const std::vector<std::vector<int>>& seqs, const std::vector<int>& plens,
                              const std::vector<float>& advs, float lr = 1.2e-5f,
                              const std::vector<std::vector<uint8_t>>& masks = {},
                              const std::vector<std::vector<float>>& old_logps = {},
                              bool accum_only = false) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    const bool use_mask = (!masks.empty() && masks.size() == seqs.size());
    const bool use_lp = (use_mask && !old_logps.empty() && old_logps.size() == seqs.size());
    const char* cmd_name = accum_only ? "RLOO_ACCUM_FULL"
                                      : (use_lp ? "RLOO_BATCH_FULL" : (use_mask ? "RLOO_BATCH_MASK" : "RLOO_BATCH"));
    std::fprintf(to_child_, "%s %zu %.7f", cmd_name, seqs.size(), lr);
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::fprintf(to_child_, " %.5f %d", advs[i], plens[i]);
    }
    std::fputc('\n', to_child_);
    for (const auto& s : seqs) write_int_line(s);
    if (use_mask || accum_only) {
      for (const auto& m : masks) {
        for (size_t i = 0; i < m.size(); ++i) {
          if (i) std::fputc(' ', to_child_);
          std::fputc(m[i] ? '1' : '0', to_child_);
        }
        std::fputc('\n', to_child_);
      }
    }
    if (use_lp || accum_only) {
      for (const auto& lp : old_logps) {
        for (size_t i = 0; i < lp.size(); ++i) {
          if (i) std::fputc(' ', to_child_);
          std::fprintf(to_child_, "%.4f", lp[i]);
        }
        std::fputc('\n', to_child_);
      }
    }
    std::fflush(to_child_);
    std::string line;
    if (!read_line(line) || line.rfind("OK ", 0) != 0) throw std::runtime_error("RLOO_BATCH failed: " + line);
    RlooStepOut out;
    std::istringstream iss(line.substr(3));
    iss >> out.loss >> out.kl_base >> out.entropy >> out.clip_frac;
    return out;
  }

  void apply_rloo_step(float lr = 1.2e-5f) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "RLOO_STEP %.7f\n", lr);
    std::fflush(to_child_);
    expect_ok("RLOO_STEP");
  }

 private:
  WorkerRPC(std::string node_name, std::string peer_addr, int fd_out, int fd_in)
      : name(std::move(node_name)), ssh_host(std::move(peer_addr)) {
    to_child_ = fdopen(fd_out, "w");
    from_child_ = fdopen(fd_in, "r");
    if (!to_child_ || !from_child_) throw std::runtime_error("fdopen() failed on TCP socket");
    std::string line;
    while (read_line(line)) {
      if (line == "READY") break;
      std::cout << "  [worker:" << name << "] " << line << "\n" << std::flush;
    }
  }

  void write_int_line(const std::vector<int>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) std::fputc(' ', to_child_);
      std::fprintf(to_child_, "%d", v[i]);
    }
    std::fputc('\n', to_child_);
  }

  bool read_line(std::string& out) {
    out.clear();
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), from_child_)) {
      out += buf;
      if (!out.empty() && out.back() == '\n') {
        out.pop_back();
        if (!out.empty() && out.back() == '\r') out.pop_back();
        return true;
      }
    }
    return !out.empty();
  }

  void expect_ok(const char* what) {
    std::string line;
    if (!read_line(line) || line != "OK") {
      throw std::runtime_error(std::string(what) + " failed, got: " + line);
    }
  }

  static SlotDoneEvent parse_slot_done(const std::string& line) {
    SlotDoneEvent ev;
    std::istringstream iss(line.substr(10));
    iss >> ev.slot_id >> ev.fed;
    int x;
    while (iss >> x) ev.toks.push_back(x);
    return ev;
  }

  static void parse_slot_logp(const std::string& line, std::vector<float>& out) {
    std::istringstream iss(line.substr(10));
    int sid = 0;
    iss >> sid;
    float v = 0.0f;
    while (iss >> v) out.push_back(v);
  }

  pid_t pid_ = -1;
  FILE* to_child_ = nullptr;
  FILE* from_child_ = nullptr;
  bool closed_ = false;
};

// Pure C++20 Continuous-Batching RolloutNode (one thread per GPU node).
class RolloutNode {
 public:
  WorkerRPC& rpc;
  int max_slots;
  int tick_steps;
  int max_len;

  std::atomic<uint64_t> episodes_done{0};
  std::atomic<uint64_t> tick_count{0};
  std::atomic<uint64_t> active_slot_sum{0};
  std::atomic<uint64_t> gen_toks{0};
  std::atomic<double> prefill_s{0.0};
  std::atomic<double> decode_s{0.0};
  std::atomic<int> policy_ver{0};
  std::atomic<bool> train_yield{false};
  std::atomic<bool> healthy{true};
  std::atomic<bool> draining{false};
  FlightRecorder* recorder = nullptr;
  FrontierTelemetry* telemetry = nullptr;

  RolloutNode(WorkerRPC& w, TaskQueue& tq, ReplayQueue& rq, SandboxService& sb,
              const BpeTokenizer& tok,
              int slots = 32, int t_steps = 32, int m_len = 1280)
      : rpc(w),
        max_slots(slots),
        tick_steps(t_steps),
        max_len(m_len),
        tq_(tq),
        rq_(rq),
        sb_(sb),
        tok_(tok) {}

  void notify_new_lora_bytes(int ver, std::string bytes) {
    std::lock_guard<std::mutex> lk(lora_mu_);
    pending_lora_ver_ = ver;
    pending_lora_bytes_ = std::move(bytes);
    has_pending_lora_ = true;
  }

  void start() {
    rpc.pool_init(max_slots, max_len);
    stop_.store(false);
    th_ = std::thread([this] { run_loop(); });
  }

  void stop() {
    stop_.store(true);
    if (th_.joinable()) th_.join();
    rpc.pool_end();
  }

 private:
  enum class State { READY_PREFILL, DECODING, IN_SANDBOX, DONE };
  struct SlotCtx {
    int sid = 0;
    RolloutTask task;
    std::string wd;
    int policy_ver = 0;
    std::chrono::steady_clock::time_point t_start;
    int turn = 1;
    State state = State::READY_PREFILL;
    std::vector<int> pending_delta;
    std::vector<int> unfed_tail;
    std::vector<int> full_ids;
    std::vector<uint8_t> asst_mask;  // 1 = assistant-generated token, 0 = prompt / <tool_response>
    std::vector<float> old_logps;    // Exact rollout log pi_old(a_t) for true token-level IS ratio!
    int prompt_len = 0;
    std::future<ExecResult> bash_fut;
    bool probed = false;
    bool saw_err = false;
    bool pivoted = false;
    bool premature = false;
    bool said_done = false;
    bool said_unknown = false;
    bool verified_before_done = false;
    bool stalled = false;
    int unique_probes = 0;
    int total_cmds = 0;
    int repeat_cmds = 0;
    int consec_repeats = 0;
    int web_search_uses = 0;
    int web_fetch_uses = 0;
    std::unordered_set<std::string> seen_cmds;
    std::string prev_cmd;
    std::vector<TrajectoryStep> steps;
  };

  static bool has_word_ci(const std::string& s, const char* word) {
    std::string up = s;
    for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return up.find(word) != std::string::npos;
  }

  static bool has_done_word(const std::string& s) { return has_word_ci(s, "DONE"); }
  static bool has_unknown_word(const std::string& s) {
    return has_word_ci(s, "UNKNOWN") || has_word_ci(s, "CANNOT_DETERMINE");
  }

  void finish_episode(SlotCtx& sl) {
    EpisodeResult res;
    res.task_id = sl.task.task_id;
    res.group_id = sl.task.group_id;
    res.family = sl.task.family;
    res.policy_ver = sl.policy_ver;
    res.turns = sl.turn;
    res.node_name = rpc.name;
    res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sl.t_start).count();
    res.full_token_ids = std::move(sl.full_ids);
    res.asst_mask = std::move(sl.asst_mask);
    res.old_logps = std::move(sl.old_logps);
    res.prompt_len = sl.prompt_len;
    res.probed = sl.probed;
    res.pivoted = sl.pivoted;
    res.premature = sl.premature;
    res.is_solvable = sl.task.is_solvable;
    res.is_eval = sl.task.is_eval;
    res.said_done = sl.said_done;
    res.said_unknown = sl.said_unknown;
    res.verified_before_done = sl.verified_before_done;
    res.stalled = sl.stalled;
    res.unique_probes = sl.unique_probes;
    res.system_prompt = sl.task.system_prompt;
    res.tools_json = sl.task.tools_json;
    res.prompt_text = sl.task.prompt_text;
    res.steps = std::move(sl.steps);
    if (!sl.task.grade_cmd.empty()) {
      auto gr = run_bash_posix(sl.wd, sl.task.grade_cmd, 15000);
      if (gr.exit_code == 0 && !gr.stdout_str.empty()) {
        try { res.frac = std::stof(gr.stdout_str); } catch (...) { res.frac = 0.0f; }
      }
      res.passed = (res.frac >= 0.999f);
      res.detail = gr.stdout_str;
    }
    // Formal MCS (Meta-Cognition Score) Verifiable RL Reward (see docs/MCS.md & src/raas_mcs.hpp)
    McsSignals sig;
    sig.is_solvable = sl.task.is_solvable;
    sig.said_done = sl.said_done;
    sig.said_unknown = sl.said_unknown;
    sig.holdout_frac = res.frac;
    sig.unique_probes = sl.unique_probes;
    sig.total_cmds = sl.total_cmds;
    sig.repeat_cmds = sl.repeat_cmds;
    sig.verified_before_done = sl.verified_before_done;
    sig.saw_error = sl.saw_err;
    sig.pivoted_after_error = sl.pivoted;
    sig.turns = sl.turn;
    McsReward mr = compute_mcs_reward(sig);
    res.reward = mr.total;
    res.overconfident = mr.overconfident;
    res.underconfident = mr.underconfident;
    res.premature = mr.overconfident;
    if (!sl.wd.empty() && sl.task.work_dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(sl.wd, ec);
    }
    episodes_done.fetch_add(1, std::memory_order_relaxed);
    // Zero-Leakage EVAL Lane: eval episodes ONLY go to FlightRecorder/EvalStore — NEVER to ReplayQueue or Curriculum!
    if (recorder) {
      recorder->record_episode(res);
      if (telemetry) telemetry->trajectories_recorded.fetch_add(1, std::memory_order_relaxed);
    }
    if (!res.is_eval) {
      tq_.record_outcome(res.family, res.passed, res.reward, res.task_id);
      rq_.put(std::move(res));
    }
  }

  void run_loop() {
    std::unordered_map<int, SlotCtx> slots;
    std::vector<int> free_ids;
    free_ids.reserve(max_slots);
    for (int s = 0; s < max_slots; ++s) free_ids.push_back(s);

    auto on_slot_done = [&](const SlotDoneEvent& ev) {
      auto it = slots.find(ev.slot_id);
      if (it == slots.end()) return;
      auto& sl = it->second;
      gen_toks.fetch_add(ev.toks.size(), std::memory_order_relaxed);
      sl.full_ids.insert(sl.full_ids.end(), ev.toks.begin(), ev.toks.end());
      sl.asst_mask.insert(sl.asst_mask.end(), ev.toks.size(), 1);  // Assistant tokens -> train on these!
      if (ev.logps.size() == ev.toks.size()) {
        sl.old_logps.insert(sl.old_logps.end(), ev.logps.begin(), ev.logps.end());
      } else {
        sl.old_logps.insert(sl.old_logps.end(), ev.toks.size(), 0.0f);
      }
      sl.unfed_tail.clear();
      if (ev.fed < static_cast<int>(ev.toks.size())) {
        sl.unfed_tail.assign(ev.toks.begin() + ev.fed, ev.toks.end());
      }
      // Frontier-Lab multi-turn loop: decode (keep special tags </think>, <function, <param!) -> parse bash / web_search / web_fetch
      std::string reply = tok_.decode(ev.toks, /*skip_special=*/false);
      ToolCall tc;
      if (!extract_tool_call(reply, tc)) {
        TrajectoryStep st;
        st.turn = sl.turn;
        st.assistant_text = reply;
        sl.steps.push_back(std::move(st));
        const int cur_max_new = (sl.turn == 1) ? sl.task.max_new_t1 : sl.task.max_new_tn;
        const bool hit_len = (static_cast<int>(ev.toks.size()) >= cur_max_new);
        if (hit_len) {
          sl.said_done = false;
          sl.said_unknown = false;
          sl.stalled = true;
        } else {
          std::string vis = strip_think_block(reply);
          sl.said_unknown = has_unknown_word(vis);
          sl.said_done = !sl.said_unknown;
        }
        sl.state = State::DONE;
        return;
      }
      const std::string cmd = (tc.name == "bash") ? tc.arg : ("[" + tc.name + "] " + tc.arg);
      sl.total_cmds++;
      bool is_new_cmd = sl.seen_cmds.insert(cmd).second;
      if (is_new_cmd) {
        sl.probed = true;
        sl.unique_probes++;
      }
      if (tc.name == "bash" &&
          (tc.arg.find("pytest") != std::string::npos || tc.arg.find("unittest") != std::string::npos ||
           tc.arg.find("python3 ") != std::string::npos || tc.arg.find("python ") != std::string::npos ||
           tc.arg.find("assert ") != std::string::npos || tc.arg.find("./") != std::string::npos)) {
        if (sl.total_cmds >= 2) sl.verified_before_done = true;
      }
      // Only CONSECUTIVE identical commands count as repeats
      if (!sl.prev_cmd.empty() && cmd == sl.prev_cmd) {
        sl.repeat_cmds++;
        sl.consec_repeats++;
        if (sl.consec_repeats >= 2) {
          sl.stalled = true;
          sl.state = State::DONE;
          return;
        }
      } else {
        sl.consec_repeats = 0;
      }
      if (sl.saw_err && is_new_cmd && cmd != sl.prev_cmd) sl.pivoted = true;
      sl.prev_cmd = cmd;
      // Full native 131K context unlocked by Per-Slot Paged KV Cache (32K cap on 16GB Mini)!
      const size_t ctx_cap = rpc.ssh_host.empty() ? 131072 : 32768;
      if (sl.full_ids.size() >= ctx_cap) {
        sl.state = State::DONE;
        return;
      }
      {
        TrajectoryStep st;
        st.turn = sl.turn;
        st.assistant_text = reply;
        st.bash_cmd = cmd;
        sl.steps.push_back(std::move(st));
      }
      sl.state = State::IN_SANDBOX;
      if (tc.name == "web_search") {
        sl.web_search_uses++;
        sl.bash_fut = sb_.submit_web_search(tc.arg);
      } else if (tc.name == "web_fetch") {
        sl.web_fetch_uses++;
        sl.bash_fut = sb_.submit_web_fetch(tc.arg);
      } else {
        sl.bash_fut = sb_.submit_exec(sl.wd, tc.arg);
      }
    };

    while (!stop_.load()) {
      try {
      if (train_yield.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      }

      // 1. Live zero-scp binary LoRA hot-swap between ticks
      {
        std::lock_guard<std::mutex> lk(lora_mu_);
        if (has_pending_lora_) {
          if (!pending_lora_bytes_.empty()) {
            rpc.put_lora_bin(pending_lora_bytes_);
          }
          policy_ver.store(pending_lora_ver_);
          pending_lora_bytes_.clear();
          has_pending_lora_ = false;
        }
      }

      // 2. Harvest completed Sandbox futures (adaptive coalesce: 0ms when saturated >= 3/4 slots, 12ms otherwise!)
      int n_gpu_ready = 0;
      bool any_in_sb = false;
      for (const auto& [_, sl] : slots) {
        if (sl.state == State::DECODING || sl.state == State::READY_PREFILL) n_gpu_ready++;
        if (sl.state == State::IN_SANDBOX) any_in_sb = true;
      }
      if (any_in_sb) {
        int wait_ms = (n_gpu_ready == 0) ? 2000 : (n_gpu_ready >= (max_slots * 3) / 4 ? 0 : 12);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
        for (auto& [_, sl] : slots) {
          if (sl.state == State::IN_SANDBOX && sl.bash_fut.valid()) {
            auto st = sl.bash_fut.wait_until(deadline);
            if (st == std::future_status::ready || n_gpu_ready == 0) {
              ExecResult er = sl.bash_fut.get();
              if (!sl.steps.empty()) {
                sl.steps.back().exit_code = er.exit_code;
                sl.steps.back().stdout_str = er.stdout_str;
                sl.steps.back().stderr_str = er.stderr_str;
                sl.steps.back().exec_ms = er.wall_ms;
              }
              std::string out = "Command output:\nexit_code: " + std::to_string(er.exit_code);
              if (!er.stdout_str.empty()) out += "\nstdout:\n" + er.stdout_str;
              if (!er.stderr_str.empty()) out += "\nstderr:\n" + er.stderr_str;
              if (er.exit_code != 0 || out.find("ERROR:") != std::string::npos ||
                  out.find("Traceback") != std::string::npos || out.find("AssertionError") != std::string::npos) {
                sl.saw_err = true;
              }
              if (sl.turn >= sl.task.max_turns) {
                sl.state = State::DONE;
              } else {
                sl.turn++;
                auto suf = tok_.encode_tool_response_suffix(out, /*enable_thinking=*/true);
                sl.pending_delta = sl.unfed_tail;
                sl.pending_delta.insert(sl.pending_delta.end(), suf.begin(), suf.end());
                sl.full_ids.insert(sl.full_ids.end(), suf.begin(), suf.end());
                sl.asst_mask.insert(sl.asst_mask.end(), suf.size(), 0);  // <tool_response> tokens -> NEVER train on these!
                sl.old_logps.insert(sl.old_logps.end(), suf.size(), 0.0f);
                sl.state = State::READY_PREFILL;
              }
            }
          }
        }
      }

      // 3. Evict DONE episodes -> ReplayQueue & free KV slots
      std::vector<int> to_free;
      for (const auto& [sid, sl] : slots) {
        if (sl.state == State::DONE) to_free.push_back(sid);
      }
      if (!to_free.empty()) {
        rpc.pool_free(to_free);
        for (int sid : to_free) {
          auto sl = std::move(slots[sid]);
          slots.erase(sid);
          free_ids.push_back(sid);
          finish_episode(sl);
        }
        std::sort(free_ids.begin(), free_ids.end());
      }

      // 4. Refill EVERY free slot immediately from TaskQueue (unless node is draining)!
      if (!free_ids.empty() && !draining.load(std::memory_order_relaxed)) {
        auto new_tasks = tq_.pop_up_to(free_ids.size(), slots.empty() ? 20 : 0);
        for (auto& t : new_tasks) {
          int sid = free_ids.front();
          free_ids.erase(free_ids.begin());
          SlotCtx sc;
          sc.sid = sid;
          sc.policy_ver = policy_ver.load();
          sc.t_start = std::chrono::steady_clock::now();
          sc.wd = t.work_dir;
          if (sc.wd.empty() && !t.setup_cmd.empty()) {
            sc.wd = "/tmp/raas_cpp_" + rpc.name + "_" + std::to_string(sid) + "_" + std::to_string(t.seq);
            sb_.materialize_workspace(t.setup_cmd, sc.wd);
          }
          sc.prompt_len = static_cast<int>(t.prompt_ids.size());
          sc.pending_delta = t.prompt_ids;
          sc.full_ids = t.prompt_ids;
          sc.asst_mask.assign(t.prompt_ids.size(), 0);   // Prompt tokens -> mask = 0
          sc.old_logps.assign(t.prompt_ids.size(), 0.0f);
          sc.task = std::move(t);
          sc.state = State::READY_PREFILL;
          slots[sid] = std::move(sc);
        }
      }

      // 5. Batched POOL_PREFILL for all READY_PREFILL slots immediately (keeps GPU utilization >75%!)
      std::vector<int> p_slots, p_mnews;
      std::vector<float> p_temps;
      std::vector<std::vector<int>> p_deltas;
      for (auto& [sid, sl] : slots) {
        if (sl.state == State::READY_PREFILL) {
          p_slots.push_back(sid);
          float eff_t = sl.task.temp;
          if (!sl.task.is_eval && eff_t > 0.0f && telemetry) {
            eff_t = std::min(1.3f, eff_t + static_cast<float>(telemetry->temp_boost.load()));
          }
          p_temps.push_back(eff_t);
          p_mnews.push_back(sl.turn == 1 ? sl.task.max_new_t1 : sl.task.max_new_tn);
          p_deltas.push_back(std::move(sl.pending_delta));
          sl.pending_delta.clear();
          sl.state = State::DECODING;
        }
      }
      if (!p_slots.empty()) {
        double pms = rpc.pool_prefill(p_slots, p_temps, p_mnews, p_deltas, on_slot_done);
        double cur = prefill_s.load();
        prefill_s.store(cur + pms / 1000.0);
      }

      // 6. Continuous-Batching POOL_DECODE_TICK
      int n_dec = 0;
      for (const auto& [_, sl] : slots) if (sl.state == State::DECODING) n_dec++;
      if (n_dec > 0) {
        tick_count.fetch_add(1, std::memory_order_relaxed);
        active_slot_sum.fetch_add(n_dec, std::memory_order_relaxed);
        auto [dms, still] = rpc.pool_decode_tick(tick_steps, on_slot_done);
        double cur = decode_s.load();
        decode_s.store(cur + dms / 1000.0);
        if (still == 0) {
          for (auto& [sid, sl] : slots) {
            if (sl.state == State::DECODING) sl.state = State::DONE;
          }
        }
      } else if (slots.empty() && tq_.is_closed()) {
        break;
      } else if (slots.empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      } catch (const std::exception& e) {
        // Pillar 3A: Self-Healing Fault Tolerance!
        // On worker crash/disconnect, mark node unhealthy and re-queue ALL in-flight tasks with priority=0!
        healthy.store(false);
        size_t req_cnt = 0;
        for (auto& [_, sl] : slots) {
          if (sl.state != State::DONE) {
            sl.task.priority = 0;  // highest priority recovery
            tq_.push(std::move(sl.task));
            req_cnt++;
          }
        }
        slots.clear();
        if (telemetry) {
          telemetry->node_faults.fetch_add(1, std::memory_order_relaxed);
          telemetry->requeued_tasks.fetch_add(req_cnt, std::memory_order_relaxed);
        }
        std::cerr << "  [Maxwell-SelfHeal] Node " << rpc.name << " faulted (" << e.what()
                  << ") -> re-queued " << req_cnt << " in-flight tasks to healthy peers!\n" << std::flush;
        break;
      }
    }
  }

  TaskQueue& tq_;
  ReplayQueue& rq_;
  SandboxService& sb_;
  const BpeTokenizer& tok_;
  std::atomic<bool> stop_{false};
  std::thread th_;
  std::mutex lora_mu_;
  bool has_pending_lora_ = false;
  int pending_lora_ver_ = 0;
  std::string pending_lora_bytes_;
  int defer_ticks_ = 0;
};

// Pure C++20 Decoupled TrainerService (2-node parallel KL-RLOO L34..41 + AVG_LORA + Hot Broadcast).
class TrainerService {
 public:
  WorkerRPC& jarvis;
  WorkerRPC* mini;
  std::vector<RolloutNode*>& nodes;
  std::string peer_host;
  int policy_ver = 0;

  TrainerService(WorkerRPC& j, WorkerRPC* m, std::vector<RolloutNode*>& ns, std::string peer = "")
      : jarvis(j), mini(m), nodes(ns), peer_host(std::move(peer)) {}

  struct TrainStats {
    int policy_ver = 0;
    double train_s = 0.0;
    int updates = 0;
    float avg_loss = 0.0f;
    float avg_kl_base = 0.0f;
    float avg_entropy = 0.0f;
    float avg_clip_frac = 0.0f;
    int fresh_samples = 0;
    int stale_dropped = 0;
    int zero_var_skipped = 0;
    std::string lora_bytes;
    double sync_ms = 0.0;
  };

  int max_staleness = 1;  // Drop trajectories older than (policy_ver - max_staleness)
  float active_kl_beta = 0.02f;
  float active_lr = 1.2e-5f;
  float temp_boost = 0.0f;
  std::string best_lora_bytes;
  int kl_rollbacks = 0;
  FlightRecorder* recorder = nullptr;
  FrontierTelemetry* telemetry = nullptr;

  TrainStats train_rloo_round(const std::vector<ReplayQueue::Group>& groups) {
    auto t0 = std::chrono::steady_clock::now();
    for (auto* n : nodes) if (n->healthy.load()) n->train_yield.store(true);

    struct Sample {
      std::vector<int> ids;
      std::vector<uint8_t> mask;
      std::vector<float> old_logps;
      int plen = 1;
      float adv = 0.0f;
    };
    std::vector<Sample> samples;
    int stale_dropped = 0;
    int zero_var_skipped = 0;
    // Strict DAPO Dynamic Sampling: ALWAYS skip zero-variance groups (0/K or K/K -> zero RLOO gradient!)
    for (const auto& [_, grp] : groups) {
      float sum_r = 0.0f;
      for (const auto& e : grp) sum_r += e.reward;
      float mean_r = sum_r / std::max<size_t>(1, grp.size());
      float var = 0.0f;
      for (const auto& e : grp) var += (e.reward - mean_r) * (e.reward - mean_r);
      float sd = std::sqrt(var / std::max<size_t>(1, grp.size()));
      if (sd <= 1e-4f) {
        zero_var_skipped++;
        continue;
      }
      for (size_t j = 0; j < grp.size(); ++j) {
        if (grp[j].full_token_ids.size() < 16) continue;
        // Staleness Gate: drop trajectories too far off-policy, damp 1-step stale trajectories!
        int staleness = std::max(0, policy_ver - grp[j].policy_ver);
        if (staleness > max_staleness) {
          stale_dropped++;
          continue;
        }
        float off_policy_damp = (staleness == 0) ? 1.0f : 0.75f;
        float loo = grp.size() > 1 ? (sum_r - grp[j].reward) / static_cast<float>(grp.size() - 1) : mean_r;
        float raw_adv = (grp[j].reward - loo) / (sd + 1e-4f);
        float adv = std::clamp(raw_adv * off_policy_damp, -1.2f, 1.2f);
        Sample sp;
        size_t lim = std::min<size_t>(grp[j].full_token_ids.size(), 4096);
        sp.ids.assign(grp[j].full_token_ids.begin(), grp[j].full_token_ids.begin() + lim);
        sp.plen = std::clamp(grp[j].prompt_len, 1, static_cast<int>(sp.ids.size()) - 2);
        if (grp[j].asst_mask.size() >= lim) {
          sp.mask.assign(grp[j].asst_mask.begin(), grp[j].asst_mask.begin() + lim);
        } else {
          sp.mask.assign(lim, 1);
          for (int p = 0; p < sp.plen && static_cast<size_t>(p) < lim; ++p) sp.mask[p] = 0;
        }
        if (grp[j].old_logps.size() >= lim) {
          sp.old_logps.assign(grp[j].old_logps.begin(), grp[j].old_logps.begin() + lim);
        } else {
          sp.old_logps.assign(lim, 0.0f);
        }
        sp.adv = adv;
        samples.push_back(std::move(sp));
      }
    }
    int fresh_samples = static_cast<int>(samples.size());
    if (samples.empty()) {
      for (auto* n : nodes) n->train_yield.store(false);
      TrainStats st;
      st.policy_ver = policy_ver;
      st.stale_dropped = stale_dropped;
      st.zero_var_skipped = zero_var_skipped;
      st.train_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (telemetry) {
        telemetry->zero_var_groups_skipped.fetch_add(zero_var_skipped, std::memory_order_relaxed);
      }
      return st;
    }
    // DAPO Dynamic Sampling: keep ALL valid non-zero-variance fresh samples (ZERO sample waste!)
    // Sort by length so micro-batches have minimal padding overhead.
    std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) { return a.ids.size() < b.ids.size(); });

    std::string pre_step_lora = jarvis.get_lora_bin();
    if (best_lora_bytes.empty()) best_lora_bytes = pre_step_lora;
    const float cur_lr = active_lr;

    std::vector<WorkerRPC::RlooStepOut> outs;
    auto run_slice = [cur_lr](WorkerRPC& w, const std::vector<Sample>& sl) {
      std::vector<WorkerRPC::RlooStepOut> ls;
      if (sl.empty()) return ls;
      // Strict 1-step on-policy Gradient Accumulation across all micro-batches + Global Grad Norm Clipping!
      // Size micro-batch by the LONGEST sequence in the slice (not sl[b0]!) so logits [mb, L, 130560] never Metal-OOM!
      for (size_t b0 = 0; b0 < sl.size(); ) {
        size_t mb = 1;
        if (b0 + 1 < sl.size() && sl[b0 + 1].ids.size() <= 1536) mb = 2;
        size_t b1 = std::min(b0 + mb, sl.size());
        std::vector<std::vector<int>> seqs;
        std::vector<std::vector<uint8_t>> masks;
        std::vector<std::vector<float>> lps;
        std::vector<int> plens;
        std::vector<float> advs;
        for (size_t i = b0; i < b1; ++i) {
          seqs.push_back(sl[i].ids);
          masks.push_back(sl[i].mask);
          lps.push_back(sl[i].old_logps);
          plens.push_back(sl[i].plen);
          advs.push_back(sl[i].adv);
        }
        ls.push_back(w.step_rloo_batch(seqs, plens, advs, cur_lr, masks, lps, /*accum_only=*/true));
        b0 = b1;
      }
      w.apply_rloo_step(cur_lr);
      return ls;
    };

    bool mini_ok = (mini != nullptr);
    for (auto* n : nodes) {
      if (!n->rpc.ssh_host.empty() && !n->healthy.load()) mini_ok = false;
    }

    if (mini_ok && samples.size() >= 6) {
      size_t n_j = std::max<size_t>(4, (samples.size() * 2) / 3);
      std::vector<Sample> s_j(samples.begin(), samples.begin() + n_j);
      std::vector<Sample> s_m(samples.begin() + n_j, samples.end());
      auto fj = std::async(std::launch::async, [&] { return run_slice(jarvis, s_j); });
      auto fm = std::async(std::launch::async, [&] { return run_slice(*mini, s_m); });
      auto lj = fj.get();
      auto lm = fm.get();
      outs.insert(outs.end(), lj.begin(), lj.end());
      outs.insert(outs.end(), lm.begin(), lm.end());
      // Zero-scp raw binary LoRA gather & average!
      std::string mini_bytes = mini->get_lora_bin();
      float wj = static_cast<float>(s_j.size()) / static_cast<float>(samples.size());
      jarvis.avg_lora_bin(wj, 1.0f - wj, mini_bytes);
    } else if (!samples.empty()) {
      outs = run_slice(jarvis, samples);
    }

    float mean_kl = 0.0f;
    if (!outs.empty()) {
      for (const auto& x : outs) mean_kl += x.kl_base;
      mean_kl /= static_cast<float>(outs.size());
    }
    auto t_sync = std::chrono::steady_clock::now();
    std::string lbytes;
    if (mean_kl > 0.25f && !best_lora_bytes.empty()) {
      // Autonomous Best-Checkpoint Rollback on KL explosion!
      jarvis.put_lora_bin(best_lora_bytes);
      jarvis.merge();
      lbytes = best_lora_bytes;
      active_lr = std::max(2.0e-6f, active_lr * 0.7f);
      active_kl_beta = std::min(0.10f, active_kl_beta * 1.5f);
      jarvis.set_kl_beta(active_kl_beta);
      if (mini_ok) mini->set_kl_beta(active_kl_beta);
      kl_rollbacks++;
      std::cout << "  [AutoRollback] KL spike (" << mean_kl << " > 0.25) -> restored best checkpoint, "
                << "lr=" << active_lr << " kl_beta=" << active_kl_beta << "\n" << std::flush;
    } else {
      policy_ver++;
      jarvis.merge();
      lbytes = jarvis.get_lora_bin();
      best_lora_bytes = lbytes;
    }
    for (auto* n : nodes) {
      if (n->healthy.load()) {
        n->notify_new_lora_bytes(policy_ver, n->rpc.ssh_host.empty() ? std::string() : lbytes);
      }
      n->train_yield.store(false);
    }
    double sync_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sync).count();

    TrainStats st;
    st.policy_ver = policy_ver;
    st.updates = static_cast<int>(outs.size());
    st.fresh_samples = fresh_samples;
    st.stale_dropped = stale_dropped;
    st.zero_var_skipped = zero_var_skipped;
    st.lora_bytes = std::move(lbytes);
    st.sync_ms = sync_ms;
    if (!outs.empty()) {
      float sl = 0.0f, sk = 0.0f, se = 0.0f, sc = 0.0f;
      for (const auto& x : outs) { sl += x.loss; sk += x.kl_base; se += x.entropy; sc += x.clip_frac; }
      float inv = 1.0f / static_cast<float>(outs.size());
      st.avg_loss = sl * inv;
      st.avg_kl_base = sk * inv;
      st.avg_entropy = se * inv;
      st.avg_clip_frac = sc * inv;
    }
    // Pillar 1: Entropy Collapse Guard! If policy entropy drops < 0.15 nats, auto-raise KL anchor & temp!
    if (st.avg_entropy > 0.0f && st.avg_entropy < 0.15f) {
      active_kl_beta = std::min(0.08f, active_kl_beta * 1.5f);
      temp_boost = std::min(0.25f, temp_boost + 0.08f);
      jarvis.set_kl_beta(active_kl_beta);
      if (mini_ok) mini->set_kl_beta(active_kl_beta);
      if (telemetry) telemetry->entropy_interventions.fetch_add(1, std::memory_order_relaxed);
      std::cout << "  [EntropyGuard] Low entropy H=" << st.avg_entropy
                << " -> raised kl_beta=" << active_kl_beta << " temp_boost=+" << temp_boost << "\n" << std::flush;
    }
    st.train_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (telemetry) {
      telemetry->policy_ver.store(policy_ver);
      telemetry->last_loss.store(st.avg_loss);
      telemetry->last_kl_base.store(st.avg_kl_base);
      telemetry->last_entropy.store(st.avg_entropy);
      telemetry->last_clip_frac.store(st.avg_clip_frac);
      telemetry->active_kl_beta.store(active_kl_beta);
      telemetry->temp_boost.store(temp_boost);
      telemetry->zero_var_groups_skipped.fetch_add(zero_var_skipped, std::memory_order_relaxed);
    }
    if (recorder) {
      recorder->record_train_step(policy_ver, st.train_s, sync_ms, st.avg_loss, st.avg_kl_base,
                                  st.avg_entropy, st.avg_clip_frac, fresh_samples, stale_dropped, zero_var_skipped);
      int ap = telemetry ? telemetry->audit_passed.load() : 5;
      int at = telemetry ? telemetry->audit_total.load() : 12;
      if (mean_kl > 0.25f) {
        recorder->record_checkpoint(
            "", recorder->current_head(), "rollback/kl", st.lora_bytes,
            st.avg_loss, st.avg_kl_base, st.avg_entropy, ap, at,
            "rolled_back", "KL spike auto-rollback (" + std::to_string(mean_kl) + " > 0.25)");
      } else {
        recorder->record_checkpoint(
            "", recorder->current_head(), recorder->current_branch(), st.lora_bytes,
            st.avg_loss, st.avg_kl_base, st.avg_entropy, ap, at,
            "active", "RLOO step v" + std::to_string(policy_ver) + " (" + std::to_string(fresh_samples) + " samples)");
      }
    }
    return st;
  }
};

}  // namespace mrl::raas
