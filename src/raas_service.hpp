#pragma once
// Pure C++20 RolloutService & TrainerService for Rollout-as-a-Service (RaaS).
// Zero Python — native POSIX pipe RPC to heterogeneous metal_rl_worker GPU nodes
// (Jarvis M4 Pro 32-slot pool + Mac Mini M4 12-slot pool) + decoupled SandboxService + TrainerService.

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
#include <vector>

#include "raas_queue.hpp"
#include "raas_sandbox.hpp"

namespace mrl::raas {

struct SlotDoneEvent {
  int slot_id = 0;
  int fed = 0;
  std::vector<int> toks;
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
        args = {"ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", ssh_host};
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
        on_done(parse_slot_done(line));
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
        on_done(parse_slot_done(line));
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

  void merge() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fputs("MERGE\n", to_child_);
    std::fflush(to_child_);
    expect_ok("MERGE");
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

  float step_rloo_batch(const std::vector<std::vector<int>>& seqs, const std::vector<int>& plens,
                        const std::vector<float>& advs, float lr = 1.2e-5f) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    std::fprintf(to_child_, "RLOO_BATCH %zu %.7f", seqs.size(), lr);
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::fprintf(to_child_, " %.5f %d", advs[i], plens[i]);
    }
    std::fputc('\n', to_child_);
    for (const auto& s : seqs) write_int_line(s);
    std::fflush(to_child_);
    std::string line;
    if (!read_line(line) || line.rfind("OK ", 0) != 0) throw std::runtime_error("RLOO_BATCH failed: " + line);
    return std::stof(line.substr(3));
  }

 private:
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

  RolloutNode(WorkerRPC& w, TaskQueue& tq, ReplayQueue& rq, SandboxService& sb,
              std::vector<int> user_turn_suffix_ids,
              int slots = 32, int t_steps = 32, int m_len = 1280)
      : rpc(w),
        max_slots(slots),
        tick_steps(t_steps),
        max_len(m_len),
        tq_(tq),
        rq_(rq),
        sb_(sb),
        turn_suffix_(std::move(user_turn_suffix_ids)) {}

  void notify_new_lora(int ver, const std::string& path) {
    std::lock_guard<std::mutex> lk(lora_mu_);
    pending_lora_ver_ = ver;
    pending_lora_path_ = path;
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
    int prompt_len = 0;
    std::future<ExecResult> bash_fut;
    bool probed = false;
  };

  void finish_episode(SlotCtx& sl) {
    EpisodeResult res;
    res.task_id = sl.task.task_id;
    res.group_id = sl.task.group_id;
    res.policy_ver = sl.policy_ver;
    res.turns = sl.turn;
    res.node_name = rpc.name;
    res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sl.t_start).count();
    res.full_token_ids = std::move(sl.full_ids);
    res.prompt_len = sl.prompt_len;
    res.probed = sl.probed;
    if (!sl.task.grade_cmd.empty()) {
      auto gr = run_bash_posix(sl.wd, sl.task.grade_cmd, 1000);
      if (gr.exit_code == 0 && !gr.stdout_str.empty()) {
        try { res.frac = std::stof(gr.stdout_str); } catch (...) { res.frac = 0.0f; }
      }
      res.passed = (res.frac >= 0.999f);
      res.detail = gr.stdout_str;
    }
    res.reward = res.frac + (res.probed ? 0.1f : -0.3f);
    if (!sl.wd.empty() && sl.task.work_dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(sl.wd, ec);
    }
    episodes_done.fetch_add(1, std::memory_order_relaxed);
    rq_.put(std::move(res));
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
      sl.unfed_tail.clear();
      if (ev.fed < static_cast<int>(ev.toks.size())) {
        sl.unfed_tail.assign(ev.toks.begin() + ev.fed, ev.toks.end());
      }
      if (sl.turn >= sl.task.max_turns) {
        sl.state = State::DONE;
        return;
      }
      // Dispatch real POSIX sandbox step asynchronously while GPU keeps running!
      sl.probed = true;
      sl.state = State::IN_SANDBOX;
      std::string cmd = sl.task.setup_cmd.empty() ? "echo ok" : "./mystery 1 || true";
      sl.bash_fut = sb_.submit_exec(sl.wd, cmd);
    };

    while (!stop_.load()) {
      if (train_yield.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      }

      // 1. Live LoRA hot-swap between ticks
      {
        std::lock_guard<std::mutex> lk(lora_mu_);
        if (has_pending_lora_) {
          if (pending_lora_path_ != "__ALREADY_MERGED__") {
            rpc.load_lora(pending_lora_path_);
          }
          policy_ver.store(pending_lora_ver_);
          has_pending_lora_ = false;
        }
      }

      // 2. Harvest completed Sandbox futures (35ms coalesce window -> keeps full_pool = 100%!)
      bool has_gpu_work = false;
      bool any_in_sb = false;
      for (const auto& [_, sl] : slots) {
        if (sl.state == State::DECODING || sl.state == State::READY_PREFILL) has_gpu_work = true;
        if (sl.state == State::IN_SANDBOX) any_in_sb = true;
      }
      if (any_in_sb) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(has_gpu_work ? 35 : 2000);
        for (auto& [_, sl] : slots) {
          if (sl.state == State::IN_SANDBOX && sl.bash_fut.valid()) {
            auto st = sl.bash_fut.wait_until(deadline);
            if (st == std::future_status::ready || !has_gpu_work) {
              (void)sl.bash_fut.get();
              sl.turn++;
              sl.pending_delta = sl.unfed_tail;
              sl.pending_delta.insert(sl.pending_delta.end(), turn_suffix_.begin(), turn_suffix_.end());
              sl.full_ids.insert(sl.full_ids.end(), turn_suffix_.begin(), turn_suffix_.end());
              sl.state = State::READY_PREFILL;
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

      // 4. Refill EVERY free slot immediately from TaskQueue!
      if (!free_ids.empty()) {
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
            std::filesystem::create_directories(sc.wd);
            (void)run_bash_posix(sc.wd, t.setup_cmd, 1000);
          }
          sc.prompt_len = static_cast<int>(t.prompt_ids.size());
          sc.pending_delta = t.prompt_ids;
          sc.full_ids = t.prompt_ids;
          sc.task = std::move(t);
          sc.state = State::READY_PREFILL;
          slots[sid] = std::move(sc);
        }
      }

      // 5. Batched POOL_PREFILL for all READY_PREFILL slots
      std::vector<int> p_slots, p_mnews;
      std::vector<float> p_temps;
      std::vector<std::vector<int>> p_deltas;
      for (auto& [sid, sl] : slots) {
        if (sl.state == State::READY_PREFILL) {
          p_slots.push_back(sid);
          p_temps.push_back(sl.task.temp);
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
        auto [dms, _] = rpc.pool_decode_tick(tick_steps, on_slot_done);
        double cur = decode_s.load();
        decode_s.store(cur + dms / 1000.0);
      } else if (slots.empty() && tq_.is_closed()) {
        break;
      } else if (slots.empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
  }

  TaskQueue& tq_;
  ReplayQueue& rq_;
  SandboxService& sb_;
  std::vector<int> turn_suffix_;
  std::atomic<bool> stop_{false};
  std::thread th_;
  std::mutex lora_mu_;
  bool has_pending_lora_ = false;
  int pending_lora_ver_ = 0;
  std::string pending_lora_path_;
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
    int fresh_samples = 0;
    int stale_dropped = 0;
    std::string lora_path;
  };

  int max_staleness = 1;  // Drop trajectories older than (policy_ver - max_staleness)

  TrainStats train_rloo_round(const std::vector<ReplayQueue::Group>& groups) {
    auto t0 = std::chrono::steady_clock::now();
    for (auto* n : nodes) n->train_yield.store(true);

    struct Sample {
      std::vector<int> ids;
      int plen = 1;
      float adv = 0.0f;
    };
    std::vector<Sample> samples;
    int stale_dropped = 0;
    for (const auto& [_, grp] : groups) {
      float sum_r = 0.0f;
      for (const auto& e : grp) sum_r += e.reward;
      float mean_r = sum_r / std::max<size_t>(1, grp.size());
      float var = 0.0f;
      for (const auto& e : grp) var += (e.reward - mean_r) * (e.reward - mean_r);
      float sd = std::sqrt(var / std::max<size_t>(1, grp.size()));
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
        float raw_adv = sd > 1e-4f ? (grp[j].reward - loo) / (sd + 1e-4f) : 0.25f;
        float adv = std::clamp(raw_adv * off_policy_damp, -1.2f, 1.2f);
        Sample sp;
        size_t lim = std::min<size_t>(grp[j].full_token_ids.size(), 512);
        sp.ids.assign(grp[j].full_token_ids.begin(), grp[j].full_token_ids.begin() + lim);
        sp.plen = std::clamp(grp[j].prompt_len, 1, static_cast<int>(sp.ids.size()) - 2);
        sp.adv = adv;
        samples.push_back(std::move(sp));
      }
    }
    int fresh_samples = static_cast<int>(samples.size());
    std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) { return std::abs(a.adv) > std::abs(b.adv); });
    if (samples.size() > 12) samples.resize(12);
    std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) { return a.ids.size() < b.ids.size(); });

    std::vector<float> losses;
    auto run_slice = [](WorkerRPC& w, const std::vector<Sample>& sl) {
      std::vector<float> ls;
      for (size_t b0 = 0; b0 < sl.size(); b0 += 4) {
        size_t b1 = std::min(b0 + 4, sl.size());
        std::vector<std::vector<int>> seqs;
        std::vector<int> plens;
        std::vector<float> advs;
        for (size_t i = b0; i < b1; ++i) {
          seqs.push_back(sl[i].ids);
          plens.push_back(sl[i].plen);
          advs.push_back(sl[i].adv);
        }
        ls.push_back(w.step_rloo_batch(seqs, plens, advs, 1.2e-5f));
      }
      return ls;
    };

    if (mini && !peer_host.empty() && samples.size() >= 6) {
      size_t n_j = std::max<size_t>(4, (samples.size() * 2) / 3);
      std::vector<Sample> s_j(samples.begin(), samples.begin() + n_j);
      std::vector<Sample> s_m(samples.begin() + n_j, samples.end());
      auto fj = std::async(std::launch::async, [&] { return run_slice(jarvis, s_j); });
      auto fm = std::async(std::launch::async, [&] { return run_slice(*mini, s_m); });
      auto lj = fj.get();
      auto lm = fm.get();
      losses.insert(losses.end(), lj.begin(), lj.end());
      losses.insert(losses.end(), lm.begin(), lm.end());
      mini->save_lora("/tmp/mini_lora_cpp.safetensors");
      std::string scpc = "scp -q " + peer_host + ":/tmp/mini_lora_cpp.safetensors /tmp/mini_lora_cpp.safetensors";
      (void)std::system(scpc.c_str());
      float wj = static_cast<float>(s_j.size()) / static_cast<float>(samples.size());
      jarvis.avg_lora("/tmp/mini_lora_cpp.safetensors", wj, 1.0f - wj);
    } else if (!samples.empty()) {
      losses = run_slice(jarvis, samples);
    }

    policy_ver++;
    jarvis.merge();
    std::string lpath = "/tmp/lora_raas_cpp_v" + std::to_string(policy_ver) + ".safetensors";
    jarvis.save_lora(lpath);
    if (mini && !peer_host.empty()) {
      std::string scpc = "scp -q " + lpath + " " + peer_host + ":" + lpath;
      (void)std::system(scpc.c_str());
    }
    for (auto* n : nodes) {
      n->notify_new_lora(policy_ver, n->rpc.ssh_host.empty() ? "__ALREADY_MERGED__" : lpath);
      n->train_yield.store(false);
    }

    TrainStats st;
    st.policy_ver = policy_ver;
    st.updates = static_cast<int>(losses.size());
    st.fresh_samples = fresh_samples;
    st.stale_dropped = stale_dropped;
    st.lora_path = lpath;
    if (!losses.empty()) {
      float s = 0.0f;
      for (float x : losses) s += x;
      st.avg_loss = s / static_cast<float>(losses.size());
    }
    st.train_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
  }
};

}  // namespace mrl::raas
