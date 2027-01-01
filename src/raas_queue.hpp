#pragma once
// Pure C++20 Thread-Safe TaskQueue & Group-Aware ReplayQueue for Rollout-as-a-Service (RaaS).
// Zero Python, zero GIL — lock-minimal std::mutex + std::condition_variable + std::priority_queue.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mrl::raas {

struct TrajectoryStep {
  int turn = 1;
  std::string assistant_text;
  std::string bash_cmd;
  int exit_code = 0;
  std::string stdout_str;
  std::string stderr_str;
  double exec_ms = 0.0;
};

struct RolloutTask {
  std::string task_id;
  std::string group_id;
  std::string family;             // Task family for Maxwell's Demon Active Information-Gain Curriculum
  int priority = 10;              // lower = higher priority (0 = recovery/audit, 10 = RL train)
  uint64_t seq = 0;               // FIFO tie-breaker
  float temp = 0.6f;
  int max_turns = 200;
  int max_new_t1 = 128;
  int max_new_tn = 160;
  std::vector<int> prompt_ids;    // Pre-tokenized Turn-1 prompt IDs
  std::string system_prompt;      // Exact system prompt sent to model (shown in full Trajectory context)
  std::string tools_json;         // Exact tools definition JSON sent to model (shown in full Trajectory context)
  std::string prompt_text;        // Human-readable prompt for Harbor Trajectory Viewer
  std::string work_dir;           // Optional sandbox working directory (created if empty)
  std::string setup_cmd;          // Shell command to initialize sandbox environment
  std::string grade_cmd;          // Shell command returning "<frac> <detail>" on stdout
  bool is_solvable = true;        // true = solvable (~80%), false = underdetermined trap (~20%)
  bool is_eval = false;           // true = ZERO-LEAKAGE EVAL lane (never enters ReplayQueue or Trainer!)
};

struct EpisodeResult {
  std::string task_id;
  std::string group_id;
  std::string family;
  int policy_ver = 0;
  bool passed = false;
  float frac = 0.0f;
  float reward = 0.0f;
  bool probed = false;
  bool pivoted = false;
  bool premature = false;
  bool is_solvable = true;
  bool is_eval = false;
  bool said_done = false;
  bool said_unknown = false;
  bool verified_before_done = false;
  bool overconfident = false;
  bool underconfident = false;
  bool stalled = false;
  int unique_probes = 0;
  int turns = 0;
  double wall_s = 0.0;
  std::string node_name;
  std::string detail;
  std::string system_prompt;
  std::string tools_json;
  std::string prompt_text;
  std::vector<TrajectoryStep> steps;
  std::vector<int> full_token_ids;    // Full episode token trajectory for ORPO / KL-RLOO
  std::vector<uint8_t> asst_mask;     // Exact token-level mask: 1 = assistant token, 0 = prompt / <tool_response>
  std::vector<float> old_logps;       // Exact rollout behavior-policy logprobs log pi_old(a_t) for true IS ratio!
  int prompt_len = 0;
};

struct TaskCmp {
  bool operator()(const RolloutTask& a, const RolloutTask& b) const {
    if (a.priority != b.priority) return a.priority > b.priority;
    return a.seq > b.seq;
  }
};

class TaskQueue {
 public:
  // Maxwell's Demon Active Information-Gain Curriculum:
  // Tracks per-family EMA pass_rate and prioritizes the 15%..80% frontier zone (max gradient per FLOP)!
  struct FamilyCurriculum {
    double ema_pass = 0.5;
    double ema_reward = 0.0;
    uint64_t count = 0;
  };

  void record_outcome(const std::string& family, bool passed, float reward) {
    if (family.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& fc = curriculum_[family];
    double alpha = (fc.count < 8) ? (1.0 / static_cast<double>(fc.count + 1)) : 0.12;
    fc.ema_pass = (1.0 - alpha) * fc.ema_pass + alpha * (passed ? 1.0 : 0.0);
    fc.ema_reward = (1.0 - alpha) * fc.ema_reward + alpha * static_cast<double>(reward);
    fc.count++;
  }

  int curriculum_delta_locked(const std::string& family) const {
    if (family.empty()) return 0;
    auto it = curriculum_.find(family);
    if (it == curriculum_.end() || it->second.count < 8) return 0;
    double p = it->second.ema_pass;
    if (p >= 0.15 && p <= 0.80) return -15;  // Frontier zone: maximum learning signal!
    if (p > 0.92 || p < 0.05) return +15;    // Saturated or impossible: deprioritize!
    return 0;
  }

  void push(RolloutTask t) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      t.seq = seq_++;
      if (t.priority > 0) t.priority += curriculum_delta_locked(t.family);
      pq_.push(std::move(t));
      total_pushed_.fetch_add(1, std::memory_order_relaxed);
    }
    cv_.notify_all();
  }

  void push_batch(std::vector<RolloutTask> tasks) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& t : tasks) {
        t.seq = seq_++;
        if (t.priority > 0) t.priority += curriculum_delta_locked(t.family);
        pq_.push(std::move(t));
      }
      total_pushed_.fetch_add(tasks.size(), std::memory_order_relaxed);
    }
    cv_.notify_all();
  }

  std::vector<RolloutTask> pop_up_to(size_t max_n, int timeout_ms = 0) {
    std::unique_lock<std::mutex> lk(mu_);
    if (pq_.empty() && !closed_ && timeout_ms > 0) {
      cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !pq_.empty() || closed_; });
    }
    std::vector<RolloutTask> out;
    out.reserve(std::min(max_n, pq_.size()));
    while (!pq_.empty() && out.size() < max_n) {
      out.push_back(std::move(const_cast<RolloutTask&>(pq_.top())));
      pq_.pop();
    }
    total_popped_.fetch_add(out.size(), std::memory_order_relaxed);
    return out;
  }

  size_t clear() {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = pq_.size();
    while (!pq_.empty()) pq_.pop();
    return n;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  bool is_closed() const {
    std::lock_guard<std::mutex> lk(mu_);
    return closed_;
  }

  size_t pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pq_.size();
  }

  uint64_t total_pushed() const { return total_pushed_.load(std::memory_order_relaxed); }
  uint64_t total_popped() const { return total_popped_.load(std::memory_order_relaxed); }

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::priority_queue<RolloutTask, std::vector<RolloutTask>, TaskCmp> pq_;
  std::unordered_map<std::string, FamilyCurriculum> curriculum_;
  uint64_t seq_ = 0;
  bool closed_ = false;
  std::atomic<uint64_t> total_pushed_{0};
  std::atomic<uint64_t> total_popped_{0};
};

class ReplayQueue {
 public:
  explicit ReplayQueue(int group_size = 4) : group_size_(group_size) {}

  void put(EpisodeResult res) {
    bool became_ready = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      total_episodes_.fetch_add(1, std::memory_order_relaxed);
      auto& g = by_group_[res.group_id];
      g.push_back(std::move(res));
      if (static_cast<int>(g.size()) >= group_size_) {
        std::string gid = g.front().group_id;
        ready_groups_.emplace_back(std::move(gid), std::move(g));
        by_group_.erase(ready_groups_.back().first);
        became_ready = true;
      }
    }
    if (became_ready) cv_.notify_all();
  }

  using Group = std::pair<std::string, std::vector<EpisodeResult>>;

  std::vector<Group> pop_groups(size_t n_groups, int timeout_ms = 300000) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                 [&] { return ready_groups_.size() >= n_groups || closed_; });
    size_t take = std::min(n_groups, ready_groups_.size());
    std::vector<Group> out;
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) out.push_back(std::move(ready_groups_[i]));
    ready_groups_.erase(ready_groups_.begin(), ready_groups_.begin() + take);
    return out;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  size_t ready_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ready_groups_.size();
  }

  uint64_t total_episodes() const { return total_episodes_.load(std::memory_order_relaxed); }

 private:
  int group_size_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_map<std::string, std::vector<EpisodeResult>> by_group_;
  std::vector<Group> ready_groups_;
  bool closed_ = false;
  std::atomic<uint64_t> total_episodes_{0};
};

}  // namespace mrl::raas
