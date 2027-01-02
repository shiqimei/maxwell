#pragma once
// 100% Pure C++20 Frontier-Lab Persistence, Flight Recorder, Atomic Checkpointing & Telemetry Store.
// - FlightRecorder: append-only JSONL trajectory & training forensics (`trajectories.jsonl`, `train_log.jsonl`)
// - CheckpointManager: atomic write-then-rename (`policy_vN.safetensors`, `best_policy.safetensors`, `state.json`)
// - FrontierTelemetry: thread-safe live metrics snapshot for `/metrics` (Prometheus) & `/metrics.json`

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "raas_mcs.hpp"
#include "raas_queue.hpp"

namespace mrl::raas {

inline std::string store_json_esc(const std::string& s) {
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

struct FrontierTelemetry {
  std::atomic<int> policy_ver{0};
  std::atomic<double> last_loss{0.0};
  std::atomic<double> last_kl_base{0.0};
  std::atomic<double> last_entropy{0.0};
  std::atomic<double> last_clip_frac{0.0};
  std::atomic<double> active_kl_beta{0.02};
  std::atomic<double> temp_boost{0.0};
  std::atomic<int> audit_passed{0};
  std::atomic<int> audit_total{12};
  std::atomic<uint64_t> audit_rollbacks{0};
  std::atomic<uint64_t> entropy_interventions{0};
  std::atomic<uint64_t> zero_var_groups_skipped{0};
  std::atomic<uint64_t> node_faults{0};
  std::atomic<uint64_t> requeued_tasks{0};
  std::atomic<uint64_t> trajectories_recorded{0};
  std::atomic<uint64_t> checkpoints_saved{0};
};

class FlightRecorder {
  struct TrialRecord {
    int64_t ts_ms = 0;
    size_t n_toks = 0;
    size_t n_steps = 0;     // transcript length, even when steps were evicted from RAM
    int64_t file_off = -1;  // byte offset of this trial's line in trajectories.jsonl
    EpisodeResult ep;
  };

 public:
  static constexpr size_t kMaxTrials = 20000;     // trial summaries kept in RAM
  static constexpr size_t kMaxTranscripts = 600;  // newest trials whose full steps stay in RAM

  explicit FlightRecorder(std::string dir = "") : dir_(std::move(dir)) {
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(dir_, ec);
      traj_path_ = dir_ + "/trajectories.jsonl";
      train_path_ = dir_ + "/train_log.jsonl";
      ckpt_dir_ = dir_ + "/checkpoints";
      ckpt_dag_path_ = ckpt_dir_ + "/dag.jsonl";
      std::filesystem::create_directories(ckpt_dir_, ec);
      load_from_disk();
      load_checkpoints();
    }
  }

  bool enabled() const { return !dir_.empty(); }

  void record_episode(const EpisodeResult& ep) {
    std::lock_guard<std::mutex> lk(mu_);
    // Update live in-memory Harbor store (Datasets / Tasks / Trials / Trajectories)
    auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count();
    TrialRecord tr;
    tr.ts_ms = ts;
    tr.ep = ep;
    tr.ep.full_token_ids.clear();  // keep RAM tiny; keep full human-readable steps!
    tr.ep.asst_mask.clear();
    tr.ep.old_logps.clear();
    tr.n_toks = ep.full_token_ids.size();
    tr.n_steps = ep.steps.size();
    if (!dir_.empty()) {
      // The line is appended below under the same lock, so the current size is exactly where it will start.
      std::error_code ec;
      auto sz = std::filesystem::exists(traj_path_, ec) ? std::filesystem::file_size(traj_path_, ec) : 0;
      if (!ec) tr.file_off = static_cast<int64_t>(sz);
    }
    insert_trial_locked(std::move(tr));
    McsSignals sig;
    sig.is_solvable = ep.is_solvable;
    sig.said_done = ep.said_done;
    sig.said_unknown = ep.said_unknown;
    sig.holdout_frac = ep.frac;
    sig.unique_probes = ep.unique_probes;
    sig.verified_before_done = ep.verified_before_done;
    sig.pivoted_after_error = ep.pivoted;
    sig.turns = ep.turns;
    if (ep.is_eval) eval_mcs_agg_.add(sig);
    else mcs_agg_.add(sig);

    if (dir_.empty()) return;
    // Compute exact token-level uncertainty metrics from behavior policy logprobs (assistant tokens only)
    double mean_nll = 0.0, p90_nll = 0.0, high_ent_frac = 0.0;
    size_t n_asst_toks = 0;
    {
      std::vector<float> nlls;
      const size_t n = std::min(ep.old_logps.size(), ep.asst_mask.size());
      nlls.reserve(n);
      double sum_nll = 0.0;
      size_t high_cnt = 0;
      for (size_t i = 0; i < n; ++i) {
        if (ep.asst_mask[i] == 1 && ep.old_logps[i] < 0.0f) {
          float nll = -ep.old_logps[i];
          nlls.push_back(nll);
          sum_nll += nll;
          if (nll > 1.0f) ++high_cnt;
        }
      }
      n_asst_toks = nlls.size();
      if (n_asst_toks > 0) {
        mean_nll = sum_nll / static_cast<double>(n_asst_toks);
        high_ent_frac = static_cast<double>(high_cnt) / static_cast<double>(n_asst_toks);
        size_t idx90 = static_cast<size_t>(0.9 * static_cast<double>(n_asst_toks - 1));
        std::nth_element(nlls.begin(), nlls.begin() + idx90, nlls.end());
        p90_nll = nlls[idx90];
      }
    }
    std::ofstream ofs(traj_path_, std::ios::app);
    if (!ofs) return;
    ofs << "{\"ts_ms\":" << ts
        << ",\"task_id\":\"" << store_json_esc(ep.task_id) << "\""
        << ",\"group_id\":\"" << store_json_esc(ep.group_id) << "\""
        << ",\"family\":\"" << store_json_esc(ep.family) << "\""
        << ",\"node\":\"" << store_json_esc(ep.node_name) << "\""
        << ",\"policy_ver\":" << ep.policy_ver
        << ",\"turns\":" << ep.turns
        << ",\"passed\":" << (ep.passed ? "true" : "false")
        << ",\"frac\":" << std::fixed << std::setprecision(4) << ep.frac
        << ",\"reward\":" << ep.reward
        << ",\"n_asst_toks\":" << n_asst_toks
        << ",\"mean_nll\":" << std::setprecision(4) << mean_nll
        << ",\"p90_nll\":" << std::setprecision(4) << p90_nll
        << ",\"high_ent_frac\":" << std::setprecision(4) << high_ent_frac
        << ",\"probed\":" << (ep.probed ? "true" : "false")
        << ",\"unique_probes\":" << ep.unique_probes
        << ",\"verified\":" << (ep.verified_before_done ? "true" : "false")
        << ",\"pivoted\":" << (ep.pivoted ? "true" : "false")
        << ",\"is_solvable\":" << (ep.is_solvable ? "true" : "false")
        << ",\"is_eval\":" << (ep.is_eval ? "true" : "false")
        << ",\"said_done\":" << (ep.said_done ? "true" : "false")
        << ",\"said_unknown\":" << (ep.said_unknown ? "true" : "false")
        << ",\"overconf\":" << (ep.overconfident ? "true" : "false")
        << ",\"underconf\":" << (ep.underconfident ? "true" : "false")
        << ",\"stalled\":" << (ep.stalled ? "true" : "false")
        << ",\"wall_s\":" << std::setprecision(3) << ep.wall_s
        << ",\"n_toks\":" << ep.full_token_ids.size()
        << ",\"prompt_len\":" << ep.prompt_len
        << ",\"system_prompt\":\"" << store_json_esc(ep.system_prompt) << "\""
        << ",\"tools\":\"" << store_json_esc(ep.tools_json) << "\""
        << ",\"prompt\":\"" << store_json_esc(ep.prompt_text) << "\""
        << ",\"steps\":[";
    for (size_t i = 0; i < ep.steps.size(); ++i) {
      if (i) ofs << ',';
      const auto& st = ep.steps[i];
      ofs << "{\"turn\":" << st.turn
          << ",\"assistant\":\"" << store_json_esc(st.assistant_text) << "\""
          << ",\"bash_cmd\":\"" << store_json_esc(st.bash_cmd) << "\""
          << ",\"exit_code\":" << st.exit_code
          << ",\"stdout\":\"" << store_json_esc(st.stdout_str) << "\""
          << ",\"stderr\":\"" << store_json_esc(st.stderr_str) << "\""
          << ",\"exec_ms\":" << st.exec_ms << "}";
    }
    ofs << "]}\n";
  }

  McsSummary mcs_summary(int audit_passed, int audit_total) const {
    std::lock_guard<std::mutex> lk(mu_);
    return mcs_agg_.finalize(audit_passed, audit_total);
  }

  // Harbor-compatible GET /api/datasets
  std::string datasets_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    struct DS { int total = 0, solv = 0, passed = 0, overc = 0, underc = 0; double rew = 0, turns = 0; };
    std::map<std::string, DS> by_fam;
    for (const auto& [_, tr] : trial_by_id_) {
      std::string fam = tr.ep.family.empty() ? "default" : tr.ep.family;
      auto& d = by_fam[fam];
      d.total++;
      if (tr.ep.is_solvable) d.solv++;
      if (tr.ep.passed) d.passed++;
      if (tr.ep.overconfident) d.overc++;
      if (tr.ep.underconfident) d.underc++;
      d.rew += tr.ep.reward;
      d.turns += tr.ep.turns;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << "{\"datasets\":[";
    bool first = true;
    for (const auto& [name, d] : by_fam) {
      if (!first) oss << ',';
      first = false;
      double pr = d.total ? static_cast<double>(d.passed) / d.total : 0.0;
      const char* band = (d.total < 8) ? "WARMUP" : (pr >= 0.15 && pr <= 0.80 ? "FRONTIER" : (pr > 0.80 ? "MASTERED" : "HARD"));
      oss << "{\"name\":\"" << store_json_esc(name) << "\""
          << ",\"trials\":" << d.total
          << ",\"solvable\":" << d.solv
          << ",\"underdetermined\":" << (d.total - d.solv)
          << ",\"pass_rate\":" << pr
          << ",\"avg_reward\":" << (d.total ? d.rew / d.total : 0.0)
          << ",\"avg_turns\":" << (d.total ? d.turns / d.total : 0.0)
          << ",\"overconf\":" << d.overc
          << ",\"underconf\":" << d.underc
          << ",\"curriculum_band\":\"" << band << "\"}";
    }
    oss << "]}";
    return oss.str();
  }

  // Harbor-compatible GET /api/tasks
  std::string tasks_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    struct TK { std::string family; bool solvable = true; int trials = 0, passed = 0, last_ver = 0; double rew = 0, turns = 0; };
    std::map<std::string, TK> by_grp;
    for (const auto& [_, tr] : trial_by_id_) {
      std::string gid = tr.ep.group_id.empty() ? tr.ep.task_id : tr.ep.group_id;
      auto& t = by_grp[gid];
      t.family = tr.ep.family;
      t.solvable = tr.ep.is_solvable;
      t.trials++;
      if (tr.ep.passed) t.passed++;
      t.last_ver = std::max(t.last_ver, tr.ep.policy_ver);
      t.rew += tr.ep.reward;
      t.turns += tr.ep.turns;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << "{\"tasks\":[";
    bool first = true;
    for (const auto& [gid, t] : by_grp) {
      if (!first) oss << ',';
      first = false;
      oss << "{\"task_id\":\"" << store_json_esc(gid) << "\""
          << ",\"dataset\":\"" << store_json_esc(t.family) << "\""
          << ",\"is_solvable\":" << (t.solvable ? "true" : "false")
          << ",\"trials\":" << t.trials
          << ",\"pass_rate\":" << (t.trials ? static_cast<double>(t.passed) / t.trials : 0.0)
          << ",\"avg_reward\":" << (t.trials ? t.rew / t.trials : 0.0)
          << ",\"avg_turns\":" << (t.trials ? t.turns / t.trials : 0.0)
          << ",\"policy_ver\":" << t.last_ver << "}";
    }
    oss << "]}";
    return oss.str();
  }

  // GET /api/trials query (all fields optional). Filtering, sorting and paging happen server-side so the UI
  // can reach every trial kept in RAM (kMaxTrials), not just the newest page.
  struct TrialQuery {
    size_t offset = 0;
    size_t limit = 200;
    std::string q;        // substring over trial id / task / dataset / node
    std::string outcome;  // passed | failed | overconf | underconf | stalled | verified
    std::string dataset;  // exact dataset (family)
    std::string group;    // exact group id (RLOO siblings of one task)
    std::string lane;     // train | eval
    bool transcript_only = false;
    std::string sort = "ts";  // ts | reward | wall | turns | frac | dataset
    bool asc = false;
  };

  std::string trials_json(const TrialQuery& tq) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto lower = [](std::string x) { for (auto& c : x) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return x; };
    const std::string needle = lower(tq.q);
    std::vector<const TrialRecord*> base;  // matches everything except the outcome filter (for per-outcome counts)
    base.reserve(recent_ids_.size());
    for (const auto& id : recent_ids_) {
      auto it = trial_by_id_.find(id);
      if (it == trial_by_id_.end()) continue;
      const auto& tr = it->second;
      const auto& e = tr.ep;
      if (!tq.dataset.empty() && e.family != tq.dataset) continue;
      if (!tq.group.empty() && e.group_id != tq.group) continue;
      if (tq.lane == "eval" && !e.is_eval) continue;
      if (tq.lane == "train" && e.is_eval) continue;
      if (tq.transcript_only && tr.n_steps == 0) continue;
      if (!needle.empty() && lower(e.task_id + " " + e.group_id + " " + e.family + " " + e.node_name).find(needle) == std::string::npos) continue;
      base.push_back(&tr);
    }
    auto match = [](const TrialRecord& tr, const std::string& o) {
      const auto& e = tr.ep;
      if (o.empty() || o == "all") return true;
      if (o == "passed") return e.passed;
      if (o == "failed") return !e.passed;
      if (o == "overconf") return e.overconfident;
      if (o == "underconf") return e.underconfident;
      if (o == "stalled") return e.stalled;
      if (o == "verified") return e.verified_before_done;
      return true;
    };
    std::vector<const TrialRecord*> rows;
    rows.reserve(base.size());
    for (auto* tr : base) if (match(*tr, tq.outcome)) rows.push_back(tr);
    if (tq.sort != "ts" || tq.asc) {
      auto key = [&](const TrialRecord* t) -> double {
        const auto& e = t->ep;
        if (tq.sort == "reward") return e.reward;
        if (tq.sort == "wall") return e.wall_s;
        if (tq.sort == "turns") return e.turns;
        if (tq.sort == "frac") return e.frac;
        return static_cast<double>(t->ts_ms);
      };
      std::stable_sort(rows.begin(), rows.end(), [&](const TrialRecord* x, const TrialRecord* y) {
        if (tq.sort == "dataset") return tq.asc ? x->ep.family < y->ep.family : x->ep.family > y->ep.family;
        return tq.asc ? key(x) < key(y) : key(x) > key(y);
      });
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << "{\"total\":" << rows.size() << ",\"offset\":" << tq.offset
        << ",\"limit\":" << tq.limit << ",\"retained\":" << recent_ids_.size() << ",\"counts\":{";
    const char* outs[] = {"all", "passed", "failed", "overconf", "underconf", "stalled", "verified"};
    for (size_t k = 0; k < 7; ++k) {
      size_t c = 0;
      for (auto* tr : base) if (match(*tr, outs[k])) c++;
      oss << (k ? "," : "") << "\"" << outs[k] << "\":" << c;
    }
    oss << "},\"trials\":[";
    size_t end = std::min(rows.size(), tq.offset + tq.limit);
    for (size_t i = tq.offset; i < end; ++i) {
      if (i > tq.offset) oss << ',';
      write_trial_row(oss, *rows[i]);
    }
    oss << "]}";
    return oss.str();
  }

  static void write_trial_row(std::ostringstream& oss, const TrialRecord& tr) {
    const auto& e = tr.ep;
    oss << "{\"trial_id\":\"" << store_json_esc(e.task_id) << "\""
        << ",\"task_id\":\"" << store_json_esc(e.group_id) << "\""
        << ",\"dataset\":\"" << store_json_esc(e.family) << "\""
        << ",\"node\":\"" << store_json_esc(e.node_name) << "\""
        << ",\"policy_ver\":" << e.policy_ver
        << ",\"turns\":" << e.turns
        << ",\"steps_count\":" << tr.n_steps
        << ",\"has_transcript\":" << (tr.n_steps > 0 ? "true" : "false")
        << ",\"passed\":" << (e.passed ? "true" : "false")
        << ",\"frac\":" << e.frac
        << ",\"reward\":" << e.reward
        << ",\"is_solvable\":" << (e.is_solvable ? "true" : "false")
        << ",\"is_eval\":" << (e.is_eval ? "true" : "false")
        << ",\"unique_probes\":" << e.unique_probes
        << ",\"verified\":" << (e.verified_before_done ? "true" : "false")
        << ",\"pivoted\":" << (e.pivoted ? "true" : "false")
        << ",\"said_done\":" << (e.said_done ? "true" : "false")
        << ",\"said_unknown\":" << (e.said_unknown ? "true" : "false")
        << ",\"overconf\":" << (e.overconfident ? "true" : "false")
        << ",\"underconf\":" << (e.underconfident ? "true" : "false")
        << ",\"stalled\":" << (e.stalled ? "true" : "false")
        << ",\"wall_s\":" << e.wall_s
        << ",\"n_toks\":" << tr.n_toks
        << ",\"ts_ms\":" << tr.ts_ms << "}";
  }

  // Harbor ATIF-compatible GET /api/trials/<trial_id> (Full multi-turn Agent Trajectory!)
  std::string trial_trajectory_json(const std::string& trial_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = trial_by_id_.find(trial_id);
    if (it == trial_by_id_.end()) return "";
    const auto& tr = it->second;
    const auto& e = tr.ep;
    std::vector<TrajectoryStep> disk_steps;
    if (e.steps.empty() && tr.n_steps > 0) disk_steps = load_steps_locked(tr);
    const auto& steps = e.steps.empty() ? disk_steps : e.steps;
    size_t siblings = 0;
    if (!e.group_id.empty())
      for (const auto& [_, o] : trial_by_id_) if (o.ep.group_id == e.group_id) siblings++;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "{\"trial_id\":\"" << store_json_esc(e.task_id) << "\""
        << ",\"task_id\":\"" << store_json_esc(e.group_id) << "\""
        << ",\"dataset\":\"" << store_json_esc(e.family) << "\""
        << ",\"node\":\"" << store_json_esc(e.node_name) << "\""
        << ",\"policy_ver\":" << e.policy_ver
        << ",\"turns\":" << e.turns
        << ",\"passed\":" << (e.passed ? "true" : "false")
        << ",\"frac\":" << e.frac
        << ",\"reward\":" << e.reward
        << ",\"is_solvable\":" << (e.is_solvable ? "true" : "false")
        << ",\"unique_probes\":" << e.unique_probes
        << ",\"verified\":" << (e.verified_before_done ? "true" : "false")
        << ",\"pivoted\":" << (e.pivoted ? "true" : "false")
        << ",\"said_done\":" << (e.said_done ? "true" : "false")
        << ",\"said_unknown\":" << (e.said_unknown ? "true" : "false")
        << ",\"overconf\":" << (e.overconfident ? "true" : "false")
        << ",\"underconf\":" << (e.underconfident ? "true" : "false")
        << ",\"wall_s\":" << e.wall_s
        << ",\"n_toks\":" << tr.n_toks
        << ",\"system_prompt\":\"" << store_json_esc(e.system_prompt) << "\""
        << ",\"tools\":\"" << store_json_esc(e.tools_json) << "\""
        << ",\"prompt\":\"" << store_json_esc(e.prompt_text) << "\""
        << ",\"stalled\":" << (e.stalled ? "true" : "false")
        << ",\"ts_ms\":" << tr.ts_ms
        << ",\"steps_count\":" << tr.n_steps
        << ",\"group_size\":" << siblings
        << ",\"steps\":[";
    for (size_t i = 0; i < steps.size(); ++i) {
      if (i) oss << ',';
      const auto& st = steps[i];
      oss << "{\"turn\":" << st.turn
          << ",\"assistant\":\"" << store_json_esc(st.assistant_text) << "\""
          << ",\"bash_cmd\":\"" << store_json_esc(st.bash_cmd) << "\""
          << ",\"exit_code\":" << st.exit_code
          << ",\"stdout\":\"" << store_json_esc(st.stdout_str) << "\""
          << ",\"stderr\":\"" << store_json_esc(st.stderr_str) << "\""
          << ",\"exec_ms\":" << st.exec_ms << "}";
    }
    oss << "]}";
    return oss.str();
  }

  void record_train_step(int ver, double train_s, double sync_ms, float loss, float kl_base,
                         float entropy, float clip_frac, int fresh, int stale_drop, int skipped_zv) {
    if (dir_.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    std::ofstream ofs(train_path_, std::ios::app);
    if (!ofs) return;
    auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count();
    ofs << "{\"ts_ms\":" << ts
        << ",\"event\":\"train\""
        << ",\"policy_ver\":" << ver
        << ",\"train_s\":" << std::fixed << std::setprecision(3) << train_s
        << ",\"sync_ms\":" << std::setprecision(2) << sync_ms
        << ",\"loss\":" << std::setprecision(5) << loss
        << ",\"kl_base\":" << kl_base
        << ",\"entropy\":" << entropy
        << ",\"clip_frac\":" << clip_frac
        << ",\"fresh\":" << fresh
        << ",\"stale_drop\":" << stale_drop
        << ",\"zero_var_skip\":" << skipped_zv
        << "}\n";
  }

  void record_audit(const std::string& label, int passed, int total, double wall_s, bool accepted, bool rolled_back) {
    if (dir_.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    std::ofstream ofs(train_path_, std::ios::app);
    if (!ofs) return;
    auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count();
    ofs << "{\"ts_ms\":" << ts
        << ",\"event\":\"audit\""
        << ",\"label\":\"" << label << "\""
        << ",\"passed\":" << passed
        << ",\"total\":" << total
        << ",\"wall_s\":" << std::fixed << std::setprecision(3) << wall_s
        << ",\"accepted\":" << (accepted ? "true" : "false")
        << ",\"rolled_back\":" << (rolled_back ? "true" : "false")
        << "}\n";
  }

  // ---- Git-like LoRA Diff-Patch Checkpoint DAG ----
  struct CheckpointNode {
    std::string id;
    std::string parent_id;
    std::string branch = "main";
    std::string sha = "00000000";
    std::string base_model = "MiniCPM5-2B";
    size_t size_kb = 0;
    float loss = 0.0f;
    float kl_base = 0.0f;
    float entropy = 0.0f;
    int audit_passed = 5;
    int audit_total = 12;
    std::string status = "active";  // "base", "active", "rolled_back", "snapshot"
    std::string note;
    int64_t ts_ms = 0;
  };

  std::string next_ckpt_id(const std::string& suffix = "") const {
    std::lock_guard<std::mutex> lk(mu_);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "ckpt_%03zu", ckpt_nodes_.size());
    return std::string(buf) + suffix;
  }

  std::string current_head() const {
    std::lock_guard<std::mutex> lk(mu_);
    return head_id_;
  }

  std::string current_branch() const {
    std::lock_guard<std::mutex> lk(mu_);
    return head_branch_;
  }

  std::string record_checkpoint(const std::string& id, const std::string& parent_id,
                                const std::string& branch, const std::string& lora_bytes,
                                float loss, float kl_base, float entropy,
                                int audit_passed, int audit_total,
                                const std::string& status, const std::string& note) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : lora_bytes) { h ^= c; h *= 1099511628211ULL; }
    std::string salt = (parent_id.empty() ? head_id_ : parent_id) + "|" + branch + "|" + std::to_string(now_ms);
    for (unsigned char c : salt) { h ^= c; h *= 1099511628211ULL; }
    char sbuf[16];
    std::snprintf(sbuf, sizeof(sbuf), "%08llx", static_cast<unsigned long long>(h & 0xffffffffULL));
    std::string short_hash = lora_bytes.empty() ? "00000000" : std::string(sbuf);

    CheckpointNode nd;
    nd.id = id.empty() ? ("ckpt_" + short_hash) : id;
    nd.parent_id = parent_id.empty() ? head_id_ : parent_id;
    nd.branch = branch.empty() ? head_branch_ : branch;
    nd.sha = short_hash;
    nd.size_kb = (lora_bytes.size() + 1023) / 1024;
    nd.loss = loss;
    nd.kl_base = kl_base;
    nd.entropy = entropy;
    nd.audit_passed = audit_passed;
    nd.audit_total = audit_total;
    nd.status = status;
    nd.note = note;
    nd.ts_ms = now_ms;

    if (!ckpt_dir_.empty() && !lora_bytes.empty()) {
      std::ofstream bf(ckpt_dir_ + "/lora_" + nd.id + ".bin", std::ios::binary);
      if (bf) bf.write(lora_bytes.data(), static_cast<std::streamsize>(lora_bytes.size()));
    }
    if (!ckpt_dag_path_.empty()) {
      std::ofstream ofs(ckpt_dag_path_, std::ios::app);
      if (ofs) {
        ofs << "{\"id\":\"" << store_json_esc(nd.id)
            << "\",\"parent_id\":\"" << store_json_esc(nd.parent_id)
            << "\",\"branch\":\"" << store_json_esc(nd.branch)
            << "\",\"sha\":\"" << nd.sha
            << "\",\"base_model\":\"" << nd.base_model
            << "\",\"size_kb\":" << nd.size_kb
            << ",\"loss\":" << std::fixed << std::setprecision(5) << nd.loss
            << ",\"kl_base\":" << nd.kl_base
            << ",\"entropy\":" << nd.entropy
            << ",\"audit_passed\":" << nd.audit_passed
            << ",\"audit_total\":" << nd.audit_total
            << ",\"status\":\"" << store_json_esc(nd.status)
            << "\",\"note\":\"" << store_json_esc(nd.note)
            << "\",\"ts_ms\":" << nd.ts_ms << "}\n";
      }
    }
    ckpt_nodes_.push_back(nd);
    if (status != "rolled_back") {
      head_id_ = nd.id;
      head_branch_ = nd.branch;
      branches_[nd.branch] = nd.id;
      save_head_locked();
    }
    return nd.id;
  }

  bool create_branch(const std::string& name, const std::string& from_id, bool do_checkout = true) {
    std::lock_guard<std::mutex> lk(mu_);
    if (name.empty()) return false;
    std::string target = from_id.empty() ? head_id_ : from_id;
    bool exists = false;
    for (const auto& nd : ckpt_nodes_) {
      if (nd.id == target) { exists = true; break; }
    }
    if (!exists) return false;
    branches_[name] = target;
    if (do_checkout) {
      head_id_ = target;
      head_branch_ = name;
    }
    save_head_locked();
    return true;
  }

  bool resolve_branch_tip(const std::string& branch, std::string& out_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = branches_.find(branch);
    if (it == branches_.end()) return false;
    out_id = it->second;
    return true;
  }

  bool load_checkpoint_bytes(const std::string& id, std::string& out_bytes, std::string& out_branch) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& nd : ckpt_nodes_) {
      if (nd.id == id) {
        out_branch = nd.branch;
        if (nd.status == "base" || nd.size_kb == 0) {
          out_bytes.clear();
          return true;
        }
        std::ifstream bf(ckpt_dir_ + "/lora_" + id + ".bin", std::ios::binary);
        if (!bf) return false;
        out_bytes.assign((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());
        return !out_bytes.empty();
      }
    }
    return false;
  }

  void set_head(const std::string& id, const std::string& branch = "") {
    std::lock_guard<std::mutex> lk(mu_);
    head_id_ = id;
    if (!branch.empty()) {
      head_branch_ = branch;
      if (branches_.find(branch) == branches_.end()) branches_[branch] = id;
    }
    save_head_locked();
  }

  std::string checkpoints_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream oss;
    oss << "{\"head\":\"" << store_json_esc(head_id_)
        << "\",\"branch\":\"" << store_json_esc(head_branch_)
        << "\",\"base_model\":\"MiniCPM5-2B\",\"base_size_mb\":5030,\"branches\":[";
    bool first_b = true;
    for (const auto& [bname, btip] : branches_) {
      if (!first_b) oss << ",";
      first_b = false;
      oss << "{\"name\":\"" << store_json_esc(bname)
          << "\",\"head\":\"" << store_json_esc(btip)
          << "\",\"active\":" << (bname == head_branch_ ? "true" : "false") << "}";
    }
    oss << "],\"nodes\":[";
    for (size_t i = 0; i < ckpt_nodes_.size(); ++i) {
      const auto& nd = ckpt_nodes_[i];
      if (i > 0) oss << ",";
      oss << "{\"id\":\"" << store_json_esc(nd.id)
          << "\",\"parent_id\":\"" << store_json_esc(nd.parent_id)
          << "\",\"branch\":\"" << store_json_esc(nd.branch)
          << "\",\"sha\":\"" << nd.sha
          << "\",\"size_kb\":" << nd.size_kb
          << ",\"loss\":" << std::fixed << std::setprecision(5) << nd.loss
          << ",\"kl_base\":" << nd.kl_base
          << ",\"entropy\":" << nd.entropy
          << ",\"audit_passed\":" << nd.audit_passed
          << ",\"audit_total\":" << nd.audit_total
          << ",\"status\":\"" << store_json_esc(nd.status)
          << "\",\"note\":\"" << store_json_esc(nd.note)
          << "\",\"is_head\":" << (nd.id == head_id_ ? "true" : "false")
          << ",\"ts_ms\":" << nd.ts_ms << "}";
    }
    oss << "]}";
    return oss.str();
  }

  // GET /api/train/history -> JSON array of recent train & audit events for live Web UI curves!
  std::string train_history_json(size_t max_rows = 200) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> lines;
    if (!train_path_.empty()) {
      std::ifstream ifs(train_path_);
      std::string line;
      while (std::getline(ifs, line)) {
        if (!line.empty() && line.front() == '{') lines.push_back(std::move(line));
      }
    }
    size_t start = (lines.size() > max_rows) ? (lines.size() - max_rows) : 0;
    std::ostringstream oss;
    oss << "{\"steps\":[";
    for (size_t i = start; i < lines.size(); ++i) {
      if (i > start) oss << ",";
      oss << lines[i];
    }
    oss << "]}";
    return oss.str();
  }

  // Zero-Leakage GET /api/evals (Per-dataset pass rate + overall summary + eval trials!)
  std::string evals_json(int audit_passed = 5, int audit_total = 12, bool include_trials = true) const {
    std::lock_guard<std::mutex> lk(mu_);
    struct ED {
      int total = 0, passed = 0, overc = 0, underc = 0, last_ver = 0;
      double frac_sum = 0, rew = 0, turns = 0, wall = 0;
    };
    std::map<std::string, ED> by_ds;
    int tot_all = 0, pass_all = 0;
    for (const auto& [_, tr] : eval_by_id_) {
      const auto& e = tr.ep;
      std::string ds = e.family.empty() ? "eval_default" : e.family;
      auto& d = by_ds[ds];
      d.total++;
      tot_all++;
      if (e.passed) { d.passed++; pass_all++; }
      if (e.overconfident) d.overc++;
      if (e.underconfident) d.underc++;
      d.last_ver = std::max(d.last_ver, e.policy_ver);
      d.frac_sum += e.frac;
      d.rew += e.reward;
      d.turns += e.turns;
      d.wall += e.wall_s;
    }
    auto emcs = eval_mcs_agg_.finalize(audit_passed, std::max(1, audit_total));
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "{\"summary\":{\"total_trials\":" << tot_all
        << ",\"total_passed\":" << pass_all
        << ",\"overall_pass_rate\":" << (tot_all ? static_cast<double>(pass_all) / tot_all : 0.0)
        << ",\"datasets_count\":" << by_ds.size()
        << ",\"mcs\":" << emcs.mcs_total
        << ",\"discovery\":" << (emcs.discovery * 100.0)
        << ",\"calibration_f1\":" << (emcs.calibration_f1 * 100.0)
        << ",\"discipline\":" << (emcs.discipline * 100.0) << "}"
        << ",\"datasets\":[";
    bool first = true;
    for (const auto& [name, d] : by_ds) {
      if (!first) oss << ',';
      first = false;
      oss << "{\"dataset\":\"" << store_json_esc(name) << "\""
          << ",\"total\":" << d.total
          << ",\"passed\":" << d.passed
          << ",\"pass_rate\":" << (d.total ? static_cast<double>(d.passed) / d.total : 0.0)
          << ",\"avg_frac\":" << (d.total ? d.frac_sum / d.total : 0.0)
          << ",\"avg_reward\":" << (d.total ? d.rew / d.total : 0.0)
          << ",\"avg_turns\":" << (d.total ? d.turns / d.total : 0.0)
          << ",\"avg_wall_s\":" << (d.total ? d.wall / d.total : 0.0)
          << ",\"overconf\":" << d.overc
          << ",\"underconf\":" << d.underc
          << ",\"policy_ver\":" << d.last_ver << "}";
    }
    oss << "],\"trials\":[";
    size_t n = 0;
    for (const auto& id : eval_ids_) {
      if (!include_trials) break;  // UI pages eval trials through /api/trials?lane=eval instead
      auto it = eval_by_id_.find(id);
      if (it == eval_by_id_.end()) continue;
      if (n++) oss << ',';
      const auto& tr = it->second;
      const auto& e = tr.ep;
      oss << "{\"trial_id\":\"" << store_json_esc(e.task_id) << "\""
          << ",\"dataset\":\"" << store_json_esc(e.family) << "\""
          << ",\"node\":\"" << store_json_esc(e.node_name) << "\""
          << ",\"policy_ver\":" << e.policy_ver
          << ",\"turns\":" << e.turns
          << ",\"passed\":" << (e.passed ? "true" : "false")
          << ",\"frac\":" << e.frac
          << ",\"reward\":" << e.reward
          << ",\"is_solvable\":" << (e.is_solvable ? "true" : "false")
          << ",\"unique_probes\":" << e.unique_probes
          << ",\"verified\":" << (e.verified_before_done ? "true" : "false")
          << ",\"overconf\":" << (e.overconfident ? "true" : "false")
          << ",\"underconf\":" << (e.underconfident ? "true" : "false")
          << ",\"stalled\":" << (e.stalled ? "true" : "false")
          << ",\"wall_s\":" << e.wall_s << "}";
    }
    oss << "]}";
    return oss.str();
  }

 private:
  static std::string j_str(const std::string& s, const std::string& key, size_t from = 0) {
    std::string pat = "\"" + key + "\":\"";
    size_t p = s.find(pat, from);
    if (p == std::string::npos) return "";
    p += pat.size();
    std::string out;
    while (p < s.size()) {
      char c = s[p++];
      if (c == '"') break;
      if (c == '\\' && p < s.size()) {
        char e = s[p++];
        if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else out.push_back(e);
      } else {
        out.push_back(c);
      }
    }
    return out;
  }

  static double j_num(const std::string& s, const std::string& key, double def = 0.0, size_t from = 0) {
    std::string pat = "\"" + key + "\":";
    size_t p = s.find(pat, from);
    if (p == std::string::npos) return def;
    p += pat.size();
    try { return std::stod(s.substr(p)); } catch (...) { return def; }
  }

  static bool j_bool(const std::string& s, const std::string& key, bool def = false, size_t from = 0) {
    std::string pat = "\"" + key + "\":";
    size_t p = s.find(pat, from);
    if (p == std::string::npos) return def;
    p += pat.size();
    if (s.compare(p, 4, "true") == 0) return true;
    if (s.compare(p, 5, "false") == 0) return false;
    return def;
  }

  // Parse one trajectories.jsonl line (summary + steps[] when present).
  static bool parse_trial_line(const std::string& line, TrialRecord& tr) {
    tr.ts_ms = static_cast<int64_t>(j_num(line, "ts_ms", 0));
    tr.n_toks = static_cast<size_t>(j_num(line, "n_toks", 0));
    auto& e = tr.ep;
    e.task_id = j_str(line, "task_id");
    if (e.task_id.empty()) return false;
    e.group_id = j_str(line, "group_id");
    e.family = j_str(line, "family");
    e.node_name = j_str(line, "node");
    e.policy_ver = static_cast<int>(j_num(line, "policy_ver", 0));
    e.turns = static_cast<int>(j_num(line, "turns", 1));
    e.passed = j_bool(line, "passed", false);
    e.frac = static_cast<float>(j_num(line, "frac", 0.0));
    e.reward = static_cast<float>(j_num(line, "reward", 0.0));
    e.probed = j_bool(line, "probed", false);
    e.unique_probes = static_cast<int>(j_num(line, "unique_probes", 0));
    e.verified_before_done = j_bool(line, "verified", false);
    e.pivoted = j_bool(line, "pivoted", false);
    e.is_solvable = j_bool(line, "is_solvable", true);
    e.is_eval = j_bool(line, "is_eval", false);
    // Heuristic fallback for pre-v29 eval lines written before is_eval field was logged
    if (!e.is_eval && (e.family == "humanevalfix" || e.family == "mbpp-agent" || e.family == "quixbugs" ||
                       e.family == "swe-repo-bugfix" || e.family == "terminal-bench" || e.family == "mcs-ood-discovery")) {
      e.is_eval = true;
    }
    e.said_done = j_bool(line, "said_done", false);
    e.said_unknown = j_bool(line, "said_unknown", false);
    e.overconfident = j_bool(line, "overconf", false);
    e.underconfident = j_bool(line, "underconf", false);
    e.stalled = j_bool(line, "stalled", false);
    e.wall_s = j_num(line, "wall_s", 0.0);
    e.prompt_len = static_cast<int>(j_num(line, "prompt_len", 0));
    e.system_prompt = j_str(line, "system_prompt");
    e.tools_json = j_str(line, "tools");
    e.prompt_text = j_str(line, "prompt");

    // Parse persisted steps[] array if present
    size_t sp = line.find("\"steps\":[");
    if (sp != std::string::npos) {
      size_t pos = sp + 9;
      while (pos < line.size()) {
        size_t ob = line.find('{', pos);
        if (ob == std::string::npos) break;
        int depth = 0;
        bool in_s = false;
        size_t end = ob;
        while (end < line.size()) {
          char c = line[end++];
          if (in_s) { if (c == '\\' && end < line.size()) end++; else if (c == '"') in_s = false; }
          else { if (c == '"') in_s = true; else if (c == '{') depth++; else if (c == '}') { if (--depth == 0) break; } }
        }
        std::string obj = line.substr(ob, end - ob);
        TrajectoryStep st;
        st.turn = static_cast<int>(j_num(obj, "turn", 1));
        st.assistant_text = j_str(obj, "assistant");
        st.bash_cmd = j_str(obj, "bash_cmd");
        st.exit_code = static_cast<int>(j_num(obj, "exit_code", 0));
        st.stdout_str = j_str(obj, "stdout");
        st.stderr_str = j_str(obj, "stderr");
        st.exec_ms = j_num(obj, "exec_ms", 0.0);
        e.steps.push_back(std::move(st));
        pos = end;
      }
    }

    tr.n_steps = e.steps.size();
    return true;
  }

  // Insert/replace a trial (caller holds mu_). Re-runs of the same id move to the front instead of duplicating.
  // Full steps are kept for the newest kMaxTranscripts trials only; older ones are re-read from disk on demand.
  void insert_trial_locked(TrialRecord tr) {
    const std::string id = tr.ep.task_id;
    if (tr.n_steps == 0) tr.n_steps = tr.ep.steps.size();
    if (trial_by_id_.count(id)) {
      auto pos = std::find(recent_ids_.begin(), recent_ids_.end(), id);
      if (pos != recent_ids_.end()) recent_ids_.erase(pos);
    }
    if (tr.ep.is_eval) {
      TrialRecord lite = tr;
      lite.ep.steps.clear();
      lite.ep.steps.shrink_to_fit();
      if (eval_by_id_.count(id)) {
        auto pos = std::find(eval_ids_.begin(), eval_ids_.end(), id);
        if (pos != eval_ids_.end()) eval_ids_.erase(pos);
      }
      eval_ids_.push_front(id);
      eval_by_id_[id] = std::move(lite);
      while (eval_ids_.size() > kMaxTrials) { eval_by_id_.erase(eval_ids_.back()); eval_ids_.pop_back(); }
    }
    recent_ids_.push_front(id);
    trial_by_id_[id] = std::move(tr);
    if (recent_ids_.size() > kMaxTranscripts) {
      auto it = trial_by_id_.find(recent_ids_[kMaxTranscripts]);
      if (it != trial_by_id_.end() && it->second.file_off >= 0 && !it->second.ep.steps.empty()) {
        it->second.ep.steps.clear();
        it->second.ep.steps.shrink_to_fit();
      }
    }
    while (recent_ids_.size() > kMaxTrials) { trial_by_id_.erase(recent_ids_.back()); recent_ids_.pop_back(); }
  }

  // Steps for a trial whose transcript was evicted from RAM: re-read its jsonl line (caller holds mu_).
  std::vector<TrajectoryStep> load_steps_locked(const TrialRecord& tr) const {
    if (tr.file_off < 0 || traj_path_.empty()) return {};
    std::ifstream ifs(traj_path_);
    ifs.seekg(tr.file_off);
    std::string line;
    if (!std::getline(ifs, line)) return {};
    TrialRecord tmp;
    if (!parse_trial_line(line, tmp) || tmp.ep.task_id != tr.ep.task_id) return {};
    return std::move(tmp.ep.steps);
  }

  void load_from_disk() {
    if (traj_path_.empty() || !std::filesystem::exists(traj_path_)) return;
    std::ifstream ifs(traj_path_);
    std::string line;
    std::streamoff off = 0;
    while (true) {
      off = ifs.tellg();
      if (!std::getline(ifs, line)) break;
      if (line.size() < 10 || line[0] != '{') continue;
      TrialRecord tr;
      if (!parse_trial_line(line, tr)) continue;
      tr.file_off = static_cast<int64_t>(off);
      const auto& e = tr.ep;
      McsSignals sig;
      sig.is_solvable = e.is_solvable;
      sig.said_done = e.said_done;
      sig.said_unknown = e.said_unknown;
      sig.holdout_frac = e.frac;
      sig.unique_probes = e.unique_probes;
      sig.verified_before_done = e.verified_before_done;
      sig.pivoted_after_error = e.pivoted;
      sig.turns = e.turns;
      if (e.is_eval) eval_mcs_agg_.add(sig);
      else mcs_agg_.add(sig);
      insert_trial_locked(std::move(tr));
    }
  }

  void save_head_locked() {
    if (ckpt_dir_.empty()) return;
    std::ofstream hf(ckpt_dir_ + "/HEAD");
    if (hf) hf << head_id_ << "\n" << head_branch_ << "\n";
    std::ofstream bf(ckpt_dir_ + "/branches.tsv");
    if (bf) {
      for (const auto& [bname, btip] : branches_) bf << bname << "\t" << btip << "\n";
    }
  }

  void load_checkpoints() {
    auto get_s = [](const std::string& js, const std::string& key) -> std::string {
      std::string pat = "\"" + key + "\":\"";
      size_t p = js.find(pat);
      if (p == std::string::npos) return "";
      size_t s = p + pat.size();
      size_t e = js.find('"', s);
      return (e != std::string::npos) ? js.substr(s, e - s) : "";
    };
    auto get_n = [](const std::string& js, const std::string& key) -> double {
      std::string pat = "\"" + key + "\":";
      size_t p = js.find(pat);
      if (p == std::string::npos) return 0.0;
      try { return std::stod(js.substr(p + pat.size())); } catch (...) { return 0.0; }
    };
    if (!ckpt_dag_path_.empty()) {
      std::ifstream ifs(ckpt_dag_path_);
      std::string line;
      while (std::getline(ifs, line)) {
        if (line.empty() || line.front() != '{') continue;
        CheckpointNode nd;
        nd.id = get_s(line, "id");
        if (nd.id.empty()) continue;
        nd.parent_id = get_s(line, "parent_id");
        nd.branch = get_s(line, "branch");
        if (nd.branch.empty()) nd.branch = "main";
        nd.sha = get_s(line, "sha");
        nd.size_kb = static_cast<size_t>(get_n(line, "size_kb"));
        nd.loss = static_cast<float>(get_n(line, "loss"));
        nd.kl_base = static_cast<float>(get_n(line, "kl_base"));
        nd.entropy = static_cast<float>(get_n(line, "entropy"));
        nd.audit_passed = static_cast<int>(get_n(line, "audit_passed"));
        nd.audit_total = static_cast<int>(get_n(line, "audit_total"));
        nd.status = get_s(line, "status");
        nd.note = get_s(line, "note");
        nd.ts_ms = static_cast<int64_t>(get_n(line, "ts_ms"));
        ckpt_nodes_.push_back(std::move(nd));
      }
    }
    if (ckpt_nodes_.empty()) {
      CheckpointNode root;
      root.id = "ckpt_00000000";
      root.parent_id = "";
      root.branch = "main";
      root.sha = "00000000";
      root.size_kb = 0;
      root.audit_passed = 5;
      root.audit_total = 12;
      root.status = "base";
      root.note = "Frozen BF16 MiniCPM5-2B base model (0 KB LoRA diff)";
      root.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
      ckpt_nodes_.push_back(root);
      if (!ckpt_dag_path_.empty()) {
        std::ofstream ofs(ckpt_dag_path_, std::ios::app);
        if (ofs) {
          ofs << "{\"id\":\"ckpt_00000000\",\"parent_id\":\"\",\"branch\":\"main\",\"sha\":\"00000000\","
              << "\"base_model\":\"MiniCPM5-2B\",\"size_kb\":0,\"loss\":0,\"kl_base\":0,\"entropy\":0,"
              << "\"audit_passed\":5,\"audit_total\":12,\"status\":\"base\","
              << "\"note\":\"Frozen BF16 MiniCPM5-2B base model (0 KB LoRA diff)\",\"ts_ms\":" << root.ts_ms << "}\n";
        }
      }
      head_id_ = "ckpt_00000000";
      head_branch_ = "main";
      branches_["main"] = "ckpt_00000000";
      save_head_locked();
    } else {
      for (const auto& nd : ckpt_nodes_) {
        if (nd.status != "rolled_back") branches_[nd.branch] = nd.id;
      }
      if (branches_.find("main") == branches_.end()) branches_["main"] = ckpt_nodes_.front().id;
      std::ifstream bf(ckpt_dir_ + "/branches.tsv");
      if (bf) {
        std::string bline;
        while (std::getline(bf, bline)) {
          size_t tab = bline.find('\t');
          if (tab != std::string::npos && tab > 0 && tab + 1 < bline.size()) {
            branches_[bline.substr(0, tab)] = bline.substr(tab + 1);
          }
        }
      }
      head_id_ = ckpt_nodes_.back().id;
      head_branch_ = ckpt_nodes_.back().branch;
      std::ifstream hf(ckpt_dir_ + "/HEAD");
      if (hf) {
        std::string hid, hbr;
        if (std::getline(hf, hid) && !hid.empty()) head_id_ = hid;
        if (std::getline(hf, hbr) && !hbr.empty()) head_branch_ = hbr;
      }
    }
  }

  std::string dir_;
  std::string traj_path_;
  std::string train_path_;
  std::string ckpt_dir_;
  std::string ckpt_dag_path_;
  std::string head_id_ = "ckpt_00000000";
  std::string head_branch_ = "main";
  std::map<std::string, std::string> branches_;
  std::vector<CheckpointNode> ckpt_nodes_;
  mutable std::mutex mu_;
  std::deque<std::string> recent_ids_;
  std::unordered_map<std::string, TrialRecord> trial_by_id_;
  std::deque<std::string> eval_ids_;
  std::unordered_map<std::string, TrialRecord> eval_by_id_;
  McsAggregator mcs_agg_;
  McsAggregator eval_mcs_agg_;
};

class CheckpointManager {
 public:
  explicit CheckpointManager(std::string dir = "") : dir_(std::move(dir)) {
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(dir_, ec);
    }
  }

  bool enabled() const { return !dir_.empty(); }
  const std::string& dir() const { return dir_; }

  static bool atomic_write_bytes(const std::string& path, const std::string& data) {
    std::string tmp = path + ".tmp";
    {
      std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
      if (!ofs) return false;
      ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
      ofs.flush();
      if (!ofs.good()) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
  }

  bool save_policy(int policy_ver, int audit_passed, int audit_total, const std::string& lora_bytes, bool is_best) {
    if (dir_.empty() || lora_bytes.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    std::string vpath = dir_ + "/policy_v" + std::to_string(policy_ver) + ".safetensors";
    bool ok = atomic_write_bytes(vpath, lora_bytes);
    if (ok && is_best) {
      ok = atomic_write_bytes(dir_ + "/best_policy.safetensors", lora_bytes);
    }
    if (ok) {
      std::ostringstream js;
      js << "{\"policy_ver\":" << policy_ver
         << ",\"audit_passed\":" << audit_passed
         << ",\"audit_total\":" << audit_total
         << ",\"best_file\":\"best_policy.safetensors\"}\n";
      atomic_write_bytes(dir_ + "/state.json", js.str());
    }
    return ok;
  }

  struct ResumeState {
    bool found = false;
    int policy_ver = 0;
    std::string lora_bytes;
  };

  ResumeState load_latest() const {
    ResumeState rs;
    if (dir_.empty()) return rs;
    std::string bpath = dir_ + "/best_policy.safetensors";
    if (!std::filesystem::exists(bpath)) return rs;
    std::ifstream ifs(bpath, std::ios::binary | std::ios::ate);
    if (!ifs) return rs;
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    rs.lora_bytes.resize(sz);
    ifs.read(rs.lora_bytes.data(), static_cast<std::streamsize>(sz));
    rs.found = !rs.lora_bytes.empty();

    std::ifstream sfs(dir_ + "/state.json");
    if (sfs) {
      std::string content((std::istreambuf_iterator<char>(sfs)), std::istreambuf_iterator<char>());
      size_t p = content.find("\"policy_ver\":");
      if (p != std::string::npos) {
        try { rs.policy_ver = std::stoi(content.substr(p + 13)); } catch (...) {}
      }
    }
    return rs;
  }

 private:
  std::string dir_;
  std::mutex mu_;
};

}  // namespace mrl::raas
