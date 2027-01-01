#pragma once
// 100% Pure C++20 Frontier-Lab Persistence, Flight Recorder, Atomic Checkpointing & Telemetry Store.
// - FlightRecorder: append-only JSONL trajectory & training forensics (`trajectories.jsonl`, `train_log.jsonl`)
// - CheckpointManager: atomic write-then-rename (`policy_vN.safetensors`, `best_policy.safetensors`, `state.json`)
// - FrontierTelemetry: thread-safe live metrics snapshot for `/metrics` (Prometheus) & `/metrics.json`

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
 public:
  explicit FlightRecorder(std::string dir = "") : dir_(std::move(dir)) {
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(dir_, ec);
      traj_path_ = dir_ + "/trajectories.jsonl";
      train_path_ = dir_ + "/train_log.jsonl";
      load_from_disk();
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
    tr.n_toks = ep.full_token_ids.size();
    trial_by_id_[ep.task_id] = tr;
    recent_ids_.push_front(ep.task_id);
    if (recent_ids_.size() > 600) {
      trial_by_id_.erase(recent_ids_.back());
      recent_ids_.pop_back();
    }
    if (ep.is_eval) {
      eval_by_id_[ep.task_id] = tr;
      eval_ids_.push_front(ep.task_id);
      if (eval_ids_.size() > 600) {
        eval_by_id_.erase(eval_ids_.back());
        eval_ids_.pop_back();
      }
    }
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

  // Harbor-compatible GET /api/trials
  std::string trials_json(size_t limit = 200) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << "{\"trials\":[";
    size_t n = 0;
    for (const auto& id : recent_ids_) {
      if (n >= limit) break;
      auto it = trial_by_id_.find(id);
      if (it == trial_by_id_.end()) continue;
      if (n > 0) oss << ',';
      const auto& tr = it->second;
      const auto& e = tr.ep;
      oss << "{\"trial_id\":\"" << store_json_esc(e.task_id) << "\""
          << ",\"task_id\":\"" << store_json_esc(e.group_id) << "\""
          << ",\"dataset\":\"" << store_json_esc(e.family) << "\""
          << ",\"node\":\"" << store_json_esc(e.node_name) << "\""
          << ",\"policy_ver\":" << e.policy_ver
          << ",\"turns\":" << e.turns
          << ",\"steps_count\":" << e.steps.size()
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
      n++;
    }
    oss << "]}";
    return oss.str();
  }

  // Harbor ATIF-compatible GET /api/trials/<trial_id> (Full multi-turn Agent Trajectory!)
  std::string trial_trajectory_json(const std::string& trial_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = trial_by_id_.find(trial_id);
    if (it == trial_by_id_.end()) return "";
    const auto& tr = it->second;
    const auto& e = tr.ep;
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
        << ",\"prompt\":\"" << store_json_esc(e.prompt_text) << "\""
        << ",\"steps\":[";
    for (size_t i = 0; i < e.steps.size(); ++i) {
      if (i) oss << ',';
      const auto& st = e.steps[i];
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

  // Zero-Leakage GET /api/evals (Per-dataset pass rate + overall summary + eval trials!)
  std::string evals_json(int audit_passed = 5, int audit_total = 12) const {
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

  void load_from_disk() {
    if (traj_path_.empty() || !std::filesystem::exists(traj_path_)) return;
    std::ifstream ifs(traj_path_);
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.size() < 10 || line[0] != '{') continue;
      TrialRecord tr;
      tr.ts_ms = static_cast<int64_t>(j_num(line, "ts_ms", 0));
      tr.n_toks = static_cast<size_t>(j_num(line, "n_toks", 0));
      auto& e = tr.ep;
      e.task_id = j_str(line, "task_id");
      if (e.task_id.empty()) continue;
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
      e.wall_s = j_num(line, "wall_s", 0.0);
      e.prompt_len = static_cast<int>(j_num(line, "prompt_len", 0));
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

      if (trial_by_id_.find(e.task_id) == trial_by_id_.end()) recent_ids_.push_front(e.task_id);
      trial_by_id_[e.task_id] = tr;
      if (recent_ids_.size() > 600) {
        trial_by_id_.erase(recent_ids_.back());
        recent_ids_.pop_back();
      }
      if (e.is_eval) {
        if (eval_by_id_.find(e.task_id) == eval_by_id_.end()) eval_ids_.push_front(e.task_id);
        eval_by_id_[e.task_id] = tr;
        if (eval_ids_.size() > 600) {
          eval_by_id_.erase(eval_ids_.back());
          eval_ids_.pop_back();
        }
      }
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
    }
  }

  struct TrialRecord {
    int64_t ts_ms = 0;
    size_t n_toks = 0;
    EpisodeResult ep;
  };
  std::string dir_;
  std::string traj_path_;
  std::string train_path_;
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
