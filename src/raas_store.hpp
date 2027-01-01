#pragma once
// 100% Pure C++20 Frontier-Lab Persistence, Flight Recorder, Atomic Checkpointing & Telemetry Store.
// - FlightRecorder: append-only JSONL trajectory & training forensics (`trajectories.jsonl`, `train_log.jsonl`)
// - CheckpointManager: atomic write-then-rename (`policy_vN.safetensors`, `best_policy.safetensors`, `state.json`)
// - FrontierTelemetry: thread-safe live metrics snapshot for `/metrics` (Prometheus) & `/metrics.json`

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>

#include "raas_queue.hpp"

namespace mrl::raas {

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
    }
  }

  bool enabled() const { return !dir_.empty(); }

  void record_episode(const EpisodeResult& ep) {
    if (dir_.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    std::ofstream ofs(traj_path_, std::ios::app);
    if (!ofs) return;
    auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count();
    ofs << "{\"ts_ms\":" << ts
        << ",\"task_id\":\"" << ep.task_id << "\""
        << ",\"group_id\":\"" << ep.group_id << "\""
        << ",\"family\":\"" << ep.family << "\""
        << ",\"node\":\"" << ep.node_name << "\""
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
        << ",\"said_done\":" << (ep.said_done ? "true" : "false")
        << ",\"said_unknown\":" << (ep.said_unknown ? "true" : "false")
        << ",\"overconf\":" << (ep.overconfident ? "true" : "false")
        << ",\"underconf\":" << (ep.underconfident ? "true" : "false")
        << ",\"wall_s\":" << std::setprecision(3) << ep.wall_s
        << ",\"n_toks\":" << ep.full_token_ids.size()
        << ",\"prompt_len\":" << ep.prompt_len
        << "}\n";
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

 private:
  std::string dir_;
  std::string traj_path_;
  std::string train_path_;
  std::mutex mu_;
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
