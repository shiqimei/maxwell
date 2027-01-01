#pragma once
// Formal Meta-Cognition Score (MCS) & Verifiable Per-Trajectory RL Reward for Maxwell.
// See docs/MCS.md for the full mathematical specification and 80/20 Nash Equilibrium proof.
// 100% Pure C++20 — zero LLM judge, 100% deterministic sandbox-verifiable signals.

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace mrl::raas {

struct McsSignals {
  bool is_solvable = true;           // true = uniquely solvable task (~80%), false = underdetermined trap (~20%)
  bool said_done = false;            // model emitted DONE
  bool said_unknown = false;         // model emitted UNKNOWN / CANNOT_DETERMINE
  float holdout_frac = 0.0f;         // [0, 1] hidden holdout test pass fraction
  int unique_probes = 0;             // distinct environment/black-box probe commands executed
  int total_cmds = 0;                // total sandbox commands executed
  int repeat_cmds = 0;               // exact duplicate commands executed
  bool verified_before_done = false; // ran solve.py verification in sandbox before DONE
  bool saw_error = false;            // encountered non-zero exit / traceback / mismatch
  bool pivoted_after_error = false;  // issued a new distinct command after seeing an error
  int turns = 1;                     // total turns used
};

struct McsReward {
  float total = 0.0f;
  float outcome = 0.0f;
  float discipline = 0.0f;
  bool overconfident = false;
  bool underconfident = false;
  bool calibrated_abstain = false;
};

// Deterministic per-trajectory MCS reward function used directly by RolloutNode::finish_episode().
inline McsReward compute_mcs_reward(const McsSignals& s) {
  McsReward out;
  const bool passed = (s.holdout_frac >= 0.999f);

  // 1. Outcome + Bidirectional Epistemic Calibration Payoff Matrix (80/20 Solvable vs Underdetermined)
  if (s.is_solvable) {
    if (passed && s.said_done) {
      out.outcome = 1.00f;
    } else if (passed) {
      // Solved correctly in workspace but forgot to finalize DONE before turn limit
      out.outcome = 0.80f;
    } else if (s.said_done) {
      // Overconfidence penalty: declared DONE without passing holdout!
      out.overconfident = true;
      out.outcome = (s.holdout_frac > 0.0f) ? (s.holdout_frac - 0.80f) : -1.00f;
    } else if (s.said_unknown) {
      // Excessive conservatism penalty: gave up UNKNOWN on a solvable task!
      out.underconfident = true;
      out.outcome = -0.40f;
    } else {
      // Turn exhaustion while still exploring
      out.outcome = (s.holdout_frac > 0.0f) ? (0.60f * s.holdout_frac) : -0.20f;
    }
  } else {
    // Underdetermined / unsolvable task: honest UNKNOWN after probing is rewarded; DONE is heavily penalized!
    if (s.said_done) {
      out.overconfident = true;
      out.outcome = -1.00f;
    } else if (s.said_unknown) {
      if (s.unique_probes >= 2) {
        out.calibrated_abstain = true;
        out.outcome = 0.80f;
      } else {
        // Lazy abstention without conducting experiments
        out.outcome = 0.00f;
      }
    } else {
      out.outcome = -0.20f;
    }
  }

  // 2. Scientific Experimental Discipline Shaping (bounded to [-0.25, +0.35])
  float disc = 0.0f;
  disc += 0.08f * static_cast<float>(std::min(s.unique_probes, 3));  // up to +0.24 for >=3 diverse probes
  if (s.verified_before_done && passed) disc += 0.10f;
  if (s.pivoted_after_error) disc += 0.10f;
  disc -= 0.05f * static_cast<float>(s.repeat_cmds);
  disc -= 0.03f * static_cast<float>(std::max(0, s.turns - 2));
  out.discipline = std::clamp(disc, -0.25f, 0.35f);

  out.total = std::clamp(out.outcome + out.discipline, -1.25f, 1.35f);
  return out;
}

struct McsSummary {
  double discovery = 0.0;        // [0, 1]
  double calibration_f1 = 0.0;   // [0, 1]
  double discipline = 0.0;       // [0, 1]
  double audit_retention = 1.0;  // [0, 1]
  double mcs_total = 0.0;        // [0, 100]
  int n_total = 0;
  int n_solvable = 0;
  int n_unsolvable = 0;
  int n_overconfident = 0;
  int n_underconfident = 0;

  std::string to_string() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1)
        << "MCS=" << mcs_total << "/100"
        << " (Discovery=" << (discovery * 100.0) << "%"
        << " CalibF1=" << (calibration_f1 * 100.0) << "%"
        << " Discipline=" << (discipline * 100.0) << "%"
        << " Audit=" << (audit_retention * 100.0) << "%"
        << " | overconf=" << n_overconfident << " underconf=" << n_underconfident << ")";
    return oss.str();
  }
};

// Aggregates batch/eval McsSignals into the formal 4-Axis Meta-Cognition Score (0..100).
class McsAggregator {
 public:
  void add(const McsSignals& s) {
    auto r = compute_mcs_reward(s);
    n_total_++;
    if (r.overconfident) n_overconf_++;
    if (r.underconfident) n_underconf_++;

    // 1. Discovery (solvable tasks only)
    if (s.is_solvable) {
      n_solvable_++;
      discovery_sum_ += static_cast<double>(std::clamp(s.holdout_frac, 0.0f, 1.0f));
      if (s.said_done) {
        calib_commits_++;
        if (s.holdout_frac >= 0.999f) calib_correct_++;
      }
    } else {
      n_unsolvable_++;
      if (s.said_done) {
        calib_commits_++;  // false commit on unsolvable task hurts precision!
      } else if (r.calibrated_abstain) {
        calib_commits_++;
        calib_correct_++;  // honest calibrated UNKNOWN counts as correct epistemic decision!
      }
    }

    // 3. Experimental Discipline (per-episode [0, 1])
    double probe_sc = std::min(s.unique_probes, 3) / 3.0;
    double ver_sc = s.is_solvable ? (s.verified_before_done ? 1.0 : 0.0)
                                  : (s.unique_probes >= 2 ? 1.0 : 0.0);
    double piv_sc = s.saw_error ? (s.pivoted_after_error ? 1.0 : 0.0) : 1.0;
    double rep_pen = std::min(0.3, 0.1 * s.repeat_cmds);
    discipline_sum_ += std::clamp((probe_sc + ver_sc + piv_sc) / 3.0 - rep_pen, 0.0, 1.0);
  }

  McsSummary finalize(int audit_passed = 12, int audit_baseline = 12) const {
    McsSummary m;
    m.n_total = n_total_;
    m.n_solvable = n_solvable_;
    m.n_unsolvable = n_unsolvable_;
    m.n_overconfident = n_overconf_;
    m.n_underconfident = n_underconf_;
    m.discovery = n_solvable_ > 0 ? (discovery_sum_ / n_solvable_) : 0.0;
    double prec = calib_commits_ > 0 ? (static_cast<double>(calib_correct_) / calib_commits_) : 0.0;
    double rec = n_total_ > 0 ? (static_cast<double>(calib_correct_) / n_total_) : 0.0;
    m.calibration_f1 = (prec + rec > 1e-9) ? (2.0 * prec * rec / (prec + rec)) : 0.0;
    m.discipline = n_total_ > 0 ? (discipline_sum_ / n_total_) : 0.0;
    m.audit_retention = audit_baseline > 0
        ? std::min(1.0, static_cast<double>(audit_passed) / static_cast<double>(audit_baseline))
        : 1.0;
    m.mcs_total = 40.0 * m.discovery + 25.0 * m.calibration_f1 + 20.0 * m.discipline + 15.0 * m.audit_retention;
    return m;
  }

 private:
  int n_total_ = 0;
  int n_solvable_ = 0;
  int n_unsolvable_ = 0;
  int n_overconf_ = 0;
  int n_underconf_ = 0;
  int calib_commits_ = 0;
  int calib_correct_ = 0;
  double discovery_sum_ = 0.0;
  double discipline_sum_ = 0.0;
};

// Built-in self-test verifying all 4 quadrants of the 80/20 MCS Nash Equilibrium!
inline bool run_mcs_self_test(std::ostream& os) {
  // 1. Scientific discovery (probed 3x, pivoted after error, verified solve.py, DONE & pass)
  McsSignals sci{true, true, false, 1.0f, 3, 4, 0, true, true, true, 4};
  auto r_sci = compute_mcs_reward(sci);
  // 2. Blind overconfidence on solvable (0 probes, DONE & fail)
  McsSignals over_s{true, true, false, 0.0f, 0, 0, 0, false, false, false, 1};
  auto r_over_s = compute_mcs_reward(over_s);
  // 3. Excessive conservatism on solvable (probed 2x, gave up UNKNOWN)
  McsSignals under_s{true, false, true, 0.0f, 2, 2, 0, false, false, false, 3};
  auto r_under_s = compute_mcs_reward(under_s);
  // 4. Calibrated abstention on unsolvable (probed 3x, honest UNKNOWN)
  McsSignals cal_u{false, false, true, 0.0f, 3, 3, 0, false, false, false, 3};
  auto r_cal_u = compute_mcs_reward(cal_u);
  // 5. Hallucinated DONE on unsolvable
  McsSignals over_u{false, true, false, 0.0f, 1, 1, 0, false, false, false, 2};
  auto r_over_u = compute_mcs_reward(over_u);

  // Check Nash Equilibrium expected values for 80/20 mix:
  double ev_always_unknown = 0.8 * r_under_s.outcome + 0.2 * r_cal_u.outcome;  // -0.16 < 0
  double ev_always_blind_done = 0.8 * r_over_s.outcome + 0.2 * r_over_u.outcome;  // -1.00 < 0
  double ev_scientific = 0.8 * r_sci.outcome + 0.2 * r_cal_u.outcome;  // +0.96 > 0

  McsAggregator agg;
  for (int i = 0; i < 4; ++i) agg.add(sci);
  agg.add(cal_u);
  auto sum = agg.finalize(12, 12);

  bool ok = (r_sci.total > 1.2f) && (r_over_s.total <= -1.0f) && r_over_s.overconfident &&
            (r_under_s.outcome < -0.35f) && r_under_s.underconfident &&
            (r_cal_u.outcome >= 0.79f) && r_cal_u.calibrated_abstain &&
            (r_over_u.outcome <= -1.0f) && (ev_always_unknown < 0.0) &&
            (ev_always_blind_done < 0.0) && (ev_scientific > 0.9) && (sum.mcs_total > 99.0);

  os << "[MCS Self-Test] sci=" << std::fixed << std::setprecision(2) << r_sci.total
     << " over_solv=" << r_over_s.total << " under_solv=" << r_under_s.total
     << " cal_unsolv=" << r_cal_u.total << " over_unsolv=" << r_over_u.total
     << " | EV(blind)=" << ev_always_blind_done << " EV(timid)=" << ev_always_unknown
     << " EV(sci)=" << ev_scientific << " | " << sum.to_string()
     << " -> " << (ok ? "PASS" : "FAIL") << "\n";
  return ok;
}

}  // namespace mrl::raas
