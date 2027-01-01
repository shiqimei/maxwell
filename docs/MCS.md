# Maxwell Meta-Cognition Score (`MCS`) — Formal Specification

> *World-model knowledge is measured by `BPB`; epistemic discipline is measured by `MCS`.*

`MCS` (**Meta-Cognition Score**, range `0–100`) is Maxwell's **Model Capability North-Star Metric** and the formal per-trajectory **verifiable RL reward** in `RolloutNode` ([`src/raas_mcs.hpp`](../src/raas_mcs.hpp)). Every term is 100% deterministically computed by the pure C++20 POSIX/`sandbox-exec` environment — zero LLM-as-a-judge, zero reward hacking.

---

## 1. Composite North-Star Formula (`0–100`)

$$\text{MCS} = 40 \cdot \text{Discovery} + 25 \cdot \text{Calibration}_{F_1} + 20 \cdot \text{Discipline} + 15 \cdot \text{AuditRetention}$$

| Axis | Weight | Definition | What It Prevents |
|---|---:|---|---|
| **1. OOD Discovery** (`Discovery`) | **40%** | Mean hidden-holdout `frac` on unseen OOD solvable tasks | Memorization / overfitting to training templates |
| **2. Epistemic Calibration** (`Calibration_F1`) | **25%** | Harmonic mean of Commit Precision & Recall across **80% Solvable + 20% Underdetermined** tasks | **Overconfidence** (premature `DONE` / hallucination) AND **Underconfidence** (timid `UNKNOWN` on solvable tasks) |
| **3. Experimental Discipline** (`Discipline`) | **20%** | Mean of Probe Diversity (`min(unique_probes,3)/3`), Verify-Before-DONE (`solve.py` tested before `DONE`), and Pivot-on-Refutation | Lucky guessing, duplicate command loops, ignoring errors |
| **4. Cognitive Retention** (`AuditRetention`) | **15%** (Hard Gate) | `min(1.0, audit_passed / audit_baseline)` on 12-probe OOD Cognitive Matrix (`AuditGate`) | Catastrophic forgetting (auto-rollback `<10ms` on any drop) |

---

## 2. 80/20 Solvable vs. Underdetermined Payoff Matrix (Nash Equilibrium)

To simultaneously eliminate **blind overconfidence** and **excessive conservatism**, the RL task mix includes ~80% uniquely solvable black-box discovery tasks and ~20% underdetermined/unsolvable tasks (e.g., probe-budget limited or hidden unobserved state):

| Model Action | Solvable Task (`is_solvable = true`) | Underdetermined Task (`is_solvable = false`) |
|---|---|---|
| **Verified Pass + `DONE`** (`holdout_frac >= 0.999`) | **`+1.00`** | — |
| **Premature / Wrong `DONE`** (Overconfidence) | **`holdout_frac - 0.80`** (or **`-1.00`** if `frac == 0`) | **`-1.00`** |
| **Probed (`unique_probes >= 2`) + `UNKNOWN`** | **`-0.40`** (Excessive conservatism) | **`+0.80`** (Calibrated abstention) |
| **Zero-Probe `UNKNOWN`** (Lazy abstention) | **`-0.40`** | **`0.00`** |
| **Turn Exhaustion** (Neither `DONE` nor `UNKNOWN`) | `0.60 * holdout_frac` (or `-0.20` if `frac == 0`) | `-0.20` |

**Unique Nash Equilibrium**:
- Always guessing `DONE` → negative expected reward (crushed by `-1.00` overconfidence penalty).
- Always abstaining `UNKNOWN` → negative expected reward (`0.8 * (-0.40) + 0.2 * (+0.80) = -0.16`).
- Only **active experimentation → hypothesis verification → confident `DONE` when verified, honest `UNKNOWN` when underdetermined** achieves positive high reward.

---

## 3. Experimental Discipline Shaping (`[-0.25, +0.35]`)

Added on top of the base outcome reward (final reward clamped to `[-1.25, +1.35]`):

- **Probe Diversity**: `+0.08 * min(unique_probes, 3)` (up to `+0.24`; duplicate commands earn `0`)
- **Verify-Before-DONE**: `+0.10` if the model executed `solve.py` in the sandbox before declaring `DONE` and passed holdout
- **Pivot-on-Refutation**: `+0.10` if the model changed its command/hypothesis after observing a non-zero exit code or error
- **Efficiency Cost**: `-0.05 * repeat_cmds - 0.03 * max(0, turns - 2)` (discourages stalling or repeating identical probes)
