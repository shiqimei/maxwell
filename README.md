# Maxwell

> *Sorting high-entropy rollouts into low-entropy cognition — at the Metal physical limit.*

**Maxwell** is a **100% Pure C++20 + `libmlx` + Custom `.metal` Kernels** Rollout-as-a-Service (RaaS) unified inference & online RL training engine for heterogeneous Apple Silicon clusters (`Jarvis M4 Pro` + `Mac Mini M4`). Zero Python in `src/` or any runtime binary.

## Architecture (Decoupled Pure C++20 RaaS)

```mermaid
flowchart LR
  P["Task Producers / Pi Agent<br/>TCP :9100 (PUSH_TEXT) · HTTP :9102 (/v1/responses)"] --> TQ["TaskQueue<br/>(Priority, Thread-Safe)"]
  TQ --> RS["RolloutService (Continuous Slot-Pool)<br/>Jarvis 32 slots + Mac Mini 12 slots"]
  RS <--> SB["SandboxService<br/>(POSIX fork/poll + setrlimit)"]
  RS --> RQ["ReplayQueue<br/>(K=4 Group Trigger)"]
  RQ --> TS["TrainerService (KL-RLOO L34..41)<br/>Staleness<=1 · Binary LoRA Sync (~10ms)"]
  TS -->|"Hot-Swap LoRA v+1"| RS
  TS -->|"Async Zero-Regression Gate"| AG["AuditService (GEN_CACHED)<br/>0.73s Audit · <10ms Auto-Rollback"]
```

## North-Star Metrics (Jarvis M4 Pro + Mac Mini M4, `MiniCPM5-2B`)

Maxwell tracks a **Dual North-Star**:
- **Infra Throughput North-Star**: Sustained Multi-Task Pipeline Throughput (`rollouts/s`).
- **Model Capability North-Star**: **Meta-Cognition Score ([`MCS`](docs/MCS.md), `0–100`)** — `40% OOD Discovery + 25% Bidirectional Calibration F1 (80/20 solvable/underdetermined) + 20% Experimental Discipline + 15% AuditGate Retention`, implemented as `RolloutNode`'s verifiable C++20 RL reward in [`src/raas_mcs.hpp`](src/raas_mcs.hpp).

| Metric | Current Best | Target / Guardrail |
|---|---:|---|
| **Sustained Pipeline Throughput** (`--bench-pipeline --tick 16`, 5 families × 48 = 240 rollouts + 5× KL-RLOO + 5× Async `AuditGate`) | **`2.13 rollouts/s`** (`112.76s`, `38,222` gtok = **`339.0 tok/s`**) | **Primary North-Star** (`+20.3%` vs `v24`!) |
| **144-Rollout Real-Text RaaS** (`--bench-144 --tick 16`, 760 bash + 3× RLOO + 3× `AuditGate`) | **`80.18s`** (`1.80 rollouts/s`) | `< 84s` |
| **Heterogeneous GPU Utilization** (`Jarvis 32` + `Mini 12` auto-balanced) | **`76.6%` / `81.8%`** (`166` vs `74` eps) | `> 85%` |
| **Zero-`scp` Binary LoRA LAN Sync** (`GET/PUT/AVG_LORA_BIN`, `1.0 MB`) | **`5.96 ms`** (`5.96–15.6 ms`) | `< 15 ms` |
| **Async OOD `AuditGate`** (`GEN_CACHED` frozen `L00..33` + in-RAM rollback) | **`0.71–0.73s`** (`5/5 PASS`) | Zero regression |
| **Real `pi` Agent `/v1/responses` + 560-tok Prefix-KV Pre-Warming** | **`416 ms`** T1 `TOOL(bash)` · **`620 ms`** T2 | `< 450 ms` |
| **Kernel Micro-Bench Ceilings** (2-Node `ring` Q4 `g128`, `--test-kernels`) | **`2,039.2 tok/s`** Decode · **`1,775.7 tok/s`** ORPO | Numerically exact |

## Performance Progression

![Performance Progression](benchmarks/perf_curve.svg)

Full logs: [`benchmarks/e2e_history.jsonl`](benchmarks/e2e_history.jsonl) (E2E & RaaS milestones `e2e-v0 → e2e-v24`) · [`benchmarks/history.jsonl`](benchmarks/history.jsonl) (kernel milestones `v0 → v23`).

| Milestone | Key Breakthrough | Result |
|---|---|---|
| `e2e-v0` | Initial lockstep `B=48` C++20 worker | `467.0s` / 48-rollout (`~35 min` / 3R) |
| `e2e-v4` | True Lossless Hybrid Q4 + `STOP_FENCE` + 2-node cluster | `46.3s` / 48-rollout (`10.1×`) |
| `e2e-v14` | Cross-Slot N-Gram `K=4` SpecDecode (`cur_B<=6`) | `16.3s` / 48-rollout (`28.7×`, 3R `<100s`) |
| `e2e-v20` | `GEN_CACHED` `L00..33` + Tile-32 Evict + 2-Bucket Prefill | `15.4s` / 48-rollout (`30.3×`), 3R+4A **`78.6s`** |
| `e2e-v21–v22` | 100% Pure C++20 RaaS (`metal_raas_server`), `0.09s` BPE Tokenizer, Staleness Gate (`<=1`), `AuditGate` (`0.71s`) | `76.1s` / 144 eps, `99.9%` auto-balance |
| `e2e-v23` | OpenAI Responses RFC (`/v1/responses`), real `pi` tool calls, 560-tok Prefix-KV warm, `6.8ms` binary LoRA, `compact_pool_left()` | Real `pi` E2E **`1.03s`**, binary sync **17× faster** |
| `e2e-v24` | 5-Family 240-Rollout Continuous Pipeline (`--bench-pipeline --tick 16`) + Async `AuditGate` | `1.77 rollouts/s` (`135.72s`, `252.6 tok/s`) |
| `e2e-v25` | Zero-Copy Full-Pool Decode + O(1) Where-Scatter + SlotPool `SYS_PROMPT` Prefix-KV + Batched `K=4` RLOO | `1.89 rollouts/s` (`127.17s`, `321.3 tok/s`, `5.96ms` sync) |
| `e2e-v26` | `BpeTokenizer` `\t` Fix + `std::move` KV Donation + 1-Pass RLOO + Adaptive Sandbox Coalesce | `1.92 rollouts/s` (`125.19s`, `5.95ms` sync, 5/5 Audit PASS) |
| `e2e-v27` | Varlen Zero-Padding Packed Prefill (`0.00%` pad) + Fused `ResRMSNorm` + Dual-Node 1-Pass RLOO (`3.53s`) | **`2.13 rollouts/s`** (`112.76s`, `339.0 tok/s`, `97.3%` balance) |
| **`e2e-v28`** | **Frontier-Lab 5 Pillars: True Base-KL + Clipped IS-RLOO + EntropyGuard + `sandbox-exec` + Atomic `--resume` + Self-Healing + Active Curriculum + `/metrics`** | **`1.97 rollouts/s`** full-stack (`330.8 tok/s`, `3.37s` RLOO, 12-probe Audit `5/5 PASS`) |

## Quickstart

```sh
# 1. Build pure C++20 Maxwell binaries (Jarvis M4 Pro & Mac Mini M4)
make

# 2. Run 5-family 240-rollout continuous pipeline benchmark + REST API on :9102 (Web UI: MAXWELL_API=http://127.0.0.1:9102 make web-dev → http://<host>:5174/)
./build/maxwell --bench-pipeline --http-port 9102 --tick 16

# 3. Start live Maxwell RaaS daemon: TCP TaskQueue (:9100) + OpenAI /v1/responses HTTP (:9102 for Pi agent)
./build/maxwell --port 9100 --http-port 9102 --tick 16

# 4. Hot-plug another LAN Mac running `maxwell-worker --listen 9101`
echo "ADD_WORKER mac3 192.168.1.140 9101 16" | nc 127.0.0.1 9100

# 5. Run kernel numerical parity & micro-benchmarks
./build/maxwell-bench <model.safetensors> --test-kernels
```

## Pure C++20 Source Layout (`src/`)

- [`src/engine.hpp`](src/engine.hpp) & [`src/kernels.hpp`](src/kernels.hpp) — Fused `.metal` kernels (`SwiGLU`, `Res+RMSNorm`, `QKV+RoPE`, `SpecVerify`, `TrainResRMSNorm`) + MLX 0.30–0.33 `sdpa_compat`
- [`src/rl_worker.cpp`](src/rl_worker.cpp) — Persistent GPU worker: Continuous `SlotPool` (`POOL_*`, `compact_pool_left`, `K=4` SpecDecode), `PREFIX_WARM`/`GEN_PREFIX`, `GEN_CACHED`, `GET/PUT/AVG_LORA_BIN`, `--listen` TCP mode
- [`src/tokenizer.hpp`](src/tokenizer.hpp) — Standalone C++20 ByteLevel BPE tokenizer (`0.09s` load, 100% bit-exact with HuggingFace `AutoTokenizer`)
- [`src/raas_mcs.hpp`](src/raas_mcs.hpp) — Formal **Meta-Cognition Score (`MCS`)** verifiable RL reward & 80/20 Nash Equilibrium self-test ([`docs/MCS.md`](docs/MCS.md))
- [`src/raas_queue.hpp`](src/raas_queue.hpp) — Thread-safe priority `TaskQueue` & `K`-group `ReplayQueue`
- [`src/raas_sandbox.hpp`](src/raas_sandbox.hpp) — Async POSIX `fork/execvp/poll` sandbox pool with `setrlimit` & anti-cheat command guard
- [`src/raas_service.hpp`](src/raas_service.hpp) — Heterogeneous `RolloutNode` (real multi-turn text loop) & `TrainerService` (Staleness `<=1` + 2-node KL-RLOO `L34..41`)
- [`src/raas_audit.hpp`](src/raas_audit.hpp) — `AuditService` (`GEN_CACHED` zero-regression gate + `<10ms` in-RAM LoRA rollback)
- [`src/raas_store.hpp`](src/raas_store.hpp) — `FlightRecorder` (`trajectories.jsonl`/`train_log.jsonl`), atomic `CheckpointManager` (`--resume`), and `FrontierTelemetry`
- [`src/raas_http.hpp`](src/raas_http.hpp) — OpenAI Responses RFC (`/v1/responses`), `/v1/chat/completions`, Prometheus `/metrics` & `/metrics.json` with Prefix-KV pre-warming for `pi` agent
- [`web/`](web/) — Maxwell Web UI (Overview, Trials + trajectory inspector, Jobs, Evals, Tasks, Datasets). React 19 + TypeScript + Tailwind v4 + shadcn/Radix, design system aligned 1:1 with [chenyme/grok2api](https://github.com/chenyme/grok2api) (tokens in `web/src/index.css`, primitives in `web/src/components/ui/`, MIT). Standalone Vite server with React Fast Refresh, decoupled from the C++ API server: `make web-dev` (or `cd web && npm install && npm run dev`) serves `http://<host>:5174/` and proxies `/api` + `/metrics` to `MAXWELL_API` (default `http://127.0.0.1:5173`). The C++ `maxwell --http-port` serves only the REST API (`/api/*`, `/metrics`, `/v1/*`) and redirects `/` to the UI. English/中文 toggle in the sidebar footer; trajectories are linkable (`/trials?trial=<id>`, `j`/`k` for prev/next). `/api/trials` is server-paged (`offset, limit≤1000, q, outcome, dataset, group, lane, transcript=1, sort, dir`), `/api/pipeline/history` is a 1 h server-side rate ring buffer. `make web-check` (npm ci + tsc + build) is the CI gate (`.github/workflows/web.yml`); on macOS `make web-launchd-install` keeps the UI under launchd (`deploy/launchd/com.maxwell.web.plist`, log `/tmp/maxwell/web-vite.log`). HTTPS (required for installing the PWA in Chrome) goes through Tailscale: `tailscale serve --bg --https=5443 http://127.0.0.1:5174` → `https://<host>.<tailnet>.ts.net:5443/` (Vite allows `*.ts.net` hosts; the service worker only runs in production builds).
- [`src/raas_server.cpp`](src/raas_server.cpp) — Main `maxwell` entry point (`--bench-pipeline`, `--bench-144`, `--port`, `--http-port`)
