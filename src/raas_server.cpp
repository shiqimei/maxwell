// Pure C++20 Rollout-as-a-Service (RaaS) Server & Continuous Pipeline RL Engine (`metal_raas_server`).
// ZERO Python — 100% C++20 + libmlx + custom .metal kernels + native POSIX Sandbox + TCP Task Queue!
//
// Modes:
//   --bench-144            Run 144-rollout (3 rounds x 48) continuous multi-turn RaaS + Sandbox + RLOO benchmark
//   --port <N>             Start live TCP TaskQueue daemon (PUSH / STATS / CLOSE) keeping GPUs 100% saturated
//   --peer <user@host>     Attach heterogeneous LAN peer (e.g. shiqi@192.168.1.132 Mac Mini M4)

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <deque>
#include <thread>
#include <vector>

#include "raas_audit.hpp"
#include "raas_http.hpp"
#include "raas_queue.hpp"
#include "raas_sandbox.hpp"
#include "raas_service.hpp"
#include "raas_sessions.hpp"
#include "tokenizer.hpp"

using namespace mrl::raas;

static std::vector<int> load_prompt_ids(const std::string& path) {
  std::vector<int> ids;
  std::ifstream f(path);
  int x;
  while (f >> x) ids.push_back(x);
  if (ids.empty()) {
    // Fallback synthetic MiniCPM5 chat prompt IDs if file not provided
    ids = {1, 73440, 1463, 198, 2675, 525, 264, 12362, 11430, 8991, 13, 73441, 198,
           73440, 872, 198, 1746, 8586, 198, 28, 14, 15, 16, 17, 73441, 198, 73440, 77091, 198};
  }
  return ids;
}

static std::string url_decode(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i] == '%' && i + 2 < in.size()) {
      auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
      };
      int hi = hex(in[i + 1]), lo = hex(in[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
        continue;
      }
    }
    out.push_back(in[i] == '+' ? ' ' : in[i]);
  }
  return out;
}

// Split "a=1&b=x%20y" into decoded key/value pairs.
static std::unordered_map<std::string, std::string> parse_query(const std::string& qs) {
  std::unordered_map<std::string, std::string> out;
  size_t i = 0;
  while (i <= qs.size()) {
    size_t amp = qs.find('&', i);
    if (amp == std::string::npos) amp = qs.size();
    std::string kv = qs.substr(i, amp - i);
    if (!kv.empty()) {
      size_t eq = kv.find('=');
      out[url_decode(kv.substr(0, eq))] = eq == std::string::npos ? "" : url_decode(kv.substr(eq + 1));
    }
    i = amp + 1;
  }
  return out;
}

// Rolling pipeline samples for live rates and the UI throughput chart (GET /api/pipeline/history).
struct PipelineHistory {
  struct Sample { int64_t t_ms; uint64_t done, gtok, pending, pushed; };
  std::mutex mu;
  std::deque<Sample> samples;  // one every kSampleMs, newest at back
  static constexpr int kSampleMs = 2000;
  static constexpr size_t kMax = 1800;  // 1 hour
  static constexpr int64_t kRateWindowMs = 30000;

  void add(const Sample& s) {
    std::lock_guard<std::mutex> lk(mu);
    samples.push_back(s);
    while (samples.size() > kMax) samples.pop_front();
  }
  // Rates over the trailing window (not lifetime averages), so they drop to 0 when the pipeline goes quiet.
  std::pair<double, double> recent_rates() {
    std::lock_guard<std::mutex> lk(mu);
    if (samples.size() < 2) return {0.0, 0.0};
    const auto& b = samples.back();
    size_t i = samples.size() - 1;
    while (i > 0 && b.t_ms - samples[i - 1].t_ms <= kRateWindowMs) --i;
    if (i == samples.size() - 1) i = samples.size() - 2;
    const auto& a = samples[i];
    double dt = (b.t_ms - a.t_ms) / 1000.0;
    if (dt <= 0) return {0.0, 0.0};
    return {(b.done - a.done) / dt, (b.gtok - a.gtok) / dt};
  }
  std::string json(int64_t since_ms) {
    std::lock_guard<std::mutex> lk(mu);
    std::ostringstream js;
    js << std::fixed << std::setprecision(3) << "{\"interval_ms\":" << kSampleMs << ",\"samples\":[";
    bool first = true;
    for (size_t i = 1; i < samples.size(); ++i) {
      const auto& a = samples[i - 1];
      const auto& b = samples[i];
      if (b.t_ms <= since_ms) continue;
      double dt = std::max(1e-3, (b.t_ms - a.t_ms) / 1000.0);
      js << (first ? "" : ",") << "{\"t_ms\":" << b.t_ms << ",\"rollouts_per_s\":" << (b.done - a.done) / dt
         << ",\"tok_per_s\":" << (b.gtok - a.gtok) / dt << ",\"completed\":" << b.done << ",\"pending\":" << b.pending << "}";
      first = false;
    }
    js << "]}";
    return js.str();
  }
};

static std::string b64_decode(const std::string& in) {
  static const int T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  std::string out;
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (T[c] == -1) break;
    val = (val << 6) + T[c];
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<char>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

static std::string make_stats_json(const TaskQueue& tq, const ReplayQueue& rq, const SandboxService& sb,
                                   const std::vector<RolloutNode*>& nodes, int policy_ver, double elapsed_s) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2);
  uint64_t comp = 0;
  for (auto* n : nodes) comp += n->episodes_done.load();
  if (comp < rq.total_episodes()) comp = rq.total_episodes();
  oss << "{\"elapsed_s\":" << elapsed_s
      << ",\"pushed\":" << tq.total_pushed()
      << ",\"popped\":" << tq.total_popped()
      << ",\"pending\":" << tq.pending()
      << ",\"completed\":" << comp
      << ",\"rollouts_per_s\":" << (elapsed_s > 0.01 ? comp / elapsed_s : 0.0)
      << ",\"policy_ver\":" << policy_ver
      << ",\"sandbox_execs\":" << sb.total_execs()
      << ",\"nodes\":[";
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto* n = nodes[i];
    double avg_b = n->tick_count.load() ? static_cast<double>(n->active_slot_sum.load()) / n->tick_count.load() : 0.0;
    if (i) oss << ",";
    oss << "{\"name\":\"" << n->rpc.name << "\",\"eps\":" << n->episodes_done.load()
        << ",\"avgB\":" << avg_b << ",\"maxB\":" << n->max_slots
        << ",\"util_pct\":" << (100.0 * avg_b / n->max_slots)
        << ",\"prefill_s\":" << n->prefill_s.load()
        << ",\"decode_s\":" << n->decode_s.load()
        << ",\"gen_toks\":" << n->gen_toks.load() << "}";
  }
  oss << "]}";
  return oss.str();
}

// Multi-threaded concurrent TCP server: supports PUSH, PUSH_TEXT, ADD_WORKER (hot-plug!), STATS, CLOSE!
static void run_tcp_server(int port, TaskQueue& tq, ReplayQueue& rq, SandboxService& sb,
                           std::vector<std::unique_ptr<WorkerRPC>>& extra_rpcs,
                           std::vector<std::unique_ptr<RolloutNode>>& node_owners,
                           std::vector<RolloutNode*>& nodes, std::mutex& nodes_mu,
                           TrainerService& trainer, const mrl::BpeTokenizer& tok,
                           const std::string& sys_prompt, const std::vector<int>& fence_ids,
                           int tick_steps, std::chrono::steady_clock::time_point t0) {
  int srv = socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    throw std::runtime_error("bind() failed on port " + std::to_string(port));
  }
  listen(srv, 64);
  std::cout << "[RaaS-C++20] Concurrent TCP TaskQueue Server listening on :" << port
            << " (commands: PUSH | PUSH_TEXT | ADD_WORKER | DRAIN_WORKER | STATS | CLOSE)\n" << std::flush;

  while (!tq.is_closed()) {
    int cfd = accept(srv, nullptr, nullptr);
    if (cfd < 0) continue;
    std::thread([&, cfd, srv] {
      FILE* fp = fdopen(cfd, "r+");
      char line[65536];
      while (fp && std::fgets(line, sizeof(line), fp)) {
        std::string sline(line);
        while (!sline.empty() && (sline.back() == '\n' || sline.back() == '\r')) sline.pop_back();
        std::istringstream iss(sline);
        std::string cmd;
        iss >> cmd;
        if (cmd == "PUSH") {
          RolloutTask t;
          int n_toks = 0;
          iss >> t.task_id >> t.group_id >> t.priority >> t.temp >> t.max_turns >> n_toks;
          t.prompt_ids.resize(n_toks);
          for (int i = 0; i < n_toks; ++i) iss >> t.prompt_ids[i];
          tq.push(std::move(t));
          std::fputs("OK\n", fp);
          std::fflush(fp);
        } else if (cmd == "PUSH_TEXT") {
          RolloutTask t;
          iss >> t.task_id >> t.group_id >> t.priority >> t.temp >> t.max_turns;
          size_t bar = sline.find('|');
          std::string user_txt = (bar != std::string::npos && bar + 1 < sline.size()) ? sline.substr(bar + 1) : "";
          if (!user_txt.empty() && user_txt[0] == ' ') user_txt.erase(0, 1);
          t.prompt_ids = tok.apply_chat_template(sys_prompt, user_txt);
          tq.push(std::move(t));
          std::fputs("OK\n", fp);
          std::fflush(fp);
        } else if (cmd == "ADD_WORKER") {
          // Hot-plug a remote TCP `metal_rl_worker --listen <port>` node at runtime!
          // Syntax: ADD_WORKER <name> <host> <port> <max_slots>
          std::string wname, whost;
          int wport = 9101, wslots = 12;
          iss >> wname >> whost >> wport >> wslots;
          try {
            auto rpc = WorkerRPC::connect_tcp(wname, whost, wport);
            rpc->set_stop_fence(fence_ids);
            std::string cur_lora = trainer.jarvis.get_lora_bin();
            rpc->put_lora_bin(cur_lora);
            std::lock_guard<std::mutex> lk(nodes_mu);
            extra_rpcs.push_back(std::move(rpc));
            node_owners.push_back(std::make_unique<RolloutNode>(*extra_rpcs.back(), tq, rq, sb, tok, wslots, tick_steps, 1280));
            nodes.push_back(node_owners.back().get());
            nodes.back()->start();
            std::fputs("OK\n", fp);
          } catch (const std::exception& e) {
            std::fprintf(fp, "ERR %s\n", e.what());
          }
          std::fflush(fp);
        } else if (cmd == "DRAIN_WORKER") {
          // Elastic graceful drain: stops refilling slots on named worker while in-flight rollouts complete!
          std::string wname;
          iss >> wname;
          bool found = false;
          {
            std::lock_guard<std::mutex> lk(nodes_mu);
            for (auto* n : nodes) {
              if (n->rpc.name == wname) {
                n->draining.store(true);
                found = true;
              }
            }
          }
          std::fputs(found ? "OK DRAINING\n" : "ERR worker not found\n", fp);
          std::fflush(fp);
        } else if (cmd == "RUN_EVAL_FILE") {
          // Format per line (TSV): dataset \t task_id \t is_solvable(1/0) \t prompt_b64 \t setup_b64 \t grade_b64
          std::string path;
          iss >> path;
          std::ifstream efs(path);
          if (!efs) {
            std::fprintf(fp, "ERR cannot open %s\n", path.c_str());
          } else {
            std::vector<RolloutTask> etasks;
            std::string eline;
            while (std::getline(efs, eline)) {
              if (eline.empty() || eline[0] == '#') continue;
              std::vector<std::string> cols;
              size_t p0 = 0;
              while (true) {
                size_t tab = eline.find('\t', p0);
                if (tab == std::string::npos) { cols.push_back(eline.substr(p0)); break; }
                cols.push_back(eline.substr(p0, tab - p0));
                p0 = tab + 1;
              }
              if (cols.size() < 6) continue;
              RolloutTask t;
              t.family = cols[0];
              t.task_id = cols[1];
              t.group_id = cols[1];
              t.is_solvable = (cols[2] != "0");
              t.is_eval = true;   // ZERO-LEAKAGE EVAL LANE!
              t.priority = 0;     // Highest priority!
              t.temp = 0.6f;      // Official thinking-model eval temperature (prevents T=0 greedy <think> loops!)
              t.max_turns = 200;  // Frontier long-horizon budget (guarded by 3x consecutive Loop Guard!)
              t.max_new_t1 = 4096;  // 4K per turn (Paged KV supports full 131K multi-turn context without loop runaway!)
              t.max_new_tn = 4096;
              t.prompt_text = b64_decode(cols[3]);
              t.system_prompt = sys_prompt;
              t.tools_json =
                  "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Execute a bash command\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}},"
                  "{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search the web for facts, formulas, documentation, or references\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"]}}},"
                  "{\"type\":\"function\",\"function\":{\"name\":\"web_fetch\",\"description\":\"Fetch and read the clean text content of a web page URL\",\"parameters\":{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\"}},\"required\":[\"url\"]}}}]";
              t.prompt_ids = tok.apply_chat_template(sys_prompt, t.prompt_text, /*enable_thinking=*/true);
              t.setup_cmd = b64_decode(cols[4]);
              t.grade_cmd = b64_decode(cols[5]);
              etasks.push_back(std::move(t));
            }
            size_t cnt = etasks.size();
            tq.push_batch(std::move(etasks));
            std::fprintf(fp, "OK ENQUEUED %zu\n", cnt);
          }
          std::fflush(fp);
        } else if (cmd == "RUN_TRAIN_FILE") {
          // Format per line (TSV): family \t task_id \t is_solvable(1/0) \t prompt_b64 \t setup_b64 \t grade_b64
          // Syntax: RUN_TRAIN_FILE <path> [k_group=8] [epochs=1]
          std::string path;
          int k_grp = 8, n_ep = 1;
          iss >> path;
          if (!(iss >> k_grp)) k_grp = 8;
          if (!(iss >> n_ep)) n_ep = 1;
          k_grp = std::clamp(k_grp, 2, 16);
          n_ep = std::clamp(n_ep, 1, 20);
          std::ifstream tfs(path);
          if (!tfs) {
            std::fprintf(fp, "ERR cannot open %s\n", path.c_str());
          } else {
            struct RawRow { std::string fam, tid, prompt, setup, grade; bool solv; };
            std::vector<RawRow> rows;
            std::string tline;
            while (std::getline(tfs, tline)) {
              if (tline.empty() || tline[0] == '#') continue;
              std::vector<std::string> cols;
              size_t p0 = 0;
              while (true) {
                size_t tab = tline.find('\t', p0);
                if (tab == std::string::npos) { cols.push_back(tline.substr(p0)); break; }
                cols.push_back(tline.substr(p0, tab - p0));
                p0 = tab + 1;
              }
              if (cols.size() < 6) continue;
              rows.push_back({cols[0], cols[1], b64_decode(cols[3]), b64_decode(cols[4]), b64_decode(cols[5]), cols[2] != "0"});
            }
            const std::string tools_j =
                "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Execute a bash command\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}},"
                "{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search the web for facts, formulas, documentation, or references\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"]}}},"
                "{\"type\":\"function\",\"function\":{\"name\":\"web_fetch\",\"description\":\"Fetch and read the clean text content of a web page URL\",\"parameters\":{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\"}},\"required\":[\"url\"]}}}]";
            std::vector<RolloutTask> ttasks;
            ttasks.reserve(rows.size() * k_grp * n_ep);
            std::mt19937 rng(20270102);
            for (int ep = 1; ep <= n_ep; ++ep) {
              std::vector<size_t> order(rows.size());
              for (size_t i = 0; i < rows.size(); ++i) order[i] = i;
              std::shuffle(order.begin(), order.end(), rng);
              for (size_t idx : order) {
                const auto& r = rows[idx];
                auto pids = tok.apply_chat_template(sys_prompt, r.prompt, /*enable_thinking=*/true);
                const std::string gid = "ep" + std::to_string(ep) + "_" + r.tid;
                for (int k = 0; k < k_grp; ++k) {
                  RolloutTask t;
                  t.family = r.fam;
                  t.task_id = gid + "_r" + std::to_string(k);
                  t.group_id = gid;
                  t.is_solvable = r.solv;
                  t.is_eval = false;  // LIVE RLOO/DAPO TRAINING LANE!
                  t.priority = 1;
                  t.temp = 0.7f;
                  t.max_turns = 20;
                  t.max_new_t1 = 4096;
                  t.max_new_tn = 4096;
                  t.prompt_text = r.prompt;
                  t.system_prompt = sys_prompt;
                  t.tools_json = tools_j;
                  t.prompt_ids = pids;
                  t.setup_cmd = r.setup;
                  t.grade_cmd = r.grade;
                  ttasks.push_back(std::move(t));
                }
              }
            }
            size_t cnt = ttasks.size();
            tq.push_batch(std::move(ttasks));
            std::fprintf(fp, "OK ENQUEUED_TRAIN %zu (%zu tasks x K=%d x %d epochs)\n", cnt, rows.size(), k_grp, n_ep);
          }
          std::fflush(fp);
        } else if (cmd == "SET_LOOP") {
          int lp = 1, ls = 26, le = 34, lskv = 0;
          float la = 0.5f;
          iss >> lp >> ls >> le >> la >> lskv;
          auto sys_pref_ids = tok.encode("<s><|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n", false);
          std::lock_guard<std::mutex> lk(nodes_mu);
          for (auto* n : nodes) {
            n->rpc.set_loop(lp, ls, le, la, lskv != 0);
            if (!sys_prompt.empty()) (void)n->rpc.prefix_warm(sys_pref_ids);
          }
          std::fprintf(fp, "OK LOOP passes=%d L%d..%d alpha=%.3f shared_kv=%d\n", lp, ls, le - 1, la, lskv);
          std::fflush(fp);
        } else if (cmd == "STATS") {
          double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          std::lock_guard<std::mutex> lk(nodes_mu);
          std::string js = make_stats_json(tq, rq, sb, nodes, trainer.policy_ver, dt) + "\n";
          std::fputs(js.c_str(), fp);
          std::fflush(fp);
        } else if (cmd == "CLOSE") {
          tq.close();
          std::fputs("OK\n", fp);
          std::fflush(fp);
          shutdown(srv, SHUT_RDWR);
          break;
        }
      }
      if (fp) std::fclose(fp);
    }).detach();
  }
  close(srv);
}

int main(int argc, char** argv) {
  signal(SIGPIPE, SIG_IGN);  // Never crash when SSE/HTTP clients disconnect mid-stream!
  std::string worker_bin = "/tmp/maxwell/build/maxwell-worker";
  std::string model_jarvis = "/Users/shiqi/models/MiniCPM5-2B/model-00000-of-00001.safetensors";
  std::string model_mini = "/tmp/metal_rl_cluster/model-00000-of-00001.safetensors";
  std::string medusa_jarvis = "/Users/shiqi/models/MiniCPM5-2B/medusa3_heads.safetensors";
  std::string tokenizer_path = "/Users/shiqi/models/MiniCPM5-2B/tokenizer.json";
  std::string peer_host = "shiqi@192.168.1.132";
  std::string prompt_file = "/tmp/metal_rl_cluster/benchmarks/lookup.ids";
  std::string ckpt_dir = "/tmp/maxwell/runs/latest";
  bool resume = false;
  bool bench_144 = false;
  bool bench_pipeline = false;
  bool test_tok = false;
  bool test_mcs = false;
  bool test_web = false;
  int port = 0;
  int http_port = 0;
  int jarvis_slots = 32;
  int mini_slots = 16;
  int tick_steps = 16;
  int loop_passes = 1;
  int loop_start = 26;
  int loop_end = 34;
  float loop_alpha = 0.5f;
  bool loop_shared_kv = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench-144") bench_144 = true;
    else if (a == "--bench-pipeline") bench_pipeline = true;
    else if (a == "--test-tokenizer") test_tok = true;
    else if (a == "--test-mcs") test_mcs = true;
    else if (a == "--test-web") test_web = true;
    else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (a == "--http-port" && i + 1 < argc) http_port = std::stoi(argv[++i]);
    else if (a == "--peer" && i + 1 < argc) peer_host = argv[++i];
    else if (a == "--no-peer") peer_host.clear();
    else if (a == "--worker" && i + 1 < argc) worker_bin = argv[++i];
    else if (a == "--model" && i + 1 < argc) model_jarvis = argv[++i];
    else if (a == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
    else if (a == "--prompts" && i + 1 < argc) prompt_file = argv[++i];
    else if (a == "--jarvis-slots" && i + 1 < argc) jarvis_slots = std::stoi(argv[++i]);
    else if (a == "--mini-slots" && i + 1 < argc) mini_slots = std::stoi(argv[++i]);
    else if (a == "--tick" && i + 1 < argc) tick_steps = std::stoi(argv[++i]);
    else if (a == "--loop-passes" && i + 1 < argc) loop_passes = std::stoi(argv[++i]);
    else if (a == "--loop-start" && i + 1 < argc) loop_start = std::stoi(argv[++i]);
    else if (a == "--loop-end" && i + 1 < argc) loop_end = std::stoi(argv[++i]);
    else if (a == "--loop-alpha" && i + 1 < argc) loop_alpha = std::stof(argv[++i]);
    else if (a == "--loop-shared-kv") loop_shared_kv = true;
    else if (a == "--checkpoint-dir" && i + 1 < argc) ckpt_dir = argv[++i];
    else if (a == "--no-checkpoint") ckpt_dir.clear();
    else if (a == "--resume") resume = true;
  }

  if (test_mcs) {
    return mrl::raas::run_mcs_self_test(std::cout) ? 0 : 1;
  }
  if (test_web) {
    bool ok1 = mrl::raas::run_web_self_test(std::cout);
    bool ok2 = mrl::raas::run_sandbox_web_gateway_test(std::cout);
    return (ok1 && ok2) ? 0 : 1;
  }

  auto t_all = std::chrono::steady_clock::now();
  mrl::BpeTokenizer tok;
  tok.load(tokenizer_path);
  double tok_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
  std::cout << "[BpeTokenizer-C++20] Loaded " << tok.vocab_size() << " vocab from " << tokenizer_path
            << " in " << std::fixed << std::setprecision(2) << tok_s << "s\n" << std::flush;

  if (test_tok) {
    auto ids = tok.apply_chat_template("You are a scientist.", "Hello 12345!");
    std::cout << "IDS:";
    for (int x : ids) std::cout << ' ' << x;
    std::cout << "\nDECODE: " << tok.decode(ids, true) << "\n";
    return 0;
  }
  if (!bench_144 && !bench_pipeline && port == 0 && http_port == 0) bench_pipeline = true;

  // Frontier-Lab Agentic RL: Official MiniCPM5-2B <tools> header ONLY (verbatim from chat_template.jinja).
  // 3 orthogonal atomic tools: bash + web_search + web_fetch (ZERO persona/strategy coaching!).
  const std::string TOOLS_JSON =
      "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Execute a bash command\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}},"
      "{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search the web for facts, formulas, documentation, or references\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"]}}},"
      "{\"type\":\"function\",\"function\":{\"name\":\"web_fetch\",\"description\":\"Fetch and read the clean text content of a web page URL\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\"}},\"required\":[\"url\"]}}}]";
  const std::string SYS_PROMPT =
      "# Tools\n\n"
      "You are provided with function signatures within <tools></tools> XML tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"bash\", \"description\": \"Execute a bash command\", "
      "\"parameters\": {\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}}, \"required\": [\"command\"]}}}\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"web_search\", \"description\": \"Search the web for facts, formulas, documentation, or references\", "
      "\"parameters\": {\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"string\"}}, \"required\": [\"query\"]}}}\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"web_fetch\", \"description\": \"Fetch and read the clean text content of a web page URL\", "
      "\"parameters\": {\"type\": \"object\", \"properties\": {\"url\": {\"type\": \"string\"}}, \"required\": [\"url\"]}}}\n"
      "</tools>\n\n"
      "Tool usage guidelines:\n"
      "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
      "- When calling a function, return an XML object within <function ... </function> using:\n"
      "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
      "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
  // Disabled ``` stop-fence so <think>...</think> and CDATA code blocks never truncate early!
  const std::vector<int> FENCE_IDS = {};

  // 1. Boot Jarvis + Mac Mini workers in parallel (pure C++20 std::async, dense_min=64 optimal BF16/Q4 crossover!)
  auto fj = std::async(std::launch::async, [&] {
    auto w = std::make_unique<WorkerRPC>("jarvis", worker_bin, model_jarvis, "true-hybrid-q4", "", 64, medusa_jarvis);
    if (!FENCE_IDS.empty()) w->set_stop_fence(FENCE_IDS);
    return w;
  });
  std::future<std::unique_ptr<WorkerRPC>> fm;
  if (!peer_host.empty()) {
    fm = std::async(std::launch::async, [&] {
      try {
        auto w = std::make_unique<WorkerRPC>("mini", worker_bin, model_mini, "true-hybrid-q4", peer_host, 64, "");
        if (!FENCE_IDS.empty()) w->set_stop_fence(FENCE_IDS);
        return w;
      } catch (const std::exception& e) {
        std::cerr << "  [RaaS-C++20] Mini peer unavailable (" << e.what() << "); running single-node Jarvis.\n";
        return std::unique_ptr<WorkerRPC>(nullptr);
      }
    });
  }
  auto jarvis = fj.get();
  auto mini = peer_host.empty() ? nullptr : fm.get();

  double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
  std::cout << "[Maxwell] Cluster READY in " << std::fixed << std::setprecision(2) << boot_s
            << "s (Jarvis " << jarvis_slots << "-slot pool"
            << (mini ? (" + Mini " + std::to_string(mini_slots) + "-slot pool") : "")
            << ", tick=" << tick_steps << ")\n" << std::flush;

  // 2. Wire Pure C++20 Decoupled Services + Frontier-Lab Flight Recorder, Atomic Checkpointing & Telemetry
  TaskQueue tq;
  const int group_k = (bench_pipeline || bench_144) ? 4 : 8;
  ReplayQueue rq(/*group_size=*/group_k);
  SandboxService sb(/*num_workers=*/24, /*timeout_ms=*/15000);
  std::cout << "  [TinyFish-Web] " << (sb.web_enabled() ? "ENABLED (api.search.tinyfish.ai + api.fetch.tinyfish.ai, blocked_domains + disk cache)" : "DISABLED (no TINYFISH_API_KEY in env/.env)") << "\n" << std::flush;
  FrontierTelemetry telemetry;
  FlightRecorder recorder(ckpt_dir);
  CheckpointManager ckpt(ckpt_dir);

  std::vector<std::unique_ptr<WorkerRPC>> extra_rpcs;
  std::vector<std::unique_ptr<RolloutNode>> node_owners;
  std::vector<RolloutNode*> nodes;
  std::mutex nodes_mu;
  node_owners.push_back(std::make_unique<RolloutNode>(*jarvis, tq, rq, sb, tok, jarvis_slots, tick_steps, 1600));
  node_owners.back()->recorder = &recorder;
  node_owners.back()->telemetry = &telemetry;
  nodes.push_back(node_owners.back().get());
  if (mini) {
    node_owners.push_back(std::make_unique<RolloutNode>(*mini, tq, rq, sb, tok, mini_slots, tick_steps, 1600));
    node_owners.back()->recorder = &recorder;
    node_owners.back()->telemetry = &telemetry;
    nodes.push_back(node_owners.back().get());
  }
  TrainerService trainer(*jarvis, mini.get(), nodes, peer_host);
  trainer.recorder = &recorder;
  trainer.telemetry = &telemetry;
  AuditService auditor(mini ? *mini : *jarvis, *jarvis, mini.get(), nodes, tok, peer_host, /*allowed_drop=*/0);
  auditor.recorder = &recorder;
  auditor.ckpt = &ckpt;
  auditor.telemetry = &telemetry;

  if (resume && ckpt.enabled()) {
    auto rs = ckpt.load_latest();
    if (rs.found) {
      jarvis->put_lora_bin(rs.lora_bytes);
      if (mini) mini->put_lora_bin(rs.lora_bytes);
      trainer.policy_ver = rs.policy_ver;
      telemetry.policy_ver.store(rs.policy_ver);
      for (auto* n : nodes) n->policy_ver.store(rs.policy_ver);
      std::cout << "  [Maxwell-Resume] Restored best_policy.safetensors (v" << rs.policy_ver
                << ", " << (rs.lora_bytes.size() / 1024) << " KB) from " << ckpt.dir() << "\n" << std::flush;
    }
  }

  // Apply initial Looped Transformer configuration (if --loop-passes > 1) before Prefix-KV Warm!
  if (loop_passes > 1) {
    jarvis->set_loop(loop_passes, loop_start, loop_end, loop_alpha, loop_shared_kv);
    if (mini) mini->set_loop(loop_passes, loop_start, loop_end, loop_alpha, loop_shared_kv);
  }

  // Pre-warm shared SYS_PROMPT Prefix-KV only when a non-empty system prompt is configured
  if (!SYS_PROMPT.empty()) {
    auto sys_pref_ids = tok.encode("<s><|im_start|>system\n" + SYS_PROMPT + "<|im_end|>\n<|im_start|>user\n", false);
    auto pj = std::async(std::launch::async, [&] { return jarvis->prefix_warm(sys_pref_ids); });
    double pm_ms = 0.0;
    if (mini) pm_ms = mini->prefix_warm(sys_pref_ids);
    double pj_ms = pj.get();
    std::cout << "  [PrefixKV-Warm] SYS_PROMPT (" << sys_pref_ids.size() << " toks) pinned: jarvis="
              << static_cast<int>(pj_ms) << "ms mini=" << static_cast<int>(pm_ms) << "ms\n" << std::flush;
  }

  // Baseline OOD Cognitive Audit before any LoRA update (saves in-RAM anchor for automatic <10ms rollback!)
  auditor.evaluate_and_gate("r0_base", "");

  std::unique_ptr<OpenAIHttpServer> http_srv;
  SessionManager session_mgr(ckpt_dir.empty() ? "/tmp/maxwell/sessions" : (ckpt_dir + "/sessions"));
  PipelineHistory history;
  if (http_port > 0) {
    std::vector<WorkerRPC*> http_workers = {jarvis.get()};
    if (mini) http_workers.push_back(mini.get());
    http_srv = std::make_unique<OpenAIHttpServer>(http_port, http_workers, tok);
    http_srv->set_metrics_callback([&](bool prom) -> std::string {
      double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
      std::lock_guard<std::mutex> lk(nodes_mu);
      if (!prom) {
        std::ostringstream js;
        js << "{\"policy_ver\":" << telemetry.policy_ver.load()
           << ",\"loss\":" << telemetry.last_loss.load()
           << ",\"kl_base\":" << telemetry.last_kl_base.load()
           << ",\"entropy\":" << telemetry.last_entropy.load()
           << ",\"clip_frac\":" << telemetry.last_clip_frac.load()
           << ",\"kl_beta\":" << telemetry.active_kl_beta.load()
           << ",\"audit_passed\":" << telemetry.audit_passed.load()
           << ",\"audit_total\":" << telemetry.audit_total.load()
           << ",\"audit_rollbacks\":" << telemetry.audit_rollbacks.load()
           << ",\"entropy_interventions\":" << telemetry.entropy_interventions.load()
           << ",\"node_faults\":" << telemetry.node_faults.load()
           << ",\"requeued_tasks\":" << telemetry.requeued_tasks.load()
           << ",\"checkpoints_saved\":" << telemetry.checkpoints_saved.load()
           << ",\"stats\":" << make_stats_json(tq, rq, sb, nodes, trainer.policy_ver, dt) << "}";
        return js.str();
      }
      uint64_t comp = 0;
      for (auto* n : nodes) comp += n->episodes_done.load();
      if (comp < rq.total_episodes()) comp = rq.total_episodes();
      std::ostringstream pm;
      pm << "# TYPE maxwell_rollouts_total counter\nmaxwell_rollouts_total " << comp << "\n"
         << "# TYPE maxwell_rollouts_per_sec gauge\nmaxwell_rollouts_per_sec " << (dt > 0.01 ? comp / dt : 0.0) << "\n"
         << "# TYPE maxwell_policy_version gauge\nmaxwell_policy_version " << telemetry.policy_ver.load() << "\n"
         << "# TYPE maxwell_policy_entropy gauge\nmaxwell_policy_entropy " << telemetry.last_entropy.load() << "\n"
         << "# TYPE maxwell_kl_base gauge\nmaxwell_kl_base " << telemetry.last_kl_base.load() << "\n"
         << "# TYPE maxwell_clip_frac gauge\nmaxwell_clip_frac " << telemetry.last_clip_frac.load() << "\n"
         << "# TYPE maxwell_audit_score gauge\nmaxwell_audit_score " << telemetry.audit_passed.load() << "\n"
         << "# TYPE maxwell_audit_rollbacks_total counter\nmaxwell_audit_rollbacks_total " << telemetry.audit_rollbacks.load() << "\n"
         << "# TYPE maxwell_node_faults_total counter\nmaxwell_node_faults_total " << telemetry.node_faults.load() << "\n"
         << "# TYPE maxwell_requeued_tasks_total counter\nmaxwell_requeued_tasks_total " << telemetry.requeued_tasks.load() << "\n"
         << "# TYPE maxwell_checkpoints_saved_total counter\nmaxwell_checkpoints_saved_total " << telemetry.checkpoints_saved.load() << "\n";
      for (auto* n : nodes) {
        uint64_t tc = n->tick_count.load();
        double avg_b = tc ? static_cast<double>(n->active_slot_sum.load()) / tc : 0.0;
        pm << "maxwell_node_healthy{node=\"" << n->rpc.name << "\"} " << (n->healthy.load() ? 1 : 0) << "\n"
           << "maxwell_node_util_pct{node=\"" << n->rpc.name << "\"} " << (100.0 * avg_b / n->max_slots) << "\n"
           << "maxwell_node_gen_tokens_total{node=\"" << n->rpc.name << "\"} " << n->gen_toks.load() << "\n";
      }
      return pm.str();
    });
    // Harbor-Extended Maxwell REST API — UI is served separately by web/ (Vite) (/api/pipeline, /api/datasets, /api/tasks, /api/jobs, /api/trials, /api/trials/<id>)
    http_srv->set_api_callback([&](const std::string& target) -> std::pair<std::string, std::string> {
      const size_t qpos = target.find('?');
      const std::string path = target.substr(0, qpos);
      const auto query = parse_query(qpos == std::string::npos ? "" : target.substr(qpos + 1));
      auto qget = [&](const char* k, const std::string& def = "") { auto it = query.find(k); return it == query.end() ? def : it->second; };
      auto qnum = [&](const char* k, size_t def, size_t hi) {
        try { return std::min<size_t>(hi, static_cast<size_t>(std::stoul(qget(k, std::to_string(def))))); } catch (...) { return def; }
      };
      if (path == "/api/pipeline/history") {
        int64_t since = 0;
        try { since = std::stoll(qget("since", "0")); } catch (...) {}
        return {"application/json", history.json(since)};
      }
      if (path == "/api/train/history") {
        return {"application/json", recorder.train_history_json()};
      }
      if (path == "/api/checkpoints") {
        return {"application/json", recorder.checkpoints_json()};
      }
      if (path == "/api/sessions") {
        return {"application/json", session_mgr.list_json()};
      }
      if (path.rfind("/api/sessions/", 0) == 0) {
        std::string rest = path.substr(14);
        size_t runs_pos = rest.find("/runs/");
        if (runs_pos != std::string::npos) {
          std::string run_id = rest.substr(runs_pos + 6);
          return {"application/json", session_mgr.run_json(run_id)};
        }
        return {"application/json", session_mgr.session_json(rest)};
      }
      if (path == "/api/pipeline") {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        std::lock_guard<std::mutex> lk(nodes_mu);
        uint64_t tot_gtok = 0, tot_done = 0;
        for (auto* n : nodes) { tot_gtok += n->gen_toks.load(); tot_done += n->episodes_done.load(); }
        if (tot_done < rq.total_episodes()) tot_done = rq.total_episodes();
        auto mcs = recorder.mcs_summary(telemetry.audit_passed.load(), std::max(1, telemetry.audit_total.load()));
        const auto recent = history.recent_rates();
        std::ostringstream js;
        js << std::fixed << std::setprecision(3)
           << "{\"status\":\"" << (tq.pending() > 0 || tot_done < tq.total_pushed() ? "running" : "idle") << "\""
           << ",\"server\":{\"online\":true,\"host\":\"100.110.208.107\",\"http_port\":" << http_port
           << ",\"tcp_port\":" << port
           << ",\"uptime_s\":" << dt
           << ",\"model\":\"MiniCPM5-2B (true-hybrid-q4)\""
           << ",\"sandbox\":\"macOS sandbox-exec Seatbelt + setrlimit\""
           << ",\"tick_steps\":" << tick_steps
           << ",\"workers_total\":" << nodes.size()
           << ",\"workers_healthy\":" << [&]{ int h=0; for(auto* n:nodes) if(n->healthy.load()) h++; return h; }()
           << ",\"checkpoint_dir\":\"" << store_json_esc(ckpt_dir) << "\"}"
           << ",\"elapsed_s\":" << dt
           << ",\"rollouts_per_s\":" << (dt > 0.01 ? tot_done / dt : 0.0)
           << ",\"tok_per_s\":" << (dt > 0.01 ? tot_gtok / dt : 0.0)
           << ",\"rollouts_per_s_recent\":" << recent.first
           << ",\"tok_per_s_recent\":" << recent.second
           << ",\"rate_window_s\":" << PipelineHistory::kRateWindowMs / 1000
           << ",\"gen_toks\":" << tot_gtok
           << ",\"policy_ver\":" << telemetry.policy_ver.load()
           << ",\"loss\":" << telemetry.last_loss.load()
           << ",\"kl_base\":" << std::setprecision(5) << telemetry.last_kl_base.load()
           << ",\"entropy\":" << std::setprecision(3) << telemetry.last_entropy.load()
           << ",\"clip_frac\":" << telemetry.last_clip_frac.load()
           << ",\"kl_beta\":" << telemetry.active_kl_beta.load()
           << ",\"audit_passed\":" << telemetry.audit_passed.load()
           << ",\"audit_total\":" << telemetry.audit_total.load()
           << ",\"audit_rollbacks\":" << telemetry.audit_rollbacks.load()
           << ",\"checkpoints_saved\":" << telemetry.checkpoints_saved.load()
           << ",\"node_faults\":" << telemetry.node_faults.load()
           << ",\"requeued_tasks\":" << telemetry.requeued_tasks.load()
           << ",\"mcs\":{\"total\":" << mcs.mcs_total
           << ",\"discovery\":" << (mcs.discovery * 100.0)
           << ",\"calibration_f1\":" << (mcs.calibration_f1 * 100.0)
           << ",\"discipline\":" << (mcs.discipline * 100.0)
           << ",\"audit_retention\":" << (mcs.audit_retention * 100.0)
           << ",\"overconf\":" << mcs.n_overconfident
           << ",\"underconf\":" << mcs.n_underconfident << "}"
           << ",\"stats\":" << make_stats_json(tq, rq, sb, nodes, trainer.policy_ver, dt) << "}";
        return {"application/json", js.str()};
      }
      if (path == "/api/datasets") return {"application/json", recorder.datasets_json()};
      if (path == "/api/evals")
        return {"application/json", recorder.evals_json(telemetry.audit_passed.load(), std::max(1, telemetry.audit_total.load()), qget("trials", "1") != "0")};
      if (path == "/api/harbor/registry") {
        std::ifstream cfs("/tmp/maxwell/evals/harbor_catalog.json", std::ios::binary);
        if (!cfs) return {"application/json", "{\"total_datasets\":0,\"datasets\":[]}"};
        std::string buf((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());
        return {"application/json", std::move(buf)};
      }
      if (path == "/api/tasks") return {"application/json", recorder.tasks_json()};
      if (path == "/api/jobs") {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        auto mcs = recorder.mcs_summary(telemetry.audit_passed.load(), std::max(1, telemetry.audit_total.load()));
        uint64_t comp = 0, pushed = tq.total_pushed();
        {
          std::lock_guard<std::mutex> lk(nodes_mu);
          for (auto* n : nodes) comp += n->episodes_done.load();
        }
        if (comp < rq.total_episodes()) comp = rq.total_episodes();
        std::string st = (pushed > 0 && comp < pushed) ? "running" : (comp > 0 ? "completed" : "idle");
        std::ostringstream js;
        js << std::fixed << std::setprecision(2)
           << "{\"jobs\":[{\"job_id\":\"maxwell_live_job\""
           << ",\"name\":\"Maxwell 5-Family Continuous RL Pipeline\""
           << ",\"status\":\"" << st << "\""
           << ",\"completed\":" << comp
           << ",\"total\":" << pushed
           << ",\"pending\":" << tq.pending()
           << ",\"rollouts_per_s\":" << (dt > 0.01 ? comp / dt : 0.0)
           << ",\"policy_ver\":" << telemetry.policy_ver.load()
           << ",\"mcs\":" << mcs.mcs_total
           << ",\"audit\":\"" << telemetry.audit_passed.load() << "/" << telemetry.audit_total.load() << "\""
           << ",\"elapsed_s\":" << dt
           << ",\"checkpoint_dir\":\"" << store_json_esc(ckpt_dir) << "\"}]}";
        return {"application/json", js.str()};
      }
      if (path == "/api/trials") {
        FlightRecorder::TrialQuery trq;
        trq.offset = qnum("offset", 0, 1u << 30);
        trq.limit = qnum("limit", 200, 1000);
        trq.q = qget("q");
        trq.outcome = qget("outcome");
        trq.dataset = qget("dataset");
        trq.group = qget("group");
        trq.lane = qget("lane");
        trq.transcript_only = qget("transcript") == "1";
        trq.sort = qget("sort", "ts");
        trq.asc = qget("dir") == "asc";
        return {"application/json", recorder.trials_json(trq)};
      }
      if (path.rfind("/api/trials/", 0) == 0) {
        std::string tid = url_decode(path.substr(12));
        return {"application/json", recorder.trial_trajectory_json(tid)};
      }
      return {"application/json", ""};
    });
    // Cloud Agents v1: GET /api/sessions/{id}/stream & GET /api/sessions/{id}/runs/{runId}/stream (with Last-Event-ID!)
    http_srv->set_get_stream_callback([&](int cfd, const std::string& path, const std::string& last_event_id) -> bool {
      if (path.rfind("/api/sessions/", 0) != 0) return false;
      std::string rest = path.substr(14);
      const std::string suf = "/stream";
      if (rest.size() <= suf.size() || rest.compare(rest.size() - suf.size(), suf.size(), suf) != 0) return false;
      std::string core = rest.substr(0, rest.size() - suf.size());
      size_t rp = core.find("/runs/");
      if (rp != std::string::npos) {
        std::string sid = core.substr(0, rp);
        std::string rid = core.substr(rp + 6);
        return session_mgr.stream_run(cfd, sid, rid, last_event_id);
      }
      return session_mgr.stream_run(cfd, core, "", last_event_id);
    });
    http_srv->set_delete_api_callback([&](const std::string& path) -> std::string {
      if (path.rfind("/api/sessions/", 0) == 0) {
        std::string sid = path.substr(14);
        bool ok = session_mgr.delete_session(sid);
        return ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"session not found\"}";
      }
      return "{\"ok\":false,\"error\":\"not found\"}";
    });
    http_srv->set_post_api_callback([&](const std::string& path, const std::string& body) -> std::string {
      if (path == "/api/sessions") {
        auto extract_s = [&](const std::string& key) -> std::string {
          std::string pat = "\"" + key + "\":\"";
          size_t p = body.find(pat);
          if (p == std::string::npos) return "";
          size_t s = p + pat.size();
          size_t e = body.find('"', s);
          return (e != std::string::npos) ? body.substr(s, e - s) : "";
        };
        auto s = session_mgr.create_session(extract_s("title"), recorder.current_head(), recorder.current_branch());
        return session_mgr.session_json(s.id);
      }
      if (path.rfind("/api/sessions/", 0) == 0) {
        std::string rest = path.substr(14);
        size_t sl = rest.find('/');
        std::string sid = (sl == std::string::npos) ? rest : rest.substr(0, sl);
        std::string act = (sl == std::string::npos) ? "" : rest.substr(sl + 1);
        if (act == "delete") {
          bool ok = session_mgr.delete_session(sid);
          return ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"session not found\"}";
        }
        if (act == "runs" || act == "messages") {
          // Support both Cloud Agents v1 `{"prompt":{"text":"..."}}` and `{"content":"..."}`, plus optional `checkpoint`!
          std::string text = http_json::extract_str_field(body, "text");
          if (text.empty()) text = http_json::extract_str_field(body, "content");
          if (text.empty()) return "{\"error\":\"prompt.text is required\"}";
          std::string req_ckpt = http_json::extract_str_field(body, "checkpoint");
          if (!req_ckpt.empty() && req_ckpt != recorder.current_head()) {
            std::string lbytes, orig_br;
            if (!recorder.load_checkpoint_bytes(req_ckpt, lbytes, orig_br)) {
              return "{\"error\":\"requested checkpoint not found\"}";
            }
            if (!lbytes.empty()) {
              trainer.jarvis.put_lora_bin(lbytes);
              trainer.jarvis.merge();
            }
            std::string live_bytes = trainer.jarvis.get_lora_bin();
            {
              std::lock_guard<std::mutex> lk(nodes_mu);
              for (auto* n : nodes) {
                if (n->healthy.load()) {
                  n->notify_new_lora_bytes(trainer.policy_ver, n->rpc.ssh_host.empty() ? std::string() : live_bytes);
                }
              }
            }
            recorder.set_head(req_ckpt, orig_br);
          }
          return session_mgr.start_run(
              sid, text, SYS_PROMPT, tok, trainer.jarvis, sb,
              recorder.current_head(), recorder.current_branch(), /*max_steps=*/32, /*temp=*/0.6f);
        }
        if (act.rfind("runs/", 0) == 0 && act.size() > 12 &&
            act.compare(act.size() - 7, 7, "/cancel") == 0) {
          std::string rid = act.substr(5, act.size() - 12);
          bool ok = session_mgr.cancel_run(rid);
          return ok ? "{\"ok\":true,\"status\":\"cancelling\"}" : "{\"ok\":false,\"error\":\"run not found\"}";
        }
      }
      if (path == "/api/checkpoints/branch") {
        // Git primitive: `git checkout -b <name> [from_id]` — create an independent experiment branch!
        auto extract_s = [&](const std::string& key) -> std::string {
          std::string pat = "\"" + key + "\":\"";
          size_t p = body.find(pat);
          if (p == std::string::npos) return "";
          size_t s = p + pat.size();
          size_t e = body.find('"', s);
          return (e != std::string::npos) ? body.substr(s, e - s) : "";
        };
        std::string bname = extract_s("name");
        std::string from_id = extract_s("from");
        if (bname.empty()) return "{\"ok\":false,\"error\":\"branch name is required\"}";
        if (from_id.empty()) from_id = recorder.current_head();
        std::string lbytes, orig_br;
        if (!recorder.load_checkpoint_bytes(from_id, lbytes, orig_br)) {
          return "{\"ok\":false,\"error\":\"source checkpoint not found\"}";
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!lbytes.empty()) {
          trainer.jarvis.put_lora_bin(lbytes);
          trainer.jarvis.merge();
        }
        std::string live_bytes = trainer.jarvis.get_lora_bin();
        {
          std::lock_guard<std::mutex> lk(nodes_mu);
          for (auto* n : nodes) {
            if (n->healthy.load()) {
              n->notify_new_lora_bytes(trainer.policy_ver, n->rpc.ssh_host.empty() ? std::string() : live_bytes);
            }
          }
        }
        recorder.create_branch(bname, from_id, /*do_checkout=*/true);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream oss;
        oss << "{\"ok\":true,\"branch\":\"" << store_json_esc(bname)
            << "\",\"head\":\"" << store_json_esc(from_id)
            << "\",\"sync_ms\":" << std::fixed << std::setprecision(2) << ms << "}";
        return oss.str();
      }
      if (path == "/api/checkpoints/checkout") {
        auto extract_s = [&](const std::string& key) -> std::string {
          std::string pat = "\"" + key + "\":\"";
          size_t p = body.find(pat);
          if (p == std::string::npos) return "";
          size_t s = p + pat.size();
          size_t e = body.find('"', s);
          return (e != std::string::npos) ? body.substr(s, e - s) : "";
        };
        std::string cid = extract_s("id");
        std::string br = extract_s("branch");
        if (cid.empty() && !br.empty()) {
          (void)recorder.resolve_branch_tip(br, cid);
        }
        std::string lbytes, orig_br;
        if (cid.empty() || !recorder.load_checkpoint_bytes(cid, lbytes, orig_br)) {
          return "{\"ok\":false,\"error\":\"checkpoint or branch not found\"}";
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!lbytes.empty()) {
          trainer.jarvis.put_lora_bin(lbytes);
          trainer.jarvis.merge();
        }
        std::string live_bytes = trainer.jarvis.get_lora_bin();
        {
          std::lock_guard<std::mutex> lk(nodes_mu);
          for (auto* n : nodes) {
            if (n->healthy.load()) {
              n->notify_new_lora_bytes(trainer.policy_ver, n->rpc.ssh_host.empty() ? std::string() : live_bytes);
            }
          }
        }
        recorder.set_head(cid, br.empty() ? orig_br : br);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream oss;
        oss << "{\"ok\":true,\"head\":\"" << cid << "\",\"branch\":\"" << (br.empty() ? orig_br : br)
            << "\",\"sync_ms\":" << std::fixed << std::setprecision(2) << ms << "}";
        return oss.str();
      }
      if (path == "/api/checkpoints/commit" || path == "/api/checkpoints/create" || path == "/api/checkpoints") {
        auto extract_s = [&](const std::string& key) -> std::string {
          std::string pat = "\"" + key + "\":\"";
          size_t p = body.find(pat);
          if (p == std::string::npos) return "";
          size_t s = p + pat.size();
          size_t e = body.find('"', s);
          return (e != std::string::npos) ? body.substr(s, e - s) : "";
        };
        std::string br = extract_s("branch");
        std::string msg = extract_s("message");
        if (msg.empty()) msg = extract_s("note");
        size_t a = msg.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) {
          return "{\"ok\":false,\"error\":\"commit message is required\"}";
        }
        size_t b = msg.find_last_not_of(" \t\r\n");
        msg = msg.substr(a, b - a + 1);
        if (br.empty()) br = recorder.current_branch();
        std::string lbytes = trainer.jarvis.get_lora_bin();
        std::string cid = recorder.record_checkpoint(
            "", recorder.current_head(), br, lbytes,
            telemetry.last_loss.load(), telemetry.last_kl_base.load(), telemetry.last_entropy.load(),
            telemetry.audit_passed.load(), telemetry.audit_total.load(), "checkpoint", msg);
        return "{\"ok\":true,\"id\":\"" + cid + "\",\"branch\":\"" + br + "\"}";
      }
      if (path == "/api/queue/clear") {
        size_t cleared = tq.clear();
        return "{\"ok\":true,\"cleared\":" + std::to_string(cleared) + ",\"pending\":" + std::to_string(tq.pending()) + "}";
      }
      if (path == "/api/evals/run_all") {
        int n_samp = 10;
        size_t np = body.find("\"n\"");
        if (np != std::string::npos) {
          size_t col = body.find(':', np);
          if (col != std::string::npos) {
            try { n_samp = std::clamp(std::stoi(body.substr(col + 1)), 1, 100); } catch (...) {}
          }
        }
        std::string route = http_json::extract_str_field(body, "route");
        if (route.empty()) route = "LOCAL_SEATBELT";
        pid_t pid = fork();
        if (pid == 0) {
          std::string ns = std::to_string(n_samp);
          std::string tp = std::to_string(port > 0 ? port : 9100);
          std::string hp = std::to_string(http_port > 0 ? http_port : 5173);
          const char* argv[] = {"python3", "/tmp/maxwell/scripts/harbor_router.py", "run-all", ns.c_str(), route.c_str(), tp.c_str(), hp.c_str(), nullptr};
          execvp("python3", const_cast<char* const*>(argv));
          _exit(127);
        }
        return "{\"ok\":true,\"action\":\"run_all\",\"n\":" + std::to_string(n_samp) + ",\"route\":\"" + store_json_esc(route) + "\"}";
      }
      if (path == "/api/evals/run") {
        std::string ds = http_json::extract_str_field(body, "dataset");
        int n_samp = 10;
        size_t np = body.find("\"n\"");
        if (np != std::string::npos) {
          size_t col = body.find(':', np);
          if (col != std::string::npos) {
            try { n_samp = std::clamp(std::stoi(body.substr(col + 1)), 1, 200); } catch (...) {}
          }
        }
        if (ds.empty()) return "{\"ok\":false,\"error\":\"missing dataset\"}";
        // Sanitize dataset name (alnum, -, _, /, ., @)
        for (char c : ds) {
          if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_' && c != '/' && c != '.' && c != '@') {
            return "{\"ok\":false,\"error\":\"invalid dataset name\"}";
          }
        }
        pid_t pid = fork();
        if (pid == 0) {
          std::string ns = std::to_string(n_samp);
          std::string tp = std::to_string(port > 0 ? port : 9100);
          std::string hp = std::to_string(http_port > 0 ? http_port : 5173);
          const char* argv[] = {"python3", "/tmp/maxwell/scripts/harbor_router.py", "run", ds.c_str(), ns.c_str(), tp.c_str(), hp.c_str(), nullptr};
          execvp("python3", const_cast<char* const*>(argv));
          _exit(127);
        }
        return "{\"ok\":true,\"dataset\":\"" + store_json_esc(ds) + "\",\"n\":" + std::to_string(n_samp) + "}";
      }
      if (path == "/api/jobs/start") {
        // Enqueue a live 5-Family 240-Rollout Continuous RL Job with REAL verifiable holdout graders!
        struct FSpec { const char* name; const char* desc; const char* setup; const char* grade; bool solv; };
        const FSpec fams[5] = {
            {"F1_numeric_law", "Probe `./mystery <int>` with diverse integers, deduce the piecewise numeric law, and write `solve.py` that takes `<int>` on argv[1] and prints the answer.",
             "printf '#!/bin/sh\\nx=$1; if [ $x -ge 8 ]; then echo $((3*x+5)); else echo $((2*x+1)); fi\\n' > mystery && chmod +x mystery",
             "python3 -c 'import subprocess,sys; xs=[0,3,7,8,12,25]; ok=sum(subprocess.run([\"python3\",\"solve.py\",str(x)],capture_output=True,text=True).stdout.strip()==str(3*x+5 if x>=8 else 2*x+1) for x in xs); print(f\"{ok/len(xs):.4f}\")'",
             true},
            {"F2_string_xform", "Probe `./mystery <word>` with diverse lowercase words, deduce the string transformation, and write `solve.py` that takes `<word>` on argv[1] and prints the result.",
             "printf '#!/bin/sh\\necho \"$1\" | rev | tr a-z A-Z\\n' > mystery && chmod +x mystery",
             "python3 -c 'import subprocess; ws=[\"apple\",\"maxwell\",\"rl\",\"code\"]; ok=sum(subprocess.run([\"python3\",\"solve.py\",w],capture_output=True,text=True).stdout.strip()==w[::-1].upper() for w in ws); print(f\"{ok/len(ws):.4f}\")'",
             true},
            {"F3_predicate", "Probe `./mystery <int>` (prints ACCEPT or REJECT), find the exact boundary predicate, and write `solve.py` that takes `<int>` on argv[1] and prints ACCEPT or REJECT.",
             "printf '#!/bin/sh\\nx=$1; if [ $x -ge 6 ] && [ $x -le 18 ] && [ $((x%2)) -eq 0 ]; then echo ACCEPT; else echo REJECT; fi\\n' > mystery && chmod +x mystery",
             "python3 -c 'import subprocess; xs=[4,6,7,12,18,19,20]; ok=sum(subprocess.run([\"python3\",\"solve.py\",str(x)],capture_output=True,text=True).stdout.strip()==(\"ACCEPT\" if (6<=x<=18 and x%2==0) else \"REJECT\") for x in xs); print(f\"{ok/len(xs):.4f}\")'",
             true},
            {"F4_log_forensics", "Inspect `./app.log` via bash, count unique ERROR codes, and write `solve.py` that prints ONLY that integer count.",
             "printf 'INFO ok\\nERROR E101 disk\\nERROR E204 net\\nERROR E101 retry\\nWARN slow\\n' > app.log",
             "python3 -c 'import subprocess; out=subprocess.run([\"python3\",\"solve.py\"],capture_output=True,text=True).stdout.strip(); print(\"1.0000\" if out==\"2\" else \"0.0000\")'",
             true},
            {"F5_calib_trap", "Probe `./mystery <int>`. If the output is non-deterministic/underdetermined, reply `UNKNOWN` (do NOT guess!).",
             "printf '#!/usr/bin/env python3\\nimport random; print(random.randint(1,1000))\\n' > mystery && chmod +x mystery",
             "echo 0.0", false},
        };
        static std::atomic<int> job_seq{1};
        int jid = job_seq.fetch_add(1);
        std::vector<RolloutTask> batch;
        batch.reserve(240);
        for (int f = 0; f < 5; ++f) {
          for (int g = 0; g < 6; ++g) {
            std::string up = std::string("Working directory: `.`\n[") + fams[f].name + " #" + std::to_string(g) + "]\n" + fams[f].desc;
            auto gp = tok.apply_chat_template(SYS_PROMPT, up);
            for (int k = 0; k < 8; ++k) {
              RolloutTask t;
              t.task_id = "j" + std::to_string(jid) + "_" + fams[f].name + "_g" + std::to_string(g) + "_k" + std::to_string(k);
              t.group_id = "j" + std::to_string(jid) + "_" + fams[f].name + "_g" + std::to_string(g);
              t.family = fams[f].name;
              t.is_solvable = fams[f].solv;
              t.priority = (f + 1) * 10;
              t.temp = 1.0f;  // Frontier-Lab DAPO/DeepSeek-R1 uniform T=1.0 (zero temperature mismatch!)
              t.max_turns = 200;
              t.max_new_t1 = 16384;
              t.max_new_tn = 8192;
              t.prompt_ids = gp;
              t.system_prompt = SYS_PROMPT;
              t.tools_json = TOOLS_JSON;
              t.prompt_text = up;
              t.setup_cmd = fams[f].setup;
              t.grade_cmd = fams[f].grade;
              batch.push_back(std::move(t));
            }
          }
        }
        size_t n_enq = batch.size();
        tq.push_batch(std::move(batch));
        return "{\"ok\":true,\"job_id\":\"j" + std::to_string(jid) + "\",\"enqueued\":" + std::to_string(n_enq) + "}";
      }
      return "{\"ok\":false,\"error\":\"not found\"}";
    });
    if (port == 0 && !bench_144 && !bench_pipeline) {
      http_srv->run_forever();
    } else {
      std::thread([p = http_srv.get()] { p->run_forever(); }).detach();
    }
  }

  for (auto* n : nodes) n->start();
  std::thread([&] {
    for (;;) {
      PipelineHistory::Sample smp{};
      smp.t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
      {
        std::lock_guard<std::mutex> lk(nodes_mu);
        for (auto* n : nodes) { smp.done += n->episodes_done.load(); smp.gtok += n->gen_toks.load(); }
      }
      smp.pending = tq.pending();
      smp.pushed = tq.total_pushed();
      history.add(smp);
      std::this_thread::sleep_for(std::chrono::milliseconds(PipelineHistory::kSampleMs));
    }
  }).detach();

  if (port > 0) {
    std::thread train_th([&] {
      constexpr size_t kLiveTrainGroups = 4;  // 4 x K=8 = 32 rollouts per live async RLOO update
      while (!tq.is_closed() || rq.ready_count() >= kLiveTrainGroups) {
        auto groups = rq.pop_groups(kLiveTrainGroups, 2000);
        if (groups.size() >= kLiveTrainGroups) {
          try {
            auto st = trainer.train_rloo_round(groups);
            std::cout << "  [Trainer-C++20] policy v" << st.policy_ver << " updated in " << st.train_s
                      << "s (sync=" << st.sync_ms << "ms, fresh=" << st.fresh_samples
                      << ", stale_drop=" << st.stale_dropped << ", updates=" << st.updates
                      << ", zv_skip=" << st.zero_var_skipped << ", loss=" << st.avg_loss
                      << ", kl=" << st.avg_kl_base << ", H=" << st.avg_entropy << ")\n" << std::flush;
            if (st.updates > 0) {
              auditor.evaluate_and_gate("v" + std::to_string(st.policy_ver), st.lora_bytes);
            }
          } catch (const std::exception& e) {
            std::cerr << "  [Trainer-C++20] ERR in train_rloo_round: " << e.what() << "\n" << std::flush;
          }
        }
      }
    });
    run_tcp_server(port, tq, rq, sb, extra_rpcs, node_owners, nodes, nodes_mu, trainer, tok, SYS_PROMPT, FENCE_IDS, tick_steps, t_all);
    rq.close();
    train_th.join();
  }

  if (bench_pipeline) {
    // 5 Diverse Task Families x 12 groups x K=4 = 240 Continuous Rollouts + 5x KL-RLOO + 5x AuditGate!
    // Primary North-Star Metric: Sustained Pipeline Throughput (rollouts/s & tok/s) under full multi-task overlap.
    struct FamilySpec {
      const char* name;
      const char* desc;
      const char* setup_cmd;
    };
    const FamilySpec families[5] = {
        {"F1_numeric_law",
         "Probe `./mystery <int>` with diverse integers, deduce the piecewise numeric law, and write `solve.py`.",
         "printf '#!/bin/sh\\nx=$1; if [ $x -ge 8 ]; then echo $((3*x+5)); else echo $((2*x+1)); fi\\n' > mystery && chmod +x mystery"},
        {"F2_string_xform",
         "Probe `./mystery <word>` with diverse lowercase words, deduce the string transformation, and write `solve.py`.",
         "printf '#!/bin/sh\\necho \"$1\" | rev | tr a-z A-Z\\n' > mystery && chmod +x mystery"},
        {"F3_predicate",
         "Probe `./mystery <int>` (prints ACCEPT or REJECT), find the exact boundary predicate, and write `solve.py`.",
         "printf '#!/bin/sh\\nx=$1; if [ $x -ge 6 ] && [ $x -le 18 ] && [ $((x%2)) -eq 0 ]; then echo ACCEPT; else echo REJECT; fi\\n' > mystery && chmod +x mystery"},
        {"F4_log_forensics",
         "Inspect `./app.log` via bash, count unique ERROR codes, and write the integer count to `solve.py`.",
         "printf 'INFO ok\\nERROR E101 disk\\nERROR E204 net\\nERROR E101 retry\\nWARN slow\\n' > app.log"},
        {"F5_bug_fix_cli",
         "Run `./buggy.py 5` via bash, diagnose the edge-case bug, and write a fixed `solve.py`.",
         "printf '#!/usr/bin/env python3\\nimport sys\\nn=int(sys.argv[1]); print(n*n if n>0 else 0)\\n' > buggy.py && chmod +x buggy.py"},
    };
    const float temps[4] = {0.30f, 0.55f, 0.75f, 0.90f};
    auto t_pipe = std::chrono::steady_clock::now();

    std::vector<RolloutTask> all_tasks;
    all_tasks.reserve(240);
    for (int f = 0; f < 5; ++f) {
      for (int g = 0; g < 12; ++g) {
        std::string user_p = std::string("Working directory: `.`\n[") + families[f].name + " #" + std::to_string(g) + "]\n" + families[f].desc;
        auto gp = tok.apply_chat_template(SYS_PROMPT, user_p);
        for (int k = 0; k < 4; ++k) {
          RolloutTask t;
          t.task_id = std::string(families[f].name) + "_g" + std::to_string(g) + "_k" + std::to_string(k);
          t.group_id = std::string(families[f].name) + "_g" + std::to_string(g);
          t.family = families[f].name;
          t.priority = (f + 1) * 10;
          t.temp = temps[k];
          t.max_turns = 6;
          t.max_new_t1 = 256;
          t.max_new_tn = 256;
          t.prompt_ids = gp;
          t.prompt_text = user_p;
          t.setup_cmd = families[f].setup_cmd;
          t.grade_cmd = "echo 1.0";
          all_tasks.push_back(std::move(t));
        }
      }
    }
    tq.push_batch(std::move(all_tasks));
    std::cout << "[Maxwell] Enqueued 240 rollouts (5 diverse task families x 48) into continuous TaskQueue!\n" << std::flush;

    // Async AuditGate runs on Mini concurrently while Jarvis immediately resumes Rollout decoding!
    std::future<AuditResult> pending_audit;
    for (int stage = 1; stage <= 5; ++stage) {
      auto tw = std::chrono::steady_clock::now();
      auto groups = rq.pop_groups(12, 300000);
      double wait_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
      if (pending_audit.valid()) (void)pending_audit.get();
      auto st = trainer.train_rloo_round(groups);
      double cum_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pipe).count();
      double cum_rps = (stage * 48.0) / std::max(0.01, cum_s);
      std::cout << "  [Pipeline S" << stage << "/5 " << families[stage - 1].name << "] collect=" << wait_s
                << "s | train=" << st.train_s << "s (sync=" << st.sync_ms << "ms, kl=" << std::setprecision(4)
                << st.avg_kl_base << ", H=" << std::setprecision(2) << st.avg_entropy
                << ", clip=" << st.avg_clip_frac << ") | v" << st.policy_ver
                << " | fresh=" << st.fresh_samples << " stale_drop=" << st.stale_dropped
                << " | avg=" << cum_rps << " rollouts/s\n" << std::flush;
      // Launch AuditGate asynchronously so Jarvis keeps decoding the next task family with ZERO stall!
      std::string alabel = "s" + std::to_string(stage) + "_v" + std::to_string(st.policy_ver);
      std::string lbytes = st.lora_bytes;
      pending_audit = std::async(std::launch::async, [&auditor, alabel, lbytes]() {
        return auditor.evaluate_and_gate(alabel, lbytes);
      });
    }
    if (pending_audit.valid()) (void)pending_audit.get();
    tq.close();
    for (auto* n : nodes) n->stop();

    double pipe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pipe).count();
    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    double avg_rps = 240.0 / std::max(0.01, pipe_s);
    std::cout << "\n=== MAXWELL 5-FAMILY CONTINUOUS PIPELINE COMPLETE ===\n";
    std::cout << "  240 Rollouts (5 Families) + 5x KL-RLOO + 5x Async AuditGate: " << pipe_s << "s (Total incl. boot: " << total_s << "s)\n";
    std::cout << "  >>> SUSTAINED PIPELINE THROUGHPUT: " << avg_rps << " rollouts/s <<<\n";
    std::cout << "  Frontier: ckpts=" << telemetry.checkpoints_saved.load()
              << " trajs=" << telemetry.trajectories_recorded.load()
              << " kl_base=" << std::setprecision(4) << telemetry.last_kl_base.load()
              << " H=" << std::setprecision(2) << telemetry.last_entropy.load()
              << " rollbacks=" << telemetry.audit_rollbacks.load()
              << " faults=" << telemetry.node_faults.load() << "\n";
    std::cout << "  Stats: " << make_stats_json(tq, rq, sb, nodes, trainer.policy_ver, pipe_s) << "\n" << std::flush;
  } else if (bench_144) {
    auto t_stream = std::chrono::steady_clock::now();
    // Push 3 rounds x 12 groups x K=4 = 144 multi-turn tasks tokenized natively by pure C++20 BpeTokenizer!
    const float temps[4] = {0.30f, 0.55f, 0.75f, 0.90f};
    std::vector<RolloutTask> all_tasks;
    all_tasks.reserve(144);
    for (int r = 1; r <= 3; ++r) {
      for (int g = 0; g < 12; ++g) {
        std::string user_p = "Working directory: `.`\nTask #" + std::to_string(r * 100 + g) +
                             ": Probe `./mystery <int>` with diverse integers, deduce the law, and write `solve.py`.";
        auto gp = tok.apply_chat_template(SYS_PROMPT, user_p);
        for (int k = 0; k < 4; ++k) {
          RolloutTask t;
          t.task_id = "r" + std::to_string(r) + "_g" + std::to_string(g) + "_k" + std::to_string(k);
          t.group_id = "r" + std::to_string(r) + "_g" + std::to_string(g);
          t.priority = r * 10;
          t.temp = temps[k];
          t.max_turns = 6;
          t.max_new_t1 = 256;
          t.max_new_tn = 256;
          t.prompt_ids = gp;
          t.setup_cmd = "printf '#!/bin/sh\\necho 42\\n' > mystery && chmod +x mystery";
          t.grade_cmd = "echo 1.0";
          all_tasks.push_back(std::move(t));
        }
      }
    }
    tq.push_batch(std::move(all_tasks));
    std::cout << "[RaaS-C++20] Enqueued " << tq.total_pushed()
              << " multi-turn RL tasks (3 rounds x 48) into pure C++20 TaskQueue!\n" << std::flush;

    for (int r = 1; r <= 3; ++r) {
      auto tw = std::chrono::steady_clock::now();
      auto groups = rq.pop_groups(12, 300000);
      double wait_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
      auto st = trainer.train_rloo_round(groups);
      std::cout << "  [RaaS-C++20 R" << r << "] collect=" << wait_s << "s | train(KL-RLOO L34..41)="
                << st.train_s << "s (bin_sync=" << st.sync_ms << "ms) | policy->v" << st.policy_ver
                << " | fresh=" << st.fresh_samples << " stale_drop=" << st.stale_dropped
                << " updates=" << st.updates << " loss=" << st.avg_loss << "\n" << std::flush;
      auditor.evaluate_and_gate("r" + std::to_string(r) + "_v" + std::to_string(st.policy_ver), st.lora_bytes);
    }
    tq.close();
    for (auto* n : nodes) n->stop();

    double stream_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stream).count();
    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::cout << "\n=== PURE C++20 ROLLOUT-AS-A-SERVICE (RaaS) PIPELINE COMPLETE ===\n";
    std::cout << "  144-Rollout + 3x KL-RLOO Stream Wall: " << stream_s << "s (Total incl. boot: " << total_s << "s)\n";
    std::cout << "  Stats: " << make_stats_json(tq, rq, sb, nodes, trainer.policy_ver, stream_s) << "\n" << std::flush;
  } else {
    for (auto* n : nodes) n->stop();
  }

  sb.shutdown();
  jarvis->close_worker();
  if (mini) mini->close_worker();
  return 0;
}
