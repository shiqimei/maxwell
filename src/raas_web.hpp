#pragma once
// Pure C++20 Host-Side Web Search & Fetch Service for Maxwell (TinyFish Search + Fetch APIs).
// - Zero Python, zero extra link deps (direct POSIX execvp("/usr/bin/curl") — no shell injection!).
// - Auto-loads TINYFISH_API_KEY from env or local untracked `.env`.
// - Built-in blocked_domains anti-leakage guard + thread-safe RAM & disk cache (<1ms hit on K=8 RL rollouts!).

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mrl::raas {

struct WebResult {
  int exit_code = 0;
  std::string text;
  double wall_ms = 0.0;
  bool cached = false;
};

class TinyFishWebService {
 public:
  explicit TinyFishWebService(std::string cache_dir = "/tmp/maxwell/web_cache")
      : cache_dir_(std::move(cache_dir)) {
    api_key_ = load_api_key();
    if (!cache_dir_.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(cache_dir_, ec);
    }
  }

  bool enabled() const { return !api_key_.empty(); }

  static bool is_blocked_url(const std::string& url) {
    std::string lo = url;
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    static const char* kBlocked[] = {
        "huggingface.co",
        "hf.co",
        "harbor-datasets",
        "laude-institute/harbor",
        "terminal-bench",
        "gpqa",
        "humaneval",
        "swebench",
        "swe-bench",
        "bigcodebench",
        "livecodebench",
        "kaggle.com/datasets",
        "eval_result",
        "eval-result",
    };
    for (const char* b : kBlocked) {
      if (lo.find(b) != std::string::npos) return true;
    }
    return false;
  }

  WebResult search(const std::string& query) {
    auto t0 = std::chrono::steady_clock::now();
    WebResult wr;
    if (query.empty()) {
      wr.exit_code = 1;
      wr.text = "ERROR: empty search query.";
      return wr;
    }
    if (api_key_.empty()) {
      wr.exit_code = 1;
      wr.text = "ERROR: TINYFISH_API_KEY not configured in environment or .env.";
      return wr;
    }
    std::string ckey = "s_" + fnv1a_hex(query);
    if (try_cache_get(ckey, wr.text)) {
      wr.cached = true;
      wr.wall_ms = elapsed_ms(t0);
      return wr;
    }

    std::string url = "https://api.search.tinyfish.ai?query=" + url_encode(query);
    std::vector<std::string> args = {
        "/usr/bin/curl", "-sS", "-m", "15",
        "-H", "X-API-Key: " + api_key_,
        "-H", "Accept: application/json",
        url
    };
    std::string body;
    int rc = run_curl(args, body);
    if (rc != 0 || body.empty()) {
      wr.exit_code = 1;
      wr.text = "ERROR: web_search request failed (curl exit " + std::to_string(rc) + ").";
      wr.wall_ms = elapsed_ms(t0);
      return wr;
    }

    std::string formatted = format_search_json(body, 5, 2200);
    if (formatted.empty()) {
      wr.exit_code = 1;
      wr.text = "No search results found for query: " + query;
    } else {
      wr.text = formatted;
      cache_put(ckey, wr.text);
    }
    wr.wall_ms = elapsed_ms(t0);
    return wr;
  }

  WebResult fetch(const std::string& url) {
    auto t0 = std::chrono::steady_clock::now();
    WebResult wr;
    if (url.empty() || (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0)) {
      wr.exit_code = 1;
      wr.text = "ERROR: web_fetch requires a valid http:// or https:// URL.";
      return wr;
    }
    if (is_blocked_url(url)) {
      wr.exit_code = 1;
      wr.text = "ERROR: url_not_allowed (domain blocked by anti-leakage policy).";
      return wr;
    }
    if (api_key_.empty()) {
      wr.exit_code = 1;
      wr.text = "ERROR: TINYFISH_API_KEY not configured in environment or .env.";
      return wr;
    }
    std::string ckey = "f_" + fnv1a_hex(url);
    if (try_cache_get(ckey, wr.text)) {
      wr.cached = true;
      wr.wall_ms = elapsed_ms(t0);
      return wr;
    }

    std::string payload = "{\"urls\":[\"" + json_escape(url) + "\"]}";
    std::vector<std::string> args = {
        "/usr/bin/curl", "-sS", "-m", "20", "-X", "POST",
        "-H", "X-API-Key: " + api_key_,
        "-H", "Content-Type: application/json",
        "-H", "Accept: application/json",
        "-d", payload,
        "https://api.fetch.tinyfish.ai"
    };
    std::string body;
    int rc = run_curl(args, body);
    if (rc != 0 || body.empty()) {
      wr.exit_code = 1;
      wr.text = "ERROR: web_fetch request failed (curl exit " + std::to_string(rc) + ").";
      wr.wall_ms = elapsed_ms(t0);
      return wr;
    }

    std::string formatted = format_fetch_json(body, 6000);
    if (formatted.empty()) {
      wr.exit_code = 1;
      wr.text = "ERROR: empty or unparseable page content from " + url;
    } else {
      wr.text = formatted;
      cache_put(ckey, wr.text);
    }
    wr.wall_ms = elapsed_ms(t0);
    return wr;
  }

 private:
  static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  static std::string load_api_key() {
    if (const char* env = std::getenv("TINYFISH_API_KEY"); env && env[0]) {
      return std::string(env);
    }
    static const char* kPaths[] = {".env", "/tmp/maxwell/.env", "/root/.fen/paddle-jam/maxwell/.env"};
    for (const char* p : kPaths) {
      std::ifstream ifs(p);
      if (!ifs) continue;
      std::string line;
      while (std::getline(ifs, line)) {
        size_t a = line.find_first_not_of(" \t\r\n");
        if (a == std::string::npos || line[a] == '#') continue;
        size_t eq = line.find('=', a);
        if (eq == std::string::npos) continue;
        std::string k = line.substr(a, eq - a);
        while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
        if (k == "TINYFISH_API_KEY") {
          std::string v = line.substr(eq + 1);
          size_t va = v.find_first_not_of(" \t\"'");
          size_t vb = v.find_last_not_of(" \t\r\n\"'");
          if (va != std::string::npos && vb >= va) return v.substr(va, vb - va + 1);
        }
      }
    }
    return "";
  }

  static std::string fnv1a_hex(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
  }

  static std::string url_encode(const std::string& s) {
    std::string out;
    out.reserve(s.size() * 2);
    static const char* hex = "0123456789ABCDEF";
    for (unsigned char c : s) {
      if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
        out.push_back(static_cast<char>(c));
      } else if (c == ' ') {
        out.push_back('+');
      } else {
        out.push_back('%');
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 15]);
      }
    }
    return out;
  }

  static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
      if (c == '"') out += "\\\"";
      else if (c == '\\') out += "\\\\";
      else if (c == '\n') out += "\\n";
      else if (c == '\r') out += "\\r";
      else if (c == '\t') out += "\\t";
      else if (c >= 0x20) out.push_back(static_cast<char>(c));
    }
    return out;
  }

  static int run_curl(const std::vector<std::string>& args, std::string& out_body) {
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return -1; }
    if (pid == 0) {
      dup2(pfd[1], STDOUT_FILENO);
      int devnull = open("/dev/null", O_WRONLY);
      if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
      close(pfd[0]); close(pfd[1]);
      std::vector<char*> argv;
      argv.reserve(args.size() + 1);
      for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
      argv.push_back(nullptr);
      execvp(argv[0], argv.data());
      _exit(127);
    }
    close(pfd[1]);
    char buf[8192];
    ssize_t n;
    while ((n = read(pfd[0], buf, sizeof(buf))) > 0) {
      if (out_body.size() < 262144) out_body.append(buf, static_cast<size_t>(n));
    }
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  }

  // Minimal zero-dep JSON string value extractor for key `"field":"..."` starting at pos
  static bool extract_json_str(const std::string& js, size_t start, size_t end, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = js.find(pat, start);
    if (p == std::string::npos || p >= end) return false;
    size_t col = js.find(':', p + pat.size());
    if (col == std::string::npos || col >= end) return false;
    size_t q = col + 1;
    while (q < end && (js[q] == ' ' || js[q] == '\t' || js[q] == '\n' || js[q] == '\r')) q++;
    if (q >= end || js[q] != '"') return false;
    q++;
    out.clear();
    while (q < end) {
      char c = js[q++];
      if (c == '"') return true;
      if (c == '\\' && q < end) {
        char e = js[q++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u':
            if (q + 4 <= end) {
              unsigned int cp = 0;
              std::sscanf(js.c_str() + q, "%4x", &cp);
              q += 4;
              if (cp < 0x80) out.push_back(static_cast<char>(cp));
              else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
              } else {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
              }
            }
            break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  static std::string format_search_json(const std::string& js, int max_results, size_t max_chars) {
    size_t arr = js.find("\"results\"");
    if (arr == std::string::npos) return "";
    size_t pos = js.find('[', arr);
    if (pos == std::string::npos) return "";
    pos++;
    std::ostringstream oss;
    int shown = 0;
    while (pos < js.size() && shown < max_results) {
      size_t obj_s = js.find('{', pos);
      if (obj_s == std::string::npos) break;
      int depth = 0;
      bool in_str = false;
      size_t obj_e = obj_s;
      for (; obj_e < js.size(); ++obj_e) {
        char c = js[obj_e];
        if (in_str) {
          if (c == '\\') { obj_e++; continue; }
          if (c == '"') in_str = false;
        } else {
          if (c == '"') in_str = true;
          else if (c == '{') depth++;
          else if (c == '}' && --depth == 0) break;
        }
      }
      if (obj_e >= js.size()) break;
      std::string title, url, snippet;
      extract_json_str(js, obj_s, obj_e, "title", title);
      extract_json_str(js, obj_s, obj_e, "url", url);
      extract_json_str(js, obj_s, obj_e, "snippet", snippet);
      pos = obj_e + 1;
      if (url.empty() || is_blocked_url(url)) continue;
      shown++;
      oss << "[" << shown << "] " << title << "\nURL: " << url << "\n";
      if (!snippet.empty()) oss << "Snippet: " << snippet << "\n";
      oss << "\n";
      if (oss.str().size() >= max_chars) break;
    }
    std::string res = oss.str();
    if (res.size() > max_chars) res.resize(max_chars);
    return res;
  }

  static std::string format_fetch_json(const std::string& js, size_t max_chars) {
    std::string title, text;
    extract_json_str(js, 0, js.size(), "title", title);
    extract_json_str(js, 0, js.size(), "text", text);
    if (text.empty()) return "";
    std::string out = title.empty() ? text : ("# " + title + "\n\n" + text);
    if (out.size() > max_chars) {
      out.resize(max_chars);
      out += "\n...[truncated]";
    }
    return out;
  }

  bool try_cache_get(const std::string& key, std::string& out) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = mem_cache_.find(key);
      if (it != mem_cache_.end()) { out = it->second; return true; }
    }
    if (!cache_dir_.empty()) {
      std::ifstream ifs(cache_dir_ + "/" + key + ".txt");
      if (ifs) {
        std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (!buf.empty()) {
          std::lock_guard<std::mutex> lk(mu_);
          mem_cache_[key] = buf;
          out = std::move(buf);
          return true;
        }
      }
    }
    return false;
  }

  void cache_put(const std::string& key, const std::string& val) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (mem_cache_.size() > 4096) mem_cache_.clear();
      mem_cache_[key] = val;
    }
    if (!cache_dir_.empty()) {
      std::ofstream ofs(cache_dir_ + "/" + key + ".txt");
      if (ofs) ofs << val;
    }
  }

  std::string api_key_;
  std::string cache_dir_;
  std::mutex mu_;
  std::unordered_map<std::string, std::string> mem_cache_;
};

}  // namespace mrl::raas
