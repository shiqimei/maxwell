#pragma once
// Pure C++20 Host-Side Web Search & Fetch Service for Maxwell (TinyFish Search + Fetch APIs).
// - Zero Python, zero extra link deps (direct POSIX execvp("/usr/bin/curl") — no shell injection!).
// - Auto-loads TINYFISH_API_KEY from env or local untracked `.env`.
// - Built-in blocked_domains anti-leakage guard + thread-safe RAM & disk cache (<1ms hit on K=8 RL rollouts!).

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sqlite3.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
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
#include <thread>
#include <unordered_map>
#include <vector>

namespace mrl::raas {

struct WebResult {
  int exit_code = 0;
  std::string text;
  std::string source;  // "tinyfish_search", "tinyfish_fetch", "wikipedia_api", "cache", "blocked"
  double wall_ms = 0.0;
  bool cached = false;
};

class TinyFishWebService {
 public:
  explicit TinyFishWebService(std::string cache_dir = "/tmp/maxwell/web_cache",
                              std::string arxiv_db_override = "")
      : cache_dir_(std::move(cache_dir)) {
    api_key_ = load_api_key();
    if (const char* ku = std::getenv("KIWIX_URL"); ku && ku[0]) {
      kiwix_url_ = ku;
    } else {
      kiwix_url_ = "http://127.0.0.1:8099";
    }
    if (const char* ad = std::getenv("ARXIV_DB_PATH"); !arxiv_db_override.empty()) {
      arxiv_db_path_ = std::move(arxiv_db_override);
    } else if (ad && ad[0]) {
      arxiv_db_path_ = ad;
    } else {
      arxiv_db_path_ = "/Volumes/JarvisData/Services/arxiv/arxiv_fts5.db";
    }
    rfc_dir_ = (std::getenv("RFC_DIR") && std::getenv("RFC_DIR")[0])
                   ? std::getenv("RFC_DIR")
                   : "/Volumes/JarvisData/Services/rfc";
    oeis_dir_ = (std::getenv("OEIS_DIR") && std::getenv("OEIS_DIR")[0])
                    ? std::getenv("OEIS_DIR")
                    : "/Volumes/JarvisData/Services/oeis";
    if (!cache_dir_.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(cache_dir_, ec);
    }
  }

  bool enabled() const { return !api_key_.empty(); }
  const std::string& kiwix_url() const { return kiwix_url_; }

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
      wr.source = "cache";
      wr.wall_ms = elapsed_ms(t0);
      return wr;
    }

    // L2 Fast-Paths: local offline Kiwix (<5ms) + local arXiv SQLite FTS5 (<3ms) + L3 TinyFish
    std::string kiwix_fmt = search_kiwix(query, 2, 1000);
    std::string arxiv_fmt = search_arxiv_local(query, 2, 1000);
    bool have_l2 = !kiwix_fmt.empty() || !arxiv_fmt.empty();
    std::string tf_fmt;
    if (!api_key_.empty()) {
      std::string url = "https://api.search.tinyfish.ai?query=" + url_encode(query);
      std::vector<std::string> args = {
          "/usr/bin/curl", "-sS", "-m", "15",
          "-H", "X-API-Key: " + api_key_,
          "-H", "Accept: application/json",
          url
      };
      std::string body;
      if (run_curl(args, body) == 0 && !body.empty()) {
        tf_fmt = format_search_json(body, have_l2 ? 2 : 5, have_l2 ? 1000 : 2200);
      }
    }

    std::string combined;
    std::string src;
    auto add_part = [&](const std::string& part, const char* tag) {
      if (part.empty()) return;
      combined += part;
      if (!src.empty()) src += "+";
      src += tag;
    };
    add_part(kiwix_fmt, "kiwix");
    add_part(arxiv_fmt, "arxiv");
    add_part(tf_fmt, "tinyfish");

    if (!combined.empty()) {
      if (combined.size() > 2600) combined.resize(2600);
      wr.text = std::move(combined);
      wr.source = (src == "tinyfish") ? "tinyfish_search" :
                  (src == "kiwix") ? "kiwix_local" :
                  (src == "arxiv") ? "arxiv_local" : src;
      cache_put(ckey, wr.text);
    } else {
      wr.exit_code = 1;
      wr.text = "No search results found for query: " + query;
    }
    wr.wall_ms = elapsed_ms(t0);
    return wr;
  }

  // Detect arxiv.org, alphaxiv.org, arxiv-vanity.com, or ar5iv(.labs.arxiv).org URLs -> local L2 arXiv / L3 ar5iv!
  static bool parse_arxiv_url(const std::string& url, std::string& out_id, bool& out_want_full) {
    size_t sc = url.find("://");
    if (sc == std::string::npos) return false;
    size_t hs = sc + 3;
    size_t ps = url.find('/', hs);
    if (ps == std::string::npos) return false;
    std::string host = url.substr(hs, ps - hs);
    for (char& c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    bool is_arxiv = (host == "arxiv.org" || host == "www.arxiv.org" || host == "export.arxiv.org" ||
                     host == "alphaxiv.org" || host == "www.alphaxiv.org" ||
                     host == "arxiv-vanity.com" || host == "www.arxiv-vanity.com");
    bool is_ar5iv = (host == "ar5iv.labs.arxiv.org" || host == "ar5iv.org");
    if (!is_arxiv && !is_ar5iv) return false;
    std::string path = url.substr(ps);
    size_t cut = path.find_first_of("#?");
    if (cut != std::string::npos) path.resize(cut);
    while (!path.empty() && path.back() == '/') path.pop_back();
    std::string id;
    if (path.rfind("/abs/", 0) == 0) { id = path.substr(5); out_want_full = false; }
    else if (path.rfind("/pdf/", 0) == 0) { id = path.substr(5); out_want_full = false; }
    else if (path.rfind("/overview/", 0) == 0) { id = path.substr(10); out_want_full = false; }
    else if (path.rfind("/papers/", 0) == 0) { id = path.substr(8); out_want_full = true; }
    else if (path.rfind("/html/", 0) == 0) { id = path.substr(6); out_want_full = true; }
    else return false;
    if (id.size() > 4 && id.compare(id.size() - 4, 4, ".pdf") == 0) id.resize(id.size() - 4);
    if (id.empty()) return false;
    if (is_ar5iv) out_want_full = true;
    out_id = id;
    return true;
  }

  // Detect https://<lang>[.m].wikipedia.org/wiki/<Title> -> extract (lang, title) for direct MediaWiki API routing!
  static bool parse_wikipedia_url(const std::string& url, std::string& out_lang, std::string& out_title) {
    size_t scheme = url.find("://");
    if (scheme == std::string::npos) return false;
    size_t host_s = scheme + 3;
    size_t path_s = url.find('/', host_s);
    if (path_s == std::string::npos) return false;
    std::string host = url.substr(host_s, path_s - host_s);
    for (char& c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string suf = ".wikipedia.org";
    if (host.size() <= suf.size() || host.compare(host.size() - suf.size(), suf.size(), suf) != 0) return false;
    std::string sub = host.substr(0, host.size() - suf.size());
    if (sub.size() > 2 && sub.compare(sub.size() - 2, 2, ".m") == 0) sub = sub.substr(0, sub.size() - 2);
    if (sub.empty() || sub.find('.') != std::string::npos) return false;
    const std::string wpref = "/wiki/";
    if (url.compare(path_s, wpref.size(), wpref) != 0) return false;
    size_t ts = path_s + wpref.size();
    size_t te = url.find_first_of("#?", ts);
    std::string title = (te == std::string::npos) ? url.substr(ts) : url.substr(ts, te - ts);
    if (title.empty()) return false;
    out_lang = sub;
    out_title = title;
    return true;
  }

  // Detect ietf.org/rfc/rfc<N>.txt or datatracker.ietf.org/doc/html/rfc<N>
  static bool parse_rfc_url(const std::string& url, std::string& out_num) {
    std::string lo = url;
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lo.find("ietf.org/") == std::string::npos && lo.find("rfc-editor.org/") == std::string::npos) return false;
    size_t p = lo.rfind("/rfc");
    if (p == std::string::npos) return false;
    size_t s = p + 4;
    std::string num;
    while (s < lo.size() && std::isdigit(static_cast<unsigned char>(lo[s]))) num.push_back(lo[s++]);
    if (num.empty()) return false;
    out_num = num;
    return true;
  }

  // Detect oeis.org/A<6-digit>
  static bool parse_oeis_url(const std::string& url, std::string& out_id) {
    std::string lo = url;
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    size_t h = lo.find("oeis.org/");
    if (h == std::string::npos) return false;
    size_t p = h + 9;
    if (p >= lo.size() || lo[p] != 'a') return false;
    std::string num;
    size_t q = p + 1;
    while (q < lo.size() && std::isdigit(static_cast<unsigned char>(lo[q]))) num.push_back(lo[q++]);
    if (num.size() < 4) return false;
    out_id = "A" + num;
    return true;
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
      wr.source = "blocked";
      wr.text = "ERROR: url_not_allowed (domain blocked by anti-leakage policy).";
      return wr;
    }
    std::string ckey = "f_" + fnv1a_hex(url);
    if (try_cache_get(ckey, wr.text)) {
      wr.cached = true;
      wr.source = "cache";
      wr.wall_ms = elapsed_ms(t0);
      return wr;
    }

    // L2 Fast-Path: Local Offline Kiwix SSD (<3ms, infinite QPS, zero external quota!)
    {
      std::string kfmt = fetch_kiwix_local(url, 6000);
      if (!kfmt.empty()) {
        wr.exit_code = 0;
        wr.text = std::move(kfmt);
        wr.source = "kiwix_local";
        cache_put(ckey, wr.text);
        wr.wall_ms = elapsed_ms(t0);
        return wr;
      }
    }

    // L2B + L3A Fast-Path: arXiv local SQLite (<1ms) / free ar5iv HTML / free export.arxiv.org API
    {
      std::string aid;
      bool want_full = false;
      if (parse_arxiv_url(url, aid, want_full)) {
        if (want_full) {
          std::string html_fmt = fetch_ar5iv_html(aid, 6000);
          if (!html_fmt.empty()) {
            wr.exit_code = 0;
            wr.text = std::move(html_fmt);
            wr.source = "ar5iv_html";
            cache_put(ckey, wr.text);
            wr.wall_ms = elapsed_ms(t0);
            return wr;
          }
        }
        std::string local_fmt = fetch_arxiv_local(aid, 6000);
        if (!local_fmt.empty()) {
          wr.exit_code = 0;
          wr.text = std::move(local_fmt);
          wr.source = "arxiv_local";
          cache_put(ckey, wr.text);
          wr.wall_ms = elapsed_ms(t0);
          return wr;
        }
        std::string api_fmt = fetch_arxiv_api(aid, 6000);
        if (!api_fmt.empty()) {
          wr.exit_code = 0;
          wr.text = std::move(api_fmt);
          wr.source = "arxiv_api";
          cache_put(ckey, wr.text);
          wr.wall_ms = elapsed_ms(t0);
          return wr;
        }
      }
    }

    // L2C Fast-Path: Local Offline IETF RFC (<0.2ms) & OEIS (<5ms) on SSD!
    {
      std::string rfc_num;
      if (parse_rfc_url(url, rfc_num)) {
        std::string rfmt = fetch_rfc_local(rfc_num, 6000);
        if (!rfmt.empty()) {
          wr.exit_code = 0;
          wr.text = std::move(rfmt);
          wr.source = "rfc_local";
          cache_put(ckey, wr.text);
          wr.wall_ms = elapsed_ms(t0);
          return wr;
        }
      }
      std::string oeis_id;
      if (parse_oeis_url(url, oeis_id)) {
        std::string ofmt = fetch_oeis_local(oeis_id, 6000);
        if (!ofmt.empty()) {
          wr.exit_code = 0;
          wr.text = std::move(ofmt);
          wr.source = "oeis_local";
          cache_put(ckey, wr.text);
          wr.wall_ms = elapsed_ms(t0);
          return wr;
        }
      }
    }

    // L3A Fast-Path: route Wikipedia articles directly to MediaWiki API (saves TinyFish rate limit!)
    std::string wlang, wtitle;
    if (parse_wikipedia_url(url, wlang, wtitle)) {
      std::string formatted = fetch_wikipedia_api(wlang, wtitle, 6000);
      if (!formatted.empty()) {
        wr.exit_code = 0;
        wr.text = formatted;
        wr.source = "wikipedia_api";
        cache_put(ckey, wr.text);
        wr.wall_ms = elapsed_ms(t0);
        return wr;
      }
    }

    if (api_key_.empty()) {
      wr.exit_code = 1;
      wr.text = "ERROR: TINYFISH_API_KEY not configured in environment or .env.";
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
      wr.source = "tinyfish_fetch";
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

  static std::string fetch_wikipedia_api(const std::string& lang, const std::string& raw_title, size_t max_chars) {
    std::string api_url = "https://" + lang + ".wikipedia.org/w/api.php"
                          "?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles=" + raw_title;
    std::vector<std::string> args = {
        "/usr/bin/curl", "-sS", "-L", "-m", "12",
        "-A", "MaxwellRL/1.0 (https://github.com/shiqimei/maxwell)",
        "-H", "Accept: application/json",
        api_url
    };
    std::string body;
    if (run_curl(args, body) != 0 || body.empty()) return "";
    size_t pages = body.find("\"pages\"");
    if (pages == std::string::npos) return "";
    std::string title, extract;
    extract_json_str(body, pages, body.size(), "title", title);
    extract_json_str(body, pages, body.size(), "extract", extract);
    if (extract.empty()) return "";
    // Match exact TinyFish Fetch output schema: "# <Title>\n\n<text>" truncated identically!
    std::string out = title.empty() ? extract : ("# " + title + "\n\n" + extract);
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

  static std::string decode_html_entities(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
      if (in[i] == '&') {
        size_t semi = in.find(';', i + 1);
        if (semi != std::string::npos && semi - i <= 8) {
          std::string ent = in.substr(i + 1, semi - i - 1);
          if (ent == "amp") { out.push_back('&'); i = semi; continue; }
          if (ent == "lt") { out.push_back('<'); i = semi; continue; }
          if (ent == "gt") { out.push_back('>'); i = semi; continue; }
          if (ent == "quot") { out.push_back('"'); i = semi; continue; }
          if (ent == "apos" || ent == "#39") { out.push_back('\''); i = semi; continue; }
          if (ent == "nbsp") { out.push_back(' '); i = semi; continue; }
        }
      }
      out.push_back(in[i]);
    }
    return out;
  }

  // Fast pure C++20 HTML -> clean text converter for local Kiwix ZIM pages
  static std::string html_to_clean_text(const std::string& html, std::string& out_title, size_t max_chars) {
    size_t ts = html.find("<title>");
    if (ts != std::string::npos) {
      size_t te = html.find("</title>", ts + 7);
      if (te != std::string::npos) out_title = decode_html_entities(html.substr(ts + 7, te - (ts + 7)));
    }
    std::string text;
    text.reserve(std::min<size_t>(html.size(), max_chars + 512));
    bool in_tag = false, skip_block = false;
    std::string tag_buf;
    int ws_run = 0;
    for (size_t i = 0; i < html.size() && text.size() < max_chars + 256; ++i) {
      char c = html[i];
      if (c == '<') {
        in_tag = true;
        tag_buf.clear();
        continue;
      }
      if (in_tag) {
        if (c == '>') {
          in_tag = false;
          std::string tl = tag_buf;
          for (char& ch : tl) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (tl.rfind("script", 0) == 0 || tl.rfind("style", 0) == 0 || tl.rfind("nav", 0) == 0) {
            skip_block = true;
          } else if (tl.rfind("/script", 0) == 0 || tl.rfind("/style", 0) == 0 || tl.rfind("/nav", 0) == 0) {
            skip_block = false;
          } else if (!skip_block && (tl.rfind("p", 0) == 0 || tl.rfind("/p", 0) == 0 || tl.rfind("br", 0) == 0 ||
                                     tl.rfind("div", 0) == 0 || tl.rfind("li", 0) == 0 || tl.rfind("h1", 0) == 0 ||
                                     tl.rfind("h2", 0) == 0 || tl.rfind("h3", 0) == 0 || tl.rfind("tr", 0) == 0)) {
            if (!text.empty() && text.back() != '\n') text.push_back('\n');
            ws_run = 1;
          }
        } else if (tag_buf.size() < 24) {
          tag_buf.push_back(c);
        }
        continue;
      }
      if (skip_block) continue;
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        if (ws_run == 0 && !text.empty()) text.push_back(' ');
        ws_run++;
      } else {
        text.push_back(c);
        ws_run = 0;
      }
    }
    text = decode_html_entities(text);
    size_t a = text.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    text = text.substr(a);
    std::string out = out_title.empty() ? text : ("# " + out_title + "\n\n" + text);
    if (out.size() > max_chars) {
      out.resize(max_chars);
      out += "\n...[truncated]";
    }
    return out;
  }

  // Refresh loaded Kiwix book IDs from local kiwix-serve catalog (auto-discovers newly downloaded ZIMs!)
  std::vector<std::string> kiwix_books() {
    auto now = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!kiwix_books_.empty() &&
          std::chrono::duration_cast<std::chrono::seconds>(now - kiwix_cat_ts_).count() < 30) {
        return kiwix_books_;
      }
    }
    std::vector<std::string> books;
    std::string body;
    std::vector<std::string> args = {"/usr/bin/curl", "-sS", "-m", "2", kiwix_url_ + "/catalog/v2/entries?count=64"};
    if (run_curl(args, body) == 0 && !body.empty()) {
      size_t p = 0;
      const std::string pat = "href=\"/content/";
      while ((p = body.find(pat, p)) != std::string::npos) {
        size_t s = p + pat.size();
        size_t e = body.find('"', s);
        if (e == std::string::npos) break;
        books.push_back(body.substr(s, e - s));
        p = e + 1;
      }
    }
    std::lock_guard<std::mutex> lk(mu_);
    kiwix_books_ = books;
    kiwix_cat_ts_ = now;
    return books;
  }

  std::string find_kiwix_book(const std::string& prefix) {
    for (const auto& b : kiwix_books()) {
      if (b.rfind(prefix, 0) == 0) return b;
    }
    return "";
  }

  std::string search_kiwix(const std::string& query, int max_results, size_t max_chars) {
    // kiwix-serve rejects multi-ZIM fulltext search mixing incompatible language stemmers (e.g. eng + zho);
    // auto-select zho if query contains UTF-8 CJK bytes, otherwise eng!
    bool has_cjk = false;
    for (unsigned char c : query) {
      if (c >= 0xE4) { has_cjk = true; break; }
    }
    std::string lang_f = has_cjk ? "&books.filter.lang=zho" : "&books.filter.lang=eng";
    std::string url = kiwix_url_ + "/search?pattern=" + url_encode(query) +
                      "&pageLength=" + std::to_string(max_results) + lang_f;
    std::string body;
    std::vector<std::string> args = {"/usr/bin/curl", "-sS", "-m", "8", url};
    if (run_curl(args, body) != 0 || body.empty()) return "";
    std::ostringstream oss;
    size_t pos = 0;
    int shown = 0;
    while (shown < max_results) {
      size_t href_p = body.find("<a href=\"/content/", pos);
      if (href_p == std::string::npos) break;
      size_t us = href_p + 9;
      size_t ue = body.find('"', us);
      if (ue == std::string::npos) break;
      std::string rel = body.substr(us, ue - us);
      size_t t_s = body.find('>', ue);
      size_t t_e = (t_s != std::string::npos) ? body.find("</a>", t_s) : std::string::npos;
      std::string title;
      if (t_s != std::string::npos && t_e != std::string::npos) {
        std::string dummy;
        title = decode_html_entities(body.substr(t_s + 1, t_e - (t_s + 1)));
        // strip any inner tags
        std::string clean_t;
        bool it = false;
        for (char c : title) { if (c == '<') it = true; else if (c == '>') it = false; else if (!it) clean_t.push_back(c); }
        size_t a = clean_t.find_first_not_of(" \t\r\n");
        size_t b = clean_t.find_last_not_of(" \t\r\n");
        title = (a != std::string::npos) ? clean_t.substr(a, b - a + 1) : rel;
      }
      size_t cs = body.find("<cite>", ue);
      size_t ce = (cs != std::string::npos) ? body.find("</cite>", cs) : std::string::npos;
      std::string snippet;
      if (cs != std::string::npos && ce != std::string::npos && cs < href_p + 2000) {
        std::string raw_s = body.substr(cs + 6, ce - (cs + 6));
        bool it = false;
        for (char c : raw_s) { if (c == '<') it = true; else if (c == '>') it = false; else if (!it) snippet.push_back(c); }
        snippet = decode_html_entities(snippet);
        if (snippet.size() > 260) snippet.resize(260);
      }
      pos = (ce != std::string::npos) ? ce + 7 : ue + 1;
      shown++;
      oss << "[L" << shown << "] " << title << "\nURL: " << kiwix_url_ << rel << "\n";
      if (!snippet.empty()) oss << "Snippet: " << snippet << "\n";
      oss << "\n";
      if (oss.str().size() >= max_chars) break;
    }
    return oss.str();
  }

  std::string fetch_kiwix_local(const std::string& url, size_t max_chars) {
    std::string target_url;
    if (url.rfind(kiwix_url_ + "/content/", 0) == 0) {
      target_url = url;
    } else {
      std::string wlang, wtitle;
      if (parse_wikipedia_url(url, wlang, wtitle)) {
        std::string book = find_kiwix_book("wikipedia_" + wlang + "_all_");
        if (!book.empty()) target_url = kiwix_url_ + "/content/" + book + "/A/" + wtitle;
      } else {
        // Check StackExchange / StackOverflow public URLs -> local ZIM book
        size_t sc = url.find("://");
        if (sc != std::string::npos) {
          size_t hs = sc + 3;
          size_t ps = url.find('/', hs);
          if (ps != std::string::npos) {
            std::string host = url.substr(hs, ps - hs);
            for (char& c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            std::string book = find_kiwix_book(host + "_en_all_");
            if (!book.empty()) target_url = kiwix_url_ + "/content/" + book + url.substr(ps);
          }
        }
      }
    }
    if (target_url.empty()) return "";
    std::string body;
    std::vector<std::string> args = {"/usr/bin/curl", "-sS", "-L", "-f", "-m", "5", target_url};
    if (run_curl(args, body) != 0 || body.empty()) return "";
    std::string title;
    return html_to_clean_text(body, title, max_chars);
  }

  static std::string build_fts5_query(const std::string& query, bool use_or) {
    std::vector<std::string> toks;
    std::string cur;
    for (unsigned char c : query) {
      if (std::isalnum(c) || c == '_') {
        cur.push_back(static_cast<char>(std::tolower(c)));
      } else {
        if (cur.size() >= 2) toks.push_back(cur);
        cur.clear();
      }
    }
    if (cur.size() >= 2) toks.push_back(cur);
    if (toks.empty()) return "";
    if (toks.size() > 6) toks.resize(6);
    std::string out;
    for (size_t i = 0; i < toks.size(); ++i) {
      if (i > 0) out += (use_or ? " OR " : " ");
      out += "\"" + toks[i] + "\"";
    }
    return out;
  }

  std::string search_arxiv_local(const std::string& query, int max_results, size_t max_chars) {
    if (arxiv_db_path_.empty() || !std::filesystem::exists(arxiv_db_path_)) return "";
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(arxiv_db_path_.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
      if (db) sqlite3_close(db);
      return "";
    }
    sqlite3_busy_timeout(db, 5000);
    auto run_q = [&](const std::string& fts_q) -> std::string {
      if (fts_q.empty()) return "";
      const char* sql =
          "SELECT p.id, p.title, p.categories, p.abstract "
          "FROM papers_fts f JOIN papers p ON p.rowid = f.rowid "
          "WHERE papers_fts MATCH ? ORDER BY bm25(papers_fts) LIMIT ?;";
      sqlite3_stmt* stmt = nullptr;
      if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) return "";
      sqlite3_bind_text(stmt, 1, fts_q.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_int(stmt, 2, max_results);
      std::ostringstream oss;
      int shown = 0;
      while (sqlite3_step(stmt) == SQLITE_ROW) {
        const char* cid = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        const char* ctitle = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        const char* ccats = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        const char* cabst = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        if (!cid || !ctitle) continue;
        std::string id(cid), title(ctitle), cats(ccats ? ccats : ""), abst(cabst ? cabst : "");
        if (abst.size() > 260) abst.resize(260);
        shown++;
        oss << "[A" << shown << "] " << title << " (arXiv:" << id;
        if (!cats.empty()) oss << ", " << cats;
        oss << ")\nURL: https://arxiv.org/abs/" << id << "\n";
        if (!abst.empty()) oss << "Snippet: " << abst << "\n";
        oss << "\n";
        if (oss.str().size() >= max_chars) break;
      }
      sqlite3_finalize(stmt);
      return oss.str();
    };
    std::string res = run_q(build_fts5_query(query, false));
    if (res.empty()) res = run_q(build_fts5_query(query, true));
    sqlite3_close(db);
    return res;
  }

  std::string fetch_arxiv_local(const std::string& raw_id, size_t max_chars) {
    if (arxiv_db_path_.empty() || !std::filesystem::exists(arxiv_db_path_)) return "";
    std::string id = raw_id;
    size_t vp = id.rfind('v');
    std::string base_id = id;
    if (vp != std::string::npos && vp + 1 < id.size() && std::isdigit(static_cast<unsigned char>(id[vp + 1]))) {
      base_id = id.substr(0, vp);
    }
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(arxiv_db_path_.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
      if (db) sqlite3_close(db);
      return "";
    }
    sqlite3_busy_timeout(db, 5000);
    const char* sql = "SELECT id, title, authors, categories, abstract FROM papers WHERE id = ? OR id = ? LIMIT 1;";
    sqlite3_stmt* stmt = nullptr;
    std::string out;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
      sqlite3_bind_text(stmt, 1, id.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(stmt, 2, base_id.c_str(), -1, SQLITE_TRANSIENT);
      if (sqlite3_step(stmt) == SQLITE_ROW) {
        std::string pid(reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0)));
        std::string title(reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1)));
        const char* ca = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        const char* cc = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        const char* cab = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        out = "# " + title + "\n\narXiv: " + pid;
        if (cc && cc[0]) out += " | Categories: " + std::string(cc);
        if (ca && ca[0]) out += " | Authors: " + std::string(ca);
        out += "\n\n";
        if (cab) out += cab;
      }
      sqlite3_finalize(stmt);
    }
    sqlite3_close(db);
    if (out.size() > max_chars) {
      out.resize(max_chars);
      out += "\n...[truncated]";
    }
    return out;
  }

  static std::string fetch_ar5iv_html(const std::string& aid, size_t max_chars) {
    std::string url = "https://ar5iv.labs.arxiv.org/html/" + aid;
    std::string body;
    std::vector<std::string> args = {
        "/usr/bin/curl", "-sS", "-L", "-f", "-m", "15",
        "-A", "MaxwellRL/1.0 (https://github.com/shiqimei/maxwell)",
        url
    };
    if (run_curl(args, body) != 0 || body.empty()) return "";
    std::string title;
    return html_to_clean_text(body, title, max_chars);
  }

  static std::string fetch_arxiv_api(const std::string& aid, size_t max_chars) {
    std::string url = "https://export.arxiv.org/api/query?id_list=" + url_encode(aid);
    std::string body;
    std::vector<std::string> args = {
        "/usr/bin/curl", "-sS", "-L", "-m", "12",
        "-A", "MaxwellRL/1.0 (https://github.com/shiqimei/maxwell)",
        url
    };
    if (run_curl(args, body) != 0 || body.empty()) return "";
    size_t ent = body.find("<entry>");
    if (ent == std::string::npos) return "";
    auto get_tag = [&](const std::string& tag) -> std::string {
      std::string o = "<" + tag + ">", c = "</" + tag + ">";
      size_t s = body.find(o, ent);
      if (s == std::string::npos) return "";
      size_t e = body.find(c, s + o.size());
      if (e == std::string::npos) return "";
      std::string raw = decode_html_entities(body.substr(s + o.size(), e - (s + o.size())));
      std::string clean;
      bool sp = false;
      for (char ch : raw) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') {
          if (!sp && !clean.empty()) clean.push_back(' ');
          sp = true;
        } else { clean.push_back(ch); sp = false; }
      }
      if (!clean.empty() && clean.back() == ' ') clean.pop_back();
      return clean;
    };
    std::string title = get_tag("title");
    std::string summary = get_tag("summary");
    if (summary.empty()) return "";
    std::string out = (title.empty() ? "" : ("# " + title + "\n\n")) + "arXiv: " + aid + "\n\n" + summary;
    if (out.size() > max_chars) {
      out.resize(max_chars);
      out += "\n...[truncated]";
    }
    return out;
  }

  std::string fetch_rfc_local(const std::string& rfc_num, size_t max_chars) const {
    if (rfc_dir_.empty()) return "";
    std::string p = rfc_dir_ + "/rfc" + rfc_num + ".txt";
    std::ifstream ifs(p);
    if (!ifs) return "";
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (body.empty()) return "";
    std::string out = "# RFC " + rfc_num + "\n\n" + body;
    if (out.size() > max_chars) {
      out.resize(max_chars);
      out += "\n...[truncated]";
    }
    return out;
  }

  std::string fetch_oeis_local(const std::string& oeis_id, size_t max_chars) const {
    if (oeis_dir_.empty()) return "";
    std::string names_gz = oeis_dir_ + "/names.gz";
    std::string strip_gz = oeis_dir_ + "/stripped.gz";
    if (!std::filesystem::exists(names_gz)) return "";
    auto grep_gz = [](const std::string& gz, const std::string& id) -> std::string {
      std::string out;
      std::vector<std::string> args = {"/usr/bin/zgrep", "-m", "1", "^" + id + " ", gz};
      if (run_curl(args, out) != 0) return "";
      while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
      return out;
    };
    std::string name_line = grep_gz(names_gz, oeis_id);
    std::string seq_line = std::filesystem::exists(strip_gz) ? grep_gz(strip_gz, oeis_id) : "";
    if (name_line.empty() && seq_line.empty()) return "";
    std::string out = "# OEIS " + oeis_id + "\n\n";
    if (!name_line.empty()) out += "Name: " + name_line + "\n";
    if (!seq_line.empty()) out += "Terms: " + seq_line + "\n";
    if (out.size() > max_chars) {
      out.resize(max_chars);
      out += "\n...[truncated]";
    }
    return out;
  }

  std::string api_key_;
  std::string kiwix_url_;
  std::string arxiv_db_path_;
  std::string rfc_dir_;
  std::string oeis_dir_;
  std::string cache_dir_;
  std::mutex mu_;
  std::unordered_map<std::string, std::string> mem_cache_;
  std::vector<std::string> kiwix_books_;
  std::chrono::steady_clock::time_point kiwix_cat_ts_{};
};

// Pure C++20 Loopback HTTP Gateway (127.0.0.1:8199) backing bash curl / Python / Node / HTTP_PROXY!
// Routes ALL sandbox HTTP(S) traffic through L0 Anti-Cheat -> L1 Cache -> L2 Kiwix/arXiv -> L3 API/TinyFish!
class WebGatewayServer {
 public:
  explicit WebGatewayServer(TinyFishWebService& web, int port = 8199)
      : web_(web), port_(port) {}
  ~WebGatewayServer() { stop(); }

  bool start() {
    if (running_.load()) return true;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      close(fd);
      return false;
    }
    if (listen(fd, 64) != 0) {
      close(fd);
      return false;
    }
    listen_fd_ = fd;
    running_.store(true);
    th_ = std::thread([this] { accept_loop(); });
    return true;
  }

  void stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
      shutdown(listen_fd_, SHUT_RDWR);
      close(listen_fd_);
      listen_fd_ = -1;
    }
    if (th_.joinable()) th_.join();
  }

  int port() const { return port_; }
  bool running() const { return running_.load(); }

 private:
  static std::string url_decode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i] == '%' && i + 2 < s.size()) {
        unsigned int v = 0;
        if (std::sscanf(s.c_str() + i + 1, "%2x", &v) == 1) {
          out.push_back(static_cast<char>(v));
          i += 2;
          continue;
        }
      } else if (s[i] == '+') {
        out.push_back(' ');
        continue;
      }
      out.push_back(s[i]);
    }
    return out;
  }

  void handle_client(int cfd) {
    struct timeval tv{5, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    char buf[8192];
    ssize_t n = recv(cfd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) { close(cfd); return; }
    buf[n] = '\0';
    std::string req(buf, static_cast<size_t>(n));
    size_t sp1 = req.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) { close(cfd); return; }
    std::string target = req.substr(sp1 + 1, sp2 - sp1 - 1);

    WebResult wr;
    if (target.rfind("/fetch?url=", 0) == 0) {
      wr = web_.fetch(url_decode(target.substr(11)));
    } else if (target.rfind("/search?q=", 0) == 0) {
      wr = web_.search(url_decode(target.substr(10)));
    } else if (target.rfind("http://", 0) == 0 || target.rfind("https://", 0) == 0) {
      // Standard HTTP_PROXY request: route directly through L0/L1/L2/L3 fetch!
      wr = web_.fetch(target);
    } else {
      wr.exit_code = 1;
      wr.source = "bad_request";
      wr.text = "ERROR: use /fetch?url=<encoded>, /search?q=<encoded>, or HTTP_PROXY.";
    }

    int code = (wr.exit_code == 0) ? 200 : (wr.source == "blocked" ? 403 : 502);
    const char* status = (code == 200) ? "OK" : (code == 403 ? "Forbidden" : "Bad Gateway");
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: text/plain; charset=utf-8\r\n"
        << "X-Maxwell-Source: " << wr.source << "\r\n"
        << "X-Maxwell-Cached: " << (wr.cached ? "1" : "0") << "\r\n"
        << "Content-Length: " << wr.text.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << wr.text;
    std::string resp = oss.str();
    size_t sent = 0;
    while (sent < resp.size()) {
      ssize_t w = send(cfd, resp.data() + sent, resp.size() - sent, 0);
      if (w <= 0) break;
      sent += static_cast<size_t>(w);
    }
    close(cfd);
  }

  void accept_loop() {
    while (running_.load()) {
      sockaddr_in cli{};
      socklen_t clen = sizeof(cli);
      int cfd = accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
      if (cfd < 0) {
        if (!running_.load()) break;
        continue;
      }
      std::thread([this, cfd] { handle_client(cfd); }).detach();
    }
  }

  TinyFishWebService& web_;
  int port_;
  int listen_fd_ = -1;
  std::atomic<bool> running_{false};
  std::thread th_;
};

// Full-Stack Integration Test verifying EVERY tier:
// L0 Anti-Cheat -> L1 RAM & Disk Cache -> L2A Kiwix SSD -> L2B arXiv FTS5 ->
// L3A Wikipedia API -> L3B arXiv API & ar5iv HTML -> L3C TinyFish Real-Time Fallback!
inline bool run_web_self_test(std::ostream& os) {
  auto check = [&](const char* name, bool ok, const std::string& detail) {
    os << "  [" << (ok ? "PASS" : "FAIL") << "] " << name << ": " << detail << "\n";
    return ok;
  };
  bool all_ok = true;
  os << "=== Maxwell Web Search & Fetch Full-Stack Integration Test (L0/L1/L2/L3) ===\n";

  // 0. URL Parser Unit Checks
  std::string lang, title, aid;
  bool want_full = false;
  bool p1 = TinyFishWebService::parse_wikipedia_url("https://en.wikipedia.org/wiki/Electron_mass", lang, title) &&
            lang == "en" && title == "Electron_mass";
  bool p2 = TinyFishWebService::parse_wikipedia_url("https://en.m.wikipedia.org/wiki/Maxwell%27s_equations#Formulation", lang, title) &&
            lang == "en" && title == "Maxwell%27s_equations";
  bool p3 = !TinyFishWebService::parse_wikipedia_url("https://arxiv.org/abs/2501.00001", lang, title);
  bool p4 = TinyFishWebService::parse_arxiv_url("https://arxiv.org/abs/1706.03762", aid, want_full) &&
            aid == "1706.03762" && !want_full;
  bool p5 = TinyFishWebService::parse_arxiv_url("https://ar5iv.labs.arxiv.org/html/1706.03762", aid, want_full) &&
            aid == "1706.03762" && want_full;
  bool p6 = TinyFishWebService::parse_arxiv_url("https://www.alphaxiv.org/abs/2611.35712", aid, want_full) &&
            aid == "2611.35712" && !want_full;
  all_ok &= check("URL Parsers (Wiki + arXiv + alphaXiv + ar5iv)", p1 && p2 && p3 && p4 && p5 && p6, "6/6 cases");

  std::string tmp_cache = "/tmp/maxwell_web_it_" + std::to_string(getpid());
  TinyFishWebService web(tmp_cache);

  // 1. L0 Anti-Cheat Guard
  auto b1 = web.fetch("https://huggingface.co/datasets/Idavidrein/gpqa");
  auto b2 = web.fetch("https://github.com/laude-institute/harbor-datasets/blob/main/gpqa.json");
  bool l0_ok = (b1.exit_code == 1 && b1.source == "blocked" && b2.exit_code == 1 && b2.source == "blocked");
  all_ok &= check("L0 Anti-Cheat (blocked_domains)", l0_ok, "huggingface=" + b1.source + ", harbor=" + b2.source);

  // 2. Merged L2A (Kiwix) + L2B (arXiv FTS5) + L3C (TinyFish) Search
  auto s_all = web.search("quantum entanglement");
  bool has_kiwix_url = (s_all.text.find("http://127.0.0.1:8099/content/") != std::string::npos);
  bool has_arxiv_url = (s_all.text.find("https://arxiv.org/abs/") != std::string::npos);
  bool search_ok = (s_all.exit_code == 0 && !s_all.text.empty() && has_kiwix_url && has_arxiv_url);
  all_ok &= check("Search Merge (Kiwix + arXiv FTS5 + TinyFish)", search_ok,
                  "source=" + s_all.source + ", " + std::to_string(static_cast<int>(s_all.wall_ms)) + "ms, " +
                  std::to_string(s_all.text.size()) + "B");

  // 3. L2A Local Offline Kiwix Fetch
  bool l2a_ok = false;
  std::string l2a_detail = "no kiwix url in search";
  size_t ku = s_all.text.find("http://127.0.0.1:8099/content/");
  if (ku != std::string::npos) {
    size_t ke = s_all.text.find_first_of(" \r\n", ku);
    std::string kurl = s_all.text.substr(ku, ke - ku);
    auto kf = web.fetch(kurl);
    l2a_ok = (kf.exit_code == 0 && kf.source == "kiwix_local" &&
              kf.text.rfind("# ", 0) == 0 && kf.text.size() <= 6032);
    l2a_detail = "source=" + kf.source + ", " + std::to_string(static_cast<int>(kf.wall_ms)) +
                 "ms, " + std::to_string(kf.text.size()) + "B, url=" + kurl;
  }
  all_ok &= check("L2A Local Kiwix Fetch", l2a_ok, l2a_detail);

  // 4. L2B Local Offline arXiv SQLite FTS5 Fetch
  bool l2b_ok = false;
  std::string l2b_detail = "no arxiv url in search";
  size_t au = s_all.text.find("https://arxiv.org/abs/");
  if (au != std::string::npos) {
    size_t ae = s_all.text.find_first_of(" \r\n", au);
    std::string aurl = s_all.text.substr(au, ae - au);
    auto af = web.fetch(aurl);
    l2b_ok = (af.exit_code == 0 && af.source == "arxiv_local" &&
              af.text.rfind("# ", 0) == 0 && af.text.size() <= 6032);
    l2b_detail = "source=" + af.source + ", " + std::to_string(af.wall_ms) +
                 "ms, " + std::to_string(af.text.size()) + "B, url=" + aurl;
  }
  all_ok &= check("L2B Local arXiv SQLite Fetch", l2b_ok, l2b_detail);

  // 4b. L2C Local Offline OEIS Fetch (Fibonacci A000045)
  auto oe = web.fetch("https://oeis.org/A000045");
  bool l2c_ok = (oe.exit_code == 0 && oe.source == "oeis_local" && oe.text.find("Fibonacci") != std::string::npos);
  all_ok &= check("L2C Local OEIS Fetch (A000045)", l2c_ok,
                  "source=" + oe.source + ", " + std::to_string(static_cast<int>(oe.wall_ms)) +
                  "ms, " + std::to_string(oe.text.size()) + "B");

  // 5. L3A Free Wikipedia MediaWiki API (or local Kiwix once enwiki ZIM finishes)
  auto w1 = web.fetch("https://en.wikipedia.org/wiki/Electron_mass");
  bool l3a_ok = (w1.exit_code == 0 && (w1.source == "wikipedia_api" || w1.source == "kiwix_local") &&
                 w1.text.rfind("# Electron mass\n\n", 0) == 0 && w1.text.size() <= 6032 &&
                 (w1.text.find("0.510") != std::string::npos || w1.text.find("MeV") != std::string::npos));
  all_ok &= check("L3A Wikipedia API Fast-Path", l3a_ok,
                  "source=" + w1.source + ", " + std::to_string(static_cast<int>(w1.wall_ms)) +
                  "ms, " + std::to_string(w1.text.size()) + "B");

  // 6. L3B Free arXiv Atom API Fallback (isolated with nonexistent local DB) + ar5iv HTML5 Full Paper
  TinyFishWebService web_no_local_ax(tmp_cache + "_ax", "/nonexistent_arxiv.db");
  auto ax_api = web_no_local_ax.fetch("https://arxiv.org/abs/1706.03762");
  bool l3b_api_ok = (ax_api.exit_code == 0 && ax_api.source == "arxiv_api" &&
                     ax_api.text.rfind("# ", 0) == 0 && ax_api.text.find("Transformer") != std::string::npos);
  all_ok &= check("L3B Free arXiv Atom API Fallback", l3b_api_ok,
                  "source=" + ax_api.source + ", " + std::to_string(static_cast<int>(ax_api.wall_ms)) +
                  "ms, " + std::to_string(ax_api.text.size()) + "B");

  auto ax_html = web.fetch("https://ar5iv.labs.arxiv.org/html/1706.03762");
  bool l3b_html_ok = (ax_html.exit_code == 0 && ax_html.source == "ar5iv_html" &&
                      ax_html.text.rfind("# ", 0) == 0 && ax_html.text.size() <= 6032);
  all_ok &= check("L3B Free ar5iv HTML5 Full Paper", l3b_html_ok,
                  "source=" + ax_html.source + ", " + std::to_string(static_cast<int>(ax_html.wall_ms)) +
                  "ms, " + std::to_string(ax_html.text.size()) + "B");

  // 7. L3C TinyFish Real-Time Fetch API Fallback (public URL outside Kiwix/Wiki/arXiv)
  auto tf = web.fetch("https://docs.python.org/3/library/math.html");
  bool l3c_ok = (tf.exit_code == 0 && tf.source == "tinyfish_fetch" &&
                 !tf.text.empty() && tf.text.size() <= 6032 &&
                 (tf.text.find("math") != std::string::npos || tf.text.find("Mathematical") != std::string::npos));
  all_ok &= check("L3C TinyFish Live Fetch Fallback", l3c_ok,
                  "source=" + tf.source + ", " + std::to_string(static_cast<int>(tf.wall_ms)) +
                  "ms, " + std::to_string(tf.text.size()) + "B");

  // 8. L1A RAM Cache Hit + L1B Cold-Instance Disk Cache Hit (byte-identical)
  auto c_ram = web.fetch("https://docs.python.org/3/library/math.html");
  bool l1_ram_ok = (c_ram.exit_code == 0 && c_ram.cached && c_ram.source == "cache" && c_ram.text == tf.text);
  all_ok &= check("L1A RAM Cache Hit", l1_ram_ok,
                  "source=" + c_ram.source + ", " + std::to_string(c_ram.wall_ms) + "ms");

  TinyFishWebService web_cold(tmp_cache);  // empty RAM cache, same disk cache_dir
  auto c_disk = web_cold.fetch("https://docs.python.org/3/library/math.html");
  bool l1_disk_ok = (c_disk.exit_code == 0 && c_disk.cached && c_disk.source == "cache" && c_disk.text == tf.text);
  all_ok &= check("L1B Disk Cache Persistence Hit", l1_disk_ok,
                  "source=" + c_disk.source + ", " + std::to_string(c_disk.wall_ms) + "ms");

  std::error_code ec;
  std::filesystem::remove_all(tmp_cache, ec);
  std::filesystem::remove_all(tmp_cache + "_ax", ec);

  os << "=== RESULT: " << (all_ok ? "ALL 10/10 TIERS PASS" : "FAILED") << " ===\n";
  return all_ok;
}

}  // namespace mrl::raas
