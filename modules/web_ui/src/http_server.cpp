#include "overtone/web_ui/http_server.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <locale>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "assets_html.h"
#include "json_parser.h"
#include "overtone/analysis/json_writer.h"
#include "overtone/core/audio_io.h"
#include "overtone/core/dsp.h"
#include "overtone/core/onnx_ep.h"
#include "overtone/core/process.h"
#include "overtone/core/wav.h"
#include "overtone/separation/onnx_demucs_separator.h"
#include "overtone/transcription/basic_pitch_decoder.h"
#include "url_guard.h"

namespace overtone::web_ui {
namespace {

constexpr int kMaxClients = 32;
constexpr int kMaxSseClients = 16;
constexpr std::size_t kMaxHeaderBytes = 16384;
constexpr std::size_t kMaxJsonBodyBytes = 1024u * 1024u;
constexpr int kHeaderTimeoutMs = 5000;
constexpr int kBodyIdleTimeoutMs = 5000;
constexpr int kAudioSendTimeoutMs = 15000;
constexpr std::size_t kIoChunkBytes = 65536;
constexpr std::size_t kLruPcmChunkBytes = 256u * 1024u;
constexpr std::size_t kLruPcmMaxChunks = 64u;  // 16 MB cap across all stems.
constexpr int kYtdlpTimeoutMs = 90000;
constexpr int kSpotifyOembedTimeoutMs = 5500;
constexpr std::size_t kSpotifyOembedMaxBytes = 262144u;
constexpr int kDirectDownloadTimeoutMs = 35000;
constexpr std::uint64_t kMaxStaticAssetBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxDecodedBytes = 256ULL * 1024ULL * 1024ULL;
constexpr char kIndexCspHeader[] =  // NOLINT(whitespace/indent_namespace)
    "Content-Security-Policy: default-src 'self'; "  // NOLINT
    "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "  // NOLINT
    "font-src 'self' data:; "                                      // NOLINT
    "media-src 'self' blob:; worker-src 'self' blob:; "            // NOLINT
    "connect-src 'self' https://lrclib.net; "                      // NOLINT
    "img-src 'self' data: blob: "                                  // NOLINT
    "https://i.scdn.co https://mosaic.scdn.co "                    // NOLINT
    "https://image-cdn-ak.spotifycdn.com "                         // NOLINT
    "https://image-cdn-fa.spotifycdn.com "                         // NOLINT
    "https://lineup-images.scdn.co "                               // NOLINT
    "https://seeded-session-images.scdn.co "                       // NOLINT
    "https://i.ytimg.com https://img.youtube.com "                 // NOLINT
    "https://i1.ytimg.com https://i2.ytimg.com "                   // NOLINT
    "https://i3.ytimg.com https://i4.ytimg.com "                   // NOLINT
    "https://i9.ytimg.com https://yt3.ggpht.com "                  // NOLINT
    "https://lh3.googleusercontent.com "                           // NOLINT
    "https://i1.sndcdn.com https://i2.sndcdn.com https://i3.sndcdn.com "  // NOLINT
    "https://i4.sndcdn.com https://f4.bcbits.com https://i.vimeocdn.com; "  // NOLINT
    "frame-src https://open.spotify.com https://accounts.spotify.com; "  // NOLINT
    "frame-ancestors 'none'\r\n";  // NOLINT

namespace fs = std::filesystem;

std::string ToLowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

std::string TrimAscii(std::string_view s) {
  std::size_t lo = 0;
  std::size_t hi = s.size();
  while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' ||
                     s[lo] == '\n')) {
    ++lo;
  }
  while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' ||
                     s[hi - 1] == '\r' || s[hi - 1] == '\n')) {
    --hi;
  }
  return std::string(s.substr(lo, hi - lo));
}

std::string NormalizePipelineToken(std::string_view s) {
  return ToLowerAscii(TrimAscii(s));
}

std::string SanitizeShortToken(std::string_view raw) {
  std::string out;
  out.reserve(std::min<std::size_t>(raw.size(), 48));
  for (unsigned char c : raw) {
    if (out.size() >= 48) break;
    if (c >= 0x20 && c < 0x7F && c != '"' && c != '\\') {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

bool ParseUint64Strict(std::string_view s, std::uint64_t* out) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (c < '0' || c > '9') return false;
  }
  std::uint64_t v = 0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
  if (res.ec != std::errc() || res.ptr != s.data() + s.size()) return false;
  *out = v;
  return true;
}

std::string RandomHex32() {
  std::random_device rd;
  std::mt19937_64 gen(rd());
  std::uniform_int_distribution<std::uint64_t> dist;
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(32);
  for (int i = 0; i < 2; ++i) {
    const std::uint64_t v = dist(gen);
    for (int b = 60; b >= 0; b -= 4) {
      out.push_back(kHex[(v >> b) & 0xFu]);
    }
  }
  return out;
}

struct ScopedTempFile {
  fs::path path;
  ~ScopedTempFile() {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove(path, ec);
    }
  }
};

struct ScopedTempDir {
  fs::path path;
  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  }
};

struct ExclusiveFile {
#ifdef _WIN32
  HANDLE handle = INVALID_HANDLE_VALUE;
  bool valid() const { return handle != INVALID_HANDLE_VALUE; }
  bool WriteAll(const void* data, std::size_t len) {
    const auto* ptr = static_cast<const unsigned char*>(data);
    std::size_t off = 0;
    while (off < len) {
      const DWORD chunk = static_cast<DWORD>(
          std::min<std::size_t>(len - off, 1u << 20));
      DWORD written = 0;
      if (!WriteFile(handle, ptr + off, chunk, &written, nullptr) ||
          written == 0) {
        return false;
      }
      off += written;
    }
    return true;
  }
  ~ExclusiveFile() {
    if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
  }
#else
  int fd = -1;
  bool valid() const { return fd >= 0; }
  bool WriteAll(const void* data, std::size_t len) {
    const auto* ptr = static_cast<const unsigned char*>(data);
    std::size_t off = 0;
    while (off < len) {
      const ssize_t n = write(fd, ptr + off, len - off);
      if (n <= 0) return false;
      off += static_cast<std::size_t>(n);
    }
    return true;
  }
  ~ExclusiveFile() {
    if (fd >= 0) close(fd);
  }
#endif
};

ExclusiveFile OpenExclusiveTempFile(const fs::path& p) {
  ExclusiveFile f;
#ifdef _WIN32
  f.handle = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
#else
  f.fd = open(p.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
#endif
  return f;
}

bool ParseBoundedInt(double v, std::int64_t min_v, std::int64_t max_v,
                     int* out) {
  if (!std::isfinite(v)) return false;
  if (v < static_cast<double>(min_v) - 1.0 ||
      v > static_cast<double>(max_v) + 1.0) {
    return false;
  }
  const std::int64_t rounded = static_cast<std::int64_t>(std::llround(v));
  if (rounded < min_v || rounded > max_v) return false;
  *out = static_cast<int>(rounded);
  return true;
}

bool ParseStrictDouble(std::string_view s, double* out) {
  if (s.empty()) return false;
  double val = 0.0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), val);
  if (res.ec != std::errc() || res.ptr != s.data() + s.size() ||
      !std::isfinite(val)) {
    return false;
  }
  *out = val;
  return true;
}

bool SendHttpRaw(SocketHandle sock, int status_code,
                 const std::string& status_text,
                 const std::string& content_type, const void* data,
                 std::size_t len, const std::string& extra_headers = {},
                 bool send_body = true,
                 const char* cache_control = "no-store") {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << "HTTP/1.1 " << status_code << ' ' << status_text << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << len << "\r\n"
      << "Cache-Control: " << cache_control << "\r\n"
      << "X-Content-Type-Options: nosniff\r\n"
      << "Connection: close\r\n"
      << extra_headers << "\r\n";
  const std::string head = oss.str();
  if (!SendAll(sock, head.data(), head.size())) return false;
  if (send_body && len > 0) {
    return SendAll(sock, static_cast<const char*>(data), len);
  }
  return true;
}

bool SendHttpString(SocketHandle sock, int status_code,
                    const std::string& status_text,
                    const std::string& content_type, const std::string& body,
                    const std::string& extra_headers = {}) {
  return SendHttpRaw(sock, status_code, status_text, content_type, body.data(),
                     body.size(), extra_headers, true);
}

bool SendJsonError(SocketHandle sock, int status_code,
                   const std::string& status_text, const std::string& message,
                   const std::string& code = {}) {
  std::string body = "{\"ok\":false,\"error\":\"" +
                     overtone::analysis::EscapeJsonString(message) + "\"";
  if (!code.empty()) {
    body += ",\"code\":\"" + overtone::analysis::EscapeJsonString(code) + "\"";
  }
  body += "}";
  return SendHttpString(sock, status_code, status_text,
                        "application/json; charset=utf-8", body);
}

void DrainAndHalfClose(SocketHandle sock,
                       std::uint64_t expected_remaining = 0) {
  if (sock == kInvalidSocket) return;
#ifdef _WIN32
  shutdown(sock, SD_SEND);
#else
  shutdown(sock, SHUT_WR);
#endif
  if (expected_remaining == 0) return;
  constexpr std::size_t kMaxDrainBytes = 2u * 1024u * 1024u;
  constexpr int kMaxDrainMs = 200;
  const std::size_t target = static_cast<std::size_t>(
      std::min<std::uint64_t>(expected_remaining, kMaxDrainBytes));
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(kMaxDrainMs);
  char drain[4096];
  std::size_t drained = 0;
  while (drained < target) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) break;
    const int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count());
    const int wait_ms = std::min(std::max(rem_ms, 1), 50);
    const std::size_t want = std::min(sizeof(drain), target - drained);
    bool timed_out = false;
    const int n = RecvSomeEx(sock, drain, want, wait_ms, &timed_out);
    if (n <= 0) break;
    drained += static_cast<std::size_t>(n);
  }
}

bool IsMissingFfmpegError(const std::string& msg) {
  return msg.find("ffmpeg") != std::string::npos ||
         msg.find("ffprobe") != std::string::npos;
}

int HexVal(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

bool PercentDecodeStaticPath(std::string_view raw, std::string* out) {
  out->clear();
  out->reserve(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) {
    unsigned char ch = static_cast<unsigned char>(raw[i]);
    if (ch == '%') {
      if (i + 2 >= raw.size()) return false;
      const int hi = HexVal(raw[i + 1]);
      const int lo = HexVal(raw[i + 2]);
      if (hi < 0 || lo < 0) return false;
      ch = static_cast<unsigned char>((hi << 4) | lo);
      i += 2;
    }
    if (ch <= 0x1Fu || ch == 0x7Fu || ch == '\\') return false;
    out->push_back(static_cast<char>(ch));
  }
  return true;
}

bool HasUnsafeRelativePath(std::string_view rel) {
  if (rel.empty() || rel.front() == '/' ||
      rel.find(':') != std::string_view::npos) {
    return true;
  }
  std::size_t pos = 0;
  while (pos <= rel.size()) {
    const std::size_t slash = rel.find('/', pos);
    const std::string_view seg = (slash == std::string_view::npos)
                                     ? rel.substr(pos)
                                     : rel.substr(pos, slash - pos);
    if (seg.empty() || seg == "." || seg == "..") return true;
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return false;
}

std::string StaticMimeType(const fs::path& p) {
  const std::string ext = ToLowerAscii(p.extension().string());
  if (ext == ".html") return "text/html; charset=utf-8";
  if (ext == ".css") return "text/css; charset=utf-8";
  if (ext == ".js" || ext == ".mjs") {
    return "application/javascript; charset=utf-8";
  }
  if (ext == ".json" || ext == ".map") return "application/json; charset=utf-8";
  if (ext == ".svg") return "image/svg+xml";
  if (ext == ".png") return "image/png";
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".webp") return "image/webp";
  if (ext == ".webm") return "video/webm";
  if (ext == ".woff2") return "font/woff2";
  if (ext == ".ico") return "image/x-icon";
  return "application/octet-stream";
}

bool TryServeStaticDist(SocketHandle client, const std::string& dist_dir,
                        const std::string& req_path, bool head_only) {
  if (dist_dir.empty() || req_path.empty() || req_path[0] != '/') return false;
  std::string decoded;
  if (!PercentDecodeStaticPath(req_path, &decoded)) return false;
  if (decoded.empty() || decoded[0] != '/') return false;
  const std::string rel = (decoded == "/") ? "index.html" : decoded.substr(1);
  if (HasUnsafeRelativePath(rel)) return false;

  std::error_code ec;
  const fs::path root = fs::weakly_canonical(fs::path(dist_dir), ec);
  if (ec || !fs::is_directory(root, ec)) return false;
  const fs::path candidate = fs::weakly_canonical(root / fs::path(rel), ec);
  if (ec || !fs::is_regular_file(candidate, ec)) return false;

  std::string root_prefix = root.generic_string();
  if (!root_prefix.empty() && root_prefix.back() != '/') {
    root_prefix.push_back('/');
  }
  const std::string cand_s = candidate.generic_string();
  if (cand_s.rfind(root_prefix, 0) != 0) return false;
  const std::string rel_canon = cand_s.substr(root_prefix.size());

  const std::uint64_t file_size = fs::file_size(candidate, ec);
  if (ec || file_size > kMaxStaticAssetBytes) return false;

  const bool is_index = (rel_canon == "index.html");
  const bool is_hashed_asset = (rel_canon.rfind("assets/", 0) == 0);
  const char* cache_control =
      is_hashed_asset ? "public, max-age=31536000, immutable" : "no-cache";
  const std::string extra =
      is_index ? std::string(kIndexCspHeader) : std::string();

  if (head_only) {
    SendHttpRaw(client, 200, "OK", StaticMimeType(candidate), nullptr,
                static_cast<std::size_t>(file_size), extra, false,
                cache_control);
    return true;
  }

  std::string bytes;
  if (file_size > 0) {
    std::ifstream in(candidate, std::ios::binary);
    if (!in) return false;
    bytes.resize(static_cast<std::size_t>(file_size));
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (static_cast<std::size_t>(in.gcount()) != bytes.size()) return false;
  }
  SendHttpRaw(client, 200, "OK", StaticMimeType(candidate), bytes.data(),
              bytes.size(), extra, true, cache_control);
  return true;
}

bool ParseRequestHeaders(const std::string& header_block,
                         HttpRequest* out_req) {
  out_req->headers.clear();
  const auto first_end = header_block.find("\r\n");
  if (first_end == std::string::npos) return false;

  std::istringstream line(header_block.substr(0, first_end));
  std::string version;
  if (!(line >> out_req->method >> out_req->path >> version)) return false;

  const auto qpos = out_req->path.find('?');
  if (qpos != std::string::npos) {
    out_req->query = out_req->path.substr(qpos + 1);
    out_req->path.resize(qpos);
  } else {
    out_req->query.clear();
  }

  std::size_t pos = first_end + 2;
  while (pos < header_block.size()) {
    auto next = header_block.find("\r\n", pos);
    const std::size_t end =
        (next == std::string::npos) ? header_block.size() : next;
    const std::string_view hline(header_block.data() + pos, end - pos);
    if (!hline.empty()) {
      const auto colon = hline.find(':');
      if (colon == std::string_view::npos) return false;
      std::string key = ToLowerAscii(TrimAscii(hline.substr(0, colon)));
      std::string val = TrimAscii(hline.substr(colon + 1));
      if (key == "content-length") {
        auto existing = out_req->headers.find(key);
        if (existing != out_req->headers.end() && existing->second != val) {
          return false;
        }
      }
      out_req->headers[std::move(key)] = std::move(val);
    }
    if (next == std::string::npos) break;
    pos = next + 2;
  }
  return true;
}

bool ReadExactBodyToString(SocketHandle sock, std::uint64_t content_len,
                           std::string* body, int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  body->reserve(static_cast<std::size_t>(content_len));
  char buf[8192];
  while (body->size() < content_len) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    const std::size_t want = static_cast<std::size_t>(
        std::min<std::uint64_t>(sizeof(buf), content_len - body->size()));
    bool timed_out = false;
    const int n = RecvSomeEx(sock, buf, want, timeout_ms, &timed_out);
    if (n <= 0) return false;
    body->append(buf, static_cast<std::size_t>(n));
  }
  return true;
}

struct PcmChunkKey {
  const WebServer* server = nullptr;
  std::uint64_t rev = 0;
  std::string stem;
  std::size_t chunk_idx = 0;

  bool operator==(const PcmChunkKey& o) const {
    return server == o.server && rev == o.rev && chunk_idx == o.chunk_idx &&
           stem == o.stem;
  }
};

struct PcmChunkKeyHash {
  std::size_t operator()(const PcmChunkKey& k) const {
    std::size_t h = std::hash<const WebServer*>{}(k.server);
    h ^= std::hash<std::uint64_t>{}(k.rev) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= std::hash<std::string>{}(k.stem) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= std::hash<std::size_t>{}(k.chunk_idx) + 0x9e3779b9u + (h << 6) +
         (h >> 2);
    return h;
  }
};

class PcmChunkLruCache {
 public:
  using ChunkPtr = std::shared_ptr<const std::vector<std::uint8_t>>;

  ChunkPtr Get(const PcmChunkKey& key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = index_.find(key);
    if (it == index_.end()) return {};
    items_.splice(items_.begin(), items_, it->second);
    return it->second->second;
  }

  ChunkPtr Put(PcmChunkKey key, ChunkPtr data) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = index_.find(key);
    if (it != index_.end()) {
      items_.splice(items_.begin(), items_, it->second);
      return it->second->second;
    }
    items_.emplace_front(std::move(key), std::move(data));
    index_[items_.front().first] = items_.begin();
    while (items_.size() > kLruPcmMaxChunks) {
      index_.erase(items_.back().first);
      items_.pop_back();
    }
    return items_.front().second;
  }

  void EraseServer(const WebServer* server) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = items_.begin(); it != items_.end();) {
      if (it->first.server == server) {
        index_.erase(it->first);
        it = items_.erase(it);
      } else {
        ++it;
      }
    }
  }

 private:
  using List = std::list<std::pair<PcmChunkKey, ChunkPtr>>;
  std::mutex mu_;
  List items_;
  std::unordered_map<PcmChunkKey, List::iterator, PcmChunkKeyHash> index_;
};

PcmChunkLruCache& GlobalPcmChunkCache() {
  static PcmChunkLruCache cache;
  return cache;
}

PcmChunkLruCache::ChunkPtr GetOrEncodePcmChunk(
    const WebServer* server, std::uint64_t rev, const std::string& stem,
    const overtone::core::AudioBuffer& audio, std::size_t chunk_idx,
    std::size_t chunk_start, std::size_t chunk_len) {
  PcmChunkKey key{server, rev, stem, chunk_idx};
  if (auto cached = GlobalPcmChunkCache().Get(key)) return cached;
  // Encode without holding the cache mutex so concurrent stems stay parallel.
  auto encoded = std::make_shared<const std::vector<std::uint8_t>>(
      overtone::core::EncodeWavPcm16Range(audio, chunk_start, chunk_len));
  return GlobalPcmChunkCache().Put(std::move(key), std::move(encoded));
}

bool SendWavRangeViaLru(SocketHandle client, const WebServer* server,
                        std::uint64_t rev, const std::string& stem,
                        const overtone::core::AudioBuffer& audio,
                        std::size_t total, std::size_t start, std::size_t len) {
  std::size_t offset = start;
  std::size_t remaining = len;
  while (remaining > 0) {
    const std::size_t chunk_idx = offset / kLruPcmChunkBytes;
    const std::size_t chunk_start = chunk_idx * kLruPcmChunkBytes;
    const std::size_t chunk_off = offset - chunk_start;
    const std::size_t chunk_len =
        std::min(kLruPcmChunkBytes, total - chunk_start);
    const std::size_t copy_len = std::min(remaining, chunk_len - chunk_off);
    auto chunk = GetOrEncodePcmChunk(server, rev, stem, audio, chunk_idx,
                                     chunk_start, chunk_len);
    if (!SendAll(client,
                 reinterpret_cast<const char*>(chunk->data() + chunk_off),
                 copy_len)) {
      return false;
    }
    offset += copy_len;
    remaining -= copy_len;
  }
  return true;
}

bool IsValidStemName(const std::string& stem) {
  return stem == "mix" || stem == "vocals" || stem == "bass" ||
         stem == "drums" || stem == "other" || stem == "guitar" ||
         stem == "piano";
}

bool IsValidInstrument(const std::string& s) {
  return s == "guitar" || s == "dropd" || s == "bass" || s == "ukulele" ||
         s == "vocals" || s == "piano" || s == "full" || s == "all";
}

bool IsValidSeparator(const std::string& s) {
  return s == "hpss" || s == "unet" || s == "onnx";
}

bool IsValidTranscriber(const std::string& s) {
  return s == "yin" || s == "poly" || s == "cnn" || s == "onnx";
}

bool HasExistingFile(const std::string& path) {
  if (path.empty()) return false;
  std::error_code ec;
  return fs::is_regular_file(fs::path(path), ec) && !ec;
}

std::string SafeJsonString(const JsonValue* obj, const char* key,
                           const std::string& fallback = {}) {
  const JsonValue* v = obj ? obj->Find(key) : nullptr;
  return (v && v->IsString()) ? v->str_val : fallback;
}

std::string SafeNonEmptyJsonString(const JsonValue* obj, const char* key,
                                   const std::string& fallback) {
  const JsonValue* v = obj ? obj->Find(key) : nullptr;
  if (!v || !v->IsString()) return fallback;
  const std::string trimmed = TrimAscii(v->str_val);
  return trimmed.empty() ? fallback : trimmed;
}

std::string SanitizeLyricText(std::string_view raw) {
  std::string out;
  out.reserve(std::min<std::size_t>(raw.size(), 400));
  for (unsigned char c : raw) {
    if (c <= 0x1Fu || c == 0x7Fu) continue;
    out.push_back(static_cast<char>(c));
  }
  return TrimAscii(out);
}

std::string BuildLyricsJsonPayload(
    std::uint64_t rev,
    const std::vector<overtone::analysis::LyricLine>& lines,
    const std::vector<overtone::analysis::VocalPhrase>& vocal_phrases) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(4);
  out << "{\"ok\":true,\"session_rev\":" << rev << ",\"lines\":[";
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) out << ',';
    out << "{\"time_sec\":" << lines[i].time_sec
        << ",\"end_sec\":" << lines[i].end_sec << ",\"text\":\""
        << overtone::analysis::EscapeJsonString(lines[i].text) << "\"}";
  }
  out << "],\"vocal_phrases\":[";
  for (std::size_t i = 0; i < vocal_phrases.size(); ++i) {
    if (i > 0) out << ',';
    out << "{\"start_sec\":" << vocal_phrases[i].start_sec
        << ",\"end_sec\":" << vocal_phrases[i].end_sec << '}';
  }
  out << "]}";
  return out.str();
}

template <typename Fn>
struct ScopeExit {
  Fn fn;
  ~ScopeExit() { fn(); }
};

bool ParseTabNotesArray(const JsonValue& arr, int num_strings, int max_fret,
                        const std::vector<int>& open_midi,
                        std::vector<overtone::core::TabNote>* out,
                        std::string* out_err) {
  if (!arr.IsArray()) {
    *out_err = "tab_notes must be an array";
    return false;
  }
  out->clear();
  out->reserve(arr.arr_val.size());
  for (std::size_t i = 0; i < arr.arr_val.size(); ++i) {
    const JsonValue& item = arr.arr_val[i];
    if (!item.IsObject()) {
      *out_err = "tab_notes element must be an object";
      return false;
    }
    const JsonValue* js = item.Find("string_number");
    const JsonValue* jf = item.Find("fret");
    const JsonValue* jt = item.Find("tick");
    const JsonValue* jd = item.Find("duration_ticks");
    const JsonValue* jv = item.Find("velocity");
    if (!js || !js->IsNumber() || !jf || !jf->IsNumber() || !jt ||
        !jt->IsNumber() || !jd || !jd->IsNumber()) {
      *out_err = "tab_notes element missing numeric fields";
      return false;
    }
    int s_num = 0;
    int fret = 0;
    int tick = 0;
    int dur = 0;
    if (!ParseBoundedInt(js->num_val, 1, num_strings, &s_num)) {
      *out_err = "string_number out of range";
      return false;
    }
    if (!ParseBoundedInt(jf->num_val, 0, max_fret, &fret)) {
      *out_err = "fret out of range";
      return false;
    }
    if (!ParseBoundedInt(jt->num_val, 0, 10000000, &tick) ||
        !ParseBoundedInt(jd->num_val, 1, 1000000, &dur)) {
      *out_err = "tick or duration_ticks out of range";
      return false;
    }
    overtone::core::TabNote tn;
    tn.string_number = s_num;
    tn.fret = fret;
    tn.midi_pitch = open_midi[static_cast<std::size_t>(s_num - 1)] + fret;
    tn.tick = tick;
    tn.duration_ticks = dur;
    tn.velocity = (jv && jv->IsNumber())
                      ? std::clamp(static_cast<float>(jv->num_val), 0.0f, 1.0f)
                      : 0.8f;
    out->push_back(tn);
  }
  return true;
}

std::string SanitizeShortStderr(const std::string& raw) {
  std::string out;
  out.reserve(std::min<std::size_t>(raw.size(), 240));
  for (unsigned char c : raw) {
    if (out.size() >= 240) break;
    if (c == '\r' || c == '\n' || c == '\t') {
      out.push_back(' ');
    } else if (c >= 0x20 && c < 0x7F) {
      out.push_back(static_cast<char>(c));
    }
  }
  return TrimAscii(out);
}

struct ScopedFlagReset {
  std::atomic<bool>& flag;
  ~ScopedFlagReset() { flag.store(false); }
};

bool IsSafeThumbnailUrl(std::string_view url) {
  constexpr std::string_view kPrefix = "https://";
  if (url.size() <= kPrefix.size() || url.size() > 512u) return false;
  if (url.substr(0, kPrefix.size()) != kPrefix) return false;
  for (unsigned char c : url) {
    if (c <= 0x20u || c == 0x7Fu || c == '\\' || c == '"' || c == '\'') {
      return false;
    }
  }
  const std::string_view rest = url.substr(kPrefix.size());
  const std::size_t slash = rest.find('/');
  if (slash == std::string_view::npos || slash == 0 ||
      slash + 1 >= rest.size()) {
    return false;
  }
  const std::string host = ToLowerAscii(rest.substr(0, slash));
  static constexpr const char* kSafeHosts[] = {
      "i.scdn.co",
      "mosaic.scdn.co",
      "image-cdn-ak.spotifycdn.com",
      "image-cdn-fa.spotifycdn.com",
      "lineup-images.scdn.co",
      "seeded-session-images.scdn.co",
      "i.ytimg.com",
      "img.youtube.com",
      "i1.ytimg.com",
      "i2.ytimg.com",
      "i3.ytimg.com",
      "i4.ytimg.com",
      "i9.ytimg.com",
      "yt3.ggpht.com",
      "lh3.googleusercontent.com",
      "i1.sndcdn.com",
      "i2.sndcdn.com",
      "i3.sndcdn.com",
      "i4.sndcdn.com",
      "f4.bcbits.com",
      "i.vimeocdn.com",
  };
  for (const char* allowed : kSafeHosts) {
    if (host == allowed) return true;
  }
  return false;
}

bool IsSafeSourceUrl(std::string_view url) {
  std::string_view rest;
  if (url.rfind("https://", 0) == 0) {
    rest = url.substr(8);
  } else if (url.rfind("http://", 0) == 0) {
    rest = url.substr(7);
  } else {
    return false;
  }
  if (rest.empty() || url.size() > 1024u) return false;
  if (rest.front() == '/' || rest.front() == '?' || rest.front() == '#') {
    return false;
  }
  for (unsigned char c : url) {
    if (c <= 0x20u || c == 0x7Fu || c == '\\' || c == '"' || c == '\'') {
      return false;
    }
  }
  return true;
}

std::string CleanPrintedMetadataField(std::string_view raw) {
  std::string trimmed = TrimAscii(raw);
  if (trimmed.empty() || trimmed == "NA") return {};
  return trimmed;
}

std::vector<std::string> SplitLinesAscii(std::string_view raw) {
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos <= raw.size()) {
    const std::size_t nl = raw.find('\n', pos);
    const std::size_t end = (nl == std::string_view::npos) ? raw.size() : nl;
    std::string_view line = raw.substr(pos, end - pos);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }
    lines.emplace_back(line);
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  return lines;
}

std::string DetectHardwareGpuNameImpl() {
  std::string nvidia_smi;
#ifdef _WIN32
  const fs::path sys_smi("C:/Windows/System32/nvidia-smi.exe");
  std::error_code ec;
  if (fs::is_regular_file(sys_smi, ec) && !ec) {
    nvidia_smi = sys_smi.string();
  } else if (overtone::core::IsExecutableAvailable("nvidia-smi")) {
    nvidia_smi = "nvidia-smi";
  }
#else
  if (overtone::core::IsExecutableAvailable("nvidia-smi")) {
    nvidia_smi = "nvidia-smi";
  }
#endif
  if (nvidia_smi.empty()) return {};

  overtone::core::ProcessOptions popts;
  popts.timeout_ms = 2000;
  popts.max_stdout_bytes = 4096;
  popts.max_stderr_bytes = 1024;
  const auto proc = overtone::core::RunProcess(
      nvidia_smi, {"--query-gpu=name", "--format=csv,noheader"}, popts);
  if (!proc.spawned || proc.timed_out || proc.stdout_limit_exceeded ||
      proc.exit_code != 0 || proc.stdout_bytes.empty()) {
    return {};
  }
  std::string out(proc.stdout_bytes.begin(), proc.stdout_bytes.end());
  const auto nl = out.find_first_of("\r\n");
  if (nl != std::string::npos) out.resize(nl);
  return SanitizeMetadataField(out, 128u);
}

const std::string& DetectHardwareGpuName() {
  static const std::string kCached = DetectHardwareGpuNameImpl();
  return kCached;
}

std::shared_ptr<overtone::analysis::LiveAnalyzer> MakeEmptyAnalyzer(
    overtone::analysis::LiveAnalyzerConfig acfg) {
  overtone::core::AudioBuffer empty_mix;
  empty_mix.sample_rate = 16000;
  empty_mix.channels = 1;
  acfg.track_title = "No track loaded";
  return std::make_shared<overtone::analysis::LiveAnalyzer>(
      std::move(empty_mix), acfg);
}

bool IsEmptyPlaceholder(const overtone::analysis::LiveAnalyzer& analyzer) {
  return analyzer.duration_sec() <= 0.0 &&
         analyzer.title() == "No track loaded";
}

struct OembedMetadata {
  bool ok = false;
  std::string title;
  std::string author_name;
  std::string thumbnail_url;
};

OembedMetadata FetchOembedJson(const std::string& curl_path,
                               const std::string& oembed_url) {
  OembedMetadata result;
  if (!overtone::core::IsExecutableAvailable(curl_path)) return result;

  const std::vector<std::string> args = {
      "-q",
      "--silent",
      "--show-error",
      "--fail",
      "--proto",
      "=https",
      "--max-redirs",
      "0",
      "--connect-timeout",
      "3",
      "--max-time",
      "5",
      "--max-filesize",
      std::to_string(kSpotifyOembedMaxBytes),
      "--",
      oembed_url,
  };
  overtone::core::ProcessOptions popts;
  popts.timeout_ms = kSpotifyOembedTimeoutMs;
  popts.max_stdout_bytes = kSpotifyOembedMaxBytes;
  popts.max_stderr_bytes = 4096;
  const auto proc = overtone::core::RunProcess(curl_path, args, popts);
  if (!proc.spawned || proc.timed_out || proc.stdout_limit_exceeded ||
      proc.exit_code != 0 || proc.stdout_bytes.empty()) {
    return result;
  }

  const std::string body(proc.stdout_bytes.begin(), proc.stdout_bytes.end());
  JsonValue doc;
  std::string err;
  if (!ParseJson(body, &doc, &err) || !doc.IsObject()) return result;

  result.title = SanitizeMetadataField(SafeJsonString(&doc, "title"));
  result.author_name =
      SanitizeMetadataField(SafeJsonString(&doc, "author_name"));
  const std::string thumb = SafeJsonString(&doc, "thumbnail_url");
  if (IsSafeThumbnailUrl(thumb)) {
    result.thumbnail_url = thumb;
  }
  result.ok = !result.title.empty() || !result.author_name.empty() ||
              !result.thumbnail_url.empty();
  return result;
}

OembedMetadata FetchSpotifyOembed(const std::string& curl_path,
                                  const std::string& spotify_url) {
  return FetchOembedJson(
      curl_path,
      "https://open.spotify.com/oembed?url=" + PercentEncode(spotify_url));
}

OembedMetadata FetchYouTubeOembed(const std::string& curl_path,
                                  const std::string& youtube_url) {
  return FetchOembedJson(
      curl_path,
      "https://www.youtube.com/oembed?url=" + PercentEncode(youtube_url) +
          "&format=json");
}

void AppendOembedPreviewFields(std::ostringstream& oss,
                               const OembedMetadata& preview) {
  if (!preview.title.empty()) {
    oss << ",\"title\":\""
        << overtone::analysis::EscapeJsonString(preview.title) << "\"";
  }
  if (!preview.author_name.empty()) {
    oss << ",\"artist\":\""
        << overtone::analysis::EscapeJsonString(preview.author_name) << "\"";
  }
  if (!preview.thumbnail_url.empty()) {
    oss << ",\"thumbnail_url\":\""
        << overtone::analysis::EscapeJsonString(preview.thumbnail_url) << "\"";
  }
}

const char* SuggestedInstallCommand() {
#ifdef _WIN32
  return "start-overtone.bat";
#else
  return "./start-overtone.sh";
#endif
}

std::string MissingYtdlpMessage(bool ffmpeg_missing) {
#ifdef _WIN32
  std::string msg =
      "URL import needs yt-dlp. Re-run start-overtone.bat to set it up "
      "automatically, or run: winget install yt-dlp.yt-dlp Gyan.FFmpeg";
#else
  std::string msg =
      "URL import needs yt-dlp. Re-run ./start-overtone.sh to set it up "
      "automatically, or run: brew install yt-dlp ffmpeg";
#endif
  if (ffmpeg_missing) {
    msg += " (ffmpeg is also missing)";
  }
  msg += ". You can also upload a local file or use Tab Audio capture.";
  return msg;
}

std::string DetectAvailableJsRuntime() {
  for (const char* rt : {"node", "deno", "bun", "qjs"}) {
    if (overtone::core::IsExecutableAvailable(rt)) {
      return rt;
    }
  }
  return {};
}

std::string ResolveYtdlpFfmpegLocation(const std::string& ffmpeg_path) {
  if (!HasExistingFile(ffmpeg_path)) return {};
  const fs::path p(ffmpeg_path);
  const std::string fname = ToLowerAscii(p.filename().string());
  if (fname == "ffmpeg" || fname == "ffmpeg.exe") {
    return ffmpeg_path;
  }
  const fs::path parent = p.parent_path();
  if (!parent.empty()) {
    for (const char* name : {"ffmpeg.exe", "ffmpeg"}) {
      const fs::path candidate = parent / name;
      if (HasExistingFile(candidate.string())) {
        return candidate.string();
      }
    }
  }
  return {};
}

void SendProviderImportError(SocketHandle client, int status_code,
                             const std::string& status_text,
                             const std::string& code,
                             const std::string& provider,
                             const std::string& official_url,
                             const std::string& message,
                             const OembedMetadata& preview,
                             const std::string& suggested_command = {},
                             bool emit_ffmpeg_missing = false,
                             bool ffmpeg_missing = false) {
  const std::string esc_msg = overtone::analysis::EscapeJsonString(message);
  std::ostringstream oss;
  oss << "{\"ok\":false,\"code\":\""
      << overtone::analysis::EscapeJsonString(code) << "\",\"provider\":\""
      << overtone::analysis::EscapeJsonString(provider)
      << "\",\"official_url\":\""
      << overtone::analysis::EscapeJsonString(official_url)
      << "\",\"supports_live_tab_capture\":true,\"error\":\"" << esc_msg
      << "\",\"message\":\"" << esc_msg << "\"";
  if (!suggested_command.empty()) {
    oss << ",\"suggested_command\":\""
        << overtone::analysis::EscapeJsonString(suggested_command) << "\"";
  }
  if (emit_ffmpeg_missing) {
    oss << ",\"ffmpeg_missing\":" << (ffmpeg_missing ? "true" : "false");
  }
  AppendOembedPreviewFields(oss, preview);
  oss << "}";
  SendHttpString(client, status_code, status_text,
                 "application/json; charset=utf-8", oss.str());
}

bool ContainsDurationFilterRejection(std::string_view text) {
  const std::string lower = ToLowerAscii(text);
  return lower.find("does not pass filter") != std::string::npos &&
         lower.find("duration") != std::string::npos;
}

std::string ProviderDisplayName(const std::string& provider) {
  if (provider == "youtube") return "YouTube";
  if (provider == "soundcloud") return "SoundCloud";
  if (provider == "bandcamp") return "Bandcamp";
  if (provider == "vimeo") return "Vimeo";
  if (provider == "spotify") return "Spotify";
  return "URL";
}

std::string DirectTitleFromUrl(std::string_view url) {
  const std::size_t q = url.find('?');
  const std::string_view no_q =
      (q == std::string_view::npos) ? url : url.substr(0, q);
  const std::size_t slash = no_q.rfind('/');
  const std::string_view base =
      (slash == std::string_view::npos) ? no_q : no_q.substr(slash + 1);
  return SanitizeDisplayTitle(UrlDecode(base), "Direct Audio Import");
}

bool HasRecognizedAudioMagic(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::uint8_t header[512]{};
  in.read(reinterpret_cast<char*>(header), sizeof(header));
  const std::streamsize n = in.gcount();
  if (n <= 0) return false;
  return overtone::core::DetectAudioFormatFromBytes(
             header, static_cast<std::size_t>(n)) !=
         overtone::core::AudioFormat::kUnknown;
}

bool ParseVttTimestamp(std::string_view raw, double* out_sec) {
  std::string_view s = raw;
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
    s.remove_suffix(1);
  }
  const std::size_t c1 = s.find(':');
  if (c1 == std::string_view::npos) return false;
  const std::size_t c2 = s.find(':', c1 + 1);
  std::string_view hh_sv;
  std::string_view mm_sv;
  std::string_view ss_sv;
  if (c2 != std::string_view::npos) {
    if (s.find(':', c2 + 1) != std::string_view::npos) return false;
    hh_sv = s.substr(0, c1);
    mm_sv = s.substr(c1 + 1, c2 - c1 - 1);
    ss_sv = s.substr(c2 + 1);
  } else {
    mm_sv = s.substr(0, c1);
    ss_sv = s.substr(c1 + 1);
  }

  std::uint64_t hh = 0;
  std::uint64_t mm = 0;
  if (!hh_sv.empty() && !ParseUint64Strict(hh_sv, &hh)) return false;
  if (!ParseUint64Strict(mm_sv, &mm) || mm >= 60) return false;

  const std::size_t dot = ss_sv.find_first_of(".,");
  std::string_view sec_sv =
      (dot == std::string_view::npos) ? ss_sv : ss_sv.substr(0, dot);
  std::string_view frac_sv =
      (dot == std::string_view::npos) ? std::string_view()
                                      : ss_sv.substr(dot + 1);
  std::uint64_t sec = 0;
  if (!ParseUint64Strict(sec_sv, &sec) || sec >= 60) return false;
  double frac = 0.0;
  if (!frac_sv.empty()) {
    if (frac_sv.size() > 6) frac_sv = frac_sv.substr(0, 6);
    std::uint64_t frac_num = 0;
    if (!ParseUint64Strict(frac_sv, &frac_num)) return false;
    double scale = 1.0;
    for (std::size_t i = 0; i < frac_sv.size(); ++i) scale *= 10.0;
    frac = static_cast<double>(frac_num) / scale;
  }
  *out_sec = static_cast<double>(hh) * 3600.0 +
             static_cast<double>(mm) * 60.0 +
             static_cast<double>(sec) + frac;
  return std::isfinite(*out_sec);
}

void AppendUtf8Codepoint(std::uint32_t cp, std::string* out) {
  if (cp == 0 || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) return;
  if (cp <= 0x7Fu) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

std::string DecodeVttEntities(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    if (input[i] != '&') {
      out.push_back(input[i]);
      continue;
    }
    const std::size_t semi = input.find(';', i + 1);
    if (semi == std::string_view::npos || semi - i > 12) {
      out.push_back('&');
      continue;
    }
    const std::string_view ent = input.substr(i + 1, semi - i - 1);
    if (ent == "amp") {
      out.push_back('&');
    } else if (ent == "lt") {
      out.push_back('<');
    } else if (ent == "gt") {
      out.push_back('>');
    } else if (ent == "quot") {
      out.push_back('"');
    } else if (ent == "apos") {
      out.push_back('\'');
    } else if (ent == "nbsp") {
      out.push_back(' ');
    } else if (ent.size() >= 2 && ent[0] == '#') {
      std::uint32_t cp = 0;
      bool valid = false;
      if (ent.size() >= 3 && (ent[1] == 'x' || ent[1] == 'X')) {
        valid = true;
        for (std::size_t k = 2; k < ent.size(); ++k) {
          const int hv = HexVal(ent[k]);
          if (hv < 0) {
            valid = false;
            break;
          }
          cp = (cp << 4) | static_cast<std::uint32_t>(hv);
        }
      } else {
        std::uint64_t dec = 0;
        if (ParseUint64Strict(ent.substr(1), &dec) && dec <= 0x10FFFFu) {
          cp = static_cast<std::uint32_t>(dec);
          valid = true;
        }
      }
      if (valid) {
        AppendUtf8Codepoint(cp, &out);
      } else {
        out.append(input.substr(i, semi - i + 1));
      }
    } else {
      out.append(input.substr(i, semi - i + 1));
    }
    i = semi;
  }
  return out;
}

std::string CleanVttTextLine(std::string_view raw) {
  std::string stripped;
  stripped.reserve(raw.size());
  bool in_tag = false;
  for (char c : raw) {
    if (c == '<') {
      in_tag = true;
      continue;
    }
    if (c == '>' && in_tag) {
      in_tag = false;
      continue;
    }
    if (!in_tag) {
      stripped.push_back(c);
    }
  }
  const std::string decoded = DecodeVttEntities(stripped);
  std::string out;
  out.reserve(decoded.size());
  bool prev_space = true;
  for (unsigned char c : decoded) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
      continue;
    }
    if (c < 0x20u || c == 0x7Fu) continue;
    out.push_back(static_cast<char>(c));
    prev_space = false;
  }
  if (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

bool LooksLikeAutoGeneratedVtt(const fs::path& path,
                               const std::string& content) {
  const std::string fname = ToLowerAscii(path.filename().string());
  if (fname.find("-orig.") != std::string::npos ||
      fname.find(".auto.") != std::string::npos) {
    return true;
  }
  if (content.find("<c>") != std::string::npos ||
      content.find("<c.") != std::string::npos ||
      content.find("align:start position:0%") != std::string::npos) {
    return true;
  }
  // Inline word timestamps like <00:01.000> or <00:00:01.000>.
  for (std::size_t pos = content.find('<'); pos != std::string::npos;
       pos = content.find('<', pos + 1)) {
    if (pos + 6 < content.size() &&
        std::isdigit(static_cast<unsigned char>(content[pos + 1])) &&
        std::isdigit(static_cast<unsigned char>(content[pos + 2])) &&
        content[pos + 3] == ':') {
      return true;
    }
  }
  return false;
}

std::string ReadSmallFileUtf8(const fs::path& path, std::size_t max_bytes) {
  std::error_code ec;
  const auto sz = fs::file_size(path, ec);
  if (ec || sz == 0 || sz > max_bytes) return {};
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::string out(static_cast<std::size_t>(sz), '\0');
  in.read(out.data(), static_cast<std::streamsize>(out.size()));
  out.resize(static_cast<std::size_t>(in.gcount()));
  return out;
}

std::string BuildCaptionsJsonPayload(
    std::uint64_t rev, const std::string& source,
    const std::vector<overtone::analysis::LyricLine>& lines) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(4);
  out << "{\"ok\":true,\"source\":\""
      << overtone::analysis::EscapeJsonString(source)
      << "\",\"session_rev\":" << rev << ",\"lines\":[";
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) out << ',';
    out << "{\"time_sec\":" << lines[i].time_sec
        << ",\"end_sec\":" << lines[i].end_sec << ",\"text\":\""
        << overtone::analysis::EscapeJsonString(lines[i].text) << "\"}";
  }
  out << "]}";
  return out.str();
}

}  // namespace

std::string HttpRequest::Header(const std::string& lower_key) const {
  const auto it = headers.find(lower_key);
  return (it == headers.end()) ? std::string() : it->second;
}

std::string HttpRequest::QueryParam(const std::string& key) const {
  std::size_t pos = 0;
  while (pos < query.size()) {
    const auto amp = query.find('&', pos);
    const std::size_t end = (amp == std::string::npos) ? query.size() : amp;
    const std::string_view pair(query.data() + pos, end - pos);
    const auto eq = pair.find('=');
    if (eq != std::string_view::npos) {
      if (UrlDecode(pair.substr(0, eq)) == key) {
        return UrlDecode(pair.substr(eq + 1));
      }
    } else if (UrlDecode(pair) == key) {
      return {};
    }
    if (amp == std::string::npos) break;
    pos = amp + 1;
  }
  return {};
}

bool ParseHttpRequest(const std::string& raw, HttpRequest* out_req) {
  if (!out_req) return false;
  const auto body_sep = raw.find("\r\n\r\n");
  const std::string header_block =
      (body_sep == std::string::npos) ? raw : raw.substr(0, body_sep + 2);
  if (!ParseRequestHeaders(header_block, out_req)) return false;
  if (body_sep != std::string::npos) {
    out_req->body = raw.substr(body_sep + 4);
  } else {
    out_req->body.clear();
  }
  return true;
}

ByteRange ParseHttpByteRange(const std::string& range_header,
                             std::uint64_t total_len) {
  ByteRange res;
  if (range_header.empty()) return res;
  if (range_header.size() < 6 ||
      ToLowerAscii(std::string_view(range_header).substr(0, 6)) != "bytes=") {
    return res;
  }
  const std::string spec_str =
      TrimAscii(std::string_view(range_header.data() + 6,
                                 range_header.size() - 6));
  const std::string_view spec(spec_str);
  if (spec.find(',') != std::string_view::npos) return res;
  const auto dash = spec.find('-');
  if (dash == std::string_view::npos) return res;

  const std::string s_part_str = TrimAscii(spec.substr(0, dash));
  const std::string e_part_str = TrimAscii(spec.substr(dash + 1));
  const std::string_view s_part(s_part_str);
  const std::string_view e_part(e_part_str);
  if (s_part.empty() && e_part.empty()) return res;

  res.has_range = true;
  if (total_len == 0) {
    res.satisfiable = false;
    return res;
  }

  if (s_part.empty()) {
    std::uint64_t suffix = 0;
    if (!ParseUint64Strict(e_part, &suffix)) {
      res.has_range = false;
      return res;
    }
    if (suffix == 0) {
      res.satisfiable = false;
      return res;
    }
    const std::uint64_t len = std::min(suffix, total_len);
    res.start = total_len - len;
    res.end = total_len - 1;
    return res;
  }

  std::uint64_t start = 0;
  if (!ParseUint64Strict(s_part, &start)) {
    res.has_range = false;
    return res;
  }
  if (start >= total_len) {
    res.satisfiable = false;
    return res;
  }
  if (e_part.empty()) {
    res.start = start;
    res.end = total_len - 1;
    return res;
  }
  std::uint64_t end = 0;
  if (!ParseUint64Strict(e_part, &end) || end < start) {
    res.has_range = false;
    return res;
  }
  res.start = start;
  res.end = std::min(end, total_len - 1);
  return res;
}

std::string FormatSseEvent(const std::string& data,
                           const std::string& event_name) {
  std::string out;
  if (!event_name.empty()) {
    out += "event: " + event_name + "\n";
  }
  std::size_t pos = 0;
  while (pos <= data.size()) {
    const std::size_t nl = data.find_first_of("\r\n", pos);
    const std::size_t end = (nl == std::string::npos) ? data.size() : nl;
    out += "data: " + data.substr(pos, end - pos) + "\n";
    if (nl == std::string::npos) break;
    if (data[nl] == '\r' && nl + 1 < data.size() && data[nl + 1] == '\n') {
      pos = nl + 2;
    } else {
      pos = nl + 1;
    }
  }
  out += "\n";
  return out;
}

std::vector<overtone::analysis::LyricLine> ParseWebVttCues(
    const std::string& vtt_content) {
  constexpr double kRollingMergeGapSec = 1.5;
  constexpr std::size_t kMaxCues = 2000u;

  std::string_view input(vtt_content);
  if (input.size() >= 3 &&
      static_cast<unsigned char>(input[0]) == 0xEF &&
      static_cast<unsigned char>(input[1]) == 0xBB &&
      static_cast<unsigned char>(input[2]) == 0xBF) {
    input.remove_prefix(3);
  }
  const auto lines = SplitLinesAscii(input);
  std::vector<overtone::analysis::LyricLine> out;
  std::string last_raw_line;

  std::size_t idx = 0;
  while (idx < lines.size() && TrimAscii(lines[idx]).empty()) {
    ++idx;
  }
  if (idx < lines.size() && lines[idx].rfind("WEBVTT", 0) == 0) {
    ++idx;
    while (idx < lines.size() && !TrimAscii(lines[idx]).empty()) {
      ++idx;
    }
  }

  while (idx < lines.size() && out.size() < kMaxCues) {
    while (idx < lines.size() && TrimAscii(lines[idx]).empty()) {
      ++idx;
    }
    if (idx >= lines.size()) break;

    const std::string first_trimmed = TrimAscii(lines[idx]);
    if (first_trimmed.rfind("NOTE", 0) == 0 &&
        (first_trimmed.size() == 4 || first_trimmed[4] == ' ' ||
         first_trimmed[4] == '\t')) {
      ++idx;
      while (idx < lines.size() && !TrimAscii(lines[idx]).empty()) ++idx;
      continue;
    }
    if (first_trimmed == "STYLE" || first_trimmed == "REGION") {
      ++idx;
      while (idx < lines.size() && !TrimAscii(lines[idx]).empty()) ++idx;
      continue;
    }

    std::size_t arrow = lines[idx].find("-->");
    if (arrow == std::string::npos) {
      // Optional cue identifier line before timestamp line.
      ++idx;
      if (idx >= lines.size()) break;
      arrow = lines[idx].find("-->");
      if (arrow == std::string::npos) {
        while (idx < lines.size() && !TrimAscii(lines[idx]).empty()) ++idx;
        continue;
      }
    }

    const std::string_view ts_line(lines[idx]);
    const std::string_view start_sv = ts_line.substr(0, arrow);
    std::string_view after_arrow = ts_line.substr(arrow + 3);
    while (!after_arrow.empty() &&
           (after_arrow.front() == ' ' || after_arrow.front() == '\t')) {
      after_arrow.remove_prefix(1);
    }
    const std::size_t settings_pos = after_arrow.find_first_of(" \t");
    const std::string_view end_sv =
        (settings_pos == std::string_view::npos)
            ? after_arrow
            : after_arrow.substr(0, settings_pos);

    double start_sec = 0.0;
    double end_sec = 0.0;
    const bool valid_ts = ParseVttTimestamp(start_sv, &start_sec) &&
                          ParseVttTimestamp(end_sv, &end_sec) &&
                          end_sec > start_sec;
    ++idx;

    std::vector<std::string> cue_lines;
    while (idx < lines.size() && !TrimAscii(lines[idx]).empty()) {
      std::string cleaned = CleanVttTextLine(lines[idx]);
      if (!cleaned.empty()) {
        cue_lines.push_back(std::move(cleaned));
      }
      ++idx;
    }
    if (!valid_ts || cue_lines.empty()) continue;

    // Deduplicate rolling YouTube auto-caption lines that repeat the previous
    // cue's last visible line within a short time gap.
    const bool close_to_prev =
        !out.empty() && (start_sec - out.back().end_sec <= kRollingMergeGapSec);
    std::vector<std::string> fresh_lines;
    fresh_lines.reserve(cue_lines.size());
    for (const auto& ln : cue_lines) {
      if (close_to_prev &&
          (ln == last_raw_line || ln == out.back().text)) {
        continue;
      }
      if (!fresh_lines.empty() && fresh_lines.back() == ln) {
        continue;
      }
      fresh_lines.push_back(ln);
    }
    if (fresh_lines.empty()) {
      if (close_to_prev) {
        out.back().end_sec = std::max(out.back().end_sec, end_sec);
      }
      continue;
    }

    last_raw_line = cue_lines.back();
    std::string combined;
    for (std::size_t i = 0; i < fresh_lines.size(); ++i) {
      if (i > 0) combined.push_back(' ');
      combined += fresh_lines[i];
    }
    if (combined.size() > 400u) combined.resize(400u);

    if (close_to_prev) {
      if (combined == out.back().text) {
        out.back().end_sec = std::max(out.back().end_sec, end_sec);
        continue;
      }
      const std::string& prev_text = out.back().text;
      if (combined.size() > prev_text.size() + 1 &&
          combined.compare(0, prev_text.size(), prev_text) == 0 &&
          combined[prev_text.size()] == ' ') {
        out.back().text = std::move(combined);
        out.back().end_sec = std::max(out.back().end_sec, end_sec);
        continue;
      }
    }

    out.push_back(overtone::analysis::LyricLine{start_sec, end_sec,
                                                std::move(combined)});
  }
  return out;
}

WebServer::WebServer(const overtone::analysis::LiveAnalyzer& analyzer,
                     WebServerConfig config)
    : WebServer(std::shared_ptr<overtone::analysis::LiveAnalyzer>(
                    std::shared_ptr<void>{},  // NOLINT
                    const_cast<overtone::analysis::LiveAnalyzer*>(&analyzer)),
                std::move(config)) {}  // NOLINT

WebServer::WebServer(std::shared_ptr<overtone::analysis::LiveAnalyzer> analyzer,
                     WebServerConfig config)
    : config_(std::move(config)), active_analyzer_(std::move(analyzer)) {
  config_.stream_fps = std::clamp(config_.stream_fps, 2, 30);
  playing_ = config_.autoplay;
  if (active_analyzer_) {
    TrackEntry entry;
    entry.id = "track-1";
    entry.analyzer = active_analyzer_;
    active_track_id_ = entry.id;
    tracks_.push_back(std::move(entry));
    latest_snapshot_json_ = overtone::analysis::SnapshotToJson(
        active_analyzer_->AnalyzeFrame(0.0, 0));
  }
}

WebServer::~WebServer() {
  Stop();
  GlobalPcmChunkCache().EraseServer(this);
}

bool WebServer::Start(std::string* out_error) {
  if (running_.load()) return true;
  if (!active_analyzer_) {
    if (out_error) *out_error = "No analyzer session provided";
    return false;
  }
  if (!runtime_.ok()) {
    if (out_error) *out_error = "Socket runtime initialization failed";
    return false;
  }

  listen_sock_ =
      ListenLoopbackTcp(config_.host, config_.port, &bound_port_, out_error);
  if (listen_sock_ == kInvalidSocket) return false;

  running_.store(true);
  gpu_probe_thread_ = std::thread([this]() {
    const std::string name = DetectHardwareGpuName();
    std::lock_guard<std::mutex> lock(gpu_mutex_);
    gpu_device_name_ = name;
  });
  playback_thread_ = std::thread(&WebServer::PlaybackLoop, this);
  accept_thread_ = std::thread(&WebServer::AcceptLoop, this);
  return true;
}

void WebServer::ReapFinishedClientsLocked() {
  std::size_t w = 0;
  for (std::size_t i = 0; i < clients_.size(); ++i) {
    if (clients_[i]->done.load()) {
      if (clients_[i]->thread.joinable()) clients_[i]->thread.join();
    } else {
      clients_[w++] = std::move(clients_[i]);
    }
  }
  clients_.resize(w);
}

void WebServer::Stop() {
  if (!running_.exchange(false)) return;
  // Let the bounded accept poll finish before closing its socket. Windows
  // can report an invalid handle if closesocket races with select.
  if (accept_thread_.joinable()) accept_thread_.join();
  if (listen_sock_ != kInvalidSocket) {
    CloseSocket(listen_sock_);
    listen_sock_ = kInvalidSocket;
  }
  if (playback_thread_.joinable()) playback_thread_.join();
  if (gpu_probe_thread_.joinable()) gpu_probe_thread_.join();

  std::vector<std::unique_ptr<ClientEntry>> pending;
  {
    std::lock_guard<std::mutex> lock(clients_mutex_);
    for (auto& entry : clients_) {
      if (entry->sock != kInvalidSocket) {
#ifdef _WIN32
        shutdown(entry->sock, SD_BOTH);
#else
        shutdown(entry->sock, SHUT_RDWR);
#endif
      }
    }
    pending.swap(clients_);
  }
  for (auto& entry : pending) {
    if (entry->thread.joinable()) entry->thread.join();
  }
}

std::string WebServer::url() const {
  const std::string host = config_.host.empty() ? "127.0.0.1" : config_.host;
  return "http://" + host + ":" + std::to_string(bound_port_) + "/";
}

void WebServer::ApplyPipelineDefaults(std::string* separator,
                                      std::string* transcriber) {
  if (!separator->empty() && !transcriber->empty()) return;
  // Inherit user choices and startup recovery together. Merely finding
  // model files on disk does not prove that either model can load.
  const auto active = GetActiveAnalyzer();
  if (separator->empty()) {
    *separator = active ? active->config().separator_backend : "hpss";
  }
  if (transcriber->empty()) {
    *transcriber = active ? active->config().transcriber_backend : "poly";
  }
}

std::string WebServer::ResolveModelPath(const std::string& backend,
                                        bool is_separator) const {
  if (backend == "unet") return config_.default_unet_model;
  if (backend == "cnn") return config_.default_cnn_model;
  if (backend == "onnx") {
    return is_separator ? config_.default_onnx_sep_model
                        : config_.default_onnx_transcribe_model;
  }
  return {};
}

bool WebServer::ValidatePipelineSelection(const std::string& instrument,
                                          const std::string& sep,
                                          const std::string& tr,
                                          std::string* out_err) const {
  if (!IsValidInstrument(instrument)) {
    *out_err = "Invalid instrument '" + SanitizeShortToken(instrument) +
               "' (expected guitar, dropd, bass, ukulele, vocals, piano, or "
               "full)";
    return false;
  }
  if (!IsValidSeparator(sep)) {
    *out_err = "Invalid separator '" + SanitizeShortToken(sep) +
               "' (expected hpss, unet, or onnx)";
    return false;
  }
  if (!IsValidTranscriber(tr)) {
    *out_err = "Invalid transcriber '" + SanitizeShortToken(tr) +
               "' (expected yin, poly, cnn, or onnx)";
    return false;
  }
  if (sep == "onnx") {
    if (!overtone::separation::OnnxDemucsSeparator::IsAvailable()) {
      *out_err =
          "ONNX separator is disabled in this build; rebuild with "
          "-DOVERTONE_USE_ONNXRUNTIME=ON.";
      return false;
    }
    if (!HasExistingFile(config_.default_onnx_sep_model)) {
      *out_err =
          "ONNX separator model not found; place "
          "htdemucs_6s_conv.onnx or htdemucs_6s_fp16weights.onnx in "
          "models/onnx/ or pass --sep-model.";
      return false;
    }
  }
  if (tr == "onnx") {
    if (!overtone::transcription::OnnxBasicPitchTranscriber::IsAvailable()) {
      *out_err =
          "ONNX transcriber is disabled in this build; rebuild with "
          "-DOVERTONE_USE_ONNXRUNTIME=ON.";
      return false;
    }
    if (!HasExistingFile(config_.default_onnx_transcribe_model)) {
      *out_err =
          "ONNX transcriber model not found; place basic_pitch_nmp.onnx in "
          "models/onnx/ or pass --transcribe-model.";
      return false;
    }
  }
  return true;
}

std::shared_ptr<overtone::analysis::LiveAnalyzer> WebServer::GetActiveAnalyzer(
    std::uint64_t* out_rev, std::string* out_id, TrackMeta* out_meta) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (out_rev) *out_rev = session_rev_;
  if (out_id) *out_id = active_track_id_;
  if (out_meta) *out_meta = active_meta_;
  return active_analyzer_;
}

void WebServer::BeginProgress(const std::string& kind,
                              const std::string& stage) {
  std::lock_guard<std::mutex> lock(progress_mutex_);
  progress_.active = true;
  progress_.percent = 0;
  progress_.kind = kind;
  progress_.stage = stage;
  progress_.started_at = std::chrono::steady_clock::now();
  ++progress_.seq;
}

void WebServer::UpdateProgress(int percent, const std::string& stage) {
  std::lock_guard<std::mutex> lock(progress_mutex_);
  progress_.percent = std::clamp(percent, 0, 100);
  progress_.stage = stage;
  ++progress_.seq;
}

void WebServer::EndProgress() {
  std::lock_guard<std::mutex> lock(progress_mutex_);
  progress_.active = false;
  progress_.percent = 100;
  progress_.stage = "Idle";
  ++progress_.seq;
}

std::string WebServer::BuildProgressJson() {
  bool active = false;
  int percent = 0;
  std::string stage;
  std::string kind;
  double elapsed_sec = 0.0;
  std::uint64_t seq = 0;
  {
    std::lock_guard<std::mutex> lock(progress_mutex_);
    active = progress_.active;
    percent = progress_.percent;
    stage = progress_.stage;
    kind = progress_.kind;
    seq = progress_.seq;
    if (active) {
      elapsed_sec = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - progress_.started_at)
                        .count();
      if (!std::isfinite(elapsed_sec) || elapsed_sec < 0.0) elapsed_sec = 0.0;
    }
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(2);
  out << "{\"ok\":true,\"active\":" << (active ? "true" : "false")
      << ",\"percent\":" << percent << ",\"stage\":\""
      << overtone::analysis::EscapeJsonString(stage) << "\",\"kind\":\""
      << overtone::analysis::EscapeJsonString(kind)
      << "\",\"elapsed_sec\":" << elapsed_sec << ",\"seq\":" << seq << '}';
  return out.str();
}

void WebServer::HandleSpotifyReference(SocketHandle client,
                                       const HttpRequest& req) {
  std::string error;
  if (!CheckCsrfAndHost(req, &error)) {
    SendJsonError(client, 403, "Forbidden", error);
    return;
  }
  JsonValue doc;
  if (!ParseJson(req.body, &doc, &error) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request", "Invalid Spotify reference");
    return;
  }
  const auto* link = doc.Find("url");
  const auto* rev = doc.Find("session_rev");
  if (!link || !link->IsString() || !rev || !rev->IsNumber()) {
    SendJsonError(client, 400, "Bad Request", "Missing URL or track revision");
    return;
  }
  std::string url;
  if (!link->str_val.empty()) {
    const auto info = ClassifySongInput(link->str_val);
    if (info.kind != UrlKind::kSpotifyResource) {
      SendJsonError(client, 400, "Bad Request", "Expected a Spotify link");
      return;
    }
    url = info.canonical_url;
  }

  OembedMetadata oembed;
  if (!url.empty() && config_.enable_spotify_oembed) {
    oembed = FetchSpotifyOembed(config_.curl_path, url);
  }

  bool linked = false;
  std::string artist;
  std::string thumbnail_url;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (rev->num_val == static_cast<double>(session_rev_)) {
      for (auto& entry : tracks_) {
        if (entry.id == active_track_id_) {
          entry.meta.spotify_url = url;
          active_meta_.spotify_url = url;
          if (!oembed.author_name.empty()) {
            entry.meta.artist = oembed.author_name;
            active_meta_.artist = oembed.author_name;
          }
          if (!oembed.thumbnail_url.empty()) {
            entry.meta.thumbnail_url = oembed.thumbnail_url;
            active_meta_.thumbnail_url = oembed.thumbnail_url;
          }
          artist = active_meta_.artist;
          thumbnail_url = active_meta_.thumbnail_url;
          linked = true;
          break;
        }
      }
    }
  }
  if (!linked) {
    SendJsonError(client, 409, "Conflict", "Select the track again.");
    return;
  }
  std::ostringstream oss;
  oss << "{\"ok\":true,\"spotify_url\":\""
      << overtone::analysis::EscapeJsonString(url) << "\"";
  if (!oembed.title.empty()) {
    oss << ",\"suggested_title\":\""
        << overtone::analysis::EscapeJsonString(oembed.title) << "\"";
  }
  if (!artist.empty()) {
    oss << ",\"artist\":\"" << overtone::analysis::EscapeJsonString(artist)
        << "\"";
  }
  if (!thumbnail_url.empty()) {
    oss << ",\"thumbnail_url\":\""
        << overtone::analysis::EscapeJsonString(thumbnail_url) << "\"";
  }
  oss << "}";
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8",
                 oss.str());
}

void WebServer::HandleTrackCaptions(SocketHandle client,
                                    const HttpRequest& req) {
  std::string error;
  if (!CheckCsrfAndHost(req, &error)) {
    SendJsonError(client, 403, "Forbidden", error);
    return;
  }
  JsonValue doc;
  if (!ParseJson(req.body, &doc, &error) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request", "Invalid caption request");
    return;
  }
  const auto* expected = doc.Find("session_rev");
  const std::string language = SafeJsonString(&doc, "language");
  const std::string stem = SafeJsonString(&doc, "stem");
  if (!expected || !expected->IsNumber() || language.size() != 2 ||
      language.find_first_not_of("abcdefghijklmnopqrstuvwxyz") !=
          std::string::npos ||
      (stem != "mix" && stem != "vocals")) {
    SendJsonError(client, 400, "Bad Request", "Invalid caption parameters");
    return;
  }
  if (!HasExistingFile(config_.caption_script) ||
      !overtone::core::IsExecutableAvailable(config_.caption_python)) {
    SendJsonError(
        client, 503, "Unavailable",
        "Local Whisper is not set up. Re-run start-overtone --with-captions.");
    return;
  }
  if (captions_busy_.exchange(true)) {
    SendJsonError(client, 409, "Conflict", "Already transcribing a track.");
    return;
  }
  ScopedFlagReset reset{captions_busy_};
  std::uint64_t rev = 0;
  auto analyzer = GetActiveAnalyzer(&rev);
  if (expected->num_val != static_cast<double>(rev)) {
    SendJsonError(client, 409, "Conflict", "The track changed.");
    return;
  }
  if (!analyzer || analyzer->mix().empty() ||
      analyzer->duration_sec() > config_.max_audio_duration_sec) {
    SendJsonError(client, 422, "Unprocessable Entity",
                  "Choose a nonempty recording of up to ten minutes.");
    return;
  }
  // Pin the selected track, then release all server locks before inference.
  const auto& audio =
      stem == "mix" ? analyzer->mix() : analyzer->stems().vocals;
  if (audio.empty()) {
    SendJsonError(client, 422, "Unprocessable Entity", "Try the full mix.");
    return;
  }
  // Downmix and resample to 16 kHz mono to cut IPC payload ~6x for Whisper.
  overtone::core::AudioBuffer prepared =
      audio.channels > 1 ? audio.ToMono() : audio;
  if (prepared.sample_rate != 16000) {
    prepared = overtone::core::ResampleAudio(prepared, 16000);
  }
  const auto wav = overtone::core::EncodeWavPcm16(prepared);
  overtone::core::ProcessOptions opts;
  opts.stdin_data = wav.data();
  opts.stdin_size = wav.size();
  opts.timeout_ms = 300000;
  opts.max_stdout_bytes = kMaxJsonBodyBytes;
  opts.max_stderr_bytes = 8192;
  const auto result = overtone::core::RunProcess(
      config_.caption_python,
      {"-I", config_.caption_script, config_.caption_model, language}, opts);
  const std::string stderr_summary = SanitizeShortStderr(result.stderr_text);
  if (result.timed_out) {
    std::cerr << "[overtone] captions timed out"
              << (stderr_summary.empty() ? "" : (": " + stderr_summary))
              << "\n";
    SendJsonError(client, 504, "Timeout", "Try a shorter recording.");
    return;
  }
  const auto& bytes = result.stdout_bytes;
  const std::string json(bytes.begin(), bytes.end());
  JsonValue draft;
  if (!result.spawned || result.exit_code != 0 ||
      result.stdout_limit_exceeded || !ParseJson(json, &draft, &error) ||
      !draft.IsArray()) {
    std::cerr << "[overtone] captions failed (spawned="
              << (result.spawned ? "true" : "false")
              << ", exit=" << result.exit_code << ")"
              << (stderr_summary.empty() ? "" : (": " + stderr_summary))
              << "\n";
    SendJsonError(client, 422, "Unprocessable Entity",
                  result.exit_code == 2
                      ? "Use English or install a multilingual Whisper model."
                      : "Check local Whisper or re-run "
                        "start-overtone --with-captions.");
    return;
  }
  if (draft.arr_val.empty()) {
    std::cerr << "[overtone] captions emitted 0 lines"
              << (stderr_summary.empty() ? "" : (": " + stderr_summary))
              << "\n";
  }
  // Return a draft only. The normal lyrics route owns validation and saving.
  SendHttpString(
      client, 200, "OK", "application/json",
      "{\"session_rev\":" + std::to_string(rev) + ",\"lines\":" + json + "}");
}

void WebServer::HandleYouTubeCaptions(SocketHandle client,
                                      const HttpRequest& req) {
  std::string error;
  if (!CheckCsrfAndHost(req, &error)) {
    SendJsonError(client, 403, "Forbidden", error);
    return;
  }
  JsonValue doc;
  if (!req.body.empty()) {
    if (!ParseJson(req.body, &doc, &error) || !doc.IsObject()) {
      SendJsonError(client, 400, "Bad Request", "Invalid caption request");
      return;
    }
  }
  std::string language = doc.IsObject()
                             ? SafeJsonString(&doc, "language", "en")
                             : std::string("en");
  if (language.empty()) language = "en";
  if (language.size() != 2 ||
      language.find_first_not_of("abcdefghijklmnopqrstuvwxyz") !=
          std::string::npos) {
    SendJsonError(client, 400, "Bad Request", "Invalid language code");
    return;
  }
  if (!config_.allow_ytdlp) {
    SendJsonError(client, 403, "Forbidden",
                  "YouTube subtitles require yt-dlp (--no-ytdlp is active).",
                  "ytdlp_disabled");
    return;
  }
  if (!IsYtdlpAvailable()) {
    SendJsonError(client, 503, "Service Unavailable",
                  MissingYtdlpMessage(false), "ytdlp_missing");
    return;
  }
  if (captions_busy_.exchange(true)) {
    SendJsonError(client, 409, "Conflict", "Already fetching captions.");
    return;
  }
  ScopedFlagReset reset{captions_busy_};

  std::uint64_t rev = 0;
  TrackMeta meta;
  GetActiveAnalyzer(&rev, nullptr, &meta);
  if (doc.IsObject()) {
    const auto* expected = doc.Find("session_rev");
    if (expected && (!expected->IsNumber() ||
                     expected->num_val != static_cast<double>(rev))) {
      SendJsonError(client, 409, "Conflict", "The track changed.");
      return;
    }
  }

  std::string raw_url =
      doc.IsObject() ? SafeJsonString(&doc, "url") : std::string();
  if (raw_url.empty()) raw_url = meta.source_url;
  const ClassifiedInput info = ClassifySongInput(raw_url);
  if (info.kind != UrlKind::kYouTubeVideo) {
    SendJsonError(client, 400, "Bad Request",
                  "Active track has no YouTube URL. Supply a valid YouTube "
                  "video URL.",
                  "youtube_url_required");
    return;
  }

  ScopedTempDir tmp_dir;
  tmp_dir.path =
      fs::temp_directory_path() / ("overtone_ytsubs_" + RandomHex32());
  std::error_code ec;
  fs::create_directories(tmp_dir.path, ec);
  if (ec) {
    SendJsonError(client, 500, "Internal Server Error",
                  "Failed to create temporary subtitle directory");
    return;
  }

  const std::string sub_langs =
      (language == "en") ? "en.*" : (language + ".*,en.*");
  const std::string out_tmpl = (tmp_dir.path / "subs.%(ext)s").string();
  std::vector<std::string> args = {
      "--ignore-config",
      "--skip-download",
      "--write-subs",
      "--write-auto-subs",
      "--sub-langs",
      sub_langs,
      "--sub-format",
      "vtt",
      "--no-playlist",
      "--no-exec",
      "--no-cache-dir",
      "--encoding",
      "utf-8",
      "--socket-timeout",
      "15",
      "--retries",
      "1",
      "-o",
      out_tmpl,
  };
  if (ProbeYtdlpJsRuntimes()) {
    const std::string js_rt = DetectAvailableJsRuntime();
    if (!js_rt.empty()) {
      args.insert(args.begin(), {"--js-runtimes", js_rt});
    }
  }
  args.push_back("--");
  args.push_back(info.canonical_url);
  const auto full_args = PrependYtdlpArgs(args);

  overtone::core::ProcessOptions popts;
  popts.timeout_ms = 45000;
  popts.max_stdout_bytes = 65536;
  popts.max_stderr_bytes = 8192;
  const auto proc =
      overtone::core::RunProcess(config_.ytdlp_path, full_args, popts);
  const std::string stderr_summary = SanitizeShortStderr(proc.stderr_text);
  if (!proc.spawned) {
    SendJsonError(client, 503, "Service Unavailable",
                  MissingYtdlpMessage(false), "ytdlp_missing");
    return;
  }
  if (proc.timed_out) {
    std::cerr << "[overtone] youtube captions timed out"
              << (stderr_summary.empty() ? "" : (": " + stderr_summary))
              << "\n";
    SendJsonError(client, 504, "Gateway Timeout",
                  "Timed out fetching YouTube subtitles.");
    return;
  }

  // Pick the best downloaded .vtt: prefer manual over auto-generated, exact
  // requested language over variants, and higher cue count.
  bool found_any = false;
  bool best_is_manual = false;
  bool best_is_exact_lang = false;
  std::vector<overtone::analysis::LyricLine> best_cues;
  const std::string exact_suffix = "." + language + ".vtt";
  std::error_code iter_ec;
  for (const auto& entry : fs::directory_iterator(tmp_dir.path, iter_ec)) {
    std::error_code f_ec;
    if (!entry.is_regular_file(f_ec) || f_ec) continue;
    const std::string ext = ToLowerAscii(entry.path().extension().string());
    if (ext != ".vtt") continue;
    const std::string content =
        ReadSmallFileUtf8(entry.path(), 4u * 1024u * 1024u);
    if (content.empty()) continue;
    auto cues = ParseWebVttCues(content);
    if (cues.empty()) continue;

    const bool is_manual = !LooksLikeAutoGeneratedVtt(entry.path(), content);
    const std::string fname = ToLowerAscii(entry.path().filename().string());
    const bool is_exact_lang =
        fname.size() >= exact_suffix.size() &&
        fname.compare(fname.size() - exact_suffix.size(), exact_suffix.size(),
                      exact_suffix) == 0;
    const bool better =
        !found_any || (is_manual != best_is_manual ? is_manual : false) ||
        (is_manual == best_is_manual &&
         is_exact_lang != best_is_exact_lang && is_exact_lang) ||
        (is_manual == best_is_manual && is_exact_lang == best_is_exact_lang &&
         cues.size() > best_cues.size());
    if (better) {
      found_any = true;
      best_is_manual = is_manual;
      best_is_exact_lang = is_exact_lang;
      best_cues = std::move(cues);
    }
  }
  if (!found_any) {
    if (proc.exit_code != 0) {
      std::cerr << "[overtone] youtube captions failed (exit="
                << proc.exit_code << ")"
                << (stderr_summary.empty() ? "" : (": " + stderr_summary))
                << "\n";
      SendJsonError(client, 502, "Bad Gateway",
                    stderr_summary.empty()
                        ? "yt-dlp failed to fetch subtitles."
                        : ("yt-dlp error: " + stderr_summary));
      return;
    }
    SendJsonError(client, 404, "Not Found",
                  "No YouTube subtitles found for this video.",
                  "no_subtitles");
    return;
  }

  const std::string payload =
      BuildCaptionsJsonPayload(rev, "youtube_subs", best_cues);
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8", payload);
}

void WebServer::HandleWaveform(SocketHandle client) {
  std::uint64_t rev = 0;
  const auto analyzer = GetActiveAnalyzer(&rev);
  if (!analyzer) {
    SendJsonError(client, 404, "Not Found", "No active track.");
    return;
  }
  const auto& mix = analyzer->mix();
  const std::size_t frames = mix.num_frames();
  const std::size_t count = std::min<std::size_t>(frames, 1200);
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "{\"session_rev\":" << rev << ",\"peaks\":[";
  for (std::size_t i = 0; i < count; ++i) {
    const auto first = i * frames / count * mix.channels;
    const auto last = (i + 1) * frames / count * mix.channels;
    float peak = 0;
    for (auto j = first; j < last; ++j) {
      peak = std::max(peak, std::abs(mix.samples[j]));
    }
    if (i) out << ',';
    out << std::fixed << std::setprecision(4) << peak;
  }
  out << "]}";
  SendHttpString(client, 200, "OK", "application/json", out.str());
}

void WebServer::HandleLyricsGet(SocketHandle client) {
  std::uint64_t rev = 0;
  std::vector<overtone::analysis::LyricLine> lines_copy;
  std::shared_ptr<overtone::analysis::LiveAnalyzer> analyzer;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    rev = session_rev_;
    lines_copy = lyrics_;
    analyzer = active_analyzer_;
  }
  std::vector<overtone::analysis::VocalPhrase> phrases;
  if (analyzer) {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    phrases = analyzer->vocal_phrases();
  }
  const std::string json = BuildLyricsJsonPayload(rev, lines_copy, phrases);
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
}

void WebServer::HandleLyricsPost(SocketHandle client, const HttpRequest& req) {
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    return;
  }
  JsonValue doc;
  std::string jerr;
  if (!ParseJson(req.body, &doc, &jerr) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request",
                  jerr.empty() ? "Invalid JSON body" : jerr);
    return;
  }
  const JsonValue* arr = doc.Find("lines");
  if (!arr || !arr->IsArray()) {
    SendJsonError(client, 400, "Bad Request", "Missing lines array");
    return;
  }

  constexpr std::size_t kMaxLyricLines = 2000u;
  constexpr std::size_t kMaxLyricChars = 400u;
  constexpr double kMaxLyricTimeSec = 86400.0;

  std::vector<overtone::analysis::LyricLine> clean;
  clean.reserve(std::min<std::size_t>(arr->arr_val.size(), kMaxLyricLines));
  for (const auto& item : arr->arr_val) {
    if (clean.size() >= kMaxLyricLines) break;
    if (!item.IsObject()) continue;
    const JsonValue* jt = item.Find("time_sec");
    const JsonValue* jtext = item.Find("text");
    if (!jt || !jt->IsNumber() || !std::isfinite(jt->num_val) || !jtext ||
        !jtext->IsString()) {
      continue;
    }
    const std::string text = SanitizeLyricText(jtext->str_val);
    if (text.empty() || text.size() > kMaxLyricChars) continue;
    const double start_sec = std::clamp(jt->num_val, 0.0, kMaxLyricTimeSec);
    double end_sec = start_sec;
    const JsonValue* jend = item.Find("end_sec");
    if (jend && jend->IsNumber() && std::isfinite(jend->num_val)) {
      end_sec = std::clamp(jend->num_val, start_sec, kMaxLyricTimeSec);
    }
    clean.push_back(overtone::analysis::LyricLine{start_sec, end_sec, text});
  }
  std::stable_sort(clean.begin(), clean.end(),
                   [](const overtone::analysis::LyricLine& a,
                      const overtone::analysis::LyricLine& b) {
                     return a.time_sec < b.time_sec;
                   });

  std::uint64_t rev = 0;
  std::shared_ptr<overtone::analysis::LiveAnalyzer> analyzer;
  {
    std::unique_lock<std::mutex> lock(state_mutex_);
    const auto* expected = doc.Find("session_rev");
    if (expected && (!expected->IsNumber() ||
                     expected->num_val != static_cast<double>(session_rev_))) {
      lock.unlock();
      SendJsonError(client, 409, "Conflict", "The track changed. Reload it.");
      return;
    }
    lyrics_ = clean;
    for (auto& entry : tracks_) {
      if (entry.id == active_track_id_) {
        entry.lyrics = clean;
        break;
      }
    }
    rev = session_rev_;
    analyzer = active_analyzer_;
  }
  std::vector<overtone::analysis::VocalPhrase> phrases;
  if (analyzer) {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    phrases = analyzer->vocal_phrases();
  }
  const std::string json = BuildLyricsJsonPayload(rev, clean, phrases);
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
}

std::string WebServer::MakeUniqueTrackIdLocked() const {
  for (int attempt = 0; attempt < 32; ++attempt) {
    const std::string cand = "t-" + RandomHex32().substr(0, 8);
    bool exists = false;
    for (const auto& entry : tracks_) {
      if (entry.id == cand) {
        exists = true;
        break;
      }
    }
    if (!exists) return cand;
  }
  return "t-" + RandomHex32().substr(0, 12);
}

void WebServer::AddOrReplaceTrack(
    std::shared_ptr<overtone::analysis::LiveAnalyzer> next,
    const TrackMeta& meta) {
  std::string snap_json =
      overtone::analysis::SnapshotToJson(next->AnalyzeFrame(0.0, 0));
  std::lock_guard<std::mutex> lock(state_mutex_);
  const std::string new_id = MakeUniqueTrackIdLocked();
  if (tracks_.size() == 1 && tracks_[0].analyzer &&
      IsEmptyPlaceholder(*tracks_[0].analyzer)) {
    tracks_[0].id = new_id;
    tracks_[0].analyzer = next;
    tracks_[0].lyrics.clear();
    tracks_[0].meta = meta;
  } else {
    TrackEntry entry;
    entry.id = new_id;
    entry.analyzer = next;
    entry.meta = meta;
    tracks_.push_back(std::move(entry));
    while (tracks_.size() > kMaxLibraryTracks) {
      auto evict = std::find_if(
          tracks_.begin(), tracks_.end(),
          [&new_id](const TrackEntry& e) { return e.id != new_id; });
      if (evict == tracks_.end()) break;
      tracks_.erase(evict);
    }
  }
  active_track_id_ = new_id;
  active_analyzer_ = std::move(next);
  active_meta_ = meta;
  ++session_rev_;
  stem_wav_cache_.clear();
  lyrics_.clear();
  cursor_sec_ = 0.0;
  frame_index_ = 0;
  playing_ = false;
  latest_snapshot_json_ = std::move(snap_json);
}

void WebServer::ReplaceSession(
    std::shared_ptr<overtone::analysis::LiveAnalyzer> next,
    bool preserve_lyrics) {
  std::string snap_json =
      overtone::analysis::SnapshotToJson(next->AnalyzeFrame(0.0, 0));
  std::lock_guard<std::mutex> lock(state_mutex_);
  bool updated = false;
  for (auto& entry : tracks_) {
    if (entry.id == active_track_id_) {
      entry.analyzer = next;
      if (!preserve_lyrics) {
        entry.lyrics.clear();
      }
      updated = true;
      break;
    }
  }
  if (!updated) {
    TrackEntry entry;
    entry.id = active_track_id_.empty() ? MakeUniqueTrackIdLocked()
                                        : active_track_id_;
    entry.analyzer = next;
    entry.meta = active_meta_;
    if (preserve_lyrics) {
      entry.lyrics = lyrics_;
    }
    active_track_id_ = entry.id;
    tracks_.push_back(std::move(entry));
  }
  active_analyzer_ = std::move(next);
  ++session_rev_;
  stem_wav_cache_.clear();
  if (!preserve_lyrics) {
    lyrics_.clear();
  }
  cursor_sec_ = 0.0;
  frame_index_ = 0;
  playing_ = false;
  latest_snapshot_json_ = std::move(snap_json);
}

std::string WebServer::BuildTracksJson() {
  std::string active_id;
  std::vector<TrackEntry> snapshot;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    active_id = active_track_id_;
    snapshot = tracks_;
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed;
  out << "{\"ok\":true,\"active_id\":\""
      << overtone::analysis::EscapeJsonString(active_id) << "\",\"tracks\":[";
  std::lock_guard<std::mutex> alock(analyzer_mutex_);
  for (std::size_t i = 0; i < snapshot.size(); ++i) {
    const auto& entry = snapshot[i];
    if (i > 0) out << ',';
    const auto* a = entry.analyzer.get();
    const std::string title = a ? a->title() : std::string();
    const double duration = a ? a->duration_sec() : 0.0;
    const double bpm = a ? a->tempo_bpm() : 120.0;
    const std::string key = a ? a->key().Name() : std::string();
    const std::string inst = a ? a->config().instrument : std::string();
    const std::string sep = a ? a->config().separator_backend : std::string();
    const std::string tr = a ? a->config().transcriber_backend : std::string();
    out << "{\"id\":\"" << overtone::analysis::EscapeJsonString(entry.id)
        << "\",\"title\":\"" << overtone::analysis::EscapeJsonString(title)
        << "\",\"artist\":\""
        << overtone::analysis::EscapeJsonString(entry.meta.artist)
        << "\",\"album\":\""
        << overtone::analysis::EscapeJsonString(entry.meta.album)
        << "\",\"thumbnail_url\":\""
        << overtone::analysis::EscapeJsonString(entry.meta.thumbnail_url)
          << "\",\"spotify_url\":\""
          << overtone::analysis::EscapeJsonString(entry.meta.spotify_url)
        << "\",\"source_url\":\""
        << overtone::analysis::EscapeJsonString(entry.meta.source_url)
        << "\",\"provider\":\""
        << overtone::analysis::EscapeJsonString(entry.meta.provider)
        << "\",\"duration_sec\":" << std::setprecision(3) << duration
        << ",\"bpm\":" << std::setprecision(1) << bpm << ",\"key\":\""
        << overtone::analysis::EscapeJsonString(key) << "\",\"instrument\":\""
        << overtone::analysis::EscapeJsonString(inst) << "\",\"separator\":\""
        << overtone::analysis::EscapeJsonString(sep) << "\",\"transcriber\":\""
        << overtone::analysis::EscapeJsonString(tr) << "\"}";
  }
  out << "]}";
  return out.str();
}

void WebServer::HandleTracksGet(SocketHandle client) {
  const std::string json = BuildTracksJson();
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
}

void WebServer::HandleTracksSelect(SocketHandle client,
                                   const HttpRequest& req) {
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    return;
  }
  JsonValue doc;
  std::string jerr;
  if (!ParseJson(req.body, &doc, &jerr) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request",
                  jerr.empty() ? "Invalid JSON body" : jerr);
    return;
  }
  const std::string target_id = SafeNonEmptyJsonString(&doc, "id", {});
  if (target_id.empty()) {
    SendJsonError(client, 400, "Bad Request", "Missing track id");
    return;
  }
  std::shared_ptr<overtone::analysis::LiveAnalyzer> target_analyzer;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (const auto& entry : tracks_) {
      if (entry.id == target_id) {
        target_analyzer = entry.analyzer;
        break;
      }
    }
  }
  if (!target_analyzer) {
    SendJsonError(client, 404, "Not Found", "Track not found");
    return;
  }
  std::string snap_json;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    snap_json = overtone::analysis::SnapshotToJson(
        target_analyzer->AnalyzeFrame(0.0, 0));
  }
  std::uint64_t rev = 0;
  std::string active_id;
  TrackMeta meta;
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (const auto& entry : tracks_) {
      if (entry.id == target_id) {
        active_track_id_ = entry.id;
        active_analyzer_ = entry.analyzer;
        active_meta_ = entry.meta;
        lyrics_ = entry.lyrics;
        target_analyzer = entry.analyzer;
        ++session_rev_;
        stem_wav_cache_.clear();
        cursor_sec_ = 0.0;
        frame_index_ = 0;
        playing_ = false;
        latest_snapshot_json_ = std::move(snap_json);
        rev = session_rev_;
        active_id = active_track_id_;
        meta = active_meta_;
        found = true;
        break;
      }
    }
  }
  if (!found) {
    SendJsonError(client, 404, "Not Found", "Track not found");
    return;
  }
  std::string json;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    json = BuildStatusJson(rev, *target_analyzer, active_id, meta);
  }
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
}

void WebServer::RemoveActiveTrackAndRespond(SocketHandle client) {
  std::string next_id;
  std::shared_ptr<overtone::analysis::LiveAnalyzer> next_analyzer;
  TrackMeta next_meta;
  std::vector<overtone::analysis::LyricLine> next_lyrics;
  bool need_placeholder = false;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    auto it = std::find_if(
        tracks_.begin(), tracks_.end(),
        [this](const TrackEntry& e) { return e.id == active_track_id_; });
    if (it != tracks_.end()) {
      tracks_.erase(it);
    }
    if (!tracks_.empty()) {
      const TrackEntry& fallback = tracks_.back();
      next_id = fallback.id;
      next_analyzer = fallback.analyzer;
      next_meta = fallback.meta;
      next_lyrics = fallback.lyrics;
    } else {
      need_placeholder = true;
    }
  }
  if (need_placeholder) {
    try {
      next_analyzer = MakeEmptyAnalyzer(GetActiveAnalyzer()->config());
    } catch (const std::exception& e) {
      SendJsonError(client, 500, "Internal Server Error", e.what());
      return;
    }
  }
  std::string snap_json;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    snap_json =
        overtone::analysis::SnapshotToJson(next_analyzer->AnalyzeFrame(0.0, 0));
  }
  std::uint64_t rev = 0;
  std::string active_id;
  TrackMeta active_meta;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (need_placeholder) {
      if (tracks_.empty()) {
        TrackEntry entry;
        entry.id = MakeUniqueTrackIdLocked();
        entry.analyzer = next_analyzer;
        active_track_id_ = entry.id;
        active_analyzer_ = next_analyzer;
        active_meta_ = TrackMeta{};
        lyrics_.clear();
        tracks_.push_back(std::move(entry));
      } else {
        const TrackEntry& fallback = tracks_.back();
        active_track_id_ = fallback.id;
        active_analyzer_ = fallback.analyzer;
        active_meta_ = fallback.meta;
        lyrics_ = fallback.lyrics;
        next_analyzer = fallback.analyzer;
      }
    } else {
      active_track_id_ = next_id;
      active_analyzer_ = next_analyzer;
      active_meta_ = next_meta;
      lyrics_ = next_lyrics;
    }
    ++session_rev_;
    stem_wav_cache_.clear();
    cursor_sec_ = 0.0;
    frame_index_ = 0;
    playing_ = false;
    latest_snapshot_json_ = std::move(snap_json);
    rev = session_rev_;
    active_id = active_track_id_;
    active_meta = active_meta_;
  }
  std::string json;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    json = BuildStatusJson(rev, *next_analyzer, active_id, active_meta);
  }
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
}

void WebServer::HandleTracksDelete(SocketHandle client,
                                   const HttpRequest& req) {
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    return;
  }
  JsonValue doc;
  std::string jerr;
  if (!ParseJson(req.body, &doc, &jerr) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request",
                  jerr.empty() ? "Invalid JSON body" : jerr);
    return;
  }
  const std::string target_id = SafeNonEmptyJsonString(&doc, "id", {});
  if (target_id.empty()) {
    SendJsonError(client, 400, "Bad Request", "Missing track id");
    return;
  }

  bool found = false;
  bool deleted_active = false;
  bool need_placeholder = false;
  std::shared_ptr<overtone::analysis::LiveAnalyzer> next_analyzer;
  std::string next_id;
  TrackMeta next_meta;
  std::vector<overtone::analysis::LyricLine> next_lyrics;
  std::uint64_t rev = 0;
  std::string active_id;
  TrackMeta active_meta;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    auto it = std::find_if(
        tracks_.begin(), tracks_.end(),
        [&target_id](const TrackEntry& e) { return e.id == target_id; });
    if (it != tracks_.end()) {
      found = true;
      deleted_active = (it->id == active_track_id_);
      tracks_.erase(it);
      if (deleted_active) {
        if (!tracks_.empty()) {
          const TrackEntry& fallback = tracks_.back();
          next_id = fallback.id;
          next_analyzer = fallback.analyzer;
          next_meta = fallback.meta;
          next_lyrics = fallback.lyrics;
        } else {
          need_placeholder = true;
        }
      } else {
        rev = session_rev_;
        active_id = active_track_id_;
        active_meta = active_meta_;
        next_analyzer = active_analyzer_;
      }
    }
  }
  if (!found) {
    SendJsonError(client, 404, "Not Found", "Track not found");
    return;
  }
  if (!deleted_active) {
    std::string json;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      json = BuildStatusJson(rev, *next_analyzer, active_id, active_meta);
    }
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
    return;
  }
  if (need_placeholder) {
    try {
      next_analyzer = MakeEmptyAnalyzer(GetActiveAnalyzer()->config());
    } catch (const std::exception& e) {
      SendJsonError(client, 500, "Internal Server Error", e.what());
      return;
    }
  }
  std::string snap_json;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    snap_json =
        overtone::analysis::SnapshotToJson(next_analyzer->AnalyzeFrame(0.0, 0));
  }
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (need_placeholder) {
      if (tracks_.empty()) {
        TrackEntry entry;
        entry.id = MakeUniqueTrackIdLocked();
        entry.analyzer = next_analyzer;
        active_track_id_ = entry.id;
        active_analyzer_ = next_analyzer;
        active_meta_ = TrackMeta{};
        lyrics_.clear();
        tracks_.push_back(std::move(entry));
      } else {
        const TrackEntry& fallback = tracks_.back();
        active_track_id_ = fallback.id;
        active_analyzer_ = fallback.analyzer;
        active_meta_ = fallback.meta;
        lyrics_ = fallback.lyrics;
        next_analyzer = fallback.analyzer;
      }
    } else {
      active_track_id_ = next_id;
      active_analyzer_ = next_analyzer;
      active_meta_ = next_meta;
      lyrics_ = next_lyrics;
    }
    ++session_rev_;
    stem_wav_cache_.clear();
    cursor_sec_ = 0.0;
    frame_index_ = 0;
    playing_ = false;
    latest_snapshot_json_ = std::move(snap_json);
    rev = session_rev_;
    active_id = active_track_id_;
    active_meta = active_meta_;
  }
  std::string json;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    json = BuildStatusJson(rev, *next_analyzer, active_id, active_meta);
  }
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
}

std::string WebServer::CurrentSnapshotJson() {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return latest_snapshot_json_;
}

std::string WebServer::BuildStatusJson(
    std::uint64_t rev,
    const overtone::analysis::LiveAnalyzer& analyzer,
    const std::string& active_track_id, const TrackMeta& meta) const {
  const auto& cfg = analyzer.config();
  const bool ffmpeg_ok =
      config_.allow_ffmpeg &&
      overtone::core::IsExecutableAvailable(config_.ffmpeg_path);
  const bool ytdlp_ok = IsYtdlpAvailable();
  const bool curl_ok =
      overtone::core::IsExecutableAvailable(config_.curl_path);
  const bool onnx_compiled =
      overtone::separation::OnnxDemucsSeparator::IsAvailable() ||
      overtone::transcription::OnnxBasicPitchTranscriber::IsAvailable();
  const bool onnx_sep_model_found =
      HasExistingFile(config_.default_onnx_sep_model);
  const bool onnx_vocal_model_found =
      HasExistingFile(config_.default_onnx_vocal_model);
  const bool vocal_specialist_active =
      (cfg.separator_backend == "onnx") &&
      !cfg.separator_vocal_model_path.empty();
  const bool onnx_tr_model_found =
      HasExistingFile(config_.default_onnx_transcribe_model);
  const bool onnx_sep_ok =
      overtone::separation::OnnxDemucsSeparator::IsAvailable() &&
      onnx_sep_model_found;
  const bool onnx_tr_ok =
      overtone::transcription::OnnxBasicPitchTranscriber::IsAvailable() &&
      onnx_tr_model_found;
  const bool onnx_ok = onnx_sep_ok || onnx_tr_ok;
  const std::vector<std::string> onnx_providers =
      onnx_compiled ? overtone::core::GetOnnxAvailableProviders()
                    : std::vector<std::string>{};
  const std::string candidate = overtone::core::DetectOnnxExecutionProvider();
  const bool onnx_gpu_available =
      overtone::core::IsOnnxGpuProviderName(candidate);
  std::string gpu_name;
  {
    std::lock_guard<std::mutex> lock(gpu_mutex_);
    gpu_name = gpu_device_name_;
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "{\"ok\":true,\"session_rev\":" << rev << ",\"active_track_id\":\""
      << overtone::analysis::EscapeJsonString(active_track_id)
      << "\",\"track_title\":\""
      << overtone::analysis::EscapeJsonString(analyzer.title())
      << "\",\"artist\":\"" << overtone::analysis::EscapeJsonString(meta.artist)
      << "\",\"album\":\"" << overtone::analysis::EscapeJsonString(meta.album)
      << "\",\"thumbnail_url\":\""
      << overtone::analysis::EscapeJsonString(meta.thumbnail_url)
      << "\",\"spotify_url\":\""
      << overtone::analysis::EscapeJsonString(meta.spotify_url)
      << "\",\"source_url\":\""
      << overtone::analysis::EscapeJsonString(meta.source_url)
      << "\",\"provider\":\""
      << overtone::analysis::EscapeJsonString(meta.provider)
      << "\",\"duration_sec\":" << std::fixed << analyzer.duration_sec()
      << ",\"sample_rate\":"
      << (analyzer.mix().sample_rate > 0 ? analyzer.mix().sample_rate : 16000)
      << ",\"channels\":" << analyzer.mix().channels
      << ",\"bpm\":" << analyzer.tempo_bpm() << ",\"instrument\":\""
      << overtone::analysis::EscapeJsonString(cfg.instrument)
      << "\",\"separator\":\""
      << overtone::analysis::EscapeJsonString(cfg.separator_backend)
      << "\",\"transcriber\":\""
      << overtone::analysis::EscapeJsonString(cfg.transcriber_backend)
      << "\",\"fallback_note\":\""
      << overtone::analysis::EscapeJsonString(analyzer.fallback_note())
      << "\",\"caption_engine\":"
      << (HasExistingFile(config_.caption_script) &&
                  overtone::core::IsExecutableAvailable(config_.caption_python)
              ? "true"
              : "false")
      << ",\"caption_english_only\":"
      << (config_.caption_model.ends_with(".en") ? "true" : "false")
      << ",\"ffmpeg_available\":" << (ffmpeg_ok ? "true" : "false")
      << ",\"auto_detected_ffmpeg\":"
      << (config_.ffmpeg_auto_detected ? "true" : "false")
      << ",\"ytdlp_allowed\":" << (config_.allow_ytdlp ? "true" : "false")
      << ",\"ytdlp_available\":" << (ytdlp_ok ? "true" : "false")
      << ",\"auto_detected_ytdlp\":"
      << (config_.ytdlp_auto_detected ? "true" : "false")
      << ",\"curl_available\":" << (curl_ok ? "true" : "false")
      << ",\"direct_url_allowed\":"
      << (config_.allow_direct_url ? "true" : "false")
      << ",\"onnx_available\":" << (onnx_ok ? "true" : "false")
      << ",\"onnx_compiled\":" << (onnx_compiled ? "true" : "false")
      << ",\"onnx_sep_model_found\":"
      << (onnx_sep_model_found ? "true" : "false")
      << ",\"onnx_vocal_model_found\":"
      << (onnx_vocal_model_found ? "true" : "false")
      << ",\"vocal_specialist_active\":"
      << (vocal_specialist_active ? "true" : "false")
      << ",\"onnx_transcribe_model_found\":"
      << (onnx_tr_model_found ? "true" : "false")
      << ",\"onnx_providers\":[";
  for (std::size_t i = 0; i < onnx_providers.size(); ++i) {
    if (i > 0) out << ',';
    out << '"' << overtone::analysis::EscapeJsonString(onnx_providers[i])
        << '"';
  }
  out << "]"
      << ",\"onnx_sep_available\":" << (onnx_sep_ok ? "true" : "false")
      << ",\"onnx_transcribe_available\":" << (onnx_tr_ok ? "true" : "false")
      << ",\"onnx_provider\":\""
      << overtone::analysis::EscapeJsonString(analyzer.active_onnx_provider())
      << "\",\"onnx_cpu_forced\":"
      << (overtone::core::IsOnnxCpuForced() ? "true" : "false")
      << ",\"onnx_candidate_provider\":\""
      << overtone::analysis::EscapeJsonString(candidate)
      << "\",\"onnx_gpu_available\":" << (onnx_gpu_available ? "true" : "false")
      << ",\"gpu_device_name\":\""
      << overtone::analysis::EscapeJsonString(gpu_name)
      << "\",\"supported_providers\":[\"youtube\",\"spotify\",\"soundcloud\","
         "\"bandcamp\",\"vimeo\",\"direct\"]"
      << ",\"stems\":[\"mix\",\"vocals\",\"bass\",\"drums\",\"other\"";
  if (!analyzer.stems().guitar.empty()) out << ",\"guitar\"";
  if (!analyzer.stems().piano.empty()) out << ",\"piano\"";
  const int sample_rate =
      analyzer.mix().sample_rate > 0 ? analyzer.mix().sample_rate : 16000;
  const auto detected_stems = analyzer.detected_stems();
  out << "],\"detected_stems\":[";
  for (std::size_t i = 0; i < detected_stems.size(); ++i) {
    if (i > 0) out << ',';
    out << '"' << overtone::analysis::EscapeJsonString(detected_stems[i])
        << '"';
  }
  out << "],\"stem_presence\":{";
  bool first_pres = true;
  for (const auto& [name, detected] : analyzer.stem_presence()) {
    if (!first_pres) out << ',';
    first_pres = false;
    out << '"' << overtone::analysis::EscapeJsonString(name)
        << "\":" << (detected ? "true" : "false");
  }
  out << "},\"stem_confidence\":{";
  bool first_conf = true;
  const std::streamsize prev_prec = out.precision();
  out << std::setprecision(4);
  for (const auto& [name, conf] : analyzer.stem_confidence()) {
    if (!first_conf) out << ',';
    first_conf = false;
    const float safe_conf =
        std::isfinite(conf) ? std::clamp(conf, 0.0f, 1.0f) : 0.0f;
    out << '"' << overtone::analysis::EscapeJsonString(name) << "\":"
        << safe_conf;
  }
  out << std::setprecision(prev_prec);
  out << "},\"pipeline_info\":{\"fft_size\":" << cfg.fft_size
      << ",\"sample_rate\":" << sample_rate << ",\"separator\":\""
      << overtone::analysis::EscapeJsonString(cfg.separator_backend)
      << "\",\"transcriber\":\""
      << overtone::analysis::EscapeJsonString(cfg.transcriber_backend)
      << "\",\"separator_name\":\""
      << overtone::analysis::EscapeJsonString(analyzer.separator_name())
      << "\",\"transcriber_name\":\""
      << overtone::analysis::EscapeJsonString(analyzer.transcriber_name())
      << "\",";
  overtone::analysis::AppendPipelineProviders(out, analyzer);
  out << ",\"gpu_device_name\":\""
      << overtone::analysis::EscapeJsonString(gpu_name)
      << "\",\"note_count\":" << analyzer.target_notes().size()
      << ",\"active_stems_count\":" << detected_stems.size() << "}}";
  return out.str();
}

bool WebServer::CheckCsrfAndHost(const HttpRequest& req,
                                 std::string* out_err) const {
  const std::string host = ToLowerAscii(req.Header("host"));
  if (host.empty()) {
    *out_err = "Missing Host header";
    return false;
  }
  const std::string bind_host =
      config_.host.empty() ? "127.0.0.1" : ToLowerAscii(config_.host);
  const std::string port_str = std::to_string(bound_port_);
  const bool host_ok =
      host == (bind_host + ":" + port_str) ||
      host == ("127.0.0.1:" + port_str) ||
      host == ("localhost:" + port_str) ||
      host == bind_host || host == "127.0.0.1" || host == "localhost";
  if (!host_ok) {
    *out_err = "Invalid Host header";
    return false;
  }
  const std::string origin = ToLowerAscii(req.Header("origin"));
  if (!origin.empty()) {
    const bool ok = origin == ("http://127.0.0.1:" + port_str) ||
                    origin == ("http://localhost:" + port_str) ||
                    origin == ("http://" + ToLowerAscii(config_.host) + ":" +
                               port_str);
    if (!ok) {
      *out_err = "Cross-origin request rejected";
      return false;
    }
  }
  if (req.Header("x-overtone-request") != "1") {
    *out_err = "Missing X-Overtone-Request header";
    return false;
  }
  return true;
}

void WebServer::PlaybackLoop() {
  const auto interval = std::chrono::milliseconds(1000 / config_.stream_fps);
  auto last = std::chrono::steady_clock::now();

  while (running_.load()) {
    std::this_thread::sleep_for(interval);
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - last).count();
    last = now;

    std::shared_ptr<overtone::analysis::LiveAnalyzer> analyzer;
    double cursor = 0.0;
    std::uint64_t idx = 0;
    std::uint64_t rev = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      analyzer = active_analyzer_;
      rev = session_rev_;
      if (!analyzer) continue;
      const double duration = analyzer->duration_sec();
      if (playing_ && duration > 0.0) {
        cursor_sec_ += dt * speed_;
        if (cursor_sec_ >= duration) {
          cursor_sec_ =
              config_.loop ? std::fmod(cursor_sec_, duration) : duration;
          if (!config_.loop) playing_ = false;
        }
      }
      cursor = cursor_sec_;
      idx = ++frame_index_;
    }

    std::string json;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      json = overtone::analysis::SnapshotToJson(
          analyzer->AnalyzeFrame(cursor, idx));
    }
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (session_rev_ == rev) {
        latest_snapshot_json_ = std::move(json);
      }
    }
  }
}

void WebServer::AcceptLoop() {
  while (running_.load()) {
    SocketHandle client = AcceptClient(listen_sock_, 100);
    if (client == kInvalidSocket) continue;
    {
      std::lock_guard<std::mutex> lock(clients_mutex_);
      ReapFinishedClientsLocked();
    }
    if (active_clients_.load() >= kMaxClients) {
      SendJsonError(client, 503, "Service Unavailable", "Server busy");
      CloseSocket(client);
      continue;
    }
    auto entry = std::make_unique<ClientEntry>();
    entry->sock = client;
    ClientEntry* raw_entry = entry.get();
    active_clients_.fetch_add(1);
    entry->thread = std::thread(&WebServer::HandleClient, this, raw_entry);
    std::lock_guard<std::mutex> lock(clients_mutex_);
    clients_.push_back(std::move(entry));
  }
}

bool WebServer::HandleControlPost(const std::string& body,
                                  std::string* out_err) {
  JsonValue doc;
  std::string err;
  if (!ParseJson(body, &doc, &err) || !doc.IsObject()) {
    if (out_err) *out_err = err.empty() ? "Invalid JSON body" : err;
    return false;
  }
  const std::string action = SafeJsonString(&doc, "action");
  const JsonValue* time_v = doc.Find("time_sec");
  const JsonValue* val_v = doc.Find("value");

  std::lock_guard<std::mutex> lock(state_mutex_);
  const double duration =
      active_analyzer_ ? active_analyzer_->duration_sec() : 0.0;
  if (action == "toggle") {
    playing_ = !playing_;
    return true;
  }
  if (action == "play") {
    playing_ = true;
    return true;
  }
  if (action == "pause") {
    playing_ = false;
    return true;
  }
  if (action == "restart") {
    cursor_sec_ = 0.0;
    playing_ = true;
    return true;
  }
  if (action == "seek") {
    if (!time_v || !time_v->IsNumber() || !std::isfinite(time_v->num_val)) {
      if (out_err) *out_err = "Invalid time_sec value";
      return false;
    }
    cursor_sec_ = std::clamp(time_v->num_val, 0.0, duration);
    return true;
  }
  if (action == "speed") {
    if (!val_v || !val_v->IsNumber() || !std::isfinite(val_v->num_val)) {
      if (out_err) *out_err = "Invalid speed value";
      return false;
    }
    speed_ = std::clamp(val_v->num_val, 0.25, 3.0);
    return true;
  }
  if (out_err) *out_err = "Unknown control action";
  return false;
}

void WebServer::HandleAudioRequest(SocketHandle client, const HttpRequest& req,
                                   bool head_only) {
  SetSocketSendTimeout(client, kAudioSendTimeoutMs);
  std::string stem = req.QueryParam("stem");
  if (stem.empty()) stem = "mix";
  if (!IsValidStemName(stem)) {
    SendJsonError(client, 400, "Bad Request", "Invalid stem name");
    return;
  }

  // Pin the analyzer and ETag revision together. Track changes swap analyzers,
  // leaving the old audio immutable and alive through the last response byte.
  std::uint64_t rev = 0;
  std::shared_ptr<const overtone::analysis::LiveAnalyzer> analyzer;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    rev = session_rev_;
    analyzer = active_analyzer_;
  }
  const std::string requested = req.QueryParam("g");
  if (!requested.empty() && requested != std::to_string(rev)) {
    SendHttpRaw(client, 409, "Conflict", "audio/wav", nullptr, 0);
    return;
  }
  if (!analyzer) {
    SendJsonError(client, 404, "Not Found", "No audio loaded");
    return;
  }
  const auto& stems = analyzer->stems();
  const auto* audio = &analyzer->mix();
  if (stem == "vocals") audio = &stems.vocals;
  if (stem == "bass") audio = &stems.bass;
  if (stem == "drums") audio = &stems.drums;
  if (stem == "other") audio = &stems.other;
  if (stem == "guitar") audio = &stems.guitar;
  if (stem == "piano") audio = &stems.piano;
  if (audio->empty()) {
    SendJsonError(client, 404, "Not Found", "No audio loaded");
    return;
  }

  const std::string etag = "\"" + std::to_string(rev) + "-" + stem + "\"";
  std::string headers = "Accept-Ranges: bytes\r\nETag: " + etag + "\r\n";
  constexpr char kAudioCacheControl[] = "private, max-age=0, must-revalidate";
  if (req.Header("if-none-match") == etag) {
    SendHttpRaw(client, 304, "Not Modified", "audio/wav", nullptr, 0,
                headers, false, kAudioCacheControl);
    return;
  }
  const std::string if_range = req.Header("if-range");
  std::string range_hdr = req.Header("range");
  if (!if_range.empty() && if_range != etag) range_hdr.clear();
  const auto total = overtone::core::WavPcm16Size(*audio);
  const ByteRange br = ParseHttpByteRange(range_hdr, total);
  if (br.has_range && !br.satisfiable) {
    SendHttpRaw(client, 416, "Range Not Satisfiable", "audio/wav", nullptr, 0,
                headers + "Content-Range: bytes */" +
                    std::to_string(total) + "\r\n",
                false, kAudioCacheControl);
    return;
  }
  if (br.has_range) {
    const auto len = static_cast<std::size_t>(br.end - br.start + 1);
    headers += "Content-Range: bytes " + std::to_string(br.start) + "-" +
               std::to_string(br.end) + "/" + std::to_string(total) + "\r\n";
    if (!SendHttpRaw(client, 206, "Partial Content", "audio/wav", nullptr,
                     len, headers, false, kAudioCacheControl) ||
        head_only) {
      return;
    }
    SendWavRangeViaLru(client, this, rev, stem, *audio, total,
                       static_cast<std::size_t>(br.start), len);
    return;
  }
  if (!SendHttpRaw(client, 200, "OK", "audio/wav", nullptr, total, headers,
                   false, kAudioCacheControl) ||
      head_only) {
    return;
  }
  SendWavRangeViaLru(client, this, rev, stem, *audio, total, 0, total);
}

void WebServer::HandleUpload(SocketHandle client, const HttpRequest& req,
                             const std::string& initial_body,
                             std::uint64_t content_len) {
  const std::uint64_t unread =
      (content_len > initial_body.size())
          ? (content_len - initial_body.size())
          : 0;
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    DrainAndHalfClose(client, unread);
    return;
  }
  if (content_len == 0) {
    SendJsonError(client, 400, "Bad Request", "Empty upload body");
    return;
  }
  if (import_busy_.exchange(true)) {
    SendJsonError(client, 409, "Conflict", "Another import is in progress");
    DrainAndHalfClose(client, unread);
    return;
  }
  ScopedFlagReset reset{import_busy_};
  if (ToLowerAscii(req.Header("expect")) == "100-continue") {
    static constexpr char kCont[] = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!SendAll(client, kCont, sizeof(kCont) - 1)) return;
  }

  std::string raw_name = req.QueryParam("filename");
  if (raw_name.empty()) raw_name = req.Header("x-filename");
  const std::string ext = SanitizeAudioExtension(raw_name);
  const std::string title = SanitizeDisplayTitle(raw_name, "Uploaded Track");

  std::string instrument = NormalizePipelineToken(req.QueryParam("instrument"));
  if (instrument.empty()) instrument = "full";
  std::string sep = NormalizePipelineToken(req.QueryParam("sep"));
  if (sep.empty()) sep = NormalizePipelineToken(req.QueryParam("separator"));
  std::string tr = NormalizePipelineToken(req.QueryParam("transcribe"));
  if (tr.empty()) tr = NormalizePipelineToken(req.QueryParam("tr"));
  if (tr.empty()) tr = NormalizePipelineToken(req.QueryParam("transcriber"));
  ApplyPipelineDefaults(&sep, &tr);
  std::string pipe_err;
  if (!ValidatePipelineSelection(instrument, sep, tr, &pipe_err)) {
    SendJsonError(client, 400, "Bad Request", pipe_err);
    DrainAndHalfClose(client, unread);
    return;
  }

  BeginProgress("upload", "Receiving audio upload...");
  ScopeExit progress_guard{[this]() { EndProgress(); }};

  ScopedTempFile tmp;
  tmp.path = fs::temp_directory_path() /
             ("overtone_upload_" + RandomHex32() + ext);
  ExclusiveFile out = OpenExclusiveTempFile(tmp.path);
  if (!out.valid()) {
    SendJsonError(client, 500, "Internal Server Error",
                  "Failed to allocate temp upload file");
    return;
  }

  std::uint64_t received = initial_body.size();
  if (!initial_body.empty() &&
      !out.WriteAll(initial_body.data(), initial_body.size())) {
    SendJsonError(client, 500, "Internal Server Error",
                  "Failed to write upload buffer");
    return;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  std::vector<char> chunk(kIoChunkBytes);
  int last_upload_pct = 0;
  while (received < content_len) {
    if (!running_.load() || std::chrono::steady_clock::now() >= deadline) {
      SendJsonError(client, 408, "Request Timeout", "Upload timed out");
      return;
    }
    const std::size_t want = static_cast<std::size_t>(
        std::min<std::uint64_t>(chunk.size(), content_len - received));
    bool timed_out = false;
    const int n =
        RecvSomeEx(client, chunk.data(), want, kBodyIdleTimeoutMs, &timed_out);
    if (n <= 0) {
      SendJsonError(client, 400, "Bad Request", "Truncated upload stream");
      return;
    }
    if (!out.WriteAll(chunk.data(), static_cast<std::size_t>(n))) {
      SendJsonError(client, 500, "Internal Server Error",
                    "Failed while saving upload");
      return;
    }
    received += static_cast<std::uint64_t>(n);
    const int pct =
        static_cast<int>(std::llround(20.0 * static_cast<double>(received) /
                                      static_cast<double>(content_len)));
    if (pct >= last_upload_pct + 2 || received >= content_len) {
      last_upload_pct = pct;
      UpdateProgress(pct, "Receiving audio upload...");
    }
  }
  {
    ExclusiveFile close_now = std::move(out);
    (void)close_now;
  }

  UpdateProgress(24, "Decoding audio...");

  overtone::core::AudioBuffer mix;
  try {
    overtone::core::DecodeOptions dopts;
    dopts.allow_ffmpeg = config_.allow_ffmpeg;
    dopts.ffmpeg_path = config_.ffmpeg_path;
    dopts.max_bytes = static_cast<std::size_t>(kMaxDecodedBytes);
    mix = overtone::core::ReadAudio(tmp.path.string(), dopts);
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (IsMissingFfmpegError(msg)) {
      SendJsonError(client, 415, "Unsupported Media Type", msg,
                    "ffmpeg_missing");
    } else {
      SendJsonError(client, 422, "Unprocessable Entity", msg);
    }
    return;
  }

  if (mix.duration_sec() > config_.max_audio_duration_sec) {
    SendJsonError(client, 422, "Unprocessable Entity",
                  "Audio exceeds maximum allowed duration");
    return;
  }

  overtone::analysis::LiveAnalyzerConfig acfg;
  acfg.track_title = title;
  acfg.instrument = instrument;
  acfg.separator_backend = sep;
  acfg.separator_model_path = ResolveModelPath(sep, true);
  acfg.separator_vocal_model_path =
      (sep == "onnx") ? config_.default_onnx_vocal_model : std::string{};
  acfg.transcriber_backend = tr;
  acfg.transcriber_model_path = ResolveModelPath(tr, false);

  try {
    UpdateProgress(28, "Starting analysis...");
    auto next = std::make_shared<overtone::analysis::LiveAnalyzer>(
        std::move(mix), acfg, [this](int pct, const std::string& stage) {
          const int mapped =
              28 + static_cast<int>(
                       std::llround(static_cast<double>(pct) * 0.72));
          UpdateProgress(mapped, stage);
        });
    TrackMeta upload_meta;
    upload_meta.provider = "upload";
    AddOrReplaceTrack(next, upload_meta);
    std::uint64_t rev = 0;
    std::string active_id;
    TrackMeta meta;
    auto active = GetActiveAnalyzer(&rev, &active_id, &meta);
    std::string json;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      json = BuildStatusJson(rev, *active, active_id, meta);
    }
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
  } catch (const std::exception& e) {
    SendJsonError(client, 422, "Unprocessable Entity", e.what());
  }
}

void WebServer::HandleReanalyze(SocketHandle client, const HttpRequest& req) {
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    return;
  }
  JsonValue doc;
  std::string jerr;
  if (!ParseJson(req.body, &doc, &jerr) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request",
                  jerr.empty() ? "Invalid JSON body" : jerr);
    return;
  }
  if (import_busy_.exchange(true)) {
    SendJsonError(client, 409, "Conflict", "Analysis already in progress");
    return;
  }
  ScopedFlagReset reset{import_busy_};
  if (ToLowerAscii(req.Header("expect")) == "100-continue") {
    static constexpr char kCont[] = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!SendAll(client, kCont, sizeof(kCont) - 1)) return;
  }

  auto cur = GetActiveAnalyzer();
  overtone::core::AudioBuffer mix_copy;
  overtone::analysis::LiveAnalyzerConfig acfg;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    mix_copy = cur->mix();
    acfg = cur->config();
  }
  acfg.instrument = NormalizePipelineToken(
      SafeNonEmptyJsonString(&doc, "instrument", acfg.instrument));
  if (acfg.instrument.empty()) acfg.instrument = "guitar";
  acfg.separator_backend = NormalizePipelineToken(
      SafeNonEmptyJsonString(&doc, "separator", acfg.separator_backend));
  if (acfg.separator_backend.empty()) acfg.separator_backend = "hpss";
  acfg.transcriber_backend = NormalizePipelineToken(
      SafeNonEmptyJsonString(&doc, "transcriber", acfg.transcriber_backend));
  if (acfg.transcriber_backend.empty()) acfg.transcriber_backend = "poly";
  std::string pipe_err;
  if (!ValidatePipelineSelection(acfg.instrument, acfg.separator_backend,
                                 acfg.transcriber_backend, &pipe_err)) {
    SendJsonError(client, 400, "Bad Request", pipe_err);
    return;
  }
  acfg.separator_model_path = ResolveModelPath(acfg.separator_backend, true);
  acfg.separator_vocal_model_path =
      (acfg.separator_backend == "onnx") ? config_.default_onnx_vocal_model
                                         : std::string{};
  acfg.transcriber_model_path =
      ResolveModelPath(acfg.transcriber_backend, false);

  BeginProgress("reanalyze", "Starting reanalysis...");
  ScopeExit progress_guard{[this]() { EndProgress(); }};

  try {
    auto next = std::make_shared<overtone::analysis::LiveAnalyzer>(
        std::move(mix_copy), acfg, [this](int pct, const std::string& stage) {
          UpdateProgress(pct, stage);
        });
    ReplaceSession(next, /*preserve_lyrics=*/true);
    std::uint64_t rev = 0;
    std::string active_id;
    TrackMeta meta;
    auto active = GetActiveAnalyzer(&rev, &active_id, &meta);
    std::string json;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      json = BuildStatusJson(rev, *active, active_id, meta);
    }
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
  } catch (const std::exception& e) {
    SendJsonError(client, 422, "Unprocessable Entity", e.what());
  }
}

void WebServer::HandleClear(SocketHandle client, const HttpRequest& req) {
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    return;
  }
  RemoveActiveTrackAndRespond(client);
}

void WebServer::HandleNotesEdit(SocketHandle client, const HttpRequest& req) {
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    return;
  }
  JsonValue doc;
  std::string jerr;
  if (!ParseJson(req.body, &doc, &jerr) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request",
                  jerr.empty() ? "Invalid JSON body" : jerr);
    return;
  }

  const JsonValue* tab_arr = doc.Find("tab_notes");
  if (!tab_arr || !tab_arr->IsArray()) {
    SendJsonError(client, 400, "Bad Request", "Missing tab_notes array");
    return;
  }
  const JsonValue* resolve_v = doc.Find("resolve_tab");
  const bool resolve_tab =
      (resolve_v && resolve_v->IsBool()) ? resolve_v->bool_val : false;

  auto analyzer = GetActiveAnalyzer();
  double snap_time = 0.0;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    snap_time = cursor_sec_;
  }
  std::string score_json;
  std::string snap_json;
  {
    std::lock_guard<std::mutex> alock(analyzer_mutex_);
    const auto& tuning = analyzer->tuning();
    std::vector<overtone::core::TabNote> edited_tabs;
    std::string verr;
    if (!ParseTabNotesArray(*tab_arr,
                            static_cast<int>(tuning.open_midi.size()),
                            tuning.max_fret, tuning.open_midi, &edited_tabs,
                            &verr)) {
      SendJsonError(client, 400, "Bad Request", verr);
      return;
    }
    const auto notes = analyzer->TabNotesToNoteEvents(edited_tabs);
    analyzer->ApplyEditedNotes(notes, resolve_tab ? nullptr : &edited_tabs,
                               resolve_tab);
    score_json = overtone::analysis::FullScoreToJson(*analyzer);
    snap_json = overtone::analysis::SnapshotToJson(
        analyzer->AnalyzeFrame(snap_time, 0));
  }
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    latest_snapshot_json_ = std::move(snap_json);
  }
  SendHttpString(client, 200, "OK", "application/json; charset=utf-8",
                 score_json);
}

void WebServer::FinalizeImportedAudio(SocketHandle client,
                                      const std::string& path,
                                      const std::string& title,
                                      const std::string& instrument,
                                      const std::string& sep,
                                      const std::string& tr,
                                      const TrackMeta& meta) {
  UpdateProgress(25, "Decoding audio...");
  overtone::core::AudioBuffer mix;
  try {
    overtone::core::DecodeOptions dopts;
    dopts.allow_ffmpeg = config_.allow_ffmpeg;
    dopts.ffmpeg_path = config_.ffmpeg_path;
    dopts.max_bytes = static_cast<std::size_t>(kMaxDecodedBytes);
    mix = overtone::core::ReadAudio(path, dopts);
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (IsMissingFfmpegError(msg)) {
      SendJsonError(client, 415, "Unsupported Media Type", msg,
                    "ffmpeg_missing");
    } else {
      SendJsonError(client, 422, "Unprocessable Entity", msg);
    }
    return;
  }
  if (mix.duration_sec() > config_.max_audio_duration_sec) {
    SendJsonError(client, 422, "Unprocessable Entity",
                  "Audio exceeds maximum allowed duration");
    return;
  }

  overtone::analysis::LiveAnalyzerConfig acfg;
  acfg.track_title = title;
  acfg.instrument = instrument;
  acfg.separator_backend = sep;
  acfg.separator_model_path = ResolveModelPath(sep, true);
  acfg.separator_vocal_model_path =
      (sep == "onnx") ? config_.default_onnx_vocal_model : std::string{};
  acfg.transcriber_backend = tr;
  acfg.transcriber_model_path = ResolveModelPath(tr, false);

  try {
    UpdateProgress(30, "Starting analysis...");
    auto next = std::make_shared<overtone::analysis::LiveAnalyzer>(
        std::move(mix), acfg, [this](int pct, const std::string& stage) {
          const int mapped =
              30 + static_cast<int>(
                       std::llround(static_cast<double>(pct) * 0.70));
          UpdateProgress(mapped, stage);
        });
    AddOrReplaceTrack(next, meta);
    std::uint64_t rev = 0;
    std::string active_id;
    TrackMeta active_meta;
    auto active = GetActiveAnalyzer(&rev, &active_id, &active_meta);
    std::string json;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      json = BuildStatusJson(rev, *active, active_id, active_meta);
    }
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
  } catch (const std::exception& e) {
    SendJsonError(client, 422, "Unprocessable Entity", e.what());
  }
}

void WebServer::HandleDirectAudioImport(SocketHandle client,
                                        const HttpRequest& req,
                                        const std::string& url,
                                        const std::string& host,
                                        const std::string& ext,
                                        const std::string& instrument,
                                        const std::string& sep,
                                        const std::string& tr) {
  std::string ssrf_err;
  if (!IsSafePublicHttpUrl(url, &ssrf_err) ||
      !ResolveHostIsPublic(host, &ssrf_err)) {
    SendJsonError(client, 400, "Bad Request",
                  ssrf_err.empty() ? "Blocked non-public URL host" : ssrf_err,
                  "ssrf_blocked");
    return;
  }
  if (!overtone::core::IsExecutableAvailable(config_.curl_path)) {
    SendJsonError(client, 503, "Service Unavailable",
                  std::string("curl was not found on PATH. Re-run ") +
                      SuggestedInstallCommand() +
                      ", install curl, or upload a local audio file.",
                  "curl_missing");
    return;
  }
  if (import_busy_.exchange(true)) {
    SendJsonError(client, 409, "Conflict", "Another import is in progress");
    return;
  }
  ScopedFlagReset reset{import_busy_};
  BeginProgress("import", "Validating URL...");
  UpdateProgress(5, "Validating URL...");
  ScopeExit progress_guard{[this]() { EndProgress(); }};
  if (ToLowerAscii(req.Header("expect")) == "100-continue") {
    static constexpr char kCont[] = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!SendAll(client, kCont, sizeof(kCont) - 1)) return;
  }

  ScopedTempFile tmp;
  tmp.path = fs::temp_directory_path() /
             ("overtone_direct_" + RandomHex32() + ext);

  UpdateProgress(10, "Downloading audio from URL...");

  // ResolveHostIsPublic validated every DNS record before curl runs, and
  // --max-redirs 0 prevents redirect-based SSRF. Standard DNS rebinding
  // between lookup and connect remains a residual risk without IP pinning.
  const std::string max_size_arg =
      std::to_string(std::max<std::uint64_t>(1, config_.max_upload_bytes));
  const std::vector<std::string> args = {
      "-q",
      "--silent",
      "--show-error",
      "--fail",
      "--proto",
      "=http,https",
      "--proto-redir",
      "=https",
      "--max-redirs",
      "0",
      "--connect-timeout",
      "5",
      "--max-time",
      "30",
      "--max-filesize",
      max_size_arg,
      "--output",
      tmp.path.string(),
      "-w",
      "%{http_code}",
      "--",
      url,
  };
  overtone::core::ProcessOptions popts;
  popts.timeout_ms = kDirectDownloadTimeoutMs;
  popts.max_stdout_bytes = 4096;
  popts.max_stderr_bytes = 8192;
  const auto proc = overtone::core::RunProcess(config_.curl_path, args, popts);
  if (!proc.spawned) {
    SendJsonError(client, 503, "Service Unavailable",
                  std::string("Failed to launch curl. Re-run ") +
                      SuggestedInstallCommand() +
                      " or upload a local audio file.",
                  "curl_missing");
    return;
  }
  if (proc.timed_out) {
    SendJsonError(client, 504, "Gateway Timeout",
                  "Direct audio download timed out");
    return;
  }
  const std::string status_str = TrimAscii(
      std::string(proc.stdout_bytes.begin(), proc.stdout_bytes.end()));
  std::uint64_t http_code = 0;
  ParseUint64Strict(status_str, &http_code);
  if (http_code >= 300 && http_code < 400) {
    SendJsonError(client, 422, "Unprocessable Entity",
                  "Direct URL redirected; redirects are disabled for safety. "
                  "Use the final direct audio file URL.",
                  "redirect_blocked");
    return;
  }
  if (proc.exit_code != 0 || http_code < 200 || http_code >= 300) {
    const std::string detail = SanitizeShortStderr(proc.stderr_text);
    SendJsonError(client, 502, "Bad Gateway",
                  detail.empty() ? "Failed to download direct audio URL"
                                 : ("Download error: " + detail));
    return;
  }

  std::error_code ec;
  const auto file_size = fs::file_size(tmp.path, ec);
  if (ec || file_size == 0 || file_size > config_.max_upload_bytes) {
    SendJsonError(client, 422, "Unprocessable Entity",
                  "Downloaded file is empty or exceeds size limit");
    return;
  }
  if (!HasRecognizedAudioMagic(tmp.path)) {
    SendJsonError(client, 415, "Unsupported Media Type",
                  "Downloaded content did not match a supported audio header");
    return;
  }
  TrackMeta direct_meta;
  direct_meta.provider = "direct";
  if (IsSafeSourceUrl(url)) {
    direct_meta.source_url = url;
  }
  FinalizeImportedAudio(client, tmp.path.string(), DirectTitleFromUrl(url),
                        instrument, sep, tr, direct_meta);
}

void WebServer::HandleImportUrl(SocketHandle client, const HttpRequest& req) {
  std::string csrf_err;
  if (!CheckCsrfAndHost(req, &csrf_err)) {
    SendJsonError(client, 403, "Forbidden", csrf_err);
    return;
  }
  JsonValue doc;
  std::string jerr;
  if (!ParseJson(req.body, &doc, &jerr) || !doc.IsObject()) {
    SendJsonError(client, 400, "Bad Request",
                  jerr.empty() ? "Invalid JSON body" : jerr);
    return;
  }

  std::string raw_input = SafeJsonString(&doc, "input");
  if (raw_input.empty()) raw_input = SafeJsonString(&doc, "url");
  const JsonValue* rights_v = doc.Find("confirm_rights");
  const bool confirm_rights =
      rights_v && rights_v->IsBool() && rights_v->bool_val;

  const ClassifiedInput info = ClassifySongInput(raw_input);
  if (info.kind == UrlKind::kUnsupported) {
    SendJsonError(client, 400, "Bad Request",
                  info.error.empty() ? "Unsupported URL" : info.error,
                  "unsupported_url");
    return;
  }

  if (info.kind == UrlKind::kSearchQuery) {
    std::ostringstream oss;
    oss << "{\"ok\":true,\"kind\":\"search_links\",\"query\":\""
        << overtone::analysis::EscapeJsonString(info.query)
        << "\",\"search_links\":["
        << "{\"label\":\"YouTube\",\"url\":\""
        << overtone::analysis::EscapeJsonString(info.youtube_search_url)
        << "\"},"
        << "{\"label\":\"YouTube Music\",\"url\":\""
        << overtone::analysis::EscapeJsonString(info.youtube_music_search_url)
        << "\"},"
        << "{\"label\":\"Spotify\",\"url\":\""
        << overtone::analysis::EscapeJsonString(info.spotify_search_url)
        << "\"}"
        << "],\"supports_live_tab_capture\":true,"
           "\"message\":\"Open a search link to listen and capture with Tab "
           "Audio, or upload a local audio file.\"}";
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8",
                   oss.str());
    return;
  }

  if (info.kind == UrlKind::kSpotifyResource) {
    OembedMetadata oembed;
    if (config_.enable_spotify_oembed) {
      oembed = FetchSpotifyOembed(config_.curl_path, info.canonical_url);
    }
    std::ostringstream oss;
    oss << "{\"ok\":true,\"kind\":\"spotify_player\",\"provider\":\"spotify\","
        << "\"official_url\":\""
        << overtone::analysis::EscapeJsonString(info.canonical_url)
        << "\",\"oembed_available\":" << (oembed.ok ? "true" : "false");
    if (!oembed.title.empty()) {
      oss << ",\"title\":\""
          << overtone::analysis::EscapeJsonString(oembed.title) << "\"";
    }
    if (!oembed.author_name.empty()) {
      const std::string esc_author =
          overtone::analysis::EscapeJsonString(oembed.author_name);
      oss << ",\"author_name\":\"" << esc_author << "\",\"artist\":\""
          << esc_author << "\"";
    }
    if (!oembed.thumbnail_url.empty()) {
      oss << ",\"thumbnail_url\":\""
          << overtone::analysis::EscapeJsonString(oembed.thumbnail_url) << "\"";
    }
    oss << ",\"message\":\"Play in Spotify or choose your own audio file "
           "for analysis and captions.\"}";
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8",
                   oss.str());
    return;
  }

  std::string instrument = NormalizePipelineToken(
      SafeNonEmptyJsonString(&doc, "instrument", "full"));
  std::string sep = NormalizePipelineToken(
      SafeNonEmptyJsonString(&doc, "separator", {}));
  if (sep.empty()) {
    sep = NormalizePipelineToken(SafeNonEmptyJsonString(&doc, "sep", {}));
  }
  std::string tr = NormalizePipelineToken(
      SafeNonEmptyJsonString(&doc, "transcriber", {}));
  if (tr.empty()) {
    tr = NormalizePipelineToken(SafeNonEmptyJsonString(&doc, "tr", {}));
  }
  ApplyPipelineDefaults(&sep, &tr);
  std::string pipe_err;
  if (!ValidatePipelineSelection(instrument, sep, tr, &pipe_err)) {
    SendJsonError(client, 400, "Bad Request", pipe_err);
    return;
  }

  if (info.kind == UrlKind::kDirectAudioUrl) {
    if (!config_.allow_direct_url) {
      SendJsonError(client, 403, "Forbidden",
                    "Direct audio URL import is disabled.",
                    "direct_url_disabled");
      return;
    }
    if (!confirm_rights) {
      SendJsonError(
          client, 403, "Forbidden",
          "Check the permission confirmation box before importing a URL.",
          "permission_required");
      return;
    }
    HandleDirectAudioImport(client, req, info.canonical_url, info.host,
                            info.file_ext, instrument, sep, tr);
    return;
  }

  // YouTube, SoundCloud, Bandcamp, and Vimeo: enabled by default (opt out via
  // --no-ytdlp), with zero cookie or anti-bot bypass flags.
  const std::string provider_label = ProviderDisplayName(info.provider);
  auto maybe_yt_preview = [&]() {
    OembedMetadata preview;
    if (info.kind == UrlKind::kYouTubeVideo && config_.enable_spotify_oembed) {
      preview = FetchYouTubeOembed(config_.curl_path, info.canonical_url);
    }
    return preview;
  };
  if (!config_.allow_ytdlp) {
    const OembedMetadata preview = maybe_yt_preview();
    SendProviderImportError(
        client, 403, "Forbidden", "ytdlp_disabled", info.provider,
        info.canonical_url,
        "Direct " + provider_label +
            " import is disabled (--no-ytdlp is active). Restart without "
            "--no-ytdlp (for audio you own or have permission to analyze), "
            "upload a local file, or use Capture Tab Audio.",
        preview);
    return;
  }
  if (!confirm_rights) {
    SendJsonError(
        client, 403, "Forbidden",
        "Check the permission confirmation box before importing a URL.",
        "permission_required");
    return;
  }
  if (!IsYtdlpAvailable()) {
    const OembedMetadata preview = maybe_yt_preview();
    const bool ffmpeg_missing =
        !config_.allow_ffmpeg ||
        !overtone::core::IsExecutableAvailable(config_.ffmpeg_path);
    SendProviderImportError(
        client, 503, "Service Unavailable", "ytdlp_missing", info.provider,
        info.canonical_url, MissingYtdlpMessage(ffmpeg_missing), preview,
        SuggestedInstallCommand(), true, ffmpeg_missing);
    return;
  }
  if (import_busy_.exchange(true)) {
    SendJsonError(client, 409, "Conflict", "Another import is in progress");
    return;
  }
  ScopedFlagReset reset{import_busy_};
  BeginProgress("import", "Validating URL...");
  UpdateProgress(5, "Validating URL...");
  ScopeExit progress_guard{[this]() { EndProgress(); }};
  if (ToLowerAscii(req.Header("expect")) == "100-continue") {
    static constexpr char kCont[] = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!SendAll(client, kCont, sizeof(kCont) - 1)) return;
  }

  ScopedTempDir tmp_dir;
  tmp_dir.path =
      fs::temp_directory_path() / ("overtone_ytdlp_" + RandomHex32());
  std::error_code ec;
  fs::create_directories(tmp_dir.path, ec);
  if (ec) {
    SendJsonError(client, 500, "Internal Server Error",
                  "Failed to create temporary download directory");
    return;
  }

  UpdateProgress(10, "Downloading audio via yt-dlp...");

  const std::string out_tmpl = (tmp_dir.path / "input.%(ext)s").string();
  const std::string max_size_arg =
      std::to_string(std::max<std::uint64_t>(1, config_.max_upload_bytes));
  const int max_dur_sec =
      static_cast<int>(std::ceil(config_.max_audio_duration_sec));
  const std::string dur_filter = "duration <= " + std::to_string(max_dur_sec);
  std::vector<std::string> args = {
      "--ignore-config",
      "--encoding",
      "utf-8",
      "--no-playlist",
      "--no-exec",
      "--no-cache-dir",
      "--max-filesize",
      max_size_arg,
      "--match-filter",
      dur_filter,
      "--no-progress",
      "--print",
      "after_move:OVT_META:{\"track\":%(track)j,\"title\":%(title)j,"
      "\"artist\":%(artist)j,\"uploader\":%(uploader)j,"
      "\"album\":%(album)j,\"thumbnail\":%(thumbnail)j,"
      "\"webpage_url\":%(webpage_url)j}",
      "--socket-timeout",
      "15",
      "--retries",
      "1",
      "-f",
      "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
      "-o",
      out_tmpl,
  };
  const std::string ffmpeg_loc =
      ResolveYtdlpFfmpegLocation(config_.ffmpeg_path);
  if (!ffmpeg_loc.empty()) {
    args.push_back("--ffmpeg-location");
    args.push_back(ffmpeg_loc);
  }
  if (ProbeYtdlpJsRuntimes()) {
    const std::string js_rt = DetectAvailableJsRuntime();
    if (!js_rt.empty()) {
      args.insert(args.begin(), {"--js-runtimes", js_rt});
    }
  }
  args.push_back("--");
  args.push_back(info.canonical_url);
  const auto full_args = PrependYtdlpArgs(args);

  overtone::core::ProcessOptions popts;
  popts.timeout_ms = kYtdlpTimeoutMs;
  popts.max_stdout_bytes = 65536;
  popts.max_stderr_bytes = 8192;
  const auto proc =
      overtone::core::RunProcess(config_.ytdlp_path, full_args, popts);
  if (!proc.spawned) {
    const bool ffmpeg_missing =
        !config_.allow_ffmpeg ||
        !overtone::core::IsExecutableAvailable(config_.ffmpeg_path);
    SendProviderImportError(
        client, 503, "Service Unavailable", "ytdlp_missing", info.provider,
        info.canonical_url, MissingYtdlpMessage(ffmpeg_missing),
        maybe_yt_preview(), SuggestedInstallCommand(), true, ffmpeg_missing);
    return;
  }
  if (proc.timed_out) {
    SendProviderImportError(client, 504, "Gateway Timeout", "ytdlp_timeout",
                            info.provider, info.canonical_url,
                            "yt-dlp timed out", maybe_yt_preview());
    return;
  }
  if (proc.stdout_limit_exceeded) {
    SendProviderImportError(
        client, 502, "Bad Gateway", "ytdlp_error", info.provider,
        info.canonical_url, "yt-dlp metadata output exceeded safety limit",
        maybe_yt_preview());
    return;
  }
  const std::string stdout_str(proc.stdout_bytes.begin(),
                               proc.stdout_bytes.end());
  if (proc.exit_code != 0) {
    if (ContainsDurationFilterRejection(proc.stderr_text) ||
        ContainsDurationFilterRejection(stdout_str)) {
      SendProviderImportError(
          client, 422, "Unprocessable Entity", "duration_limit", info.provider,
          info.canonical_url,
          "Track exceeds the maximum allowed duration (" +
              std::to_string(max_dur_sec) + "s).",
          maybe_yt_preview());
      return;
    }
    const std::string detail = SanitizeShortStderr(proc.stderr_text);
    SendProviderImportError(
        client, 502, "Bad Gateway", "ytdlp_error", info.provider,
        info.canonical_url,
        detail.empty() ? "yt-dlp exited with an error"
                       : ("yt-dlp error: " + detail),
        maybe_yt_preview());
    return;
  }

  const std::string fallback_title = provider_label + " Import";
  std::string imported_title = fallback_title;
  TrackMeta imported_meta;
  imported_meta.provider = info.provider;
  if (IsSafeSourceUrl(info.canonical_url)) {
    imported_meta.source_url = info.canonical_url;
  }
  if (!stdout_str.empty()) {
    static constexpr std::string_view kMetaPrefix = "OVT_META:";
    const auto lines = SplitLinesAscii(stdout_str);
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
      if (it->size() <= kMetaPrefix.size() ||
          it->compare(0, kMetaPrefix.size(), kMetaPrefix) != 0) {
        continue;
      }
      JsonValue mdoc;
      std::string merr;
      if (!ParseJson(it->substr(kMetaPrefix.size()), &mdoc, &merr) ||
          !mdoc.IsObject()) {
        continue;
      }
      const std::string raw_title =
          SafeNonEmptyJsonString(&mdoc, "track",
                                 SafeJsonString(&mdoc, "title"));
      const std::string clean_title = SanitizeMetadataField(raw_title);
      if (!clean_title.empty()) {
        imported_title = clean_title;
      }
      const std::string raw_artist =
          SafeNonEmptyJsonString(&mdoc, "artist",
                                 SafeJsonString(&mdoc, "uploader"));
      const std::string clean_artist = SanitizeMetadataField(raw_artist);
      if (!clean_artist.empty()) {
        imported_meta.artist = clean_artist;
      }
      const std::string clean_album =
          SanitizeMetadataField(SafeJsonString(&mdoc, "album"));
      if (!clean_album.empty()) {
        imported_meta.album = clean_album;
      }
      const std::string raw_thumb =
          SanitizeMetadataField(SafeJsonString(&mdoc, "thumbnail"), 512u);
      if (IsSafeThumbnailUrl(raw_thumb)) {
        imported_meta.thumbnail_url = raw_thumb;
      }
      const std::string raw_page =
          SanitizeMetadataField(SafeJsonString(&mdoc, "webpage_url"), 1024u);
      if (IsSafeSourceUrl(raw_page)) {
        imported_meta.source_url = raw_page;
      }
      break;
    }
  }

  fs::path downloaded;
  std::error_code iter_ec;
  for (const auto& entry : fs::directory_iterator(tmp_dir.path, iter_ec)) {
    std::error_code f_ec;
    if (!entry.is_regular_file(f_ec) || f_ec) continue;
    const std::string ext = ToLowerAscii(entry.path().extension().string());
    if (ext == ".part" || ext == ".ytdl") continue;
    if (SanitizeAudioExtension(entry.path().string()) == ".bin") continue;
    const auto sz = entry.file_size(f_ec);
    if (!f_ec && sz <= config_.max_upload_bytes) {
      downloaded = entry.path();
      break;
    }
  }
  if (downloaded.empty()) {
    const bool dur_rejected = ContainsDurationFilterRejection(stdout_str) ||
                              ContainsDurationFilterRejection(proc.stderr_text);
    SendProviderImportError(
        client, 422, "Unprocessable Entity",
        dur_rejected ? "duration_limit" : "ytdlp_no_audio", info.provider,
        info.canonical_url,
        dur_rejected ? ("Track exceeds the maximum allowed duration (" +
                        std::to_string(max_dur_sec) + "s).")
                     : "No audio file produced within size/duration limit",
        maybe_yt_preview());
    return;
  }
  if (info.kind == UrlKind::kYouTubeVideo && config_.enable_spotify_oembed &&
      (imported_title == fallback_title || imported_meta.artist.empty() ||
       imported_meta.thumbnail_url.empty())) {
    const OembedMetadata preview = maybe_yt_preview();
    if (imported_title == fallback_title && !preview.title.empty()) {
      imported_title = preview.title;
    }
    if (imported_meta.artist.empty() && !preview.author_name.empty()) {
      imported_meta.artist = preview.author_name;
    }
    if (imported_meta.thumbnail_url.empty() && !preview.thumbnail_url.empty()) {
      imported_meta.thumbnail_url = preview.thumbnail_url;
    }
  }
  FinalizeImportedAudio(client, downloaded.string(), imported_title, instrument,
                        sep, tr, imported_meta);
}

std::string WebServer::BuildYtdlpProbeKey() const {
  std::string key =
      std::to_string(config_.ytdlp_path.size()) + ":" + config_.ytdlp_path;
  for (const auto& arg : config_.ytdlp_prefix_args) {
    key += "|" + std::to_string(arg.size()) + ":" + arg;
  }
  return key;
}

std::vector<std::string> WebServer::PrependYtdlpArgs(
    const std::vector<std::string>& args) const {
  if (config_.ytdlp_prefix_args.empty()) return args;
  std::vector<std::string> out;
  out.reserve(config_.ytdlp_prefix_args.size() + args.size());
  out.insert(out.end(), config_.ytdlp_prefix_args.begin(),
             config_.ytdlp_prefix_args.end());
  out.insert(out.end(), args.begin(), args.end());
  return out;
}

bool WebServer::IsYtdlpAvailable() const {
  if (!overtone::core::IsExecutableAvailable(config_.ytdlp_path)) {
    return false;
  }
  if (config_.ytdlp_prefix_args.empty()) {
    return true;
  }
  const std::string key = BuildYtdlpProbeKey();
  std::lock_guard<std::mutex> lock(ytdlp_probe_mutex_);
  if (ytdlp_version_probed_key_ == key) {
    return ytdlp_version_ok_;
  }
  overtone::core::ProcessOptions probe_opts;
  probe_opts.timeout_ms = 5000;
  probe_opts.max_stdout_bytes = 4096;
  probe_opts.max_stderr_bytes = 4096;
  const auto res = overtone::core::RunProcess(
      config_.ytdlp_path, PrependYtdlpArgs({"--version"}), probe_opts);
  ytdlp_version_probed_key_ = key;
  ytdlp_version_ok_ = res.spawned && !res.timed_out && res.exit_code == 0;
  return ytdlp_version_ok_;
}

bool WebServer::ProbeYtdlpJsRuntimes() {
  const std::string key = BuildYtdlpProbeKey();
  std::lock_guard<std::mutex> lock(ytdlp_probe_mutex_);
  if (ytdlp_js_probed_key_ == key) {
    return ytdlp_supports_js_runtimes_;
  }
  overtone::core::ProcessOptions probe_opts;
  probe_opts.timeout_ms = 5000;
  probe_opts.max_stdout_bytes = 131072;
  probe_opts.max_stderr_bytes = 8192;
  const auto help = overtone::core::RunProcess(
      config_.ytdlp_path, PrependYtdlpArgs({"--ignore-config", "--help"}),
      probe_opts);
  const std::string help_text(help.stdout_bytes.begin(),
                              help.stdout_bytes.end());
  ytdlp_js_probed_key_ = key;
  ytdlp_supports_js_runtimes_ =
      help.spawned && !help.timed_out && help.exit_code == 0 &&
      help_text.find("--js-runtimes") != std::string::npos;
  return ytdlp_supports_js_runtimes_;
}

void WebServer::HandleClient(ClientEntry* entry) {
  const SocketHandle client = entry->sock;
  struct ClientCleanup {
    ClientEntry* e;
    std::atomic<int>& active;
    std::mutex& mutex;
    ~ClientCleanup() {
      // Serialize the close with Stop's shutdown of outstanding clients.
      std::lock_guard<std::mutex> lock(mutex);
      CloseSocket(e->sock);
      e->sock = kInvalidSocket;
      active.fetch_sub(1);
      e->done.store(true);
    }
  } cleanup{entry, active_clients_, clients_mutex_};

  SetSocketSendTimeout(client, 5000);
  std::string raw;
  raw.reserve(4096);
  char buf[4096];
  std::size_t header_end = std::string::npos;

  while (running_.load() && raw.size() < kMaxHeaderBytes) {
    const std::size_t room =
        std::min(sizeof(buf), kMaxHeaderBytes - raw.size());
    bool timed_out = false;
    const int n = RecvSomeEx(client, buf, room, kHeaderTimeoutMs, &timed_out);
    if (n <= 0) break;
    raw.append(buf, static_cast<std::size_t>(n));
    header_end = raw.find("\r\n\r\n");
    if (header_end != std::string::npos) break;
  }
  if (header_end == std::string::npos) {
    if (raw.size() >= kMaxHeaderBytes) {
      SendJsonError(client, 431, "Request Header Fields Too Large",
                    "HTTP headers exceed limit");
    } else if (!raw.empty()) {
      SendJsonError(client, 400, "Bad Request", "Malformed HTTP request");
    }
    return;
  }

  HttpRequest req;
  if (!ParseRequestHeaders(raw.substr(0, header_end + 2), &req)) {
    SendJsonError(client, 400, "Bad Request", "Invalid HTTP headers");
    return;
  }
  if (!req.Header("transfer-encoding").empty()) {
    SendJsonError(client, 501, "Not Implemented",
                  "Transfer-Encoding is not supported");
    return;
  }

  const std::string cl_str = req.Header("content-length");
  std::uint64_t content_len = 0;
  if (!cl_str.empty() && !ParseUint64Strict(cl_str, &content_len)) {
    SendJsonError(client, 400, "Bad Request", "Invalid Content-Length");
    return;
  }
  const std::string initial_body = raw.substr(header_end + 4);

  if (req.method == "POST" && req.path == "/api/upload") {
    if (cl_str.empty()) {
      SendJsonError(client, 411, "Length Required",
                    "Content-Length is required");
      DrainAndHalfClose(client, 0);
    } else if (content_len > config_.max_upload_bytes) {
      SendJsonError(client, 413, "Payload Too Large",
                    "Upload exceeds 64 MB limit");
      const std::uint64_t unread =
          (content_len > initial_body.size())
              ? (content_len - initial_body.size())
              : 0;
      DrainAndHalfClose(client, unread);
    } else {
      HandleUpload(client, req, initial_body, content_len);
    }
    return;
  }

  if (content_len > kMaxJsonBodyBytes) {
    SendJsonError(client, 413, "Payload Too Large", "Request body too large");
    const std::uint64_t unread =
        (content_len > initial_body.size())
            ? (content_len - initial_body.size())
            : 0;
    DrainAndHalfClose(client, unread);
    return;
  }
  req.body = initial_body;
  if (req.body.size() < content_len) {
    if (!ReadExactBodyToString(client, content_len, &req.body,
                               kBodyIdleTimeoutMs)) {
      SendJsonError(client, 400, "Bad Request", "Truncated request body");
      DrainAndHalfClose(client, 0);
      return;
    }
  } else if (req.body.size() > content_len) {
    req.body.resize(static_cast<std::size_t>(content_len));
  }

  if ((req.method == "GET" || req.method == "HEAD") && req.path == "/") {
    const bool head_only = (req.method == "HEAD");
    if (!TryServeStaticDist(client, config_.web_dist_dir, "/", head_only)) {
      const std::string html = BuildIndexHtml();
      SendHttpRaw(client, 200, "OK", "text/html; charset=utf-8", html.data(),
                  html.size(), kIndexCspHeader, !head_only, "no-cache");
    }
  } else if ((req.method == "GET" || req.method == "HEAD") &&
             req.path.rfind("/api/", 0) != 0 &&
             TryServeStaticDist(client, config_.web_dist_dir, req.path,
                                req.method == "HEAD")) {
    // Served static asset from configured web_dist_dir.
  } else if (req.method == "GET" && req.path == "/api/status") {
    std::uint64_t rev = 0;
    std::string active_id;
    TrackMeta meta;
    auto analyzer = GetActiveAnalyzer(&rev, &active_id, &meta);
    std::string json;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      json = BuildStatusJson(rev, *analyzer, active_id, meta);
    }
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
  } else if (req.method == "GET" && req.path == "/api/tracks") {
    HandleTracksGet(client);
  } else if (req.method == "POST" && req.path == "/api/tracks/select") {
    HandleTracksSelect(client, req);
  } else if (req.method == "POST" && req.path == "/api/tracks/delete") {
    HandleTracksDelete(client, req);
  } else if (req.method == "GET" && req.path == "/api/progress") {
    const std::string json = BuildProgressJson();
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
  } else if (req.method == "GET" && req.path == "/api/waveform") {
    HandleWaveform(client);
  } else if (req.method == "POST" && req.path == "/api/tracks/spotify") {
    HandleSpotifyReference(client, req);
  } else if (req.method == "POST" && req.path == "/api/captions") {
    HandleTrackCaptions(client, req);
  } else if (req.method == "POST" && req.path == "/api/captions/youtube") {
    HandleYouTubeCaptions(client, req);
  } else if (req.method == "GET" && req.path == "/api/lyrics") {
    HandleLyricsGet(client);
  } else if (req.method == "POST" && req.path == "/api/lyrics") {
    HandleLyricsPost(client, req);
  } else if (req.method == "GET" && req.path == "/api/snapshot") {
    const std::string t_str = req.QueryParam("t");
    std::string json;
    if (!t_str.empty()) {
      double t_sec = 0.0;
      if (ParseStrictDouble(t_str, &t_sec)) {
        auto analyzer = GetActiveAnalyzer();
        std::lock_guard<std::mutex> alock(analyzer_mutex_);
        json = overtone::analysis::SnapshotToJson(
            analyzer->AnalyzeFrame(t_sec, 0));
      } else {
        json = CurrentSnapshotJson();
      }
    } else {
      json = CurrentSnapshotJson();
    }
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
  } else if ((req.method == "GET" || req.method == "HEAD") &&
             req.path == "/api/audio") {
    HandleAudioRequest(client, req, req.method == "HEAD");
  } else if (req.method == "GET" && req.path == "/api/score") {
    auto analyzer = GetActiveAnalyzer();
    std::string json;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      json = overtone::analysis::FullScoreToJson(*analyzer);
    }
    SendHttpString(client, 200, "OK", "application/json; charset=utf-8", json);
  } else if (req.method == "GET" && req.path == "/api/score.musicxml") {
    auto analyzer = GetActiveAnalyzer();
    std::string xml;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      xml = analyzer->musicxml();
    }
    SendHttpString(
        client, 200, "OK",
        "application/vnd.recordare.musicxml+xml; charset=utf-8", xml,
        "Content-Disposition: attachment; "
        "filename=\"overtone_score.musicxml\"\r\n");
  } else if (req.method == "GET" && req.path == "/api/score.mid") {
    auto analyzer = GetActiveAnalyzer();
    std::vector<std::uint8_t> midi;
    {
      std::lock_guard<std::mutex> alock(analyzer_mutex_);
      midi = analyzer->RenderMidiBytes();
    }
    SendHttpRaw(client, 200, "OK", "audio/midi", midi.data(), midi.size(),
                "Content-Disposition: attachment; "
                "filename=\"overtone_score.mid\"\r\n",
                true);
  } else if (req.method == "POST" && req.path == "/api/control") {
    std::string err;
    if (!CheckCsrfAndHost(req, &err)) {
      SendJsonError(client, 403, "Forbidden", err);
    } else if (!HandleControlPost(req.body, &err)) {
      SendJsonError(client, 400, "Bad Request", err);
    } else {
      SendHttpString(client, 200, "OK", "application/json", "{\"ok\":true}");
    }
  } else if (req.method == "POST" && req.path == "/api/notes") {
    HandleNotesEdit(client, req);
  } else if (req.method == "POST" && req.path == "/api/clear") {
    HandleClear(client, req);
  } else if (req.method == "POST" && req.path == "/api/reanalyze") {
    HandleReanalyze(client, req);
  } else if (req.method == "POST" && req.path == "/api/import-url") {
    HandleImportUrl(client, req);
  } else if (req.method == "GET" && req.path == "/api/stream") {
    if (active_sse_.fetch_add(1) >= kMaxSseClients) {
      active_sse_.fetch_sub(1);
      SendJsonError(client, 503, "Service Unavailable",
                    "Too many live stream clients");
      return;
    }
    struct SseGuard {
      std::atomic<int>& count;
      ~SseGuard() { count.fetch_sub(1); }
    } sse_guard{active_sse_};
    const std::string headers =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: keep-alive\r\n\r\n";
    if (SendAll(client, headers.data(), headers.size())) {
      const auto sleep_dur =
          std::chrono::milliseconds(1000 / config_.stream_fps);
      while (running_.load()) {
        const std::string ev = FormatSseEvent(CurrentSnapshotJson());
        if (!SendAll(client, ev.data(), ev.size())) break;
        std::this_thread::sleep_for(sleep_dur);
      }
    }
  } else {
    SendJsonError(client, 404, "Not Found", "Not Found");
  }
}

}  // namespace overtone::web_ui
