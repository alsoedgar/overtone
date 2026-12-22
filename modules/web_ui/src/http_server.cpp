#include "assets_html.h"
#include "overtone/web_ui/http_server.h"

#include "overtone/analysis/json_writer.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <sstream>
#include <vector>

namespace overtone::web_ui {
namespace {

constexpr int kMaxClients = 16;
constexpr std::size_t kMaxRequestBytes = 16384;

std::string ExtractJsonStringField(const std::string& body,
                                   const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const auto pos = body.find(needle);
  if (pos == std::string::npos) return {};
  const auto colon = body.find(':', pos + needle.size());
  if (colon == std::string::npos) return {};
  const auto q1 = body.find('"', colon + 1);
  if (q1 == std::string::npos) return {};
  const auto q2 = body.find('"', q1 + 1);
  if (q2 == std::string::npos) return {};
  return body.substr(q1 + 1, q2 - q1 - 1);
}

bool ExtractJsonNumberField(const std::string& body, const std::string& key,
                            double* out_value) {
  const std::string needle = "\"" + key + "\"";
  const auto pos = body.find(needle);
  if (pos == std::string::npos) return false;
  const auto colon = body.find(':', pos + needle.size());
  if (colon == std::string::npos) return false;
  std::size_t idx = colon + 1;
  while (idx < body.size() && (body[idx] == ' ' || body[idx] == '\t')) ++idx;
  char* end_ptr = nullptr;
  const double v = std::strtod(body.c_str() + idx, &end_ptr);
  if (end_ptr == body.c_str() + idx) return false;
  *out_value = v;
  return true;
}

std::string BuildHttpResponse(int status_code, const std::string& status_text,
                              const std::string& content_type,
                              const std::string& body,
                              const std::string& extra_headers = {}) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status_code << ' ' << status_text << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Cache-Control: no-store\r\n"
      << "Connection: close\r\n"
      << extra_headers << "\r\n"
      << body;
  return oss.str();
}

}  // namespace

bool ParseHttpRequest(const std::string& raw, HttpRequest* out_req) {
  if (!out_req) return false;
  const auto line_end = raw.find("\r\n");
  if (line_end == std::string::npos) return false;
  std::istringstream line(raw.substr(0, line_end));
  std::string version;
  if (!(line >> out_req->method >> out_req->path >> version)) return false;

  const auto qpos = out_req->path.find('?');
  if (qpos != std::string::npos) {
    out_req->path.resize(qpos);
  }
  const auto body_sep = raw.find("\r\n\r\n");
  if (body_sep != std::string::npos) {
    out_req->body = raw.substr(body_sep + 4);
  } else {
    out_req->body.clear();
  }
  return true;
}

std::string FormatSseEvent(const std::string& data,
                           const std::string& event_name) {
  std::string out;
  if (!event_name.empty()) {
    out += "event: " + event_name + "\n";
  }
  out += "data: " + data + "\n\n";
  return out;
}

WebServer::WebServer(const overtone::analysis::LiveAnalyzer& analyzer,
                     WebServerConfig config)
    : analyzer_(analyzer), config_(std::move(config)) {
  config_.stream_fps = std::clamp(config_.stream_fps, 2, 30);
  playing_ = config_.autoplay;
  latest_snapshot_json_ =
      overtone::analysis::SnapshotToJson(analyzer_.AnalyzeFrame(0.0, 0));
}

WebServer::~WebServer() { Stop(); }

bool WebServer::Start(std::string* out_error) {
  if (running_.load()) return true;
  if (!runtime_.ok()) {
    if (out_error) *out_error = "Socket runtime initialization failed";
    return false;
  }

  listen_sock_ = ListenLoopbackTcp(config_.host, config_.port, &bound_port_,
                                   out_error);
  if (listen_sock_ == kInvalidSocket) return false;

  running_.store(true);
  playback_thread_ = std::thread(&WebServer::PlaybackLoop, this);
  accept_thread_ = std::thread(&WebServer::AcceptLoop, this);
  return true;
}

void WebServer::Stop() {
  if (!running_.exchange(false)) return;
  if (listen_sock_ != kInvalidSocket) {
    CloseSocket(listen_sock_);
    listen_sock_ = kInvalidSocket;
  }
  if (accept_thread_.joinable()) accept_thread_.join();
  if (playback_thread_.joinable()) playback_thread_.join();

  for (int i = 0; i < 40 && active_clients_.load() > 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
}

std::string WebServer::url() const {
  const std::string host = config_.host.empty() ? "127.0.0.1" : config_.host;
  return "http://" + host + ":" + std::to_string(bound_port_) + "/";
}

std::string WebServer::CurrentSnapshotJson() {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return latest_snapshot_json_;
}

void WebServer::PlaybackLoop() {
  const auto interval = std::chrono::milliseconds(1000 / config_.stream_fps);
  auto last = std::chrono::steady_clock::now();
  const double duration = analyzer_.duration_sec();

  while (running_.load()) {
    std::this_thread::sleep_for(interval);
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - last).count();
    last = now;

    double cursor = 0.0;
    std::uint64_t idx = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (playing_ && duration > 0.0) {
        cursor_sec_ += dt * speed_;
        if (cursor_sec_ >= duration) {
          cursor_sec_ = config_.loop ? std::fmod(cursor_sec_, duration) : duration;
          if (!config_.loop) playing_ = false;
        }
      }
      cursor = cursor_sec_;
      idx = ++frame_index_;
    }

    std::string json =
        overtone::analysis::SnapshotToJson(analyzer_.AnalyzeFrame(cursor, idx));
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      latest_snapshot_json_ = std::move(json);
    }
  }
}

void WebServer::AcceptLoop() {
  while (running_.load()) {
    SocketHandle client = AcceptClient(listen_sock_, 100);
    if (client == kInvalidSocket) continue;
    if (active_clients_.load() >= kMaxClients) {
      const std::string busy =
          BuildHttpResponse(503, "Service Unavailable", "text/plain", "Busy\n");
      SendAll(client, busy.data(), busy.size());
      CloseSocket(client);
      continue;
    }
    active_clients_.fetch_add(1);
    std::thread(&WebServer::HandleClient, this, client).detach();
  }
}

void WebServer::HandleControlPost(const std::string& body) {
  const std::string action = ExtractJsonStringField(body, "action");
  double val = 0.0;
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (action == "toggle") {
    playing_ = !playing_;
  } else if (action == "play") {
    playing_ = true;
  } else if (action == "pause") {
    playing_ = false;
  } else if (action == "restart") {
    cursor_sec_ = 0.0;
    playing_ = true;
  } else if (action == "seek" && ExtractJsonNumberField(body, "time_sec", &val)) {
    cursor_sec_ = std::clamp(val, 0.0, analyzer_.duration_sec());
  } else if (action == "speed" && ExtractJsonNumberField(body, "value", &val)) {
    speed_ = std::clamp(val, 0.25, 3.0);
  }
}

void WebServer::HandleClient(SocketHandle client) {
  SetSocketSendTimeout(client, 2000);
  std::string raw;
  raw.reserve(2048);
  char buf[2048];
  while (raw.size() < kMaxRequestBytes) {
    const int n = RecvSome(client, buf, sizeof(buf), 1500);
    if (n <= 0) break;
    raw.append(buf, static_cast<std::size_t>(n));
    const auto header_end = raw.find("\r\n\r\n");
    if (header_end != std::string::npos) {
      const auto cl_pos = raw.find("Content-Length:");
      if (cl_pos == std::string::npos || cl_pos > header_end) break;
      const int content_len =
          std::max(0, std::atoi(raw.c_str() + cl_pos + 15));
      if (raw.size() >= header_end + 4 + static_cast<std::size_t>(content_len)) {
        break;
      }
    }
  }

  HttpRequest req;
  if (!ParseHttpRequest(raw, &req)) {
    const std::string bad =
        BuildHttpResponse(400, "Bad Request", "text/plain", "Bad Request\n");
    SendAll(client, bad.data(), bad.size());
    CloseSocket(client);
    active_clients_.fetch_sub(1);
    return;
  }

  if (req.method == "GET" && req.path == "/") {
    const std::string html = BuildIndexHtml();
    const std::string resp =
        BuildHttpResponse(200, "OK", "text/html; charset=utf-8", html);
    SendAll(client, resp.data(), resp.size());
  } else if (req.method == "GET" && req.path == "/api/snapshot") {
    const std::string resp = BuildHttpResponse(
        200, "OK", "application/json; charset=utf-8", CurrentSnapshotJson());
    SendAll(client, resp.data(), resp.size());
  } else if (req.method == "GET" && req.path == "/api/score.musicxml") {
    const std::string resp = BuildHttpResponse(
        200, "OK", "application/vnd.recordare.musicxml+xml; charset=utf-8",
        analyzer_.musicxml(),
        "Content-Disposition: attachment; filename=\"overtone_score.musicxml\"\r\n");
    SendAll(client, resp.data(), resp.size());
  } else if (req.method == "POST" && req.path == "/api/control") {
    HandleControlPost(req.body);
    const std::string resp =
        BuildHttpResponse(200, "OK", "application/json", "{\"ok\":true}");
    SendAll(client, resp.data(), resp.size());
  } else if (req.method == "GET" && req.path == "/api/stream") {
    const std::string headers =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: keep-alive\r\n\r\n";
    if (SendAll(client, headers.data(), headers.size())) {
      const auto sleep_dur = std::chrono::milliseconds(1000 / config_.stream_fps);
      while (running_.load()) {
        const std::string ev = FormatSseEvent(CurrentSnapshotJson());
        if (!SendAll(client, ev.data(), ev.size())) break;
        std::this_thread::sleep_for(sleep_dur);
      }
    }
  } else {
    const std::string nf =
        BuildHttpResponse(404, "Not Found", "text/plain", "Not Found\n");
    SendAll(client, nf.data(), nf.size());
  }

  CloseSocket(client);
  active_clients_.fetch_sub(1);
}

}  // namespace overtone::web_ui
