#ifndef OVT_WEB_UI_HTTP_SERVER_H_
#define OVT_WEB_UI_HTTP_SERVER_H_

#include "overtone/analysis/live_analyzer.h"
#include "overtone/web_ui/socket_platform.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace overtone::web_ui {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

struct WebServerConfig {
  std::string host = "127.0.0.1";
  std::uint16_t port = 8765;
  int stream_fps = 15;
  bool autoplay = true;
  bool loop = true;
};

bool ParseHttpRequest(const std::string& raw, HttpRequest* out_req);
std::string FormatSseEvent(const std::string& data,
                           const std::string& event_name = {});

class WebServer {
 public:
  WebServer(const overtone::analysis::LiveAnalyzer& analyzer,
            WebServerConfig config = {});
  ~WebServer();

  WebServer(const WebServer&) = delete;
  WebServer& operator=(const WebServer&) = delete;

  bool Start(std::string* out_error = nullptr);
  void Stop();

  std::uint16_t bound_port() const { return bound_port_; }
  std::string url() const;
  bool running() const { return running_.load(); }

 private:
  void PlaybackLoop();
  void AcceptLoop();
  void HandleClient(SocketHandle client);
  void HandleControlPost(const std::string& body);
  std::string CurrentSnapshotJson();

  const overtone::analysis::LiveAnalyzer& analyzer_;
  WebServerConfig config_;
  SocketRuntime runtime_;
  SocketHandle listen_sock_ = kInvalidSocket;
  std::uint16_t bound_port_ = 0;

  std::atomic<bool> running_{false};
  std::atomic<int> active_clients_{0};
  std::thread playback_thread_;
  std::thread accept_thread_;

  std::mutex state_mutex_;
  bool playing_ = true;
  double cursor_sec_ = 0.0;
  double speed_ = 1.0;
  std::uint64_t frame_index_ = 0;
  std::string latest_snapshot_json_;
};

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_HTTP_SERVER_H_
