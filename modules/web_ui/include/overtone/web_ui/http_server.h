#ifndef OVT_WEB_UI_HTTP_SERVER_H_
#define OVT_WEB_UI_HTTP_SERVER_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "overtone/analysis/live_analyzer.h"
#include "overtone/web_ui/socket_platform.h"

namespace overtone::web_ui {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::unordered_map<std::string, std::string> headers;  // Lowercase keys.
  std::string body;

  std::string Header(const std::string& lower_key) const;
  std::string QueryParam(const std::string& key) const;
};

struct WebServerConfig {
  std::string host = "127.0.0.1";
  std::uint16_t port = 8765;
  int stream_fps = 15;
  bool autoplay = false;
  bool loop = true;
  bool allow_ffmpeg = true;
  std::string ffmpeg_path = "ffmpeg";
  bool allow_ytdlp = true;
  std::string ytdlp_path = "yt-dlp";
  std::vector<std::string> ytdlp_prefix_args;
  bool ytdlp_auto_detected = false;
  bool ffmpeg_auto_detected = false;
  bool allow_direct_url = true;
  bool enable_spotify_oembed = true;
  std::string curl_path = "curl";
  std::string default_unet_model;
  std::string default_cnn_model;
  std::string default_onnx_sep_model;
  std::string default_onnx_transcribe_model;
  std::uint64_t max_upload_bytes = 64ULL * 1024ULL * 1024ULL;
  double max_audio_duration_sec = 600.0;
  std::string web_dist_dir;
  std::string caption_python;
  std::string caption_script;
  std::string caption_model = "tiny.en";
};

struct ByteRange {
  bool has_range = false;
  bool satisfiable = true;
  std::uint64_t start = 0;
  std::uint64_t end = 0;
};

struct TrackMeta {
  std::string artist;
  std::string album;
  std::string thumbnail_url;
  std::string source_url;
  std::string spotify_url;
  std::string provider;
};

bool ParseHttpRequest(const std::string& raw, HttpRequest* out_req);
ByteRange ParseHttpByteRange(const std::string& range_header,
                             std::uint64_t total_len);
std::string FormatSseEvent(const std::string& data,
                           const std::string& event_name = {});
std::vector<overtone::analysis::LyricLine> ParseWebVttCues(
    const std::string& vtt_content);

class WebServer {
 public:
  explicit WebServer(const overtone::analysis::LiveAnalyzer& analyzer,
                     WebServerConfig config = {});
  explicit WebServer(std::shared_ptr<overtone::analysis::LiveAnalyzer> analyzer,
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
  static constexpr std::size_t kMaxLibraryTracks = 8;
  using WavBytesPtr = std::shared_ptr<const std::vector<std::uint8_t>>;
  struct TrackEntry {
    std::string id;
    std::shared_ptr<overtone::analysis::LiveAnalyzer> analyzer;
    std::vector<overtone::analysis::LyricLine> lyrics;
    TrackMeta meta;
  };
  struct ClientEntry {
    SocketHandle sock = kInvalidSocket;
    std::atomic<bool> done{false};
    std::thread thread;
  };
  struct JobProgress {
    bool active = false;
    int percent = 0;
    std::string stage;
    std::string kind;
    std::chrono::steady_clock::time_point started_at;
    std::uint64_t seq = 0;
  };

  void BeginProgress(const std::string& kind, const std::string& stage);
  void UpdateProgress(int percent, const std::string& stage);
  void EndProgress();
  std::string BuildProgressJson();
  void HandleTrackCaptions(SocketHandle client, const HttpRequest& req);
  void HandleYouTubeCaptions(SocketHandle client, const HttpRequest& req);
  void HandleSpotifyReference(SocketHandle client, const HttpRequest& req);
  void HandleWaveform(SocketHandle client);
  void HandleLyricsGet(SocketHandle client);
  void HandleLyricsPost(SocketHandle client, const HttpRequest& req);
  void HandleTracksGet(SocketHandle client);
  void HandleTracksSelect(SocketHandle client, const HttpRequest& req);
  void HandleTracksDelete(SocketHandle client, const HttpRequest& req);
  void RemoveActiveTrackAndRespond(SocketHandle client);

  void PlaybackLoop();
  void AcceptLoop();
  void ReapFinishedClientsLocked();
  void HandleClient(ClientEntry* entry);
  bool CheckCsrfAndHost(const HttpRequest& req, std::string* out_err) const;
  bool HandleControlPost(const std::string& body, std::string* out_err);
  void HandleAudioRequest(SocketHandle client, const HttpRequest& req,
                          bool head_only);
  void HandleUpload(SocketHandle client, const HttpRequest& req,
                    const std::string& initial_body,
                    std::uint64_t content_len);
  void HandleReanalyze(SocketHandle client, const HttpRequest& req);
  void HandleNotesEdit(SocketHandle client, const HttpRequest& req);
  void HandleClear(SocketHandle client, const HttpRequest& req);
  void HandleImportUrl(SocketHandle client, const HttpRequest& req);
  void HandleDirectAudioImport(SocketHandle client, const HttpRequest& req,
                               const std::string& url, const std::string& host,
                               const std::string& ext,
                               const std::string& instrument,
                               const std::string& sep, const std::string& tr);
  void FinalizeImportedAudio(SocketHandle client, const std::string& path,
                             const std::string& title,
                             const std::string& instrument,
                             const std::string& sep, const std::string& tr,
                             const TrackMeta& meta = {});

  std::shared_ptr<overtone::analysis::LiveAnalyzer> GetActiveAnalyzer(
      std::uint64_t* out_rev = nullptr, std::string* out_id = nullptr,
      TrackMeta* out_meta = nullptr);
  WavBytesPtr GetOrEncodeStemWav(const std::string& stem);
  std::uint64_t EstimateStemWavBytes(const std::string& stem,
                                     std::uint64_t* out_rev);
  std::string BuildStatusJson(
      std::uint64_t rev,
      const overtone::analysis::LiveAnalyzer& analyzer,
      const std::string& active_track_id, const TrackMeta& meta) const;
  std::string BuildTracksJson();
  std::string MakeUniqueTrackIdLocked() const;
  void AddOrReplaceTrack(
      std::shared_ptr<overtone::analysis::LiveAnalyzer> next,
      const TrackMeta& meta = {});
  void ReplaceSession(std::shared_ptr<overtone::analysis::LiveAnalyzer> next,
                      bool preserve_lyrics = false);
  std::string CurrentSnapshotJson();
  std::string DefaultSeparatorBackend() const;
  std::string DefaultTranscriberBackend() const;
  std::string ResolveModelPath(const std::string& backend,
                               bool is_separator) const;
  bool ValidatePipelineSelection(const std::string& instrument,
                                 const std::string& sep,
                                 const std::string& tr,
                                 std::string* out_err) const;
  bool IsYtdlpAvailable() const;
  std::string BuildYtdlpProbeKey() const;
  std::vector<std::string> PrependYtdlpArgs(
      const std::vector<std::string>& args) const;
  bool ProbeYtdlpJsRuntimes();

  WebServerConfig config_;
  SocketRuntime runtime_;
  SocketHandle listen_sock_ = kInvalidSocket;
  std::uint16_t bound_port_ = 0;

  std::atomic<bool> running_{false};
  std::atomic<int> active_clients_{0};
  std::atomic<int> active_sse_{0};
  std::atomic<bool> import_busy_{false};
  std::atomic<bool> captions_busy_{false};
  std::thread playback_thread_;
  std::thread accept_thread_;
  std::thread gpu_probe_thread_;
  mutable std::mutex gpu_mutex_;
  std::string gpu_device_name_;
  mutable std::mutex ytdlp_probe_mutex_;
  mutable std::string ytdlp_version_probed_key_;
  mutable bool ytdlp_version_ok_ = false;
  mutable std::string ytdlp_js_probed_key_;
  mutable bool ytdlp_supports_js_runtimes_ = false;
  std::mutex clients_mutex_;
  std::vector<std::unique_ptr<ClientEntry>> clients_;

  std::mutex state_mutex_;
  std::mutex analyzer_mutex_;
  std::mutex progress_mutex_;
  JobProgress progress_;
  std::shared_ptr<overtone::analysis::LiveAnalyzer> active_analyzer_;
  std::vector<TrackEntry> tracks_;
  std::string active_track_id_;
  TrackMeta active_meta_;
  std::uint64_t session_rev_ = 1;
  std::unordered_map<std::string, WavBytesPtr> stem_wav_cache_;
  std::vector<overtone::analysis::LyricLine> lyrics_;

  bool playing_ = false;
  double cursor_sec_ = 0.0;
  double speed_ = 1.0;
  std::uint64_t frame_index_ = 0;
  std::string latest_snapshot_json_;
};

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_HTTP_SERVER_H_
