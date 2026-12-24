#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include "../src/json_parser.h"
#include "../src/url_guard.h"
#include "overtone/core/synth.h"
#include "overtone/core/wav.h"
#include "overtone/test/check.h"
#include "overtone/web_ui/http_server.h"

namespace {

std::string SendLoopbackRequest(std::uint16_t port,
                                const std::string& raw_req) {
  overtone::web_ui::SocketHandle sock =
      socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (sock == overtone::web_ui::kInvalidSocket) return {};
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    overtone::web_ui::CloseSocket(sock);
    return {};
  }
  overtone::web_ui::SendAll(sock, raw_req.data(), raw_req.size());

  std::string resp;
  char buf[4096];
  while (true) {
    const int n = overtone::web_ui::RecvSome(sock, buf, sizeof(buf), 1500);
    if (n <= 0) break;
    resp.append(buf, static_cast<std::size_t>(n));
  }
  overtone::web_ui::CloseSocket(sock);
  return resp;
}

std::string SendGet(std::uint16_t port, const std::string& path,
                    const std::string& extra_headers = {}) {
  return SendLoopbackRequest(
      port, "GET " + path +
                " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + extra_headers +
                "Connection: close\r\n\r\n");
}

std::string SendPost(std::uint16_t port, const std::string& path,
                     const std::string& body,
                     const std::string& content_type = "application/json",
                     bool csrf = true) {
  std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
  req += "Content-Type: " + content_type + "\r\n";
  if (csrf) req += "X-Overtone-Request: 1\r\n";
  req += "Content-Length: " + std::to_string(body.size()) +
         "\r\nConnection: close\r\n\r\n";
  req += body;
  return SendLoopbackRequest(port, req);
}

}  // namespace

OVT_TEST(ParseHttpRequestAndSseFormatting) {
  overtone::web_ui::HttpRequest req;
  OVT_EXPECT_TRUE(overtone::web_ui::ParseHttpRequest(
      "GET /api/snapshot?t=1 HTTP/1.1\r\nHost: localhost\r\n\r\n", &req));
  OVT_EXPECT_EQ(req.method, std::string("GET"));
  OVT_EXPECT_EQ(req.path, std::string("/api/snapshot"));
  OVT_EXPECT_EQ(req.QueryParam("t"), std::string("1"));

  const std::string sse =
      overtone::web_ui::FormatSseEvent("{\"a\":1}", "score");
  OVT_EXPECT_EQ(sse, std::string("event: score\ndata: {\"a\":1}\n\n"));
  const std::string multi_sse =
      overtone::web_ui::FormatSseEvent("l1\nl2\r\nl3");
  OVT_EXPECT_EQ(multi_sse, std::string("data: l1\ndata: l2\ndata: l3\n\n"));

  const auto r1 = overtone::web_ui::ParseHttpByteRange("bytes= 0 - 43", 100);
  OVT_EXPECT_TRUE(r1.has_range && r1.satisfiable);
  OVT_EXPECT_EQ(r1.start, std::uint64_t{0});
  OVT_EXPECT_EQ(r1.end, std::uint64_t{43});

  const auto r2 = overtone::web_ui::ParseHttpByteRange("bytes=100-120", 100);
  OVT_EXPECT_TRUE(r2.has_range && !r2.satisfiable);
}

OVT_TEST(JsonParserAndUrlGuardHardening) {
  overtone::web_ui::JsonValue doc;
  std::string err;
  OVT_EXPECT_TRUE(!overtone::web_ui::ParseJson("[1,]", &doc, &err));
  OVT_EXPECT_TRUE(!overtone::web_ui::ParseJson("{\"a\":1,}", &doc, &err));
  OVT_EXPECT_TRUE(
      !overtone::web_ui::ParseJson("{\"a\":1,\"a\":2}", &doc, &err));
  OVT_EXPECT_TRUE(!overtone::web_ui::ParseJson("[\"\x7f\"]", &doc, &err));

  const auto q = overtone::web_ui::ClassifySongInput("data: live session");
  OVT_EXPECT_TRUE(q.kind == overtone::web_ui::UrlKind::kSearchQuery);
  const auto bad = overtone::web_ui::ClassifySongInput("data:text/html,hi");
  OVT_EXPECT_TRUE(bad.kind == overtone::web_ui::UrlKind::kUnsupported);
  OVT_EXPECT_EQ(
      overtone::web_ui::SanitizeDisplayTitle("Track 1.0", "Fallback"),
      std::string("Track 1.0"));
  OVT_EXPECT_EQ(
      overtone::web_ui::SanitizeDisplayTitle("riff.wav", "Fallback"),
      std::string("riff"));
  OVT_EXPECT_EQ(
      overtone::web_ui::SanitizeMetadataField("AC/DC - Back in Black"),
      std::string("AC/DC - Back in Black"));
  OVT_EXPECT_EQ(
      overtone::web_ui::SanitizeMetadataField(
          "  AC/DC\r\n - Back\t in Black  "),
      std::string("AC/DC - Back in Black"));
  const auto sp = overtone::web_ui::ClassifySongInput(
      "https://open.spotify.com/intl-en-US/track/4uLU6hMCjMI75M1A2tKUQC");
  OVT_EXPECT_TRUE(sp.kind == overtone::web_ui::UrlKind::kSpotifyResource);
  const auto sp_upper = overtone::web_ui::ClassifySongInput(
      "SPOTIFY:TRACK:4uLU6hMCjMI75M1A2tKUQC");
  OVT_EXPECT_TRUE(sp_upper.kind == overtone::web_ui::UrlKind::kSpotifyResource);
  OVT_EXPECT_EQ(
      sp_upper.canonical_url,
      std::string("https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"));
  const auto sp_http = overtone::web_ui::ClassifySongInput(
      "http://open.spotify.com/Track/4uLU6hMCjMI75M1A2tKUQC?si=abc");
  OVT_EXPECT_TRUE(sp_http.kind == overtone::web_ui::UrlKind::kSpotifyResource);
  OVT_EXPECT_EQ(
      sp_http.canonical_url,
      std::string("https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"));
  const auto sp_noscheme = overtone::web_ui::ClassifySongInput(
      "open.spotify.com/embed/album/4uLU6hMCjMI75M1A2tKUQC");
  OVT_EXPECT_TRUE(sp_noscheme.kind ==
                  overtone::web_ui::UrlKind::kSpotifyResource);
  OVT_EXPECT_EQ(
      sp_noscheme.canonical_url,
      std::string("https://open.spotify.com/album/4uLU6hMCjMI75M1A2tKUQC"));
  const auto yt_noscheme1 =
      overtone::web_ui::ClassifySongInput("youtu.be/dQw4w9WgXcQ");
  OVT_EXPECT_TRUE(yt_noscheme1.kind ==
                  overtone::web_ui::UrlKind::kYouTubeVideo);
  OVT_EXPECT_EQ(yt_noscheme1.canonical_url,
                std::string("https://www.youtube.com/watch?v=dQw4w9WgXcQ"));
  const auto yt_noscheme2 = overtone::web_ui::ClassifySongInput(
      "www.youtube.com/watch?v=dQw4w9WgXcQ");
  OVT_EXPECT_TRUE(yt_noscheme2.kind ==
                  overtone::web_ui::UrlKind::kYouTubeVideo);
  OVT_EXPECT_EQ(yt_noscheme2.canonical_url,
                std::string("https://www.youtube.com/watch?v=dQw4w9WgXcQ"));
  const auto yt_nocookie = overtone::web_ui::ClassifySongInput(
      "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ");
  OVT_EXPECT_TRUE(yt_nocookie.kind ==
                  overtone::web_ui::UrlKind::kYouTubeVideo);
  OVT_EXPECT_EQ(yt_nocookie.canonical_url,
                std::string("https://www.youtube.com/watch?v=dQw4w9WgXcQ"));
  const auto yt_v = overtone::web_ui::ClassifySongInput(
      "https://www.youtube.com/v/dQw4w9WgXcQ");
  OVT_EXPECT_TRUE(yt_v.kind == overtone::web_ui::UrlKind::kYouTubeVideo);
  OVT_EXPECT_EQ(yt_v.canonical_url,
                std::string("https://www.youtube.com/watch?v=dQw4w9WgXcQ"));
  const auto yt_nocookie_v = overtone::web_ui::ClassifySongInput(
      "https://youtube-nocookie.com/v/dQw4w9WgXcQ");
  OVT_EXPECT_TRUE(yt_nocookie_v.kind ==
                  overtone::web_ui::UrlKind::kYouTubeVideo);
  OVT_EXPECT_EQ(yt_nocookie_v.canonical_url,
                std::string("https://www.youtube.com/watch?v=dQw4w9WgXcQ"));
}

OVT_TEST(MultiProviderClassificationAndSsrfGuards) {
  using overtone::web_ui::ClassifySongInput;
  using overtone::web_ui::IsBlockedHostLiteral;
  using overtone::web_ui::IsSafePublicHttpUrl;
  using overtone::web_ui::UrlKind;

  // SoundCloud.
  const auto sc = ClassifySongInput(
      "https://m.soundcloud.com/artist-one/cool-track?utm_source=web");
  OVT_EXPECT_TRUE(sc.kind == UrlKind::kSoundCloudResource);
  OVT_EXPECT_EQ(sc.provider, std::string("soundcloud"));
  OVT_EXPECT_EQ(sc.canonical_url,
                std::string("https://soundcloud.com/artist-one/cool-track"));
  const auto sc_set = ClassifySongInput(
      "https://soundcloud.com/artist-one/sets/live-ep");
  OVT_EXPECT_TRUE(sc_set.kind == UrlKind::kSoundCloudResource);
  const auto sc_short = ClassifySongInput("https://on.soundcloud.com/AbCd12");
  OVT_EXPECT_TRUE(sc_short.kind == UrlKind::kSoundCloudResource);
  OVT_EXPECT_TRUE(
      ClassifySongInput("https://soundcloud.com/discover").kind ==
      UrlKind::kUnsupported);

  // Bandcamp.
  const auto bc_track = ClassifySongInput(
      "https://indie-band.bandcamp.com/track/riff-one?from=search");
  OVT_EXPECT_TRUE(bc_track.kind == UrlKind::kBandcampResource);
  OVT_EXPECT_EQ(bc_track.provider, std::string("bandcamp"));
  OVT_EXPECT_EQ(bc_track.canonical_url,
                std::string("https://indie-band.bandcamp.com/track/riff-one"));
  OVT_EXPECT_TRUE(
      ClassifySongInput("https://indie-band.bandcamp.com/album/demo").kind ==
      UrlKind::kBandcampResource);
  OVT_EXPECT_TRUE(
      ClassifySongInput("https://www.bandcamp.com/track/riff").kind ==
      UrlKind::kUnsupported);
  OVT_EXPECT_TRUE(
      ClassifySongInput("https://bandcamp.com/track/riff").kind ==
      UrlKind::kUnsupported);

  // Vimeo.
  const auto vm = ClassifySongInput("https://vimeo.com/123456789/");
  OVT_EXPECT_TRUE(vm.kind == UrlKind::kVimeoVideo);
  OVT_EXPECT_EQ(vm.provider, std::string("vimeo"));
  OVT_EXPECT_EQ(vm.canonical_url, std::string("https://vimeo.com/123456789"));
  const auto vm_player =
      ClassifySongInput("https://player.vimeo.com/video/98765?h=abc");
  OVT_EXPECT_TRUE(vm_player.kind == UrlKind::kVimeoVideo);
  OVT_EXPECT_EQ(vm_player.canonical_url,
                std::string("https://vimeo.com/98765"));
  OVT_EXPECT_TRUE(
      ClassifySongInput("https://vimeo.com/channels/staffpicks").kind ==
      UrlKind::kUnsupported);

  // Direct public audio URLs (extension checked with query string stripped).
  const std::vector<std::string> valid_direct = {
      "https://cdn.example.com/a.wav",
      "http://cdn.example.com/a.mp3?token=abc#t=5",
      "https://cdn.example.com/a.FLAC",
      "https://cdn.example.com/a.ogg",
      "https://cdn.example.com/a.opus",
      "https://cdn.example.com/a.m4a",
      "https://cdn.example.com/a.webm?sig=xyz",
      "http://93.184.216.34/sample.mp3",
  };
  for (const auto& u : valid_direct) {
    const auto res = ClassifySongInput(u);
    OVT_EXPECT_TRUE(res.kind == UrlKind::kDirectAudioUrl);
    OVT_EXPECT_EQ(res.provider, std::string("direct"));
    OVT_EXPECT_TRUE(IsSafePublicHttpUrl(res.canonical_url));
  }
  OVT_EXPECT_TRUE(
      ClassifySongInput("https://cdn.example.com/a.mp4").kind ==
      UrlKind::kUnsupported);
  OVT_EXPECT_TRUE(
      ClassifySongInput("https://cdn.example.com/a.wav.html").kind ==
      UrlKind::kUnsupported);
  OVT_EXPECT_TRUE(
      ClassifySongInput("http://soundcloud.com/artist-one/cool-track").kind ==
      UrlKind::kUnsupported);

  // SSRF host and scheme rejections.
  const std::vector<std::string> blocked_urls = {
      "http://localhost/a.wav",
      "https://sub.localhost/a.mp3",
      "http://127.0.0.1/a.wav",
      "http://10.0.0.1/a.mp3",
      "http://169.254.169.254/a.wav",
      "http://192.168.1.5/a.flac",
      "http://172.16.0.1/a.ogg",
      "http://0.0.0.0/a.wav",
      "http://224.0.0.1/a.wav",
      "http://100.64.0.1/a.wav",
      "http://[::1]/a.wav",
      "http://[fc00::1]/a.wav",
      "http://[fe80::1]/a.wav",
      "http://[::]/a.wav",
      "http://[::ffff:127.0.0.1]/a.wav",
      "http://user:pass@example.com/a.mp3",
      "http://2130706433/a.wav",
      "http://0x7f000001/a.wav",
      "http://0177.0.0.1/a.wav",
      "http://127.1/a.wav",
      "http://example.com:8080/a.wav",
      "ftp://example.com/a.wav",
      "file:///tmp/a.wav",
      "javascript:alert(1)",
  };
  for (const auto& u : blocked_urls) {
    OVT_EXPECT_TRUE(ClassifySongInput(u).kind == UrlKind::kUnsupported);
    OVT_EXPECT_TRUE(!IsSafePublicHttpUrl(u));
  }
  OVT_EXPECT_TRUE(IsBlockedHostLiteral("localhost"));
  OVT_EXPECT_TRUE(IsBlockedHostLiteral("2130706433"));
  OVT_EXPECT_TRUE(IsBlockedHostLiteral("[::1]"));
  OVT_EXPECT_TRUE(!IsBlockedHostLiteral("cdn.example.com"));
}

OVT_TEST(WebServerServesStaticDistMimeCacheAndTraversalGuards) {
  namespace fs = std::filesystem;
  struct DirGuard {
    fs::path dir;
    ~DirGuard() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  };
  const fs::path base = fs::temp_directory_path() / "ovt_web_ui_static_test";
  std::error_code ec;
  fs::remove_all(base, ec);
  DirGuard guard{base};
  const fs::path dist = base / "dist";
  fs::create_directories(dist / "assets", ec);
  OVT_EXPECT_TRUE(!ec);

  auto write_file = [](const fs::path& p, const std::string& data) {
    std::ofstream out(p, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
  };
  write_file(base / "secret.txt", "TOP_SECRET");
  write_file(dist / "index.html", "<!doctype html><title>Static</title>");
  write_file(dist / "assets" / "app-abc123.css", "body{color:#fff}");
  write_file(dist / "assets" / "app-abc123.mjs", "export const ok = 1;");
  write_file(dist / "assets" / "icon.webp", "RIFFWEBP");
  write_file(dist / "assets" / "app.js.map", "{\"version\":3}");

  const auto audio = overtone::core::SynthNotes(
      {{0.0, 0.5, 60, 0.3f, 3}}, 16000, 0.5);
  overtone::analysis::LiveAnalyzerConfig acfg;
  acfg.track_title = "Static Test";
  auto analyzer =
      std::make_shared<overtone::analysis::LiveAnalyzer>(audio, acfg);

  overtone::web_ui::WebServerConfig wcfg;
  wcfg.host = "127.0.0.1";
  wcfg.port = 0;
  wcfg.web_dist_dir = dist.string();
  wcfg.enable_spotify_oembed = false;
  overtone::web_ui::WebServer server(analyzer, wcfg);
  std::string err;
  OVT_EXPECT_TRUE(server.Start(&err));
  const std::uint16_t port = server.bound_port();

  const std::string idx = SendGet(port, "/");
  OVT_EXPECT_TRUE(idx.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("Content-Type: text/html; charset=utf-8") != std::string::npos);
  OVT_EXPECT_TRUE(idx.find("Cache-Control: no-cache") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("style-src 'self' 'unsafe-inline'") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("font-src 'self' data:") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://i.scdn.co") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://mosaic.scdn.co") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://img.youtube.com") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://i.ytimg.com") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://yt3.ggpht.com") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://i1.sndcdn.com") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://f4.bcbits.com") != std::string::npos);
  OVT_EXPECT_TRUE(
      idx.find("https://i.vimeocdn.com") != std::string::npos);
  OVT_EXPECT_TRUE(idx.find("connect-src 'self'") != std::string::npos);

  const std::string css = SendGet(port, "/assets/app-abc123.css");
  OVT_EXPECT_TRUE(css.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(
      css.find("Content-Type: text/css; charset=utf-8") != std::string::npos);
  OVT_EXPECT_TRUE(
      css.find("Cache-Control: public, max-age=31536000, immutable") !=
      std::string::npos);
  OVT_EXPECT_TRUE(css.find("body{color:#fff}") != std::string::npos);

  const std::string mjs = SendGet(port, "/assets/app-abc123.mjs");
  OVT_EXPECT_TRUE(
      mjs.find("Content-Type: application/javascript; charset=utf-8") !=
      std::string::npos);

  const std::string webp = SendGet(port, "/assets/icon.webp");
  OVT_EXPECT_TRUE(webp.find("Content-Type: image/webp") != std::string::npos);

  const std::string map = SendGet(port, "/assets/app.js.map");
  OVT_EXPECT_TRUE(
      map.find("Content-Type: application/json; charset=utf-8") !=
      std::string::npos);

  const std::string head_css = SendLoopbackRequest(
      port,
      "HEAD /assets/app-abc123.css HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Connection: close\r\n\r\n");
  OVT_EXPECT_TRUE(head_css.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(head_css.find("Content-Length: 16\r\n") != std::string::npos);
  const auto sep = head_css.find("\r\n\r\n");
  OVT_EXPECT_TRUE(sep != std::string::npos && sep + 4 == head_css.size());

  OVT_EXPECT_TRUE(
      SendGet(port, "/../secret.txt").find("404 Not Found") !=
      std::string::npos);
  OVT_EXPECT_TRUE(
      SendGet(port, "/%2e%2e/secret.txt").find("404 Not Found") !=
      std::string::npos);
  OVT_EXPECT_TRUE(
      SendGet(port, "/assets/../../secret.txt").find("404 Not Found") !=
      std::string::npos);
  OVT_EXPECT_TRUE(
      SendGet(port, "/..%2fsecret.txt").find("404 Not Found") !=
      std::string::npos);

  server.Stop();
}

OVT_TEST(WebServerServesAudioRangeUploadEditAndUrlGuards) {
  const auto audio = overtone::core::SynthNotes(
      {{0.0, 0.8, 60, 0.4f, 3},
       {0.0, 0.8, 64, 0.4f, 3},
       {0.0, 0.8, 67, 0.4f, 3}},
      16000, 1.0);
  overtone::analysis::LiveAnalyzerConfig acfg;
  acfg.track_title = "Loopback Test";
  auto analyzer =
      std::make_shared<overtone::analysis::LiveAnalyzer>(audio, acfg);

  OVT_EXPECT_TRUE(overtone::web_ui::WebServerConfig{}.allow_ytdlp);

  overtone::web_ui::WebServerConfig wcfg;
  wcfg.host = "127.0.0.1";
  wcfg.port = 0;
  wcfg.stream_fps = 10;
  wcfg.allow_ytdlp = false;
  wcfg.enable_spotify_oembed = false;
  overtone::web_ui::WebServer server(analyzer, wcfg);
  std::string err;
  OVT_EXPECT_TRUE(server.Start(&err));
  const std::uint16_t port = server.bound_port();
  OVT_EXPECT_TRUE(port > 0);

  const std::string html = SendGet(port, "/");
  OVT_EXPECT_TRUE(html.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(html.find("Content-Security-Policy:") != std::string::npos);
  OVT_EXPECT_TRUE(html.find("OVERTONE") != std::string::npos);

  const std::string status = SendGet(port, "/api/status");
  OVT_EXPECT_TRUE(status.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"track_title\":\"Loopback Test\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"curl_available\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"onnx_available\":false") != std::string::npos);
#ifdef OVT_USE_ONNXRUNTIME
  OVT_EXPECT_TRUE(status.find("\"onnx_compiled\":true") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"onnx_providers\":[\"") != std::string::npos);
#else
  OVT_EXPECT_TRUE(status.find("\"onnx_compiled\":false") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"onnx_providers\":[]") != std::string::npos);
#endif
  OVT_EXPECT_TRUE(
      status.find("\"onnx_sep_model_found\":false") != std::string::npos);
  OVT_EXPECT_TRUE(
      status.find("\"onnx_vocal_model_found\":false") != std::string::npos);
  OVT_EXPECT_TRUE(
      status.find("\"vocal_specialist_active\":false") != std::string::npos);
  OVT_EXPECT_TRUE(
      status.find("\"onnx_transcribe_model_found\":false") !=
      std::string::npos);
  OVT_EXPECT_TRUE(
      status.find("\"onnx_sep_available\":false") != std::string::npos);
  OVT_EXPECT_TRUE(
      status.find("\"onnx_transcribe_available\":false") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"onnx_provider\":\"none\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"onnx_candidate_provider\":") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"onnx_cpu_forced\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"separator_provider\":\"CPU\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"transcriber_provider\":\"CPU\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"onnx_gpu_available\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"supported_providers\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"active_track_id\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"gpu_device_name\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"detected_stems\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"stem_presence\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"stem_confidence\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"pipeline_info\":") != std::string::npos);
  {
    const auto body_pos = status.find("\r\n\r\n");
    OVT_EXPECT_TRUE(body_pos != std::string::npos);
    overtone::web_ui::JsonValue sdoc;
    std::string serr;
    OVT_EXPECT_TRUE(overtone::web_ui::ParseJson(
        status.substr(body_pos + 4), &sdoc, &serr));
    const auto* pipe = sdoc.Find("pipeline_info");
    OVT_EXPECT_TRUE(pipe && pipe->IsObject());
    OVT_EXPECT_TRUE(pipe->Find("provider") != nullptr &&
                    pipe->Find("provider")->IsString());
    OVT_EXPECT_TRUE(pipe->Find("gpu_device_name") != nullptr &&
                    pipe->Find("gpu_device_name")->IsString());
    const auto* pres = sdoc.Find("stem_presence");
    const auto* conf = sdoc.Find("stem_confidence");
    OVT_EXPECT_TRUE(pres && pres->IsObject());
    OVT_EXPECT_TRUE(conf && conf->IsObject());
    OVT_EXPECT_EQ(conf->obj_val.size(), pres->obj_val.size());
    for (const auto& [name, val] : conf->obj_val) {
      OVT_EXPECT_TRUE(val.IsNumber() && val.num_val >= 0.0 &&
                      val.num_val <= 1.0);
    }
    const auto* vocal_found = sdoc.Find("onnx_vocal_model_found");
    const auto* vocal_active = sdoc.Find("vocal_specialist_active");
    OVT_EXPECT_TRUE(vocal_found && vocal_found->IsBool() &&
                    !vocal_found->bool_val);
    OVT_EXPECT_TRUE(vocal_active && vocal_active->IsBool() &&
                    !vocal_active->bool_val);
  }
  OVT_EXPECT_TRUE(status.find("\"album\":") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"separator\":\"hpss\"") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"transcriber\":\"poly\"") != std::string::npos);

  OVT_EXPECT_TRUE(status.find("\"auto_detected_ytdlp\":false") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"auto_detected_ffmpeg\":false") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(
      html.find("frame-src https://open.spotify.com "
                "https://accounts.spotify.com") != std::string::npos);
  const std::string link_body =
      R"({"session_rev":1,"url":"spotify:track:4uLU6hMCjMI75M1A2tKUQC"})";
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/tracks/spotify", link_body).find("200 OK") !=
      std::string::npos);
  OVT_EXPECT_TRUE(SendGet(port, "/api/status").find("4uLU6hMCjMI75M1A2tKUQC") !=
                  std::string::npos);
  const std::string bad_link =
      R"({"session_rev":1,"url":"https://example.org/a.wav"})";
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/tracks/spotify", bad_link).find("400 Bad Request") !=
      std::string::npos);
  const auto overview = SendGet(port, "/api/waveform");
  OVT_EXPECT_TRUE(overview.find("\"peaks\":[") != std::string::npos);
  OVT_EXPECT_TRUE(status.find("\"caption_english_only\":true") !=
                  std::string::npos);
  const std::string bad_language =
      R"({"session_rev":1,"stem":"mix","language":"invalid"})";
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/captions", bad_language).find("400 Bad Request") !=
      std::string::npos);
  const std::string bad_stem =
      R"({"session_rev":1,"stem":"other","language":"en"})";
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/captions", bad_stem).find("400 Bad Request") !=
      std::string::npos);
  const std::string caption_body =
      R"({"session_rev":1,"stem":"mix","language":"en"})";
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/captions", caption_body).find("503 Unavailable") !=
      std::string::npos);
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/captions", caption_body, "application/json", false)
          .find("403 Forbidden") != std::string::npos);
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/captions", "{}").find("400 Bad Request") !=
      std::string::npos);
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/captions/youtube", "{}", "application/json", false)
          .find("403 Forbidden") != std::string::npos);
  OVT_EXPECT_TRUE(
      SendPost(port, "/api/captions/youtube",
               R"({"url":"https://youtu.be/dQw4w9WgXcQ"})")
          .find("403 Forbidden") != std::string::npos);
  const std::string stale = R"({"session_rev":0,"lines":[]})";
  OVT_EXPECT_TRUE(SendPost(port, "/api/lyrics", stale).find("409 Conflict") !=
                  std::string::npos);

  const std::string tracks_init = SendGet(port, "/api/tracks");
  OVT_EXPECT_TRUE(tracks_init.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(tracks_init.find("\"Loopback Test\"") != std::string::npos);
  std::string track1_id;
  {
    const auto body_pos = tracks_init.find("\r\n\r\n");
    OVT_EXPECT_TRUE(body_pos != std::string::npos);
    overtone::web_ui::JsonValue tdoc;
    std::string terr;
    OVT_EXPECT_TRUE(overtone::web_ui::ParseJson(
        tracks_init.substr(body_pos + 4), &tdoc, &terr));
    const auto* active_v = tdoc.Find("active_id");
    OVT_EXPECT_TRUE(active_v && active_v->IsString() &&
                    !active_v->str_val.empty());
    track1_id = active_v->str_val;
    const auto* arr_v = tdoc.Find("tracks");
    OVT_EXPECT_TRUE(arr_v && arr_v->IsArray() && arr_v->arr_val.size() == 1);
  }

  const std::string prog = SendGet(port, "/api/progress");
  OVT_EXPECT_TRUE(prog.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(prog.find("\"percent\":") != std::string::npos);
  OVT_EXPECT_TRUE(prog.find("\"active\":") != std::string::npos);
  OVT_EXPECT_TRUE(prog.find("\"stage\":") != std::string::npos);

  const std::string snap = SendGet(port, "/api/snapshot?t=0.25");
  OVT_EXPECT_TRUE(snap.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(snap.find("\"track_title\":\"Loopback Test\"") !=
                  std::string::npos);

  const std::string score = SendGet(port, "/api/score");
  OVT_EXPECT_TRUE(score.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(score.find("\"tab_notes\":") != std::string::npos);
  OVT_EXPECT_TRUE(score.find("\"stem_presence\":") != std::string::npos);
  OVT_EXPECT_TRUE(score.find("\"detected_stems\":") != std::string::npos);
  OVT_EXPECT_TRUE(score.find("\"pipeline_info\":") != std::string::npos);
  OVT_EXPECT_TRUE(score.find("\"separator_provider\":\"CPU\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(score.find("\"transcriber_provider\":\"CPU\"") !=
                  std::string::npos);

  const std::string xml = SendGet(port, "/api/score.musicxml");
  OVT_EXPECT_TRUE(xml.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("version=\"4.0\"") != std::string::npos);

  const std::string mid = SendGet(port, "/api/score.mid");
  OVT_EXPECT_TRUE(mid.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(mid.find("MThd") != std::string::npos);

  // Audio playback with HTTP Range 206 and 416.
  const std::string partial =
      SendGet(port, "/api/audio?stem=mix", "Range: bytes=0-43\r\n");
  OVT_EXPECT_TRUE(partial.find("206 Partial Content") != std::string::npos);
  OVT_EXPECT_TRUE(partial.find("RIFF") != std::string::npos);
  const std::string vocals =
      SendGet(port, "/api/audio?stem=vocals", "Range: bytes=0-11\r\n");
  OVT_EXPECT_TRUE(vocals.find("206 Partial Content") != std::string::npos);
  const std::string bad_range =
      SendGet(port, "/api/audio?stem=mix", "Range: bytes=99999999-\r\n");
  OVT_EXPECT_TRUE(bad_range.find("416 Range Not Satisfiable") !=
                  std::string::npos);

  // HEAD + ETag 304 check.
  const std::string head_resp = SendLoopbackRequest(
      port,
      "HEAD /api/audio?stem=mix HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Connection: close\r\n\r\n");
  OVT_EXPECT_TRUE(head_resp.find("200 OK") != std::string::npos);
  const std::string not_mod =
      SendGet(port, "/api/audio?stem=mix", "If-None-Match: \"1-mix\"\r\n");
  OVT_EXPECT_TRUE(not_mod.find("304 Not Modified") != std::string::npos);

  // Uncached and cached ranges must match the same bytes of the full file.
  const auto audio_body = [](const std::string& response) {
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  const auto pcm_window = SendGet(port, "/api/audio?stem=mix&g=1",
                                  "Range: bytes=45-118\r\n");
  const auto range_head = SendLoopbackRequest(
      port, "HEAD /api/audio?stem=mix&g=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Range: bytes=45-118\r\nConnection: close\r\n\r\n");
  OVT_EXPECT_TRUE(range_head.find("206 Partial Content") != std::string::npos);
  OVT_EXPECT_TRUE(range_head.find("Content-Length: 74") != std::string::npos);
  OVT_EXPECT_TRUE(audio_body(range_head).empty());
  const auto whole = SendGet(port, "/api/audio?stem=mix&g=1",
                             "Range: bytes=0-43\r\nIf-Range: \"old\"\r\n");
  OVT_EXPECT_TRUE(whole.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(audio_body(whole).size() >= 119);
  OVT_EXPECT_TRUE(audio_body(pcm_window) == audio_body(whole).substr(45, 74));
  const auto cached = SendGet(port, "/api/audio?stem=mix&g=1",
                              "Range: bytes=45-118\r\n");
  OVT_EXPECT_TRUE(audio_body(cached) == audio_body(pcm_window));
  const auto old_track = SendGet(port, "/api/audio?stem=mix&g=0",
                                 "Range: bytes=0-43\r\n");
  OVT_EXPECT_TRUE(old_track.find("409 Conflict") != std::string::npos);
  OVT_EXPECT_TRUE(audio_body(old_track).empty());

  // Control CSRF + validation.
  const std::string ctrl_csrf = SendPost(
      port, "/api/control", "{\"action\":\"pause\"}", "text/plain", false);
  OVT_EXPECT_TRUE(ctrl_csrf.find("403 Forbidden") != std::string::npos);
  const std::string ctrl_bad = SendPost(
      port, "/api/control", "{\"action\":\"bogus\"}");
  OVT_EXPECT_TRUE(ctrl_bad.find("400 Bad Request") != std::string::npos);
  const std::string ctrl_ok = SendPost(
      port, "/api/control", "{\"action\":\"pause\"}");
  OVT_EXPECT_TRUE(ctrl_ok.find("200 OK") != std::string::npos);

  // Overflow tick rejected safely without UB.
  const std::string overflow_body =
      "{\"resolve_tab\":false,\"tab_notes\":[{\"string_number\":1,\"fret\":5,"
      "\"tick\":1e20,\"duration_ticks\":4,\"velocity\":0.9}]}";
  const std::string overflow_resp = SendPost(port, "/api/notes", overflow_body);
  OVT_EXPECT_TRUE(overflow_resp.find("400 Bad Request") != std::string::npos);

  // CSRF check + WAV upload roundtrip.
  const auto wav_bytes = overtone::core::EncodeWavPcm16(audio);
  const std::string wav_body(reinterpret_cast<const char*>(wav_bytes.data()),
                             wav_bytes.size());
  const std::string denied =
      SendPost(port, "/api/upload?filename=test.wav", wav_body, "audio/wav",
               false);
  OVT_EXPECT_TRUE(denied.find("403 Forbidden") != std::string::npos);

  const std::string uploaded =
      SendPost(port,
               "/api/upload?filename=my_riff.wav&instrument=guitar&sep=hpss"
               "&transcribe=poly",
               wav_body, "application/octet-stream", true);
  OVT_EXPECT_TRUE(uploaded.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(uploaded.find("\"track_title\":\"my_riff\"") !=
                  std::string::npos);
  std::string track2_id;
  {
    const std::string tracks_after = SendGet(port, "/api/tracks");
    OVT_EXPECT_TRUE(tracks_after.find("200 OK") != std::string::npos);
    const auto body_pos = tracks_after.find("\r\n\r\n");
    OVT_EXPECT_TRUE(body_pos != std::string::npos);
    overtone::web_ui::JsonValue tdoc;
    std::string terr;
    OVT_EXPECT_TRUE(overtone::web_ui::ParseJson(
        tracks_after.substr(body_pos + 4), &tdoc, &terr));
    const auto* active_v = tdoc.Find("active_id");
    OVT_EXPECT_TRUE(active_v && active_v->IsString() &&
                    !active_v->str_val.empty());
    track2_id = active_v->str_val;
    OVT_EXPECT_TRUE(track2_id != track1_id);
    const auto* arr_v = tdoc.Find("tracks");
    OVT_EXPECT_TRUE(arr_v && arr_v->IsArray() && arr_v->arr_val.size() >= 2);
  }

  // Edit notes -> updated MusicXML & MIDI.
  const std::string edit_body =
      "{\"resolve_tab\":false,\"tab_notes\":[{\"string_number\":1,\"fret\":5,"
      "\"tick\":0,\"duration_ticks\":4,\"velocity\":0.9}]}";
  const std::string edited = SendPost(port, "/api/notes", edit_body);
  OVT_EXPECT_TRUE(edited.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(edited.find("\"fret\":5") != std::string::npos);
  const std::string edited_xml = SendGet(port, "/api/score.musicxml");
  OVT_EXPECT_TRUE(edited_xml.find("<fret>5</fret>") != std::string::npos);

  // Spotify is a reference player and does not import audio.
  const std::string srch = SendPost(port, "/api/import-url",
                                    "{\"input\":\"Clair de Lune\"}");
  OVT_EXPECT_TRUE(srch.find("\"kind\":\"search_links\"") != std::string::npos);
  OVT_EXPECT_TRUE(srch.find("\"supports_live_tab_capture\":true") !=
                  std::string::npos);
  const std::string spot = SendPost(port, "/api/import-url",
      "{\"input\":"
      "\"https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC\"}");
  OVT_EXPECT_TRUE(spot.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(spot.find("spotify_player") != std::string::npos);
  OVT_EXPECT_TRUE(spot.find("session_rev") == std::string::npos);
  OVT_EXPECT_TRUE(spot.find("Capture Tab Audio") == std::string::npos);
  const auto uri = overtone::web_ui::ClassifySongInput(
      "spotify:track:4uLU6hMCjMI75M1A2tKUQC");
  OVT_EXPECT_TRUE(uri.canonical_url ==
                  "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC");
  const auto embed = overtone::web_ui::ClassifySongInput(
      "https://open.spotify.com/embed/track/4uLU6hMCjMI75M1A2tKUQC?si=abc");
  OVT_EXPECT_TRUE(uri.canonical_url == embed.canonical_url);
  const std::string yt = SendPost(port, "/api/import-url",
      "{\"input\":\"https://youtu.be/dQw4w9WgXcQ\",\"confirm_rights\":true}");
  OVT_EXPECT_TRUE(yt.find("ytdlp_disabled") != std::string::npos);
  OVT_EXPECT_TRUE(yt.find("\"error\":") != std::string::npos);
  OVT_EXPECT_TRUE(yt.find("\"supports_live_tab_capture\":true") !=
                  std::string::npos);
  const std::string sc = SendPost(
      port, "/api/import-url",
      "{\"input\":\"https://soundcloud.com/artist-one/cool-track\","
      "\"confirm_rights\":true}");
  OVT_EXPECT_TRUE(sc.find("ytdlp_disabled") != std::string::npos);
  const std::string direct_no_rights = SendPost(
      port, "/api/import-url",
      "{\"input\":\"https://cdn.example.com/sample.wav\"}");
  OVT_EXPECT_TRUE(direct_no_rights.find("permission_required") !=
                  std::string::npos);
  const std::string ssrf = SendPost(port, "/api/import-url",
      "{\"input\":\"http://127.0.0.1:8080/secret\"}");
  OVT_EXPECT_TRUE(ssrf.find("400 Bad Request") != std::string::npos);

  // Pipeline selection normalization and per-field errors on /api/import-url.
  const std::string imp_empty = SendPost(
      port, "/api/import-url",
      "{\"input\":\"https://youtu.be/dQw4w9WgXcQ\",\"confirm_rights\":true,"
      "\"instrument\":\"\",\"separator\":\"\",\"transcriber\":\"\"}");
  OVT_EXPECT_TRUE(imp_empty.find("Invalid pipeline selection") ==
                  std::string::npos);
  OVT_EXPECT_TRUE(imp_empty.find("ytdlp_disabled") != std::string::npos);

  const std::string imp_case = SendPost(
      port, "/api/import-url",
      "{\"input\":\"https://youtu.be/dQw4w9WgXcQ\",\"confirm_rights\":true,"
      "\"instrument\":\"  PIANO \",\"separator\":\" HPSS \","
      "\"transcriber\":\" POLY \"}");
  OVT_EXPECT_TRUE(imp_case.find("Invalid pipeline selection") ==
                  std::string::npos);
  OVT_EXPECT_TRUE(imp_case.find("ytdlp_disabled") != std::string::npos);

  const std::string imp_vocals = SendPost(
      port, "/api/import-url",
      "{\"input\":\"https://youtu.be/dQw4w9WgXcQ\",\"confirm_rights\":true,"
      "\"instrument\":\"vocals\",\"separator\":\"hpss\","
      "\"transcriber\":\"poly\"}");
  OVT_EXPECT_TRUE(imp_vocals.find("ytdlp_disabled") != std::string::npos);

  const std::string imp_full = SendPost(
      port, "/api/import-url",
      "{\"input\":\"https://youtu.be/dQw4w9WgXcQ\",\"confirm_rights\":true,"
      "\"instrument\":\"full\",\"separator\":\"hpss\","
      "\"transcriber\":\"poly\"}");
  OVT_EXPECT_TRUE(imp_full.find("ytdlp_disabled") != std::string::npos);

  const std::string imp_banjo = SendPost(
      port, "/api/import-url",
      "{\"input\":\"https://youtu.be/dQw4w9WgXcQ\",\"confirm_rights\":true,"
      "\"instrument\":\"banjo\",\"separator\":\"hpss\","
      "\"transcriber\":\"poly\"}");
  OVT_EXPECT_TRUE(imp_banjo.find("400 Bad Request") != std::string::npos);
  OVT_EXPECT_TRUE(imp_banjo.find("banjo") != std::string::npos);

  // Lyrics GET/POST roundtrip, CSRF check, and clear on /api/clear.
  const std::string lyrics_init = SendGet(port, "/api/lyrics");
  OVT_EXPECT_TRUE(lyrics_init.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(lyrics_init.find("\"lines\":[]") != std::string::npos);
  OVT_EXPECT_TRUE(lyrics_init.find("\"vocal_phrases\":[") != std::string::npos);

  const std::string lyrics_no_csrf = SendPost(
      port, "/api/lyrics",
      "{\"lines\":[{\"time_sec\":1.0,\"end_sec\":2.0,\"text\":\"hello\"}]}",
      "application/json", false);
  OVT_EXPECT_TRUE(lyrics_no_csrf.find("403 Forbidden") != std::string::npos);

  const std::string lyrics_saved = SendPost(
      port, "/api/lyrics",
      "{\"lines\":[{\"time_sec\":2.5,\"end_sec\":3.5,\"text\":\"second\"},"
      "{\"time_sec\":0.5,\"end_sec\":1.5,\"text\":\"first\"},"
      "{\"time_sec\":1.0,\"end_sec\":1.5,\"text\":\"   \"}]}");
  OVT_EXPECT_TRUE(lyrics_saved.find("200 OK") != std::string::npos);
  const auto first_pos = lyrics_saved.find("first");
  const auto second_pos = lyrics_saved.find("second");
  OVT_EXPECT_TRUE(first_pos != std::string::npos &&
                  second_pos != std::string::npos && first_pos < second_pos);

  const std::string lyrics_get = SendGet(port, "/api/lyrics");
  OVT_EXPECT_TRUE(lyrics_get.find("first") != std::string::npos);
  OVT_EXPECT_TRUE(lyrics_get.find("second") != std::string::npos);

  // Reanalyze switch and ONNX unavailable/missing-model rejection.
  const std::string re = SendPost(port, "/api/reanalyze",
      "{\"instrument\":\"bass\",\"separator\":\"hpss\","
      "\"transcriber\":\"yin\"}");
  OVT_EXPECT_TRUE(re.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(re.find("\"instrument\":\"bass\"") != std::string::npos);
  const std::string re_onnx_sep = SendPost(
      port, "/api/reanalyze",
      "{\"instrument\":\"guitar\",\"separator\":\"onnx\","
      "\"transcriber\":\"poly\"}");
  OVT_EXPECT_TRUE(re_onnx_sep.find("400 Bad Request") != std::string::npos);
  const std::string re_onnx_tr = SendPost(
      port, "/api/reanalyze",
      "{\"instrument\":\"guitar\",\"separator\":\"hpss\","
      "\"transcriber\":\"onnx\"}");
  OVT_EXPECT_TRUE(re_onnx_tr.find("400 Bad Request") != std::string::npos);

  // Piano and full-score modes pass validation cleanly.
  const std::string re_piano = SendPost(
      port, "/api/reanalyze",
      "{\"instrument\":\"piano\",\"separator\":\"hpss\","
      "\"transcriber\":\"poly\"}");
  OVT_EXPECT_TRUE(re_piano.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(re_piano.find("\"instrument\":\"piano\"") !=
                  std::string::npos);
  const std::string re_full = SendPost(
      port, "/api/reanalyze",
      "{\"instrument\":\"full\",\"separator\":\"hpss\","
      "\"transcriber\":\"poly\"}");
  OVT_EXPECT_TRUE(re_full.find("200 OK") != std::string::npos);

  // Song library select/delete, CSRF enforcement, and 404 on missing id.
  const std::string sel_no_csrf = SendPost(
      port, "/api/tracks/select", "{\"id\":\"" + track1_id + "\"}",
      "application/json", false);
  OVT_EXPECT_TRUE(sel_no_csrf.find("403 Forbidden") != std::string::npos);
  const std::string del_no_csrf = SendPost(
      port, "/api/tracks/delete", "{\"id\":\"" + track2_id + "\"}",
      "application/json", false);
  OVT_EXPECT_TRUE(del_no_csrf.find("403 Forbidden") != std::string::npos);
  const std::string del_missing = SendPost(
      port, "/api/tracks/delete", "{\"id\":\"does-not-exist\"}");
  OVT_EXPECT_TRUE(del_missing.find("404 Not Found") != std::string::npos);
  const std::string sel_missing = SendPost(
      port, "/api/tracks/select", "{\"id\":\"does-not-exist\"}");
  OVT_EXPECT_TRUE(sel_missing.find("404 Not Found") != std::string::npos);

  const std::string sel_t1 = SendPost(
      port, "/api/tracks/select", "{\"id\":\"" + track1_id + "\"}");
  OVT_EXPECT_TRUE(sel_t1.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(sel_t1.find("\"track_title\":\"Loopback Test\"") !=
                  std::string::npos);
  const std::string status_t1 = SendGet(port, "/api/status");
  OVT_EXPECT_TRUE(status_t1.find("\"track_title\":\"Loopback Test\"") !=
                  std::string::npos);

  const std::string del_t2 = SendPost(
      port, "/api/tracks/delete", "{\"id\":\"" + track2_id + "\"}");
  OVT_EXPECT_TRUE(del_t2.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(del_t2.find("\"track_title\":\"Loopback Test\"") !=
                  std::string::npos);
  const std::string tracks_one = SendGet(port, "/api/tracks");
  OVT_EXPECT_TRUE(tracks_one.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(tracks_one.find("my_riff") == std::string::npos);

  // Keep the selected backend even after clearing the last loaded track.
  const std::string use_yin =
      SendPost(port, "/api/reanalyze", "{\"transcriber\":\"yin\"}");
  OVT_EXPECT_TRUE(use_yin.find("200 OK") != std::string::npos);

  // /api/clear resets session cleanly and requires CSRF header.
  const std::string clear_no_csrf =
      SendLoopbackRequest(port,
                          "POST /api/clear HTTP/1.1\r\n"
                          "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                          "Content-Length: 0\r\n"
                          "Connection: close\r\n\r\n");
  OVT_EXPECT_TRUE(clear_no_csrf.find("403 Forbidden") != std::string::npos);
  const std::string cleared = SendPost(port, "/api/clear", "{}");
  OVT_EXPECT_TRUE(cleared.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(cleared.find("No track loaded") != std::string::npos);
  OVT_EXPECT_TRUE(cleared.find("\"transcriber_provider\":\"none\"") !=
                  std::string::npos);
  const std::string lyrics_after_clear = SendGet(port, "/api/lyrics");
  OVT_EXPECT_TRUE(lyrics_after_clear.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(lyrics_after_clear.find("\"lines\":[]") != std::string::npos);
  const auto inherited = SendPost(port, "/api/upload?filename=inherited.wav",
                                  wav_body, "audio/wav", true);
  OVT_EXPECT_TRUE(inherited.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(inherited.find("\"transcriber\":\"yin\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(inherited.find("\"transcriber_provider\":\"CPU\"") !=
                  std::string::npos);

  const std::string nf = SendGet(port, "/../../etc/passwd");
  OVT_EXPECT_TRUE(nf.find("404 Not Found") != std::string::npos);

  server.Stop();
}

OVT_TEST(ParseWebVttCuesStripsTagsEntitiesAndDeduplicatesRollingSubs) {
  const std::string vtt =
      "\xEF\xBB\xBFWEBVTT\r\n"
      "Kind: captions\r\n"
      "Language: en\r\n"
      "\r\n"
      "NOTE ignore this comment\r\n"
      "still a comment\r\n"
      "\r\n"
      "STYLE\r\n"
      "::cue { color: white; }\r\n"
      "\r\n"
      "1\r\n"
      "00:00:00.000 --> 00:00:02.500 align:start position:0%\r\n"
      "hello<00:00:00.500><c> world</c> &amp; &#39;friends&#39;\r\n"
      "\r\n"
      "00:00:02.500 --> 00:00:02.510 align:start position:0%\r\n"
      "hello world & 'friends'\r\n"
      "\r\n"
      "00:00:02.510 --> 00:00:05.000 align:start position:0%\r\n"
      "hello world & 'friends'\r\n"
      "<i>rock &lt;roll&gt;</i> &quot;now&quot;\r\n"
      "\r\n"
      "01:02.250 --> 01:04.750\r\n"
      "next line\r\n"
      "\r\n"
      "01:04.750 --> 01:06.000\r\n"
      "next line keeps growing\r\n"
      "\r\n"
      "01:30.000 --> 01:32.000\r\n"
      "next line keeps growing\r\n";

  const auto cues = overtone::web_ui::ParseWebVttCues(vtt);
  OVT_EXPECT_EQ(cues.size(), std::size_t{4});
  OVT_EXPECT_EQ(cues[0].text, std::string("hello world & 'friends'"));
  OVT_EXPECT_TRUE(std::abs(cues[0].time_sec - 0.0) < 1e-6 &&
                  std::abs(cues[0].end_sec - 2.51) < 1e-6);
  OVT_EXPECT_EQ(cues[1].text, std::string("rock <roll> \"now\""));
  OVT_EXPECT_TRUE(std::abs(cues[1].time_sec - 2.51) < 1e-6 &&
                  std::abs(cues[1].end_sec - 5.0) < 1e-6);
  OVT_EXPECT_EQ(cues[2].text, std::string("next line keeps growing"));
  OVT_EXPECT_TRUE(std::abs(cues[2].time_sec - 62.25) < 1e-6 &&
                  std::abs(cues[2].end_sec - 66.0) < 1e-6);
  // Same line after a long gap (>1.5s) is preserved (e.g., repeated chorus).
  OVT_EXPECT_EQ(cues[3].text, std::string("next line keeps growing"));
  OVT_EXPECT_TRUE(std::abs(cues[3].time_sec - 90.0) < 1e-6 &&
                  std::abs(cues[3].end_sec - 92.0) < 1e-6);
}

OVT_TEST(WebServerLruChunkCacheMatchesFullAudioAcrossBoundaries) {
  // 5 seconds stereo @ 16 kHz = 320,044 bytes (> 256 KB chunk boundary).
  auto mono = overtone::core::SynthNotes({{0.0, 4.9, 60, 0.4f, 3}}, 16000, 5.0);
  overtone::core::AudioBuffer stereo;
  stereo.sample_rate = 16000;
  stereo.channels = 2;
  stereo.samples.resize(mono.samples.size() * 2);
  for (std::size_t i = 0; i < mono.samples.size(); ++i) {
    stereo.samples[2 * i] = mono.samples[i];
    stereo.samples[2 * i + 1] = -mono.samples[i] * 0.5f;
  }
  const auto expected = overtone::core::EncodeWavPcm16(stereo);
  const std::string expected_str(
      reinterpret_cast<const char*>(expected.data()), expected.size());
  OVT_EXPECT_TRUE(expected.size() > 262144u + 1024u);

  overtone::analysis::LiveAnalyzerConfig acfg;
  acfg.track_title = "LRU Boundary Test";
  auto analyzer =
      std::make_shared<overtone::analysis::LiveAnalyzer>(stereo, acfg);
  overtone::web_ui::WebServerConfig wcfg;
  wcfg.host = "127.0.0.1";
  wcfg.port = 0;
  wcfg.allow_ytdlp = false;
  wcfg.enable_spotify_oembed = false;
  overtone::web_ui::WebServer server(analyzer, wcfg);
  std::string err;
  OVT_EXPECT_TRUE(server.Start(&err));
  const std::uint16_t port = server.bound_port();

  const auto body_of = [](const std::string& resp) {
    const auto sep = resp.find("\r\n\r\n");
    return (sep == std::string::npos) ? std::string{} : resp.substr(sep + 4);
  };

  // Range spanning the 256 KB chunk boundary (262144).
  const std::size_t start = 262100u;
  const std::size_t end = 262300u;
  const std::size_t len = end - start + 1u;
  const std::string range_hdr =
      "Range: bytes=" + std::to_string(start) + "-" + std::to_string(end) +
      "\r\n";

  const std::string miss = SendGet(port, "/api/audio?stem=mix&g=1", range_hdr);
  OVT_EXPECT_TRUE(miss.find("206 Partial Content") != std::string::npos);
  OVT_EXPECT_TRUE(miss.find("ETag: \"1-mix\"\r\n") != std::string::npos);
  OVT_EXPECT_TRUE(
      miss.find("Content-Range: bytes " + std::to_string(start) + "-" +
                std::to_string(end) + "/" + std::to_string(expected.size()) +
                "\r\n") != std::string::npos);
  OVT_EXPECT_EQ(body_of(miss), expected_str.substr(start, len));

  const std::string hit = SendGet(port, "/api/audio?stem=mix&g=1", range_hdr);
  OVT_EXPECT_TRUE(hit.find("206 Partial Content") != std::string::npos);
  OVT_EXPECT_TRUE(hit.find("ETag: \"1-mix\"\r\n") != std::string::npos);
  OVT_EXPECT_EQ(body_of(hit), expected_str.substr(start, len));

  // Initial combined header + PCM range clamped at EOF for small ranges.
  const std::string initial =
      SendGet(port, "/api/audio?stem=mix&g=1", "Range: bytes=0-9999999\r\n");
  OVT_EXPECT_TRUE(initial.find("206 Partial Content") != std::string::npos);
  OVT_EXPECT_TRUE(
      initial.find("Content-Range: bytes 0-" +
                   std::to_string(expected.size() - 1u) + "/" +
                   std::to_string(expected.size()) + "\r\n") !=
      std::string::npos);
  OVT_EXPECT_EQ(body_of(initial), expected_str);

  server.Stop();
}

OVT_MAIN()
