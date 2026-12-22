#include "overtone/web_ui/http_server.h"

#include <cstring>
#include <string>
#include <vector>

#include "../src/json_parser.h"
#include "../src/url_guard.h"
#include "overtone/core/synth.h"
#include "overtone/core/wav.h"
#include "overtone/test/check.h"

namespace {

std::string SendLoopbackRequest(std::uint16_t port, const std::string& raw_req) {
  overtone::web_ui::SocketHandle sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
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

  const std::string sse = overtone::web_ui::FormatSseEvent("{\"a\":1}", "score");
  OVT_EXPECT_EQ(sse, std::string("event: score\ndata: {\"a\":1}\n\n"));
  const std::string multi_sse = overtone::web_ui::FormatSseEvent("l1\nl2\r\nl3");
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
  const auto sp = overtone::web_ui::ClassifySongInput(
      "https://open.spotify.com/intl-en-US/track/4uLU6hMCjMI75M1A2tKUQC");
  OVT_EXPECT_TRUE(sp.kind == overtone::web_ui::UrlKind::kSpotifyResource);
}

OVT_TEST(WebServerServesAudioRangeUploadEditAndUrlGuards) {
  const auto audio = overtone::core::SynthNotes(
      {{0.0, 0.8, 60, 0.4f, 3}, {0.0, 0.8, 64, 0.4f, 3}, {0.0, 0.8, 67, 0.4f, 3}},
      16000, 1.0);
  overtone::analysis::LiveAnalyzerConfig acfg;
  acfg.track_title = "Loopback Test";
  auto analyzer = std::make_shared<overtone::analysis::LiveAnalyzer>(audio, acfg);

  overtone::web_ui::WebServerConfig wcfg;
  wcfg.host = "127.0.0.1";
  wcfg.port = 0;
  wcfg.stream_fps = 10;
  wcfg.allow_ytdlp = false;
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
  OVT_EXPECT_TRUE(status.find("\"track_title\":\"Loopback Test\"") != std::string::npos);

  const std::string snap = SendGet(port, "/api/snapshot?t=0.25");
  OVT_EXPECT_TRUE(snap.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(snap.find("\"track_title\":\"Loopback Test\"") != std::string::npos);

  const std::string score = SendGet(port, "/api/score");
  OVT_EXPECT_TRUE(score.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(score.find("\"tab_notes\":") != std::string::npos);

  const std::string xml = SendGet(port, "/api/score.musicxml");
  OVT_EXPECT_TRUE(xml.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("version=\"4.0\"") != std::string::npos);

  const std::string mid = SendGet(port, "/api/score.mid");
  OVT_EXPECT_TRUE(mid.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(mid.find("MThd") != std::string::npos);

  // Audio playback with HTTP Range 206 and 416.
  const std::string partial = SendGet(port, "/api/audio?stem=mix", "Range: bytes=0-43\r\n");
  OVT_EXPECT_TRUE(partial.find("206 Partial Content") != std::string::npos);
  OVT_EXPECT_TRUE(partial.find("RIFF") != std::string::npos);
  const std::string vocals = SendGet(port, "/api/audio?stem=vocals", "Range: bytes=0-11\r\n");
  OVT_EXPECT_TRUE(vocals.find("206 Partial Content") != std::string::npos);
  const std::string bad_range = SendGet(port, "/api/audio?stem=mix", "Range: bytes=99999999-\r\n");
  OVT_EXPECT_TRUE(bad_range.find("416 Range Not Satisfiable") != std::string::npos);

  // HEAD + ETag 304 check.
  const std::string head_resp = SendLoopbackRequest(
      port,
      "HEAD /api/audio?stem=mix HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Connection: close\r\n\r\n");
  OVT_EXPECT_TRUE(head_resp.find("200 OK") != std::string::npos);
  const std::string not_mod =
      SendGet(port, "/api/audio?stem=mix", "If-None-Match: \"1-mix\"\r\n");
  OVT_EXPECT_TRUE(not_mod.find("304 Not Modified") != std::string::npos);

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
      SendPost(port, "/api/upload?filename=test.wav", wav_body, "audio/wav", false);
  OVT_EXPECT_TRUE(denied.find("403 Forbidden") != std::string::npos);

  const std::string uploaded =
      SendPost(port, "/api/upload?filename=my_riff.wav&instrument=guitar&sep=hpss&transcribe=poly",
               wav_body, "application/octet-stream", true);
  OVT_EXPECT_TRUE(uploaded.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(uploaded.find("\"track_title\":\"my_riff\"") != std::string::npos);

  // Edit notes -> updated MusicXML & MIDI.
  const std::string edit_body =
      "{\"resolve_tab\":false,\"tab_notes\":[{\"string_number\":1,\"fret\":5,"
      "\"tick\":0,\"duration_ticks\":4,\"velocity\":0.9}]}";
  const std::string edited = SendPost(port, "/api/notes", edit_body);
  OVT_EXPECT_TRUE(edited.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(edited.find("\"fret\":5") != std::string::npos);
  const std::string edited_xml = SendGet(port, "/api/score.musicxml");
  OVT_EXPECT_TRUE(edited_xml.find("<fret>5</fret>") != std::string::npos);

  // URL guard / Spotify DRM / YouTube opt-in checks.
  const std::string srch = SendPost(port, "/api/import-url",
                                    "{\"input\":\"Clair de Lune\"}");
  OVT_EXPECT_TRUE(srch.find("\"kind\":\"search_links\"") != std::string::npos);
  const std::string spot = SendPost(port, "/api/import-url",
                                    "{\"input\":\"https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC\"}");
  OVT_EXPECT_TRUE(spot.find("drm_protected") != std::string::npos);
  const std::string yt = SendPost(port, "/api/import-url",
                                  "{\"input\":\"https://youtu.be/dQw4w9WgXcQ\",\"confirm_rights\":true}");
  OVT_EXPECT_TRUE(yt.find("ytdlp_disabled") != std::string::npos);
  const std::string ssrf = SendPost(port, "/api/import-url",
                                    "{\"input\":\"http://127.0.0.1:8080/secret\"}");
  OVT_EXPECT_TRUE(ssrf.find("400 Bad Request") != std::string::npos);

  // Reanalyze switch.
  const std::string re = SendPost(port, "/api/reanalyze",
                                  "{\"instrument\":\"bass\",\"separator\":\"hpss\",\"transcriber\":\"yin\"}");
  OVT_EXPECT_TRUE(re.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(re.find("\"instrument\":\"bass\"") != std::string::npos);

  const std::string nf = SendGet(port, "/../../etc/passwd");
  OVT_EXPECT_TRUE(nf.find("404 Not Found") != std::string::npos);

  server.Stop();
}

OVT_MAIN()
