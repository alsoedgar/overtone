#include "overtone/web_ui/http_server.h"
#include "overtone/core/synth.h"
#include "overtone/test/check.h"

#include <cstring>
#include <string>

namespace {

std::string SendLoopbackGet(std::uint16_t port, const std::string& path) {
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
  const std::string req = "GET " + path +
                          " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  overtone::web_ui::SendAll(sock, req.data(), req.size());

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

}  // namespace

OVT_TEST(ParseHttpRequestAndSseFormatting) {
  overtone::web_ui::HttpRequest req;
  OVT_EXPECT_TRUE(overtone::web_ui::ParseHttpRequest(
      "GET /api/snapshot?t=1 HTTP/1.1\r\nHost: localhost\r\n\r\n", &req));
  OVT_EXPECT_EQ(req.method, std::string("GET"));
  OVT_EXPECT_EQ(req.path, std::string("/api/snapshot"));

  const std::string sse = overtone::web_ui::FormatSseEvent("{\"a\":1}", "score");
  OVT_EXPECT_EQ(sse, std::string("event: score\ndata: {\"a\":1}\n\n"));
}

OVT_TEST(WebServerServesHtmlJsonAndMusicXmlOnLoopback) {
  const auto audio = overtone::core::SynthNotes(
      {{0.0, 0.8, 60, 0.4f, 3}, {0.0, 0.8, 64, 0.4f, 3}, {0.0, 0.8, 67, 0.4f, 3}},
      16000, 1.0);
  overtone::analysis::LiveAnalyzerConfig acfg;
  acfg.track_title = "Loopback Test";
  overtone::analysis::LiveAnalyzer analyzer(audio, acfg);

  overtone::web_ui::WebServerConfig wcfg;
  wcfg.host = "127.0.0.1";
  wcfg.port = 0;  // Ephemeral port.
  wcfg.stream_fps = 10;
  overtone::web_ui::WebServer server(analyzer, wcfg);
  std::string err;
  OVT_EXPECT_TRUE(server.Start(&err));
  const std::uint16_t port = server.bound_port();
  OVT_EXPECT_TRUE(port > 0);

  const std::string html = SendLoopbackGet(port, "/");
  OVT_EXPECT_TRUE(html.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(html.find("OVERTONE") != std::string::npos);

  const std::string snap = SendLoopbackGet(port, "/api/snapshot");
  OVT_EXPECT_TRUE(snap.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(snap.find("\"track_title\":\"Loopback Test\"") != std::string::npos);

  const std::string xml = SendLoopbackGet(port, "/api/score.musicxml");
  OVT_EXPECT_TRUE(xml.find("200 OK") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("version=\"4.0\"") != std::string::npos);

  const std::string nf = SendLoopbackGet(port, "/../../etc/passwd");
  OVT_EXPECT_TRUE(nf.find("404 Not Found") != std::string::npos);

  server.Stop();
}

OVT_MAIN()
