#include "overtone/web_ui/socket_platform.h"

#include <cstring>
#include <limits>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace overtone::web_ui {

SocketRuntime::SocketRuntime() {
#ifdef _WIN32
  WSADATA wsa{};
  ok_ = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
#else
  ok_ = true;
#endif
}

SocketRuntime::~SocketRuntime() {
#ifdef _WIN32
  if (ok_) WSACleanup();
#endif
}

SocketHandle ListenLoopbackTcp(const std::string& host, std::uint16_t port,
                               std::uint16_t* out_bound_port,
                               std::string* out_error) {
  if (out_bound_port) *out_bound_port = 0;

  SocketHandle sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (sock == kInvalidSocket) {
    if (out_error) *out_error = "Failed to create TCP socket";
    return kInvalidSocket;
  }

  int reuse = 1;
#ifdef _WIN32
  setsockopt(sock, SOL_SOCKET, SO_REUSEADDR,
             reinterpret_cast<const char*>(&reuse), sizeof(reuse));
#else
  setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  const std::string bind_host = host.empty() ? "127.0.0.1" : host;
  if (inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
    if (out_error) *out_error = "Invalid IPv4 bind host: " + bind_host;
    CloseSocket(sock);
    return kInvalidSocket;
  }

  if (bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (out_error) *out_error = "Failed to bind " + bind_host;
    CloseSocket(sock);
    return kInvalidSocket;
  }
  if (listen(sock, 16) != 0) {
    if (out_error) *out_error = "Failed to listen on TCP socket";
    CloseSocket(sock);
    return kInvalidSocket;
  }

  sockaddr_in bound{};
#ifdef _WIN32
  int bound_len = sizeof(bound);
#else
  socklen_t bound_len = sizeof(bound);
#endif
  if (getsockname(sock, reinterpret_cast<sockaddr*>(&bound), &bound_len) == 0) {
    if (out_bound_port) *out_bound_port = ntohs(bound.sin_port);
  }
  return sock;
}

SocketHandle AcceptClient(SocketHandle listen_sock, int timeout_ms) {
  fd_set readfds;
  FD_ZERO(&readfds);
  FD_SET(listen_sock, &readfds);
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  const int ready =
      select(static_cast<int>(listen_sock + 1), &readfds, nullptr, nullptr, &tv);
  if (ready <= 0) return kInvalidSocket;

  SocketHandle client = accept(listen_sock, nullptr, nullptr);
  return client;
}

void CloseSocket(SocketHandle sock) {
  if (sock == kInvalidSocket) return;
#ifdef _WIN32
  closesocket(sock);
#else
  close(sock);
#endif
}

bool SendAll(SocketHandle sock, const char* data, std::size_t len) {
  std::size_t sent_total = 0;
  while (sent_total < len) {
    const std::size_t remaining = len - sent_total;
    const int chunk = static_cast<int>(
        remaining > static_cast<std::size_t>(std::numeric_limits<int>::max())
            ? static_cast<std::size_t>(std::numeric_limits<int>::max())
            : remaining);
#ifdef _WIN32
    const int n = send(sock, data + sent_total, chunk, 0);
#else
    const int n = static_cast<int>(send(sock, data + sent_total, chunk, MSG_NOSIGNAL));
#endif
    if (n <= 0) return false;
    sent_total += static_cast<std::size_t>(n);
  }
  return true;
}

int RecvSome(SocketHandle sock, char* buf, std::size_t cap, int timeout_ms) {
  fd_set readfds;
  FD_ZERO(&readfds);
  FD_SET(sock, &readfds);
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  const int ready =
      select(static_cast<int>(sock + 1), &readfds, nullptr, nullptr, &tv);
  if (ready <= 0) return -1;
  const int chunk = static_cast<int>(
      cap > static_cast<std::size_t>(std::numeric_limits<int>::max())
          ? static_cast<std::size_t>(std::numeric_limits<int>::max())
          : cap);
  return recv(sock, buf, chunk, 0);
}

void SetSocketSendTimeout(SocketHandle sock, int timeout_ms) {
#ifdef _WIN32
  DWORD ms = static_cast<DWORD>(timeout_ms);
  setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO,
             reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

}  // namespace overtone::web_ui
