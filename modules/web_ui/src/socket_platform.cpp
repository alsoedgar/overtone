#include "overtone/web_ui/socket_platform.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <string>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace overtone::web_ui {
namespace {

int ClampTimeoutMs(int timeout_ms) { return timeout_ms < 0 ? 0 : timeout_ms; }

void FillTimeval(int timeout_ms, timeval* tv) {
  const int clamped = ClampTimeoutMs(timeout_ms);
  tv->tv_sec = clamped / 1000;
  tv->tv_usec = (clamped % 1000) * 1000;
}

int WaitReadable(SocketHandle sock, int timeout_ms, bool* out_timed_out) {
  if (out_timed_out) *out_timed_out = false;
  if (sock == kInvalidSocket) return -1;
#ifndef _WIN32
  // Guard FD_SET against out-of-bounds descriptor values on POSIX.
  if (sock < 0 || sock >= FD_SETSIZE) return -1;
  const int clamped = ClampTimeoutMs(timeout_ms);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(clamped);
  while (true) {
    const auto now = std::chrono::steady_clock::now();
    const auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count();
    if (remaining_ms <= 0 && clamped > 0) {
      if (out_timed_out) *out_timed_out = true;
      return 0;
    }
    fd_set readfds;
    FD_ZERO(&readfds);
    FD_SET(sock, &readfds);
    timeval tv{};
    FillTimeval(remaining_ms > 0 ? static_cast<int>(remaining_ms) : 0, &tv);
    const int ready =
        select(static_cast<int>(sock + 1), &readfds, nullptr, nullptr, &tv);
    if (ready < 0 && errno == EINTR) {
      if (clamped == 0) {
        if (out_timed_out) *out_timed_out = true;
        return 0;
      }
      continue;
    }
    if (ready == 0 && out_timed_out) *out_timed_out = true;
    return ready;
  }
#else
  fd_set readfds;
  FD_ZERO(&readfds);
  FD_SET(sock, &readfds);
  timeval tv{};
  FillTimeval(timeout_ms, &tv);
  const int ready = select(0, &readfds, nullptr, nullptr, &tv);
  if (ready == 0 && out_timed_out) *out_timed_out = true;
  return ready;
#endif
}

void SetSocketTimeoutOpt(SocketHandle sock, int optname, int timeout_ms) {
  if (sock == kInvalidSocket) return;
  const int clamped = ClampTimeoutMs(timeout_ms);
#ifdef _WIN32
  DWORD ms = static_cast<DWORD>(clamped);
  setsockopt(sock, SOL_SOCKET, optname, reinterpret_cast<const char*>(&ms),
             sizeof(ms));
#else
  timeval tv{};
  FillTimeval(clamped, &tv);
  setsockopt(sock, SOL_SOCKET, optname, &tv, sizeof(tv));
#endif
}

}  // namespace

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
  if (listen(sock, 64) != 0) {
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
  const int ready = WaitReadable(listen_sock, timeout_ms, nullptr);
  if (ready <= 0) return kInvalidSocket;

#ifdef _WIN32
  return accept(listen_sock, nullptr, nullptr);
#else
  while (true) {
    const SocketHandle client = accept(listen_sock, nullptr, nullptr);
    if (client < 0 && errno == EINTR) continue;
    return client;
  }
#endif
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
  if (len == 0) return true;
  if (sock == kInvalidSocket || !data) return false;
  std::size_t sent_total = 0;
  while (sent_total < len) {
    const std::size_t remaining = len - sent_total;
    const int chunk = static_cast<int>(
        remaining > static_cast<std::size_t>(std::numeric_limits<int>::max())
            ? static_cast<std::size_t>(std::numeric_limits<int>::max())
            : remaining);
#ifdef _WIN32
    const int n = send(sock, data + sent_total, chunk, 0);
    if (n <= 0) return false;
#else
    const ssize_t n = send(sock, data + sent_total,
                           static_cast<std::size_t>(chunk), MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
#endif
    sent_total += static_cast<std::size_t>(n);
  }
  return true;
}

int RecvSomeEx(SocketHandle sock, char* buf, std::size_t cap, int timeout_ms,
               bool* out_timed_out) {
  if (out_timed_out) *out_timed_out = false;
  if (sock == kInvalidSocket || !buf || cap == 0) return -1;
  const int ready = WaitReadable(sock, timeout_ms, out_timed_out);
  if (ready <= 0) return -1;
  const int chunk = static_cast<int>(
      cap > static_cast<std::size_t>(std::numeric_limits<int>::max())
          ? static_cast<std::size_t>(std::numeric_limits<int>::max())
          : cap);
#ifdef _WIN32
  const int n = recv(sock, buf, chunk, 0);
  if (n < 0 && WSAGetLastError() == WSAETIMEDOUT && out_timed_out) {
    *out_timed_out = true;
  }
  return n;
#else
  while (true) {
    const ssize_t n = recv(sock, buf, static_cast<std::size_t>(chunk), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && out_timed_out) {
      *out_timed_out = true;
    }
    return static_cast<int>(n);
  }
#endif
}

int RecvSome(SocketHandle sock, char* buf, std::size_t cap, int timeout_ms) {
  return RecvSomeEx(sock, buf, cap, timeout_ms, nullptr);
}

void SetSocketSendTimeout(SocketHandle sock, int timeout_ms) {
  SetSocketTimeoutOpt(sock, SO_SNDTIMEO, timeout_ms);
}

void SetSocketRecvTimeout(SocketHandle sock, int timeout_ms) {
  SetSocketTimeoutOpt(sock, SO_RCVTIMEO, timeout_ms);
}

}  // namespace overtone::web_ui
