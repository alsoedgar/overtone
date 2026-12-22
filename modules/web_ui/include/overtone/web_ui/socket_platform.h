#ifndef OVT_WEB_UI_SOCKET_PLATFORM_H_
#define OVT_WEB_UI_SOCKET_PLATFORM_H_

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace overtone::web_ui {

#ifdef _WIN32
using SocketHandle = SOCKET;
inline constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
#else
using SocketHandle = int;
inline constexpr SocketHandle kInvalidSocket = -1;
#endif

class SocketRuntime {
 public:
  SocketRuntime();
  ~SocketRuntime();

  SocketRuntime(const SocketRuntime&) = delete;
  SocketRuntime& operator=(const SocketRuntime&) = delete;

  bool ok() const { return ok_; }

 private:
  bool ok_ = false;
};

SocketHandle ListenLoopbackTcp(const std::string& host, std::uint16_t port,
                               std::uint16_t* out_bound_port,
                               std::string* out_error);
SocketHandle AcceptClient(SocketHandle listen_sock, int timeout_ms);
void CloseSocket(SocketHandle sock);
bool SendAll(SocketHandle sock, const char* data, std::size_t len);
int RecvSome(SocketHandle sock, char* buf, std::size_t cap, int timeout_ms);
// Returns bytes read (>0), 0 on EOF, or -1 on timeout/error.
// Sets *out_timed_out to true when -1 was caused by a timeout.
int RecvSomeEx(SocketHandle sock, char* buf, std::size_t cap, int timeout_ms,
               bool* out_timed_out);
void SetSocketSendTimeout(SocketHandle sock, int timeout_ms);
void SetSocketRecvTimeout(SocketHandle sock, int timeout_ms);

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_SOCKET_PLATFORM_H_
