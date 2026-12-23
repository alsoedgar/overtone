#ifndef OVT_TERMINAL_VIZ_TERMINAL_PLATFORM_H_
#define OVT_TERMINAL_VIZ_TERMINAL_PLATFORM_H_


#include <cstddef>
#include <cstdint>

namespace overtone::terminal_viz {

struct TerminalSize {
  int cols = 80;
  int rows = 24;
};

bool IsStdoutTty();
bool ShouldEnableAnsi(bool force_plain, bool no_color_flag);
TerminalSize QueryTerminalSize();
bool InterruptRequested();
void ResetInterruptFlag();

class TerminalSession {
 public:
  explicit TerminalSession(bool use_ansi);
  ~TerminalSession();

  TerminalSession(const TerminalSession&) = delete;
  TerminalSession& operator=(const TerminalSession&) = delete;

  bool ansi_active() const { return ansi_active_; }
  void EnterFrameScreen();
  void WriteFrame(const char* data, std::size_t size);

 private:
  bool ansi_active_ = false;
  bool alt_screen_entered_ = false;
  std::uint32_t prev_console_mode_ = 0;
  unsigned int prev_output_cp_ = 0;
  bool saved_win_state_ = false;
};

}  // namespace overtone::terminal_viz

#endif  // OVT_TERMINAL_VIZ_TERMINAL_PLATFORM_H_
