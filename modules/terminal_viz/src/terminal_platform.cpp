#include <cstddef>

#include "overtone/terminal_viz/terminal_platform.h"

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace overtone::terminal_viz {
namespace {

std::atomic<bool> g_interrupt_requested{false};

#ifdef _WIN32
BOOL WINAPI ConsoleCtrlHandler(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
      ctrl_type == CTRL_CLOSE_EVENT) {
    g_interrupt_requested.store(true, std::memory_order_relaxed);
    return TRUE;
  }
  return FALSE;
}
#else
void PosixSigIntHandler(int) {
  g_interrupt_requested.store(true, std::memory_order_relaxed);
}
#endif

bool EnvVarNonEmpty(const char* name) {
  const char* val = std::getenv(name);
  return val != nullptr && val[0] != '\0';
}

}  // namespace

bool IsStdoutTty() {
#ifdef _WIN32
  return _isatty(_fileno(stdout)) != 0;
#else
  return isatty(STDOUT_FILENO) != 0;
#endif
}

bool ShouldEnableAnsi(bool force_plain, bool no_color_flag) {
  if (force_plain || no_color_flag) return false;
  if (EnvVarNonEmpty("NO_COLOR")) return false;
  const char* term = std::getenv("TERM");
  if (term != nullptr && std::string(term) == "dumb") return false;
  return IsStdoutTty();
}

TerminalSize QueryTerminalSize() {
  TerminalSize size;
#ifdef _WIN32
  HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
  CONSOLE_SCREEN_BUFFER_INFO info{};
  if (h != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(h, &info)) {
    const int cols = info.srWindow.Right - info.srWindow.Left + 1;
    const int rows = info.srWindow.Bottom - info.srWindow.Top + 1;
    if (cols > 20) size.cols = cols;
    if (rows > 8) size.rows = rows;
  }
#else
  struct winsize ws{};
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0) {
    if (ws.ws_col > 20) size.cols = static_cast<int>(ws.ws_col);
    if (ws.ws_row > 8) size.rows = static_cast<int>(ws.ws_row);
  }
#endif
  return size;
}

bool InterruptRequested() {
  return g_interrupt_requested.load(std::memory_order_relaxed);
}

void ResetInterruptFlag() {
  g_interrupt_requested.store(false, std::memory_order_relaxed);
}

TerminalSession::TerminalSession(bool use_ansi) : ansi_active_(use_ansi) {
  ResetInterruptFlag();
#ifdef _WIN32
  SetConsoleCtrlHandler(ConsoleCtrlHandler, TRUE);
  HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
  if (h != INVALID_HANDLE_VALUE) {
    prev_output_cp_ = GetConsoleOutputCP();
    DWORD mode = 0;
    if (GetConsoleMode(h, &mode)) {
      prev_console_mode_ = mode;
      saved_win_state_ = true;
      if (ansi_active_) {
        SetConsoleOutputCP(CP_UTF8);
        DWORD next_mode = mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
        if (!SetConsoleMode(h, next_mode)) {
          ansi_active_ = false;
        }
      }
    } else if (ansi_active_) {
      ansi_active_ = false;
    }
  }
#else
  std::signal(SIGINT, PosixSigIntHandler);
#endif
}

TerminalSession::~TerminalSession() {
  if (alt_screen_entered_) {
    std::cout << "\x1b[?25h\x1b[?1049l\x1b[0m" << std::flush;
    alt_screen_entered_ = false;
  }
#ifdef _WIN32
  SetConsoleCtrlHandler(ConsoleCtrlHandler, FALSE);
  if (saved_win_state_) {
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h != INVALID_HANDLE_VALUE) {
      SetConsoleMode(h, prev_console_mode_);
    }
    if (prev_output_cp_ != 0) {
      SetConsoleOutputCP(prev_output_cp_);
    }
  }
#else
  std::signal(SIGINT, SIG_DFL);
#endif
}

void TerminalSession::EnterFrameScreen() {
  if (ansi_active_ && !alt_screen_entered_) {
    std::cout << "\x1b[?1049h\x1b[?25l" << std::flush;
    alt_screen_entered_ = true;
  }
}

void TerminalSession::WriteFrame(const char* data, std::size_t size) {
  if (ansi_active_) {
    std::cout << "\x1b[?2026h\x1b[H";
    std::cout.write(data, static_cast<std::streamsize>(size));
    std::cout << "\x1b[J\x1b[?2026l" << std::flush;
  } else {
    std::cout.write(data, static_cast<std::streamsize>(size));
    std::cout << "\n" << std::flush;
  }
}

}  // namespace overtone::terminal_viz
