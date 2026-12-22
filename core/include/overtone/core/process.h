#ifndef OVT_CORE_PROCESS_H_
#define OVT_CORE_PROCESS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace overtone::core {

struct ProcessResult {
  bool spawned = false;
  bool timed_out = false;
  int exit_code = -1;
  std::vector<std::uint8_t> stdout_bytes;
  std::string stderr_text;  // Capped by ProcessOptions::max_stderr_bytes.
  bool stdout_limit_exceeded = false;
};

struct ProcessOptions {
  // Wall-clock timeout in milliseconds; values <= 0 disable the timeout.
  int timeout_ms = 60000;
  // Output caps in bytes; 0 disables the cap while continuing to drain stderr.
  std::size_t max_stdout_bytes = 256u * 1024u * 1024u;
  std::size_t max_stderr_bytes = 8192u;
  bool capture_stdout = true;
  bool capture_stderr = true;
  const std::uint8_t* stdin_data = nullptr;
  std::size_t stdin_size = 0;
};

// Executes |executable| directly with |args| (no shell invocation). On Windows,
// only .exe binaries are permitted to prevent implicit cmd.exe shim execution.
ProcessResult RunProcess(const std::string& executable,
                         const std::vector<std::string>& args,
                         const ProcessOptions& options = {});

// Returns true if |executable| resolves to an eligible runnable binary.
bool IsExecutableAvailable(const std::string& executable);

}  // namespace overtone::core

#endif  // OVT_CORE_PROCESS_H_
