#include "overtone/core/process.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#endif

namespace overtone::core {
namespace {

constexpr std::size_t kPipeChunkBytes = 65536;

bool ContainsNul(const std::string& s) {
  return s.find('\0') != std::string::npos;
}

bool ValidateArguments(const std::string& executable,
                       const std::vector<std::string>& args) {
  if (executable.empty() || ContainsNul(executable)) return false;
  for (const auto& arg : args) {
    if (ContainsNul(arg)) return false;
  }
  return true;
}

#if defined(_WIN32)

class UniqueHandle {
 public:
  UniqueHandle() = default;
  explicit UniqueHandle(HANDLE h) : handle_(h) {}
  ~UniqueHandle() { Reset(); }

  UniqueHandle(const UniqueHandle&) = delete;
  UniqueHandle& operator=(const UniqueHandle&) = delete;

  HANDLE get() const { return handle_; }
  bool valid() const {
    return handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE;
  }

  HANDLE release() {
    HANDLE out = handle_;
    handle_ = nullptr;
    return out;
  }

  void Reset(HANDLE h = nullptr) {
    if (valid()) {
      CloseHandle(handle_);
    }
    handle_ = h;
  }

 private:
  HANDLE handle_ = nullptr;
};

struct StdinWriterGuard {
  std::thread thread;
  HANDLE proc_handle = nullptr;
  bool terminate_on_unwind = false;

  ~StdinWriterGuard() {
    if (terminate_on_unwind && proc_handle != nullptr &&
        proc_handle != INVALID_HANDLE_VALUE) {
      TerminateProcess(proc_handle, 1);
    }
    if (thread.joinable()) {
      thread.join();
    }
  }
};

std::wstring Utf8ToWide(const std::string& s, bool* ok) {
  *ok = true;
  if (s.empty()) return {};
  if (s.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    *ok = false;
    return {};
  }
  const int needed =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                          static_cast<int>(s.size()), nullptr, 0);
  if (needed <= 0) {
    *ok = false;
    return {};
  }
  std::wstring out(static_cast<std::size_t>(needed), L'\0');
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                          static_cast<int>(s.size()), out.data(),
                          needed) <= 0) {
    *ok = false;
    return {};
  }
  return out;
}

std::wstring ToLowerAsciiWide(std::wstring s) {
  for (wchar_t& c : s) {
    if (c >= L'A' && c <= L'Z') {
      c = static_cast<wchar_t>(c - L'A' + L'a');
    }
  }
  return s;
}

std::wstring LowerExtension(const std::wstring& path) {
  return ToLowerAsciiWide(std::filesystem::path(path).extension().wstring());
}

bool IsExistingRegularFile(const std::wstring& path) {
  const DWORD attrs = GetFileAttributesW(path.c_str());
  return attrs != INVALID_FILE_ATTRIBUTES &&
         (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

// Resolves only .exe binaries to avoid implicit cmd.exe execution of .bat/.cmd.
std::wstring ResolveWindowsExecutable(const std::string& executable) {
  if (executable.empty() || ContainsNul(executable)) return {};
  bool utf8_ok = false;
  const std::wstring wide_exe = Utf8ToWide(executable, &utf8_ok);
  if (!utf8_ok || wide_exe.empty()) return {};

  const bool has_path =
      wide_exe.find_first_of(L"\\/:") != std::wstring::npos;
  const std::wstring ext = LowerExtension(wide_exe);

  if (has_path) {
    if (!ext.empty()) {
      if (ext != L".exe") return {};
      return IsExistingRegularFile(wide_exe) ? wide_exe : std::wstring{};
    }
    const std::wstring with_exe = wide_exe + L".exe";
    return IsExistingRegularFile(with_exe) ? with_exe : std::wstring{};
  }

  if (!ext.empty() && ext != L".exe") return {};
  const wchar_t* default_ext = ext.empty() ? L".exe" : nullptr;

  std::vector<wchar_t> buf(MAX_PATH);
  for (;;) {
    wchar_t* file_part = nullptr;
    const DWORD written = SearchPathW(
        nullptr, wide_exe.c_str(), default_ext,
        static_cast<DWORD>(buf.size()), buf.data(), &file_part);
    if (written == 0) return {};
    if (written < buf.size()) {
      std::wstring resolved(buf.data(), written);
      if (LowerExtension(resolved) != L".exe" ||
          !IsExistingRegularFile(resolved)) {
        return {};
      }
      return resolved;
    }
    buf.resize(static_cast<std::size_t>(written) + 1u);
  }
}

// Follows CommandLineToArgvW quoting rules; no shell is invoked.
std::wstring QuoteWindowsArg(const std::wstring& arg) {
  const bool needs_quotes =
      arg.empty() || arg.find_first_of(L" \t\r\n\v\"") != std::wstring::npos;
  if (!needs_quotes) return arg;

  std::wstring out;
  out.push_back(L'"');
  for (std::size_t i = 0; i < arg.size(); ++i) {
    std::size_t backslashes = 0;
    while (i < arg.size() && arg[i] == L'\\') {
      ++backslashes;
      ++i;
    }
    if (i == arg.size()) {
      out.append(backslashes * 2, L'\\');
      break;
    }
    if (arg[i] == L'"') {
      out.append(backslashes * 2 + 1, L'\\');
      out.push_back(L'"');
    } else {
      out.append(backslashes, L'\\');
      out.push_back(arg[i]);
    }
  }
  out.push_back(L'"');
  return out;
}

bool BuildWindowsCommandLine(const std::string& executable,
                             const std::vector<std::string>& args,
                             std::wstring& out_cmdline) {
  bool ok = false;
  out_cmdline = QuoteWindowsArg(Utf8ToWide(executable, &ok));
  if (!ok) return false;
  for (const auto& arg : args) {
    out_cmdline.push_back(L' ');
    out_cmdline += QuoteWindowsArg(Utf8ToWide(arg, &ok));
    if (!ok) return false;
  }
  return true;
}

bool CreateChildPipe(SECURITY_ATTRIBUTES* sa, bool parent_reads,
                     UniqueHandle& read_end, UniqueHandle& write_end) {
  constexpr DWORD kPipeBufferBytes = 1024u * 1024u;
  HANDLE r = nullptr;
  HANDLE w = nullptr;
  if (!CreatePipe(&r, &w, sa, kPipeBufferBytes)) {
    return false;
  }
  read_end.Reset(r);
  write_end.Reset(w);
  HANDLE non_inheritable = parent_reads ? read_end.get() : write_end.get();
  SetHandleInformation(non_inheritable, HANDLE_FLAG_INHERIT, 0);
  return true;
}

bool DrainWindowsPipe(HANDLE pipe, bool is_stdout, std::size_t max_bytes,
                      ProcessResult& result, bool& open) {
  constexpr std::size_t kMaxDrainBytesPerCall = 4u * 1024u * 1024u;
  static thread_local std::vector<std::uint8_t> buf(kPipeChunkBytes);
  if (buf.size() < kPipeChunkBytes) buf.resize(kPipeChunkBytes);

  bool any_read = false;
  std::size_t drained = 0;
  while (open && !result.stdout_limit_exceeded &&
         drained < kMaxDrainBytesPerCall) {
    DWORD avail = 0;
    if (!PeekNamedPipe(pipe, nullptr, 0, nullptr, &avail, nullptr)) {
      open = false;
      break;
    }
    if (avail == 0) break;

    const DWORD to_read =
        static_cast<DWORD>(std::min<std::size_t>(avail, buf.size()));
    DWORD bytes_read = 0;
    if (!ReadFile(pipe, buf.data(), to_read, &bytes_read, nullptr) ||
        bytes_read == 0) {
      open = false;
      break;
    }

    any_read = true;
    const std::size_t count = static_cast<std::size_t>(bytes_read);
    drained += count;
    if (is_stdout) {
      if (max_bytes > 0 &&
          (count > max_bytes ||
           result.stdout_bytes.size() > max_bytes - count)) {
        result.stdout_limit_exceeded = true;
        break;
      }
      const std::size_t needed = result.stdout_bytes.size() + count;
      if (needed > result.stdout_bytes.capacity()) {
        std::size_t grow = std::max(needed, result.stdout_bytes.capacity() * 2);
        if (max_bytes > 0) grow = std::min(grow, max_bytes);
        result.stdout_bytes.reserve(grow);
      }
      result.stdout_bytes.insert(result.stdout_bytes.end(), buf.data(),
                                 buf.data() + count);
    } else {
      if (max_bytes == 0) {
        result.stderr_text.append(reinterpret_cast<const char*>(buf.data()),
                                  count);
      } else if (result.stderr_text.size() < max_bytes) {
        const std::size_t keep =
            std::min(count, max_bytes - result.stderr_text.size());
        result.stderr_text.append(reinterpret_cast<const char*>(buf.data()),
                                  keep);
      }
    }
  }
  return any_read;
}

#else

class UniqueFd {
 public:
  UniqueFd() = default;
  explicit UniqueFd(int fd) : fd_(fd) {}
  ~UniqueFd() { Reset(); }

  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;

  int get() const { return fd_; }
  bool valid() const { return fd_ >= 0; }

  void Reset(int fd = -1) {
    if (fd_ >= 0) {
      close(fd_);
    }
    fd_ = fd;
  }

 private:
  int fd_ = -1;
};

bool IsRegularExecutable(const std::string& path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 && !S_ISDIR(st.st_mode) &&
         access(path.c_str(), X_OK) == 0;
}

bool SetNonBlocking(int fd) {
  const int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0) return false;
  return fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void DrainPosixPipe(int fd, bool is_stdout, std::size_t max_bytes,
                    ProcessResult& result, bool& open) {
  std::array<std::uint8_t, kPipeChunkBytes> buf{};
  for (;;) {
    const ssize_t n = read(fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      if (errno == EAGAIN || errno == EWOULDBLOCK) return;
      open = false;
      return;
    }
    if (n == 0) {
      open = false;
      return;
    }
    const std::size_t count = static_cast<std::size_t>(n);
    if (is_stdout) {
      if (max_bytes > 0 &&
          (count > max_bytes ||
           result.stdout_bytes.size() > max_bytes - count)) {
        result.stdout_limit_exceeded = true;
        return;
      }
      result.stdout_bytes.insert(result.stdout_bytes.end(), buf.data(),
                                 buf.data() + count);
    } else {
      if (max_bytes == 0) {
        result.stderr_text.append(reinterpret_cast<const char*>(buf.data()),
                                  count);
      } else if (result.stderr_text.size() < max_bytes) {
        const std::size_t keep =
            std::min(count, max_bytes - result.stderr_text.size());
        result.stderr_text.append(reinterpret_cast<const char*>(buf.data()),
                                  keep);
      }
    }
  }
}

int WaitChildStatus(pid_t pid) {
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return -1;
  }
  return status;
}

#endif

}  // namespace

bool IsExecutableAvailable(const std::string& executable) {
  if (executable.empty() || ContainsNul(executable)) return false;
#if defined(_WIN32)
  return !ResolveWindowsExecutable(executable).empty();
#else
  if (executable.find('/') != std::string::npos) {
    return IsRegularExecutable(executable);
  }
  const char* path_env = std::getenv("PATH");
  if (path_env == nullptr || path_env[0] == '\0') return false;
  const std::string paths(path_env);
  std::size_t start = 0;
  while (start <= paths.size()) {
    const std::size_t sep = paths.find(':', start);
    const std::size_t len =
        (sep == std::string::npos) ? (paths.size() - start) : (sep - start);
    const std::string dir = (len == 0) ? "." : paths.substr(start, len);
    if (IsRegularExecutable(dir + "/" + executable)) {
      return true;
    }
    if (sep == std::string::npos) break;
    start = sep + 1;
  }
  return false;
#endif
}

ProcessResult RunProcess(const std::string& executable,
                         const std::vector<std::string>& args,
                         const ProcessOptions& options) {
  ProcessResult result;
  if (!ValidateArguments(executable, args)) return result;

#if defined(_WIN32)
  const std::wstring resolved_exe = ResolveWindowsExecutable(executable);
  if (resolved_exe.empty()) return result;

  std::wstring cmdline;
  if (!BuildWindowsCommandLine(executable, args, cmdline)) return result;

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.lpSecurityDescriptor = nullptr;
  sa.bInheritHandle = TRUE;

  const bool has_stdin =
      options.stdin_data != nullptr && options.stdin_size > 0;
  UniqueHandle stdin_read;
  UniqueHandle stdin_write;
  if (has_stdin) {
    if (!CreateChildPipe(&sa, false, stdin_read, stdin_write)) {
      return result;
    }
  } else {
    stdin_read.Reset(CreateFileW(L"NUL", GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                 nullptr));
    if (!stdin_read.valid()) return result;
  }

  UniqueHandle stdout_read;
  UniqueHandle stdout_write;
  if (options.capture_stdout) {
    if (!CreateChildPipe(&sa, true, stdout_read, stdout_write)) {
      return result;
    }
  } else {
    stdout_write.Reset(CreateFileW(L"NUL", GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                   nullptr));
    if (!stdout_write.valid()) return result;
  }

  UniqueHandle stderr_read;
  UniqueHandle stderr_write;
  if (options.capture_stderr) {
    if (!CreateChildPipe(&sa, true, stderr_read, stderr_write)) {
      return result;
    }
  } else {
    stderr_write.Reset(CreateFileW(L"NUL", GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                   nullptr));
    if (!stderr_write.valid()) return result;
  }

  STARTUPINFOEXW siex{};
  siex.StartupInfo.cb = sizeof(siex);
  siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  siex.StartupInfo.hStdInput = stdin_read.get();
  siex.StartupInfo.hStdOutput = stdout_write.get();
  siex.StartupInfo.hStdError = stderr_write.get();

  // Restrict inherited handles to only the 3 stdio handles so parent sockets
  // never leak into child processes.
  HANDLE inherit_handles[3] = {stdin_read.get(), stdout_write.get(),
                               stderr_write.get()};
  SIZE_T attr_size = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
  std::vector<std::uint8_t> attr_buf(attr_size);
  LPPROC_THREAD_ATTRIBUTE_LIST attr_list =
      reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
  bool has_attr_list = false;
  if (attr_size > 0 &&
      InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size)) {
    if (UpdateProcThreadAttribute(attr_list, 0,
                                  PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                  inherit_handles, sizeof(inherit_handles),
                                  nullptr, nullptr)) {
      siex.lpAttributeList = attr_list;
      has_attr_list = true;
    } else {
      DeleteProcThreadAttributeList(attr_list);
    }
  }

  UniqueHandle job_handle(CreateJobObjectW(nullptr, nullptr));
  if (job_handle.valid()) {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
    jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job_handle.get(),
                            JobObjectExtendedLimitInformation, &jeli,
                            sizeof(jeli));
  }

  PROCESS_INFORMATION pi{};
  const DWORD flags =
      CREATE_NO_WINDOW | CREATE_SUSPENDED |
      (has_attr_list ? EXTENDED_STARTUPINFO_PRESENT : 0);
  const BOOL ok = CreateProcessW(resolved_exe.c_str(), cmdline.data(), nullptr,
                                 nullptr, TRUE, flags, nullptr, nullptr,
                                 &siex.StartupInfo, &pi);
  if (has_attr_list) DeleteProcThreadAttributeList(attr_list);
  if (!ok) return result;

  if (job_handle.valid()) {
    AssignProcessToJobObject(job_handle.get(), pi.hProcess);
  }
  ResumeThread(pi.hThread);

  UniqueHandle proc_handle(pi.hProcess);
  UniqueHandle thread_handle(pi.hThread);
  // Release child ends so PeekNamedPipe/ReadFile observe EOF when child exits.
  stdin_read.Reset();
  stdout_write.Reset();
  stderr_write.Reset();
  result.spawned = true;

  StdinWriterGuard writer_guard;
  writer_guard.proc_handle = proc_handle.get();
  if (has_stdin) {
    writer_guard.terminate_on_unwind = true;
    HANDLE raw_stdin_write = stdin_write.release();
    writer_guard.thread = std::thread([raw_stdin_write,
                                       data = options.stdin_data,
                                       size = options.stdin_size]() {
      UniqueHandle owned_write(raw_stdin_write);
      std::size_t offset = 0;
      while (offset < size) {
        const std::size_t chunk =
            std::min<std::size_t>(kPipeChunkBytes, size - offset);
        DWORD written = 0;
        if (!WriteFile(owned_write.get(), data + offset,
                       static_cast<DWORD>(chunk), &written, nullptr) ||
            written == 0) {
          break;
        }
        offset += static_cast<std::size_t>(written);
      }
    });
  }

  const bool has_timeout = options.timeout_ms > 0;
  const auto deadline =
      has_timeout
          ? (std::chrono::steady_clock::now() +
             std::chrono::milliseconds(options.timeout_ms))
          : std::chrono::steady_clock::time_point::max();

  bool stdout_open = options.capture_stdout;
  bool stderr_open = options.capture_stderr;
  bool child_exited = false;

  while (stdout_open || stderr_open || !child_exited) {
    bool made_progress = false;
    if (stdout_open) {
      made_progress =
          DrainWindowsPipe(stdout_read.get(), true, options.max_stdout_bytes,
                           result, stdout_open) ||
          made_progress;
    }
    if (stderr_open && !result.stdout_limit_exceeded) {
      made_progress =
          DrainWindowsPipe(stderr_read.get(), false, options.max_stderr_bytes,
                           result, stderr_open) ||
          made_progress;
    }
    if (result.stdout_limit_exceeded) {
      if (job_handle.valid()) TerminateJobObject(job_handle.get(), 1);
      TerminateProcess(proc_handle.get(), 1);
      WaitForSingleObject(proc_handle.get(), 5000);
      child_exited = true;
      break;
    }

    if (!child_exited) {
      if (WaitForSingleObject(proc_handle.get(), 0) == WAIT_OBJECT_0) {
        child_exited = true;
        continue;
      }
    } else if (!made_progress) {
      break;
    }

    if (has_timeout && std::chrono::steady_clock::now() >= deadline) {
      result.timed_out = true;
      if (job_handle.valid()) TerminateJobObject(job_handle.get(), 1);
      TerminateProcess(proc_handle.get(), 1);
      WaitForSingleObject(proc_handle.get(), 5000);
      break;
    }

    if (!made_progress && !child_exited) {
      DWORD wait_ms = 5;
      if (has_timeout) {
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
        if (remaining.count() <= 0) continue;
        wait_ms = static_cast<DWORD>(
            std::min<std::int64_t>(wait_ms, remaining.count()));
        if (wait_ms == 0) wait_ms = 1;
      }
      if (WaitForSingleObject(proc_handle.get(), wait_ms) == WAIT_OBJECT_0) {
        child_exited = true;
      }
    }
  }

  stdout_read.Reset();
  stderr_read.Reset();
  if (writer_guard.thread.joinable()) {
    writer_guard.thread.join();
  }
  writer_guard.terminate_on_unwind = false;

  if (!result.timed_out && !result.stdout_limit_exceeded) {
    DWORD code = 1;
    if (GetExitCodeProcess(proc_handle.get(), &code)) {
      result.exit_code = static_cast<int>(code);
    }
  }
  return result;
#else
  int exec_err_fds[2] = {-1, -1};
  if (pipe(exec_err_fds) != 0) return result;
  UniqueFd exec_err_read(exec_err_fds[0]);
  UniqueFd exec_err_write(exec_err_fds[1]);
  fcntl(exec_err_write.get(), F_SETFD, FD_CLOEXEC);

  const bool has_stdin =
      options.stdin_data != nullptr && options.stdin_size > 0;
  int stdin_fds[2] = {-1, -1};
  if (has_stdin && pipe(stdin_fds) != 0) return result;
  UniqueFd stdin_read(stdin_fds[0]);
  UniqueFd stdin_write(stdin_fds[1]);

  int stdout_fds[2] = {-1, -1};
  if (options.capture_stdout && pipe(stdout_fds) != 0) return result;
  UniqueFd stdout_read(stdout_fds[0]);
  UniqueFd stdout_write(stdout_fds[1]);

  int stderr_fds[2] = {-1, -1};
  if (options.capture_stderr && pipe(stderr_fds) != 0) return result;
  UniqueFd stderr_read(stderr_fds[0]);
  UniqueFd stderr_write(stderr_fds[1]);

  std::vector<char*> argv;
  argv.reserve(args.size() + 2);
  argv.push_back(const_cast<char*>(executable.c_str()));
  for (const auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  const pid_t pid = fork();
  if (pid < 0) return result;

  if (pid == 0) {
    setsid();
    exec_err_read.Reset();
    stdin_write.Reset();
    stdout_read.Reset();
    stderr_read.Reset();

    const int dev_null_in = open("/dev/null", O_RDONLY);
    const int dev_null_out = open("/dev/null", O_WRONLY);
    if (has_stdin) {
      dup2(stdin_read.get(), STDIN_FILENO);
      stdin_read.Reset();
    } else if (dev_null_in >= 0) {
      dup2(dev_null_in, STDIN_FILENO);
    }
    if (options.capture_stdout) {
      dup2(stdout_write.get(), STDOUT_FILENO);
      stdout_write.Reset();
    } else if (dev_null_out >= 0) {
      dup2(dev_null_out, STDOUT_FILENO);
    }
    if (options.capture_stderr) {
      dup2(stderr_write.get(), STDERR_FILENO);
      stderr_write.Reset();
    } else if (dev_null_out >= 0) {
      dup2(dev_null_out, STDERR_FILENO);
    }
    if (dev_null_in >= 0) close(dev_null_in);
    if (dev_null_out >= 0) close(dev_null_out);

    execvp(argv[0], argv.data());
    const int err = errno;
    const ssize_t ignored = write(exec_err_write.get(), &err, sizeof(err));
    (void)ignored;
    _exit(127);
  }

  exec_err_write.Reset();
  stdin_read.Reset();
  stdout_write.Reset();
  stderr_write.Reset();

  int exec_err = 0;
  for (;;) {
    const ssize_t n = read(exec_err_read.get(), &exec_err, sizeof(exec_err));
    if (n < 0 && errno == EINTR) continue;
    if (n > 0) {
      (void)WaitChildStatus(pid);
      return result;
    }
    break;
  }
  exec_err_read.Reset();
  result.spawned = true;

  bool stdout_open = options.capture_stdout;
  bool stderr_open = options.capture_stderr;
  bool stdin_open = has_stdin;
  std::size_t stdin_offset = 0;

  if (stdout_open) SetNonBlocking(stdout_read.get());
  if (stderr_open) SetNonBlocking(stderr_read.get());
  if (stdin_open) SetNonBlocking(stdin_write.get());

  const bool has_timeout = options.timeout_ms > 0;
  const auto deadline =
      has_timeout
          ? (std::chrono::steady_clock::now() +
             std::chrono::milliseconds(options.timeout_ms))
          : std::chrono::steady_clock::time_point::max();

  while (stdout_open || stderr_open || stdin_open) {
    int poll_timeout = -1;
    if (has_timeout) {
      const auto remaining =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              deadline - std::chrono::steady_clock::now());
      if (remaining.count() <= 0) {
        result.timed_out = true;
        kill(-pid, SIGKILL);
        kill(pid, SIGKILL);
        break;
      }
      poll_timeout = static_cast<int>(std::min<std::int64_t>(
          remaining.count(), std::numeric_limits<int>::max()));
    }

    std::array<struct pollfd, 3> fds{};
    nfds_t nfds = 0;
    const nfds_t stdout_idx = stdout_open ? nfds : 3;
    if (stdout_open) {
      fds[nfds++] = {stdout_read.get(), POLLIN, 0};
    }
    const nfds_t stderr_idx = stderr_open ? nfds : 3;
    if (stderr_open) {
      fds[nfds++] = {stderr_read.get(), POLLIN, 0};
    }
    const nfds_t stdin_idx = stdin_open ? nfds : 3;
    if (stdin_open) {
      fds[nfds++] = {stdin_write.get(), POLLOUT, 0};
    }

    const int ready = poll(fds.data(), nfds, poll_timeout);
    if (ready < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (ready == 0) {
      result.timed_out = true;
      kill(-pid, SIGKILL);
      kill(pid, SIGKILL);
      break;
    }

    if (stdout_open && stdout_idx < 3 &&
        (fds[stdout_idx].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
      DrainPosixPipe(stdout_read.get(), true, options.max_stdout_bytes, result,
                     stdout_open);
      if (result.stdout_limit_exceeded) {
        kill(-pid, SIGKILL);
        kill(pid, SIGKILL);
        break;
      }
    }
    if (stderr_open && stderr_idx < 3 &&
        (fds[stderr_idx].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
      DrainPosixPipe(stderr_read.get(), false, options.max_stderr_bytes, result,
                     stderr_open);
    }
    if (stdin_open && stdin_idx < 3) {
      if ((fds[stdin_idx].revents & (POLLERR | POLLHUP)) != 0) {
        stdin_open = false;
        stdin_write.Reset();
      } else if ((fds[stdin_idx].revents & POLLOUT) != 0) {
        while (stdin_offset < options.stdin_size) {
          const std::size_t chunk =
              std::min<std::size_t>(kPipeChunkBytes,
                                    options.stdin_size - stdin_offset);
          const ssize_t written = write(
              stdin_write.get(), options.stdin_data + stdin_offset, chunk);
          if (written < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            stdin_open = false;
            stdin_write.Reset();
            break;
          }
          if (written == 0) {
            stdin_open = false;
            stdin_write.Reset();
            break;
          }
          stdin_offset += static_cast<std::size_t>(written);
        }
        if (stdin_open && stdin_offset >= options.stdin_size) {
          stdin_open = false;
          stdin_write.Reset();
        }
      }
    }
  }

  stdin_write.Reset();
  stdout_read.Reset();
  stderr_read.Reset();

  if (has_timeout && !result.timed_out && !result.stdout_limit_exceeded) {
    int status = 0;
    for (;;) {
      const pid_t w = waitpid(pid, &status, WNOHANG);
      if (w == pid) {
        if (WIFEXITED(status)) {
          result.exit_code = WEXITSTATUS(status);
        }
        return result;
      }
      if (w < 0 && errno != EINTR) {
        return result;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        result.timed_out = true;
        kill(pid, SIGKILL);
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }

  const int status = WaitChildStatus(pid);
  if (!result.timed_out && !result.stdout_limit_exceeded && status >= 0 &&
      WIFEXITED(status)) {
    result.exit_code = WEXITSTATUS(status);
  }
  return result;
#endif
}

}  // namespace overtone::core
