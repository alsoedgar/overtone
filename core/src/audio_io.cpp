#include "overtone/core/audio_io.h"

#include "overtone/core/dsp.h"
#include "overtone/core/wav.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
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
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace overtone::core {
namespace {

constexpr std::size_t kSniffBytes = 512;
constexpr std::size_t kPipeChunkBytes = 65536;
constexpr std::size_t kMaxProbeBytes = 65536;

std::string ToLowerAscii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

AudioFormat DetectFormatFromExtension(const std::string& path) {
  const std::string ext =
      ToLowerAscii(std::filesystem::path(path).extension().string());
  if (ext == ".wav") return AudioFormat::kWav;
  if (ext == ".flac") return AudioFormat::kFlac;
  if (ext == ".ogg" || ext == ".oga") return AudioFormat::kOgg;
  if (ext == ".opus") return AudioFormat::kOpus;
  if (ext == ".mp3") return AudioFormat::kMp3;
  if (ext == ".m4a" || ext == ".mp4" || ext == ".aac") return AudioFormat::kM4a;
  return AudioFormat::kUnknown;
}

std::string ResolveFfprobePath(const DecodeOptions& options) {
  if (options.ffprobe_path != "ffprobe" || options.ffmpeg_path == "ffmpeg") {
    return options.ffprobe_path;
  }
  const std::filesystem::path ff(options.ffmpeg_path);
  if (ff.has_parent_path()) {
    const std::string probe_name =
        (ToLowerAscii(ff.extension().string()) == ".exe") ? "ffprobe.exe"
                                                          : "ffprobe";
    return (ff.parent_path() / probe_name).string();
  }
  return options.ffprobe_path;
}

std::string FormatMissingFfmpegError(AudioFormat format,
                                     const std::string& path,
                                     const std::string& ffmpeg_path,
                                     bool writing) {
  const std::string action = writing ? "write" : "decode";
  return "Cannot " + action + " " + AudioFormatName(format) + " file '" + path +
         "': ffmpeg ('" + ffmpeg_path +
         "') is not available. Convert the file to WAV or install ffmpeg and "
         "ensure it is on PATH.";
}

AudioBuffer ConvertChannels(const AudioBuffer& input, int target_channels) {
  if (target_channels <= 0 || input.channels == target_channels) {
    return input;
  }
  if (target_channels == 1) {
    return input.ToMono();
  }
  if (input.channels == 1 && target_channels == 2) {
    AudioBuffer out;
    out.sample_rate = input.sample_rate;
    out.channels = 2;
    const std::size_t frames = input.num_frames();
    out.samples.resize(frames * 2);
    for (std::size_t i = 0; i < frames; ++i) {
      const float s = input.samples[i];
      out.samples[i * 2] = s;
      out.samples[i * 2 + 1] = s;
    }
    return out;
  }
  throw std::runtime_error("Unsupported channel conversion from " +
                           std::to_string(input.channels) + " to " +
                           std::to_string(target_channels));
}

struct ProcessResult {
  bool spawned = false;
  bool limit_exceeded = false;
  int exit_code = -1;
  std::vector<std::uint8_t> stdout_bytes;
};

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

  HANDLE* put() {
    Reset();
    return &handle_;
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

std::wstring Utf8ToWide(const std::string& s) {
  if (s.empty()) return {};
  if (s.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Argument too long for Windows process launch");
  }
  const int needed =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                          static_cast<int>(s.size()), nullptr, 0);
  if (needed <= 0) {
    throw std::runtime_error("Invalid UTF-8 string in process argument");
  }
  std::wstring out(static_cast<std::size_t>(needed), L'\0');
  MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                      static_cast<int>(s.size()), out.data(), needed);
  return out;
}

// Follows CommandLineToArgvW quoting rules; no shell is invoked.
std::wstring QuoteWindowsArg(const std::wstring& arg) {
  const bool needs_quotes =
      arg.empty() || arg.find_first_of(L" \t\n\v\"") != std::wstring::npos;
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

std::wstring BuildWindowsCommandLine(const std::vector<std::string>& args) {
  std::wstring cmd;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmd.push_back(L' ');
    cmd += QuoteWindowsArg(Utf8ToWide(args[i]));
  }
  return cmd;
}

ProcessResult RunProcessCaptureStdout(const std::vector<std::string>& args,
                                      std::size_t max_bytes,
                                      bool capture_stdout) {
  ProcessResult result;
  if (args.empty()) return result;

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.lpSecurityDescriptor = nullptr;
  sa.bInheritHandle = TRUE;

  UniqueHandle stdin_nul(CreateFileW(L"NUL", GENERIC_READ,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                     nullptr));
  UniqueHandle stderr_nul(CreateFileW(L"NUL", GENERIC_WRITE,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                      nullptr));
  if (!stdin_nul.valid() || !stderr_nul.valid()) {
    return result;
  }

  UniqueHandle stdout_read;
  UniqueHandle stdout_write;
  if (capture_stdout) {
    HANDLE r = nullptr;
    HANDLE w = nullptr;
    if (!CreatePipe(&r, &w, &sa, 0)) {
      return result;
    }
    stdout_read.Reset(r);
    stdout_write.Reset(w);
    SetHandleInformation(stdout_read.get(), HANDLE_FLAG_INHERIT, 0);
  } else {
    stdout_write.Reset(CreateFileW(L"NUL", GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                   nullptr));
    if (!stdout_write.valid()) {
      return result;
    }
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = stdin_nul.get();
  si.hStdOutput = stdout_write.get();
  si.hStdError = stderr_nul.get();

  PROCESS_INFORMATION pi{};
  std::wstring cmdline = BuildWindowsCommandLine(args);
  const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr,
                                 TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si,
                                 &pi);
  if (!ok) {
    return result;
  }

  UniqueHandle proc_handle(pi.hProcess);
  UniqueHandle thread_handle(pi.hThread);
  // Release child ends so ReadFile observes EOF when the child exits.
  stdout_write.Reset();
  stdin_nul.Reset();
  stderr_nul.Reset();
  result.spawned = true;

  if (capture_stdout) {
    std::array<std::uint8_t, kPipeChunkBytes> buf{};
    DWORD bytes_read = 0;
    while (ReadFile(stdout_read.get(), buf.data(),
                    static_cast<DWORD>(buf.size()), &bytes_read, nullptr) &&
           bytes_read > 0) {
      if (max_bytes > 0 &&
          (bytes_read > max_bytes ||
           result.stdout_bytes.size() > max_bytes - bytes_read)) {
        result.limit_exceeded = true;
        TerminateProcess(proc_handle.get(), 1);
        break;
      }
      result.stdout_bytes.insert(result.stdout_bytes.end(), buf.data(),
                                 buf.data() + bytes_read);
    }
    stdout_read.Reset();
  }

  WaitForSingleObject(proc_handle.get(), INFINITE);
  DWORD code = 1;
  if (GetExitCodeProcess(proc_handle.get(), &code)) {
    result.exit_code = static_cast<int>(code);
  }
  return result;
}

ProcessResult RunProcessWithFloatStdin(const std::vector<std::string>& args,
                                       const std::vector<float>& samples) {
  ProcessResult result;
  if (args.empty()) return result;

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.lpSecurityDescriptor = nullptr;
  sa.bInheritHandle = TRUE;

  UniqueHandle stdout_nul(CreateFileW(L"NUL", GENERIC_WRITE,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                      nullptr));
  UniqueHandle stderr_nul(CreateFileW(L"NUL", GENERIC_WRITE,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                      nullptr));
  if (!stdout_nul.valid() || !stderr_nul.valid()) {
    return result;
  }

  HANDLE r = nullptr;
  HANDLE w = nullptr;
  if (!CreatePipe(&r, &w, &sa, 0)) {
    return result;
  }
  UniqueHandle stdin_read(r);
  UniqueHandle stdin_write(w);
  SetHandleInformation(stdin_write.get(), HANDLE_FLAG_INHERIT, 0);

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = stdin_read.get();
  si.hStdOutput = stdout_nul.get();
  si.hStdError = stderr_nul.get();

  PROCESS_INFORMATION pi{};
  std::wstring cmdline = BuildWindowsCommandLine(args);
  const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr,
                                 TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si,
                                 &pi);
  if (!ok) {
    return result;
  }

  UniqueHandle proc_handle(pi.hProcess);
  UniqueHandle thread_handle(pi.hThread);
  stdin_read.Reset();
  stdout_nul.Reset();
  stderr_nul.Reset();
  result.spawned = true;

  std::array<float, 4096> chunk{};
  std::size_t offset = 0;
  bool pipe_ok = true;
  while (pipe_ok && offset < samples.size()) {
    const std::size_t n = std::min(chunk.size(), samples.size() - offset);
    for (std::size_t i = 0; i < n; ++i) {
      const float s = samples[offset + i];
      chunk[i] = std::isfinite(s) ? s : 0.0f;
    }
    const std::uint8_t* ptr = reinterpret_cast<const std::uint8_t*>(chunk.data());
    std::size_t remaining = n * sizeof(float);
    while (remaining > 0) {
      DWORD written = 0;
      if (!WriteFile(stdin_write.get(), ptr, static_cast<DWORD>(remaining),
                     &written, nullptr) ||
          written == 0) {
        pipe_ok = false;
        break;
      }
      ptr += written;
      remaining -= written;
    }
    offset += n;
  }
  stdin_write.Reset();

  WaitForSingleObject(proc_handle.get(), INFINITE);
  DWORD code = 1;
  if (GetExitCodeProcess(proc_handle.get(), &code)) {
    result.exit_code = static_cast<int>(code);
  }
  return result;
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

int WaitChild(pid_t pid) {
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return -1;
  }
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return -1;
}

ProcessResult RunProcessCaptureStdout(const std::vector<std::string>& args,
                                      std::size_t max_bytes,
                                      bool capture_stdout) {
  ProcessResult result;
  if (args.empty()) return result;

  int pipe_fds[2] = {-1, -1};
  if (capture_stdout && pipe(pipe_fds) != 0) {
    return result;
  }
  UniqueFd stdout_read(pipe_fds[0]);
  UniqueFd stdout_write(pipe_fds[1]);

  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  const pid_t pid = fork();
  if (pid < 0) {
    return result;
  }
  if (pid == 0) {
    const int dev_null_in = open("/dev/null", O_RDONLY);
    const int dev_null_out = open("/dev/null", O_WRONLY);
    if (dev_null_in >= 0) {
      dup2(dev_null_in, STDIN_FILENO);
      close(dev_null_in);
    }
    if (dev_null_out >= 0) {
      dup2(dev_null_out, STDERR_FILENO);
      if (!capture_stdout) {
        dup2(dev_null_out, STDOUT_FILENO);
      }
      close(dev_null_out);
    }
    if (capture_stdout) {
      dup2(stdout_write.get(), STDOUT_FILENO);
      stdout_read.Reset();
      stdout_write.Reset();
    }
    execvp(argv[0], argv.data());
    _exit(127);
  }

  stdout_write.Reset();
  result.spawned = true;

  if (capture_stdout) {
    std::array<std::uint8_t, kPipeChunkBytes> buf{};
    for (;;) {
      const ssize_t n = read(stdout_read.get(), buf.data(), buf.size());
      if (n < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (n == 0) break;
      const std::size_t count = static_cast<std::size_t>(n);
      if (max_bytes > 0 &&
          (count > max_bytes ||
           result.stdout_bytes.size() > max_bytes - count)) {
        result.limit_exceeded = true;
        kill(pid, SIGKILL);
        break;
      }
      result.stdout_bytes.insert(result.stdout_bytes.end(), buf.data(),
                                 buf.data() + count);
    }
    stdout_read.Reset();
  }

  result.exit_code = WaitChild(pid);
  if (result.exit_code == 127) {
    result.spawned = false;
  }
  return result;
}

ProcessResult RunProcessWithFloatStdin(const std::vector<std::string>& args,
                                       const std::vector<float>& samples) {
  ProcessResult result;
  if (args.empty()) return result;

  int pipe_fds[2] = {-1, -1};
  if (pipe(pipe_fds) != 0) {
    return result;
  }
  UniqueFd stdin_read(pipe_fds[0]);
  UniqueFd stdin_write(pipe_fds[1]);

  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  const pid_t pid = fork();
  if (pid < 0) {
    return result;
  }
  if (pid == 0) {
    const int dev_null_out = open("/dev/null", O_WRONLY);
    if (dev_null_out >= 0) {
      dup2(dev_null_out, STDOUT_FILENO);
      dup2(dev_null_out, STDERR_FILENO);
      close(dev_null_out);
    }
    dup2(stdin_read.get(), STDIN_FILENO);
    stdin_read.Reset();
    stdin_write.Reset();
    execvp(argv[0], argv.data());
    _exit(127);
  }

  stdin_read.Reset();
  result.spawned = true;

  std::array<float, 4096> chunk{};
  std::size_t offset = 0;
  bool pipe_ok = true;
  while (pipe_ok && offset < samples.size()) {
    const std::size_t n = std::min(chunk.size(), samples.size() - offset);
    for (std::size_t i = 0; i < n; ++i) {
      const float s = samples[offset + i];
      chunk[i] = std::isfinite(s) ? s : 0.0f;
    }
    const std::uint8_t* ptr = reinterpret_cast<const std::uint8_t*>(chunk.data());
    std::size_t remaining = n * sizeof(float);
    while (remaining > 0) {
      const ssize_t written = write(stdin_write.get(), ptr, remaining);
      if (written < 0) {
        if (errno == EINTR) continue;
        pipe_ok = false;
        break;
      }
      if (written == 0) {
        pipe_ok = false;
        break;
      }
      ptr += static_cast<std::size_t>(written);
      remaining -= static_cast<std::size_t>(written);
    }
    offset += n;
  }
  stdin_write.Reset();

  result.exit_code = WaitChild(pid);
  if (result.exit_code == 127) {
    result.spawned = false;
  }
  return result;
}

#endif

bool ProbeAudioStreamParams(const std::string& ffprobe_path,
                            const std::string& path, int& sample_rate,
                            int& channels) {
  const std::vector<std::string> args = {
      ffprobe_path,
      "-v",
      "error",
      "-select_streams",
      "a:0",
      "-show_entries",
      "stream=sample_rate,channels",
      "-of",
      "default=noprint_wrappers=1:nokey=0",
      path,
  };
  const ProcessResult res =
      RunProcessCaptureStdout(args, kMaxProbeBytes, true);
  if (!res.spawned || res.limit_exceeded || res.exit_code != 0) {
    return false;
  }

  const std::string text(reinterpret_cast<const char*>(res.stdout_bytes.data()),
                         res.stdout_bytes.size());
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    constexpr const char* kSrPrefix = "sample_rate=";
    constexpr const char* kChPrefix = "channels=";
    try {
      if (line.rfind(kSrPrefix, 0) == 0) {
        sample_rate = std::stoi(line.substr(std::strlen(kSrPrefix)));
      } else if (line.rfind(kChPrefix, 0) == 0) {
        channels = std::stoi(line.substr(std::strlen(kChPrefix)));
      }
    } catch (const std::exception&) {
      return false;
    }
  }
  return sample_rate > 0 && channels > 0;
}

}  // namespace

const char* AudioFormatName(AudioFormat format) {
  switch (format) {
    case AudioFormat::kWav:
      return "WAV";
    case AudioFormat::kFlac:
      return "FLAC";
    case AudioFormat::kOgg:
      return "OGG";
    case AudioFormat::kOpus:
      return "Opus";
    case AudioFormat::kMp3:
      return "MP3";
    case AudioFormat::kM4a:
      return "M4A";
    case AudioFormat::kUnknown:
    default:
      return "unknown";
  }
}

AudioFormat DetectAudioFormatFromBytes(const std::uint8_t* data,
                                       std::size_t size) {
  if (data == nullptr || size == 0) return AudioFormat::kUnknown;

  if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
      std::memcmp(data + 8, "WAVE", 4) == 0) {
    return AudioFormat::kWav;
  }
  if (size >= 4 && std::memcmp(data, "fLaC", 4) == 0) {
    return AudioFormat::kFlac;
  }
  if (size >= 4 && std::memcmp(data, "OggS", 4) == 0) {
    // RFC 7845: Ogg page segment count is at byte 26; packet payload follows.
    if (size >= 27) {
      const std::size_t payload_offset = 27u + static_cast<std::size_t>(data[26]);
      if (size >= payload_offset + 8u &&
          std::memcmp(data + payload_offset, "OpusHead", 8) == 0) {
        return AudioFormat::kOpus;
      }
    }
    return AudioFormat::kOgg;
  }
  if (size >= 3 && std::memcmp(data, "ID3", 3) == 0) {
    return AudioFormat::kMp3;
  }
  if (size >= 2 && data[0] == 0xFFu && (data[1] & 0xE0u) == 0xE0u) {
    const std::uint8_t version = static_cast<std::uint8_t>((data[1] >> 3) & 0x03u);
    const std::uint8_t layer = static_cast<std::uint8_t>((data[1] >> 1) & 0x03u);
    if (version != 0x01u && layer == 0x01u) {
      return AudioFormat::kMp3;
    }
  }
  if (size >= 12 && std::memcmp(data + 4, "ftyp", 4) == 0) {
    static constexpr std::array<const char*, 9> kBrands = {
        "M4A ", "M4B ", "M4P ", "M4V ", "mp41", "mp42", "isom", "iso2", "dash"};
    for (const char* brand : kBrands) {
      if (std::memcmp(data + 8, brand, 4) == 0) {
        return AudioFormat::kM4a;
      }
    }
  }
  return AudioFormat::kUnknown;
}

AudioFormat DetectAudioFormat(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (in) {
    std::array<std::uint8_t, kSniffBytes> header{};
    in.read(reinterpret_cast<char*>(header.data()),
            static_cast<std::streamsize>(header.size()));
    const std::size_t bytes_read = static_cast<std::size_t>(in.gcount());
    const AudioFormat sniffed =
        DetectAudioFormatFromBytes(header.data(), bytes_read);
    if (sniffed != AudioFormat::kUnknown) {
      return sniffed;
    }
  }
  return DetectFormatFromExtension(path);
}

bool IsFfmpegAvailable(const std::string& ffmpeg_path) {
  if (ffmpeg_path.empty()) return false;
  const ProcessResult res =
      RunProcessCaptureStdout({ffmpeg_path, "-version"}, 0, false);
  return res.spawned && res.exit_code == 0;
}

AudioBuffer WavDecoder::Decode(const std::string& path,
                               const DecodeOptions& options) const {
  AudioBuffer buf = ReadWav(path);
  buf = ConvertChannels(buf, options.target_channels);
  if (options.target_sample_rate > 0 &&
      buf.sample_rate != options.target_sample_rate) {
    buf = ResampleAudio(buf, options.target_sample_rate);
  }
  if (options.max_bytes > 0 &&
      buf.samples.size() > options.max_bytes / sizeof(float)) {
    throw std::runtime_error("Decoded WAV buffer exceeds max_bytes limit: " +
                             path);
  }
  return buf;
}

AudioBuffer FfmpegDecoder::Decode(const std::string& path,
                                  const DecodeOptions& options) const {
  const AudioFormat format = DetectAudioFormat(path);
  if (!IsFfmpegAvailable(options.ffmpeg_path)) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, options.ffmpeg_path, false));
  }

  int sample_rate = options.target_sample_rate;
  int channels = options.target_channels;
  if (sample_rate <= 0 || channels <= 0) {
    int probed_sr = 0;
    int probed_ch = 0;
    const std::string ffprobe = ResolveFfprobePath(options);
    if (!ProbeAudioStreamParams(ffprobe, path, probed_sr, probed_ch)) {
      throw std::runtime_error(
          "Failed to probe " + std::string(AudioFormatName(format)) +
          " stream metadata for '" + path + "' using '" + ffprobe +
          "'. Convert the file to WAV or install ffmpeg/ffprobe.");
    }
    if (sample_rate <= 0) sample_rate = probed_sr;
    if (channels <= 0) channels = probed_ch;
  }

  std::vector<std::string> args = {
      options.ffmpeg_path,
      "-nostdin",
      "-v",
      "error",
      "-i",
      path,
      "-vn",
      "-sn",
      "-dn",
  };
  if (options.target_sample_rate > 0) {
    args.push_back("-ar");
    args.push_back(std::to_string(options.target_sample_rate));
  }
  if (options.target_channels > 0) {
    args.push_back("-ac");
    args.push_back(std::to_string(options.target_channels));
  }
  args.push_back("-f");
  args.push_back("f32le");
  args.push_back("-acodec");
  args.push_back("pcm_f32le");
  args.push_back("pipe:1");

  const ProcessResult res =
      RunProcessCaptureStdout(args, options.max_bytes, true);
  if (!res.spawned) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, options.ffmpeg_path, false));
  }
  if (res.limit_exceeded) {
    throw std::runtime_error(
        "Decoded " + std::string(AudioFormatName(format)) + " audio from '" +
        path + "' exceeded max_bytes limit (" +
        std::to_string(options.max_bytes) + " bytes)");
  }
  if (res.exit_code != 0) {
    throw std::runtime_error(
        "ffmpeg failed to decode " + std::string(AudioFormatName(format)) +
        " file '" + path + "' (exit code " + std::to_string(res.exit_code) +
        "). Convert the file to WAV or verify the input file is valid.");
  }

  const std::size_t frame_bytes =
      sizeof(float) * static_cast<std::size_t>(channels);
  if ((res.stdout_bytes.size() % frame_bytes) != 0) {
    throw std::runtime_error(
        "Decoded PCM stream for " + std::string(AudioFormatName(format)) +
        " file '" + path + "' is not frame-aligned");
  }

  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = channels;
  const std::size_t sample_count = res.stdout_bytes.size() / sizeof(float);
  out.samples.resize(sample_count);
  if (sample_count > 0) {
    std::memcpy(out.samples.data(), res.stdout_bytes.data(),
                sample_count * sizeof(float));
  }
  return out;
}

AudioBuffer ReadAudio(const std::string& path, const DecodeOptions& options) {
  const AudioFormat format = DetectAudioFormat(path);
  if (format == AudioFormat::kWav) {
    WavDecoder decoder;
    return decoder.Decode(path, options);
  }
  if (options.allow_ffmpeg) {
    FfmpegDecoder decoder;
    return decoder.Decode(path, options);
  }
  throw std::runtime_error(
      "Cannot decode " + std::string(AudioFormatName(format)) + " file '" +
      path +
      "' without ffmpeg enabled. Convert the file to WAV or enable/install "
      "ffmpeg.");
}

void WriteAudio(const std::string& path, const AudioBuffer& audio,
                bool allow_ffmpeg, const std::string& ffmpeg_path) {
  const AudioFormat format = DetectFormatFromExtension(path);
  if (format == AudioFormat::kWav) {
    WriteWavPcm16(path, audio);
    return;
  }
  if (!allow_ffmpeg) {
    throw std::runtime_error(
        "Cannot write " + std::string(AudioFormatName(format)) + " file '" +
        path +
        "' without ffmpeg enabled. Export as WAV or enable/install ffmpeg.");
  }
  if (audio.channels <= 0 || audio.channels > 65535 || audio.sample_rate <= 0) {
    throw std::invalid_argument("Invalid AudioBuffer for WriteAudio");
  }
  if (!IsFfmpegAvailable(ffmpeg_path)) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, ffmpeg_path, true));
  }

  const std::vector<std::string> args = {
      ffmpeg_path,
      "-y",
      "-v",
      "error",
      "-f",
      "f32le",
      "-ar",
      std::to_string(audio.sample_rate),
      "-ac",
      std::to_string(audio.channels),
      "-i",
      "pipe:0",
      path,
  };
  const ProcessResult res = RunProcessWithFloatStdin(args, audio.samples);
  if (!res.spawned) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, ffmpeg_path, true));
  }
  if (res.exit_code != 0) {
    throw std::runtime_error(
        "ffmpeg failed to write " + std::string(AudioFormatName(format)) +
        " file '" + path + "' (exit code " + std::to_string(res.exit_code) +
        "). Export as WAV or check the output path.");
  }
}

}  // namespace overtone::core
