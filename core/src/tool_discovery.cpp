#include "overtone/core/tool_discovery.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "overtone/core/process.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <cstdint>
#else
#include <unistd.h>
#endif

namespace overtone::core {
namespace {

namespace fs = std::filesystem;

constexpr int kProbeTimeoutMs = 5000;

std::string PathToUtf8(const fs::path& p) {
  const std::u8string u8 = p.generic_u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string ToLowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

bool StartsWithInsensitive(std::string_view s, std::string_view prefix) {
  if (s.size() < prefix.size()) return false;
  return ToLowerAscii(s.substr(0, prefix.size())) == ToLowerAscii(prefix);
}

bool EndsWithInsensitive(std::string_view s, std::string_view suffix) {
  if (s.size() < suffix.size()) return false;
  return ToLowerAscii(s.substr(s.size() - suffix.size())) ==
         ToLowerAscii(suffix);
}

bool IsRegularFileNoThrow(const fs::path& p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec) && !ec;
}

bool IsDirNoThrow(const fs::path& p) {
  std::error_code ec;
  return fs::is_directory(p, ec) && !ec;
}

bool IsRunnablePath(const fs::path& p) {
  if (p.empty() || !IsRegularFileNoThrow(p)) return false;
  return IsExecutableAvailable(PathToUtf8(p));
}

fs::path GetEnvPath(const char* name) {
#if defined(_MSC_VER)
  char* buf = nullptr;
  std::size_t len = 0;
  if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return {};
  fs::path result = (buf[0] != '\0') ? fs::path(buf) : fs::path{};
  std::free(buf);
  return result;
#else
  const char* val = std::getenv(name);
  return (val != nullptr && val[0] != '\0') ? fs::path(val) : fs::path{};
#endif
}

fs::path GetExecutableDir() {
#if defined(_WIN32)
  std::vector<wchar_t> buf(MAX_PATH);
  for (;;) {
    const DWORD written =
        GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (written == 0) return {};
    if (written < buf.size()) {
      return fs::path(std::wstring(buf.data(), written)).parent_path();
    }
    if (buf.size() >= 32768) return {};
    buf.resize(buf.size() * 2);
  }
#elif defined(__APPLE__)
  std::uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  if (size == 0) return {};
  std::string buf(size, '\0');
  if (_NSGetExecutablePath(buf.data(), &size) != 0) return {};
  std::error_code ec;
  const fs::path canon = fs::weakly_canonical(fs::path(buf.c_str()), ec);
  return (ec ? fs::path(buf.c_str()) : canon).parent_path();
#else
  std::vector<char> buf(4096);
  const ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size() - 1);
  if (n <= 0) return {};
  buf[static_cast<std::size_t>(n)] = '\0';
  return fs::path(buf.data()).parent_path();
#endif
}

fs::path GetCwdSafe() {
  std::error_code ec;
  const fs::path cwd = fs::current_path(ec);
  return ec ? fs::path{} : cwd;
}

std::string ExeFilename(const std::string& tool_name) {
#if defined(_WIN32)
  if (!EndsWithInsensitive(tool_name, ".exe")) {
    return tool_name + ".exe";
  }
#endif
  return tool_name;
}

std::vector<fs::path> ListMatchingSubdirs(const fs::path& parent,
                                          std::string_view dir_prefix) {
  std::vector<fs::path> matches;
  if (parent.empty() || !IsDirNoThrow(parent)) return matches;
  std::error_code ec;
  const fs::directory_iterator end;
  fs::directory_iterator it(
      parent, fs::directory_options::skip_permission_denied, ec);
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code d_ec;
    if (!it->is_directory(d_ec) || d_ec) continue;
    const std::string name = PathToUtf8(it->path().filename());
    if (dir_prefix.empty() || StartsWithInsensitive(name, dir_prefix)) {
      matches.push_back(it->path());
    }
  }
  std::sort(matches.begin(), matches.end(), std::greater<fs::path>());
  return matches;
}

fs::path FindMatchingFileInDir(const fs::path& dir,
                               std::string_view file_prefix,
                               std::string_view file_suffix) {
  if (dir.empty() || !IsDirNoThrow(dir)) return {};
  std::vector<fs::path> matches;
  std::error_code ec;
  const fs::directory_iterator end;
  fs::directory_iterator it(
      dir, fs::directory_options::skip_permission_denied, ec);
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code f_ec;
    if (!it->is_regular_file(f_ec) || f_ec) continue;
    const std::string name = PathToUtf8(it->path().filename());
    if (StartsWithInsensitive(name, file_prefix) &&
        EndsWithInsensitive(name, file_suffix) &&
        IsExecutableAvailable(PathToUtf8(it->path()))) {
      matches.push_back(it->path());
    }
  }
  if (matches.empty()) return {};
  std::sort(matches.begin(), matches.end(), std::greater<fs::path>());
  return matches.front();
}

fs::path FindFileInSubdirGlob(const fs::path& parent,
                              std::string_view dir_prefix,
                              const fs::path& rel_file) {
  for (const auto& dir : ListMatchingSubdirs(parent, dir_prefix)) {
    const fs::path cand = dir / rel_file;
    if (IsRunnablePath(cand)) return cand;
  }
  return {};
}

fs::path FindImageioFfmpegInVenv(const fs::path& venv_dir) {
  if (venv_dir.empty() || !IsDirNoThrow(venv_dir)) return {};
#if defined(_WIN32)
  const fs::path bin_dir =
      venv_dir / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries";
  return FindMatchingFileInDir(bin_dir, "ffmpeg-", ".exe");
#else
  const fs::path lib_dir = venv_dir / "lib";
  for (const auto& py_dir : ListMatchingSubdirs(lib_dir, "python")) {
    const fs::path bin_dir =
        py_dir / "site-packages" / "imageio_ffmpeg" / "binaries";
    const fs::path hit = FindMatchingFileInDir(bin_dir, "ffmpeg-", "");
    if (!hit.empty()) return hit;
  }
  return {};
#endif
}

fs::path FindInDir(const fs::path& dir, const std::string& exe_name,
                   const std::string& tool_name) {
  if (dir.empty() || !IsDirNoThrow(dir)) return {};
  const fs::path direct = dir / exe_name;
  if (IsRunnablePath(direct)) return direct;
  if (tool_name == "ffmpeg" || tool_name == "ffprobe") {
    const fs::path nested = dir / "ffmpeg" / "bin" / exe_name;
    if (IsRunnablePath(nested)) return nested;
    for (const auto& sub : ListMatchingSubdirs(dir, "ffmpeg-")) {
      const fs::path cand = sub / "bin" / exe_name;
      if (IsRunnablePath(cand)) return cand;
    }
  }
  return {};
}

fs::path GetUserOvertoneToolsDir() {
#if defined(_WIN32)
  const fs::path localappdata = GetEnvPath("LOCALAPPDATA");
  return localappdata.empty() ? fs::path{}
                              : (localappdata / "overtone" / "tools");
#elif defined(__APPLE__)
  const fs::path home = GetEnvPath("HOME");
  return home.empty() ? fs::path{}
                      : (home / "Library" / "Application Support" /
                         "overtone" / "tools");
#else
  const fs::path xdg = GetEnvPath("XDG_DATA_HOME");
  if (!xdg.empty()) return xdg / "overtone" / "tools";
  const fs::path home = GetEnvPath("HOME");
  return home.empty() ? fs::path{}
                      : (home / ".local" / "share" / "overtone" / "tools");
#endif
}

std::vector<fs::path> BuildLocalToolDirs(const std::string& studio_root) {
  std::vector<fs::path> dirs;
  const fs::path exe_dir = GetExecutableDir();
  const fs::path cwd = GetCwdSafe();
  if (!exe_dir.empty()) {
    dirs.push_back(exe_dir / "tools");
    dirs.push_back(exe_dir / "bin");
  }
  if (!cwd.empty()) {
    dirs.push_back(cwd / "tools");
  }
  if (!studio_root.empty()) {
    dirs.push_back(fs::path(studio_root) / "tools");
  }
  return dirs;
}

std::vector<fs::path> BuildVenvDirs(const std::string& studio_root) {
  std::vector<fs::path> venvs;
  const fs::path exe_dir = GetExecutableDir();
  const fs::path cwd = GetCwdSafe();
  if (!exe_dir.empty()) venvs.push_back(exe_dir / ".venv");
  if (!studio_root.empty()) venvs.push_back(fs::path(studio_root) / ".venv");
  if (!cwd.empty()) venvs.push_back(cwd / ".venv");
  return venvs;
}

fs::path VenvBinDir(const fs::path& venv_dir) {
#if defined(_WIN32)
  return venv_dir / "Scripts";
#else
  return venv_dir / "bin";
#endif
}

fs::path FindInPlatformPackageManagers(const std::string& tool_name,
                                       const std::string& exe_name) {
#if defined(_WIN32)
  const fs::path appdata = GetEnvPath("APPDATA");
  const fs::path localappdata = GetEnvPath("LOCALAPPDATA");
  const fs::path userprofile = GetEnvPath("USERPROFILE");
  const fs::path programdata = GetEnvPath("ProgramData");

  if (!localappdata.empty()) {
    const fs::path wg_link =
        localappdata / "Microsoft" / "WinGet" / "Links" / exe_name;
    if (IsRunnablePath(wg_link)) return wg_link;
  }

  if (tool_name == "yt-dlp") {
    if (!localappdata.empty()) {
      const fs::path wg_hit = FindFileInSubdirGlob(
          localappdata / "Microsoft" / "WinGet" / "Packages", "yt-dlp.yt-dlp",
          "yt-dlp.exe");
      if (!wg_hit.empty()) return wg_hit;
    }
    if (!userprofile.empty()) {
      const fs::path scoop_shim = userprofile / "scoop" / "shims" / exe_name;
      if (IsRunnablePath(scoop_shim)) return scoop_shim;
      const fs::path scoop_app =
          userprofile / "scoop" / "apps" / "yt-dlp" / "current" / exe_name;
      if (IsRunnablePath(scoop_app)) return scoop_app;
    }
    if (!programdata.empty()) {
      const fs::path choco = programdata / "chocolatey" / "bin" / exe_name;
      if (IsRunnablePath(choco)) return choco;
    }
    const fs::path fixed_choco("C:/ProgramData/chocolatey/bin/yt-dlp.exe");
    if (IsRunnablePath(fixed_choco)) return fixed_choco;
    if (!appdata.empty()) {
      const fs::path hit = FindFileInSubdirGlob(
          appdata / "Python", "Python", fs::path("Scripts") / exe_name);
      if (!hit.empty()) return hit;
    }
    if (!localappdata.empty()) {
      const fs::path hit = FindFileInSubdirGlob(
          localappdata / "Programs" / "Python", "Python",
          fs::path("Scripts") / exe_name);
      if (!hit.empty()) return hit;
    }
    if (!userprofile.empty()) {
      const fs::path local_bin = userprofile / ".local" / "bin" / exe_name;
      if (IsRunnablePath(local_bin)) return local_bin;
    }
  } else if (tool_name == "ffmpeg" || tool_name == "ffprobe") {
    if (!localappdata.empty()) {
      const fs::path wg_root =
          localappdata / "Microsoft" / "WinGet" / "Packages";
      for (const auto& pkg : ListMatchingSubdirs(wg_root, "Gyan.FFmpeg")) {
        const fs::path hit =
            FindFileInSubdirGlob(pkg, "", fs::path("bin") / exe_name);
        if (!hit.empty()) return hit;
      }
    }
    if (!userprofile.empty()) {
      const fs::path scoop_shim = userprofile / "scoop" / "shims" / exe_name;
      if (IsRunnablePath(scoop_shim)) return scoop_shim;
      const fs::path scoop_app = userprofile / "scoop" / "apps" / "ffmpeg" /
                                 "current" / "bin" / exe_name;
      if (IsRunnablePath(scoop_app)) return scoop_app;
    }
    if (!programdata.empty()) {
      const fs::path choco = programdata / "chocolatey" / "bin" / exe_name;
      if (IsRunnablePath(choco)) return choco;
    }
    const fs::path fixed_choco =
        fs::path("C:/ProgramData/chocolatey/bin") / exe_name;
    if (IsRunnablePath(fixed_choco)) return fixed_choco;
    const fs::path fixed_ffmpeg = fs::path("C:/ffmpeg/bin") / exe_name;
    if (IsRunnablePath(fixed_ffmpeg)) return fixed_ffmpeg;
    const fs::path pf_ffmpeg =
        fs::path("C:/Program Files/ffmpeg/bin") / exe_name;
    if (IsRunnablePath(pf_ffmpeg)) return pf_ffmpeg;
    if (tool_name == "ffmpeg") {
      if (!appdata.empty()) {
        for (const auto& py_dir :
             ListMatchingSubdirs(appdata / "Python", "Python")) {
          const fs::path hit = FindMatchingFileInDir(
              py_dir / "site-packages" / "imageio_ffmpeg" / "binaries",
              "ffmpeg-", ".exe");
          if (!hit.empty()) return hit;
        }
      }
      if (!localappdata.empty()) {
        for (const auto& py_dir : ListMatchingSubdirs(
                 localappdata / "Programs" / "Python", "Python")) {
          const fs::path hit = FindMatchingFileInDir(
              py_dir / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries",
              "ffmpeg-", ".exe");
          if (!hit.empty()) return hit;
        }
      }
    }
  } else if (tool_name == "curl") {
    const fs::path sys_curl("C:/Windows/System32/curl.exe");
    if (IsRunnablePath(sys_curl)) return sys_curl;
  }
#else
  const fs::path home = GetEnvPath("HOME");
  std::vector<fs::path> dirs = {
      "/opt/homebrew/bin",
      "/usr/local/bin",
      "/home/linuxbrew/.linuxbrew/bin",
      "/snap/bin",
  };
  if (!home.empty()) {
    dirs.push_back(home / ".local" / "bin");
    if (tool_name == "yt-dlp") {
      dirs.push_back(home / ".local" / "share" / "pipx" / "venvs" / "yt-dlp" /
                     "bin");
    }
  }
  for (const auto& dir : dirs) {
    const fs::path hit = FindInDir(dir, exe_name, tool_name);
    if (!hit.empty()) return hit;
  }
  if (tool_name == "curl") {
    const fs::path sys_curl("/usr/bin/curl");
    if (IsRunnablePath(sys_curl)) return sys_curl;
  }
#endif
  return {};
}

bool ProbePythonYtdlp(const std::string& python_exe) {
  if (python_exe.empty() || !IsExecutableAvailable(python_exe)) return false;
  ProcessOptions opts;
  opts.timeout_ms = kProbeTimeoutMs;
  opts.capture_stdout = false;
  opts.capture_stderr = false;
  const ProcessResult res =
      RunProcess(python_exe, {"-m", "yt_dlp", "--version"}, opts);
  return res.spawned && !res.timed_out && res.exit_code == 0;
}

DiscoveredTool TryPythonModuleYtdlp(const std::string& studio_root) {
  std::vector<std::string> candidates;
  for (const auto& venv_dir : BuildVenvDirs(studio_root)) {
    const fs::path bin = VenvBinDir(venv_dir);
#if defined(_WIN32)
    const fs::path py = bin / "python.exe";
    if (IsRunnablePath(py)) candidates.push_back(PathToUtf8(py));
#else
    for (const char* name : {"python", "python3"}) {
      const fs::path py = bin / name;
      if (IsRunnablePath(py)) candidates.push_back(PathToUtf8(py));
    }
#endif
  }
  candidates.push_back("python3");
  candidates.push_back("python");

  std::unordered_set<std::string> seen;
  for (const auto& py : candidates) {
    const std::string key = ToLowerAscii(py);
    if (!seen.insert(key).second) continue;
    if (ProbePythonYtdlp(py)) {
      DiscoveredTool out;
      out.executable = py;
      out.prefix_args = {"-m", "yt_dlp"};
      out.auto_detected = true;
      out.found = true;
      return out;
    }
  }
  return {};
}

}  // namespace

DiscoveredTool DiscoverTool(const std::string& tool_name,
                            const std::string& explicit_path,
                            const std::string& studio_root) {
  DiscoveredTool result;
  result.executable = tool_name;
  if (tool_name.empty()) return result;

  // 1. Explicit path.
  if (!explicit_path.empty()) {
    result.executable = explicit_path;
    result.auto_detected = false;
    result.found = IsExecutableAvailable(explicit_path);
    return result;
  }

  const std::string exe_name = ExeFilename(tool_name);

  // 2. Local tools/ and bin/ directories.
  for (const auto& dir : BuildLocalToolDirs(studio_root)) {
    const fs::path hit = FindInDir(dir, exe_name, tool_name);
    if (!hit.empty()) {
      result.executable = PathToUtf8(hit);
      result.auto_detected = true;
      result.found = true;
      return result;
    }
  }

  // 3. Project .venv/ Scripts|bin (and imageio_ffmpeg binaries).
  for (const auto& venv_dir : BuildVenvDirs(studio_root)) {
    const fs::path hit = FindInDir(VenvBinDir(venv_dir), exe_name, tool_name);
    if (!hit.empty()) {
      result.executable = PathToUtf8(hit);
      result.auto_detected = true;
      result.found = true;
      return result;
    }
    if (tool_name == "ffmpeg") {
      const fs::path img_ff = FindImageioFfmpegInVenv(venv_dir);
      if (!img_ff.empty()) {
        result.executable = PathToUtf8(img_ff);
        result.auto_detected = true;
        result.found = true;
        return result;
      }
    }
  }

  // 4. System PATH.
  if (IsExecutableAvailable(tool_name)) {
    result.executable = tool_name;
    result.auto_detected = true;
    result.found = true;
    return result;
  }

  // 5. Per-user Overtone tools directory.
  const fs::path user_dir = GetUserOvertoneToolsDir();
  if (!user_dir.empty()) {
    const fs::path hit = FindInDir(user_dir, exe_name, tool_name);
    if (!hit.empty()) {
      result.executable = PathToUtf8(hit);
      result.auto_detected = true;
      result.found = true;
      return result;
    }
  }

  // 6. Platform package managers and standard install locations.
  const fs::path pkg_hit = FindInPlatformPackageManagers(tool_name, exe_name);
  if (!pkg_hit.empty()) {
    result.executable = PathToUtf8(pkg_hit);
    result.auto_detected = true;
    result.found = true;
    return result;
  }

  // 7. yt-dlp Python module fallback.
  if (tool_name == "yt-dlp") {
    const DiscoveredTool py_ytdlp = TryPythonModuleYtdlp(studio_root);
    if (py_ytdlp.found) return py_ytdlp;
  }

  return result;
}

std::string DiscoverJsRuntime(const std::string& studio_root) {
  static constexpr const char* kRuntimes[] = {"node", "deno", "bun", "qjs"};
  for (const char* rt : kRuntimes) {
    if (IsExecutableAvailable(rt)) return rt;
  }

  std::vector<fs::path> search_dirs = BuildLocalToolDirs(studio_root);
  const fs::path user_dir = GetUserOvertoneToolsDir();
  if (!user_dir.empty()) search_dirs.push_back(user_dir);

#if defined(_WIN32)
  const fs::path localappdata = GetEnvPath("LOCALAPPDATA");
  const fs::path userprofile = GetEnvPath("USERPROFILE");
  const fs::path programdata = GetEnvPath("ProgramData");
  search_dirs.push_back("C:/Program Files/nodejs");
  if (!localappdata.empty()) {
    search_dirs.push_back(localappdata / "Microsoft" / "WinGet" / "Links");
  }
  if (!userprofile.empty()) {
    search_dirs.push_back(userprofile / "scoop" / "shims");
    search_dirs.push_back(userprofile / ".deno" / "bin");
    search_dirs.push_back(userprofile / ".bun" / "bin");
  }
  if (!programdata.empty()) {
    search_dirs.push_back(programdata / "chocolatey" / "bin");
  }
#else
  const fs::path home = GetEnvPath("HOME");
  search_dirs.push_back("/opt/homebrew/bin");
  search_dirs.push_back("/usr/local/bin");
  search_dirs.push_back("/home/linuxbrew/.linuxbrew/bin");
  search_dirs.push_back("/snap/bin");
  if (!home.empty()) {
    search_dirs.push_back(home / ".local" / "bin");
    search_dirs.push_back(home / ".deno" / "bin");
    search_dirs.push_back(home / ".bun" / "bin");
  }
#endif

  for (const char* rt : kRuntimes) {
    const std::string exe_name = ExeFilename(rt);
    for (const auto& dir : search_dirs) {
      const fs::path cand = dir / exe_name;
      if (IsRunnablePath(cand)) return PathToUtf8(cand);
    }
  }
  return {};
}

std::string DiscoverCaptionPython(const std::string& explicit_path,
                                  const std::string& studio_root) {
  if (!explicit_path.empty()) return explicit_path;
  for (const auto& venv_dir : BuildVenvDirs(studio_root)) {
    const fs::path bin = VenvBinDir(venv_dir);
#if defined(_WIN32)
    const fs::path py = bin / "python.exe";
    if (IsRunnablePath(py)) return PathToUtf8(py);
#else
    for (const char* name : {"python", "python3"}) {
      const fs::path py = bin / name;
      if (IsRunnablePath(py)) return PathToUtf8(py);
    }
#endif
  }
  return {};
}

}  // namespace overtone::core
