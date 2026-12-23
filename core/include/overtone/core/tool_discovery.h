#ifndef OVT_CORE_TOOL_DISCOVERY_H_
#define OVT_CORE_TOOL_DISCOVERY_H_

#include <string>
#include <vector>

namespace overtone::core {

struct DiscoveredTool {
  std::string executable;
  std::vector<std::string> prefix_args;
  bool auto_detected = false;
  bool found = false;
};

// Discovers an external CLI tool (yt-dlp, ffmpeg, ffprobe, curl) across:
// explicit path, local tools/ dirs, .venv/, PATH, per-user Overtone data dir,
// platform package managers, and (for yt-dlp only) `python -m yt_dlp`.
DiscoveredTool DiscoverTool(const std::string& tool_name,
                            const std::string& explicit_path = "",
                            const std::string& studio_root = "");

// Discovers a JavaScript runtime (node, deno, bun, qjs) for yt-dlp.
std::string DiscoverJsRuntime(const std::string& studio_root = "");

// Discovers a Python interpreter for optional faster-whisper captions.
std::string DiscoverCaptionPython(const std::string& explicit_path = "",
                                  const std::string& studio_root = "");

}  // namespace overtone::core

#endif  // OVT_CORE_TOOL_DISCOVERY_H_
