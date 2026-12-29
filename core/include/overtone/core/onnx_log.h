#ifndef OVT_CORE_ONNX_LOG_H_
#define OVT_CORE_ONNX_LOG_H_

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace overtone::core::onnx_log {

// Only summarize known startup diagnostics. Unknown warnings, provider
// failures and errors must always reach stderr, even on repeated runs.
class StartupWarnings {
 public:
  std::string_view Summarize(std::string_view message) {
    constexpr std::string_view fold =
        "Could not find a CPU kernel and hence can't constant fold ";
    if (message.substr(0, fold.size()) == fold) {
      const auto op = message.substr(fold.size());
      if (op.find("Sin node '") == 0 || op.find("Cos node '") == 0) {
        return Once(1, "Some Sin/Cos operations need runtime evaluation.");
      }
    }
    if ((message.find(" Memcpy nodes are added to the graph ") !=
             std::string_view::npos &&
         message.find("CUDAExecutionProvider") != std::string_view::npos) ||
        message.find("Some nodes were not assigned to the preferred "
                     "execution providers") == 0 ||
        message.find("Rerunning with verbose output on a non-minimal build "
                     "will show node assignments") == 0) {
      return Once(2, "Mixed device placement or memory copies may affect "
                     "performance.");
    }
    if ((message.find("ScatterND with reduction=='none'") == 0 ||
         message.find("ScatterND with reduction='none'") == 0) &&
        message.find("only guarantees to be correct if indices are not "
                     "duplicated") != std::string_view::npos) {
      return Once(4, "ScatterND requires unique indices for correct results.");
    }
    return message;
  }

 private:
  std::string_view Once(unsigned bit, std::string_view summary) {
    return (seen_.fetch_or(bit, std::memory_order_relaxed) & bit)
               ? std::string_view{}
               : summary;
  }

  std::atomic<unsigned> seen_{0};
};

#ifdef OVT_USE_ONNXRUNTIME
inline bool FullDiagnostics() {
#ifdef _MSC_VER
  char* value = nullptr;
  if (_dupenv_s(&value, nullptr, "OVERTONE_ONNX_LOG") != 0) return false;
  const bool full = value && std::string_view(value) == "full";
  std::free(value);
  return full;
#else
  const char* value = std::getenv("OVERTONE_ONNX_LOG");
  return value && std::string_view(value) == "full";
#endif
}

// ORT shares the first environment's logger across sessions. Keep its state
// independent of the lifetime of any individual model.
inline void ORT_API_CALL Log(void*, OrtLoggingLevel level, const char*,
                             const char* id, const char* location,
                             const char* message) noexcept {
  static StartupWarnings warnings;
  static const bool full = FullDiagnostics();
  if (!full && level == ORT_LOGGING_LEVEL_WARNING && message) {
    const auto text = warnings.Summarize(message);
    if (text.empty()) return;
    if (text.data() != message) {
      std::fprintf(stderr, "[ONNX] %.*s\n", static_cast<int>(text.size()),
                   text.data());
      return;
    }
  }
  const char* label = level >= ORT_LOGGING_LEVEL_ERROR ? "error" : "warning";
  std::fprintf(stderr, "[ONNX %s %s] %s %s\n", label, id ? id : "",
               location ? location : "", message ? message : "");
}
#endif

}  // namespace overtone::core::onnx_log

#endif  // OVT_CORE_ONNX_LOG_H_
