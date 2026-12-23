#ifndef OVT_CORE_ONNX_EP_H_
#define OVT_CORE_ONNX_EP_H_

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>

#include <thread>
#include <unordered_map>
#endif

namespace overtone::core {
namespace onnx_ep_detail {

inline std::string ToLowerAscii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

inline bool EnvForcesCpu() {
  const char* val = std::getenv("OVERTONE_ONNX_DEVICE");
  if (val == nullptr || val[0] == '\0') return false;
  return ToLowerAscii(val) == "cpu";
}

}  // namespace onnx_ep_detail

inline std::vector<std::string> GetOnnxAvailableProviders() {
#ifdef OVT_USE_ONNXRUNTIME
  try {
    return Ort::GetAvailableProviders();
  } catch (...) {
    return {};
  }
#else
  return {};
#endif
}

inline bool IsOnnxGpuProviderName(const std::string& p) {
  const std::string low = onnx_ep_detail::ToLowerAscii(p);
  return low.find("cuda") != std::string::npos ||
         low.find("dml") != std::string::npos ||
         low.find("tensorrt") != std::string::npos ||
         low.find("rocm") != std::string::npos ||
         low.find("coreml") != std::string::npos ||
         low.find("openvino") != std::string::npos;
}

inline std::string DetectOnnxExecutionProvider() {
#ifdef OVT_USE_ONNXRUNTIME
  if (onnx_ep_detail::EnvForcesCpu()) return "CPU";
  const std::vector<std::string> providers = GetOnnxAvailableProviders();
  const auto has_ep = [&](const std::string& name) {
    return std::find(providers.begin(), providers.end(), name) !=
           providers.end();
  };
  if (has_ep("CUDAExecutionProvider")) return "CUDA";
  if (has_ep("DmlExecutionProvider")) return "DML";
  if (has_ep("ROCMExecutionProvider")) return "ROCM";
  if (has_ep("CoreMLExecutionProvider")) return "CoreML";
  return "CPU";
#else
  return "none";
#endif
}

inline bool IsOnnxGpuAvailable() {
  const std::string ep = DetectOnnxExecutionProvider();
  return ep != "CPU" && ep != "none";
}

#ifdef OVT_USE_ONNXRUNTIME
inline void ConfigureOnnxSessionOptions(Ort::SessionOptions* opts,
                                        bool force_cpu,
                                        std::string* out_provider) {
  if (opts == nullptr) return;
  opts->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  opts->EnableCpuMemArena();

  const unsigned int hw = std::thread::hardware_concurrency();
  const int threads =
      (hw == 0u) ? 4 : std::clamp<int>(static_cast<int>(hw), 1, 16);
  opts->SetIntraOpNumThreads(threads);
  opts->SetInterOpNumThreads(1);

  std::string selected = "CPU";
  if (!force_cpu && !onnx_ep_detail::EnvForcesCpu()) {
    const std::vector<std::string> providers = GetOnnxAvailableProviders();
    const auto has_ep = [&](const std::string& name) {
      return std::find(providers.begin(), providers.end(), name) !=
             providers.end();
    };
    if (has_ep("CUDAExecutionProvider")) {
      try {
        opts->AppendExecutionProvider("CUDA", {{"device_id", "0"}});
        selected = "CUDA";
      } catch (...) {
        selected = "CPU";
      }
    }
    if (selected == "CPU" && has_ep("DmlExecutionProvider")) {
      try {
        opts->DisableMemPattern();
        opts->SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        opts->AppendExecutionProvider("DML", {});
        selected = "DML";
      } catch (...) {
        selected = "CPU";
      }
    }
    if (selected == "CPU" && has_ep("ROCMExecutionProvider")) {
      try {
        opts->AppendExecutionProvider("ROCM", {{"device_id", "0"}});
        selected = "ROCM";
      } catch (...) {
        selected = "CPU";
      }
    }
    if (selected == "CPU" && has_ep("CoreMLExecutionProvider")) {
      try {
        opts->AppendExecutionProvider("CoreML", {});
        selected = "CoreML";
      } catch (...) {
        selected = "CPU";
      }
    }
  }
  if (selected != "DML") {
    opts->EnableMemPattern();
  }
  if (out_provider != nullptr) {
    *out_provider = selected;
  }
}
#endif

}  // namespace overtone::core

#endif  // OVT_CORE_ONNX_EP_H_
