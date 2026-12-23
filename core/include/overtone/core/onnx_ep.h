#ifndef OVT_CORE_ONNX_EP_H_
#define OVT_CORE_ONNX_EP_H_

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace overtone::core {

// Exposed in CPU-only builds as well. Callers can recover just the failed
// stage after ONNX has exhausted its execution providers.
class OnnxModelError : public std::runtime_error {
 public:
  OnnxModelError(bool is_separator, const std::string& message)
      : std::runtime_error(message), is_separator_(is_separator) {}

  bool is_separator() const { return is_separator_; }

 private:
  bool is_separator_;
};

namespace onnx_ep_detail {

inline std::string ToLowerAscii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

inline bool IsCpuDeviceOverride(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front()))) {
    value.remove_prefix(1);
  }
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back()))) {
    value.remove_suffix(1);
  }
  return ToLowerAscii(std::string(value)) == "cpu";
}

// Raised when a GPU provider returns degenerate all-zero output for a
// non-silent input. Falls back this session to CPU without disabling the
// accelerator globally for healthy peer models.
class SilentGpuOutputError : public std::runtime_error {
 public:
  explicit SilentGpuOutputError(const std::string& message)
      : std::runtime_error(message) {}
};

struct Provider {
  const char* runtime_name;
  const char* label;
};

inline constexpr Provider kAccelerators[] = {
    {"CUDAExecutionProvider", "CUDA"},
    {"DmlExecutionProvider", "DML"},
    {"ROCMExecutionProvider", "ROCM"},
    {"CoreMLExecutionProvider", "CoreML"},
};

// Runtime registration does not guarantee a usable device or driver. Once
// a provider fails, do not keep triggering it in other models or windows.
class ProviderFailures {
 public:
  bool Contains(const std::string& provider) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::find(failed_.begin(), failed_.end(), provider) != failed_.end();
  }

  void Record(const std::string& provider) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (std::find(failed_.begin(), failed_.end(), provider) == failed_.end()) {
      failed_.push_back(provider);
    }
  }

 private:
  mutable std::mutex mutex_;
  std::vector<std::string> failed_;
};

inline ProviderFailures& FailedProviders() {
  static ProviderFailures failures;
  return failures;
}

inline std::vector<std::string> ProviderOrder(
    const std::vector<std::string>& registered, bool cpu_only) {
  std::vector<std::string> order;
  if (!cpu_only) {
    for (const auto& ep : kAccelerators) {
      if (std::find(registered.begin(), registered.end(), ep.runtime_name) !=
          registered.end()) {
        order.emplace_back(ep.label);
      }
    }
  }
  order.emplace_back("CPU");
  return order;
}

// The caller serializes access to one session. Injecting open/run operations
// makes provider failures reproducible on CPU-only test machines.
class ProviderSelection {
 public:
  explicit ProviderSelection(ProviderFailures& failures)
      : failures_(failures) {}

  template <class Open>
  void Initialize(const std::vector<std::string>& registered, bool cpu_only,
                  Open open) {
    std::vector<std::string> failed;
    for (const auto& provider : ProviderOrder(registered, cpu_only)) {
      if (failures_.Contains(provider)) {
        fallback_ = provider;
        continue;
      }
      try {
        open(provider);
      } catch (const std::exception& error) {
        if (provider == "CPU") throw;
        std::cerr << "ONNX " << provider << " setup failed: " << error.what()
                  << '\n';
        failed.push_back(provider);
        fallback_ = provider;
        continue;
      }
      // A missing or invalid model fails on every provider. Never mark a
      // device unusable unless another provider could open that same model.
      for (const auto& ep : failed) failures_.Record(ep);
      active_ = provider;
      return;
    }
  }

  template <class Open, class Run>
  auto Execute(Open open, Run run) {
    if (active_ == "CPU") return run();
    bool record_global_failure = true;
    if (!failures_.Contains(active_)) {
      try {
        return run();
      } catch (const SilentGpuOutputError& error) {
        record_global_failure = false;
        std::cerr << "ONNX " << active_
                  << " returned silent output, retrying on CPU for this "
                     "model: "
                  << error.what() << '\n';
      } catch (const std::exception& error) {
        std::cerr << "ONNX " << active_
                  << " inference failed, retrying on CPU: " << error.what()
                  << '\n';
      }
    }
    fallback_ = active_;
    open("CPU");
    active_ = "CPU";
    auto result = run();
    if (record_global_failure) failures_.Record(fallback_);
    return result;
  }

  const std::string& active() const { return active_; }
  const std::string& fallback() const { return fallback_; }

 private:
  ProviderFailures& failures_;
  std::string active_ = "none";
  std::string fallback_ = "none";
};

}  // namespace onnx_ep_detail

inline bool IsOnnxCpuForced() {
#ifdef _MSC_VER
  char* value = nullptr;
  if (_dupenv_s(&value, nullptr, "OVERTONE_ONNX_DEVICE") != 0) return false;
  const std::string device = value ? value : "";
  std::free(value);
#else
  const char* value = std::getenv("OVERTONE_ONNX_DEVICE");
  const std::string device = value ? value : "";
#endif
  return onnx_ep_detail::IsCpuDeviceOverride(device);
}

inline std::vector<std::string> GetOnnxAvailableProviders() {
#ifdef OVT_USE_ONNXRUNTIME
  try {
    return Ort::GetAvailableProviders();
  } catch (const Ort::Exception&) {
    return {};
  }
#else
  return {};
#endif
}

inline bool IsOnnxGpuProviderName(const std::string& p) {
  const std::string low = onnx_ep_detail::ToLowerAscii(p);
  for (const auto& ep : onnx_ep_detail::kAccelerators) {
    if (low == onnx_ep_detail::ToLowerAscii(ep.label) ||
        low == onnx_ep_detail::ToLowerAscii(ep.runtime_name)) {
      return true;
    }
  }
  return false;
}

inline std::string DetectOnnxExecutionProvider() {
#ifdef OVT_USE_ONNXRUNTIME
  if (IsOnnxCpuForced()) return "CPU";
  const auto order =
      onnx_ep_detail::ProviderOrder(GetOnnxAvailableProviders(), false);
  for (const auto& ep : order) {
    if (!onnx_ep_detail::FailedProviders().Contains(ep)) return ep;
  }
  return "CPU";
#else
  return "none";
#endif
}

inline bool IsOnnxGpuAvailable() {
  return IsOnnxGpuProviderName(DetectOnnxExecutionProvider());
}

}  // namespace overtone::core

#endif  // OVT_CORE_ONNX_EP_H_
