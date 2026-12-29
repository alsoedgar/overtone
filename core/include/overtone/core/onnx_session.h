#ifndef OVT_CORE_ONNX_SESSION_H_
#define OVT_CORE_ONNX_SESSION_H_

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "overtone/core/onnx_ep.h"
#include "overtone/core/onnx_log.h"

namespace overtone::core {

// Both audio models share the same device policy. DirectML requires sequential
// execution, disabled memory patterns and one Run call per session at a time.
class OnnxSession {
 public:
  OnnxSession(const char* name, const std::string& model_path,
              bool is_separator = false, bool disable_mem_pattern = false)
      : env_(ORT_LOGGING_LEVEL_WARNING, name, onnx_log::Log, nullptr),
        path_(model_path),
        disable_mem_pattern_(disable_mem_pattern),
        selection_(onnx_ep_detail::FailedProviders()) {
    (void)is_separator;
    const bool cpu_only = IsOnnxCpuForced();
    const auto registered = cpu_only ? std::vector<std::string>{}
                                     : GetOnnxAvailableProviders();
    selection_.Initialize(registered, cpu_only,
                          [this](const std::string& ep) { Open(ep); });
  }

  // Read once during model setup, before publishing to the shared cache.
  const Ort::Session& Metadata() const { return session_; }

  std::string ActiveProvider() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return selection_.active();
  }

  std::string FallbackProvider() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return selection_.fallback();
  }

  std::vector<Ort::Value> Run(const char* const* input_names,
                              const Ort::Value* inputs, std::size_t input_count,
                              const char* const* output_names,
                              std::size_t output_count,
                              bool reject_all_zero_output = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    return selection_.Execute(
        [this](const std::string& ep) { Open(ep); }, [&] {
          auto result = session_.Run(Ort::RunOptions{nullptr}, input_names,
                                     inputs, input_count, output_names,
                                     output_count);
          // Some drivers can return NaNs or literal zeros without raising an
          // ORT error. Retry this window before writing a corrupt stem or note
          // track.
          const bool check_all_zero =
              reject_all_zero_output && selection_.active() != "CPU";
          bool any_output_nonzero = false;
          for (const auto& output : result) {
            const auto info = output.GetTensorTypeAndShapeInfo();
            const auto size = info.GetElementCount();
            const auto elem_type = info.GetElementType();
            if (size == 0) {
              throw Ort::Exception(
                  "Expected a nonempty float or float16 output",
                  ORT_INVALID_GRAPH);
            }
            if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
              static_assert(
                  sizeof(float) == sizeof(std::uint32_t) &&
                      std::numeric_limits<float>::is_iec559,
                  "Expected 32-bit IEEE-754 float");
              ValidateTensorBits<std::uint32_t, 0x7F800000u, 0x7FFFFFFFu>(
                  output.GetTensorData<float>(), size, check_all_zero,
                  &any_output_nonzero);
            } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
              ValidateTensorBits<std::uint16_t, 0x7C00u, 0x7FFFu>(
                  output.GetTensorRawData(), size, check_all_zero,
                  &any_output_nonzero);
            } else {
              throw Ort::Exception(
                  "Expected a nonempty float or float16 output",
                  ORT_INVALID_GRAPH);
            }
          }
          if (check_all_zero && !any_output_nonzero &&
              HasInputSignal(inputs, input_count)) {
            throw onnx_ep_detail::SilentGpuOutputError(
                "All-zero ONNX output for non-silent input");
          }
          return result;
        });
  }

 private:
  template <typename BitsT, BitsT kExpMask, BitsT kMagMask>
  static void ValidateTensorBits(const void* raw, std::size_t size,
                                 bool check_all_zero,
                                 bool* any_output_nonzero) {
    if (!raw) {
      throw Ort::Exception("Non-finite ONNX output", ORT_EP_FAIL);
    }
    const auto* bytes = static_cast<const std::uint8_t*>(raw);
    if (check_all_zero && !*any_output_nonzero) {
      for (std::size_t i = 0; i < size; ++i) {
        BitsT bits = 0;
        std::memcpy(&bits, bytes + i * sizeof(BitsT), sizeof(bits));
        if ((bits & kExpMask) == kExpMask) {
          throw Ort::Exception("Non-finite ONNX output", ORT_EP_FAIL);
        }
        if ((bits & kMagMask) != 0) {
          *any_output_nonzero = true;
          for (std::size_t j = i + 1; j < size; ++j) {
            BitsT rest = 0;
            std::memcpy(&rest, bytes + j * sizeof(BitsT), sizeof(rest));
            if ((rest & kExpMask) == kExpMask) {
              throw Ort::Exception("Non-finite ONNX output", ORT_EP_FAIL);
            }
          }
          break;
        }
      }
      return;
    }
    for (std::size_t i = 0; i < size; ++i) {
      BitsT bits = 0;
      std::memcpy(&bits, bytes + i * sizeof(BitsT), sizeof(bits));
      if ((bits & kExpMask) == kExpMask) {
        throw Ort::Exception("Non-finite ONNX output", ORT_EP_FAIL);
      }
    }
  }

  static bool HasInputSignal(const Ort::Value* inputs,
                             std::size_t input_count) {
    for (std::size_t i = 0; i < input_count; ++i) {
      if (!inputs[i].IsTensor()) continue;
      const auto info = inputs[i].GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        continue;
      }
      const std::size_t size = info.GetElementCount();
      const float* data = inputs[i].GetTensorData<float>();
      if (!data || size == 0) continue;
      if (std::any_of(data, data + size, [](float x) {
            return std::isfinite(x) && std::abs(x) > 1e-6f;
          })) {
        return true;
      }
    }
    return false;
  }

  static Ort::SessionOptions Options() {
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    const auto hw = std::thread::hardware_concurrency();
    opts.SetIntraOpNumThreads(hw ? static_cast<int>(std::min(hw, 16u)) : 4);
    opts.SetInterOpNumThreads(1);
    return opts;
  }

  static Ort::SessionOptions DirectMlOptions() {
    auto opts = Options();
    opts.DisableMemPattern();
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    return opts;
  }

  void Open(const std::string& provider) {
    auto opts = Options();
    if (provider == "CUDA") {
      if (disable_mem_pattern_) {
        opts.DisableMemPattern();
      }
      OrtCUDAProviderOptions cuda_opts;
      cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
      cuda_opts.arena_extend_strategy = 1;  // kSameAsRequested
      opts.AppendExecutionProvider_CUDA(cuda_opts);
    } else if (provider == "DML") {
      opts = DirectMlOptions();
      try {
        opts.AppendExecutionProvider(
            "DML", {{"performance_preference", "high_performance"}});
      } catch (const Ort::Exception& error) {
        // Older runtimes and Windows builds may lack DXCore enumeration.
        std::cerr << "ONNX DML using default adapter: " << error.what()
                  << '\n';
        opts = DirectMlOptions();
        opts.AppendExecutionProvider("DML", {});
      }
    } else if (provider == "ROCM") {
      opts.AppendExecutionProvider_ROCM(OrtROCMProviderOptions{});
    } else if (provider == "CoreML") {
      opts.AppendExecutionProvider("CoreML", {});
    }
    session_ = Ort::Session(env_, path_.c_str(), opts);
  }

  Ort::Env env_;
  std::filesystem::path path_;
  bool disable_mem_pattern_ = false;
  Ort::Session session_{nullptr};
  onnx_ep_detail::ProviderSelection selection_;
  mutable std::mutex mutex_;
};

}  // namespace overtone::core
#endif  // OVT_USE_ONNXRUNTIME

#endif  // OVT_CORE_ONNX_SESSION_H_
