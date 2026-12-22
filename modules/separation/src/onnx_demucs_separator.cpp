#include "overtone/separation/onnx_demucs_separator.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#ifdef OVT_USE_ONNXRUNTIME
#include "overtone/core/dsp.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>
#endif

namespace overtone::separation {

struct OnnxDemucsSeparator::Impl {
#ifdef OVT_USE_ONNXRUNTIME
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "ovt_demucs"};
  Ort::SessionOptions session_options;
  Ort::Session session;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;

  explicit Impl(const std::string& model_path) : session(nullptr) {
    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
#ifdef _WIN32
    const std::wstring wide_path = std::filesystem::path(model_path).wstring();
    session = Ort::Session(env, wide_path.c_str(), session_options);
#else
    session = Ort::Session(env, model_path.c_str(), session_options);
#endif
    Ort::AllocatorWithDefaultOptions allocator;
    const std::size_t num_inputs = session.GetInputCount();
    input_names.reserve(num_inputs);
    for (std::size_t i = 0; i < num_inputs; ++i) {
      input_names.emplace_back(
          session.GetInputNameAllocated(i, allocator).get());
    }
    const std::size_t num_outputs = session.GetOutputCount();
    output_names.reserve(num_outputs);
    for (std::size_t i = 0; i < num_outputs; ++i) {
      output_names.emplace_back(
          session.GetOutputNameAllocated(i, allocator).get());
    }
  }
#endif
};

OnnxDemucsSeparator::OnnxDemucsSeparator(std::string model_path,
                                         DemucsConfig config)
    : model_path_(std::move(model_path)), config_(config) {
  if (config_.segment_samples <= 0) {
    throw std::invalid_argument(
        "DemucsConfig::segment_samples must be positive");
  }
  if (!std::isfinite(config_.overlap) || config_.overlap < 0.0f ||
      config_.overlap >= 1.0f) {
    throw std::invalid_argument("DemucsConfig::overlap must be in [0, 1)");
  }
  if (config_.sample_rate <= 0) {
    throw std::invalid_argument("DemucsConfig::sample_rate must be positive");
  }
}

OnnxDemucsSeparator::~OnnxDemucsSeparator() = default;

OnnxDemucsSeparator::OnnxDemucsSeparator(OnnxDemucsSeparator&& other) noexcept
    : model_path_(std::move(other.model_path_)),
      config_(other.config_),
      impl_(std::move(other.impl_)) {}

OnnxDemucsSeparator& OnnxDemucsSeparator::operator=(
    OnnxDemucsSeparator&& other) noexcept {
  if (this != &other) {
    model_path_ = std::move(other.model_path_);
    config_ = other.config_;
    impl_ = std::move(other.impl_);
  }
  return *this;
}

bool OnnxDemucsSeparator::IsAvailable() {
#ifdef OVT_USE_ONNXRUNTIME
  return true;
#else
  return false;
#endif
}

std::string OnnxDemucsSeparator::Name() const { return "HTDemucs-ONNX"; }

overtone::core::StemSet OnnxDemucsSeparator::Separate(
    const overtone::core::AudioBuffer& mix) const {
#ifdef OVT_USE_ONNXRUNTIME
  if (model_path_.empty()) {
    throw std::runtime_error("OnnxDemucsSeparator requires a valid model path");
  }
  {
    std::lock_guard<std::mutex> lock(impl_mutex_);
    if (!impl_) {
      impl_ = std::make_unique<Impl>(model_path_);
    }
  }

  // HTDemucs expects stereo audio at config_.sample_rate (default 44.1 kHz).
  // Models exported via demucs-onnx externalize complex STFT/ISTFT so C++ code
  // computes forward/inverse transforms using overtone::core::Stft/Istft (4096-pt,
  // hop 1024, Hann window) and passes:
  //   - time input: [1, 2, segment_samples]
  //   - freq input: [1, 4, num_bins - 1, num_frames] (real/imag per L/R)
  // returning stems in Demucs order: [drums, bass, other, vocals].
  overtone::core::StemSet stems;
  if (mix.empty()) {
    stems.vocals.sample_rate = mix.sample_rate;
    stems.bass.sample_rate = mix.sample_rate;
    stems.drums.sample_rate = mix.sample_rate;
    stems.other.sample_rate = mix.sample_rate;
    return stems;
  }

  const overtone::core::AudioBuffer working =
      (mix.sample_rate == config_.sample_rate)
          ? mix
          : overtone::core::ResampleAudio(mix, config_.sample_rate);
  const std::size_t in_frames = working.num_frames();
  const std::size_t seg_len = static_cast<std::size_t>(config_.segment_samples);
  const std::size_t step = std::max<std::size_t>(
      1, static_cast<std::size_t>(
             std::llround(static_cast<double>(seg_len) *
                          (1.0 - static_cast<double>(config_.overlap)))));

  const int expected_bins = 2048;  // 4096 / 2 (Nyquist bin dropped by HTDemucs).
  const auto stereo_at = [&](std::size_t frame, int ch) -> float {
    if (frame >= in_frames) return 0.0f;
    return (working.channels == 1) ? working.at(frame, 0)
                                   : working.at(frame, ch % working.channels);
  };

  std::vector<float> weight_sum(in_frames, 0.0f);
  std::vector<float> time_input(2 * seg_len, 0.0f);
  std::vector<const char*> in_ptrs;
  in_ptrs.reserve(impl_->input_names.size());
  for (const auto& name : impl_->input_names) in_ptrs.push_back(name.c_str());
  std::vector<const char*> out_ptrs;
  out_ptrs.reserve(impl_->output_names.size());
  for (const auto& name : impl_->output_names) out_ptrs.push_back(name.c_str());

  if (in_ptrs.size() < 2 || out_ptrs.empty()) {
    throw std::runtime_error(
        "Loaded ONNX graph does not match expected demucs-onnx external-STFT "
        "I/O signature (requires time + spectrogram inputs and stem output)");
  }

  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // Output layout supported: [1, 4, 2, T] (stereo) or [1, 4, T] (mono),
  // in Demucs stem order [drums, bass, other, vocals].
  std::vector<std::array<float, 8>> accum(
      in_frames, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
  std::vector<float> win(seg_len, 1.0f);
  if (seg_len > 2) {
    const std::size_t fade =
        std::min<std::size_t>(seg_len / 2, seg_len - step);
    for (std::size_t i = 0; i < fade; ++i) {
      const float w =
          static_cast<float>(i + 1) / static_cast<float>(fade + 1);
      win[i] = w;
      win[seg_len - 1 - i] = w;
    }
  }

  for (std::size_t start = 0; start < in_frames; start += step) {
    overtone::core::AudioBuffer seg_l;
    seg_l.sample_rate = config_.sample_rate;
    seg_l.channels = 1;
    seg_l.samples.resize(seg_len, 0.0f);
    overtone::core::AudioBuffer seg_r = seg_l;
    for (std::size_t i = 0; i < seg_len; ++i) {
      const float l = stereo_at(start + i, 0);
      const float r = stereo_at(start + i, 1);
      seg_l.samples[i] = l;
      seg_r.samples[i] = r;
      time_input[i] = l;
      time_input[seg_len + i] = r;
    }

    const overtone::core::Spectrogram spec_l = overtone::core::Stft(
        seg_l, 4096, 1024, overtone::core::WindowType::kHann);
    const overtone::core::Spectrogram spec_r = overtone::core::Stft(
        seg_r, 4096, 1024, overtone::core::WindowType::kHann);
    const std::size_t num_frames = static_cast<std::size_t>(spec_l.num_frames);
    std::vector<float> freq_input(
        4 * static_cast<std::size_t>(expected_bins) * num_frames, 0.0f);
    const std::size_t plane =
        static_cast<std::size_t>(expected_bins) * num_frames;
    for (int f = 0; f < spec_l.num_frames; ++f) {
      for (int b = 0; b < expected_bins && b < spec_l.num_bins; ++b) {
        const std::size_t dst =
            static_cast<std::size_t>(b) * num_frames +
            static_cast<std::size_t>(f);
        const auto cl = spec_l.at(f, b);
        const auto cr = spec_r.at(f, b);
        freq_input[0 * plane + dst] = cl.real();
        freq_input[1 * plane + dst] = cl.imag();
        freq_input[2 * plane + dst] = cr.real();
        freq_input[3 * plane + dst] = cr.imag();
      }
    }

    const std::array<std::int64_t, 3> time_shape = {
        1, 2, static_cast<std::int64_t>(seg_len)};
    const std::array<std::int64_t, 4> freq_shape = {
        1, 4, expected_bins, static_cast<std::int64_t>(num_frames)};
    std::array<Ort::Value, 2> inputs = {
        Ort::Value::CreateTensor<float>(mem_info, time_input.data(),
                                        time_input.size(), time_shape.data(),
                                        time_shape.size()),
        Ort::Value::CreateTensor<float>(mem_info, freq_input.data(),
                                        freq_input.size(), freq_shape.data(),
                                        freq_shape.size()),
    };

    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, in_ptrs.data(),
                                      inputs.data(), inputs.size(),
                                      out_ptrs.data(), out_ptrs.size());
    if (outputs.empty()) {
      throw std::runtime_error(
          "OnnxDemucsSeparator ONNX session returned no outputs");
    }
    const auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto out_shape = out_info.GetShape();
    const float* out_ptr = outputs[0].GetTensorData<float>();
    const bool is_stereo_out = (out_shape.size() == 4 && out_shape[1] == 4 &&
                                out_shape[2] == 2);
    const bool is_mono_out = (out_shape.size() == 3 && out_shape[1] == 4);
    if (!is_stereo_out && !is_mono_out) {
      throw std::runtime_error(
          "Unexpected ONNX separator output shape (expected [1,4,2,T] or "
          "[1,4,T])");
    }
    const std::size_t out_t = static_cast<std::size_t>(out_shape.back());
    const std::size_t expected_elems = 4u * (is_stereo_out ? 2u : 1u) * out_t;
    if (out_info.GetElementCount() < expected_elems) {
      throw std::runtime_error(
          "ONNX separator output tensor smaller than declared shape");
    }
    const std::size_t valid =
        std::min({out_t, seg_len, in_frames - start});
    for (std::size_t i = 0; i < valid; ++i) {
      const float w = win[i];
      weight_sum[start + i] += w;
      for (std::size_t s = 0; s < 4; ++s) {
        if (is_stereo_out) {
          accum[start + i][s * 2] +=
              out_ptr[(s * 2) * out_t + i] * w;
          accum[start + i][s * 2 + 1] +=
              out_ptr[(s * 2 + 1) * out_t + i] * w;
        } else {
          const float v = out_ptr[s * out_t + i] * w;
          accum[start + i][s * 2] += v;
          accum[start + i][s * 2 + 1] += v;
        }
      }
    }
  }

  auto build_stem = [&](std::size_t demucs_idx) {
    overtone::core::AudioBuffer buf;
    buf.sample_rate = config_.sample_rate;
    buf.channels = (mix.channels == 1) ? 1 : 2;
    buf.samples.resize(in_frames * static_cast<std::size_t>(buf.channels));
    for (std::size_t i = 0; i < in_frames; ++i) {
      const float inv = (weight_sum[i] > 1e-8f) ? (1.0f / weight_sum[i]) : 0.0f;
      const float l = accum[i][demucs_idx * 2] * inv;
      const float r = accum[i][demucs_idx * 2 + 1] * inv;
      if (buf.channels == 1) {
        buf.samples[i] = 0.5f * (l + r);
      } else {
        buf.samples[i * 2] = l;
        buf.samples[i * 2 + 1] = r;
      }
    }
    if (buf.sample_rate != mix.sample_rate) {
      buf = overtone::core::ResampleAudio(buf, mix.sample_rate);
    }
    return buf;
  };
  stems.drums = build_stem(0);
  stems.bass = build_stem(1);
  stems.other = build_stem(2);
  stems.vocals = build_stem(3);
  return stems;
#else
  (void)mix;
  throw std::runtime_error(
      "OnnxDemucsSeparator is disabled in this build. Rebuild with "
      "-DOVERTONE_USE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<path> and supply "
      "an HTDemucs model exported via demucs-onnx.");
#endif
}

}  // namespace overtone::separation
