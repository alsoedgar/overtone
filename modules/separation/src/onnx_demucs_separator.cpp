#include "overtone/separation/onnx_demucs_separator.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#ifdef OVT_USE_ONNXRUNTIME
#include "overtone/core/dsp.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <vector>
#endif

namespace overtone::separation {

struct OnnxDemucsSeparator::Impl {
#ifdef OVT_USE_ONNXRUNTIME
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "ovt_demucs"};
  Ort::SessionOptions session_options;
  Ort::Session session;
  std::vector<std::string> input_names;
  std::vector<std::vector<std::int64_t>> input_shapes;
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
    input_shapes.reserve(num_inputs);
    for (std::size_t i = 0; i < num_inputs; ++i) {
      input_names.emplace_back(
          session.GetInputNameAllocated(i, allocator).get());
      const auto type_info = session.GetInputTypeInfo(i);
      if (type_info.GetONNXType() == ONNX_TYPE_TENSOR) {
        const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        input_shapes.push_back(tensor_info.GetShape());
      } else {
        input_shapes.emplace_back();
      }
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
  // Supported ONNX graph signatures:
  //   1. Embedded-STFT waveform model (1 input):
  //      - mix input: [1, 2, segment_samples]
  //   2. External-STFT model (2 inputs, either order):
  //      - time input: [1, 2, segment_samples]
  //      - freq input: [1, 4, num_bins, num_frames] (real/imag per L/R; 2048
  //        bins from 4096-pt Hann STFT, hop 1024, or 2049 with Nyquist)
  // Output layout supported: [1, S, 2, T] (stereo) or [1, S, T] (mono):
  //   - S = 4: [drums, bass, other, vocals]
  //   - S = 6 (htdemucs_6s): [drums, bass, other, vocals, guitar, piano]
  //     (guitar and piano are summed into stems.other to preserve energy).
  overtone::core::StemSet stems;
  if (mix.empty()) {
    stems.vocals.sample_rate = mix.sample_rate;
    stems.bass.sample_rate = mix.sample_rate;
    stems.drums.sample_rate = mix.sample_rate;
    stems.other.sample_rate = mix.sample_rate;
    return stems;
  }
  if (mix.sample_rate <= 0) {
    throw std::invalid_argument(
        "OnnxDemucsSeparator requires a positive input sample_rate");
  }

  constexpr int kStftFftSize = 4096;
  constexpr int kStftHopSize = 1024;
  constexpr int kDefaultFreqBins = kStftFftSize / 2;  // 2048 (Nyquist dropped).

  const std::size_t num_inputs = impl_->input_names.size();
  if ((num_inputs != 1 && num_inputs != 2) || impl_->output_names.empty()) {
    throw std::runtime_error(
        "Loaded ONNX graph does not match a supported HTDemucs signature "
        "(expected 1 waveform input [1,2,T] or 2 external-STFT inputs "
        "[1,2,T] + [1,4,B,F], and at least 1 stem output)");
  }

  const bool waveform_only = (num_inputs == 1);
  std::size_t time_idx = 0;
  std::size_t freq_idx = 1;
  int expected_bins = kDefaultFreqBins;
  std::vector<const char*> in_ptrs;

  if (waveform_only) {
    const auto& time_model_shape = impl_->input_shapes[0];
    if (time_model_shape.size() != 3 ||
        (time_model_shape[0] > 0 && time_model_shape[0] != 1) ||
        (time_model_shape[1] > 0 && time_model_shape[1] != 2)) {
      throw std::runtime_error(
          "ONNX waveform separator input must have shape [1,2,T]");
    }
    in_ptrs.push_back(impl_->input_names[0].c_str());
  } else {
    // Match inputs by tensor rank so reversed [freq, time] exports still work.
    bool found_time = false;
    bool found_freq = false;
    for (std::size_t i = 0; i < impl_->input_shapes.size(); ++i) {
      const auto& shape = impl_->input_shapes[i];
      if (shape.size() == 3 && !found_time) {
        time_idx = i;
        found_time = true;
      } else if (shape.size() == 4 && !found_freq) {
        freq_idx = i;
        found_freq = true;
      }
    }
    if (!found_time || !found_freq) {
      throw std::runtime_error(
          "Loaded ONNX graph does not match expected external-STFT I/O "
          "signature (requires 3D time [1,2,T] and 4D freq [1,4,B,F] inputs)");
    }
    const auto& time_model_shape = impl_->input_shapes[time_idx];
    if ((time_model_shape[0] > 0 && time_model_shape[0] != 1) ||
        (time_model_shape[1] > 0 && time_model_shape[1] != 2)) {
      throw std::runtime_error(
          "ONNX separator time input must have shape [1,2,T]");
    }
    const auto& freq_model_shape = impl_->input_shapes[freq_idx];
    if ((freq_model_shape[0] > 0 && freq_model_shape[0] != 1) ||
        (freq_model_shape[1] > 0 && freq_model_shape[1] != 4)) {
      throw std::runtime_error(
          "ONNX separator freq input must have shape [1,4,B,F]");
    }
    if (freq_model_shape[2] > 0) {
      if (freq_model_shape[2] != kDefaultFreqBins &&
          freq_model_shape[2] != kDefaultFreqBins + 1) {
        throw std::runtime_error(
            "ONNX separator freq input bin count is incompatible with 4096-pt "
            "Hann STFT (expected 2048, or 2049 with Nyquist)");
      }
      expected_bins = static_cast<int>(freq_model_shape[2]);
    }
    in_ptrs.push_back(impl_->input_names[time_idx].c_str());
    in_ptrs.push_back(impl_->input_names[freq_idx].c_str());
  }

  std::vector<const char*> out_ptrs;
  out_ptrs.reserve(impl_->output_names.size());
  for (const auto& name : impl_->output_names) out_ptrs.push_back(name.c_str());

  const overtone::core::AudioBuffer working =
      (mix.sample_rate == config_.sample_rate)
          ? mix
          : overtone::core::ResampleAudio(mix, config_.sample_rate);
  const std::size_t in_frames = working.num_frames();
  const std::int64_t model_seg_len = impl_->input_shapes[time_idx][2];
  const std::size_t seg_len =
      (model_seg_len > 0) ? static_cast<std::size_t>(model_seg_len)
                          : static_cast<std::size_t>(config_.segment_samples);
  const std::size_t step = std::max<std::size_t>(
      1, static_cast<std::size_t>(
             std::llround(static_cast<double>(seg_len) *
                          (1.0 - static_cast<double>(config_.overlap)))));

  const auto stereo_at = [&](std::size_t frame, int ch) -> float {
    if (frame >= in_frames) return 0.0f;
    return (working.channels == 1) ? working.at(frame, 0)
                                   : working.at(frame, ch % working.channels);
  };
  const auto finite_or_zero = [](float v) -> float {
    return std::isfinite(v) ? v : 0.0f;
  };

  std::vector<float> weight_sum(in_frames, 0.0f);
  std::vector<float> time_input(2u * seg_len, 0.0f);

  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // Flat overlap-add accumulator: [(frame * num_stems + stem) * 2 + ch].
  std::size_t num_stems = 0;
  std::vector<float> accum;
  std::vector<float> win(seg_len, 1.0f);
  if (seg_len > 2) {
    const std::size_t overlap_len = (seg_len > step) ? (seg_len - step) : 0u;
    const std::size_t fade = std::min<std::size_t>(seg_len / 2, overlap_len);
    for (std::size_t i = 0; i < fade; ++i) {
      const float w =
          static_cast<float>(i + 1) / static_cast<float>(fade + 1);
      win[i] = w;
      win[seg_len - 1 - i] = w;
    }
  }

  for (std::size_t start = 0; start < in_frames; start += step) {
    for (std::size_t i = 0; i < seg_len; ++i) {
      time_input[i] = stereo_at(start + i, 0);
      time_input[seg_len + i] = stereo_at(start + i, 1);
    }

    const std::array<std::int64_t, 3> time_shape = {
        1, 2, static_cast<std::int64_t>(seg_len)};
    std::vector<float> freq_input;
    std::array<std::int64_t, 4> freq_shape = {1, 4, expected_bins, 0};
    std::vector<Ort::Value> inputs;
    inputs.reserve(num_inputs);
    inputs.push_back(Ort::Value::CreateTensor<float>(
        mem_info, time_input.data(), time_input.size(), time_shape.data(),
        time_shape.size()));

    if (!waveform_only) {
      overtone::core::AudioBuffer seg_l;
      seg_l.sample_rate = config_.sample_rate;
      seg_l.channels = 1;
      seg_l.samples.assign(time_input.begin(),
                           time_input.begin() +
                               static_cast<std::ptrdiff_t>(seg_len));
      overtone::core::AudioBuffer seg_r;
      seg_r.sample_rate = config_.sample_rate;
      seg_r.channels = 1;
      seg_r.samples.assign(time_input.begin() +
                               static_cast<std::ptrdiff_t>(seg_len),
                           time_input.end());

      const overtone::core::Spectrogram spec_l = overtone::core::Stft(
          seg_l, kStftFftSize, kStftHopSize, overtone::core::WindowType::kHann);
      const overtone::core::Spectrogram spec_r = overtone::core::Stft(
          seg_r, kStftFftSize, kStftHopSize, overtone::core::WindowType::kHann);
      if (spec_l.num_frames <= 0 || spec_l.num_frames != spec_r.num_frames ||
          spec_l.num_bins < expected_bins || spec_r.num_bins < expected_bins) {
        throw std::runtime_error(
            "STFT dimensions do not match ONNX separator freq input shape");
      }
      const std::size_t num_frames =
          static_cast<std::size_t>(spec_l.num_frames);
      const std::size_t bins_sz = static_cast<std::size_t>(expected_bins);
      freq_input.assign(4u * bins_sz * num_frames, 0.0f);
      const std::size_t plane = bins_sz * num_frames;
      for (int f = 0; f < spec_l.num_frames; ++f) {
        for (int b = 0; b < expected_bins; ++b) {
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
      freq_shape[3] = static_cast<std::int64_t>(num_frames);
      inputs.push_back(Ort::Value::CreateTensor<float>(
          mem_info, freq_input.data(), freq_input.size(), freq_shape.data(),
          freq_shape.size()));
    }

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
    const bool valid_batch = (out_shape.size() >= 3 && out_shape[0] == 1);
    const bool supported_stem_count =
        valid_batch && (out_shape[1] == 4 || out_shape[1] == 6);
    const bool is_stereo_out =
        supported_stem_count && out_shape.size() == 4 && out_shape[2] == 2;
    const bool is_mono_out = supported_stem_count && out_shape.size() == 3;
    if (!is_stereo_out && !is_mono_out) {
      throw std::runtime_error(
          "Unexpected ONNX separator output shape (expected [1,4,2,T], "
          "[1,4,T], [1,6,2,T], or [1,6,T])");
    }
    const std::size_t out_stems = static_cast<std::size_t>(out_shape[1]);
    const std::int64_t raw_out_t = out_shape.back();
    if (raw_out_t <= 0) {
      throw std::runtime_error(
          "ONNX separator output tensor has non-positive time dimension");
    }
    const std::size_t out_t = static_cast<std::size_t>(raw_out_t);
    const std::size_t out_channels = is_stereo_out ? 2u : 1u;
    if (out_t > std::numeric_limits<std::size_t>::max() /
                    (out_stems * out_channels)) {
      throw std::runtime_error(
          "ONNX separator output tensor dimensions overflow size_t");
    }
    const std::size_t expected_elems = out_stems * out_channels * out_t;
    if (out_info.GetElementCount() < expected_elems || out_ptr == nullptr) {
      throw std::runtime_error(
          "ONNX separator output tensor smaller than declared shape");
    }
    if (num_stems == 0) {
      num_stems = out_stems;
      accum.assign(in_frames * num_stems * 2u, 0.0f);
    } else if (out_stems != num_stems) {
      throw std::runtime_error(
          "ONNX separator stem count changed between segments");
    }

    const std::size_t valid =
        std::min({out_t, seg_len, in_frames - start});
    for (std::size_t i = 0; i < valid; ++i) {
      const float w = win[i];
      const std::size_t frame_idx = start + i;
      weight_sum[frame_idx] += w;
      for (std::size_t s = 0; s < num_stems; ++s) {
        const std::size_t base = (frame_idx * num_stems + s) * 2u;
        if (is_stereo_out) {
          const float l = finite_or_zero(out_ptr[(s * 2u) * out_t + i]);
          const float r = finite_or_zero(out_ptr[(s * 2u + 1u) * out_t + i]);
          accum[base] += l * w;
          accum[base + 1u] += r * w;
        } else {
          const float v = finite_or_zero(out_ptr[s * out_t + i]) * w;
          accum[base] += v;
          accum[base + 1u] += v;
        }
      }
    }
  }

  if (num_stems != 4u && num_stems != 6u) {
    throw std::runtime_error(
        "ONNX separator produced no valid stem outputs");
  }

  auto build_stem = [&](std::initializer_list<std::size_t> demucs_indices) {
    overtone::core::AudioBuffer buf;
    buf.sample_rate = config_.sample_rate;
    buf.channels = (mix.channels == 1) ? 1 : 2;
    buf.samples.resize(in_frames * static_cast<std::size_t>(buf.channels));
    for (std::size_t i = 0; i < in_frames; ++i) {
      const float inv = (weight_sum[i] > 1e-8f) ? (1.0f / weight_sum[i]) : 0.0f;
      float l = 0.0f;
      float r = 0.0f;
      for (const std::size_t stem_idx : demucs_indices) {
        const std::size_t base = (i * num_stems + stem_idx) * 2u;
        l += accum[base];
        r += accum[base + 1u];
      }
      l = finite_or_zero(l * inv);
      r = finite_or_zero(r * inv);
      if (buf.channels == 1) {
        buf.samples[i] = 0.5f * (l + r);
      } else {
        buf.samples[i * 2u] = l;
        buf.samples[i * 2u + 1u] = r;
      }
    }
    if (buf.sample_rate != mix.sample_rate) {
      buf = overtone::core::ResampleAudio(buf, mix.sample_rate);
    }
    return buf;
  };
  stems.drums = build_stem({0});
  stems.bass = build_stem({1});
  stems.other = build_stem({2});
  stems.vocals = build_stem({3});
  if (num_stems == 6u) {
    stems.guitar = build_stem({4});
    stems.piano = build_stem({5});
  }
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
