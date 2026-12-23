#include "overtone/separation/onnx_demucs_separator.h"

#include <cmath>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "overtone/core/onnx_ep.h"
#include "overtone/core/onnx_session.h"

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <unordered_map>
#include <vector>

#include "overtone/core/dsp.h"
#endif

namespace overtone::separation {

struct OnnxDemucsSeparator::Impl {
#ifdef OVT_USE_ONNXRUNTIME
  overtone::core::OnnxSession runtime;
  std::vector<std::string> input_names;
  std::vector<std::vector<std::int64_t>> input_shapes;
  std::vector<std::string> output_names;

  static std::shared_ptr<Impl> GetCached(const std::string& model_path) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<Impl>> cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    const std::string key =
        (overtone::core::IsOnnxCpuForced() ? "cpu:" : "auto:") + model_path;
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    auto created = std::make_shared<Impl>(model_path);
    cache.emplace(key, created);
    return created;
  }

  explicit Impl(const std::string& model_path)
      : runtime("ovt_demucs", model_path, true) {
    const auto& session = runtime.Metadata();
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
      impl_(std::move(other.impl_)) {
}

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

std::string OnnxDemucsSeparator::DetectExecutionProvider() {
  return overtone::core::DetectOnnxExecutionProvider();
}

bool OnnxDemucsSeparator::IsGpuAvailable() {
  return overtone::core::IsOnnxGpuAvailable();
}

std::string OnnxDemucsSeparator::Name() const { return "HTDemucs-ONNX"; }

std::string OnnxDemucsSeparator::ActiveProvider() const {
#ifdef OVT_USE_ONNXRUNTIME
  std::lock_guard<std::mutex> lock(impl_mutex_);
  if (impl_) return impl_->runtime.ActiveProvider();
#endif
  return "none";
}

std::string OnnxDemucsSeparator::FallbackProvider() const {
#ifdef OVT_USE_ONNXRUNTIME
  std::lock_guard<std::mutex> lock(impl_mutex_);
  if (impl_) return impl_->runtime.FallbackProvider();
#endif
  return "none";
}

overtone::core::StemSet OnnxDemucsSeparator::Separate(
    const overtone::core::AudioBuffer& mix) const {
  return SeparateWithProgress(mix, {});
}

overtone::core::StemSet OnnxDemucsSeparator::SeparateWithProgress(
    const overtone::core::AudioBuffer& mix,
    const std::function<void(int done, int total)>& on_progress) const try {
#ifdef OVT_USE_ONNXRUNTIME
  if (model_path_.empty()) {
    throw overtone::core::OnnxModelError(true,
                                         "Missing separator model path");
  }
  std::shared_ptr<Impl> impl;
  {
    std::lock_guard<std::mutex> lock(impl_mutex_);
    if (!impl_) {
      impl_ = Impl::GetCached(model_path_);
    }
    impl = impl_;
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
  //     (guitar and piano stay separate for independent mixer controls).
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

  const std::size_t num_inputs = impl->input_names.size();
  if ((num_inputs != 1 && num_inputs != 2) || impl->output_names.empty()) {
    throw overtone::core::OnnxModelError(true,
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
    const auto& time_model_shape = impl->input_shapes[0];
    if (time_model_shape.size() != 3 ||
        (time_model_shape[0] > 0 && time_model_shape[0] != 1) ||
        (time_model_shape[1] > 0 && time_model_shape[1] != 2)) {
      throw overtone::core::OnnxModelError(true,
          "ONNX waveform separator input must have shape [1,2,T]");
    }
    in_ptrs.push_back(impl->input_names[0].c_str());
  } else {
    // Match inputs by tensor rank so reversed [freq, time] exports still work.
    bool found_time = false;
    bool found_freq = false;
    for (std::size_t i = 0; i < impl->input_shapes.size(); ++i) {
      const auto& shape = impl->input_shapes[i];
      if (shape.size() == 3 && !found_time) {
        time_idx = i;
        found_time = true;
      } else if (shape.size() == 4 && !found_freq) {
        freq_idx = i;
        found_freq = true;
      }
    }
    if (!found_time || !found_freq) {
      throw overtone::core::OnnxModelError(true,
          "Loaded ONNX graph does not match expected external-STFT I/O "
          "signature (requires 3D time [1,2,T] and 4D freq [1,4,B,F] inputs)");
    }
    const auto& time_model_shape = impl->input_shapes[time_idx];
    if ((time_model_shape[0] > 0 && time_model_shape[0] != 1) ||
        (time_model_shape[1] > 0 && time_model_shape[1] != 2)) {
      throw overtone::core::OnnxModelError(true,
          "ONNX separator time input must have shape [1,2,T]");
    }
    const auto& freq_model_shape = impl->input_shapes[freq_idx];
    if ((freq_model_shape[0] > 0 && freq_model_shape[0] != 1) ||
        (freq_model_shape[1] > 0 && freq_model_shape[1] != 4)) {
      throw overtone::core::OnnxModelError(true,
          "ONNX separator freq input must have shape [1,4,B,F]");
    }
    if (freq_model_shape[2] > 0) {
      if (freq_model_shape[2] != kDefaultFreqBins &&
          freq_model_shape[2] != kDefaultFreqBins + 1) {
        throw overtone::core::OnnxModelError(true,
            "ONNX separator freq input bin count is incompatible with 4096-pt "
            "Hann STFT (expected 2048, or 2049 with Nyquist)");
      }
      expected_bins = static_cast<int>(freq_model_shape[2]);
    }
    in_ptrs.push_back(impl->input_names[time_idx].c_str());
    in_ptrs.push_back(impl->input_names[freq_idx].c_str());
  }

  std::vector<const char*> out_ptrs;
  out_ptrs.reserve(impl->output_names.size());
  for (const auto& name : impl->output_names) out_ptrs.push_back(name.c_str());

  overtone::core::AudioBuffer resampled;
  if (mix.sample_rate != config_.sample_rate) {
    resampled = overtone::core::ResampleAudio(mix, config_.sample_rate);
  }
  const auto& working =
      mix.sample_rate == config_.sample_rate ? mix : resampled;
  const std::size_t in_frames = working.num_frames();
  const std::int64_t model_seg_len = impl->input_shapes[time_idx][2];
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

  // Overlap-add directly into each stem. Avoid keeping a second copy of all
  // six stereo tracks while constructing the result.
  const std::array<overtone::core::AudioBuffer*, 6> tracks = {
      &stems.drums, &stems.bass, &stems.other,
      &stems.vocals, &stems.guitar, &stems.piano};
  constexpr std::size_t kOther = 2;
  const int channels = (mix.channels == 1) ? 1 : 2;
  std::size_t num_stems = 0;
  std::vector<float> win(seg_len, 1.0f);
  if (seg_len > 2) {
    const std::size_t overlap_len = (seg_len > step) ? (seg_len - step) : 0u;
    const std::size_t fade = std::min<std::size_t>(seg_len / 2, overlap_len);
    for (std::size_t i = 0; i < fade; ++i) {
      const double phase = std::numbers::pi_v<double> *
                           (static_cast<double>(i) + 0.5) /
                           static_cast<double>(fade);
      const float w = static_cast<float>(0.5 * (1.0 - std::cos(phase)));
      win[i] = w;
      win[seg_len - 1 - i] = w;
    }
  }

  // Precompute STFT plan, periodic Hann window, and reusable scratch buffers
  // once so the segment loop performs zero per-segment heap allocations.
  constexpr std::size_t kFftSize = static_cast<std::size_t>(kStftFftSize);
  constexpr std::size_t kHopSize = static_cast<std::size_t>(kStftHopSize);
  const std::size_t stft_frames =
      (seg_len <= kFftSize) ? 1u : (1u + (seg_len - 1u) / kHopSize);
  const std::size_t bins_sz = static_cast<std::size_t>(expected_bins);
  std::vector<float> hann_window;
  overtone::core::FftPlan fft_plan(kFftSize);
  std::vector<float> windowed;
  std::vector<std::complex<float>> bins;
  std::vector<float> freq_input;
  if (!waveform_only) {
    hann_window = overtone::core::MakeWindow(
        kStftFftSize, overtone::core::WindowType::kHann, true);
    windowed.assign(kFftSize, 0.0f);
    bins.assign(kFftSize / 2u + 1u, {0.0f, 0.0f});
    freq_input.assign(4u * bins_sz * stft_frames, 0.0f);
  }
  const std::array<std::int64_t, 3> time_shape = {
      1, 2, static_cast<std::int64_t>(seg_len)};
  const std::array<std::int64_t, 4> freq_shape = {
      1, 4, expected_bins, static_cast<std::int64_t>(stft_frames)};
  const std::size_t plane = bins_sz * stft_frames;
  // Stop once the previous segment covered the song. When crossfading, end
  // the last segment on the last sample to give it real context on the left.
  const std::size_t last_start =
      in_frames > seg_len ? in_frames - seg_len : 0;
  const int total_segs =
      1 + static_cast<int>((last_start + step - 1u) / step);

  for (int seg_idx = 0; seg_idx < total_segs; ++seg_idx) {
    const std::size_t nominal = static_cast<std::size_t>(seg_idx) * step;
    const std::size_t start =
        step < seg_len ? std::min(nominal, last_start) : nominal;
    for (std::size_t i = 0; i < seg_len; ++i) {
      time_input[i] = stereo_at(start + i, 0);
      time_input[seg_len + i] = stereo_at(start + i, 1);
    }

    std::vector<Ort::Value> inputs;
    inputs.reserve(num_inputs);
    inputs.push_back(Ort::Value::CreateTensor<float>(
        mem_info, time_input.data(), time_input.size(), time_shape.data(),
        time_shape.size()));

    if (!waveform_only) {
      for (std::size_t ch = 0; ch < 2u; ++ch) {
        const float* src = time_input.data() + ch * seg_len;
        const std::size_t re_plane = (ch * 2u) * plane;
        const std::size_t im_plane = (ch * 2u + 1u) * plane;
        for (std::size_t f = 0; f < stft_frames; ++f) {
          const std::size_t f_start = f * kHopSize;
          const std::size_t copy_n =
              (f_start < seg_len) ? std::min(kFftSize, seg_len - f_start) : 0u;
          for (std::size_t i = 0; i < copy_n; ++i) {
            windowed[i] = src[f_start + i] * hann_window[i];
          }
          if (copy_n < kFftSize) {
            std::fill(windowed.begin() + static_cast<std::ptrdiff_t>(copy_n),
                      windowed.end(), 0.0f);
          }
          fft_plan.ExecuteReal(windowed.data(), bins.data());
          for (std::size_t b = 0; b < bins_sz; ++b) {
            const std::size_t dst = b * stft_frames + f;
            freq_input[re_plane + dst] = bins[b].real();
            freq_input[im_plane + dst] = bins[b].imag();
          }
        }
      }
      inputs.push_back(Ort::Value::CreateTensor<float>(
          mem_info, freq_input.data(), freq_input.size(), freq_shape.data(),
          freq_shape.size()));
    }

    const bool segment_has_signal = std::any_of(
        time_input.begin(), time_input.end(), [](float x) {
          return std::isfinite(x) && std::abs(x) > 1e-6f;
        });
    auto outputs = impl->runtime.Run(in_ptrs.data(), inputs.data(),
                                     inputs.size(), out_ptrs.data(),
                                     out_ptrs.size(), segment_has_signal);
    if (outputs.empty()) {
      throw overtone::core::OnnxModelError(true,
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
      throw overtone::core::OnnxModelError(true,
          "Unexpected ONNX separator output shape (expected [1,4,2,T], "
          "[1,4,T], [1,6,2,T], or [1,6,T])");
    }
    const std::size_t out_stems = static_cast<std::size_t>(out_shape[1]);
    const std::int64_t raw_out_t = out_shape.back();
    if (raw_out_t <= 0) {
      throw overtone::core::OnnxModelError(true,
          "ONNX separator output tensor has non-positive time dimension");
    }
    const std::size_t out_t = static_cast<std::size_t>(raw_out_t);
    const std::size_t out_channels = is_stereo_out ? 2u : 1u;
    if (out_t > std::numeric_limits<std::size_t>::max() /
                    (out_stems * out_channels)) {
      throw overtone::core::OnnxModelError(true,
          "ONNX separator output tensor dimensions overflow size_t");
    }
    const std::size_t expected_elems = out_stems * out_channels * out_t;
    if (out_info.GetElementCount() < expected_elems || out_ptr == nullptr) {
      throw overtone::core::OnnxModelError(true,
          "ONNX separator output tensor smaller than declared shape");
    }
    if (num_stems == 0) {
      num_stems = out_stems;
      for (std::size_t s = 0; s < num_stems; ++s) {
        tracks[s]->sample_rate = config_.sample_rate;
        tracks[s]->channels = channels;
        if (s != kOther) tracks[s]->samples.assign(in_frames * channels, 0.0f);
      }
    } else if (out_stems != num_stems) {
      throw overtone::core::OnnxModelError(true,
          "ONNX separator stem count changed between segments");
    }

    const std::size_t valid = std::min(seg_len, in_frames - start);
    if (out_t < valid) {
      throw overtone::core::OnnxModelError(true,
          "ONNX separator output is shorter than its input segment");
    }
    for (std::size_t i = 0; i < valid; ++i) {
      weight_sum[start + i] += win[i];
    }
    for (std::size_t s = 0; s < num_stems; ++s) {
      if (s == kOther) continue;
      const float* left = out_ptr + s * out_channels * out_t;
      const float* right = is_stereo_out ? left + out_t : left;
      auto& samples = tracks[s]->samples;
      for (std::size_t i = 0; i < valid; ++i) {
        const float l = finite_or_zero(left[i]);
        const float r = finite_or_zero(right[i]);
        if (channels == 1) {
          samples[start + i] += 0.5f * (l + r) * win[i];
        } else {
          samples[2 * (start + i)] += l * win[i];
          samples[2 * (start + i) + 1] += r * win[i];
        }
      }
    }
    if (on_progress) {
      on_progress(seg_idx + 1, total_segs);
    }
  }

  if (num_stems != 4u && num_stems != 6u) {
    throw overtone::core::OnnxModelError(true,
        "ONNX separator produced no valid stem outputs");
  }

  // A Hann fade can start well below 1e-8 for long segments. Keep every
  // positive weight or the first samples of the song will disappear.
  for (float& w : weight_sum) {
    w = w > 0.0f ? 1.0f / w : 0.0f;
  }
  for (std::size_t s = 0; s < num_stems; ++s) {
    if (s == kOther) continue;
    auto& track = *tracks[s];
    for (std::size_t i = 0; i < in_frames; ++i) {
      for (int ch = 0; ch < channels; ++ch) {
        float& sample = track.at(i, ch);
        sample = finite_or_zero(sample * weight_sum[i]);
      }
    }
    if (track.sample_rate != mix.sample_rate) {
      track = overtone::core::ResampleAudio(track, mix.sample_rate);
      // Round-trip conversion can add or remove a frame.
      track.samples.resize(mix.num_frames() * channels, 0.0f);
    }
  }
  // Enforce mixture consistency by assigning the model's residual to Other.
  // Algebraically this is Other + (mix - sum of all estimates), so there is
  // no need to store or resample the raw Other estimate. Distributing the
  // residual equally also puts unwanted sound into quiet or absent sources.
  stems.other.sample_rate = mix.sample_rate;
  stems.other.samples.resize(mix.num_frames() * channels);
  for (std::size_t i = 0; i < mix.num_frames(); ++i) {
    for (int ch = 0; ch < channels; ++ch) {
      float sum = stems.drums.at(i, ch) + stems.bass.at(i, ch) +
                  stems.vocals.at(i, ch);
      if (num_stems == 6) {
        sum += stems.guitar.at(i, ch) + stems.piano.at(i, ch);
      }
      stems.other.at(i, ch) = finite_or_zero(mix.at(i, ch) - sum);
    }
  }
  return stems;
#else
  (void)mix;
  (void)on_progress;
  throw overtone::core::OnnxModelError(true,
      "OnnxDemucsSeparator is disabled in this build. Rebuild with "
      "-DOVERTONE_USE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<path> and supply "
      "an HTDemucs model exported via demucs-onnx.");
#endif
#ifdef OVT_USE_ONNXRUNTIME
} catch (const Ort::Exception& error) {
  throw overtone::core::OnnxModelError(true, error.what());
#endif
} catch (const std::filesystem::filesystem_error& error) {
  throw overtone::core::OnnxModelError(true, error.what());
}

}  // namespace overtone::separation
