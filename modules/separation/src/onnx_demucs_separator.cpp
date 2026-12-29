#include "overtone/separation/onnx_demucs_separator.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "overtone/core/onnx_ep.h"
#include "overtone/core/onnx_session.h"

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>

#include <bit>
#include <complex>
#include <limits>
#include <numbers>
#include <random>
#include <thread>
#include <unordered_map>

#include "overtone/core/dsp.h"
#endif

namespace overtone::separation {
namespace {

inline float FiniteOrZero(float v) { return std::isfinite(v) ? v : 0.0f; }

void ValidateStemMatchesMix(const overtone::core::AudioBuffer& stem,
                            const overtone::core::AudioBuffer& mix,
                            const char* message) {
  if (!stem.empty() && (stem.channels != mix.channels ||
                        stem.sample_rate != mix.sample_rate ||
                        stem.samples.size() != mix.samples.size())) {
    throw std::invalid_argument(message);
  }
}

void AssignResidualToOther(const overtone::core::AudioBuffer& mix,
                           overtone::core::StemSet* stems) {
  const std::size_t total = mix.samples.size();
  const std::array<const overtone::core::AudioBuffer*, 5> active = {
      &stems->vocals, &stems->drums, &stems->bass, &stems->guitar,
      &stems->piano};
  stems->other.sample_rate = mix.sample_rate;
  stems->other.channels = mix.channels;
  stems->other.samples.resize(total);
  for (std::size_t i = 0; i < total; ++i) {
    float sum = 0.0f;
    for (const auto* track : active) {
      if (!track->empty()) sum += FiniteOrZero(track->samples[i]);
    }
    stems->other.samples[i] = FiniteOrZero(mix.samples[i] - sum);
  }
}

#ifdef OVT_USE_ONNXRUNTIME
overtone::core::AudioBuffer AlignBufferToFormat(
    const overtone::core::AudioBuffer& src, int target_sr, int target_channels,
    std::size_t target_frames) {
  overtone::core::AudioBuffer out;
  out.sample_rate = target_sr;
  out.channels = target_channels;
  const std::size_t ch_sz = static_cast<std::size_t>(target_channels);
  out.samples.assign(target_frames * ch_sz, 0.0f);
  if (src.empty() || target_sr <= 0 || target_channels <= 0 ||
      target_frames == 0u) {
    return out;
  }
  overtone::core::AudioBuffer resampled;
  const overtone::core::AudioBuffer* work = &src;
  if (src.sample_rate != target_sr) {
    resampled = overtone::core::ResampleAudio(src, target_sr);
    work = &resampled;
  }
  const std::size_t copy_frames = std::min(target_frames, work->num_frames());
  for (std::size_t i = 0; i < copy_frames; ++i) {
    if (work->channels == target_channels) {
      for (int ch = 0; ch < target_channels; ++ch) {
        out.at(i, ch) = FiniteOrZero(work->at(i, ch));
      }
    } else if (work->channels == 1 && target_channels == 2) {
      const float s = FiniteOrZero(work->at(i, 0));
      out.at(i, 0) = s;
      out.at(i, 1) = s;
    } else if (work->channels == 2 && target_channels == 1) {
      out.at(i, 0) = FiniteOrZero(0.5f * (work->at(i, 0) + work->at(i, 1)));
    } else {
      const int copy_ch = std::min(work->channels, target_channels);
      for (int ch = 0; ch < copy_ch; ++ch) {
        out.at(i, ch) = FiniteOrZero(work->at(i, ch));
      }
    }
  }
  return out;
}

void SanitizeStemInPlace(overtone::core::AudioBuffer* track) {
  if (!track) return;
  for (float& s : track->samples) {
    s = FiniteOrZero(s);
  }
}
#endif

#ifdef OVT_USE_ONNXRUNTIME
constexpr std::uint32_t kShiftRngSeed = 0x4F565444u;

// Portable IEEE-754 binary16 -> binary32 conversion (no _Float16 needed).
float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

void PrepareStftFeatures(const std::vector<float>& time_input,
                         std::size_t seg_len, std::size_t stft_frames,
                         std::size_t bins_sz,
                         const std::vector<float>& hann_window,
                         const overtone::core::FftPlan& fft_plan,
                         std::vector<std::vector<float>>* thread_windowed,
                         std::vector<std::vector<std::complex<float>>>*
                             thread_bins,
                         std::vector<float>* freq_input) {
  constexpr std::size_t kFftSize = 4096u;
  constexpr std::size_t kHopSize = 1024u;
  const std::size_t plane = bins_sz * stft_frames;
  const std::size_t total_jobs = 2u * stft_frames;
  const std::size_t num_threads = thread_windowed->size();

  auto run_range = [&](std::size_t tid, std::size_t j0, std::size_t j1) {
    auto& windowed = (*thread_windowed)[tid];
    auto& bins = (*thread_bins)[tid];
    for (std::size_t job = j0; job < j1; ++job) {
      const std::size_t ch = job / stft_frames;
      const std::size_t f = job % stft_frames;
      const float* src = time_input.data() + ch * seg_len;
      const std::size_t re_plane = (ch * 2u) * plane;
      const std::size_t im_plane = (ch * 2u + 1u) * plane;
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
        (*freq_input)[re_plane + dst] = bins[b].real();
        (*freq_input)[im_plane + dst] = bins[b].imag();
      }
    }
  };

  if (num_threads <= 1u) {
    run_range(0, 0, total_jobs);
    return;
  }

  std::vector<std::thread> workers;
  workers.reserve(num_threads - 1u);
  const std::size_t chunk = (total_jobs + num_threads - 1u) / num_threads;
  for (std::size_t t = 1u; t < num_threads; ++t) {
    const std::size_t j0 = t * chunk;
    if (j0 >= total_jobs) break;
    const std::size_t j1 = std::min(total_jobs, j0 + chunk);
    workers.emplace_back(run_range, t, j0, j1);
  }
  run_range(0, 0, std::min(total_jobs, chunk));
  for (auto& w : workers) w.join();
}

overtone::core::AudioBuffer BuildPassInput(
    const overtone::core::AudioBuffer& working, std::size_t left_pad,
    std::size_t right_pad, bool reflect_pad, bool swap_lr) {
  const std::size_t in_frames = working.num_frames();
  const std::size_t pass_frames = left_pad + in_frames + right_pad;
  overtone::core::AudioBuffer out;
  out.sample_rate = working.sample_rate;
  out.channels = working.channels;
  out.samples.resize(pass_frames * static_cast<std::size_t>(working.channels),
                     0.0f);
  for (std::size_t i = 0; i < pass_frames; ++i) {
    const std::ptrdiff_t orig =
        static_cast<std::ptrdiff_t>(i) - static_cast<std::ptrdiff_t>(left_pad);
    std::size_t src_idx = 0;
    bool valid = true;
    if (orig >= 0 && static_cast<std::size_t>(orig) < in_frames) {
      src_idx = static_cast<std::size_t>(orig);
    } else if (reflect_pad) {
      src_idx = ReflectPadIndex(orig, in_frames);
    } else {
      valid = false;
    }
    if (!valid) continue;
    if (working.channels == 2 && swap_lr) {
      out.at(i, 0) = working.at(src_idx, 1);
      out.at(i, 1) = working.at(src_idx, 0);
    } else {
      for (int ch = 0; ch < working.channels; ++ch) {
        out.at(i, ch) = working.at(src_idx, ch);
      }
    }
  }
  return out;
}
#endif

}  // namespace

std::size_t ReflectPadIndex(std::ptrdiff_t idx, std::size_t len) {
  if (len <= 1u) return 0u;
  const std::ptrdiff_t max_idx = static_cast<std::ptrdiff_t>(len - 1u);
  const std::ptrdiff_t period = 2 * max_idx;
  std::ptrdiff_t r = idx % period;
  if (r < 0) r += period;
  if (r > max_idx) r = period - r;
  return static_cast<std::size_t>(r);
}

void ApplyVocalSpecialistOverride(
    const overtone::core::AudioBuffer& mix,
    const overtone::core::AudioBuffer& specialist_vocals,
    bool residual_to_other, overtone::core::StemSet* stems) {
  if (!stems) {
    throw std::invalid_argument(
        "ApplyVocalSpecialistOverride requires a non-null StemSet pointer");
  }
  if (mix.empty()) {
    return;
  }
  if (specialist_vocals.channels != mix.channels ||
      specialist_vocals.sample_rate != mix.sample_rate ||
      specialist_vocals.samples.size() != mix.samples.size()) {
    throw std::invalid_argument(
        "ApplyVocalSpecialistOverride: specialist_vocals format must match "
        "mix");
  }
  const std::size_t total = mix.samples.size();
  const std::array<overtone::core::AudioBuffer*, 4> fixed_backing = {
      &stems->drums, &stems->bass, &stems->guitar, &stems->piano};
  for (const auto* track : fixed_backing) {
    if (!track->empty() && track->samples.size() != total) {
      throw std::invalid_argument(
          "ApplyVocalSpecialistOverride: backing stem size must match mix");
    }
  }
  if (!stems->other.empty() && stems->other.samples.size() != total) {
    throw std::invalid_argument(
        "ApplyVocalSpecialistOverride: other stem size must match mix");
  }

  stems->vocals.sample_rate = mix.sample_rate;
  stems->vocals.channels = mix.channels;
  stems->vocals.samples.resize(total);
  for (std::size_t i = 0; i < total; ++i) {
    stems->vocals.samples[i] = FiniteOrZero(specialist_vocals.samples[i]);
  }

  if (residual_to_other) {
    AssignResidualToOther(mix, stems);
    return;
  }

  double acc_energy = 0.0;
  double back_energy = 0.0;
  for (std::size_t i = 0; i < total; ++i) {
    const double acc = static_cast<double>(mix.samples[i]) -
                       static_cast<double>(stems->vocals.samples[i]);
    double back = stems->other.empty()
                      ? 0.0
                      : static_cast<double>(stems->other.samples[i]);
    for (const auto* track : fixed_backing) {
      if (!track->empty()) back += static_cast<double>(track->samples[i]);
    }
    acc_energy += acc * acc;
    back_energy += back * back;
  }

  if (back_energy > 1e-12) {
    const float scale =
        FiniteOrZero(static_cast<float>(std::sqrt(acc_energy / back_energy)));
    const std::array<overtone::core::AudioBuffer*, 5> all_backing = {
        &stems->drums, &stems->bass, &stems->other, &stems->guitar,
        &stems->piano};
    for (auto* track : all_backing) {
      if (track->empty()) continue;
      for (float& s : track->samples) {
        s = FiniteOrZero(s * scale);
      }
    }
  } else if (acc_energy > 1e-12) {
    stems->other.sample_rate = mix.sample_rate;
    stems->other.channels = mix.channels;
    stems->other.samples.resize(total);
    for (std::size_t i = 0; i < total; ++i) {
      stems->other.samples[i] =
          FiniteOrZero(mix.samples[i] - stems->vocals.samples[i]);
    }
  }
}

void ApplyStemEnsembleOverride(
    const overtone::core::AudioBuffer& mix,
    const overtone::core::StemSet& secondary, float bass_weight,
    float drums_weight, bool residual_to_other,
    overtone::core::StemSet* primary) {
  if (!primary) {
    throw std::invalid_argument(
        "ApplyStemEnsembleOverride requires a non-null StemSet pointer");
  }
  if (!std::isfinite(bass_weight) || bass_weight < 0.0f || bass_weight > 1.0f) {
    throw std::invalid_argument(
        "ApplyStemEnsembleOverride: bass_weight must be in [0, 1]");
  }
  if (!std::isfinite(drums_weight) || drums_weight < 0.0f ||
      drums_weight > 1.0f) {
    throw std::invalid_argument(
        "ApplyStemEnsembleOverride: drums_weight must be in [0, 1]");
  }
  if (mix.empty()) {
    return;
  }

  ValidateStemMatchesMix(
      secondary.bass, mix,
      "ApplyStemEnsembleOverride: secondary bass format must match mix");
  ValidateStemMatchesMix(
      secondary.drums, mix,
      "ApplyStemEnsembleOverride: secondary drums format must match mix");
  const std::array<const overtone::core::AudioBuffer*, 6> prim_stems = {
      &primary->vocals, &primary->drums,  &primary->bass,
      &primary->other,  &primary->guitar, &primary->piano};
  for (const auto* track : prim_stems) {
    ValidateStemMatchesMix(
        *track, mix,
        "ApplyStemEnsembleOverride: primary stem format must match mix");
  }

  const std::size_t total = mix.samples.size();
  auto blend_stem = [&](overtone::core::AudioBuffer* dst,
                        const overtone::core::AudioBuffer& sec, float weight) {
    if (sec.empty() || weight <= 0.0f) return;
    const bool had_dst = !dst->empty();
    if (!had_dst) {
      dst->sample_rate = mix.sample_rate;
      dst->channels = mix.channels;
      dst->samples.assign(total, 0.0f);
    }
    if (weight >= 1.0f) {
      for (std::size_t i = 0; i < total; ++i) {
        dst->samples[i] = FiniteOrZero(sec.samples[i]);
      }
      return;
    }
    const float prim_w = 1.0f - weight;
    for (std::size_t i = 0; i < total; ++i) {
      const float p = had_dst ? FiniteOrZero(dst->samples[i]) : 0.0f;
      const float s = FiniteOrZero(sec.samples[i]);
      dst->samples[i] = FiniteOrZero(prim_w * p + weight * s);
    }
  };

  blend_stem(&primary->bass, secondary.bass, bass_weight);
  blend_stem(&primary->drums, secondary.drums, drums_weight);

  if (residual_to_other) {
    AssignResidualToOther(mix, primary);
  }
}

void ApplySoftBleedGate(const overtone::core::AudioBuffer& mix, float gate_db,
                        bool residual_to_other,
                        overtone::core::StemSet* stems) {
  if (!stems) {
    throw std::invalid_argument(
        "ApplySoftBleedGate requires a non-null StemSet pointer");
  }
  if (!std::isfinite(gate_db) || gate_db < -120.0f || gate_db > -10.0f) {
    throw std::invalid_argument(
        "ApplySoftBleedGate: gate_db must be finite and in [-120, -10]");
  }
  if (mix.empty()) {
    return;
  }
  if (mix.sample_rate <= 0 || mix.channels <= 0) {
    throw std::invalid_argument(
        "ApplySoftBleedGate: mix sample_rate and channels must be positive");
  }
  const std::array<overtone::core::AudioBuffer*, 6> all_stems = {
      &stems->vocals, &stems->drums,  &stems->bass,
      &stems->other,  &stems->guitar, &stems->piano};
  for (const auto* track : all_stems) {
    ValidateStemMatchesMix(
        *track, mix,
        "ApplySoftBleedGate: stem format must match mix");
  }

  constexpr float kRatio = 2.5f;
  constexpr float kKneeDb = 6.0f;
  constexpr float kMinGainDb = -60.0f;
  constexpr double kHopSec = 0.010;
  constexpr double kWinSec = 0.020;
  constexpr float kTauSec = 0.020f;

  const std::size_t frames = mix.num_frames();
  const std::size_t ch_sz = static_cast<std::size_t>(mix.channels);
  const std::size_t hop_frames = std::max<std::size_t>(
      1u, static_cast<std::size_t>(
              std::llround(static_cast<double>(mix.sample_rate) * kHopSec)));
  const std::size_t win_frames = std::max<std::size_t>(
      hop_frames,
      static_cast<std::size_t>(
          std::llround(static_cast<double>(mix.sample_rate) * kWinSec)));
  const std::size_t half_win = win_frames / 2u;
  const std::size_t num_hops = (frames + hop_frames - 1u) / hop_frames;
  const double thresh_sq =
      std::pow(10.0, static_cast<double>(gate_db) / 10.0);
  const float smooth_coeff = std::exp(
      -static_cast<float>(hop_frames) /
      (kTauSec * static_cast<float>(mix.sample_rate)));

  const auto target_gain_for_mean_sq = [&](double mean_sq) -> float {
    if (mean_sq >= thresh_sq) return 1.0f;
    const double db = 10.0 * std::log10(std::max(mean_sq, 1e-24));
    const float under_db = gate_db - static_cast<float>(db);
    float gain_db = 0.0f;
    if (under_db <= kKneeDb) {
      const float u = under_db / kKneeDb;
      gain_db = -(kRatio - 1.0f) * kKneeDb * 0.5f * u * u;
    } else {
      gain_db = -(kRatio - 1.0f) * (under_db - 0.5f * kKneeDb);
    }
    gain_db = std::max(gain_db, kMinGainDb);
    return std::clamp(
        FiniteOrZero(static_cast<float>(std::pow(10.0, gain_db / 20.0))), 0.0f,
        1.0f);
  };

  std::vector<float> hop_gains(num_hops, 1.0f);
  const std::array<overtone::core::AudioBuffer*, 5> isolated = {
      &stems->vocals, &stems->bass, &stems->drums, &stems->guitar,
      &stems->piano};

  for (auto* track : isolated) {
    if (track->empty()) continue;
    for (std::size_t h = 0u; h < num_hops; ++h) {
      const std::size_t f0 = h * hop_frames;
      const std::size_t f1 = std::min(frames, f0 + hop_frames);
      const std::size_t fc = f0 + (f1 - f0) / 2u;
      const std::size_t w0 = (fc > half_win) ? (fc - half_win) : 0u;
      const std::size_t w1 = std::min(frames, fc + win_frames - half_win);
      const std::size_t sample_count = (w1 - w0) * ch_sz;
      double sq_sum = 0.0;
      for (std::size_t f = w0; f < w1; ++f) {
        const std::size_t base = f * ch_sz;
        for (std::size_t ch = 0u; ch < ch_sz; ++ch) {
          const double v = static_cast<double>(
              FiniteOrZero(track->samples[base + ch]));
          sq_sum += v * v;
        }
      }
      const double mean_sq =
          (sample_count > 0u) ? (sq_sum / static_cast<double>(sample_count))
                              : 0.0;
      hop_gains[h] = target_gain_for_mean_sq(mean_sq);
    }

    float g = hop_gains[0];
    for (std::size_t h = 1u; h < num_hops; ++h) {
      const float target = hop_gains[h];
      if (target == 1.0f && g == 1.0f) {
        hop_gains[h] = 1.0f;
      } else {
        g = smooth_coeff * g + (1.0f - smooth_coeff) * target;
        hop_gains[h] = std::clamp(FiniteOrZero(g), 0.0f, 1.0f);
      }
    }

    for (std::size_t h = 0u; h < num_hops; ++h) {
      const std::size_t f0 = h * hop_frames;
      const std::size_t f1 = std::min(frames, f0 + hop_frames);
      const float g0 = (h == 0u) ? hop_gains[0] : hop_gains[h - 1u];
      const float g1 = hop_gains[h];
      if (g0 == 1.0f && g1 == 1.0f) continue;
      const std::size_t span = f1 - f0;
      const float inv_span =
          (span > 0u) ? (1.0f / static_cast<float>(span)) : 0.0f;
      for (std::size_t f = f0; f < f1; ++f) {
        const float t = static_cast<float>(f - f0) * inv_span;
        const float gain = g0 + (g1 - g0) * t;
        const std::size_t base = f * ch_sz;
        for (std::size_t ch = 0u; ch < ch_sz; ++ch) {
          track->samples[base + ch] =
              FiniteOrZero(track->samples[base + ch] * gain);
        }
      }
    }
  }

  if (residual_to_other) {
    AssignResidualToOther(mix, stems);
  }
}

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

  static bool NeedsDisabledMemPattern(const std::string& model_path) {
    std::string lower = model_path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char ch) {
                     return static_cast<char>(std::tolower(ch));
                   });
    return lower.find("roformer") != std::string::npos;
  }

  explicit Impl(const std::string& model_path)
      : runtime("ovt_demucs", model_path, true,
                NeedsDisabledMemPattern(model_path)) {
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
    : model_path_(std::move(model_path)), config_(std::move(config)) {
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
  if (config_.shifts < 0) {
    throw std::invalid_argument("DemucsConfig::shifts must be non-negative");
  }
  if (!std::isfinite(config_.secondary_bass_weight) ||
      config_.secondary_bass_weight < 0.0f ||
      config_.secondary_bass_weight > 1.0f) {
    throw std::invalid_argument(
        "DemucsConfig::secondary_bass_weight must be in [0, 1]");
  }
  if (!std::isfinite(config_.secondary_drums_weight) ||
      config_.secondary_drums_weight < 0.0f ||
      config_.secondary_drums_weight > 1.0f) {
    throw std::invalid_argument(
        "DemucsConfig::secondary_drums_weight must be in [0, 1]");
  }
  if (!std::isfinite(config_.bleed_gate_db) ||
      config_.bleed_gate_db < -120.0f || config_.bleed_gate_db > -10.0f) {
    throw std::invalid_argument(
        "DemucsConfig::bleed_gate_db must be finite and in [-120, -10]");
  }
}

OnnxDemucsSeparator::~OnnxDemucsSeparator() = default;

OnnxDemucsSeparator::OnnxDemucsSeparator(OnnxDemucsSeparator&& other) noexcept
    : model_path_(std::move(other.model_path_)),
      config_(std::move(other.config_)),
      impl_(std::move(other.impl_)) {
}

OnnxDemucsSeparator& OnnxDemucsSeparator::operator=(
    OnnxDemucsSeparator&& other) noexcept {
  if (this != &other) {
    model_path_ = std::move(other.model_path_);
    config_ = std::move(other.config_);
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

  // Supported ONNX graph signatures:
  //   1. Embedded-STFT waveform model (1 input):
  //      - mix input: [1, 2, segment_samples]
  //   2. External-STFT model (2 inputs, either order):
  //      - time input: [1, 2, segment_samples]
  //      - freq input: [1, 4, num_bins, num_frames] (real/imag per L/R; 2048
  //        bins from 4096-pt Hann STFT, hop 1024, or 2049 with Nyquist)
  // Output layout supported: [1, S, 2, T] (stereo) or [1, S, T] (mono),
  // float32 or float16:
  //   - S = 2 (vocal specialist, e.g., Mel-Band RoFormer): [vocals, other]
  //   - S = 4 (HTDemucs): [drums, bass, other, vocals]
  //   - S = 6 (htdemucs_6s): [drums, bass, other, vocals, guitar, piano]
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
    throw overtone::core::OnnxModelError(
        true,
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
      throw overtone::core::OnnxModelError(
          true, "ONNX waveform separator input must have shape [1,2,T]");
    }
    in_ptrs.push_back(impl->input_names[0].c_str());
  } else {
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
      throw overtone::core::OnnxModelError(
          true,
          "Loaded ONNX graph does not match expected external-STFT I/O "
          "signature (requires 3D time [1,2,T] and 4D freq [1,4,B,F] inputs)");
    }
    const auto& time_model_shape = impl->input_shapes[time_idx];
    if ((time_model_shape[0] > 0 && time_model_shape[0] != 1) ||
        (time_model_shape[1] > 0 && time_model_shape[1] != 2)) {
      throw overtone::core::OnnxModelError(
          true, "ONNX separator time input must have shape [1,2,T]");
    }
    const auto& freq_model_shape = impl->input_shapes[freq_idx];
    if ((freq_model_shape[0] > 0 && freq_model_shape[0] != 1) ||
        (freq_model_shape[1] > 0 && freq_model_shape[1] != 4)) {
      throw overtone::core::OnnxModelError(
          true, "ONNX separator freq input must have shape [1,4,B,F]");
    }
    if (freq_model_shape[2] > 0) {
      if (freq_model_shape[2] != kDefaultFreqBins &&
          freq_model_shape[2] != kDefaultFreqBins + 1) {
        throw overtone::core::OnnxModelError(
            true,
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
  const int channels = (mix.channels == 1) ? 1 : 2;

  std::vector<float> win(seg_len, 1.0f);
  std::size_t fade = 0u;
  if (seg_len > 2) {
    const std::size_t overlap_len = (seg_len > step) ? (seg_len - step) : 0u;
    fade = std::min<std::size_t>(seg_len / 2, overlap_len);
    for (std::size_t i = 0; i < fade; ++i) {
      const double phase = std::numbers::pi_v<double> *
                           (static_cast<double>(i) + 0.5) /
                           static_cast<double>(fade);
      const float w = static_cast<float>(0.5 * (1.0 - std::cos(phase)));
      win[i] = w;
      win[seg_len - 1 - i] = w;
    }
  }

  // Precompute STFT plan, Hann window, scratch buffers, and ORT input tensors
  // once so the segment loop performs zero per-segment heap allocations.
  constexpr std::size_t kFftSize = static_cast<std::size_t>(kStftFftSize);
  constexpr std::size_t kHopSize = static_cast<std::size_t>(kStftHopSize);
  const std::size_t stft_frames =
      (seg_len <= kFftSize) ? 1u : (1u + (seg_len - 1u) / kHopSize);
  const std::size_t bins_sz = static_cast<std::size_t>(expected_bins);
  std::vector<float> time_input(2u * seg_len, 0.0f);
  std::vector<float> freq_input;
  std::vector<float> hann_window;
  overtone::core::FftPlan fft_plan(kFftSize);
  std::vector<std::vector<float>> thread_windowed;
  std::vector<std::vector<std::complex<float>>> thread_bins;

  if (!waveform_only) {
    hann_window = overtone::core::MakeWindow(
        kStftFftSize, overtone::core::WindowType::kHann, true);
    freq_input.assign(4u * bins_sz * stft_frames, 0.0f);
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t stft_threads =
        (stft_frames >= 32u)
            ? std::max<std::size_t>(
                  1u, std::min<std::size_t>({
                          static_cast<std::size_t>(hw ? hw : 1u),
                          std::size_t{8},
                          stft_frames / 8u,
                      }))
            : 1u;
    thread_windowed.assign(stft_threads, std::vector<float>(kFftSize, 0.0f));
    thread_bins.assign(
        stft_threads,
        std::vector<std::complex<float>>(kFftSize / 2u + 1u, {0.0f, 0.0f}));
  }

  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::array<std::int64_t, 3> time_shape = {
      1, 2, static_cast<std::int64_t>(seg_len)};
  const std::array<std::int64_t, 4> freq_shape = {
      1, 4, expected_bins, static_cast<std::int64_t>(stft_frames)};

  // Reuse Ort::Value descriptors across every segment and TTA pass since
  // time_input and freq_input backing pointers never reallocate.
  std::vector<Ort::Value> inputs;
  inputs.reserve(num_inputs);
  inputs.push_back(Ort::Value::CreateTensor<float>(
      mem_info, time_input.data(), time_input.size(), time_shape.data(),
      time_shape.size()));
  if (!waveform_only) {
    inputs.push_back(Ort::Value::CreateTensor<float>(
        mem_info, freq_input.data(), freq_input.size(), freq_shape.data(),
        freq_shape.size()));
  }

  const bool do_swap = config_.stereo_swap_tta && (working.channels == 2);
  const int shift_count = std::max(1, config_.shifts);
  const int total_passes = shift_count * (do_swap ? 2 : 1);
  const std::size_t max_shift =
      (config_.shifts > 0 && in_frames > 1u)
          ? std::min<std::size_t>(
                in_frames - 1u,
                static_cast<std::size_t>(config_.sample_rate / 2))
          : 0u;
  const std::size_t pass_frames = in_frames + max_shift;
  const std::size_t last_start =
      pass_frames > seg_len ? pass_frames - seg_len : 0u;
  const int total_segs =
      1 + static_cast<int>((last_start + step - 1u) / step);
  const int total_work = total_passes * total_segs;

  std::vector<std::size_t> shift_offsets(static_cast<std::size_t>(shift_count),
                                         0u);
  if (config_.shifts > 0 && max_shift > 0u) {
    std::mt19937 rng(kShiftRngSeed);
    std::uniform_int_distribution<std::size_t> dist(0u, max_shift);
    for (auto& off : shift_offsets) {
      off = dist(rng);
    }
  }

  auto make_tracks = [](overtone::core::StemSet* target,
                        std::size_t stem_count, std::size_t* other_idx) {
    std::array<overtone::core::AudioBuffer*, 6> tracks = {
        &target->drums,  &target->bass,   &target->other,
        &target->vocals, &target->guitar, &target->piano};
    if (stem_count == 2u) {
      // 2-stem vocal specialist layout: [0] = vocals, [1] = other.
      tracks[0] = &target->vocals;
      tracks[1] = &target->other;
      *other_idx = 1u;
    } else {
      *other_idx = 2u;
    }
    return tracks;
  };

  auto run_pass = [&](const overtone::core::AudioBuffer& pass_input,
                      int pass_idx, std::size_t* out_num_stems) {
    const std::size_t pf = pass_input.num_frames();
    const auto stereo_at = [&](std::size_t frame, int ch) -> float {
      std::size_t idx = frame;
      if (frame >= pf) {
        if (!config_.reflect_pad || pf == 0u) return 0.0f;
        idx = ReflectPadIndex(static_cast<std::ptrdiff_t>(frame), pf);
      }
      return (pass_input.channels == 1)
                 ? pass_input.at(idx, 0)
                 : pass_input.at(idx, ch % pass_input.channels);
    };

    overtone::core::StemSet pass_stems;
    std::vector<float> weight_sum(pf, 0.0f);
    std::size_t num_stems = 0u;
    std::size_t other_idx = 2u;
    std::array<overtone::core::AudioBuffer*, 6> tracks = {};

    for (int seg_idx = 0; seg_idx < total_segs; ++seg_idx) {
      const std::size_t nominal = static_cast<std::size_t>(seg_idx) * step;
      const std::size_t start =
          step < seg_len ? std::min(nominal, last_start) : nominal;
      for (std::size_t i = 0; i < seg_len; ++i) {
        time_input[i] = stereo_at(start + i, 0);
        time_input[seg_len + i] = stereo_at(start + i, 1);
      }

      if (!waveform_only) {
        PrepareStftFeatures(time_input, seg_len, stft_frames, bins_sz,
                            hann_window, fft_plan, &thread_windowed,
                            &thread_bins, &freq_input);
      }

      const bool segment_has_signal = std::any_of(
          time_input.begin(), time_input.end(),
          [](float x) { return std::isfinite(x) && std::abs(x) > 1e-6f; });
      auto outputs = impl->runtime.Run(in_ptrs.data(), inputs.data(),
                                       inputs.size(), out_ptrs.data(),
                                       out_ptrs.size(), segment_has_signal);
      if (outputs.empty()) {
        throw overtone::core::OnnxModelError(
            true, "OnnxDemucsSeparator ONNX session returned no outputs");
      }
      const auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
      const auto out_shape = out_info.GetShape();
      const auto out_elem_type = out_info.GetElementType();
      const bool is_fp32 =
          (out_elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      const bool is_fp16 =
          (out_elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
      if (!is_fp32 && !is_fp16) {
        throw overtone::core::OnnxModelError(
            true, "ONNX separator output tensor must be float32 or float16");
      }
      const float* out_ptr_f32 =
          is_fp32 ? outputs[0].GetTensorData<float>() : nullptr;
      const std::uint16_t* out_ptr_f16 =
          is_fp16
              ? static_cast<const std::uint16_t*>(outputs[0].GetTensorRawData())
              : nullptr;

      const bool valid_batch = (out_shape.size() >= 3 && out_shape[0] == 1);
      const bool supported_stem_count =
          valid_batch &&
          (out_shape[1] == 2 || out_shape[1] == 4 || out_shape[1] == 6);
      const bool is_stereo_out =
          supported_stem_count && out_shape.size() == 4 && out_shape[2] == 2;
      const bool is_mono_out = supported_stem_count && out_shape.size() == 3;
      if (!is_stereo_out && !is_mono_out) {
        throw overtone::core::OnnxModelError(
            true,
            "Unexpected ONNX separator output shape (expected [1,2,2,T], "
            "[1,2,T], [1,4,2,T], [1,4,T], [1,6,2,T], or [1,6,T])");
      }
      const std::size_t out_stems = static_cast<std::size_t>(out_shape[1]);
      const std::int64_t raw_out_t = out_shape.back();
      if (raw_out_t <= 0) {
        throw overtone::core::OnnxModelError(
            true,
            "ONNX separator output tensor has non-positive time dimension");
      }
      const std::size_t out_t = static_cast<std::size_t>(raw_out_t);
      const std::size_t out_channels = is_stereo_out ? 2u : 1u;
      if (out_t > std::numeric_limits<std::size_t>::max() /
                      (out_stems * out_channels)) {
        throw overtone::core::OnnxModelError(
            true, "ONNX separator output tensor dimensions overflow size_t");
      }
      const std::size_t expected_elems = out_stems * out_channels * out_t;
      if (out_info.GetElementCount() < expected_elems ||
          (is_fp32 ? (out_ptr_f32 == nullptr) : (out_ptr_f16 == nullptr))) {
        throw overtone::core::OnnxModelError(
            true, "ONNX separator output tensor smaller than declared shape");
      }
      if (num_stems == 0u) {
        num_stems = out_stems;
        tracks = make_tracks(&pass_stems, num_stems, &other_idx);
        for (std::size_t s = 0; s < num_stems; ++s) {
          tracks[s]->sample_rate = config_.sample_rate;
          tracks[s]->channels = channels;
          if (!config_.residual_to_other || s != other_idx) {
            tracks[s]->samples.assign(pf * static_cast<std::size_t>(channels),
                                      0.0f);
          }
        }
      } else if (out_stems != num_stems) {
        throw overtone::core::OnnxModelError(
            true, "ONNX separator stem count changed between segments");
      }

      const std::size_t valid = std::min(seg_len, pf - start);
      if (out_t < valid) {
        throw overtone::core::OnnxModelError(
            true, "ONNX separator output is shorter than its input segment");
      }
      // Disable raised-cosine fades on non-overlapping clip edges (and entire
      // short clips where total_segs == 1, e.g. RoFormer 352800-sample windows)
      // to avoid ~1e-10 edge weights losing precision on normalization.
      const bool fade_left = (seg_idx > 0);
      const bool fade_right = (seg_idx + 1 < total_segs);
      const auto seg_weight = [&](std::size_t i) -> float {
        if (!fade_left && i < fade) return 1.0f;
        if (!fade_right && i >= seg_len - fade) return 1.0f;
        return win[i];
      };
      for (std::size_t i = 0; i < valid; ++i) {
        weight_sum[start + i] += seg_weight(i);
      }
      // Network biases can produce audio from digital silence. Retain the
      // overlap weights and output shape, but discard that prediction.
      const bool silent = !segment_has_signal &&
          std::all_of(time_input.begin(), time_input.end(),
                      [](float x) { return x == 0.0f; });
      for (std::size_t s = 0; s < num_stems; ++s) {
        if (silent || (config_.residual_to_other && s == other_idx)) continue;
        const std::size_t base_off = s * out_channels * out_t;
        const std::size_t right_off =
            is_stereo_out ? (base_off + out_t) : base_off;
        auto& samples = tracks[s]->samples;
        for (std::size_t i = 0; i < valid; ++i) {
          const float w = seg_weight(i);
          const float l = FiniteOrZero(
              is_fp32 ? out_ptr_f32[base_off + i]
                      : HalfToFloat(out_ptr_f16[base_off + i]));
          const float r = FiniteOrZero(
              is_fp32 ? out_ptr_f32[right_off + i]
                      : HalfToFloat(out_ptr_f16[right_off + i]));
          if (channels == 1) {
            samples[start + i] += 0.5f * (l + r) * w;
          } else {
            samples[2u * (start + i)] += l * w;
            samples[2u * (start + i) + 1u] += r * w;
          }
        }
      }
      if (on_progress) {
        on_progress(pass_idx * total_segs + seg_idx + 1, total_work);
      }
    }

    if (num_stems != 2u && num_stems != 4u && num_stems != 6u) {
      throw overtone::core::OnnxModelError(
          true, "ONNX separator produced no valid stem outputs");
    }
    for (float& w : weight_sum) {
      w = w > 0.0f ? 1.0f / w : 0.0f;
    }
    for (std::size_t s = 0; s < num_stems; ++s) {
      if (config_.residual_to_other && s == other_idx) continue;
      auto& track = *tracks[s];
      for (std::size_t i = 0; i < pf; ++i) {
        for (int ch = 0; ch < channels; ++ch) {
          float& sample = track.at(i, ch);
          sample = FiniteOrZero(sample * weight_sum[i]);
        }
      }
    }
    *out_num_stems = num_stems;
    return pass_stems;
  };

  std::size_t num_stems = 0u;
  std::size_t other_idx = 2u;
  if (total_passes == 1 && max_shift == 0u) {
    stems = run_pass(working, 0, &num_stems);
    (void)make_tracks(&stems, num_stems, &other_idx);
  } else {
    const float inv_passes = 1.0f / static_cast<float>(total_passes);
    int pass_idx = 0;
    for (int s_idx = 0; s_idx < shift_count; ++s_idx) {
      const std::size_t left_pad =
          shift_offsets[static_cast<std::size_t>(s_idx)];
      const std::size_t right_pad = max_shift - left_pad;
      const int polarity_count = do_swap ? 2 : 1;
      for (int pol = 0; pol < polarity_count; ++pol) {
        const bool swap_lr = (pol == 1);
        const overtone::core::AudioBuffer pass_in = BuildPassInput(
            working, left_pad, right_pad, config_.reflect_pad, swap_lr);
        std::size_t pass_stems_count = 0u;
        overtone::core::StemSet pass_stems =
            run_pass(pass_in, pass_idx++, &pass_stems_count);
        if (num_stems == 0u) {
          num_stems = pass_stems_count;
          auto dst_tracks = make_tracks(&stems, num_stems, &other_idx);
          for (std::size_t s = 0; s < num_stems; ++s) {
            dst_tracks[s]->sample_rate = config_.sample_rate;
            dst_tracks[s]->channels = channels;
            if (!config_.residual_to_other || s != other_idx) {
              dst_tracks[s]->samples.assign(
                  in_frames * static_cast<std::size_t>(channels), 0.0f);
            }
          }
        } else if (pass_stems_count != num_stems) {
          throw overtone::core::OnnxModelError(
              true, "ONNX separator stem count changed between TTA passes");
        }
        auto dst_tracks = make_tracks(&stems, num_stems, &other_idx);
        auto src_tracks = make_tracks(&pass_stems, num_stems, &other_idx);
        for (std::size_t s = 0; s < num_stems; ++s) {
          if (config_.residual_to_other && s == other_idx) continue;
          auto& dst = *dst_tracks[s];
          const auto& src = *src_tracks[s];
          for (std::size_t i = 0; i < in_frames; ++i) {
            if (channels == 2 && swap_lr) {
              dst.at(i, 0) += src.at(left_pad + i, 1) * inv_passes;
              dst.at(i, 1) += src.at(left_pad + i, 0) * inv_passes;
            } else {
              for (int ch = 0; ch < channels; ++ch) {
                dst.at(i, ch) += src.at(left_pad + i, ch) * inv_passes;
              }
            }
          }
        }
      }
    }
  }

  auto tracks = make_tracks(&stems, num_stems, &other_idx);
  const std::size_t target_frames = mix.num_frames();
  for (std::size_t s = 0; s < num_stems; ++s) {
    if (config_.residual_to_other && s == other_idx) continue;
    auto& track = *tracks[s];
    if (track.sample_rate != mix.sample_rate || track.channels != channels ||
        track.num_frames() != target_frames) {
      track = AlignBufferToFormat(track, mix.sample_rate, channels,
                                  target_frames);
    } else {
      SanitizeStemInPlace(&track);
    }
  }
  overtone::core::AudioBuffer aligned_mix_buf;
  const overtone::core::AudioBuffer& aligned_mix =
      (mix.channels == channels)
          ? mix
          : (aligned_mix_buf = AlignBufferToFormat(mix, mix.sample_rate,
                                                   channels, target_frames));
  if (config_.residual_to_other) {
    // Enforce exact mixture consistency by assigning the residual to |other|.
    stems.other.sample_rate = mix.sample_rate;
    stems.other.channels = channels;
    stems.other.samples.resize(
        target_frames * static_cast<std::size_t>(channels));
    for (std::size_t i = 0; i < target_frames; ++i) {
      for (int ch = 0; ch < channels; ++ch) {
        float sum = stems.vocals.at(i, ch);
        if (num_stems >= 4u) {
          sum += stems.drums.at(i, ch) + stems.bass.at(i, ch);
        }
        if (num_stems == 6u) {
          sum += stems.guitar.at(i, ch) + stems.piano.at(i, ch);
        }
        stems.other.at(i, ch) = FiniteOrZero(aligned_mix.at(i, ch) - sum);
      }
    }
  }

  if (!config_.secondary_separator_model_path.empty() &&
      config_.secondary_separator_model_path != model_path_) {
    DemucsConfig sec_cfg = config_;
    sec_cfg.vocal_specialist_model_path.clear();
    sec_cfg.secondary_separator_model_path.clear();
    sec_cfg.soft_bleed_gate = false;
    sec_cfg.residual_to_other = false;
    OnnxDemucsSeparator secondary(config_.secondary_separator_model_path,
                                  sec_cfg);
    overtone::core::StemSet sec_stems = secondary.Separate(aligned_mix);
    if (!sec_stems.bass.empty()) {
      sec_stems.bass = AlignBufferToFormat(sec_stems.bass, mix.sample_rate,
                                           channels, target_frames);
    }
    if (!sec_stems.drums.empty()) {
      sec_stems.drums = AlignBufferToFormat(sec_stems.drums, mix.sample_rate,
                                            channels, target_frames);
    }
    ApplyStemEnsembleOverride(
        aligned_mix, sec_stems, config_.secondary_bass_weight,
        config_.secondary_drums_weight, config_.residual_to_other, &stems);
  }

  if (!config_.vocal_specialist_model_path.empty() &&
      config_.vocal_specialist_model_path != model_path_) {
    DemucsConfig spec_cfg = config_;
    spec_cfg.vocal_specialist_model_path.clear();
    spec_cfg.secondary_separator_model_path.clear();
    spec_cfg.soft_bleed_gate = false;
    spec_cfg.residual_to_other = false;
    OnnxDemucsSeparator specialist(config_.vocal_specialist_model_path,
                                   spec_cfg);
    overtone::core::StemSet spec_stems = specialist.Separate(aligned_mix);
    const overtone::core::AudioBuffer aligned_vocals = AlignBufferToFormat(
        spec_stems.vocals, mix.sample_rate, channels, target_frames);
    ApplyVocalSpecialistOverride(aligned_mix, aligned_vocals,
                                 config_.residual_to_other, &stems);
  }

  if (config_.soft_bleed_gate) {
    ApplySoftBleedGate(aligned_mix, config_.bleed_gate_db,
                       config_.residual_to_other, &stems);
  }
  return stems;
#else
  (void)mix;
  (void)on_progress;
  throw overtone::core::OnnxModelError(
      true,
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
