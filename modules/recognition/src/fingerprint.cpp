#include "overtone/recognition/fingerprint.h"

#include "overtone/core/dsp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace overtone::recognition {
namespace {

constexpr float kMinAbsoluteMagnitude = 1e-7f;

}  // namespace

void ValidateFingerprintConfig(const FingerprintConfig& config) {
  if (config.target_sample_rate <= 0) {
    throw std::invalid_argument("target_sample_rate must be positive");
  }
  if (config.fft_size <= 0 ||
      !overtone::core::IsPowerOfTwo(static_cast<std::size_t>(config.fft_size))) {
    throw std::invalid_argument("fft_size must be a positive power of two");
  }
  if (config.hop_size <= 0) {
    throw std::invalid_argument("hop_size must be positive");
  }
  if (config.peak_time_radius < 0 || config.peak_freq_radius < 0) {
    throw std::invalid_argument("peak radii must be non-negative");
  }
  if (!std::isfinite(config.min_magnitude_db)) {
    throw std::invalid_argument("min_magnitude_db must be finite");
  }
  if (config.max_peaks_per_frame < 0) {
    throw std::invalid_argument("max_peaks_per_frame must be non-negative");
  }
  if (config.fan_value < 0) {
    throw std::invalid_argument("fan_value must be non-negative");
  }
  if (config.min_time_delta < 0 || config.max_time_delta < config.min_time_delta) {
    throw std::invalid_argument("invalid time delta range");
  }
  if (config.max_freq_delta < 0) {
    throw std::invalid_argument("max_freq_delta must be non-negative");
  }
}

std::vector<SpectrogramPeak> ExtractPeaks(const overtone::core::Spectrogram& spec,
                                          const FingerprintConfig& config) {
  ValidateFingerprintConfig(config);
  if (spec.num_frames <= 0 || spec.num_bins <= 1 || spec.data.empty()) {
    return {};
  }
  if (config.max_peaks_per_frame == 0) {
    return {};
  }

  const std::vector<float> mags = overtone::core::ComputeMagnitudeSpectrogram(spec);
  const int num_bins = spec.num_bins;
  const int num_frames = spec.num_frames;

  float global_max = 0.0f;
  for (int t = 0; t < num_frames; ++t) {
    const std::size_t row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_bins);
    for (int f = 1; f < num_bins; ++f) {
      global_max = std::max(global_max, mags[row + static_cast<std::size_t>(f)]);
    }
  }
  if (global_max <= kMinAbsoluteMagnitude) {
    return {};
  }

  const float floor_mag = std::max(
      kMinAbsoluteMagnitude,
      global_max * std::pow(10.0f, config.min_magnitude_db / 20.0f));

  std::vector<SpectrogramPeak> peaks;
  std::vector<SpectrogramPeak> frame_candidates;

  for (int t = 0; t < num_frames; ++t) {
    frame_candidates.clear();
    const int t_begin = std::max(0, t - config.peak_time_radius);
    const int t_end = std::min(num_frames - 1, t + config.peak_time_radius);
    const std::size_t row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_bins);

    // Skip DC (bin 0) to prevent static bias from dominating landmarks.
    for (int f = 1; f < num_bins; ++f) {
      const float val = mags[row + static_cast<std::size_t>(f)];
      if (val < floor_mag) continue;

      const int f_begin = std::max(1, f - config.peak_freq_radius);
      const int f_end = std::min(num_bins - 1, f + config.peak_freq_radius);
      bool is_max = true;

      for (int nt = t_begin; nt <= t_end && is_max; ++nt) {
        const std::size_t nrow =
            static_cast<std::size_t>(nt) * static_cast<std::size_t>(num_bins);
        for (int nf = f_begin; nf <= f_end; ++nf) {
          if (nt == t && nf == f) continue;
          const float neighbor = mags[nrow + static_cast<std::size_t>(nf)];
          // Break exact plateaus deterministically in favor of the earlier cell.
          if (neighbor > val ||
              (neighbor == val && (nt < t || (nt == t && nf < f)))) {
            is_max = false;
            break;
          }
        }
      }

      if (is_max) {
        frame_candidates.push_back(SpectrogramPeak{t, f, val});
      }
    }

    const std::size_t cap = static_cast<std::size_t>(config.max_peaks_per_frame);
    if (frame_candidates.size() > cap) {
      std::partial_sort(
          frame_candidates.begin(),
          frame_candidates.begin() + static_cast<std::ptrdiff_t>(cap),
          frame_candidates.end(),
          [](const SpectrogramPeak& a, const SpectrogramPeak& b) {
            if (a.magnitude != b.magnitude) return a.magnitude > b.magnitude;
            return a.freq_bin < b.freq_bin;
          });
      frame_candidates.resize(cap);
      std::sort(frame_candidates.begin(), frame_candidates.end(),
                [](const SpectrogramPeak& a, const SpectrogramPeak& b) {
                  return a.freq_bin < b.freq_bin;
                });
    }

    peaks.insert(peaks.end(), frame_candidates.begin(), frame_candidates.end());
  }

  return peaks;
}

std::vector<HashEntry> PairPeaksIntoHashes(
    const std::vector<SpectrogramPeak>& peaks,
    const FingerprintConfig& config) {
  ValidateFingerprintConfig(config);
  if (peaks.size() < 2 || config.fan_value == 0) {
    return {};
  }

  std::vector<SpectrogramPeak> sorted = peaks;
  std::sort(sorted.begin(), sorted.end(),
            [](const SpectrogramPeak& a, const SpectrogramPeak& b) {
              if (a.time_frame != b.time_frame) {
                return a.time_frame < b.time_frame;
              }
              return a.freq_bin < b.freq_bin;
            });

  const int max_dt =
      std::min(config.max_time_delta, static_cast<int>(kHashTimeDeltaMask));
  const int max_bin = static_cast<int>(kHashFreqMask);

  std::vector<HashEntry> hashes;
  hashes.reserve(sorted.size() * static_cast<std::size_t>(config.fan_value));

  for (std::size_t i = 0; i < sorted.size(); ++i) {
    const SpectrogramPeak& anchor = sorted[i];
    if (anchor.time_frame < 0 || anchor.freq_bin < 0 ||
        anchor.freq_bin > max_bin) {
      continue;
    }

    int paired = 0;
    for (std::size_t j = i + 1; j < sorted.size() && paired < config.fan_value;
         ++j) {
      const SpectrogramPeak& target = sorted[j];
      const int dt = target.time_frame - anchor.time_frame;
      if (dt < config.min_time_delta) continue;
      if (dt > max_dt) break;
      if (target.freq_bin < 0 || target.freq_bin > max_bin) continue;
      if (std::abs(target.freq_bin - anchor.freq_bin) > config.max_freq_delta) {
        continue;
      }

      hashes.push_back(HashEntry{
          PackHash(anchor.freq_bin, target.freq_bin, dt),
          static_cast<std::uint32_t>(anchor.time_frame),
      });
      ++paired;
    }
  }

  return hashes;
}

std::vector<HashEntry> GenerateFingerprints(const overtone::core::AudioBuffer& audio,
                                            const FingerprintConfig& config) {
  ValidateFingerprintConfig(config);
  if (audio.empty() || audio.sample_rate <= 0) {
    return {};
  }

  const overtone::core::AudioBuffer mono =
      audio.channels == 1 ? audio : audio.ToMono();
  const overtone::core::AudioBuffer resampled =
      overtone::core::ResampleAudio(mono, config.target_sample_rate);
  if (resampled.empty()) {
    return {};
  }

  const overtone::core::Spectrogram spec = overtone::core::Stft(
      resampled, config.fft_size, config.hop_size, overtone::core::WindowType::kHann);
  const std::vector<SpectrogramPeak> peaks = ExtractPeaks(spec, config);
  return PairPeaksIntoHashes(peaks, config);
}

}  // namespace overtone::recognition
