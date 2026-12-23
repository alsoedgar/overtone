#include "overtone/recognition/fingerprint.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "overtone/core/dsp.h"

namespace overtone::recognition {
namespace {

constexpr float kMinAbsoluteMagnitude = 1e-7f;
constexpr float kLogCompressionScale = 100.0f;
constexpr int kMinBgTimeRadius = 6;
constexpr int kMinBgFreqRadius = 16;

struct PeakCandidate {
  SpectrogramPeak peak;
  float score = 0.0f;
};

struct TargetCandidate {
  const SpectrogramPeak* peak = nullptr;
  int dt = 0;
};

// Computes 2D box-averaged local background on [0, num_frames) x [1, num_bins)
// via a summed-area table in double precision.
std::vector<float> ComputeAdaptiveScores(const std::vector<float>& mags,
                                         int num_frames, int num_bins,
                                         float global_max, int time_radius,
                                         int freq_radius) {
  const std::size_t nf = static_cast<std::size_t>(num_frames);
  const std::size_t nb = static_cast<std::size_t>(num_bins);
  std::vector<float> log_mags(nf * nb, 0.0f);
  const double inv_max = static_cast<double>(kLogCompressionScale) /
                         static_cast<double>(global_max);

  for (int t = 0; t < num_frames; ++t) {
    const std::size_t row = static_cast<std::size_t>(t) * nb;
    for (int f = 1; f < num_bins; ++f) {
      const double scaled =
          static_cast<double>(mags[row + static_cast<std::size_t>(f)]) *
          inv_max;
      log_mags[row + static_cast<std::size_t>(f)] =
          static_cast<float>(std::log1p(scaled));
    }
  }

  const std::size_t stride = nb + 1u;
  std::vector<double> integral((nf + 1u) * stride, 0.0);
  for (int t = 0; t < num_frames; ++t) {
    double row_sum = 0.0;
    const std::size_t row = static_cast<std::size_t>(t) * nb;
    const std::size_t i_prev = static_cast<std::size_t>(t) * stride;
    const std::size_t i_curr = (static_cast<std::size_t>(t) + 1u) * stride;
    for (int f = 1; f < num_bins; ++f) {
      row_sum +=
          static_cast<double>(log_mags[row + static_cast<std::size_t>(f)]);
      integral[i_curr + static_cast<std::size_t>(f) + 1u] =
          integral[i_prev + static_cast<std::size_t>(f) + 1u] + row_sum;
    }
  }

  std::vector<float> scores(nf * nb, 0.0f);
  for (int t = 0; t < num_frames; ++t) {
    const int t0 = std::max(0, t - time_radius);
    const int t1 = std::min(num_frames - 1, t + time_radius);
    const std::size_t row = static_cast<std::size_t>(t) * nb;
    const std::size_t it0 = static_cast<std::size_t>(t0) * stride;
    const std::size_t it1 = (static_cast<std::size_t>(t1) + 1u) * stride;
    const double t_count = static_cast<double>(t1 - t0 + 1);

    for (int f = 1; f < num_bins; ++f) {
      const int f0 = std::max(1, f - freq_radius);
      const int f1 = std::min(num_bins - 1, f + freq_radius);
      const std::size_t sf0 = static_cast<std::size_t>(f0);
      const std::size_t sf1 = static_cast<std::size_t>(f1) + 1u;
      const double box_sum = integral[it1 + sf1] - integral[it0 + sf1] -
                             integral[it1 + sf0] + integral[it0 + sf0];
      const double area = t_count * static_cast<double>(f1 - f0 + 1);
      const float local_mean = static_cast<float>(box_sum / area);
      scores[row + static_cast<std::size_t>(f)] =
          log_mags[row + static_cast<std::size_t>(f)] - local_mean;
    }
  }
  return scores;
}

int LogBandIndex(int freq_bin, int num_bins, int num_bands) {
  if (num_bands <= 1 || num_bins <= 2) return 0;
  // Anchor the lower edge near bin 4 (or lower for small test grids) so
  // sub-bass bins do not consume an entire octave-like band.
  const double low_bin =
      std::max(1.0, std::min(4.0, static_cast<double>(num_bins) / 16.0));
  const double log_low = std::log(low_bin);
  const double log_span =
      std::log(static_cast<double>(num_bins)) - log_low;
  if (log_span <= 0.0) return 0;
  const double frac = (std::log(static_cast<double>(freq_bin)) - log_low) /
                      log_span;
  return std::clamp(static_cast<int>(frac * static_cast<double>(num_bands)), 0,
                    num_bands - 1);
}

}  // namespace

void ValidateFingerprintConfig(const FingerprintConfig& config) {
  if (config.target_sample_rate <= 0) {
    throw std::invalid_argument("target_sample_rate must be positive");
  }
  if (config.fft_size <= 0 || !overtone::core::IsPowerOfTwo(
                                  static_cast<std::size_t>(config.fft_size))) {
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
  if (config.min_time_delta < 0 ||
      config.max_time_delta < config.min_time_delta) {
    throw std::invalid_argument("invalid time delta range");
  }
  if (config.max_freq_delta < 0) {
    throw std::invalid_argument("max_freq_delta must be non-negative");
  }
  if (config.match_time_tolerance < 0) {
    throw std::invalid_argument("match_time_tolerance must be non-negative");
  }
}

std::vector<SpectrogramPeak> ExtractPeaks(
    const overtone::core::Spectrogram& spec, const FingerprintConfig& config) {
  ValidateFingerprintConfig(config);
  if (spec.num_frames <= 0 || spec.num_bins <= 1 || spec.data.empty()) {
    return {};
  }
  if (config.max_peaks_per_frame == 0) {
    return {};
  }

  const std::vector<float> mags =
      overtone::core::ComputeMagnitudeSpectrogram(spec);
  const int num_bins = spec.num_bins;
  const int num_frames = spec.num_frames;

  float global_max = 0.0f;
  for (int t = 0; t < num_frames; ++t) {
    const std::size_t row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_bins);
    for (int f = 1; f < num_bins; ++f) {
      global_max =
          std::max(global_max, mags[row + static_cast<std::size_t>(f)]);
    }
  }
  if (global_max <= kMinAbsoluteMagnitude) {
    return {};
  }

  const float floor_mag = std::max(
      kMinAbsoluteMagnitude,
      global_max * std::pow(10.0f, config.min_magnitude_db / 20.0f));

  const std::vector<float> adaptive_scores =
      config.use_adaptive_threshold
          ? ComputeAdaptiveScores(
                mags, num_frames, num_bins, global_max,
                std::max(kMinBgTimeRadius, config.peak_time_radius),
                std::max(kMinBgFreqRadius, config.peak_freq_radius))
          : std::vector<float>{};
  const std::vector<float>& scores =
      config.use_adaptive_threshold ? adaptive_scores : mags;

  std::vector<SpectrogramPeak> peaks;
  std::vector<PeakCandidate> frame_candidates;
  std::vector<PeakCandidate> selected;

  const auto by_score_desc = [](const PeakCandidate& a,
                                const PeakCandidate& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.peak.magnitude != b.peak.magnitude) {
      return a.peak.magnitude > b.peak.magnitude;
    }
    return a.peak.freq_bin < b.peak.freq_bin;
  };

  for (int t = 0; t < num_frames; ++t) {
    frame_candidates.clear();
    const int t_begin = std::max(0, t - config.peak_time_radius);
    const int t_end = std::min(num_frames - 1, t + config.peak_time_radius);
    const std::size_t row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_bins);

    // Skip DC (bin 0) to prevent static bias from dominating landmarks.
    for (int f = 1; f < num_bins; ++f) {
      const float mag = mags[row + static_cast<std::size_t>(f)];
      if (mag < floor_mag) continue;
      const float val = scores[row + static_cast<std::size_t>(f)];
      if (config.use_adaptive_threshold && val <= 0.0f) continue;

      const int f_begin = std::max(1, f - config.peak_freq_radius);
      const int f_end = std::min(num_bins - 1, f + config.peak_freq_radius);
      bool is_max = true;

      for (int nt = t_begin; nt <= t_end && is_max; ++nt) {
        const std::size_t nrow =
            static_cast<std::size_t>(nt) * static_cast<std::size_t>(num_bins);
        for (int nf = f_begin; nf <= f_end; ++nf) {
          if (nt == t && nf == f) continue;
          const float neighbor = scores[nrow + static_cast<std::size_t>(nf)];
          // Break exact plateaus deterministically in favor of the earlier
          // cell.
          if (neighbor > val ||
              (neighbor == val && (nt < t || (nt == t && nf < f)))) {
            is_max = false;
            break;
          }
        }
      }

      if (is_max) {
        frame_candidates.push_back(
            PeakCandidate{SpectrogramPeak{t, f, mag}, val});
      }
    }

    const std::size_t cap =
        static_cast<std::size_t>(config.max_peaks_per_frame);
    selected.clear();
    if (frame_candidates.size() <= cap) {
      selected = frame_candidates;
    } else if (config.use_log_band_peaks && cap > 1u) {
      const int num_bands = std::min(config.max_peaks_per_frame, num_bins - 1);
      std::vector<std::vector<PeakCandidate>> bands(
          static_cast<std::size_t>(num_bands));
      for (const PeakCandidate& cand : frame_candidates) {
        bands[static_cast<std::size_t>(
                  LogBandIndex(cand.peak.freq_bin, num_bins, num_bands))]
            .push_back(cand);
      }
      for (auto& band : bands) {
        std::sort(band.begin(), band.end(), by_score_desc);
      }
      for (std::size_t rank = 0; selected.size() < cap; ++rank) {
        bool added_any = false;
        for (const auto& band : bands) {
          if (rank < band.size()) {
            selected.push_back(band[rank]);
            added_any = true;
            if (selected.size() == cap) break;
          }
        }
        if (!added_any) break;
      }
    } else {
      std::partial_sort(
          frame_candidates.begin(),
          frame_candidates.begin() + static_cast<std::ptrdiff_t>(cap),
          frame_candidates.end(), by_score_desc);
      selected.assign(
          frame_candidates.begin(),
          frame_candidates.begin() + static_cast<std::ptrdiff_t>(cap));
    }

    std::sort(selected.begin(), selected.end(),
              [](const PeakCandidate& a, const PeakCandidate& b) {
                return a.peak.freq_bin < b.peak.freq_bin;
              });
    for (const PeakCandidate& cand : selected) {
      peaks.push_back(cand.peak);
    }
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
  if (max_dt < config.min_time_delta) {
    return {};
  }

  const int dt_span = max_dt - config.min_time_delta + 1;
  const int num_buckets = std::min(config.fan_value, dt_span);

  std::vector<HashEntry> hashes;
  hashes.reserve(sorted.size() * static_cast<std::size_t>(config.fan_value));
  std::vector<TargetCandidate> candidates;
  std::vector<TargetCandidate> chosen;
  std::vector<std::vector<TargetCandidate>> buckets(
      static_cast<std::size_t>(num_buckets));

  const auto by_mag_desc = [](const TargetCandidate& a,
                              const TargetCandidate& b) {
    if (a.peak->magnitude != b.peak->magnitude) {
      return a.peak->magnitude > b.peak->magnitude;
    }
    if (a.dt != b.dt) return a.dt < b.dt;
    return a.peak->freq_bin < b.peak->freq_bin;
  };

  for (std::size_t i = 0; i < sorted.size(); ++i) {
    const SpectrogramPeak& anchor = sorted[i];
    if (anchor.time_frame < 0 || anchor.freq_bin < 0 ||
        anchor.freq_bin > max_bin) {
      continue;
    }

    candidates.clear();
    for (std::size_t j = i + 1; j < sorted.size(); ++j) {
      const SpectrogramPeak& target = sorted[j];
      const int dt = target.time_frame - anchor.time_frame;
      if (dt < config.min_time_delta) continue;
      if (dt > max_dt) break;
      if (target.freq_bin < 0 || target.freq_bin > max_bin) continue;
      if (std::abs(target.freq_bin - anchor.freq_bin) > config.max_freq_delta) {
        continue;
      }
      candidates.push_back(TargetCandidate{&target, dt});
    }

    chosen.clear();
    if (candidates.size() <= static_cast<std::size_t>(config.fan_value)) {
      chosen = candidates;
    } else {
      // Spread selections across dt buckets so nearby transient bursts cannot
      // crowd out longer-range constellation pairs.
      for (auto& bucket : buckets) bucket.clear();
      for (const TargetCandidate& cand : candidates) {
        const int b =
            ((cand.dt - config.min_time_delta) * num_buckets) / dt_span;
        buckets[static_cast<std::size_t>(std::clamp(b, 0, num_buckets - 1))]
            .push_back(cand);
      }
      for (auto& bucket : buckets) {
        std::sort(bucket.begin(), bucket.end(), by_mag_desc);
      }
      for (std::size_t rank = 0;
           chosen.size() < static_cast<std::size_t>(config.fan_value); ++rank) {
        bool added_any = false;
        for (const auto& bucket : buckets) {
          if (rank < bucket.size()) {
            chosen.push_back(bucket[rank]);
            added_any = true;
            if (chosen.size() == static_cast<std::size_t>(config.fan_value)) {
              break;
            }
          }
        }
        if (!added_any) break;
      }
      std::sort(chosen.begin(), chosen.end(),
                [](const TargetCandidate& a, const TargetCandidate& b) {
                  if (a.dt != b.dt) return a.dt < b.dt;
                  return a.peak->freq_bin < b.peak->freq_bin;
                });
    }

    for (const TargetCandidate& target : chosen) {
      hashes.push_back(HashEntry{
          PackHash(anchor.freq_bin, target.peak->freq_bin, target.dt),
          static_cast<std::uint32_t>(anchor.time_frame),
      });
    }
  }

  return hashes;
}

std::vector<HashEntry> GenerateFingerprints(
    const overtone::core::AudioBuffer& audio, const FingerprintConfig& config) {
  ValidateFingerprintConfig(config);
  if (audio.empty() || audio.sample_rate <= 0) {
    return {};
  }

  overtone::core::AudioBuffer mono =
      audio.channels == 1 ? audio : audio.ToMono();
  if (!mono.samples.empty()) {
    double sum = 0.0;
    for (const float s : mono.samples) {
      sum += static_cast<double>(s);
    }
    const float mean =
        static_cast<float>(sum / static_cast<double>(mono.samples.size()));
    for (float& s : mono.samples) {
      s -= mean;
    }
  }
  const overtone::core::AudioBuffer resampled =
      overtone::core::ResampleAudio(mono, config.target_sample_rate);
  if (resampled.empty()) {
    return {};
  }

  const overtone::core::Spectrogram spec =
      overtone::core::Stft(resampled, config.fft_size, config.hop_size,
                           overtone::core::WindowType::kHann);
  const std::vector<SpectrogramPeak> peaks = ExtractPeaks(spec, config);
  return PairPeaksIntoHashes(peaks, config);
}

}  // namespace overtone::recognition
