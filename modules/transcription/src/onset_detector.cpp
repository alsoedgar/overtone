#include "overtone/transcription/onset_detector.h"

#include <algorithm>
#include <cstddef>
#include <vector>

#include "overtone/core/dsp.h"

namespace overtone::transcription {

std::vector<double> DetectOnsetsFromSpectrogram(
    const overtone::core::Spectrogram& spec, double duration_sec,
    const OnsetConfig& config, double time_offset_sec) {
  if (spec.num_frames < 2 || spec.num_bins <= 0 || spec.sample_rate <= 0) {
    return {};
  }

  const std::vector<float> raw_flux =
      overtone::core::ComputeSpectralFlux(spec, true, 10.0f);
  const int n = static_cast<int>(raw_flux.size());

  // 3-frame triangular smoothing suppresses narrow sidelobe modulation ripples
  // while preserving true attack peaks.
  std::vector<float> flux(static_cast<std::size_t>(n), 0.0f);
  for (int i = 0; i < n; ++i) {
    const float prev =
        (i > 0) ? raw_flux[static_cast<std::size_t>(i - 1)] : 0.0f;
    const float cur = raw_flux[static_cast<std::size_t>(i)];
    const float next =
        (i + 1 < n) ? raw_flux[static_cast<std::size_t>(i + 1)] : 0.0f;
    flux[static_cast<std::size_t>(i)] =
        0.25f * prev + 0.5f * cur + 0.25f * next;
  }

  const float max_flux = *std::max_element(flux.begin(), flux.end());
  if (max_flux <= 1e-3f) return {};

  // Use a robust upper-percentile scale so a single transient pop does not
  // crush quiet passages during normalization.
  std::vector<float> flux_sorted = flux;
  const std::size_t p98_idx = std::min(
      flux_sorted.size() - 1,
      static_cast<std::size_t>(static_cast<double>(flux_sorted.size()) * 0.98));
  std::nth_element(flux_sorted.begin(),
                   flux_sorted.begin() + static_cast<std::ptrdiff_t>(p98_idx),
                   flux_sorted.end());
  const float robust_scale = std::max(flux_sorted[p98_idx], 0.25f * max_flux);
  const float inv_scale = 1.0f / std::max(robust_scale, 1e-3f);
  for (float& v : flux) v = std::min(2.0f, v * inv_scale);

  // Per-frame spectral magnitude sum used to reject note-release corners.
  std::vector<float> frame_energy(static_cast<std::size_t>(n), 0.0f);
  for (int i = 0; i < n; ++i) {
    float sum = 0.0f;
    for (int b = 0; b < spec.num_bins; ++b) {
      sum += spec.Mag(i, b);
    }
    frame_energy[static_cast<std::size_t>(i)] = sum;
  }

  // Exact sliding-window median over a contiguous sorted buffer avoids
  // recomputing nth_element from scratch at every frame.
  const int half_win = std::max(0, config.median_window_frames / 2);
  std::vector<float> threshold(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> sorted_win;
  sorted_win.reserve(static_cast<std::size_t>(std::min(n, 2 * half_win + 1)));

  auto win_insert = [&sorted_win](float v) {
    const auto pos = std::lower_bound(sorted_win.begin(), sorted_win.end(), v);
    sorted_win.insert(pos, v);
  };
  auto win_erase = [&sorted_win](float v) {
    const auto pos = std::lower_bound(sorted_win.begin(), sorted_win.end(), v);
    if (pos != sorted_win.end() && *pos == v) {
      sorted_win.erase(pos);
    }
  };

  const int init_hi = std::min(n - 1, half_win);
  for (int j = 0; j <= init_hi; ++j) {
    win_insert(flux[static_cast<std::size_t>(j)]);
  }
  for (int i = 0; i < n; ++i) {
    if (i > 0) {
      const int drop_idx = i - half_win - 1;
      if (drop_idx >= 0) {
        win_erase(flux[static_cast<std::size_t>(drop_idx)]);
      }
      const int add_idx = i + half_win;
      if (add_idx < n) {
        win_insert(flux[static_cast<std::size_t>(add_idx)]);
      }
    }
    const std::size_t sz = sorted_win.size();
    const std::size_t mid = sz / 2;
    const float med = ((sz & 1u) != 0)
                          ? sorted_win[mid]
                          : (0.5f * (sorted_win[mid - 1] + sorted_win[mid]));
    threshold[static_cast<std::size_t>(i)] =
        config.threshold_scale * med + config.threshold_offset;
  }

  const double min_interval = std::max(0.0, config.min_interval_sec);

  std::vector<double> onsets;
  float last_flux = 0.0f;

  // Frame 0 always has zero flux; evaluate peaks from frame 1 onward.
  for (int i = 1; i < n; ++i) {
    const float cur = flux[static_cast<std::size_t>(i)];
    if (cur <= threshold[static_cast<std::size_t>(i)]) continue;
    const float prev = flux[static_cast<std::size_t>(i - 1)];
    const float next =
        (i + 1 < n) ? flux[static_cast<std::size_t>(i + 1)] : 0.0f;
    if (!(cur > prev && cur >= next)) continue;

    // Release ramps create broadband flux while total energy collapses.
    float energy_before = 0.0f;
    float energy_after = 0.0f;
    int count_before = 0;
    int count_after = 0;
    for (int j = std::max(0, i - 4); j < i; ++j) {
      energy_before += frame_energy[static_cast<std::size_t>(j)];
      ++count_before;
    }
    for (int j = i + 1; j < std::min(n, i + 6); ++j) {
      energy_after += frame_energy[static_cast<std::size_t>(j)];
      ++count_after;
    }
    if (count_before > 0 && count_after > 0) {
      const float mean_before =
          energy_before / static_cast<float>(count_before);
      const float mean_after = energy_after / static_cast<float>(count_after);
      if (mean_before > 1e-6f && mean_after < 0.7f * mean_before) continue;
    }

    const double t =
        std::clamp(spec.FrameToSec(i) + time_offset_sec, 0.0, duration_sec);
    if (onsets.empty() || t - onsets.back() >= min_interval) {
      onsets.push_back(t);
      last_flux = cur;
    } else if (cur > last_flux) {
      onsets.back() = t;
      last_flux = cur;
    }
  }
  return onsets;
}

std::vector<double> DetectOnsets(const overtone::core::AudioBuffer& audio,
                                 const OnsetConfig& config) {
  if (audio.empty() || audio.sample_rate <= 0 || config.fft_size <= 0 ||
      config.hop_size <= 0) {
    return {};
  }

  const overtone::core::Spectrogram spec =
      overtone::core::Stft(audio, config.fft_size, config.hop_size);
  // Offset by half the analysis window to align with the Hann window center.
  const double half_fft_sec =
      0.5 * static_cast<double>(config.fft_size) /
      static_cast<double>(audio.sample_rate);
  return DetectOnsetsFromSpectrogram(spec, audio.duration_sec(), config,
                                     half_fft_sec);
}

}  // namespace overtone::transcription
