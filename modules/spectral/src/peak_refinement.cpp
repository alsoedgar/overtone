#include "overtone/spectral/peak_refinement.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace overtone::spectral {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr double kLogMagFloor = 1e-12;
constexpr float kMinCoherentPrevRatio = 0.05f;
constexpr float kMinBinNorm = 1e-24f;

double ComputeBinInstantaneousFreq(const overtone::core::Spectrogram& spec,
                                   int frame, int bin) {
  const double nominal_hz = spec.BinToHz(bin);
  if (frame <= 0 || bin <= 0 || bin >= spec.num_bins - 1 ||
      spec.hop_size <= 0 || spec.fft_size <= 0 || spec.sample_rate <= 0) {
    return nominal_hz;
  }

  const std::complex<float> prev = spec.at(frame - 1, bin);
  const std::complex<float> curr = spec.at(frame, bin);
  if (std::norm(prev) < kMinBinNorm || std::norm(curr) < kMinBinNorm) {
    return nominal_hz;
  }

  const double dphi =
      std::atan2(static_cast<double>(curr.imag()),
                 static_cast<double>(curr.real())) -
      std::atan2(static_cast<double>(prev.imag()),
                 static_cast<double>(prev.real()));
  const double expected_advance =
      kTwoPi * static_cast<double>(spec.hop_size) * static_cast<double>(bin) /
      static_cast<double>(spec.fft_size);
  const double wrapped_dev = std::remainder(dphi - expected_advance, kTwoPi);
  const double freq_hz =
      nominal_hz + wrapped_dev * static_cast<double>(spec.sample_rate) /
                       (kTwoPi * static_cast<double>(spec.hop_size));
  const double nyquist = 0.5 * static_cast<double>(spec.sample_rate);
  return std::clamp(freq_hz, 0.0, nyquist);
}

}  // namespace

double ParabolicInterpolatePeak(float left_mag, float center_mag,
                                float right_mag) {
  const double alpha =
      std::log(std::max(static_cast<double>(left_mag), kLogMagFloor));
  const double beta =
      std::log(std::max(static_cast<double>(center_mag), kLogMagFloor));
  const double gamma =
      std::log(std::max(static_cast<double>(right_mag), kLogMagFloor));

  const double denom = alpha - 2.0 * beta + gamma;
  if (denom >= -1e-12) return 0.0;

  const double delta = 0.5 * (alpha - gamma) / denom;
  return std::clamp(delta, -0.5, 0.5);
}

std::vector<double> EstimateInstantaneousFrequencies(
    const overtone::core::Spectrogram& spec) {
  if (spec.num_frames <= 0 || spec.num_bins <= 0 || spec.fft_size <= 0 ||
      spec.hop_size <= 0 || spec.sample_rate <= 0) {
    return {};
  }
  const std::size_t total = static_cast<std::size_t>(spec.num_frames) *
                            static_cast<std::size_t>(spec.num_bins);
  if (spec.data.size() < total) {
    throw std::invalid_argument(
        "Spectrogram data size is smaller than num_frames * num_bins");
  }

  std::vector<double> inst_freq(total, 0.0);
  for (int f = 0; f < spec.num_frames; ++f) {
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
    for (int k = 0; k < spec.num_bins; ++k) {
      inst_freq[row + static_cast<std::size_t>(k)] =
          ComputeBinInstantaneousFreq(spec, f, k);
    }
  }
  return inst_freq;
}

std::vector<RefinedPeak> ExtractRefinedPeaks(
    const overtone::core::Spectrogram& spec, int frame, float min_db_below_peak,
    std::size_t max_peaks) {
  if (frame < 0 || frame >= spec.num_frames || spec.num_bins < 3 ||
      max_peaks == 0 || spec.fft_size <= 0 || spec.sample_rate <= 0) {
    return {};
  }
  const std::size_t expected = static_cast<std::size_t>(spec.num_frames) *
                               static_cast<std::size_t>(spec.num_bins);
  if (spec.data.size() < expected) {
    throw std::invalid_argument(
        "Spectrogram data size is smaller than num_frames * num_bins");
  }

  std::vector<float> mags(static_cast<std::size_t>(spec.num_bins), 0.0f);
  float max_mag = 0.0f;
  for (int k = 0; k < spec.num_bins; ++k) {
    const float m = spec.Mag(frame, k);
    mags[static_cast<std::size_t>(k)] = m;
    max_mag = std::max(max_mag, m);
  }
  if (max_mag <= 1e-12f) return {};

  const float min_mag =
      max_mag * std::pow(10.0f, min_db_below_peak / 20.0f);
  const double bin_hz = static_cast<double>(spec.sample_rate) /
                        static_cast<double>(spec.fft_size);
  const double nyquist = 0.5 * static_cast<double>(spec.sample_rate);

  std::vector<RefinedPeak> peaks;
  for (int k = 1; k < spec.num_bins - 1; ++k) {
    const float left = mags[static_cast<std::size_t>(k - 1)];
    const float center = mags[static_cast<std::size_t>(k)];
    const float right = mags[static_cast<std::size_t>(k + 1)];
    if (center < min_mag || center < left || center <= right) continue;

    const double delta = ParabolicInterpolatePeak(left, center, right);
    const double para_hz =
        std::clamp((static_cast<double>(k) + delta) * bin_hz, 0.0, nyquist);

    // Prefer the phase-vocoder estimate when the preceding frame carries
    // coherent energy and agrees within half a bin width; fall back to
    // log-parabolic interpolation on transients or interfering partials.
    double refined_hz = para_hz;
    if (frame > 0 && spec.hop_size > 0) {
      const float prev_mag = spec.Mag(frame - 1, k);
      if (prev_mag >= kMinCoherentPrevRatio * center) {
        const double if_hz = ComputeBinInstantaneousFreq(spec, frame, k);
        if (std::abs(if_hz - para_hz) <= 0.5 * bin_hz) {
          refined_hz = if_hz;
        }
      }
    }

    peaks.push_back(RefinedPeak{
        refined_hz,
        overtone::core::HzToMidi(refined_hz),
        center,
        k,
    });
  }

  std::sort(peaks.begin(), peaks.end(),
            [](const RefinedPeak& a, const RefinedPeak& b) {
              if (a.magnitude != b.magnitude) return a.magnitude > b.magnitude;
              return a.bin_index < b.bin_index;
            });
  if (peaks.size() > max_peaks) {
    peaks.resize(max_peaks);
  }
  return peaks;
}

double ComputeCentsError(double freq_hz, double reference_a4_hz) {
  if (!std::isfinite(freq_hz) || !std::isfinite(reference_a4_hz) ||
      freq_hz <= 0.0 || reference_a4_hz <= 0.0) {
    return 0.0;
  }
  const double midi = 69.0 + 12.0 * std::log2(freq_hz / reference_a4_hz);
  return (midi - std::round(midi)) * 100.0;
}

double EstimateTuningCentsOffset(const overtone::core::Spectrogram& spec,
                                 double min_hz, double max_hz) {
  if (spec.num_frames <= 0 || spec.num_bins < 3 || spec.fft_size <= 0 ||
      spec.sample_rate <= 0 || !std::isfinite(min_hz) ||
      !std::isfinite(max_hz) || min_hz <= 0.0 || max_hz <= min_hz) {
    return 0.0;
  }
  const std::size_t expected = static_cast<std::size_t>(spec.num_frames) *
                               static_cast<std::size_t>(spec.num_bins);
  if (spec.data.size() < expected) {
    throw std::invalid_argument(
        "Spectrogram data size is smaller than num_frames * num_bins");
  }

  const double bin_hz = static_cast<double>(spec.sample_rate) /
                        static_cast<double>(spec.fft_size);
  const double nyquist = 0.5 * static_cast<double>(spec.sample_rate);
  const int lo_bin = std::max(1, static_cast<int>(std::floor(min_hz / bin_hz)));
  const int hi_bin =
      std::min(spec.num_bins - 2, static_cast<int>(std::ceil(max_hz / bin_hz)));
  if (lo_bin > hi_bin) return 0.0;

  float global_max = 0.0f;
  for (int f = 0; f < spec.num_frames; ++f) {
    for (int k = lo_bin; k <= hi_bin; ++k) {
      global_max = std::max(global_max, spec.Mag(f, k));
    }
  }
  if (global_max <= 1e-12f) return 0.0;

  constexpr float kMinFramePeakRatio = 0.05f;
  constexpr float kMinPeakRelToFrame = 0.03162278f;  // -30 dB
  const float min_frame_max = global_max * kMinFramePeakRatio;
  const bool require_coherence = (spec.num_frames >= 2 && spec.hop_size > 0);
  const int start_frame = require_coherence ? 1 : 0;

  std::vector<float> mags(static_cast<std::size_t>(spec.num_bins), 0.0f);
  std::vector<double> cents_samples;
  for (int f = start_frame; f < spec.num_frames; ++f) {
    float frame_max = 0.0f;
    for (int k = lo_bin - 1; k <= hi_bin + 1; ++k) {
      const float m = spec.Mag(f, k);
      mags[static_cast<std::size_t>(k)] = m;
      if (k >= lo_bin && k <= hi_bin) {
        frame_max = std::max(frame_max, m);
      }
    }
    if (frame_max < min_frame_max) continue;
    const float min_mag = frame_max * kMinPeakRelToFrame;

    for (int k = lo_bin; k <= hi_bin; ++k) {
      const float left = mags[static_cast<std::size_t>(k - 1)];
      const float center = mags[static_cast<std::size_t>(k)];
      const float right = mags[static_cast<std::size_t>(k + 1)];
      if (center < min_mag || center < left || center <= right) continue;

      const double delta = ParabolicInterpolatePeak(left, center, right);
      const double para_hz =
          std::clamp((static_cast<double>(k) + delta) * bin_hz, 0.0, nyquist);
      double refined_hz = para_hz;
      if (require_coherence) {
        const float prev_mag = spec.Mag(f - 1, k);
        if (prev_mag < kMinCoherentPrevRatio * center) continue;
        const double if_hz = ComputeBinInstantaneousFreq(spec, f, k);
        if (std::abs(if_hz - para_hz) > 0.5 * bin_hz) continue;
        refined_hz = if_hz;
      }
      if (refined_hz < min_hz || refined_hz > max_hz) continue;
      cents_samples.push_back(ComputeCentsError(refined_hz, 440.0));
    }
  }

  if (cents_samples.empty()) return 0.0;

  // Circular median over the 100-cent period: anchor at the circular mean
  // direction, unwrap deviations into [-50, 50], then take their median.
  constexpr double kCentsPeriod = 100.0;
  constexpr double kCentsToRad = kTwoPi / kCentsPeriod;
  constexpr double kRadToCents = kCentsPeriod / kTwoPi;
  double sum_cos = 0.0;
  double sum_sin = 0.0;
  for (double c : cents_samples) {
    const double angle = c * kCentsToRad;
    sum_cos += std::cos(angle);
    sum_sin += std::sin(angle);
  }
  if (sum_cos * sum_cos + sum_sin * sum_sin < 1e-12) return 0.0;

  const double ref_cents = std::atan2(sum_sin, sum_cos) * kRadToCents;
  for (double& c : cents_samples) {
    c = std::remainder(c - ref_cents, kCentsPeriod);
  }
  const std::size_t mid = cents_samples.size() / 2;
  std::nth_element(cents_samples.begin(),
                   cents_samples.begin() + static_cast<std::ptrdiff_t>(mid),
                   cents_samples.end());
  double med_shifted = cents_samples[mid];
  if ((cents_samples.size() & 1u) == 0) {
    const double low = *std::max_element(
        cents_samples.begin(),
        cents_samples.begin() + static_cast<std::ptrdiff_t>(mid));
    med_shifted = 0.5 * (low + med_shifted);
  }
  return std::remainder(ref_cents + med_shifted, kCentsPeriod);
}

}  // namespace overtone::spectral
