#include "overtone/notation/beat_tracker.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"

namespace overtone::notation {
namespace {

std::vector<double> SmoothGaussian(const std::vector<float>& src,
                                   double sigma_frames) {
  const std::size_t n = src.size();
  std::vector<double> out(n, 0.0);
  if (n == 0) return out;
  if (sigma_frames <= 1e-3) {
    for (std::size_t i = 0; i < n; ++i) out[i] = src[i];
    return out;
  }

  const int radius =
      std::max(1, static_cast<int>(std::ceil(3.0 * sigma_frames)));
  std::vector<double> kernel(static_cast<std::size_t>(2 * radius + 1), 0.0);
  double ksum = 0.0;
  for (int k = -radius; k <= radius; ++k) {
    const double x = static_cast<double>(k) / sigma_frames;
    const double w = std::exp(-0.5 * x * x);
    kernel[static_cast<std::size_t>(k + radius)] = w;
    ksum += w;
  }
  for (double& w : kernel) w /= ksum;

  for (std::size_t i = 0; i < n; ++i) {
    double acc = 0.0;
    for (int k = -radius; k <= radius; ++k) {
      const std::ptrdiff_t idx =
          static_cast<std::ptrdiff_t>(i) + static_cast<std::ptrdiff_t>(k);
      if (idx < 0 || idx >= static_cast<std::ptrdiff_t>(n)) continue;
      acc += static_cast<double>(src[static_cast<std::size_t>(idx)]) *
             kernel[static_cast<std::size_t>(k + radius)];
    }
    out[i] = acc;
  }
  return out;
}

std::vector<float> ComputeLowBandFlux(const overtone::core::Spectrogram& spec,
                                      double max_hz) {
  if (spec.num_frames <= 0 || spec.num_bins <= 0) return {};
  int max_bin = 0;
  for (int b = 0; b < spec.num_bins; ++b) {
    if (spec.BinToHz(b) <= max_hz) {
      max_bin = b;
    } else {
      break;
    }
  }
  const int num_low_bins = max_bin + 1;
  std::vector<float> flux(static_cast<std::size_t>(spec.num_frames), 0.0f);
  std::vector<float> prev(static_cast<std::size_t>(num_low_bins), 0.0f);
  std::vector<float> curr(static_cast<std::size_t>(num_low_bins), 0.0f);

  for (int f = 0; f < spec.num_frames; ++f) {
    float sum = 0.0f;
    for (int b = 0; b < num_low_bins; ++b) {
      const float m = std::log1p(10.0f * spec.Mag(f, b));
      curr[static_cast<std::size_t>(b)] = m;
      if (f > 0) {
        const float d = m - prev[static_cast<std::size_t>(b)];
        if (d > 0.0f) sum += d;
      }
    }
    flux[static_cast<std::size_t>(f)] = sum;
    std::swap(prev, curr);
  }
  return flux;
}

double ComputeStdDev(const std::vector<double>& values, double* mean_out) {
  if (values.empty()) {
    if (mean_out) *mean_out = 0.0;
    return 0.0;
  }
  double sum = 0.0;
  for (double v : values) sum += v;
  const double mean = sum / static_cast<double>(values.size());
  double var = 0.0;
  for (double v : values) {
    const double d = v - mean;
    var += d * d;
  }
  if (mean_out) *mean_out = mean;
  return std::sqrt(var / static_cast<double>(values.size()));
}

double EstimateTempoPeriodFrames(const std::vector<double>& env_zero_mean,
                                 double frame_rate,
                                 const BeatTrackerConfig& config) {
  const int n = static_cast<int>(env_zero_mean.size());
  const double min_bpm = std::max(1.0, config.min_bpm);
  const double max_bpm = std::max(min_bpm + 1.0, config.max_bpm);
  const double prior_bpm = std::clamp(config.prior_bpm, min_bpm, max_bpm);
  const double sigma_oct = std::max(1e-3, config.prior_sigma_oct);

  int lag_min =
      std::max(1, static_cast<int>(std::ceil(frame_rate * 60.0 / max_bpm)));
  int lag_max = static_cast<int>(std::floor(frame_rate * 60.0 / min_bpm));
  lag_max = std::min(lag_max, n - 1);
  if (n / 2 >= lag_min) {
    lag_max = std::min(lag_max, n / 2);
  }
  if (lag_min >= lag_max) {
    return frame_rate * 60.0 / prior_bpm;
  }

  const int bar = std::clamp(config.beats_per_measure, 2, 8);
  const int max_acf_lag = std::min(n - 1, lag_max * bar);
  std::vector<double> acf_vals(static_cast<std::size_t>(max_acf_lag + 1), 0.0);
  for (int lag = lag_min; lag <= max_acf_lag; ++lag) {
    double acf = 0.0;
    const int count = n - lag;
    for (int t = 0; t < count; ++t) {
      acf += env_zero_mean[static_cast<std::size_t>(t)] *
             env_zero_mean[static_cast<std::size_t>(t + lag)];
    }
    // Biased autocorrelation tapers noisy long-lag estimates on short clips.
    acf_vals[static_cast<std::size_t>(lag)] = acf / static_cast<double>(n);
  }

  std::vector<double> tps(static_cast<std::size_t>(lag_max - lag_min + 1), 0.0);
  int best_idx = 0;
  double best_val = -std::numeric_limits<double>::infinity();

  for (int lag = lag_min; lag <= lag_max; ++lag) {
    double comb = acf_vals[static_cast<std::size_t>(lag)];
    // A syncopated rhythm can have a stronger offbeat than the beat itself.
    // Reward pulses that recur across a full bar as well as nearby beats.
    for (int multiple = 2; multiple <= bar && multiple * lag < n; ++multiple) {
      const double weight = multiple == bar ? 1.0 : (multiple == 2 ? 0.7 : 0.4);
      // Half a frame of rounding error grows with the multiple.
      const int center = multiple * lag;
      const int radius = multiple / 2;
      double peak = 0.0;
      for (int d = -radius; d <= radius && center + d <= max_acf_lag; ++d) {
        const auto index = static_cast<std::size_t>(center + d);
        peak = std::max(peak, acf_vals[index]);
      }
      comb += weight * peak;
    }
    const double bpm = 60.0 * frame_rate / static_cast<double>(lag);
    const double z = std::log2(bpm / prior_bpm) / sigma_oct;
    const double prior_w = std::exp(-0.5 * z * z);
    const double weighted = comb * prior_w;
    const int idx = lag - lag_min;
    tps[static_cast<std::size_t>(idx)] = weighted;
    if (weighted > best_val) {
      best_val = weighted;
      best_idx = idx;
    }
  }

  double tau_0 = static_cast<double>(lag_min + best_idx);
  if (best_idx > 0 && best_idx + 1 < static_cast<int>(tps.size())) {
    const double y0 = tps[static_cast<std::size_t>(best_idx - 1)];
    const double y1 = tps[static_cast<std::size_t>(best_idx)];
    const double y2 = tps[static_cast<std::size_t>(best_idx + 1)];
    const double denom = y0 - 2.0 * y1 + y2;
    if (denom < -1e-12) {
      const double delta = std::clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5);
      tau_0 += delta;
    }
  }
  return std::max(1.0, tau_0);
}

double ComputeStableBpm(const std::vector<double>& beats_sec,
                        double fallback_bpm) {
  if (beats_sec.size() < 2) return fallback_bpm;
  std::vector<double> ibis;
  ibis.reserve(beats_sec.size() - 1);
  for (std::size_t i = 1; i < beats_sec.size(); ++i) {
    const double dt = beats_sec[i] - beats_sec[i - 1];
    if (dt > 1e-4) ibis.push_back(dt);
  }
  if (ibis.empty()) return fallback_bpm;

  std::vector<double> sorted = ibis;
  std::sort(sorted.begin(), sorted.end());
  const std::size_t mid = sorted.size() / 2;
  const double median_ibi =
      (sorted.size() & 1u) != 0 ? sorted[mid]
                                : 0.5 * (sorted[mid - 1] + sorted[mid]);

  double sum = 0.0;
  int count = 0;
  for (double dt : ibis) {
    if (dt >= 0.75 * median_ibi && dt <= 1.33 * median_ibi) {
      sum += dt;
      ++count;
    }
  }
  const double avg_ibi =
      count > 0 ? (sum / static_cast<double>(count)) : median_ibi;
  return avg_ibi > 1e-4 ? (60.0 / avg_ibi) : fallback_bpm;
}

}  // namespace

overtone::core::BeatGrid TrackBeats(const overtone::core::AudioBuffer& audio,
                               const BeatTrackerConfig& config) {
  overtone::core::BeatGrid grid;
  grid.bpm = config.prior_bpm > 0.0 ? config.prior_bpm : 120.0;
  grid.time_signature = {std::max(1, config.beats_per_measure), 4};

  if (audio.empty() || audio.sample_rate <= 0 || config.fft_size <= 0 ||
      config.hop_size <= 0) {
    return grid;
  }

  const int fft_size =
      (audio.sample_rate >= 44100 && config.fft_size == 1024)
          ? 2048
          : config.fft_size;
  const overtone::core::Spectrogram spec =
      overtone::core::Stft(audio, fft_size, config.hop_size,
                      overtone::core::WindowType::kHann);
  if (spec.num_frames < 4) return grid;

  const double frame_rate = static_cast<double>(audio.sample_rate) /
                            static_cast<double>(config.hop_size);
  const std::vector<float> raw_flux =
      overtone::core::ComputeSpectralFlux(spec, true, 10.0f);
  const std::vector<double> smoothed =
      SmoothGaussian(raw_flux, std::max(0.5, 0.012 * frame_rate));

  double mean = 0.0;
  const double std_dev = ComputeStdDev(smoothed, &mean);
  if (std_dev <= 1e-8) return grid;

  const int num_frames = spec.num_frames;
  std::vector<double> onset_norm(static_cast<std::size_t>(num_frames), 0.0);
  std::vector<double> onset_centered(static_cast<std::size_t>(num_frames), 0.0);
  for (int t = 0; t < num_frames; ++t) {
    const double v = smoothed[static_cast<std::size_t>(t)];
    onset_norm[static_cast<std::size_t>(t)] = v / std_dev;
    onset_centered[static_cast<std::size_t>(t)] = (v - mean) / std_dev;
  }

  const double tau_0 =
      EstimateTempoPeriodFrames(onset_centered, frame_rate, config);
  const int tau_min =
      std::max(1, static_cast<int>(std::llround(0.5 * tau_0)));
  const int tau_max =
      std::max(tau_min, static_cast<int>(std::llround(2.0 * tau_0)));

  // Ellis (2007) DP recurrence penalizing log-tempo deviation from tau_0.
  // Initialize from -inf whenever predecessors exist so mid-song dips do not
  // artificially reset the chain back to a fresh start.
  std::vector<double> dp(static_cast<std::size_t>(num_frames), 0.0);
  std::vector<int> prev(static_cast<std::size_t>(num_frames), -1);
  for (int t = 0; t < num_frames; ++t) {
    const bool has_pred = (t >= tau_min);
    double best_prev =
        has_pred ? -std::numeric_limits<double>::infinity() : 0.0;
    int best_p = -1;
    for (int tau = tau_min; tau <= tau_max; ++tau) {
      const int p = t - tau;
      if (p < 0) break;
      const double log_dev = std::log(static_cast<double>(tau) / tau_0);
      const double cand =
          dp[static_cast<std::size_t>(p)] - config.alpha * log_dev * log_dev;
      if (cand > best_prev) {
        best_prev = cand;
        best_p = p;
      }
    }
    if (!std::isfinite(best_prev)) best_prev = 0.0;
    dp[static_cast<std::size_t>(t)] =
        onset_norm[static_cast<std::size_t>(t)] + best_prev;
    prev[static_cast<std::size_t>(t)] = best_p;
  }

  const int tail_len = std::min(
      num_frames, std::max(1, static_cast<int>(std::llround(2.0 * tau_0))));
  const int tail_start = num_frames - tail_len;
  int end_frame = tail_start;
  double best_end_score = dp[static_cast<std::size_t>(tail_start)];
  for (int t = tail_start + 1; t < num_frames; ++t) {
    if (dp[static_cast<std::size_t>(t)] > best_end_score) {
      best_end_score = dp[static_cast<std::size_t>(t)];
      end_frame = t;
    }
  }

  std::vector<int> beat_frames;
  for (int f = end_frame; f >= 0; f = prev[static_cast<std::size_t>(f)]) {
    beat_frames.push_back(f);
  }
  std::reverse(beat_frames.begin(), beat_frames.end());

  // Shift STFT frame timestamps to the Hann window center to align with
  // transients.
  const double center_offset_sec = 0.5 * static_cast<double>(fft_size) /
                                   static_cast<double>(audio.sample_rate);
  const double duration_sec = audio.duration_sec();
  grid.beats_sec.reserve(beat_frames.size());
  for (int f : beat_frames) {
    const double t_sec =
        std::clamp(spec.FrameToSec(f) + center_offset_sec, 0.0, duration_sec);
    grid.beats_sec.push_back(t_sec);
  }

  const double raw_bpm = 60.0 * frame_rate / tau_0;
  grid.bpm = ComputeStableBpm(grid.beats_sec, raw_bpm);

  // Select downbeat phase using combined full-band and low-band (<250 Hz)
  // accent.
  const std::vector<double> low_smooth = SmoothGaussian(
      ComputeLowBandFlux(spec, 250.0), std::max(0.5, 0.012 * frame_rate));
  const double low_std = ComputeStdDev(low_smooth, nullptr);
  const int beats_per_measure = grid.time_signature.numerator;
  if (!beat_frames.empty()) {
    int best_phase = 0;
    double best_energy = -std::numeric_limits<double>::infinity();
    for (int phase = 0; phase < beats_per_measure &&
                        phase < static_cast<int>(beat_frames.size());
         ++phase) {
      double acc = 0.0;
      int count = 0;
      for (std::size_t i = static_cast<std::size_t>(phase);
           i < beat_frames.size();
           i += static_cast<std::size_t>(beats_per_measure)) {
        const std::size_t f = static_cast<std::size_t>(beat_frames[i]);
        double energy = 0.6 * onset_norm[f];
        if (low_std > 1e-8) {
          energy += 0.4 * (low_smooth[f] / low_std);
        }
        acc += energy;
        ++count;
      }
      const double mean_energy =
          count > 0 ? acc / static_cast<double>(count) : 0.0;
      if (mean_energy > best_energy) {
        best_energy = mean_energy;
        best_phase = phase;
      }
    }

    for (std::size_t i = static_cast<std::size_t>(best_phase);
         i < grid.beats_sec.size();
         i += static_cast<std::size_t>(beats_per_measure)) {
      grid.downbeats_sec.push_back(grid.beats_sec[i]);
    }
  }

  return grid;
}

}  // namespace overtone::notation
