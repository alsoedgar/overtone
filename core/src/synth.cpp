#include "overtone/core/synth.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <string>
#include <vector>

namespace overtone::core {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;

}  // namespace

AudioBuffer SynthNotes(const std::vector<SynthNoteSpec>& notes, int sample_rate,
                       double total_duration_sec) {
  double max_end = total_duration_sec;
  for (const auto& n : notes) {
    max_end = std::max(max_end, n.end_sec);
  }
  const std::size_t total_frames = static_cast<std::size_t>(
      std::ceil(std::max(0.0, max_end) * static_cast<double>(sample_rate)));

  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = 1;
  out.samples.assign(total_frames, 0.0f);

  for (const auto& n : notes) {
    if (n.end_sec <= n.start_sec) continue;
    const std::size_t f0 = static_cast<std::size_t>(
        std::max(0.0, n.start_sec) * static_cast<double>(sample_rate));
    const std::size_t f1 = std::min(
        total_frames, static_cast<std::size_t>(std::ceil(
                          n.end_sec * static_cast<double>(sample_rate))));
    if (f1 <= f0) continue;

    const double f_hz = MidiToHz(static_cast<double>(n.midi_pitch));
    const double nyquist = 0.48 * static_cast<double>(sample_rate);
    const int max_h = std::max(1, n.num_harmonics);

    double wsum = 0.0;
    for (int h = 1; h <= max_h; ++h) {
      if (f_hz * h < nyquist) wsum += 1.0 / static_cast<double>(h);
    }
    if (wsum <= 0.0) continue;

    const std::size_t len = f1 - f0;
    const std::size_t attack = std::min<std::size_t>(
        len / 3 + 1,
        static_cast<std::size_t>(0.012 * static_cast<double>(sample_rate)));
    const std::size_t release = std::min<std::size_t>(
        len / 2 + 1,
        static_cast<std::size_t>(0.025 * static_cast<double>(sample_rate)));

    for (std::size_t i = 0; i < len; ++i) {
      const double t =
          static_cast<double>(i) / static_cast<double>(sample_rate);
      double env = 1.0;
      if (attack > 0 && i < attack) {
        env = static_cast<double>(i) / static_cast<double>(attack);
      } else if (release > 0 && len - 1 - i < release) {
        env = static_cast<double>(len - 1 - i) / static_cast<double>(release);
      }
      double v = 0.0;
      for (int h = 1; h <= max_h; ++h) {
        const double fh = f_hz * static_cast<double>(h);
        if (fh >= nyquist) break;
        v += (1.0 / static_cast<double>(h)) * std::sin(kTwoPi * fh * t);
      }
      out.samples[f0 + i] += static_cast<float>((v / wsum) * env * n.amplitude);
    }
  }
  return out;
}

void AddDrumHit(AudioBuffer& buffer, double time_sec, const std::string& kind,
                float gain) {
  if (buffer.empty() || time_sec < 0.0) return;
  const std::size_t total_frames = buffer.num_frames();
  const std::size_t start = static_cast<std::size_t>(
      std::llround(time_sec * static_cast<double>(buffer.sample_rate)));
  if (start >= total_frames) return;

  std::mt19937 rng(static_cast<std::uint32_t>(start * 2654435761u + 17u));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const double dur =
      (kind == "hihat") ? 0.045 : (kind == "snare" ? 0.095 : 0.12);
  const std::size_t len = std::min(
      total_frames - start,
      static_cast<std::size_t>(
          std::ceil(dur * static_cast<double>(buffer.sample_rate))));

  double phase = 0.0;
  float prev_noise = 0.0f;
  for (std::size_t i = 0; i < len; ++i) {
    const double t =
        static_cast<double>(i) / static_cast<double>(buffer.sample_rate);
    float s = 0.0f;
    if (kind == "kick") {
      const double freq = 50.0 + 130.0 * std::exp(-38.0 * t);
      phase += kTwoPi * freq / static_cast<double>(buffer.sample_rate);
      s = static_cast<float>(std::sin(phase) * std::exp(-28.0 * t));
    } else if (kind == "snare") {
      const float noise = dist(rng);
      const float body = static_cast<float>(std::sin(kTwoPi * 190.0 * t) *
                                            std::exp(-35.0 * t));
      s = (0.75f * noise * static_cast<float>(std::exp(-32.0 * t))) +
          0.35f * body;
    } else {
      const float noise = dist(rng);
      const float hp = noise - prev_noise;
      prev_noise = noise;
      s = 0.6f * hp * static_cast<float>(std::exp(-75.0 * t));
    }
    for (int ch = 0; ch < buffer.channels; ++ch) {
      buffer.at(start + i, ch) += gain * s;
    }
  }
}

AudioBuffer AddWhiteNoiseSnr(const AudioBuffer& clean, double snr_db,
                             std::uint32_t seed) {
  AudioBuffer out = clean;
  if (out.empty()) return out;
  const float sig_rms = out.Rms();
  if (sig_rms <= 1e-9f) return out;

  const float noise_rms =
      sig_rms * static_cast<float>(std::pow(10.0, -snr_db / 20.0));
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, noise_rms);
  for (float& v : out.samples) {
    v += dist(rng);
  }
  return out;
}

}  // namespace overtone::core
