#include "overtone/notation/key_estimator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "overtone/core/dsp.h"

namespace overtone::notation {
namespace {

// Krumhansl-Kessler (1990) probe-tone profiles rooted at C.
constexpr std::array<double, 12> kMajorProfile = {
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
};
constexpr std::array<double, 12> kMinorProfile = {
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
};

// MusicXML circle-of-fifths values indexed by major tonic pitch class
// (C=0..B=11).
constexpr std::array<int, 12> kMajorFifths = {
    0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5,
};

double PearsonCorrelationRotated(const std::array<double, 12>& profile,
                                 const std::array<double, 12>& tmpl,
                                 int tonic) {
  double mean_x = 0.0;
  double mean_y = 0.0;
  for (int i = 0; i < 12; ++i) {
    mean_x += profile[static_cast<std::size_t>(i)];
    mean_y += tmpl[static_cast<std::size_t>((i - tonic + 12) % 12)];
  }
  mean_x /= 12.0;
  mean_y /= 12.0;

  double cov = 0.0;
  double var_x = 0.0;
  double var_y = 0.0;
  for (int i = 0; i < 12; ++i) {
    const double dx = profile[static_cast<std::size_t>(i)] - mean_x;
    const double dy =
        tmpl[static_cast<std::size_t>((i - tonic + 12) % 12)] - mean_y;
    cov += dx * dy;
    var_x += dx * dx;
    var_y += dy * dy;
  }
  const double denom = std::sqrt(var_x * var_y);
  return denom > 1e-12 ? (cov / denom) : 0.0;
}

overtone::core::KeySignature ScoreChromaProfile(
    const std::array<double, 12>& chroma) {
  overtone::core::KeySignature best;
  const double total = std::accumulate(chroma.begin(), chroma.end(), 0.0);
  if (total <= 1e-12) return best;

  double best_r = -std::numeric_limits<double>::infinity();
  for (int tonic = 0; tonic < 12; ++tonic) {
    const double r_maj =
        PearsonCorrelationRotated(chroma, kMajorProfile, tonic);
    if (r_maj > best_r) {
      best_r = r_maj;
      best.tonic_pitch_class = tonic;
      best.is_minor = false;
      best.fifths = kMajorFifths[static_cast<std::size_t>(tonic)];
      best.correlation = r_maj;
    }

    const double r_min =
        PearsonCorrelationRotated(chroma, kMinorProfile, tonic);
    if (r_min > best_r) {
      best_r = r_min;
      best.tonic_pitch_class = tonic;
      best.is_minor = true;
      // Relative major shares the same MusicXML key signature fifths.
      best.fifths = kMajorFifths[static_cast<std::size_t>((tonic + 3) % 12)];
      best.correlation = r_min;
    }
  }
  return best;
}

}  // namespace

overtone::core::KeySignature EstimateKey(
    const std::vector<overtone::core::NoteEvent>& notes) {
  std::array<double, 12> chroma{};
  for (const auto& note : notes) {
    const double weight =
        std::max(0.0, note.duration_sec()) *
        static_cast<double>(std::max(0.0f, note.velocity));
    if (weight <= 0.0) continue;
    const int pc = overtone::core::MidiToPitchClass(note.midi_pitch);
    chroma[static_cast<std::size_t>(pc)] += weight;
  }
  return ScoreChromaProfile(chroma);
}

std::array<double, 12> ComputeChromaProfile(
    const overtone::core::AudioBuffer& audio, double reference_a4_hz) {
  std::array<double, 12> chroma{};
  if (audio.empty() || audio.sample_rate <= 0 ||
      !std::isfinite(reference_a4_hz) || reference_a4_hz <= 0.0) {
    return chroma;
  }

  const int fft_size = (audio.sample_rate > 24000) ? 8192 : 4096;
  const int hop_size = fft_size / 2;
  constexpr double kMinHz = 60.0;
  constexpr double kMaxHz = 4200.0;
  constexpr int kMinMidi = 36;
  constexpr int kMaxMidi = 95;
  constexpr int kNumMidi = kMaxMidi - kMinMidi + 1;

  const overtone::core::Spectrogram spec = overtone::core::Stft(
      audio, fft_size, hop_size, overtone::core::WindowType::kHann);
  if (spec.num_frames <= 0 || spec.num_bins <= 1) return chroma;

  const double bin_hz = static_cast<double>(spec.sample_rate) /
                        static_cast<double>(spec.fft_size);
  const int b_min =
      std::max(1, static_cast<int>(std::floor(kMinHz / bin_hz)));
  const int b_max =
      std::min(spec.num_bins - 1, static_cast<int>(std::ceil(kMaxHz / bin_hz)));

  // Accumulate sequentially over row-major spectrogram frames before folding.
  std::vector<double> bin_mag_sum(static_cast<std::size_t>(spec.num_bins), 0.0);
  for (int f = 0; f < spec.num_frames; ++f) {
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
    for (int b = b_min; b <= b_max; ++b) {
      bin_mag_sum[static_cast<std::size_t>(b)] += static_cast<double>(
          std::abs(spec.data[row + static_cast<std::size_t>(b)]));
    }
  }

  // Only accumulate local spectral peaks with parabolic frequency refinement so
  // low-octave Hann main-lobe skirts do not bleed into neighboring semitones.
  std::array<double, kNumMidi> midi_energy{};
  for (int b = b_min; b <= b_max; ++b) {
    const double cur = bin_mag_sum[static_cast<std::size_t>(b)];
    const double prev =
        (b > 0) ? bin_mag_sum[static_cast<std::size_t>(b - 1)] : 0.0;
    const double next = (b + 1 < spec.num_bins)
                            ? bin_mag_sum[static_cast<std::size_t>(b + 1)]
                            : 0.0;
    if (cur <= 1e-12 || cur < prev || cur <= next) continue;

    double delta = 0.0;
    const double denom = prev - 2.0 * cur + next;
    if (std::abs(denom) > 1e-12) {
      delta = std::clamp(0.5 * (prev - next) / denom, -0.5, 0.5);
    }
    const double hz = (static_cast<double>(b) + delta) * bin_hz;
    if (hz < kMinHz || hz > kMaxHz) continue;
    const double midi_f = 69.0 + 12.0 * std::log2(hz / reference_a4_hz);
    const int midi = static_cast<int>(std::llround(midi_f));
    if (midi < kMinMidi || midi > kMaxMidi) continue;
    const double detune = midi_f - static_cast<double>(midi);
    const double tuning_w = std::exp(-0.5 * (detune / 0.25) * (detune / 0.25));
    midi_energy[static_cast<std::size_t>(midi - kMinMidi)] += cur * tuning_w;
  }

  for (int i = 0; i < kNumMidi; ++i) {
    const int pc = overtone::core::MidiToPitchClass(kMinMidi + i);
    chroma[static_cast<std::size_t>(pc)] +=
        midi_energy[static_cast<std::size_t>(i)];
  }

  double norm_sq = 0.0;
  for (double v : chroma) norm_sq += v * v;
  const double norm = std::sqrt(norm_sq);
  if (norm <= 1e-12) {
    chroma.fill(0.0);
    return chroma;
  }
  for (double& v : chroma) v /= norm;
  return chroma;
}

overtone::core::KeySignature EstimateKeyFromAudio(
    const overtone::core::AudioBuffer& audio, double reference_a4_hz) {
  return ScoreChromaProfile(ComputeChromaProfile(audio, reference_a4_hz));
}

}  // namespace overtone::notation
