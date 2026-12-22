#include "overtone/notation/key_estimator.h"

#include "overtone/core/dsp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace overtone::notation {
namespace {

// Krumhansl-Kessler (1990) probe-tone profiles rooted at C.
constexpr std::array<double, 12> kMajorProfile = {
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88};
constexpr std::array<double, 12> kMinorProfile = {
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17};

// MusicXML circle-of-fifths values indexed by major tonic pitch class (C=0..B=11).
constexpr std::array<int, 12> kMajorFifths = {
    0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5};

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
    const double r_maj = PearsonCorrelationRotated(chroma, kMajorProfile, tonic);
    if (r_maj > best_r) {
      best_r = r_maj;
      best.tonic_pitch_class = tonic;
      best.is_minor = false;
      best.fifths = kMajorFifths[static_cast<std::size_t>(tonic)];
      best.correlation = r_maj;
    }

    const double r_min = PearsonCorrelationRotated(chroma, kMinorProfile, tonic);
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

overtone::core::KeySignature EstimateKeyFromAudio(
    const overtone::core::AudioBuffer& audio) {
  if (audio.empty() || audio.sample_rate <= 0) return {};

  constexpr int kFftSize = 4096;
  constexpr int kHopSize = 2048;
  constexpr double kMinHz = 60.0;
  constexpr double kMaxHz = 4200.0;
  constexpr int kMinMidi = 36;
  constexpr int kMaxMidi = 95;
  constexpr int kNumMidi = kMaxMidi - kMinMidi + 1;

  const overtone::core::Spectrogram spec =
      overtone::core::Stft(audio, kFftSize, kHopSize, overtone::core::WindowType::kHann);
  std::array<double, 12> chroma{};

  // Average magnitude per MIDI semitone before octave folding so upper octaves
  // do not dominate due to denser linear FFT bin spacing.
  std::array<double, kNumMidi> midi_energy{};
  std::array<int, kNumMidi> midi_counts{};

  for (int b = 1; b < spec.num_bins; ++b) {
    const double hz = spec.BinToHz(b);
    if (hz < kMinHz || hz > kMaxHz) continue;
    const double midi_f = overtone::core::HzToMidi(hz);
    const int midi = static_cast<int>(std::llround(midi_f));
    if (midi < kMinMidi || midi > kMaxMidi) continue;
    const double detune = midi_f - static_cast<double>(midi);
    const double tuning_w = std::exp(-0.5 * (detune / 0.25) * (detune / 0.25));

    double mag_sum = 0.0;
    for (int f = 0; f < spec.num_frames; ++f) {
      mag_sum += static_cast<double>(spec.Mag(f, b));
    }
    const std::size_t idx = static_cast<std::size_t>(midi - kMinMidi);
    midi_energy[idx] += mag_sum * tuning_w;
    ++midi_counts[idx];
  }

  for (int i = 0; i < kNumMidi; ++i) {
    if (midi_counts[static_cast<std::size_t>(i)] == 0) continue;
    const double avg = midi_energy[static_cast<std::size_t>(i)] /
                       static_cast<double>(midi_counts[static_cast<std::size_t>(i)]);
    const int pc = overtone::core::MidiToPitchClass(kMinMidi + i);
    chroma[static_cast<std::size_t>(pc)] += avg;
  }

  return ScoreChromaProfile(chroma);
}

}  // namespace overtone::notation
