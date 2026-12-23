#include "overtone/core/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace overtone::core {

AudioBuffer AudioBuffer::ToMono() const {
  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = 1;
  if (empty()) return out;

  const std::size_t frames = num_frames();
  if (channels == 1) {
    out.samples = samples;
    return out;
  }
  out.samples.resize(frames, 0.0f);
  const float inv_ch = 1.0f / static_cast<float>(channels);
  for (std::size_t i = 0; i < frames; ++i) {
    float sum = 0.0f;
    for (int c = 0; c < channels; ++c) {
      sum += at(i, c);
    }
    out.samples[i] = sum * inv_ch;
  }
  return out;
}

AudioBuffer AudioBuffer::Channel(int ch) const {
  if (ch < 0 || ch >= channels) {
    throw std::out_of_range("AudioBuffer::Channel out of range");
  }
  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = 1;
  const std::size_t frames = num_frames();
  out.samples.resize(frames);
  for (std::size_t i = 0; i < frames; ++i) {
    out.samples[i] = at(i, ch);
  }
  return out;
}

AudioBuffer AudioBuffer::Slice(double start_sec, double end_sec) const {
  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = channels;
  if (empty() || end_sec <= start_sec) return out;

  const std::size_t total = num_frames();
  const double s0 = std::max(0.0, start_sec) * static_cast<double>(sample_rate);
  const double s1 = std::max(0.0, end_sec) * static_cast<double>(sample_rate);
  const std::size_t f0 =
      std::min(total, static_cast<std::size_t>(std::llround(s0)));
  const std::size_t f1 =
      std::min(total, static_cast<std::size_t>(std::llround(s1)));
  if (f1 <= f0) return out;

  const std::size_t ch = static_cast<std::size_t>(channels);
  out.samples.assign(samples.begin() + static_cast<std::ptrdiff_t>(f0 * ch),
                     samples.begin() + static_cast<std::ptrdiff_t>(f1 * ch));
  return out;
}

float AudioBuffer::PeakAbs() const {
  float peak = 0.0f;
  for (float v : samples) {
    peak = std::max(peak, std::abs(v));
  }
  return peak;
}

float AudioBuffer::Rms() const {
  if (samples.empty()) return 0.0f;
  double sum_sq = 0.0;
  for (float v : samples) {
    const double dv = static_cast<double>(v);
    sum_sq += dv * dv;
  }
  return static_cast<float>(
      std::sqrt(sum_sq / static_cast<double>(samples.size())));
}

void AudioBuffer::Normalize(float target_peak) {
  const float peak = PeakAbs();
  if (peak <= 1e-9f || target_peak <= 0.0f) return;
  const float gain = target_peak / peak;
  for (float& v : samples) {
    v *= gain;
  }
}

std::string KeySignature::Name() const {
  const bool use_flats = fifths < 0;
  return PitchClassName(tonic_pitch_class, use_flats) +
         (is_minor ? " minor" : " major");
}

double HzToMidi(double hz) {
  if (hz <= 0.0) return 0.0;
  return 69.0 + 12.0 * std::log2(hz / 440.0);
}

double MidiToHz(double midi) {
  return 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
}

int MidiToPitchClass(int midi) {
  int pc = midi % 12;
  if (pc < 0) pc += 12;
  return pc;
}

int MidiToOctave(int midi) {
  int q = midi / 12;
  if (midi < 0 && midi % 12 != 0) --q;
  return q - 1;
}

std::string PitchClassName(int pitch_class, bool use_flats) {
  static constexpr std::array<const char*, 12> kSharps = {
      "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
  static constexpr std::array<const char*, 12> kFlats = {
      "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"};
  const int pc = MidiToPitchClass(pitch_class);
  return use_flats ? kFlats[static_cast<std::size_t>(pc)]
                   : kSharps[static_cast<std::size_t>(pc)];
}

std::string MidiToNoteName(int midi, bool use_flats) {
  return PitchClassName(midi, use_flats) + std::to_string(MidiToOctave(midi));
}

}  // namespace overtone::core
