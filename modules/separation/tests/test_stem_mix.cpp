#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>

#include "overtone/core/onnx_ep.h"
#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/separation/onnx_demucs_separator.h"
#include "overtone/test/check.h"

namespace {

using overtone::core::AudioBuffer;
using overtone::core::IsOnnxCpuForced;
using overtone::core::IsOnnxGpuProviderName;
using overtone::core::SynthNotes;
using overtone::separation::OnnxDemucsSeparator;

const char* model_path = nullptr;

double Square(double x) { return x * x; }

void CheckProviderAssertions(const OnnxDemucsSeparator& sep) {
  const std::string active = sep.ActiveProvider();
  const std::string fallback = sep.FallbackProvider();
  std::cout << "ActiveProvider: " << active
            << ", FallbackProvider: " << fallback << "\n";
  OVT_EXPECT_TRUE(active == "CPU" || IsOnnxGpuProviderName(active));
  if (IsOnnxCpuForced()) {
    OVT_EXPECT_EQ(active, std::string("CPU"));
    OVT_EXPECT_EQ(fallback, std::string("none"));
  }
  if (fallback != "none") {
    OVT_EXPECT_TRUE(IsOnnxGpuProviderName(fallback));
    OVT_EXPECT_EQ(active, std::string("CPU"));
  }
}

// Do not treat reconstruction accuracy as isolation accuracy. The former
// checks sample alignment, while the latter requires known source tracks.
OVT_TEST(onnx_reconstruction_and_synthetic_isolation) {
  constexpr int kRate = 48000;
  constexpr double kDuration = 5.31;
  const auto bass = SynthNotes({{0, 1.2, 38, 0.31f, 4},
                                {1.2, 2.4, 40, 0.34f, 5},
                                {2.4, 3.6, 45, 0.31f, 3},
                                {3.6, 4.8, 43, 0.22f, 3}},
                               kRate, kDuration);
  const auto lead = SynthNotes({{0, 0.85, 68, 0.19f, 6},
                                {1.2, 2.4, 71, 0.2f, 6},
                                {2.4, 3.1, 67, 0.25f, 3},
                                {3.6, 4.8, 64, 0.2f, 3}},
                               kRate, kDuration);
  AudioBuffer drums;
  drums.sample_rate = kRate;
  drums.samples.resize(bass.num_frames());
  for (double t = 0.01; t < 5.2; t += 0.6) {
    overtone::core::AddDrumHit(drums, t, "kick", 0.4f);
    overtone::core::AddDrumHit(drums, t + 0.3, "snare", 0.29f);
    overtone::core::AddDrumHit(drums, t + 0.15, "hihat", 0.13f);
  }
  AudioBuffer mix;
  mix.sample_rate = kRate;
  mix.channels = 2;
  mix.samples.resize(bass.num_frames() * 2);
  for (std::size_t i = 0; i < mix.num_frames(); ++i) {
    mix.at(i, 0) = drums.at(i) + bass.at(i) + lead.at(i);
    mix.at(i, 1) = drums.at(i) + bass.at(i);
  }
  mix.at(0, 0) = mix.at(0, 1) = 0.55f;

  OnnxDemucsSeparator sep(model_path);
  const auto stems = sep.Separate(mix);
  CheckProviderAssertions(sep);
  const bool two_stem = stems.bass.empty() && stems.drums.empty() &&
                        stems.guitar.empty() && stems.piano.empty();
  const bool six = !stems.guitar.empty();
  OVT_EXPECT_EQ(six, !stems.piano.empty());
  for (const auto* track : {&stems.vocals, &stems.bass, &stems.drums,
                            &stems.other, &stems.guitar, &stems.piano}) {
    if (two_stem && track != &stems.vocals && track != &stems.other) continue;
    if (!six && (track == &stems.guitar || track == &stems.piano)) continue;
    OVT_EXPECT_EQ(track->sample_rate, kRate);
    OVT_EXPECT_EQ(track->channels, 2);
    OVT_EXPECT_EQ(track->samples.size(), mix.samples.size());
  }

  double mix_power = 0, error = 0, vocal_power = 0;
  double bass_power = 0, bass_error = 0, drum_power = 0, drum_error = 0;
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    double sum = stems.vocals.samples[i] + stems.other.samples[i];
    if (!two_stem) sum += stems.bass.samples[i] + stems.drums.samples[i];
    if (six) sum += stems.guitar.samples[i] + stems.piano.samples[i];
    mix_power += Square(mix.samples[i]);
    error += Square(mix.samples[i] - sum);
    vocal_power += Square(stems.vocals.samples[i]);
    if (!two_stem) {
      bass_power += Square(bass.at(i / 2));
      drum_power += Square(drums.at(i / 2));
      bass_error += Square(stems.bass.samples[i] - bass.at(i / 2));
      drum_error += Square(stems.drums.samples[i] - drums.at(i / 2));
    }
  }
  const double residual = std::sqrt(error / mix_power);
  std::cout << "Relative mix RMS error " << residual
            << "\nFalse vocal level relative to mix "
            << 10 * std::log10(vocal_power / mix_power) << " dB\n";
  OVT_EXPECT_TRUE(residual < 1e-6);
  OVT_EXPECT_TRUE(vocal_power < 0.01 * mix_power);
  if (two_stem) {
    std::cout << "2-stem vocal specialist mode\nOther RMS "
              << stems.other.Rms() << "\n";
    OVT_EXPECT_TRUE(stems.other.Rms() > 1e-3f);
  } else {
    const float bass_rms = stems.bass.Rms();
    const float drums_rms = stems.drums.Rms();
    std::cout << "Bass SDR " << 10 * std::log10(bass_power / bass_error)
              << " dB\nDrum SDR " << 10 * std::log10(drum_power / drum_error)
              << " dB\nBass RMS " << bass_rms << "\nDrums RMS " << drums_rms
              << "\n";
    OVT_EXPECT_TRUE(bass_error < bass_power);
    OVT_EXPECT_TRUE(drum_error < drum_power);
    OVT_EXPECT_TRUE(bass_rms > 1e-3f);
    OVT_EXPECT_TRUE(drums_rms > 1e-3f);
  }
}

OVT_TEST(onnx_silent_input_stays_finite_and_zero_free_crash) {
  constexpr int kRate = 44100;
  AudioBuffer silence;
  silence.sample_rate = kRate;
  silence.channels = 2;
  silence.samples.assign(static_cast<std::size_t>(kRate) * 2, 0.0f);

  OnnxDemucsSeparator sep(model_path);
  const auto stems = sep.Separate(silence);
  CheckProviderAssertions(sep);
  const bool two_stem = stems.bass.empty() && stems.drums.empty() &&
                        stems.guitar.empty() && stems.piano.empty();
  const bool six = !stems.guitar.empty();
  OVT_EXPECT_EQ(six, !stems.piano.empty());
  for (const auto* track : {&stems.vocals, &stems.bass, &stems.drums,
                            &stems.other, &stems.guitar, &stems.piano}) {
    if (two_stem && track != &stems.vocals && track != &stems.other) continue;
    if (!six && (track == &stems.guitar || track == &stems.piano)) continue;
    OVT_EXPECT_EQ(track->sample_rate, kRate);
    OVT_EXPECT_EQ(track->channels, 2);
    OVT_EXPECT_EQ(track->samples.size(), silence.samples.size());
    bool all_finite = true;
    for (float s : track->samples) {
      if (!std::isfinite(s)) {
        all_finite = false;
        break;
      }
    }
    OVT_EXPECT_TRUE(all_finite);
    OVT_EXPECT_TRUE(track->PeakAbs() < 1e-3f);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  model_path = argv[1];
  return overtone::test::RunAll();
}
