#include "overtone/core/dsp.h"
#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/core/wav.h"
#include "overtone/test/check.h"

#include <cmath>
#include <filesystem>
#include <numbers>

using overtone::core::AudioBuffer;
using overtone::core::ComputeSpectralFlux;
using overtone::core::FftInPlace;
using overtone::core::HzToMidi;
using overtone::core::Istft;
using overtone::core::MidiToHz;
using overtone::core::MidiToNoteName;
using overtone::core::MidiToOctave;
using overtone::core::MidiToPitchClass;
using overtone::core::ReadWav;
using overtone::core::ResampleAudio;
using overtone::core::Stft;
using overtone::core::SynthNotes;
using overtone::core::WindowType;
using overtone::core::WriteWavFloat32;
using overtone::core::WriteWavPcm16;

OVT_TEST(pitch_math_conversions) {
  OVT_EXPECT_NEAR(MidiToHz(69.0), 440.0, 1e-6);
  OVT_EXPECT_NEAR(HzToMidi(440.0), 69.0, 1e-6);
  OVT_EXPECT_NEAR(MidiToHz(60.0), 261.625565, 1e-4);
  OVT_EXPECT_EQ(MidiToNoteName(60), std::string("C4"));
  OVT_EXPECT_EQ(MidiToNoteName(61, false), std::string("C#4"));
  OVT_EXPECT_EQ(MidiToNoteName(61, true), std::string("Db4"));
  OVT_EXPECT_EQ(MidiToPitchClass(-1), 11);
  OVT_EXPECT_EQ(MidiToOctave(21), 0);
}

OVT_TEST(fft_roundtrip_and_parseval) {
  constexpr std::size_t kSize = 512;
  std::vector<std::complex<float>> x(kSize);
  double energy_time = 0.0;
  for (std::size_t i = 0; i < kSize; ++i) {
    const float v =
        std::sin(2.0f * std::numbers::pi_v<float> * 17.0f *
                 static_cast<float>(i) / static_cast<float>(kSize)) +
        0.4f * std::cos(2.0f * std::numbers::pi_v<float> * 53.0f *
                        static_cast<float>(i) / static_cast<float>(kSize));
    x[i] = {v, 0.0f};
    energy_time += static_cast<double>(v * v);
  }
  auto spec = x;
  FftInPlace(spec, false);

  double energy_freq = 0.0;
  for (const auto& c : spec) {
    energy_freq += static_cast<double>(std::norm(c));
  }
  energy_freq /= static_cast<double>(kSize);
  OVT_EXPECT_NEAR(energy_time, energy_freq, 1e-3);

  FftInPlace(spec, true);
  for (std::size_t i = 0; i < kSize; ++i) {
    OVT_EXPECT_NEAR(spec[i].real(), x[i].real(), 1e-4);
    OVT_EXPECT_NEAR(spec[i].imag(), 0.0, 1e-4);
  }
}

OVT_TEST(stft_istft_cola_reconstruction) {
  constexpr int kSampleRate = 16000;
  const AudioBuffer buf =
      SynthNotes({{0.0, 1.0, 64, 0.6f, 4}, {0.25, 0.9, 69, 0.4f, 3}},
                 kSampleRate, 1.0);
  const auto spec = Stft(buf, 1024, 256, WindowType::kHann);
  const auto recon =
      Istft(spec, static_cast<int>(buf.num_frames()), WindowType::kHann);

  OVT_EXPECT_EQ(recon.num_frames(), buf.num_frames());
  double max_err = 0.0;
  // Exclude edge tapers where fewer overlapping windows sum.
  for (std::size_t i = 512; i + 512 < buf.num_frames(); ++i) {
    max_err = std::max(
        max_err, static_cast<double>(std::abs(recon.samples[i] - buf.samples[i])));
  }
  OVT_EXPECT_TRUE(max_err < 1e-4);
}

OVT_TEST(wav_pcm16_and_float32_roundtrip) {
  const auto tmp_pcm =
      (std::filesystem::temp_directory_path() / "ovt_test_pcm16.wav").string();
  const auto tmp_flt =
      (std::filesystem::temp_directory_path() / "ovt_test_flt32.wav").string();

  AudioBuffer src;
  src.sample_rate = 22050;
  src.channels = 2;
  src.samples.resize(2205 * 2);
  for (std::size_t i = 0; i < 2205; ++i) {
    const float t = static_cast<float>(i) / 22050.0f;
    src.at(i, 0) =
        0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * t);
    src.at(i, 1) =
        0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 660.0f * t);
  }

  WriteWavPcm16(tmp_pcm, src);
  const AudioBuffer read_pcm = ReadWav(tmp_pcm);
  OVT_EXPECT_EQ(read_pcm.sample_rate, src.sample_rate);
  OVT_EXPECT_EQ(read_pcm.channels, src.channels);
  OVT_EXPECT_EQ(read_pcm.num_frames(), src.num_frames());
  for (std::size_t i = 0; i < src.samples.size(); ++i) {
    OVT_EXPECT_NEAR(read_pcm.samples[i], src.samples[i], 1e-3);
  }

  WriteWavFloat32(tmp_flt, src);
  const AudioBuffer read_flt = ReadWav(tmp_flt);
  for (std::size_t i = 0; i < src.samples.size(); ++i) {
    OVT_EXPECT_NEAR(read_flt.samples[i], src.samples[i], 1e-6);
  }

  std::filesystem::remove(tmp_pcm);
  std::filesystem::remove(tmp_flt);
}

OVT_TEST(anti_aliased_downsample_suppresses_alias) {
  constexpr int kSrcSr = 44100;
  constexpr int kDstSr = 11025;
  const AudioBuffer hi = SynthNotes({{0.0, 0.5, 118, 0.8f, 1}}, kSrcSr, 0.5);
  const AudioBuffer ds = ResampleAudio(hi, kDstSr);
  OVT_EXPECT_EQ(ds.sample_rate, kDstSr);
  OVT_EXPECT_TRUE(ds.Rms() < 0.05f);

  const AudioBuffer lo = SynthNotes({{0.0, 0.5, 69, 0.8f, 1}}, kSrcSr, 0.5);
  const AudioBuffer ds_lo = ResampleAudio(lo, kDstSr);
  OVT_EXPECT_NEAR(ds_lo.Rms(), lo.Rms(), 0.05);
}

OVT_TEST(spectral_flux_detects_onset) {
  constexpr int kSampleRate = 22050;
  const AudioBuffer buf =
      SynthNotes({{0.3, 0.8, 60, 0.8f, 3}}, kSampleRate, 1.0);
  const auto spec = Stft(buf, 1024, 256);
  const auto flux = ComputeSpectralFlux(spec);
  int peak_frame = 0;
  for (int i = 1; i < spec.num_frames; ++i) {
    if (flux[static_cast<std::size_t>(i)] >
        flux[static_cast<std::size_t>(peak_frame)]) {
      peak_frame = i;
    }
  }
  OVT_EXPECT_NEAR(spec.FrameToSec(peak_frame), 0.3, 0.06);
}

OVT_MAIN()
