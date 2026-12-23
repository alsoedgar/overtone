#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/core/synth.h"
#include "overtone/spectral/cqt.h"
#include "overtone/spectral/peak_refinement.h"
#include "overtone/test/check.h"

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;

overtone::core::AudioBuffer MakeSine(double freq_hz, int sample_rate,
                                double duration_sec, float amplitude = 0.8f) {
  overtone::core::AudioBuffer buf;
  buf.sample_rate = sample_rate;
  buf.channels = 1;
  const std::size_t n =
      static_cast<std::size_t>(std::llround(duration_sec * sample_rate));
  buf.samples.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
    buf.samples[i] =
        amplitude * static_cast<float>(std::sin(kTwoPi * freq_hz * t));
  }
  return buf;
}

overtone::core::AudioBuffer MakeHarmonicTone(double f0_hz,
                                        const std::vector<float>& amps,
                                        int sample_rate, double duration_sec) {
  overtone::core::AudioBuffer buf;
  buf.sample_rate = sample_rate;
  buf.channels = 1;
  const std::size_t n =
      static_cast<std::size_t>(std::llround(duration_sec * sample_rate));
  buf.samples.assign(n, 0.0f);
  for (std::size_t h = 0; h < amps.size(); ++h) {
    const double freq = f0_hz * static_cast<double>(h + 1);
    const float amp = amps[h];
    for (std::size_t i = 0; i < n; ++i) {
      const double t =
          static_cast<double>(i) / static_cast<double>(sample_rate);
      buf.samples[i] +=
          amp * static_cast<float>(std::sin(kTwoPi * freq * t));
    }
  }
  return buf;
}

int ArgMaxBin(const overtone::spectral::CqtSpectrogram& cqt, int frame) {
  int best = 0;
  float best_val = -1.0f;
  for (int b = 0; b < cqt.num_bins; ++b) {
    const float v = cqt.mag(frame, b);
    if (v > best_val) {
      best_val = v;
      best = b;
    }
  }
  return best;
}

double PeakCentsError(const overtone::spectral::CqtSpectrogram& cqt, int frame,
                      double target_hz) {
  const int peak_bin = ArgMaxBin(cqt, frame);
  double interp_bin = static_cast<double>(peak_bin);
  if (peak_bin > 0 && peak_bin < cqt.num_bins - 1) {
    interp_bin += overtone::spectral::ParabolicInterpolatePeak(
        cqt.mag(frame, peak_bin - 1), cqt.mag(frame, peak_bin),
        cqt.mag(frame, peak_bin + 1));
  }
  const double est_midi =
      static_cast<double>(cqt.min_midi) +
      interp_bin / static_cast<double>(cqt.bins_per_semitone);
  const double target_midi = overtone::core::HzToMidi(target_hz);
  return std::abs(est_midi - target_midi) * 100.0;
}

}  // namespace

OVT_TEST(CqtFrequencyAndMidiMapping12Tet) {
  overtone::spectral::CqtConfig cfg;
  cfg.sample_rate = 22050;
  cfg.min_midi = 21;
  cfg.num_semitones = 88;
  cfg.bins_per_semitone = 3;

  const auto audio = MakeSine(440.0, cfg.sample_rate, 0.25);
  const auto cqt = overtone::spectral::ComputeCqt(audio, cfg);

  OVT_EXPECT_EQ(cqt.num_bins, 88 * 3);
  OVT_EXPECT_EQ(static_cast<int>(cqt.frequencies_hz.size()), cqt.num_bins);

  const int bin_a4 = (69 - 21) * 3;
  const int bin_c4 = (60 - 21) * 3;
  OVT_EXPECT_NEAR(cqt.BinToMidi(bin_a4), 69.0, 1e-9);
  OVT_EXPECT_NEAR(cqt.BinToHz(bin_a4), 440.0, 1e-9);
  OVT_EXPECT_NEAR(cqt.frequencies_hz[static_cast<std::size_t>(bin_a4)], 440.0,
                  1e-3);

  OVT_EXPECT_NEAR(cqt.BinToMidi(bin_c4), 60.0, 1e-9);
  OVT_EXPECT_NEAR(cqt.BinToHz(bin_c4), 261.625565, 1e-4);
  OVT_EXPECT_NEAR(cqt.frequencies_hz[static_cast<std::size_t>(bin_c4)], 261.63,
                  0.01);
  OVT_EXPECT_NEAR(cqt.FrameToSec(10), 10.0 * 256.0 / 22050.0, 1e-9);
}

OVT_TEST(CqtPureSinePeakAccuracy) {
  overtone::spectral::CqtConfig cfg;
  cfg.sample_rate = 22050;
  cfg.hop_size = 256;
  cfg.min_midi = 21;
  cfg.num_semitones = 88;
  cfg.bins_per_semitone = 3;

  const overtone::spectral::CqtKernelBank bank(cfg);
  const std::vector<double> test_freqs = {82.41, 220.0, 277.18, 440.0, 1318.51};

  for (double freq_hz : test_freqs) {
    const auto audio = MakeSine(freq_hz, cfg.sample_rate, 1.0, 0.8f);
    const auto cqt = bank.Compute(audio);
    OVT_EXPECT_TRUE(cqt.num_frames > 10);

    const int mid_frame = cqt.num_frames / 2;
    const int peak_bin = ArgMaxBin(cqt, mid_frame);
    const double expected_bin =
        (overtone::core::HzToMidi(freq_hz) - cfg.min_midi) *
        cfg.bins_per_semitone;
    OVT_EXPECT_TRUE(std::abs(static_cast<double>(peak_bin) - expected_bin) <=
                    1.0);
    OVT_EXPECT_TRUE(PeakCentsError(cqt, mid_frame, freq_hz) < 10.0);
  }
}

OVT_TEST(HarmonicCqtCapturesHarmonicsConsistently) {
  overtone::spectral::CqtConfig cfg;
  cfg.sample_rate = 22050;
  cfg.hop_size = 256;
  cfg.min_midi = 21;
  cfg.num_semitones = 88;
  cfg.bins_per_semitone = 3;

  // Fundamental A4 (440 Hz) with strong 2nd (880 Hz) and 3rd (1320 Hz)
  // harmonics.
  const std::vector<float> amps = {0.8f, 0.6f, 0.4f};
  const auto audio = MakeHarmonicTone(440.0, amps, cfg.sample_rate, 1.0);
  const std::vector<float> harmonics = {1.0f, 2.0f, 3.0f};
  const auto hcqt =
      overtone::spectral::ComputeHarmonicCqt(audio, harmonics, cfg);

  OVT_EXPECT_EQ(static_cast<int>(hcqt.size()), 3);
  const int mid_frame = hcqt[0].num_frames / 2;
  const int bin_a4 = (69 - cfg.min_midi) * cfg.bins_per_semitone;

  for (std::size_t h = 0; h < harmonics.size(); ++h) {
    OVT_EXPECT_EQ(hcqt[h].num_frames, hcqt[0].num_frames);
    OVT_EXPECT_EQ(hcqt[h].num_bins, hcqt[0].num_bins);
    OVT_EXPECT_NEAR(hcqt[h].mag(mid_frame, bin_a4), amps[h], 0.08f);
  }

  // Verify the 3rd-harmonic channel suppresses a pure sine's fundamental bin
  // relative to the harmonic-rich tone.
  const auto pure = MakeSine(440.0, cfg.sample_rate, 1.0, 0.8f);
  const auto hcqt_pure =
      overtone::spectral::ComputeHarmonicCqt(pure, harmonics, cfg);
  OVT_EXPECT_TRUE(hcqt_pure[0].mag(mid_frame, bin_a4) > 0.7f);
  OVT_EXPECT_TRUE(hcqt_pure[1].mag(mid_frame, bin_a4) < 0.05f);
  OVT_EXPECT_TRUE(hcqt_pure[2].mag(mid_frame, bin_a4) < 0.05f);
}

OVT_TEST(CqtHandlesHighBinsNearNyquistAndResampling) {
  overtone::spectral::CqtConfig cfg;
  cfg.sample_rate = 22050;
  cfg.hop_size = 256;
  cfg.min_midi = 21;
  cfg.num_semitones = 88;
  cfg.bins_per_semitone = 3;

  // Test high-frequency harmonic projection where upper bins exceed the
  // decimator passband limit and Nyquist.
  const auto tone_e6 = MakeSine(1318.51, cfg.sample_rate, 0.5, 0.8f);
  const auto hcqt =
      overtone::spectral::ComputeHarmonicCqt(tone_e6, {1.0f, 3.0f}, cfg);
  const int mid_frame = hcqt[0].num_frames / 2;
  const int bin_e6 = (88 - cfg.min_midi) * cfg.bins_per_semitone;
  OVT_EXPECT_TRUE(hcqt[0].mag(mid_frame, bin_e6) > 0.7f);
  // Top bin in h=3 exceeds Nyquist and should remain zero.
  OVT_EXPECT_NEAR(hcqt[1].mag(mid_frame, hcqt[1].num_bins - 1), 0.0f, 1e-6f);

  // Verify bins evaluated via HighKernel (above the decimator passband limit,
  // below Nyquist). G7 (MIDI 103) at h=3 maps to 9407.9 Hz (> 0.40 * 22050).
  const double g7_h3_hz = 3.0 * overtone::core::MidiToHz(103.0);
  const auto high_tone = MakeSine(g7_h3_hz, cfg.sample_rate, 0.5, 0.8f);
  const auto hcqt_high =
      overtone::spectral::ComputeHarmonicCqt(high_tone, {3.0f}, cfg);
  const int bin_g7 = (103 - cfg.min_midi) * cfg.bins_per_semitone;
  OVT_EXPECT_NEAR(hcqt_high[0].mag(hcqt_high[0].num_frames / 2, bin_g7), 0.8f,
                  0.08f);

  // Input at 44100 Hz should be resampled automatically to config sample_rate.
  const auto audio_44k = MakeSine(440.0, 44100, 0.6, 0.8f);
  const auto cqt = overtone::spectral::ComputeCqt(audio_44k, cfg);
  const int bin_a4 = (69 - cfg.min_midi) * cfg.bins_per_semitone;
  OVT_EXPECT_EQ(ArgMaxBin(cqt, cqt.num_frames / 2), bin_a4);
}

OVT_TEST(PhaseVocoderRecoversOffBinTone) {
  constexpr int kSampleRate = 22050;
  constexpr int kFftSize = 2048;
  constexpr int kHopSize = 512;
  constexpr double kTargetHz = 443.7;

  const auto audio = MakeSine(kTargetHz, kSampleRate, 0.5, 0.9f);
  const auto spec = overtone::core::Stft(audio, kFftSize, kHopSize,
                                    overtone::core::WindowType::kHann);
  const auto inst_freq =
      overtone::spectral::EstimateInstantaneousFrequencies(spec);

  OVT_EXPECT_EQ(static_cast<int>(inst_freq.size()),
                spec.num_frames * spec.num_bins);
  const int frame = spec.num_frames / 2;
  const int peak_bin = static_cast<int>(
      std::llround(kTargetHz * kFftSize / static_cast<double>(kSampleRate)));
  const double est_hz =
      inst_freq[static_cast<std::size_t>(frame) *
                    static_cast<std::size_t>(spec.num_bins) +
                static_cast<std::size_t>(peak_bin)];
  OVT_EXPECT_NEAR(est_hz, kTargetHz, 0.5);
}

OVT_TEST(ExtractRefinedPeaksRecoversCMajorTriad) {
  constexpr int kSampleRate = 22050;
  constexpr int kFftSize = 2048;
  constexpr int kHopSize = 512;

  const std::vector<overtone::core::SynthNoteSpec> chord = {
      {0.0, 0.8, 60, 0.4f, 1},  // C4 = 261.63 Hz
      {0.0, 0.8, 64, 0.4f, 1},  // E4 = 329.63 Hz
      {0.0, 0.8, 67, 0.4f, 1},  // G4 = 392.00 Hz
  };
  const auto audio = overtone::core::SynthNotes(chord, kSampleRate, 0.8);
  const auto spec = overtone::core::Stft(audio, kFftSize, kHopSize,
                                    overtone::core::WindowType::kHann);
  const int mid_frame = spec.num_frames / 2;
  const auto peaks =
      overtone::spectral::ExtractRefinedPeaks(spec, mid_frame, -30.0f, 12);

  OVT_EXPECT_EQ(static_cast<int>(peaks.size()), 3);

  std::vector<double> est_freqs = {peaks[0].freq_hz, peaks[1].freq_hz,
                                   peaks[2].freq_hz};
  std::sort(est_freqs.begin(), est_freqs.end());

  OVT_EXPECT_NEAR(est_freqs[0], overtone::core::MidiToHz(60.0), 2.0);
  OVT_EXPECT_NEAR(est_freqs[1], overtone::core::MidiToHz(64.0), 2.0);
  OVT_EXPECT_NEAR(est_freqs[2], overtone::core::MidiToHz(67.0), 2.0);
}

OVT_TEST(EstimateTuningCentsOffsetDetectsReferencePitch) {
  constexpr int kSampleRate = 22050;
  constexpr int kFftSize = 2048;
  constexpr int kHopSize = 512;

  OVT_EXPECT_NEAR(overtone::spectral::ComputeCentsError(440.0, 440.0), 0.0,
                  1e-9);
  OVT_EXPECT_NEAR(overtone::spectral::ComputeCentsError(432.0, 440.0), -31.7667,
                  1e-3);
  OVT_EXPECT_NEAR(overtone::spectral::ComputeCentsError(446.0, 440.0), 23.4482,
                  1e-3);
  OVT_EXPECT_NEAR(overtone::spectral::ComputeCentsError(432.0, 432.0), 0.0,
                  1e-9);
  OVT_EXPECT_EQ(overtone::spectral::ComputeCentsError(0.0), 0.0);

  const auto spec_440 = overtone::core::Stft(
      MakeSine(440.0, kSampleRate, 0.6, 0.8f), kFftSize, kHopSize,
      overtone::core::WindowType::kHann);
  OVT_EXPECT_NEAR(overtone::spectral::EstimateTuningCentsOffset(spec_440), 0.0,
                  1.0);

  const auto spec_432 = overtone::core::Stft(
      MakeSine(432.0, kSampleRate, 0.6, 0.8f), kFftSize, kHopSize,
      overtone::core::WindowType::kHann);
  OVT_EXPECT_NEAR(overtone::spectral::EstimateTuningCentsOffset(spec_432),
                  -31.7667, 1.0);

  const auto spec_446 = overtone::core::Stft(
      MakeSine(446.0, kSampleRate, 0.6, 0.8f), kFftSize, kHopSize,
      overtone::core::WindowType::kHann);
  OVT_EXPECT_NEAR(overtone::spectral::EstimateTuningCentsOffset(spec_446),
                  23.4482, 1.0);

  overtone::core::Spectrogram empty_spec;
  OVT_EXPECT_EQ(overtone::spectral::EstimateTuningCentsOffset(empty_spec), 0.0);

  overtone::core::Spectrogram silent_spec;
  silent_spec.sample_rate = kSampleRate;
  silent_spec.fft_size = kFftSize;
  silent_spec.hop_size = kHopSize;
  silent_spec.num_frames = 4;
  silent_spec.num_bins = kFftSize / 2 + 1;
  silent_spec.data.assign(static_cast<std::size_t>(silent_spec.num_frames) *
                              static_cast<std::size_t>(silent_spec.num_bins),
                          {0.0f, 0.0f});
  OVT_EXPECT_EQ(overtone::spectral::EstimateTuningCentsOffset(silent_spec),
                0.0);
}

OVT_TEST(CqtSubOctaveSpanHandlesRefBinsSafely) {
  overtone::spectral::CqtConfig cfg;
  cfg.sample_rate = 22050;
  cfg.hop_size = 256;
  cfg.min_midi = 60;
  cfg.num_semitones = 7;
  cfg.bins_per_semitone = 3;

  const auto audio =
      MakeSine(overtone::core::MidiToHz(64.0), cfg.sample_rate, 0.5, 0.8f);
  const auto cqt = overtone::spectral::ComputeCqt(audio, cfg);
  OVT_EXPECT_EQ(cqt.num_bins, 21);
  OVT_EXPECT_TRUE(cqt.num_frames > 10);
  const int mid_frame = cqt.num_frames / 2;
  const int expected_bin = (64 - 60) * 3;
  OVT_EXPECT_EQ(ArgMaxBin(cqt, mid_frame), expected_bin);
  OVT_EXPECT_TRUE(
      PeakCentsError(cqt, mid_frame, overtone::core::MidiToHz(64.0)) < 10.0);
}

OVT_MAIN()
