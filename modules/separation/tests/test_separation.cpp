#include "overtone/core/dsp.h"
#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/separation/hpss_separator.h"
#include "overtone/separation/onnx_demucs_separator.h"
#include "overtone/test/check.h"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

using overtone::core::AddDrumHit;
using overtone::core::AudioBuffer;
using overtone::core::MidiToHz;
using overtone::core::StemSet;
using overtone::core::SynthNotes;
using overtone::separation::DemucsConfig;
using overtone::separation::HpssConfig;
using overtone::separation::HpssResult;
using overtone::separation::HpssSeparator;
using overtone::separation::OnnxDemucsSeparator;

namespace {

double Energy(const AudioBuffer& buf) {
  double sum = 0.0;
  for (float s : buf.samples) {
    const double d = static_cast<double>(s);
    sum += d * d;
  }
  return sum;
}

double EnergyDbRatio(const AudioBuffer& num, const AudioBuffer& den) {
  const double en = Energy(num);
  const double ed = std::max(1e-18, Energy(den));
  return 10.0 * std::log10(std::max(1e-18, en) / ed);
}

AudioBuffer SumStems(const StemSet& stems) {
  AudioBuffer sum = stems.vocals;
  for (std::size_t i = 0; i < sum.samples.size(); ++i) {
    sum.samples[i] +=
        stems.bass.samples[i] + stems.drums.samples[i] + stems.other.samples[i];
  }
  return sum;
}

double RelativeResidualRms(const AudioBuffer& mix, const AudioBuffer& recon) {
  double diff_sq = 0.0;
  double mix_sq = 0.0;
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    const double m = static_cast<double>(mix.samples[i]);
    const double d = m - static_cast<double>(recon.samples[i]);
    diff_sq += d * d;
    mix_sq += m * m;
  }
  return std::sqrt(diff_sq / std::max(1e-18, mix_sq));
}

AudioBuffer MakeStereoTone(double freq_hz, double duration_sec, int sample_rate,
                           float left_gain, float right_gain) {
  const std::size_t frames = static_cast<std::size_t>(
      std::llround(duration_sec * static_cast<double>(sample_rate)));
  AudioBuffer buf;
  buf.sample_rate = sample_rate;
  buf.channels = 2;
  buf.samples.resize(frames * 2, 0.0f);
  const double two_pi = 2.0 * std::numbers::pi_v<double>;
  const std::size_t fade = std::min<std::size_t>(frames / 10, 441);
  for (std::size_t i = 0; i < frames; ++i) {
    double env = 1.0;
    if (fade > 0 && i < fade) {
      env = static_cast<double>(i) / static_cast<double>(fade);
    } else if (fade > 0 && frames - 1 - i < fade) {
      env = static_cast<double>(frames - 1 - i) / static_cast<double>(fade);
    }
    const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
    const float sample = static_cast<float>(
        env * (0.6 * std::sin(two_pi * freq_hz * t) +
               0.25 * std::sin(two_pi * 2.0 * freq_hz * t)));
    buf.at(i, 0) = left_gain * sample;
    buf.at(i, 1) = right_gain * sample;
  }
  return buf;
}

}  // namespace

OVT_TEST(empty_short_and_silent_buffers) {
  const HpssSeparator sep;

  AudioBuffer empty;
  empty.sample_rate = 44100;
  empty.channels = 2;
  const HpssResult empty_hp = sep.SeparateHarmonicPercussive(empty);
  OVT_EXPECT_EQ(empty_hp.harmonic.num_frames(), std::size_t{0});
  OVT_EXPECT_EQ(empty_hp.percussive.num_frames(), std::size_t{0});
  OVT_EXPECT_EQ(empty_hp.harmonic.sample_rate, 44100);
  OVT_EXPECT_EQ(empty_hp.harmonic.channels, 2);

  const StemSet empty_stems = sep.Separate(empty);
  OVT_EXPECT_EQ(empty_stems.vocals.num_frames(), std::size_t{0});
  OVT_EXPECT_EQ(empty_stems.bass.num_frames(), std::size_t{0});
  OVT_EXPECT_EQ(empty_stems.drums.num_frames(), std::size_t{0});
  OVT_EXPECT_EQ(empty_stems.other.num_frames(), std::size_t{0});

  // Shorter than default fft_size (2048).
  const AudioBuffer short_buf =
      SynthNotes({{0.0, 0.015, 69, 0.6f, 2}}, 44100, 0.015);
  OVT_EXPECT_TRUE(short_buf.num_frames() < 2048);
  const HpssResult short_hp = sep.SeparateHarmonicPercussive(short_buf);
  OVT_EXPECT_EQ(short_hp.harmonic.num_frames(), short_buf.num_frames());
  OVT_EXPECT_EQ(short_hp.percussive.num_frames(), short_buf.num_frames());

  const StemSet short_stems = sep.Separate(short_buf);
  OVT_EXPECT_EQ(short_stems.vocals.num_frames(), short_buf.num_frames());
  OVT_EXPECT_EQ(short_stems.bass.num_frames(), short_buf.num_frames());
  OVT_EXPECT_EQ(short_stems.drums.num_frames(), short_buf.num_frames());
  OVT_EXPECT_EQ(short_stems.other.num_frames(), short_buf.num_frames());

  AudioBuffer silence;
  silence.sample_rate = 44100;
  silence.channels = 2;
  silence.samples.assign(4410 * 2, 0.0f);
  const StemSet silent_stems = sep.Separate(silence);
  OVT_EXPECT_NEAR(silent_stems.vocals.PeakAbs(), 0.0, 1e-9);
  OVT_EXPECT_NEAR(silent_stems.bass.PeakAbs(), 0.0, 1e-9);
  OVT_EXPECT_NEAR(silent_stems.drums.PeakAbs(), 0.0, 1e-9);
  OVT_EXPECT_NEAR(silent_stems.other.PeakAbs(), 0.0, 1e-9);
}

OVT_TEST(pure_harmonic_tone_routes_to_harmonic) {
  constexpr int kSampleRate = 44100;
  const AudioBuffer tone =
      SynthNotes({{0.05, 1.45, 69, 0.7f, 4}}, kSampleRate, 1.5);
  const HpssSeparator sep;
  const HpssResult hp = sep.SeparateHarmonicPercussive(tone);

  const double ratio_db = EnergyDbRatio(hp.harmonic, hp.percussive);
  OVT_EXPECT_TRUE(ratio_db > 8.0);
  const StemSet stems = sep.Separate(tone);
  OVT_EXPECT_TRUE(EnergyDbRatio(stems.vocals, stems.drums) > 8.0);
}

OVT_TEST(percussive_drums_route_to_percussive_and_drums_stem) {
  constexpr int kSampleRate = 44100;
  AudioBuffer drums;
  drums.sample_rate = kSampleRate;
  drums.channels = 1;
  drums.samples.assign(static_cast<std::size_t>(kSampleRate * 2), 0.0f);
  for (double t = 0.2; t < 1.9; t += 0.35) {
    AddDrumHit(drums, t, "snare", 0.85f);
    AddDrumHit(drums, t + 0.175, "hihat", 0.7f);
  }

  const HpssSeparator sep;
  const HpssResult hp = sep.SeparateHarmonicPercussive(drums);
  const double hp_db = EnergyDbRatio(hp.percussive, hp.harmonic);
  OVT_EXPECT_TRUE(hp_db > 6.0);

  const StemSet stems = sep.Separate(drums);
  const double drums_vs_vocals_db = EnergyDbRatio(stems.drums, stems.vocals);
  OVT_EXPECT_TRUE(drums_vs_vocals_db > 6.0);
}

OVT_TEST(mixed_signal_reconstruction_and_stem_routing) {
  constexpr int kSampleRate = 44100;
  constexpr double kDuration = 2.0;

  // Bass (E2 = 82.4 Hz) + mid melody (A4 = 440 Hz, C5 = 523 Hz) + drums.
  AudioBuffer mix = SynthNotes(
      {{0.05, 1.95, 40, 0.55f, 2},
       {0.10, 0.95, 69, 0.45f, 1},
       {1.00, 1.90, 72, 0.45f, 1}},
      kSampleRate, kDuration);
  AddDrumHit(mix, 0.35, "kick", 0.8f);
  AddDrumHit(mix, 0.75, "snare", 0.85f);
  AddDrumHit(mix, 1.15, "hihat", 0.7f);
  AddDrumHit(mix, 1.50, "snare", 0.85f);

  const HpssSeparator sep;
  const StemSet stems = sep.Separate(mix);

  OVT_EXPECT_EQ(stems.vocals.sample_rate, mix.sample_rate);
  OVT_EXPECT_EQ(stems.bass.sample_rate, mix.sample_rate);
  OVT_EXPECT_EQ(stems.drums.sample_rate, mix.sample_rate);
  OVT_EXPECT_EQ(stems.other.sample_rate, mix.sample_rate);
  OVT_EXPECT_EQ(stems.vocals.num_frames(), mix.num_frames());
  OVT_EXPECT_EQ(stems.bass.num_frames(), mix.num_frames());
  OVT_EXPECT_EQ(stems.drums.num_frames(), mix.num_frames());
  OVT_EXPECT_EQ(stems.other.num_frames(), mix.num_frames());

  const AudioBuffer recon = SumStems(stems);
  const double rel_err = RelativeResidualRms(mix, recon);
  OVT_EXPECT_TRUE(rel_err < 1e-3);

  // Measure energy around the bass fundamental (E2) via slice + DFT tone
  // power check or use the pure bass window vs. stems.
  const double bass_f0 = MidiToHz(40.0);
  auto tone_power = [&](const AudioBuffer& buf, double f_hz) {
    double re = 0.0;
    double im = 0.0;
    const double two_pi = 2.0 * std::numbers::pi_v<double>;
    for (std::size_t i = 0; i < buf.num_frames(); ++i) {
      const double angle = two_pi * f_hz * static_cast<double>(i) /
                           static_cast<double>(buf.sample_rate);
      const double s = static_cast<double>(buf.samples[i]);
      re += s * std::cos(angle);
      im -= s * std::sin(angle);
    }
    return re * re + im * im;
  };
  const double e_bass = tone_power(stems.bass, bass_f0);
  OVT_EXPECT_TRUE(e_bass > tone_power(stems.vocals, bass_f0));
  OVT_EXPECT_TRUE(e_bass > tone_power(stems.drums, bass_f0));
  OVT_EXPECT_TRUE(e_bass > tone_power(stems.other, bass_f0));

  // Verify the mid-band harmonic melody lands in vocals.
  const double mid_f0 = MidiToHz(69.0);
  const double e_vocal = tone_power(stems.vocals, mid_f0);
  OVT_EXPECT_TRUE(e_vocal > tone_power(stems.bass, mid_f0));
  OVT_EXPECT_TRUE(e_vocal > tone_power(stems.drums, mid_f0));
  OVT_EXPECT_TRUE(e_vocal > tone_power(stems.other, mid_f0));

  // Verify broadband snare transient spikes strongly in drums relative to a
  // drum-free segment and dominates high-frequency residual energy across stems.
  const AudioBuffer snare_d = stems.drums.Slice(0.75, 0.82);
  const AudioBuffer quiet_d = stems.drums.Slice(0.55, 0.62);
  const AudioBuffer snare_v = stems.vocals.Slice(0.75, 0.82);
  const AudioBuffer snare_b = stems.bass.Slice(0.75, 0.82);
  const AudioBuffer snare_o = stems.other.Slice(0.75, 0.82);
  OVT_EXPECT_TRUE(EnergyDbRatio(snare_d, quiet_d) > 8.0);
  OVT_EXPECT_TRUE(Energy(snare_d) > Energy(snare_o));
  // Above the 440 Hz melody and 82.4 Hz bass fundamentals, broadband snare
  // energy (2-8 kHz) resides predominantly in drums rather than other stems.
  auto high_band_energy = [](const AudioBuffer& buf) {
    double e = 0.0;
    const auto spec = overtone::core::Stft(buf, 512, 256);
    for (int f = 0; f < spec.num_frames; ++f) {
      for (int b = 0; b < spec.num_bins; ++b) {
        const double hz = spec.BinToHz(b);
        if (hz >= 2000.0 && hz <= 8000.0) {
          e += static_cast<double>(spec.Power(f, b));
        }
      }
    }
    return e;
  };
  const double snare_hf_d = high_band_energy(snare_d);
  OVT_EXPECT_TRUE(snare_hf_d > high_band_energy(snare_v));
  OVT_EXPECT_TRUE(snare_hf_d > high_band_energy(snare_b));
  OVT_EXPECT_TRUE(snare_hf_d > high_band_energy(snare_o));
}

OVT_TEST(stereo_center_vs_side_vocal_routing) {
  constexpr int kSampleRate = 44100;
  constexpr double kDuration = 1.5;

  // Center-panned 440 Hz harmonic melody (L == R).
  const AudioBuffer center =
      MakeStereoTone(440.0, kDuration, kSampleRate, 0.5f, 0.5f);
  // Out-of-phase 660 Hz harmonic pad (L == -R, pure side channel).
  const AudioBuffer side =
      MakeStereoTone(660.0, kDuration, kSampleRate, 0.5f, -0.5f);
  // Hard-panned 523.25 Hz harmonic guitar (L only).
  const AudioBuffer hard_left =
      MakeStereoTone(523.25, kDuration, kSampleRate, 0.6f, 0.0f);

  const HpssSeparator sep;
  const StemSet center_stems = sep.Separate(center);
  const StemSet side_stems = sep.Separate(side);
  const StemSet hard_stems = sep.Separate(hard_left);

  // Center harmonic melody strongly favors vocals over other.
  OVT_EXPECT_TRUE(EnergyDbRatio(center_stems.vocals, center_stems.other) > 10.0);
  // Pure side harmonic component strongly favors other over vocals.
  OVT_EXPECT_TRUE(EnergyDbRatio(side_stems.other, side_stems.vocals) > 10.0);
  // Hard-panned routes substantially more energy to other than center does.
  const double center_v_frac =
      Energy(center_stems.vocals) /
      (Energy(center_stems.vocals) + Energy(center_stems.other));
  const double hard_v_frac =
      Energy(hard_stems.vocals) /
      (Energy(hard_stems.vocals) + Energy(hard_stems.other));
  OVT_EXPECT_TRUE(center_v_frac > hard_v_frac + 0.35);

  // Stereo reconstruction residual stays small on combined stereo mix.
  AudioBuffer stereo_mix = center;
  for (std::size_t i = 0; i < stereo_mix.samples.size(); ++i) {
    stereo_mix.samples[i] += side.samples[i];
  }
  const StemSet mix_stems = sep.Separate(stereo_mix);
  OVT_EXPECT_EQ(mix_stems.vocals.channels, 2);
  OVT_EXPECT_EQ(mix_stems.other.channels, 2);
  OVT_EXPECT_TRUE(RelativeResidualRms(stereo_mix, SumStems(mix_stems)) < 1e-3);
}

OVT_TEST(onnx_demucs_availability_matches_build_flag) {
#ifdef OVT_USE_ONNXRUNTIME
  OVT_EXPECT_TRUE(OnnxDemucsSeparator::IsAvailable());
#else
  OVT_EXPECT_TRUE(!OnnxDemucsSeparator::IsAvailable());
  const OnnxDemucsSeparator sep("models/htdemucs.onnx", DemucsConfig{});
  AudioBuffer buf;
  buf.sample_rate = 44100;
  buf.channels = 2;
  buf.samples.assign(2048, 0.0f);
  bool threw = false;
  try {
    (void)sep.Separate(buf);
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    threw = msg.find("OVERTONE_USE_ONNXRUNTIME=ON") != std::string::npos;
  }
  OVT_EXPECT_TRUE(threw);
#endif
}

OVT_MAIN()
