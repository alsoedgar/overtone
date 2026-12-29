#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/core/onnx_ep.h"
#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/separation/hpss_separator.h"
#include "overtone/separation/onnx_demucs_separator.h"
#include "overtone/test/check.h"

using overtone::core::AddDrumHit;
using overtone::core::AudioBuffer;
using overtone::core::ComputeMedian;
using overtone::core::MidiToHz;
using overtone::core::StemSet;
using overtone::core::SynthNotes;
using overtone::separation::ApplySoftBleedGate;
using overtone::separation::ApplyStemEnsembleOverride;
using overtone::separation::ApplyVocalSpecialistOverride;
using overtone::separation::DemucsConfig;
using overtone::separation::HpssConfig;
using overtone::separation::HpssDiagnostics;
using overtone::separation::HpssResult;
using overtone::separation::HpssSeparator;
using overtone::separation::OnnxDemucsSeparator;
using overtone::separation::ReflectPadIndex;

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

OVT_TEST(hpss_preserves_abrupt_starts_and_short_clip_boundaries) {
  const HpssSeparator sep;
  for (const int frames : {1, 36, 1024, 2048, 4097}) {
    AudioBuffer mix;
    mix.sample_rate = 44100;
    mix.channels = 2;
    mix.samples.assign(2 * frames, 0.0f);
    mix.samples.front() = 0.75f;
    mix.samples.back() = -0.5f;
    const auto stems = sep.Separate(mix);
    OVT_EXPECT_TRUE(RelativeResidualRms(mix, SumStems(stems)) < 1e-6);
    const auto hp = sep.SeparateHarmonicPercussive(mix);
    for (std::size_t i = 0; i < mix.samples.size(); ++i) {
      OVT_EXPECT_NEAR(hp.harmonic.samples[i] + hp.percussive.samples[i],
                      mix.samples[i], 1e-6);
    }
    // A zero at the edge of the analysis window can discard the attack
    // entirely or amplify individual masked estimates during synthesis.
    OVT_EXPECT_TRUE(stems.drums.PeakAbs() > 0.1f);
    OVT_EXPECT_TRUE(stems.drums.PeakAbs() < 1.0f);
    OVT_EXPECT_TRUE(stems.vocals.PeakAbs() < 1.0f);
  }
}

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
  // drum-free segment and dominates high-frequency residual energy across
  // stems.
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

OVT_TEST(hpss_centered_lower_voice_and_wide_bass) {
  const HpssSeparator sep;
  const auto voice = sep.Separate(MakeStereoTone(220, 1, 44100, 0.5f, 0.5f));
  OVT_EXPECT_TRUE(EnergyDbRatio(voice.vocals, voice.bass) > 6.0);
  const auto center = sep.Separate(MakeStereoTone(65, 1, 44100, 0.5f, 0.5f));
  const auto side = sep.Separate(MakeStereoTone(65, 1, 44100, 0.5f, -0.5f));
  OVT_EXPECT_TRUE(EnergyDbRatio(center.bass, side.bass) > 6.0);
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
  OVT_EXPECT_TRUE(EnergyDbRatio(center_stems.vocals, center_stems.other) >
                  10.0);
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

OVT_TEST(mono_mid_band_routes_fraction_to_other_and_preserves_unity) {
  constexpr int kSampleRate = 44100;
  const AudioBuffer mono =
      SynthNotes({{0.05, 1.45, 69, 0.7f, 3}}, kSampleRate, 1.5);

  const HpssSeparator sep;
  const StemSet stems = sep.Separate(mono);

  const double e_mix = Energy(mono);
  const double e_vocal = Energy(stems.vocals);
  const double e_other = Energy(stems.other);
  OVT_EXPECT_TRUE(e_other > 0.05 * e_mix);
  OVT_EXPECT_TRUE(e_vocal > e_other);
  OVT_EXPECT_TRUE(RelativeResidualRms(mono, SumStems(stems)) < 1e-3);

  HpssConfig all_other_cfg;
  all_other_cfg.mono_vocal_weight = 0.0f;
  const StemSet all_other = HpssSeparator(all_other_cfg).Separate(mono);
  OVT_EXPECT_TRUE(EnergyDbRatio(all_other.other, all_other.vocals) > 20.0);
  OVT_EXPECT_TRUE(RelativeResidualRms(mono, SumStems(all_other)) < 1e-3);

  HpssConfig all_vocal_cfg;
  all_vocal_cfg.mono_vocal_weight = 1.0f;
  const StemSet all_vocal = HpssSeparator(all_vocal_cfg).Separate(mono);
  OVT_EXPECT_TRUE(EnergyDbRatio(all_vocal.vocals, all_vocal.other) > 20.0);
  OVT_EXPECT_TRUE(RelativeResidualRms(mono, SumStems(all_vocal)) < 1e-3);
}

OVT_TEST(validate_config_rejects_invalid_mono_weight_and_crossovers) {
  auto expect_invalid = [](const HpssConfig& cfg) {
    bool threw = false;
    try {
      const HpssSeparator sep(cfg);
      (void)sep;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    OVT_EXPECT_TRUE(threw);
  };

  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float inf_val = std::numeric_limits<float>::infinity();

  {
    HpssConfig cfg;
    cfg.mono_vocal_weight = -0.01f;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.mono_vocal_weight = 1.01f;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.mono_vocal_weight = nan_val;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.mono_vocal_weight = inf_val;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.mono_vocal_weight = -inf_val;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.bass_low_hz = -10.0f;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.bass_high_hz = -1.0f;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.vocal_low_hz = nan_val;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.vocal_high_hz = inf_val;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.bass_low_hz = 400.0f;
    cfg.bass_high_hz = 300.0f;
    expect_invalid(cfg);
  }
  {
    HpssConfig cfg;
    cfg.vocal_low_hz = 2000.0f;
    cfg.vocal_high_hz = 1000.0f;
    expect_invalid(cfg);
  }

  // Inclusive valid boundary values must succeed.
  HpssConfig valid_cfg;
  valid_cfg.mono_vocal_weight = 0.0f;
  valid_cfg.bass_low_hz = 300.0f;
  valid_cfg.bass_high_hz = 300.0f;
  valid_cfg.vocal_low_hz = 1000.0f;
  valid_cfg.vocal_high_hz = 1000.0f;
  const HpssSeparator sep_zero(valid_cfg);
  OVT_EXPECT_NEAR(sep_zero.config().mono_vocal_weight, 0.0, 1e-6);

  valid_cfg.mono_vocal_weight = 1.0f;
  const HpssSeparator sep_one(valid_cfg);
  OVT_EXPECT_NEAR(sep_one.config().mono_vocal_weight, 1.0, 1e-6);
}

OVT_TEST(diagnostics_report_ratios_flatness_and_optional_masks) {
  constexpr int kSampleRate = 44100;
  const HpssSeparator sep;

  const AudioBuffer tone =
      SynthNotes({{0.05, 1.45, 69, 0.7f, 1}}, kSampleRate, 1.5);
  const StemSet direct_stems = sep.Separate(tone);
  const HpssDiagnostics tone_diag = sep.SeparateWithDiagnostics(tone, false);

  OVT_EXPECT_EQ(tone_diag.stems.vocals.samples.size(),
                direct_stems.vocals.samples.size());
  OVT_EXPECT_NEAR(
      RelativeResidualRms(direct_stems.vocals, tone_diag.stems.vocals), 0.0,
      1e-6);
  OVT_EXPECT_NEAR(RelativeResidualRms(direct_stems.bass, tone_diag.stems.bass),
                  0.0, 1e-6);
  OVT_EXPECT_NEAR(
      RelativeResidualRms(direct_stems.drums, tone_diag.stems.drums), 0.0,
      1e-6);
  OVT_EXPECT_NEAR(
      RelativeResidualRms(direct_stems.other, tone_diag.stems.other), 0.0,
      1e-6);

  OVT_EXPECT_TRUE(tone_diag.num_frames > 0);
  OVT_EXPECT_EQ(tone_diag.num_bins, sep.config().fft_size / 2 + 1);
  OVT_EXPECT_TRUE(tone_diag.harmonic_energy > tone_diag.percussive_energy);
  OVT_EXPECT_TRUE(tone_diag.harmonic_ratio > 0.7f);
  OVT_EXPECT_TRUE(tone_diag.percussive_ratio < 0.3f);
  OVT_EXPECT_NEAR(tone_diag.harmonic_ratio + tone_diag.percussive_ratio, 1.0,
                  1e-5);
  OVT_EXPECT_TRUE(tone_diag.mask_h.empty());
  OVT_EXPECT_TRUE(tone_diag.joint_mag.empty());

  const HpssDiagnostics tone_masks = sep.SeparateWithDiagnostics(tone, true);
  const std::size_t expected_cells =
      static_cast<std::size_t>(tone_masks.num_frames) *
      static_cast<std::size_t>(tone_masks.num_bins);
  OVT_EXPECT_EQ(tone_masks.mask_h.size(), expected_cells);
  OVT_EXPECT_EQ(tone_masks.joint_mag.size(), expected_cells);
  for (std::size_t i = 0; i < expected_cells; ++i) {
    OVT_EXPECT_TRUE(std::isfinite(tone_masks.mask_h[i]));
    OVT_EXPECT_TRUE(tone_masks.mask_h[i] >= 0.0f &&
                    tone_masks.mask_h[i] <= 1.0f);
    OVT_EXPECT_TRUE(std::isfinite(tone_masks.joint_mag[i]));
    OVT_EXPECT_TRUE(tone_masks.joint_mag[i] >= 0.0f);
  }

  AudioBuffer drums;
  drums.sample_rate = kSampleRate;
  drums.channels = 1;
  drums.samples.assign(static_cast<std::size_t>(kSampleRate * 2), 0.0f);
  for (double t = 0.2; t < 1.9; t += 0.35) {
    AddDrumHit(drums, t, "snare", 0.85f);
    AddDrumHit(drums, t + 0.175, "hihat", 0.7f);
  }
  const HpssDiagnostics drum_diag = sep.SeparateWithDiagnostics(drums, false);
  OVT_EXPECT_TRUE(drum_diag.percussive_energy > drum_diag.harmonic_energy);
  OVT_EXPECT_TRUE(drum_diag.percussive_ratio > drum_diag.harmonic_ratio);

  AudioBuffer noise;
  noise.sample_rate = kSampleRate;
  noise.channels = 1;
  noise.samples.resize(static_cast<std::size_t>(kSampleRate), 0.0f);
  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (float& s : noise.samples) s = dist(rng);
  const HpssDiagnostics noise_diag = sep.SeparateWithDiagnostics(noise, false);
  OVT_EXPECT_TRUE(tone_diag.spectral_flatness >= 0.0f &&
                  tone_diag.spectral_flatness <= 1.0f);
  OVT_EXPECT_TRUE(noise_diag.spectral_flatness >= 0.0f &&
                  noise_diag.spectral_flatness <= 1.0f);
  OVT_EXPECT_TRUE(noise_diag.spectral_flatness >
                  tone_diag.spectral_flatness + 0.3f);

  AudioBuffer empty;
  empty.sample_rate = kSampleRate;
  empty.channels = 1;
  const HpssDiagnostics empty_diag = sep.SeparateWithDiagnostics(empty, true);
  OVT_EXPECT_EQ(empty_diag.num_frames, 0);
  OVT_EXPECT_EQ(empty_diag.num_bins, 0);
  OVT_EXPECT_TRUE(empty_diag.mask_h.empty());
  OVT_EXPECT_TRUE(empty_diag.joint_mag.empty());
  OVT_EXPECT_NEAR(empty_diag.spectral_flatness, 0.0, 1e-6);
}

OVT_TEST(sliding_window_median_matches_reference_compute_median) {
  constexpr int kSampleRate = 16000;
  AudioBuffer mix =
      SynthNotes({{0.0, 0.12, 60, 0.5f, 2}}, kSampleRate, 0.12);
  AddDrumHit(mix, 0.04, "snare", 0.6f);

  struct Case {
    int h_kernel;
    int p_kernel;
    float wiener_power;
    std::size_t max_frames;
  };
  const std::vector<Case> cases = {
      {3, 5, 2.0f, mix.num_frames()},
      {5, 3, 2.0f, mix.num_frames()},
      {4, 6, 2.0f, mix.num_frames()},
      {19, 5, 2.0f, 384},  // num_frames < h_kernel boundary truncation.
      {1, 1, 2.0f, mix.num_frames()},
      {5, 5, 1.0f, mix.num_frames()},
  };

  std::vector<float> scratch;
  for (const Case& c : cases) {
    AudioBuffer sub;
    sub.sample_rate = mix.sample_rate;
    sub.channels = mix.channels;
    sub.samples.assign(mix.samples.begin(),
                       mix.samples.begin() + static_cast<std::ptrdiff_t>(
                                                 std::min(mix.samples.size(),
                                                          c.max_frames)));

    HpssConfig cfg;
    cfg.fft_size = 256;
    cfg.hop_size = 64;
    cfg.harmonic_kernel = c.h_kernel;
    cfg.percussive_kernel = c.p_kernel;
    cfg.wiener_power = c.wiener_power;

    const HpssDiagnostics diag =
        HpssSeparator(cfg).SeparateWithDiagnostics(sub, true);
    const int h_odd = (c.h_kernel % 2 == 0) ? (c.h_kernel + 1) : c.h_kernel;
    const int p_odd = (c.p_kernel % 2 == 0) ? (c.p_kernel + 1) : c.p_kernel;
    const int h_half = h_odd / 2;
    const int p_half = p_odd / 2;
    const double exp_d = static_cast<double>(c.wiener_power);
    const std::size_t bins_sz = static_cast<std::size_t>(diag.num_bins);

    float max_err = 0.0f;
    for (int f = 0; f < diag.num_frames; ++f) {
      const int f0 = std::max(0, f - h_half);
      const int f1 = std::min(diag.num_frames - 1, f + h_half);
      const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
      for (int b = 0; b < diag.num_bins; ++b) {
        scratch.clear();
        for (int fk = f0; fk <= f1; ++fk) {
          scratch.push_back(
              diag.joint_mag[static_cast<std::size_t>(fk) * bins_sz +
                             static_cast<std::size_t>(b)]);
        }
        const float h_med = ComputeMedian(scratch);

        const int b0 = std::max(0, b - p_half);
        const int b1 = std::min(diag.num_bins - 1, b + p_half);
        scratch.clear();
        for (int bk = b0; bk <= b1; ++bk) {
          scratch.push_back(diag.joint_mag[row + static_cast<std::size_t>(bk)]);
        }
        const float p_med = ComputeMedian(scratch);

        const double hp = std::pow(static_cast<double>(h_med), exp_d);
        const double pp = std::pow(static_cast<double>(p_med), exp_d);
        const double sum = hp + pp;
        const float ref_mask =
            (sum > 1e-30) ? static_cast<float>(hp / sum) : 0.5f;
        const float err =
            std::abs(diag.mask_h[row + static_cast<std::size_t>(b)] - ref_mask);
        if (err > max_err) max_err = err;
      }
    }
    OVT_EXPECT_TRUE(max_err < 1e-6f);
  }
}

OVT_TEST(reflect_pad_index_handles_edges_short_and_single_frame) {
  OVT_EXPECT_EQ(ReflectPadIndex(0, 0), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(-5, 0), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(0, 1), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(-7, 1), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(42, 1), std::size_t{0});

  OVT_EXPECT_EQ(ReflectPadIndex(-1, 2), std::size_t{1});
  OVT_EXPECT_EQ(ReflectPadIndex(0, 2), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(1, 2), std::size_t{1});
  OVT_EXPECT_EQ(ReflectPadIndex(2, 2), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(3, 2), std::size_t{1});

  // len = 4 -> mirrored period 0,1,2,3,2,1,0,...
  OVT_EXPECT_EQ(ReflectPadIndex(-4, 4), std::size_t{2});
  OVT_EXPECT_EQ(ReflectPadIndex(-3, 4), std::size_t{3});
  OVT_EXPECT_EQ(ReflectPadIndex(-2, 4), std::size_t{2});
  OVT_EXPECT_EQ(ReflectPadIndex(-1, 4), std::size_t{1});
  OVT_EXPECT_EQ(ReflectPadIndex(0, 4), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(3, 4), std::size_t{3});
  OVT_EXPECT_EQ(ReflectPadIndex(4, 4), std::size_t{2});
  OVT_EXPECT_EQ(ReflectPadIndex(5, 4), std::size_t{1});
  OVT_EXPECT_EQ(ReflectPadIndex(6, 4), std::size_t{0});
  OVT_EXPECT_EQ(ReflectPadIndex(10, 4), std::size_t{2});
}

OVT_TEST(vocal_specialist_override_enforces_consistency_and_zero_leakage) {
  auto make_buf = [](const std::vector<float>& vals) {
    AudioBuffer buf;
    buf.sample_rate = 44100;
    buf.channels = 2;
    buf.samples = vals;
    return buf;
  };

  // True decomposition: mix = vocal + bass + drums + guitar + piano.
  // Base separator leaked half the vocal into |other|.
  const AudioBuffer vocal_true = make_buf({0.4f, -0.4f, 0.2f, 0.6f});
  const AudioBuffer bass_true = make_buf({0.1f, 0.2f, -0.1f, 0.05f});
  const AudioBuffer drums_true = make_buf({-0.2f, 0.1f, 0.3f, -0.1f});
  const AudioBuffer guitar_true = make_buf({0.05f, -0.05f, 0.1f, 0.15f});
  const AudioBuffer piano_true = make_buf({0.15f, 0.05f, -0.2f, -0.05f});
  std::vector<float> mix_vals(4, 0.0f);
  std::vector<float> leaked_other(4, 0.0f);
  std::vector<float> base_vocal(4, 0.0f);
  for (std::size_t i = 0; i < 4; ++i) {
    mix_vals[i] = vocal_true.samples[i] + bass_true.samples[i] +
                  drums_true.samples[i] + guitar_true.samples[i] +
                  piano_true.samples[i];
    base_vocal[i] = 0.5f * vocal_true.samples[i];
    leaked_other[i] = 0.5f * vocal_true.samples[i];
  }
  const AudioBuffer mix = make_buf(mix_vals);

  // Mode 1: residual_to_other = true -> exact consistency and zero leakage.
  StemSet stems_res;
  stems_res.vocals = make_buf(base_vocal);
  stems_res.other = make_buf(leaked_other);
  stems_res.bass = bass_true;
  stems_res.drums = drums_true;
  stems_res.guitar = guitar_true;
  stems_res.piano = piano_true;
  ApplyVocalSpecialistOverride(mix, vocal_true, true, &stems_res);
  for (std::size_t i = 0; i < 4; ++i) {
    OVT_EXPECT_NEAR(stems_res.vocals.samples[i], vocal_true.samples[i], 1e-6);
    OVT_EXPECT_NEAR(stems_res.other.samples[i], 0.0, 1e-6);
    const float sum = stems_res.vocals.samples[i] + stems_res.bass.samples[i] +
                      stems_res.drums.samples[i] + stems_res.other.samples[i] +
                      stems_res.guitar.samples[i] + stems_res.piano.samples[i];
    OVT_EXPECT_NEAR(sum, mix.samples[i], 1e-6);
  }

  // Mode 2: residual_to_other = false -> proportional backing energy scaling.
  StemSet stems_scaled;
  stems_scaled.vocals = make_buf({0.0f, 0.0f, 0.0f, 0.0f});
  stems_scaled.drums = make_buf({0.4f, -0.4f, 0.4f, -0.4f});
  stems_scaled.bass = make_buf({0.2f, -0.2f, 0.2f, -0.2f});
  stems_scaled.other = make_buf({0.2f, -0.2f, 0.2f, -0.2f});
  const AudioBuffer half_acc_mix = make_buf({0.4f, -0.4f, 0.4f, -0.4f});
  const AudioBuffer zero_vocal = make_buf({0.0f, 0.0f, 0.0f, 0.0f});
  ApplyVocalSpecialistOverride(half_acc_mix, zero_vocal, false, &stems_scaled);
  for (std::size_t i = 0; i < 4; ++i) {
    OVT_EXPECT_NEAR(stems_scaled.drums.samples[i],
                    (i % 2 == 0) ? 0.2f : -0.2f, 1e-6);
    OVT_EXPECT_NEAR(stems_scaled.bass.samples[i],
                    (i % 2 == 0) ? 0.1f : -0.1f, 1e-6);
    OVT_EXPECT_NEAR(stems_scaled.other.samples[i],
                    (i % 2 == 0) ? 0.1f : -0.1f, 1e-6);
  }

  // Acapella override zeroes all backing stems when residual_to_other = false.
  ApplyVocalSpecialistOverride(half_acc_mix, half_acc_mix, false,
                               &stems_scaled);
  OVT_EXPECT_NEAR(stems_scaled.drums.PeakAbs(), 0.0, 1e-6);
  OVT_EXPECT_NEAR(stems_scaled.bass.PeakAbs(), 0.0, 1e-6);
  OVT_EXPECT_NEAR(stems_scaled.other.PeakAbs(), 0.0, 1e-6);

  // Format mismatch throws invalid_argument.
  bool threw = false;
  try {
    ApplyVocalSpecialistOverride(mix, make_buf({0.1f, 0.2f}), true, &stems_res);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  OVT_EXPECT_TRUE(threw);
}

OVT_TEST(hpss_parallel_parity_and_sibilance_option) {
  constexpr int kSampleRate = 44100;
  // ~174 frames x 513 bins (~89k cells) exercises parallel median filtering.
  AudioBuffer mix =
      SynthNotes({{0.05, 0.95, 69, 0.5f, 3}, {0.1, 0.9, 40, 0.4f, 2}},
                 kSampleRate, 1.0);
  AddDrumHit(mix, 0.3, "snare", 0.7f);
  AddDrumHit(mix, 0.6, "hihat", 0.6f);

  HpssConfig cfg;
  cfg.fft_size = 1024;
  cfg.hop_size = 256;
  cfg.harmonic_kernel = 9;
  cfg.percussive_kernel = 9;
  const HpssDiagnostics diag =
      HpssSeparator(cfg).SeparateWithDiagnostics(mix, true);
  OVT_EXPECT_TRUE(diag.num_frames * diag.num_bins >= 32768);
  OVT_EXPECT_TRUE(RelativeResidualRms(mix, SumStems(diag.stems)) < 1e-6);

  const int half = 4;
  const std::size_t bins_sz = static_cast<std::size_t>(diag.num_bins);
  std::vector<float> scratch;
  float max_err = 0.0f;
  for (int f = 0; f < diag.num_frames; f += 17) {
    const int f0 = std::max(0, f - half);
    const int f1 = std::min(diag.num_frames - 1, f + half);
    const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
    for (int b = 0; b < diag.num_bins; b += 29) {
      scratch.clear();
      for (int fk = f0; fk <= f1; ++fk) {
        scratch.push_back(
            diag.joint_mag[static_cast<std::size_t>(fk) * bins_sz +
                           static_cast<std::size_t>(b)]);
      }
      const float h_med = ComputeMedian(scratch);
      const int b0 = std::max(0, b - half);
      const int b1 = std::min(diag.num_bins - 1, b + half);
      scratch.clear();
      for (int bk = b0; bk <= b1; ++bk) {
        scratch.push_back(diag.joint_mag[row + static_cast<std::size_t>(bk)]);
      }
      const float p_med = ComputeMedian(scratch);
      const double hp = static_cast<double>(h_med) * h_med;
      const double pp = static_cast<double>(p_med) * p_med;
      const float ref_mask =
          (hp + pp > 1e-30) ? static_cast<float>(hp / (hp + pp)) : 0.5f;
      max_err = std::max(
          max_err,
          std::abs(diag.mask_h[row + static_cast<std::size_t>(b)] - ref_mask));
    }
  }
  OVT_EXPECT_TRUE(max_err < 1e-6f);

  // Centered 6 kHz tone routes into vocals when include_vocal_sibilance = true
  // and stays out of vocals when false (default).
  const AudioBuffer sib =
      MakeStereoTone(6000.0, 0.5, kSampleRate, 0.4f, 0.4f);
  HpssConfig sib_off;
  HpssConfig sib_on;
  sib_on.include_vocal_sibilance = true;
  OVT_EXPECT_TRUE(!sib_off.include_vocal_sibilance);
  const StemSet out_off = HpssSeparator(sib_off).Separate(sib);
  const StemSet out_on = HpssSeparator(sib_on).Separate(sib);
  OVT_EXPECT_TRUE(Energy(out_on.vocals) > Energy(out_off.vocals) * 4.0);
  OVT_EXPECT_TRUE(RelativeResidualRms(sib, SumStems(out_on)) < 1e-6);
}

OVT_TEST(demucs_config_defaults_and_shift_validation) {
  const DemucsConfig cfg;
  OVT_EXPECT_EQ(cfg.shifts, 0);
  OVT_EXPECT_TRUE(!cfg.stereo_swap_tta);
  OVT_EXPECT_TRUE(cfg.reflect_pad);
  OVT_EXPECT_TRUE(cfg.residual_to_other);
  OVT_EXPECT_TRUE(cfg.vocal_specialist_model_path.empty());
  OVT_EXPECT_TRUE(cfg.secondary_separator_model_path.empty());
  OVT_EXPECT_NEAR(cfg.secondary_bass_weight, 1.0, 1e-6);
  OVT_EXPECT_NEAR(cfg.secondary_drums_weight, 1.0, 1e-6);
  OVT_EXPECT_TRUE(!cfg.soft_bleed_gate);
  OVT_EXPECT_NEAR(cfg.bleed_gate_db, -50.0, 1e-6);

  DemucsConfig bad;
  bad.shifts = -1;
  bool threw = false;
  try {
    const OnnxDemucsSeparator sep("unused.onnx", bad);
    (void)sep;
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  OVT_EXPECT_TRUE(threw);
}

OVT_TEST(demucs_config_ensemble_and_gate_validation) {
  auto expect_invalid = [](const DemucsConfig& cfg) {
    bool threw = false;
    try {
      const OnnxDemucsSeparator sep("unused.onnx", cfg);
      (void)sep;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    OVT_EXPECT_TRUE(threw);
  };

  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float inf_val = std::numeric_limits<float>::infinity();

  for (float bad_w : {-0.1f, 1.1f, nan_val, inf_val, -inf_val}) {
    DemucsConfig c1;
    c1.secondary_bass_weight = bad_w;
    expect_invalid(c1);
    DemucsConfig c2;
    c2.secondary_drums_weight = bad_w;
    expect_invalid(c2);
  }
  for (float bad_db : {-121.0f, -9.5f, 0.0f, nan_val, inf_val, -inf_val}) {
    DemucsConfig c;
    c.bleed_gate_db = bad_db;
    expect_invalid(c);
  }

  DemucsConfig valid;
  valid.secondary_bass_weight = 0.0f;
  valid.secondary_drums_weight = 1.0f;
  valid.bleed_gate_db = -120.0f;
  const OnnxDemucsSeparator sep_lo("unused.onnx", valid);
  OVT_EXPECT_NEAR(sep_lo.config().bleed_gate_db, -120.0, 1e-6);

  valid.bleed_gate_db = -10.0f;
  const OnnxDemucsSeparator sep_hi("unused.onnx", valid);
  OVT_EXPECT_NEAR(sep_hi.config().bleed_gate_db, -10.0, 1e-6);
}

OVT_TEST(stem_ensemble_override_blends_and_preserves_6s_consistency) {
  auto make_buf = [](const std::vector<float>& vals, int sr = 44100,
                     int ch = 2) {
    AudioBuffer buf;
    buf.sample_rate = sr;
    buf.channels = ch;
    buf.samples = vals;
    return buf;
  };

  StemSet primary;
  primary.vocals = make_buf({0.3f, -0.3f, 0.1f, 0.2f});
  primary.bass = make_buf({0.2f, 0.2f, 0.0f, 0.0f});
  primary.drums = make_buf({0.4f, -0.4f, 0.2f, -0.2f});
  primary.guitar = make_buf({0.1f, 0.05f, -0.1f, 0.0f});
  primary.piano = make_buf({-0.05f, 0.1f, 0.05f, -0.1f});
  primary.other = make_buf({0.0f, 0.0f, 0.0f, 0.0f});

  StemSet secondary;
  secondary.bass = make_buf({0.6f, -0.2f, 0.4f, 0.2f});
  secondary.drums = make_buf({0.0f, 0.4f, 0.6f, 0.2f});

  const AudioBuffer mix = make_buf({0.95f, 0.05f, 0.55f, 0.35f});
  ApplyStemEnsembleOverride(mix, secondary, 0.25f, 0.75f, true, &primary);

  const std::vector<float> expected_bass = {0.3f, 0.1f, 0.1f, 0.05f};
  const std::vector<float> expected_drums = {0.1f, 0.2f, 0.5f, 0.1f};
  for (std::size_t i = 0; i < 4; ++i) {
    OVT_EXPECT_NEAR(primary.bass.samples[i], expected_bass[i], 1e-6);
    OVT_EXPECT_NEAR(primary.drums.samples[i], expected_drums[i], 1e-6);
    // Guitar, piano, and vocals remain preserved from primary.
    const float sum = primary.vocals.samples[i] + primary.bass.samples[i] +
                      primary.drums.samples[i] + primary.guitar.samples[i] +
                      primary.piano.samples[i] + primary.other.samples[i];
    OVT_EXPECT_NEAR(sum, mix.samples[i], 1e-6);
  }
  OVT_EXPECT_NEAR(primary.guitar.samples[0], 0.1, 1e-6);
  OVT_EXPECT_NEAR(primary.piano.samples[0], -0.05, 1e-6);

  // Format mismatch throws invalid_argument.
  StemSet bad_sr;
  bad_sr.bass = make_buf({0.1f, 0.2f, 0.3f, 0.4f}, 48000, 2);
  bool threw = false;
  try {
    ApplyStemEnsembleOverride(mix, bad_sr, 1.0f, 1.0f, true, &primary);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  OVT_EXPECT_TRUE(threw);

  // Frame count mismatch throws invalid_argument.
  StemSet bad_len;
  bad_len.drums = make_buf({0.1f, 0.2f}, 44100, 2);
  threw = false;
  try {
    ApplyStemEnsembleOverride(mix, bad_len, 1.0f, 1.0f, true, &primary);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  OVT_EXPECT_TRUE(threw);
}

OVT_TEST(soft_bleed_gate_leaves_active_untouched_and_suppresses_hiss) {
  constexpr int kSampleRate = 44100;
  constexpr double kDurationSec = 0.6;
  const std::size_t frames =
      static_cast<std::size_t>(kSampleRate * kDurationSec);
  const double two_pi = 2.0 * std::numbers::pi_v<double>;

  // Active signal at ~ -20 dBFS (peak 0.141 -> RMS ~0.10 = -20 dBFS).
  AudioBuffer active;
  active.sample_rate = kSampleRate;
  active.channels = 2;
  active.samples.resize(frames * 2, 0.0f);
  for (std::size_t i = 0; i < frames; ++i) {
    const float v = static_cast<float>(
        0.1414 * std::sin(two_pi * 440.0 * static_cast<double>(i) /
                          static_cast<double>(kSampleRate)));
    active.at(i, 0) = v;
    active.at(i, 1) = v;
  }

  // Quiet residual bleed at ~ -65 dBFS (RMS ~0.000562 -> peak ~0.000795).
  AudioBuffer bleed;
  bleed.sample_rate = kSampleRate;
  bleed.channels = 2;
  bleed.samples.resize(frames * 2, 0.0f);
  for (std::size_t i = 0; i < frames; ++i) {
    const float v = static_cast<float>(
        0.000795 * std::sin(two_pi * 1000.0 * static_cast<double>(i) /
                            static_cast<double>(kSampleRate)));
    bleed.at(i, 0) = v;
    bleed.at(i, 1) = v;
  }

  AudioBuffer mix;
  mix.sample_rate = kSampleRate;
  mix.channels = 2;
  mix.samples.resize(frames * 2, 0.0f);
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    mix.samples[i] = active.samples[i] + bleed.samples[i];
  }

  StemSet stems;
  stems.vocals = active;
  stems.bass = bleed;
  stems.drums =
      AudioBuffer{kSampleRate, 2, std::vector<float>(frames * 2, 0.0f)};
  stems.other =
      AudioBuffer{kSampleRate, 2, std::vector<float>(frames * 2, 0.0f)};

  const double bleed_rms_before = stems.bass.Rms();
  ApplySoftBleedGate(mix, -50.0f, true, &stems);

  // Active signal >= gate_db must remain bit-identical.
  bool bit_identical = true;
  for (std::size_t i = 0; i < active.samples.size(); ++i) {
    if (stems.vocals.samples[i] != active.samples[i]) {
      bit_identical = false;
      break;
    }
  }
  OVT_EXPECT_TRUE(bit_identical);

  // -65 dBFS bleed must be substantially attenuated with zero NaNs.
  const double bleed_rms_after = stems.bass.Rms();
  OVT_EXPECT_TRUE(std::isfinite(bleed_rms_after));
  OVT_EXPECT_TRUE(bleed_rms_after < bleed_rms_before * 0.25);

  // Mixture consistency must remain exact.
  double max_err = 0.0;
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    const double sum = static_cast<double>(stems.vocals.samples[i]) +
                       static_cast<double>(stems.bass.samples[i]) +
                       static_cast<double>(stems.drums.samples[i]) +
                       static_cast<double>(stems.other.samples[i]);
    OVT_EXPECT_TRUE(std::isfinite(sum));
    max_err = std::max(max_err, std::abs(sum - mix.samples[i]));
  }
  OVT_EXPECT_TRUE(max_err < 1e-6);

  // Transition test: 0.2 s active (-20 dBFS) -> 0.2 s bleed (-65 dBFS)
  // -> 0.2 s active (-20 dBFS) must have smooth zero-click envelope.
  AudioBuffer pulsed;
  pulsed.sample_rate = kSampleRate;
  pulsed.channels = 2;
  pulsed.samples.resize(frames * 2, 0.0f);
  const std::size_t seg = frames / 3u;
  for (std::size_t i = 0; i < frames; ++i) {
    const float amp = (i >= seg && i < 2u * seg) ? 0.000795f : 0.1414f;
    const float v = static_cast<float>(
        amp * std::sin(two_pi * 440.0 * static_cast<double>(i) /
                       static_cast<double>(kSampleRate)));
    pulsed.at(i, 0) = v;
    pulsed.at(i, 1) = v;
  }
  StemSet pulsed_stems;
  pulsed_stems.vocals = pulsed;
  pulsed_stems.other =
      AudioBuffer{kSampleRate, 2, std::vector<float>(frames * 2, 0.0f)};
  ApplySoftBleedGate(pulsed, -50.0f, true, &pulsed_stems);
  for (float s : pulsed_stems.vocals.samples) {
    OVT_EXPECT_TRUE(std::isfinite(s));
  }
  const AudioBuffer mid_bleed = pulsed_stems.vocals.Slice(0.30, 0.36);
  const AudioBuffer start_active = pulsed_stems.vocals.Slice(0.02, 0.12);
  OVT_EXPECT_TRUE(mid_bleed.Rms() < 0.0002f);
  OVT_EXPECT_NEAR(start_active.Rms(), 0.1, 0.01);
}

OVT_TEST(onnx_demucs_availability_matches_build_flag) {
  const OnnxDemucsSeparator unloaded("unused.onnx", DemucsConfig{});
  OVT_EXPECT_TRUE(unloaded.ActiveProvider() == "none");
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

OVT_TEST(missing_model_identifies_the_separator_stage) {
  const OnnxDemucsSeparator unloaded("");
  OVT_EXPECT_EQ(unloaded.FallbackProvider(), "none");
  bool rejected = false;
  try {
    (void)unloaded.Separate(AudioBuffer{});
  } catch (const overtone::core::OnnxModelError& error) {
    rejected = error.is_separator();
  }
  OVT_EXPECT_TRUE(rejected);
  OVT_EXPECT_EQ(unloaded.ActiveProvider(), "none");
}

OVT_MAIN()
