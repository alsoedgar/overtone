#include "dataset.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/core/synth.h"

namespace overtone::unet_separator {
namespace {

using overtone::core::AddDrumHit;
using overtone::core::AudioBuffer;
using overtone::core::MidiToHz;
using overtone::core::Spectrogram;
using overtone::core::Stft;
using overtone::core::SynthNotes;
using overtone::core::SynthNoteSpec;
using overtone::core::WindowType;
using overtone::ml::Tensor;

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr int kMajorScale[7] = {0, 2, 4, 5, 7, 9, 11};
constexpr int kMinorScale[7] = {0, 2, 3, 5, 7, 8, 10};

AudioBuffer MakeSilent(int sample_rate, std::size_t frames) {
  AudioBuffer buf;
  buf.sample_rate = sample_rate;
  buf.channels = 1;
  buf.samples.assign(frames, 0.0f);
  return buf;
}

void ScaleBuffer(AudioBuffer& buf, float scale) {
  for (float& s : buf.samples) {
    s *= scale;
  }
}

AudioBuffer SynthVibratoMelody(std::mt19937& rng, int sample_rate,
                               double duration_sec, int root_pc,
                               const int* scale, float gain, bool augment) {
  const std::size_t total_frames = static_cast<std::size_t>(
      std::ceil(duration_sec * static_cast<double>(sample_rate)));
  AudioBuffer out = MakeSilent(sample_rate, total_frames);

  std::uniform_int_distribution<int> deg_dist(0, 6);
  std::uniform_int_distribution<int> oct_dist(0, 1);
  std::uniform_real_distribution<double> dur_dist(0.24, 0.48);
  std::uniform_real_distribution<double> gap_dist(0.0, 0.14);
  std::uniform_real_distribution<double> vib_hz_dist(augment ? 4.2 : 5.0,
                                                     augment ? 7.8 : 6.8);
  std::uniform_real_distribution<double> vib_cents_dist(augment ? 10.0 : 22.0,
                                                        augment ? 65.0 : 48.0);
  std::uniform_real_distribution<float> amp_dist(0.7f, 1.0f);
  std::uniform_real_distribution<double> tilt_dist(augment ? 0.55 : 0.65,
                                                   augment ? 1.25 : 1.05);

  double t_cur = std::uniform_real_distribution<double>(0.0, 0.08)(rng);
  const double nyquist = 0.46 * static_cast<double>(sample_rate);
  const double vib_rate = vib_hz_dist(rng);
  const double vib_cents = vib_cents_dist(rng);
  const double tilt = tilt_dist(rng);

  int formant_h1 = 2;
  int formant_h2 = 3;
  double formant_boost = 1.45;
  std::uniform_real_distribution<float> sib_prob(0.0f, 1.0f);
  std::uniform_real_distribution<float> sib_amp_dist(0.06f, 0.18f);
  std::uniform_real_distribution<double> sib_dur_dist(0.015, 0.045);
  std::uniform_real_distribution<float> noise_dist(-1.0f, 1.0f);
  if (augment) {
    formant_h1 = std::uniform_int_distribution<int>(2, 4)(rng);
    formant_h2 = std::min(7, formant_h1 + 1);
    formant_boost = std::uniform_real_distribution<double>(1.2, 2.0)(rng);
  }

  while (t_cur + 0.12 < duration_sec) {
    const double note_len = std::min(dur_dist(rng), duration_sec - t_cur);
    const int midi = 57 + root_pc + 12 * oct_dist(rng) + scale[deg_dist(rng)];
    const double base_hz =
        MidiToHz(static_cast<double>(std::clamp(midi, 55, 78)));
    const float note_amp = gain * amp_dist(rng);

    const std::size_t f0 =
        static_cast<std::size_t>(t_cur * static_cast<double>(sample_rate));
    const std::size_t f1 =
        std::min(total_frames,
                 static_cast<std::size_t>((t_cur + note_len) *
                                          static_cast<double>(sample_rate)));
    const std::size_t len = (f1 > f0) ? (f1 - f0) : 0;
    const std::size_t attack = std::min<std::size_t>(
        len / 3 + 1, static_cast<std::size_t>(0.025 * sample_rate));
    const std::size_t release = std::min<std::size_t>(
        len / 3 + 1, static_cast<std::size_t>(0.04 * sample_rate));

    double phase = 0.0;
    constexpr int kHarmonics = 7;
    double wsum = 0.0;
    double h_weights[kHarmonics] = {};
    for (int h = 1; h <= kHarmonics; ++h) {
      if (base_hz * static_cast<double>(h) >= nyquist) break;
      // Mid-band formant boost differentiates vocals from flat pads.
      const double formant =
          (h == formant_h1 || h == formant_h2) ? formant_boost : 1.0;
      const double w = formant / std::pow(static_cast<double>(h), tilt);
      h_weights[h - 1] = w;
      wsum += w;
    }
    if (wsum > 0.0) {
      for (std::size_t i = 0; i < len; ++i) {
        const double t =
            static_cast<double>(i) / static_cast<double>(sample_rate);
        const double vib_onset = std::min(1.0, t / 0.06);
        const double cents =
            vib_onset * vib_cents * std::sin(kTwoPi * vib_rate * t);
        const double inst_hz = base_hz * std::pow(2.0, cents / 1200.0);
        phase += kTwoPi * inst_hz / static_cast<double>(sample_rate);

        double env = 1.0;
        if (attack > 0 && i < attack) {
          env = static_cast<double>(i) / static_cast<double>(attack);
        } else if (release > 0 && len - 1 - i < release) {
          env = static_cast<double>(len - 1 - i) / static_cast<double>(release);
        }

        double sample = 0.0;
        for (int h = 1; h <= kHarmonics; ++h) {
          if (h_weights[h - 1] == 0.0) break;
          sample += h_weights[h - 1] * std::sin(phase * static_cast<double>(h));
        }
        out.samples[f0 + i] += static_cast<float>(
            (sample / wsum) * env * static_cast<double>(note_amp));
      }
    }
    if (augment && len > 0 && sib_prob(rng) < 0.5f) {
      const std::size_t sib_len = std::min(
          len, static_cast<std::size_t>(sib_dur_dist(rng) * sample_rate));
      const float sib_amp = note_amp * sib_amp_dist(rng);
      const bool at_release = (sib_prob(rng) < 0.5f);
      const std::size_t sib_start = at_release ? (f1 - sib_len) : f0;
      float prev_n = 0.0f;
      for (std::size_t i = 0; i < sib_len; ++i) {
        const float n = noise_dist(rng);
        // Simple first-difference high-pass emphasizes 4-8 kHz sibilance.
        const float hp = 0.5f * (n - prev_n);
        prev_n = n;
        const float env =
            std::sin(std::numbers::pi_v<float> *
                     static_cast<float>(i + 1) /
                     static_cast<float>(sib_len + 1));
        out.samples[sib_start + i] += hp * env * sib_amp;
      }
    }
    t_cur += note_len + gap_dist(rng);
  }
  return out;
}

AudioBuffer SynthBassline(std::mt19937& rng, int sample_rate,
                          double duration_sec, int root_pc, const int* scale,
                          double bpm, float gain) {
  const double beat_sec = 60.0 / bpm;
  std::uniform_int_distribution<int> deg_dist(0, 5);
  std::uniform_real_distribution<double> duty_dist(0.65, 0.96);
  std::uniform_int_distribution<int> harm_dist(2, 4);
  std::uniform_real_distribution<float> amp_dist(0.75f, 1.0f);

  std::vector<SynthNoteSpec> notes;
  double t_cur = 0.0;
  int step = 0;
  while (t_cur < duration_sec) {
    const double step_len = (step % 3 == 0) ? beat_sec : 0.5 * beat_sec;
    const double end =
        std::min(duration_sec, t_cur + step_len * duty_dist(rng));
    const int deg = (step == 0) ? 0 : deg_dist(rng);
    const int midi = std::clamp(31 + root_pc + scale[deg], 28, 49);
    notes.push_back(SynthNoteSpec{
        .start_sec = t_cur,
        .end_sec = end,
        .midi_pitch = midi,
        .amplitude = gain * amp_dist(rng),
        .num_harmonics = harm_dist(rng),
    });
    t_cur += step_len;
    ++step;
  }

  AudioBuffer buf = SynthNotes(notes, sample_rate, duration_sec);
  const std::size_t expected = static_cast<std::size_t>(
      std::ceil(duration_sec * static_cast<double>(sample_rate)));
  buf.samples.resize(expected, 0.0f);
  return buf;
}

AudioBuffer SynthDrums(std::mt19937& rng, int sample_rate, double duration_sec,
                       double bpm, float gain) {
  const std::size_t total_frames = static_cast<std::size_t>(
      std::ceil(duration_sec * static_cast<double>(sample_rate)));
  AudioBuffer buf = MakeSilent(sample_rate, total_frames);

  const double sixteenth = 15.0 / bpm;
  std::uniform_real_distribution<float> prob_dist(0.0f, 1.0f);
  std::uniform_real_distribution<float> vel_dist(0.65f, 1.0f);
  std::uniform_real_distribution<double> jitter_dist(-0.004, 0.004);

  int idx = 0;
  for (double t = 0.0; t < duration_sec; t += sixteenth, ++idx) {
    const int step = idx % 16;
    const double hit_t = std::max(0.0, t + (idx > 0 ? jitter_dist(rng) : 0.0));

    if (step == 0 || step == 8 || (step == 10 && prob_dist(rng) < 0.55f) ||
        (step == 6 && prob_dist(rng) < 0.35f)) {
      AddDrumHit(buf, hit_t, "kick", gain * vel_dist(rng));
    }
    if (step == 4 || step == 12 || (step == 15 && prob_dist(rng) < 0.35f)) {
      AddDrumHit(buf, hit_t, "snare", gain * 0.85f * vel_dist(rng));
    }
    if ((step % 2 == 0) || prob_dist(rng) < 0.45f) {
      AddDrumHit(buf, hit_t, "hihat", gain * 0.55f * vel_dist(rng));
    }
  }
  return buf;
}

AudioBuffer SynthChordPad(std::mt19937& rng, int sample_rate,
                          double duration_sec, int root_pc, const int* scale,
                          float gain) {
  std::uniform_int_distribution<int> deg_dist(0, 6);
  std::uniform_int_distribution<int> harm_dist(3, 5);
  std::uniform_real_distribution<double> chord_dur_dist(0.45, 0.90);
  std::uniform_real_distribution<float> amp_dist(0.75f, 1.0f);

  std::vector<SynthNoteSpec> notes;
  double t_cur = 0.0;
  while (t_cur < duration_sec) {
    const double len = std::min(chord_dur_dist(rng), duration_sec - t_cur);
    const int base_deg = deg_dist(rng);
    const int num_harm = harm_dist(rng);
    const float chord_amp = gain * amp_dist(rng) / 3.0f;

    for (int voice = 0; voice < 3; ++voice) {
      const int deg_sum = base_deg + voice * 2;
      const int oct = deg_sum / 7;
      const int semi = scale[deg_sum % 7] + 12 * oct;
      const int midi = std::clamp(57 + root_pc + semi, 54, 83);
      notes.push_back(SynthNoteSpec{
          .start_sec = t_cur,
          .end_sec = t_cur + len,
          .midi_pitch = midi,
          .amplitude = chord_amp,
          .num_harmonics = num_harm,
      });
    }
    t_cur += len;
  }

  AudioBuffer buf = SynthNotes(notes, sample_rate, duration_sec);
  const std::size_t expected = static_cast<std::size_t>(
      std::ceil(duration_sec * static_cast<double>(sample_rate)));
  buf.samples.resize(expected, 0.0f);
  return buf;
}

}  // namespace

SyntheticClip GenerateSyntheticClip(std::uint32_t seed, int sample_rate,
                                    double duration_sec, bool augment) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> root_dist(0, 11);
  std::uniform_int_distribution<int> minor_dist(0, 1);
  std::uniform_real_distribution<double> bpm_dist(augment ? 68.0 : 92.0,
                                                  augment ? 178.0 : 142.0);
  std::uniform_real_distribution<float> vocal_gain(0.24f, 0.48f);
  std::uniform_real_distribution<float> bass_gain(0.26f, 0.52f);
  std::uniform_real_distribution<float> drum_gain(0.32f, 0.62f);
  std::uniform_real_distribution<float> other_gain(0.20f, 0.44f);

  const int root_pc = root_dist(rng);
  const int* scale = minor_dist(rng) ? kMinorScale : kMajorScale;
  const double bpm = bpm_dist(rng);

  SyntheticClip clip;
  clip.stems.vocals =
      SynthVibratoMelody(rng, sample_rate, duration_sec, root_pc, scale,
                         vocal_gain(rng), augment);
  clip.stems.bass =
      SynthBassline(rng, sample_rate, duration_sec, root_pc, scale, bpm,
                    bass_gain(rng));
  clip.stems.drums =
      SynthDrums(rng, sample_rate, duration_sec, bpm, drum_gain(rng));
  clip.stems.other =
      SynthChordPad(rng, sample_rate, duration_sec, root_pc, scale,
                    other_gain(rng));

  if (augment) {
    // Vary instrument balance and include instrumental breaks (extra muted
    // vocal examples so the model does not hallucinate absent vocals). Drop at
    // most one source, before summing, so every target stays consistent.
    std::uniform_real_distribution<float> gain_db(-6.0f, 4.0f);
    const int draw = std::uniform_int_distribution<int>(0, 11)(rng);
    const int mute = (draw == 4) ? 0 : draw;
    int index = 0;
    for (auto* stem : {&clip.stems.vocals, &clip.stems.bass,
                       &clip.stems.drums, &clip.stems.other}) {
      const float gain = std::pow(10.0f, gain_db(rng) / 20.0f);
      ScaleBuffer(*stem, mute == index ? 0.0f : gain);
      ++index;
    }
  }

  const std::size_t frames = clip.stems.vocals.num_frames();
  clip.mix = MakeSilent(sample_rate, frames);
  for (std::size_t i = 0; i < frames; ++i) {
    clip.mix.samples[i] =
        clip.stems.vocals.samples[i] + clip.stems.bass.samples[i] +
        clip.stems.drums.samples[i] + clip.stems.other.samples[i];
  }

  // Keep mixture unclipped while preserving exact stem additivity.
  const float peak = clip.mix.PeakAbs();
  if (peak > 0.95f) {
    const float scale_factor = 0.95f / peak;
    ScaleBuffer(clip.mix, scale_factor);
    ScaleBuffer(clip.stems.vocals, scale_factor);
    ScaleBuffer(clip.stems.bass, scale_factor);
    ScaleBuffer(clip.stems.drums, scale_factor);
    ScaleBuffer(clip.stems.other, scale_factor);
  }
  return clip;
}

std::vector<SpectralPatchSample> ExtractPatchesFromClips(
    const std::vector<SyntheticClip>& clips, const UNetConfig& config,
    const BandMapping& mapping, int stride_frames) {
  ValidateUNetConfig(config);
  const int stride = (stride_frames > 0) ? stride_frames : config.patch_frames;
  const int patch_frames = config.patch_frames;
  const int freq_bins = config.freq_bins;

  const std::size_t pad = static_cast<std::size_t>(config.fft_size);
  auto pad_audio = [pad](const AudioBuffer& src) {
    AudioBuffer out;
    out.sample_rate = src.sample_rate;
    out.channels = 1;
    out.samples.assign(src.num_frames() + 2 * pad, 0.0f);
    std::copy(src.samples.begin(), src.samples.end(),
              out.samples.begin() + static_cast<std::ptrdiff_t>(pad));
    return out;
  };

  std::vector<SpectralPatchSample> samples;
  for (const SyntheticClip& clip : clips) {
    const Spectrogram mix_spec = Stft(pad_audio(clip.mix), config.fft_size,
                                      config.hop_size, WindowType::kHann);
    if (mix_spec.num_frames < patch_frames) continue;

    const Spectrogram v_spec =
        Stft(pad_audio(clip.stems.vocals), config.fft_size, config.hop_size,
             WindowType::kHann);
    const Spectrogram b_spec = Stft(pad_audio(clip.stems.bass), config.fft_size,
                                    config.hop_size, WindowType::kHann);
    const Spectrogram d_spec =
        Stft(pad_audio(clip.stems.drums), config.fft_size, config.hop_size,
             WindowType::kHann);
    const Spectrogram o_spec =
        Stft(pad_audio(clip.stems.other), config.fft_size, config.hop_size,
             WindowType::kHann);

    const std::vector<float> mix_pow = ComputeBandPower(mix_spec, mapping);
    const std::vector<float> stem_pow[kNumStems] = {
        ComputeBandPower(v_spec, mapping),
        ComputeBandPower(b_spec, mapping),
        ComputeBandPower(d_spec, mapping),
        ComputeBandPower(o_spec, mapping),
    };

    std::vector<float> mix_mag(mix_pow.size(), 0.0f);
    for (std::size_t i = 0; i < mix_pow.size(); ++i) {
      mix_mag[i] = std::sqrt(mix_pow[i]);
    }

    for (int start = 0; start + patch_frames <= mix_spec.num_frames;
         start += stride) {
      SpectralPatchSample patch;
      patch.input = BuildNormalizedPatchInput(
          mix_mag, mix_spec.num_frames, start, patch_frames, freq_bins,
          config.log_scale);
      patch.target = Tensor(1, kNumStems, freq_bins, patch_frames);

      for (int t = 0; t < patch_frames; ++t) {
        const std::size_t row =
            static_cast<std::size_t>(start + t) *
            static_cast<std::size_t>(freq_bins);
        for (int b = 0; b < freq_bins; ++b) {
          const std::size_t idx = row + static_cast<std::size_t>(b);
          const float pv = stem_pow[kStemVocals][idx];
          const float pb = stem_pow[kStemBass][idx];
          const float pd = stem_pow[kStemDrums][idx];
          const float po = stem_pow[kStemOther][idx];
          const float total = pv + pb + pd + po;
          if (total > config.eps) {
            const float inv_total = 1.0f / (total + config.eps);
            patch.target.at(0, kStemVocals, b, t) = pv * inv_total;
            patch.target.at(0, kStemBass, b, t) = pb * inv_total;
            patch.target.at(0, kStemDrums, b, t) = pd * inv_total;
            patch.target.at(0, kStemOther, b, t) = po * inv_total;
          } else {
            constexpr float kUniform = 1.0f / static_cast<float>(kNumStems);
            for (int s = 0; s < kNumStems; ++s) {
              patch.target.at(0, s, b, t) = kUniform;
            }
          }
        }
      }
      samples.push_back(std::move(patch));
    }
  }
  return samples;
}

}  // namespace overtone::unet_separator
