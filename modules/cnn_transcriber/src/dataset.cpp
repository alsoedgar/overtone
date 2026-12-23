#include "dataset.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include "overtone/core/synth.h"

namespace overtone::cnn_transcriber {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr double kMinSamePitchGapSec = 0.06;
constexpr double kNoteOnsetToleranceSec = 0.050;

struct RichNoteSpec {
  double start_sec = 0.0;
  double end_sec = 0.5;
  int midi_pitch = 60;
  double detune_cents = 0.0;
  float amplitude = 0.5f;
  int num_harmonics = 4;
  bool exponential_decay = false;
  double decay_param = 1.0;  // Power exponent for 1/h^p, or base r for r^(h-1).
  double attack_sec = 0.012;
  double decay_sec = 0.05;
  double sustain_level = 0.9;
  double release_sec = 0.025;
  bool random_phase = false;
  bool odd_harmonic_emphasis = false;
  double vibrato_rate_hz = 0.0;
  double vibrato_depth_cents = 0.0;
  double bend_start_cents = 0.0;
  double bend_end_cents = 0.0;
  double bend_dur_sec = 0.0;
};

void ApplyMildEqTilt(overtone::core::AudioBuffer& audio, double tilt_amount) {
  // Simple 1-pole crossover around ~1.2 kHz adds gentle low/high tilt while
  // preserving peak level.
  if (audio.empty() || audio.sample_rate <= 0 ||
      std::abs(tilt_amount) < 1e-4) {
    return;
  }
  const double alpha =
      1.0 - std::exp(-kTwoPi * 1200.0 / static_cast<double>(audio.sample_rate));
  float orig_peak = 0.0f;
  for (float s : audio.samples) {
    orig_peak = std::max(orig_peak, std::abs(s));
  }
  double lp = 0.0;
  float new_peak = 0.0f;
  for (float& s : audio.samples) {
    const double x = static_cast<double>(s);
    lp += alpha * (x - lp);
    const double y =
        (tilt_amount >= 0.0) ? (x + tilt_amount * (x - lp))
                             : (x + (-tilt_amount) * lp);
    s = static_cast<float>(y);
    new_peak = std::max(new_peak, std::abs(s));
  }
  if (orig_peak > 1e-5f && new_peak > 1e-5f) {
    const float scale = orig_peak / new_peak;
    for (float& s : audio.samples) {
      s *= scale;
    }
  }
}

void ApplyReverbTail(overtone::core::AudioBuffer& audio, float wet,
                     float feedback) {
  if (audio.empty() || audio.sample_rate <= 0 || wet <= 1e-4f) {
    return;
  }
  static constexpr std::array<double, 4> kDelayMs = {29.0, 37.0, 43.0, 53.0};
  const int sr = audio.sample_rate;
  std::array<std::vector<float>, 4> lines;
  std::array<std::size_t, 4> pos{};
  std::array<float, 4> lp_state{};
  for (std::size_t k = 0; k < kDelayMs.size(); ++k) {
    const std::size_t d = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(kDelayMs[k] * 0.001 * sr)));
    lines[k].assign(d, 0.0f);
  }
  constexpr float kDamp = 0.3f;
  const float dry = 1.0f - wet;
  for (float& s : audio.samples) {
    const float x = s;
    float rev = 0.0f;
    for (std::size_t k = 0; k < lines.size(); ++k) {
      const float delayed = lines[k][pos[k]];
      lp_state[k] = delayed * (1.0f - kDamp) + lp_state[k] * kDamp;
      lines[k][pos[k]] = x + lp_state[k] * feedback;
      pos[k] = (pos[k] + 1u) % lines[k].size();
      rev += delayed;
    }
    s = dry * x + wet * (0.25f * rev);
  }
}

overtone::core::AudioBuffer RenderClipAudio(
    const std::vector<RichNoteSpec>& notes, int sample_rate,
    double duration_sec, std::mt19937& rng) {
  const std::size_t total_frames = static_cast<std::size_t>(std::ceil(
      std::max(0.0, duration_sec) * static_cast<double>(sample_rate)));
  overtone::core::AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = 1;
  out.samples.assign(total_frames, 0.0f);

  std::uniform_real_distribution<double> phase_dist(0.0, kTwoPi);
  const double nyquist = 0.48 * static_cast<double>(sample_rate);

  for (const RichNoteSpec& n : notes) {
    if (n.end_sec <= n.start_sec) {
      continue;
    }
    const std::size_t f0 = static_cast<std::size_t>(
        std::max(0.0, n.start_sec) * static_cast<double>(sample_rate));
    const std::size_t f1 = std::min(
        total_frames, static_cast<std::size_t>(std::ceil(
                          n.end_sec * static_cast<double>(sample_rate))));
    if (f1 <= f0) {
      continue;
    }

    const double f_hz = overtone::core::MidiToHz(
        static_cast<double>(n.midi_pitch) + n.detune_cents / 100.0);
    const int max_h = std::max(1, n.num_harmonics);

    std::vector<double> weights;
    std::vector<double> phases;
    weights.reserve(static_cast<std::size_t>(max_h));
    phases.reserve(static_cast<std::size_t>(max_h));

    double wsum = 0.0;
    for (int h = 1; h <= max_h; ++h) {
      if (f_hz * static_cast<double>(h) >= nyquist) {
        break;
      }
      double w =
          n.exponential_decay
              ? std::pow(n.decay_param, static_cast<double>(h - 1))
              : (1.0 / std::pow(static_cast<double>(h), n.decay_param));
      if (n.odd_harmonic_emphasis && (h % 2 == 0)) {
        w *= 0.45;
      }
      weights.push_back(w);
      phases.push_back(n.random_phase ? phase_dist(rng) : 0.0);
      wsum += w;
    }
    if (wsum <= 0.0) {
      continue;
    }

    const std::size_t len = f1 - f0;
    const std::size_t attack = std::min<std::size_t>(
        len / 3 + 1, static_cast<std::size_t>(
                         n.attack_sec * static_cast<double>(sample_rate)));
    const std::size_t release = std::min<std::size_t>(
        len / 2 + 1, static_cast<std::size_t>(
                         n.release_sec * static_cast<double>(sample_rate)));
    const std::size_t decay = std::min<std::size_t>(
        (len > attack + release) ? (len - attack - release) : 0,
        static_cast<std::size_t>(n.decay_sec *
                                 static_cast<double>(sample_rate)));

    const bool has_pitch_mod =
        (n.vibrato_depth_cents > 0.0 || std::abs(n.bend_start_cents) > 1e-6 ||
         std::abs(n.bend_end_cents) > 1e-6);
    const double inv_sr = 1.0 / static_cast<double>(sample_rate);
    const double note_dur = static_cast<double>(len) * inv_sr;
    const double bend_dur = (n.bend_dur_sec > 0.0) ? n.bend_dur_sec : note_dur;
    double phase_acc = 0.0;

    for (std::size_t i = 0; i < len; ++i) {
      const double t = static_cast<double>(i) * inv_sr;
      double env = n.sustain_level;
      if (attack > 0 && i < attack) {
        env = static_cast<double>(i) / static_cast<double>(attack);
      } else if (decay > 0 && i < attack + decay) {
        const double frac =
            static_cast<double>(i - attack) / static_cast<double>(decay);
        env = 1.0 - frac * (1.0 - n.sustain_level);
      }
      if (release > 0 && len - 1 - i < release) {
        const double rel_frac =
            static_cast<double>(len - 1 - i) / static_cast<double>(release);
        env = std::min(env, n.sustain_level * rel_frac);
      }

      double v = 0.0;
      if (has_pitch_mod) {
        double mod_cents = 0.0;
        if (n.vibrato_depth_cents > 0.0) {
          mod_cents += n.vibrato_depth_cents *
                       std::sin(kTwoPi * n.vibrato_rate_hz * t);
        }
        if (bend_dur > 0.0) {
          const double frac = std::clamp(t / bend_dur, 0.0, 1.0);
          mod_cents += n.bend_start_cents +
                       frac * (n.bend_end_cents - n.bend_start_cents);
        }
        const double inst_hz = f_hz * std::pow(2.0, mod_cents / 1200.0);
        phase_acc += kTwoPi * inst_hz * inv_sr;
        for (std::size_t h_idx = 0; h_idx < weights.size(); ++h_idx) {
          v += weights[h_idx] *
               std::sin(phase_acc * static_cast<double>(h_idx + 1) +
                        phases[h_idx]);
        }
      } else {
        for (std::size_t h_idx = 0; h_idx < weights.size(); ++h_idx) {
          const double fh = f_hz * static_cast<double>(h_idx + 1);
          v += weights[h_idx] * std::sin(kTwoPi * fh * t + phases[h_idx]);
        }
      }
      out.samples[f0 + i] += static_cast<float>(
          (v / wsum) * env * static_cast<double>(n.amplitude));
    }
  }

  return out;
}

bool HasOverlapConflict(const std::vector<DatasetNote>& existing, int pitch,
                        double start_sec, double end_sec) {
  for (const DatasetNote& n : existing) {
    if (n.midi_pitch == pitch) {
      if (start_sec < n.end_sec + kMinSamePitchGapSec &&
          end_sec + kMinSamePitchGapSec > n.start_sec) {
        return true;
      }
    }
  }
  return false;
}

int CountConcurrent(const std::vector<DatasetNote>& existing, double start_sec,
                    double end_sec) {
  int max_count = 0;
  constexpr int kProbes = 5;
  for (int i = 0; i < kProbes; ++i) {
    const double t =
        start_sec + (end_sec - start_sec) * (static_cast<double>(i) + 0.5) /
                        static_cast<double>(kProbes);
    int c = 0;
    for (const DatasetNote& n : existing) {
      if (t >= n.start_sec && t < n.end_sec) {
        ++c;
      }
    }
    max_count = std::max(max_count, c);
  }
  return max_count;
}

RichNoteSpec SampleNoteTimbre(double start_sec, double end_sec, int midi_pitch,
                              std::mt19937& rng, bool clip_uses_synth_like) {
  std::uniform_real_distribution<double> detune_dist(-10.0, 10.0);
  std::uniform_real_distribution<float> amp_dist(0.28f, 0.82f);
  std::uniform_int_distribution<int> harm_dist(1, 10);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> pow_dist(0.75, 1.95);
  std::uniform_real_distribution<double> exp_dist(0.38, 0.80);
  std::uniform_real_distribution<double> atk_dist(0.005, 0.028);
  std::uniform_real_distribution<double> dec_dist(0.025, 0.12);
  std::uniform_real_distribution<double> sus_dist(0.45, 1.0);
  std::uniform_real_distribution<double> rel_dist(0.015, 0.055);
  std::uniform_real_distribution<double> vib_rate_dist(4.5, 6.5);
  std::uniform_real_distribution<double> vib_depth_dist(6.0, 20.0);
  std::uniform_real_distribution<double> scoop_dist(-35.0, 35.0);
  std::uniform_real_distribution<double> scoop_dur_dist(0.04, 0.10);
  std::uniform_real_distribution<double> drift_dist(-15.0, 15.0);

  RichNoteSpec r;
  r.start_sec = start_sec;
  r.end_sec = end_sec;
  r.midi_pitch = midi_pitch;
  r.detune_cents = detune_dist(rng);
  r.amplitude = amp_dist(rng);

  if (clip_uses_synth_like) {
    r.num_harmonics = 4;
    r.exponential_decay = false;
    r.decay_param = 1.0;
    r.attack_sec = 0.012;
    r.decay_sec = 0.02;
    r.sustain_level = 1.0;
    r.release_sec = 0.025;
    r.random_phase = false;
  } else {
    const double dur_sec = end_sec - start_sec;
    r.num_harmonics = harm_dist(rng);
    r.exponential_decay = unit(rng) < 0.45;
    r.decay_param = r.exponential_decay ? exp_dist(rng) : pow_dist(rng);
    r.attack_sec = atk_dist(rng);
    r.decay_sec = dec_dist(rng);
    r.sustain_level = (unit(rng) < 0.35) ? 1.0 : sus_dist(rng);
    r.release_sec = rel_dist(rng);
    r.random_phase = unit(rng) < 0.5;
    r.odd_harmonic_emphasis = unit(rng) < 0.25;
    if (dur_sec >= 0.25 && unit(rng) < 0.25) {
      r.vibrato_rate_hz = vib_rate_dist(rng);
      r.vibrato_depth_cents = vib_depth_dist(rng);
    }
    if (dur_sec >= 0.22 && unit(rng) < 0.20) {
      if (unit(rng) < 0.5) {
        r.bend_start_cents = scoop_dist(rng);
        r.bend_end_cents = 0.0;
        r.bend_dur_sec = std::min(dur_sec * 0.5, scoop_dur_dist(rng));
      } else {
        r.bend_start_cents = 0.0;
        r.bend_end_cents = drift_dist(rng);
        r.bend_dur_sec = dur_sec;
      }
    }
  }
  return r;
}

double SafeDiv(double num, double den) {
  return (den > 0.0) ? (num / den) : 0.0;
}

double ComputeF1(double p, double r) {
  return (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
}

double BceFromProb(double p, double y) {
  const double pc = std::clamp(p, 1e-7, 1.0 - 1e-7);
  return -(y * std::log(pc) + (1.0 - y) * std::log(1.0 - pc));
}

}  // namespace

std::vector<DatasetClip> GenerateSyntheticDatasetWithOptions(
    const CqtCnnConfig& config, const overtone::spectral::CqtKernelBank& bank,
    const DatasetSpec& spec, bool soft_onsets) {
  std::vector<DatasetClip> clips;
  clips.reserve(static_cast<std::size_t>(spec.num_clips));

  std::mt19937 rng(spec.seed);
  std::uniform_int_distribution<int> pitch_dist(
      config.min_midi, config.min_midi + config.num_pitches - 1);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> dur_dist(0.18, 0.58);
  std::uniform_real_distribution<double> gap_dist(0.04, 0.16);
  std::uniform_real_distribution<double> snr_dist(20.0, 42.0);
  std::uniform_int_distribution<int> mode_dist(0, 2);

  static constexpr std::array<std::array<int, 3>, 6> kTriads = {{
      {0, 4, 7},   // Major
      {0, 3, 7},   // Minor
      {0, 5, 7},   // Sus4
      {0, 4, 9},   // 1st inv minor
      {0, 3, 8},   // 1st inv major
      {0, 5, 9},   // 2nd inv major
  }};
  std::uniform_int_distribution<std::size_t> triad_dist(0, kTriads.size() - 1);
  std::uniform_int_distribution<int> interval_dist(2, 16);

  const double frame_sec = static_cast<double>(config.hop_size) /
                           static_cast<double>(config.sample_rate);
  const int max_midi = config.min_midi + config.num_pitches - 1;

  for (int ci = 0; ci < spec.num_clips; ++ci) {
    const int mode = mode_dist(rng);
    const bool synth_like = (unit(rng) < 0.25);

    std::vector<DatasetNote> notes;
    std::vector<RichNoteSpec> specs;

    if (mode == 0) {
      // Monophonic melodic sequence.
      double t = 0.04 + gap_dist(rng) * 0.5;
      while (t + 0.18 < spec.clip_duration_sec - 0.04) {
        const double dur =
            std::min(dur_dist(rng), spec.clip_duration_sec - t - 0.03);
        const int pitch = pitch_dist(rng);
        RichNoteSpec r = SampleNoteTimbre(t, t + dur, pitch, rng, synth_like);
        notes.push_back(DatasetNote{t, t + dur, pitch, r.amplitude});
        specs.push_back(r);
        t += dur + gap_dist(rng);
      }
    } else if (mode == 1) {
      // Random polyphonic notes with up to 3 concurrent voices.
      const int target_notes = 5 + static_cast<int>(rng() % 5);
      std::uniform_real_distribution<double> start_dist(
          0.04, std::max(0.05, spec.clip_duration_sec - 0.24));
      for (int attempt = 0; attempt < target_notes * 8 &&
                            static_cast<int>(notes.size()) < target_notes;
           ++attempt) {
        const double start = start_dist(rng);
        const double dur =
            std::min(dur_dist(rng), spec.clip_duration_sec - start - 0.03);
        const int pitch = pitch_dist(rng);
        if (dur < 0.14 ||
            HasOverlapConflict(notes, pitch, start, start + dur) ||
            CountConcurrent(notes, start, start + dur) >= 3) {
          continue;
        }
        RichNoteSpec r =
            SampleNoteTimbre(start, start + dur, pitch, rng, synth_like);
        notes.push_back(DatasetNote{start, start + dur, pitch, r.amplitude});
        specs.push_back(r);
      }
    } else {
      // Harmonic intervals and triads (block and slightly staggered attacks).
      double t = 0.05 + gap_dist(rng) * 0.5;
      while (t + 0.22 < spec.clip_duration_sec - 0.04) {
        const double base_dur = std::min(0.24 + 0.34 * unit(rng),
                                         spec.clip_duration_sec - t - 0.04);
        const bool is_triad = (unit(rng) < 0.65);
        const bool staggered = (unit(rng) < 0.35);
        if (is_triad) {
          const auto& shape = kTriads[triad_dist(rng)];
          const int max_root = max_midi - shape[2];
          std::uniform_int_distribution<int> root_dist(config.min_midi,
                                                       max_root);
          const int root = root_dist(rng);
          for (int k = 0; k < 3; ++k) {
            const double start = t + (staggered ? (0.04 * k) : 0.0);
            const double end =
                std::min(spec.clip_duration_sec - 0.02, start + base_dur);
            if (end - start < 0.12) {
              continue;
            }
            const int pitch = root + shape[static_cast<std::size_t>(k)];
            RichNoteSpec r =
                SampleNoteTimbre(start, end, pitch, rng, synth_like);
            notes.push_back(DatasetNote{start, end, pitch, r.amplitude});
            specs.push_back(r);
          }
        } else {
          const int interval = interval_dist(rng);
          const int max_root = max_midi - interval;
          std::uniform_int_distribution<int> root_dist(config.min_midi,
                                                       max_root);
          const int root = root_dist(rng);
          const int pitches[2] = {root, root + interval};
          for (int k = 0; k < 2; ++k) {
            const double start = t + (staggered ? (0.05 * k) : 0.0);
            const double end =
                std::min(spec.clip_duration_sec - 0.02, start + base_dur);
            if (end - start < 0.12) {
              continue;
            }
            RichNoteSpec r =
                SampleNoteTimbre(start, end, pitches[k], rng, synth_like);
            notes.push_back(DatasetNote{start, end, pitches[k], r.amplitude});
            specs.push_back(r);
          }
        }
        t += base_dur + (staggered ? 0.10 : 0.05) + gap_dist(rng) * 0.6;
      }
    }

    overtone::core::AudioBuffer audio =
        RenderClipAudio(specs, config.sample_rate, spec.clip_duration_sec, rng);
    if (!synth_like) {
      if (unit(rng) < 0.60) {
        std::uniform_real_distribution<double> tilt_dist(-0.65, 0.65);
        ApplyMildEqTilt(audio, tilt_dist(rng));
      }
      if (unit(rng) < 0.45) {
        std::uniform_real_distribution<float> wet_dist(0.06f, 0.18f);
        std::uniform_real_distribution<float> fb_dist(0.25f, 0.45f);
        ApplyReverbTail(audio, wet_dist(rng), fb_dist(rng));
      }
      if (unit(rng) < 0.8) {
        audio = overtone::core::AddWhiteNoiseSnr(
            audio, snr_dist(rng),
            spec.seed + static_cast<std::uint32_t>(ci * 97 + 13));
      }
    }

    DatasetClip clip;
    clip.features = ExtractCqtFeatures(audio, bank, config);
    clip.notes = std::move(notes);

    const int num_frames = clip.features.num_frames;
    const int num_pitches = config.num_pitches;
    const std::size_t grid_size = static_cast<std::size_t>(num_frames) *
                                  static_cast<std::size_t>(num_pitches);
    clip.frame_targets.assign(grid_size, 0.0f);
    clip.onset_targets.assign(grid_size, 0.0f);

    for (const DatasetNote& n : clip.notes) {
      const int p = n.midi_pitch - config.min_midi;
      if (p < 0 || p >= num_pitches) {
        continue;
      }
      const std::size_t p_idx = static_cast<std::size_t>(p);
      const std::size_t row_stride = static_cast<std::size_t>(num_pitches);
      for (int t = 0; t < num_frames; ++t) {
        const double t_sec = static_cast<double>(t) * frame_sec;
        if (t_sec >= n.start_sec && t_sec < n.end_sec) {
          clip.frame_targets[static_cast<std::size_t>(t) * row_stride + p_idx] =
              1.0f;
        }
      }
      const int onset_f = std::clamp(
          static_cast<int>(std::llround(n.start_sec / frame_sec)),
          0, num_frames - 1);
      clip.onset_targets[static_cast<std::size_t>(onset_f) * row_stride +
                         p_idx] = 1.0f;
      if (soft_onsets) {
        if (onset_f > 0) {
          float& prev_tgt =
              clip.onset_targets[static_cast<std::size_t>(onset_f - 1) *
                                     row_stride +
                                 p_idx];
          prev_tgt = std::max(prev_tgt, 0.5f);
        }
        if (onset_f + 1 < num_frames) {
          float& next_tgt =
              clip.onset_targets[static_cast<std::size_t>(onset_f + 1) *
                                     row_stride +
                                 p_idx];
          next_tgt = std::max(next_tgt, 0.5f);
        }
      }
    }

    clips.push_back(std::move(clip));
  }

  return clips;
}

std::vector<DatasetClip> GenerateSyntheticDataset(
    const CqtCnnConfig& config, const overtone::spectral::CqtKernelBank& bank,
    const DatasetSpec& spec) {
  return GenerateSyntheticDatasetWithOptions(config, bank, spec, false);
}

EvalMetrics EvaluateDataset(CqtPitchOnsetCnn& model,
                            const std::vector<DatasetClip>& clips,
                            const CqtCnnConfig& config, float frame_pos_weight,
                            float onset_pos_weight) {
  EvalMetrics m;
  double frame_loss_sum = 0.0;
  double onset_loss_sum = 0.0;
  std::size_t elem_count = 0;

  double frame_tp = 0.0, frame_fp = 0.0, frame_fn = 0.0;
  double onset_tp = 0.0, onset_fp = 0.0, onset_fn = 0.0;
  double note_tp = 0.0, note_fp = 0.0, note_fn = 0.0;

  constexpr int kBatch = 32;
  for (const DatasetClip& clip : clips) {
    if (clip.features.empty()) {
      continue;
    }
    const int num_frames = clip.features.num_frames;
    const int num_pitches = clip.features.num_pitches;
    const std::size_t grid_size = static_cast<std::size_t>(num_frames) *
                                  static_cast<std::size_t>(num_pitches);
    if (clip.frame_targets.size() < grid_size ||
        clip.onset_targets.size() < grid_size) {
      continue;
    }

    // Use inference-mode forward pass to skip allocating/overwriting training
    // activation caches while preserving exact probabilities and metrics.
    const CnnPrediction pred = model.PredictClip(clip.features, kBatch);
    for (std::size_t i = 0; i < grid_size; ++i) {
      const float fp = pred.frame_probs[i];
      const float op = pred.onset_probs[i];
      const float fy = clip.frame_targets[i];
      const float oy = clip.onset_targets[i];

      const double fw =
          (fy > 0.5f) ? static_cast<double>(frame_pos_weight) : 1.0;
      const double ow =
          (oy > 0.5f) ? static_cast<double>(onset_pos_weight) : 1.0;
      frame_loss_sum += fw * BceFromProb(static_cast<double>(fp),
                                         static_cast<double>(fy));
      onset_loss_sum += ow * BceFromProb(static_cast<double>(op),
                                         static_cast<double>(oy));
      ++elem_count;

      const bool f_pred = fp >= config.frame_threshold;
      const bool f_true = fy > 0.5f;
      if (f_pred && f_true) {
        frame_tp += 1.0;
      } else if (f_pred) {
        frame_fp += 1.0;
      } else if (f_true) {
        frame_fn += 1.0;
      }

      const bool o_pred = op >= config.onset_threshold;
      const bool o_true = oy > 0.5f;
      if (o_pred && o_true) {
        onset_tp += 1.0;
      } else if (o_pred) {
        onset_fp += 1.0;
      } else if (o_true) {
        onset_fn += 1.0;
      }
    }

    // One-to-one note onset matching with +/-50 ms tolerance on exact MIDI
    // pitch.
    const std::vector<overtone::core::NoteEvent> decoded =
        DecodeNotes(pred, clip.features, config, "other");
    std::vector<bool> ref_matched(clip.notes.size(), false);
    for (const auto& ev : decoded) {
      int best_idx = -1;
      double best_dt = kNoteOnsetToleranceSec + 1.0;
      for (std::size_t ri = 0; ri < clip.notes.size(); ++ri) {
        if (ref_matched[ri] || clip.notes[ri].midi_pitch != ev.midi_pitch) {
          continue;
        }
        const double dt = std::abs(clip.notes[ri].start_sec - ev.start_sec);
        if (dt <= kNoteOnsetToleranceSec && dt < best_dt) {
          best_dt = dt;
          best_idx = static_cast<int>(ri);
        }
      }
      if (best_idx >= 0) {
        ref_matched[static_cast<std::size_t>(best_idx)] = true;
        note_tp += 1.0;
      } else {
        note_fp += 1.0;
      }
    }
    for (bool matched : ref_matched) {
      if (!matched) {
        note_fn += 1.0;
      }
    }
  }

  const double denom = (elem_count > 0) ? static_cast<double>(elem_count) : 1.0;
  m.frame_loss = frame_loss_sum / denom;
  m.onset_loss = onset_loss_sum / denom;

  m.frame_precision = SafeDiv(frame_tp, frame_tp + frame_fp);
  m.frame_recall = SafeDiv(frame_tp, frame_tp + frame_fn);
  m.frame_f1 = ComputeF1(m.frame_precision, m.frame_recall);

  m.onset_precision = SafeDiv(onset_tp, onset_tp + onset_fp);
  m.onset_recall = SafeDiv(onset_tp, onset_tp + onset_fn);
  m.onset_f1 = ComputeF1(m.onset_precision, m.onset_recall);

  m.note_onset_precision = SafeDiv(note_tp, note_tp + note_fp);
  m.note_onset_recall = SafeDiv(note_tp, note_tp + note_fn);
  m.note_onset_f1 = ComputeF1(m.note_onset_precision, m.note_onset_recall);

  return m;
}

}  // namespace overtone::cnn_transcriber
