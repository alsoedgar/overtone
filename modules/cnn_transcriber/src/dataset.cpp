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
};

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
      const double w =
          n.exponential_decay
              ? std::pow(n.decay_param, static_cast<double>(h - 1))
              : (1.0 / std::pow(static_cast<double>(h), n.decay_param));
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

    for (std::size_t i = 0; i < len; ++i) {
      const double t =
          static_cast<double>(i) / static_cast<double>(sample_rate);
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
      for (std::size_t h_idx = 0; h_idx < weights.size(); ++h_idx) {
        const double fh = f_hz * static_cast<double>(h_idx + 1);
        v += weights[h_idx] * std::sin(kTwoPi * fh * t + phases[h_idx]);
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
  std::uniform_int_distribution<int> harm_dist(1, 6);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> pow_dist(0.85, 1.85);
  std::uniform_real_distribution<double> exp_dist(0.38, 0.78);
  std::uniform_real_distribution<double> atk_dist(0.005, 0.028);
  std::uniform_real_distribution<double> dec_dist(0.025, 0.12);
  std::uniform_real_distribution<double> sus_dist(0.45, 1.0);
  std::uniform_real_distribution<double> rel_dist(0.015, 0.055);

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
    r.num_harmonics = harm_dist(rng);
    r.exponential_decay = unit(rng) < 0.45;
    r.decay_param = r.exponential_decay ? exp_dist(rng) : pow_dist(rng);
    r.attack_sec = atk_dist(rng);
    r.decay_sec = dec_dist(rng);
    r.sustain_level = (unit(rng) < 0.35) ? 1.0 : sus_dist(rng);
    r.release_sec = rel_dist(rng);
    r.random_phase = unit(rng) < 0.5;
  }
  return r;
}

double SafeDiv(double num, double den) {
  return (den > 0.0) ? (num / den) : 0.0;
}

double ComputeF1(double p, double r) {
  return (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
}

double BceScalar(double z, double y) {
  return std::max(z, 0.0) - z * y + std::log1p(std::exp(-std::abs(z)));
}

}  // namespace

std::vector<DatasetClip> GenerateSyntheticDataset(
    const CqtCnnConfig& config, const overtone::spectral::CqtKernelBank& bank,
    const DatasetSpec& spec) {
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
    if (!synth_like && unit(rng) < 0.8) {
      audio = overtone::core::AddWhiteNoiseSnr(
          audio, snr_dist(rng),
          spec.seed + static_cast<std::uint32_t>(ci * 97 + 13));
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
      for (int t = 0; t < num_frames; ++t) {
        const double t_sec = static_cast<double>(t) * frame_sec;
        if (t_sec >= n.start_sec && t_sec < n.end_sec) {
          clip.frame_targets[static_cast<std::size_t>(t) *
                                 static_cast<std::size_t>(num_pitches) +
                             static_cast<std::size_t>(p)] = 1.0f;
        }
      }
      const int onset_f = std::clamp(
          static_cast<int>(std::llround(n.start_sec / frame_sec)),
          0, num_frames - 1);
      clip.onset_targets[static_cast<std::size_t>(onset_f) *
                             static_cast<std::size_t>(num_pitches) +
                         static_cast<std::size_t>(p)] = 1.0f;
    }

    clips.push_back(std::move(clip));
  }

  return clips;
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

  for (const DatasetClip& clip : clips) {
    if (clip.features.empty()) {
      continue;
    }
    const int num_frames = clip.features.num_frames;
    const int num_pitches = clip.features.num_pitches;

    CnnPrediction pred;
    pred.num_frames = num_frames;
    pred.num_pitches = num_pitches;
    pred.frame_probs.assign(clip.frame_targets.size(), 0.0f);
    pred.onset_probs.assign(clip.onset_targets.size(), 0.0f);

    constexpr int kBatch = 32;
    std::vector<int> indices;
    indices.reserve(kBatch);
    for (int start = 0; start < num_frames; start += kBatch) {
      const int end = std::min(num_frames, start + kBatch);
      indices.clear();
      for (int t = start; t < end; ++t) {
        indices.push_back(t);
      }
      const overtone::ml::Tensor x =
          BuildContextBatch(clip.features, indices, config.context_frames);
      const CnnLogits logits = model.Forward(x);

      for (int bi = 0; bi < end - start; ++bi) {
        const int t = start + bi;
        const std::size_t row =
            static_cast<std::size_t>(t) * static_cast<std::size_t>(num_pitches);
        for (int p = 0; p < num_pitches; ++p) {
          const float fz = logits.frame_logits.at(bi, p, 0, 0);
          const float oz = logits.onset_logits.at(bi, p, 0, 0);
          const float fy = clip.frame_targets[row + p];
          const float oy = clip.onset_targets[row + p];

          const float fp = Sigmoid(fz);
          const float op = Sigmoid(oz);
          pred.frame_probs[row + p] = fp;
          pred.onset_probs[row + p] = op;

          const double fw =
              (fy > 0.5f) ? static_cast<double>(frame_pos_weight) : 1.0;
          const double ow =
              (oy > 0.5f) ? static_cast<double>(onset_pos_weight) : 1.0;
          frame_loss_sum += fw * BceScalar(fz, fy);
          onset_loss_sum += ow * BceScalar(oz, oy);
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
