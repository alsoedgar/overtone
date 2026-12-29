#include "overtone/notation/chord_estimator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"

namespace overtone::notation {
namespace {

constexpr int kNumQualities = 12;
constexpr int kNumChordStates = 12 * kNumQualities;
constexpr int kNumStates = 1 + kNumChordStates;  // State 0 is kNone ("N/C").

struct ChordTemplateDef {
  ChordQuality quality;
  const char* suffix;
  std::array<int, 4> intervals;
  int num_intervals;
};

constexpr std::array<ChordTemplateDef, kNumQualities> kChordTemplates = {{
    {ChordQuality::kMajor, "", {0, 4, 7, 0}, 3},
    {ChordQuality::kMinor, "m", {0, 3, 7, 0}, 3},
    {ChordQuality::kDim, "dim", {0, 3, 6, 0}, 3},
    {ChordQuality::kAug, "aug", {0, 4, 8, 0}, 3},
    {ChordQuality::kSus2, "sus2", {0, 2, 7, 0}, 3},
    {ChordQuality::kSus4, "sus4", {0, 5, 7, 0}, 3},
    {ChordQuality::kMaj7, "maj7", {0, 4, 7, 11}, 4},
    {ChordQuality::kDom7, "7", {0, 4, 7, 10}, 4},
    {ChordQuality::kMin7, "m7", {0, 3, 7, 10}, 4},
    {ChordQuality::kHalfDim7, "m7b5", {0, 3, 6, 10}, 4},
    {ChordQuality::kDim7, "dim7", {0, 3, 6, 9}, 4},
    {ChordQuality::kPower5, "5", {0, 7, 0, 0}, 2},
}};

struct NormalizedTemplate {
  std::array<double, 12> zero_mean{};
  double norm = 0.0;
};

std::array<NormalizedTemplate, kNumQualities> BuildNormalizedTemplates() {
  std::array<NormalizedTemplate, kNumQualities> out{};
  for (std::size_t q = 0; q < kChordTemplates.size(); ++q) {
    const auto& def = kChordTemplates[q];
    std::array<double, 12> raw{};
    for (int i = 0; i < def.num_intervals; ++i) {
      raw[static_cast<std::size_t>(
          def.intervals[static_cast<std::size_t>(i)])] = 1.0;
    }
    const double mean =
        static_cast<double>(def.num_intervals) / 12.0;
    double sum_sq = 0.0;
    for (int pc = 0; pc < 12; ++pc) {
      const double d = raw[static_cast<std::size_t>(pc)] - mean;
      out[q].zero_mean[static_cast<std::size_t>(pc)] = d;
      sum_sq += d * d;
    }
    out[q].norm = std::sqrt(sum_sq);
  }
  return out;
}

const std::array<NormalizedTemplate, kNumQualities>& GetNormalizedTemplates() {
  static const auto kTemplates = BuildNormalizedTemplates();
  return kTemplates;
}

bool TemplateContainsPitchClass(std::size_t q_idx, int root, int pc) {
  const auto& def = kChordTemplates[q_idx];
  const int rel = (pc - root + 12) % 12;
  for (int i = 0; i < def.num_intervals; ++i) {
    if (def.intervals[static_cast<std::size_t>(i)] == rel) return true;
  }
  return false;
}

std::vector<int> BuildChordPitchClasses(std::size_t q_idx, int root) {
  const auto& def = kChordTemplates[q_idx];
  std::vector<int> pcs;
  pcs.reserve(static_cast<std::size_t>(def.num_intervals));
  for (int i = 0; i < def.num_intervals; ++i) {
    pcs.push_back((root + def.intervals[static_cast<std::size_t>(i)]) % 12);
  }
  return pcs;
}

std::string FormatChordSymbol(int root_pc, std::size_t q_idx, int bass_pc) {
  std::string sym = overtone::core::PitchClassName(root_pc, false);
  sym += kChordTemplates[q_idx].suffix;
  if (bass_pc >= 0 && bass_pc != root_pc) {
    sym.push_back('/');
    sym += overtone::core::PitchClassName(bass_pc, false);
  }
  return sym;
}

ChordEvent MakeNoChordEvent(double start_sec = 0.0, double end_sec = 0.0,
                            float confidence = 0.0f) {
  ChordEvent ev;
  ev.start_sec = start_sec;
  ev.end_sec = end_sec;
  ev.root_pitch_class = -1;
  ev.bass_pitch_class = -1;
  ev.quality = ChordQuality::kNone;
  ev.symbol = "N/C";
  ev.confidence = confidence;
  return ev;
}

struct StateScores {
  std::array<double, kNumStates> raw_corr{};
  std::array<double, kNumStates> emission{};
  bool is_silent = true;
};

StateScores ScoreChromaAllStates(const std::array<double, 12>& chroma,
                                 int bass_pc, float min_confidence) {
  StateScores res;
  const float threshold = std::clamp(min_confidence, 0.0f, 1.0f);
  res.emission[0] = static_cast<double>(threshold);

  std::array<double, 12> clean{};
  double sum = 0.0;
  for (int i = 0; i < 12; ++i) {
    const double v = chroma[static_cast<std::size_t>(i)];
    clean[static_cast<std::size_t>(i)] =
        (std::isfinite(v) && v > 0.0) ? v : 0.0;
    sum += clean[static_cast<std::size_t>(i)];
  }
  if (sum <= 1e-12) return res;

  const double mean = sum / 12.0;
  double var = 0.0;
  for (int i = 0; i < 12; ++i) {
    const double d = clean[static_cast<std::size_t>(i)] - mean;
    var += d * d;
  }
  const double norm_x = std::sqrt(var);
  // Uniform pitch-class energy carries no harmonic information.
  if (norm_x <= 1e-12) return res;

  res.is_silent = false;
  const int norm_bass =
      (bass_pc >= 0) ? overtone::core::MidiToPitchClass(bass_pc) : -1;
  const auto& templates = GetNormalizedTemplates();

  for (int q = 0; q < kNumQualities; ++q) {
    const auto q_idx = static_cast<std::size_t>(q);
    const auto& tmpl = templates[q_idx];
    for (int root = 0; root < 12; ++root) {
      double dot = 0.0;
      for (int pc = 0; pc < 12; ++pc) {
        const double dx = clean[static_cast<std::size_t>(pc)] - mean;
        const int rel = (pc - root + 12) % 12;
        dot += dx * tmpl.zero_mean[static_cast<std::size_t>(rel)];
      }
      const double corr = dot / (norm_x * tmpl.norm);
      double adj = corr;
      if (norm_bass >= 0) {
        if (norm_bass == root) {
          adj += 0.08;
        } else if (TemplateContainsPitchClass(q_idx, root, norm_bass)) {
          adj += 0.03;
        } else {
          adj -= 0.04;
        }
      }
      const std::size_t state =
          static_cast<std::size_t>(1 + q * 12 + root);
      res.raw_corr[state] = corr;
      res.emission[state] = adj;
    }
  }
  return res;
}

ChordEvent BuildChordEventFromState(int state, double raw_corr,
                                    double start_sec, double end_sec,
                                    int bass_pc, bool trust_bass_only_if_tone) {
  if (state <= 0 || state >= kNumStates) {
    return MakeNoChordEvent(
        start_sec, end_sec,
        std::clamp(static_cast<float>(raw_corr), 0.0f, 1.0f));
  }
  const int idx = state - 1;
  const auto q_idx = static_cast<std::size_t>(idx / 12);
  const int root = idx % 12;
  int resolved_bass =
      (bass_pc >= 0) ? overtone::core::MidiToPitchClass(bass_pc) : root;
  if (trust_bass_only_if_tone &&
      !TemplateContainsPitchClass(q_idx, root, resolved_bass)) {
    resolved_bass = root;
  }

  ChordEvent ev;
  ev.start_sec = start_sec;
  ev.end_sec = end_sec;
  ev.root_pitch_class = root;
  ev.bass_pitch_class = resolved_bass;
  ev.quality = kChordTemplates[q_idx].quality;
  ev.symbol = FormatChordSymbol(root, q_idx, resolved_bass);
  ev.confidence = std::clamp(static_cast<float>(raw_corr), 0.0f, 1.0f);
  ev.pitch_classes = BuildChordPitchClasses(q_idx, root);
  return ev;
}

struct Segment {
  double start_sec = 0.0;
  double end_sec = 0.0;
};

std::vector<Segment> BuildSegments(const overtone::core::BeatGrid& grid,
                                   double total_duration_sec,
                                   int beats_per_chord) {
  std::vector<Segment> segments;
  if (total_duration_sec <= 1e-6) return segments;

  const int bpc = std::max(1, beats_per_chord);
  const double fallback_bpm =
      (std::isfinite(grid.bpm) && grid.bpm > 1e-3) ? grid.bpm : 120.0;
  const double fallback_beat_sec = 60.0 / fallback_bpm;

  std::vector<double> beats;
  beats.reserve(grid.beats_sec.size() + 2);
  for (double t : grid.beats_sec) {
    if (std::isfinite(t) && t >= 0.0) beats.push_back(t);
  }
  std::sort(beats.begin(), beats.end());
  beats.erase(std::unique(beats.begin(), beats.end(),
                          [](double a, double b) {
                            return std::abs(a - b) < 1e-6;
                          }),
              beats.end());

  if (beats.empty()) {
    for (double t = 0.0; t < total_duration_sec - 1e-6;
         t += fallback_beat_sec) {
      beats.push_back(t);
    }
    // Include the tail even when the recording ends before a full beat.
    beats.push_back(total_duration_sec);
  } else {
    // Cover leading audio before the first detected beat when significant.
    if (beats.front() > 0.05) {
      beats.insert(beats.begin(), 0.0);
    }
    double step = fallback_beat_sec;
    if (beats.size() >= 2) {
      std::vector<double> diffs;
      diffs.reserve(beats.size() - 1);
      for (std::size_t i = 1; i < beats.size(); ++i) {
        const double d = beats[i] - beats[i - 1];
        if (d > 1e-3) diffs.push_back(d);
      }
      if (!diffs.empty()) {
        std::nth_element(
            diffs.begin(),
            diffs.begin() + static_cast<std::ptrdiff_t>(diffs.size() / 2),
            diffs.end());
        step = diffs[diffs.size() / 2];
      }
    }
    while (beats.back() < total_duration_sec - 1e-4) {
      beats.push_back(beats.back() + step);
    }
  }

  for (std::size_t i = 0; i + 1 < beats.size();
       i += static_cast<std::size_t>(bpc)) {
    const double seg_start = beats[i];
    if (seg_start >= total_duration_sec - 1e-6) break;
    const std::size_t end_idx =
        std::min(beats.size() - 1, i + static_cast<std::size_t>(bpc));
    const double seg_end = std::min(beats[end_idx], total_duration_sec);
    if (seg_end > seg_start + 1e-6) {
      segments.push_back({seg_start, seg_end});
    }
  }
  return segments;
}

std::vector<ChordEvent> RunViterbiAndMerge(
    const std::vector<Segment>& segments,
    const std::vector<std::array<double, 12>>& chromas,
    const std::vector<int>& bass_pcs,
    const ChordEstimatorConfig& config,
    bool trust_bass_only_if_tone) {
  const std::size_t n = segments.size();
  if (n == 0) return {};

  const double penalty =
      std::max(0.0, static_cast<double>(config.transition_penalty));
  const float min_conf = std::clamp(config.min_confidence, 0.0f, 1.0f);

  std::vector<std::array<int, kNumStates>> backptr(n);
  std::array<double, kNumStates> dp{};
  std::vector<std::array<double, kNumStates>> all_raw(n);

  for (std::size_t t = 0; t < n; ++t) {
    const StateScores scores =
        ScoreChromaAllStates(chromas[t], bass_pcs[t], min_conf);
    all_raw[t] = scores.raw_corr;

    if (t == 0) {
      dp = scores.emission;
      backptr[t].fill(0);
      continue;
    }

    int best_prev = 0;
    double best_prev_val = dp[0];
    for (int p = 1; p < kNumStates; ++p) {
      const double v = dp[static_cast<std::size_t>(p)];
      if (v > best_prev_val) {
        best_prev_val = v;
        best_prev = p;
      }
    }

    std::array<double, kNumStates> next{};
    for (int s = 0; s < kNumStates; ++s) {
      const auto su = static_cast<std::size_t>(s);
      const double stay = dp[su];
      const double switch_val = best_prev_val - penalty;
      if (stay >= switch_val) {
        next[su] = stay + scores.emission[su];
        backptr[t][su] = s;
      } else {
        next[su] = switch_val + scores.emission[su];
        backptr[t][su] = best_prev;
      }
    }
    dp = next;
  }

  std::vector<int> path(n, 0);
  int best_last = 0;
  double best_last_val = dp[0];
  for (int s = 1; s < kNumStates; ++s) {
    const double v = dp[static_cast<std::size_t>(s)];
    if (v > best_last_val) {
      best_last_val = v;
      best_last = s;
    }
  }
  path[n - 1] = best_last;
  for (std::size_t t = n - 1; t > 0; --t) {
    path[t - 1] = backptr[t][static_cast<std::size_t>(path[t])];
  }

  std::vector<ChordEvent> raw_events;
  raw_events.reserve(n);
  for (std::size_t t = 0; t < n; ++t) {
    const int s = path[t];
    const double raw_r = all_raw[t][static_cast<std::size_t>(s)];
    if (s == 0 || raw_r < static_cast<double>(min_conf)) {
      raw_events.push_back(MakeNoChordEvent(
          segments[t].start_sec, segments[t].end_sec,
          s == 0 ? 0.0f : std::clamp(static_cast<float>(raw_r), 0.0f, 1.0f)));
    } else {
      raw_events.push_back(BuildChordEventFromState(
          s, raw_r, segments[t].start_sec, segments[t].end_sec, bass_pcs[t],
          trust_bass_only_if_tone));
    }
  }

  std::vector<ChordEvent> merged;
  for (const auto& ev : raw_events) {
    if (!merged.empty() && merged.back().quality == ev.quality &&
        merged.back().root_pitch_class == ev.root_pitch_class &&
        merged.back().bass_pitch_class == ev.bass_pitch_class &&
        merged.back().symbol == ev.symbol) {
      const double d_prev =
          std::max(0.0, merged.back().end_sec - merged.back().start_sec);
      const double d_cur = std::max(0.0, ev.end_sec - ev.start_sec);
      const double d_sum = d_prev + d_cur;
      if (d_sum > 1e-9) {
        merged.back().confidence = static_cast<float>(
            (static_cast<double>(merged.back().confidence) * d_prev +
             static_cast<double>(ev.confidence) * d_cur) /
            d_sum);
      }
      merged.back().end_sec = ev.end_sec;
    } else {
      merged.push_back(ev);
    }
  }
  return merged;
}

}  // namespace

ChordEvent EstimateChordFromPitchClasses(
    const std::array<double, 12>& chroma, int bass_pitch_class,
    float min_confidence) {
  const StateScores scores =
      ScoreChromaAllStates(chroma, bass_pitch_class, min_confidence);
  if (scores.is_silent) {
    return MakeNoChordEvent(0.0, 0.0, 0.0f);
  }

  int best_state = 0;
  double best_adj = -std::numeric_limits<double>::infinity();
  for (int s = 1; s < kNumStates; ++s) {
    const double adj = scores.emission[static_cast<std::size_t>(s)];
    if (adj > best_adj) {
      best_adj = adj;
      best_state = s;
    }
  }
  if (best_state <= 0) {
    return MakeNoChordEvent(0.0, 0.0, 0.0f);
  }

  const double raw_r = scores.raw_corr[static_cast<std::size_t>(best_state)];
  const float threshold = std::clamp(min_confidence, 0.0f, 1.0f);
  if (raw_r < static_cast<double>(threshold)) {
    return MakeNoChordEvent(
        0.0, 0.0, std::clamp(static_cast<float>(raw_r), 0.0f, 1.0f));
  }

  return BuildChordEventFromState(best_state, raw_r, 0.0, 0.0,
                                  bass_pitch_class, false);
}

std::vector<ChordEvent> EstimateChords(
    const std::vector<overtone::core::NoteEvent>& notes,
    const overtone::core::BeatGrid& grid,
    const ChordEstimatorConfig& config) {
  if (notes.empty()) return {};

  double max_end = 0.0;
  for (const auto& note : notes) {
    if (std::isfinite(note.end_sec)) {
      max_end = std::max(max_end, note.end_sec);
    }
  }
  const auto segments = BuildSegments(grid, max_end, config.beats_per_chord);
  if (segments.empty()) return {};

  std::vector<std::array<double, 12>> chromas(segments.size());
  std::vector<int> bass_pcs(segments.size(), -1);

  for (std::size_t t = 0; t < segments.size(); ++t) {
    const double seg_start = segments[t].start_sec;
    const double seg_end = segments[t].end_sec;
    const double seg_dur = std::max(0.0, seg_end - seg_start);
    const double min_bass_overlap = 0.25 * seg_dur;
    int lowest_midi = std::numeric_limits<int>::max();
    int lowest_any_midi = std::numeric_limits<int>::max();

    for (const auto& note : notes) {
      const double overlap_start = std::max(seg_start, note.start_sec);
      const double overlap_end = std::min(seg_end, note.end_sec);
      const double overlap = overlap_end - overlap_start;
      if (overlap <= 1e-6) continue;

      const double weight =
          overlap * static_cast<double>(std::max(0.0f, note.velocity)) *
          static_cast<double>(std::max(0.0f, note.confidence));
      if (weight <= 0.0) continue;

      const int pc = overtone::core::MidiToPitchClass(note.midi_pitch);
      chromas[t][static_cast<std::size_t>(pc)] += weight;
      if (note.midi_pitch < lowest_any_midi) {
        lowest_any_midi = note.midi_pitch;
      }
      // Require sufficient segment overlap before letting a low sustain tail
      // dictate a slash-chord bass pitch class.
      if (overlap >= min_bass_overlap && note.midi_pitch < lowest_midi) {
        lowest_midi = note.midi_pitch;
      }
    }
    if (lowest_midi != std::numeric_limits<int>::max()) {
      bass_pcs[t] = overtone::core::MidiToPitchClass(lowest_midi);
    } else if (lowest_any_midi != std::numeric_limits<int>::max()) {
      // No note met the slash-bass overlap threshold; avoid forcing a stray
      // tail into the bass by leaving bass unspecified unless sustained.
      bass_pcs[t] = -1;
    }
  }

  return RunViterbiAndMerge(segments, chromas, bass_pcs, config, false);
}

std::vector<ChordEvent> EstimateChordsFromAudio(
    const overtone::core::AudioBuffer& audio,
    const overtone::core::BeatGrid& grid,
    const ChordEstimatorConfig& config) {
  if (audio.empty() || audio.sample_rate <= 0) return {};

  const double ref_hz =
      (std::isfinite(config.reference_a4_hz) && config.reference_a4_hz > 0.0)
          ? config.reference_a4_hz
          : 440.0;
  const auto segments =
      BuildSegments(grid, audio.duration_sec(), config.beats_per_chord);
  if (segments.empty()) return {};

  const int fft_size = (audio.sample_rate > 24000) ? 8192 : 4096;
  const int hop_size = fft_size / 4;
  constexpr double kMinHz = 60.0;
  constexpr double kMaxHz = 4200.0;
  constexpr int kMinMidi = 36;
  constexpr int kMaxMidi = 95;
  constexpr int kBassMaxMidi = 64;
  constexpr int kNumMidi = kMaxMidi - kMinMidi + 1;

  const overtone::core::Spectrogram spec = overtone::core::Stft(
      audio, fft_size, hop_size, overtone::core::WindowType::kHann);
  if (spec.num_frames <= 0 || spec.num_bins <= 1) return {};

  const double bin_hz = static_cast<double>(spec.sample_rate) /
                        static_cast<double>(spec.fft_size);
  const int b_min =
      std::max(1, static_cast<int>(std::floor(kMinHz / bin_hz)));
  const int b_max =
      std::min(spec.num_bins - 1, static_cast<int>(std::ceil(kMaxHz / bin_hz)));
  const double half_win_sec =
      0.5 * static_cast<double>(spec.fft_size) /
      static_cast<double>(spec.sample_rate);

  // Assign each STFT frame to its enclosing segment by window-center timestamp.
  std::vector<std::vector<int>> seg_frames(segments.size());
  for (int f = 0; f < spec.num_frames; ++f) {
    const double center_sec = spec.FrameToSec(f) + half_win_sec;
    auto it = std::upper_bound(
        segments.begin(), segments.end(), center_sec,
        [](double t, const Segment& seg) { return t < seg.end_sec; });
    if (it != segments.end() && center_sec >= it->start_sec) {
      seg_frames[static_cast<std::size_t>(it - segments.begin())].push_back(f);
    }
  }

  std::vector<std::array<double, 12>> chromas(segments.size());
  std::vector<int> bass_pcs(segments.size(), -1);
  std::vector<double> bin_mag_sum(static_cast<std::size_t>(spec.num_bins), 0.0);

  for (std::size_t t = 0; t < segments.size(); ++t) {
    std::vector<int> frames = seg_frames[t];
    if (frames.empty()) {
      const double mid = 0.5 * (segments[t].start_sec + segments[t].end_sec);
      const int nearest = std::clamp(
          static_cast<int>(std::llround(
              (mid - half_win_sec) * static_cast<double>(spec.sample_rate) /
              static_cast<double>(spec.hop_size))),
          0, spec.num_frames - 1);
      frames.push_back(nearest);
    }

    std::fill(bin_mag_sum.begin() + b_min, bin_mag_sum.begin() + b_max + 1,
              0.0);
    for (int f : frames) {
      const std::size_t row =
          static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
      for (int b = b_min; b <= b_max; ++b) {
        bin_mag_sum[static_cast<std::size_t>(b)] += static_cast<double>(
            std::abs(spec.data[row + static_cast<std::size_t>(b)]));
      }
    }

    std::array<double, kNumMidi> midi_energy{};
    for (int b = b_min; b <= b_max; ++b) {
      const double cur = bin_mag_sum[static_cast<std::size_t>(b)];
      const double prev =
          (b > 0) ? bin_mag_sum[static_cast<std::size_t>(b - 1)] : 0.0;
      const double next = (b + 1 < spec.num_bins)
                              ? bin_mag_sum[static_cast<std::size_t>(b + 1)]
                              : 0.0;
      if (cur <= 1e-12 || cur < prev || cur <= next) continue;

      double delta = 0.0;
      const double denom = prev - 2.0 * cur + next;
      if (std::abs(denom) > 1e-12) {
        delta = std::clamp(0.5 * (prev - next) / denom, -0.5, 0.5);
      }
      const double hz = (static_cast<double>(b) + delta) * bin_hz;
      if (hz < kMinHz || hz > kMaxHz) continue;
      const double midi_f = 69.0 + 12.0 * std::log2(hz / ref_hz);
      const int midi = static_cast<int>(std::llround(midi_f));
      if (midi < kMinMidi || midi > kMaxMidi) continue;
      const double detune = midi_f - static_cast<double>(midi);
      const double tuning_w =
          std::exp(-0.5 * (detune / 0.35) * (detune / 0.35));
      // Mild sqrt compression keeps loud fundamentals from masking chord
      // thirds/sevenths while avoiding amplification of low-level noise.
      const double compressed = std::sqrt(std::max(0.0, cur));
      midi_energy[static_cast<std::size_t>(midi - kMinMidi)] +=
          compressed * tuning_w;
    }

    // Lightly attenuate 2nd (+12) and 3rd (+19) harmonic overtone bleed from
    // stronger lower notes before folding into pitch-class chroma.
    std::array<double, kNumMidi> clean_energy = midi_energy;
    for (int i = 0; i < kNumMidi; ++i) {
      const auto ui = static_cast<std::size_t>(i);
      double bleed = 0.0;
      if (i >= 12) bleed += 0.15 * midi_energy[ui - 12];
      if (i >= 19) bleed += 0.10 * midi_energy[ui - 19];
      clean_energy[ui] = std::max(0.0, midi_energy[ui] - bleed);
    }

    // Weight low bass region separately for clearer root/bass estimation.
    std::array<double, 12> bass_chroma{};
    double total_bass_energy = 0.0;
    double max_low_energy = 0.0;
    for (int i = 0; i < kNumMidi; ++i) {
      const auto ui = static_cast<std::size_t>(i);
      const double e = clean_energy[ui];
      if (e <= 0.0) continue;
      const int midi = kMinMidi + i;
      const int pc = overtone::core::MidiToPitchClass(midi);
      chromas[t][static_cast<std::size_t>(pc)] += e;
      if (midi <= kBassMaxMidi) {
        const double bass_w = (midi < 55) ? 1.25 : 1.0;
        const double be = e * bass_w;
        bass_chroma[static_cast<std::size_t>(pc)] += be;
        total_bass_energy += be;
        max_low_energy = std::max(max_low_energy, midi_energy[ui]);
      }
    }

    if (max_low_energy > 1e-12 && total_bass_energy > 1e-12) {
      const double bass_floor = 0.55 * max_low_energy;
      int candidate_pc = -1;
      for (int midi = kMinMidi; midi <= kBassMaxMidi; ++midi) {
        if (midi_energy[static_cast<std::size_t>(midi - kMinMidi)] >=
            bass_floor) {
          candidate_pc = overtone::core::MidiToPitchClass(midi);
          break;
        }
      }
      if (candidate_pc >= 0 &&
          bass_chroma[static_cast<std::size_t>(candidate_pc)] > 0.0) {
        bass_pcs[t] = candidate_pc;
      } else {
        const auto best_it =
            std::max_element(bass_chroma.begin(), bass_chroma.end());
        bass_pcs[t] = static_cast<int>(best_it - bass_chroma.begin());
      }
    }
  }

  return RunViterbiAndMerge(segments, chromas, bass_pcs, config, true);
}

}  // namespace overtone::notation
