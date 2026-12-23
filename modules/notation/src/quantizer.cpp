#include "overtone/notation/quantizer.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace overtone::notation {
namespace {

double SecToBeat(double time_sec, const std::vector<double>& beats_sec,
                 double bpm) {
  const double beat_dur = 60.0 / bpm;
  if (beats_sec.empty()) return time_sec / beat_dur;
  if (beats_sec.size() == 1 || time_sec <= beats_sec.front()) {
    return (time_sec - beats_sec.front()) / beat_dur;
  }
  if (time_sec >= beats_sec.back()) {
    return static_cast<double>(beats_sec.size() - 1) +
           (time_sec - beats_sec.back()) / beat_dur;
  }

  const auto it =
      std::upper_bound(beats_sec.begin(), beats_sec.end(), time_sec);
  const std::size_t i =
      static_cast<std::size_t>(std::distance(beats_sec.begin(), it) - 1);
  const double seg = beats_sec[i + 1] - beats_sec[i];
  if (seg <= 1e-9) return static_cast<double>(i);
  return static_cast<double>(i) + (time_sec - beats_sec[i]) / seg;
}

}  // namespace

QuantizedScore QuantizeNotes(
    const std::vector<overtone::core::NoteEvent>& notes,
    const overtone::core::BeatGrid& grid,
    const overtone::core::KeySignature& key,
    const QuantizeConfig& config) {
  QuantizedScore score;
  score.key = key;
  score.time_signature.numerator = std::max(1, grid.time_signature.numerator);
  score.time_signature.denominator =
      std::max(1, grid.time_signature.denominator);
  score.bpm = (std::isfinite(grid.bpm) && grid.bpm > 0.0) ? grid.bpm : 120.0;
  score.divisions = std::max(1, config.divisions);

  if (notes.empty()) return score;

  const int min_dur = std::max(1, config.min_duration_ticks);
  const int ticks_per_measure = std::max(
      1, static_cast<int>(std::llround(
             static_cast<double>(score.time_signature.numerator) * 4.0 *
             static_cast<double>(score.divisions) /
             static_cast<double>(score.time_signature.denominator))));

  std::vector<double> sorted_beats;
  sorted_beats.reserve(grid.beats_sec.size());
  for (double t : grid.beats_sec) {
    if (std::isfinite(t)) sorted_beats.push_back(t);
  }
  std::sort(sorted_beats.begin(), sorted_beats.end());

  auto ensure_measure = [&](int measure_idx) -> QuantizedMeasure& {
    while (static_cast<int>(score.measures.size()) <= measure_idx) {
      QuantizedMeasure m;
      m.number = static_cast<int>(score.measures.size()) + 1;
      score.measures.push_back(std::move(m));
    }
    return score.measures[static_cast<std::size_t>(measure_idx)];
  };

  for (const auto& note : notes) {
    if (!std::isfinite(note.start_sec) || !std::isfinite(note.end_sec))
      continue;
    const double start_beat =
        SecToBeat(note.start_sec, sorted_beats, score.bpm);
    const double end_beat = SecToBeat(note.end_sec, sorted_beats, score.bpm);

    const int raw_start = static_cast<int>(
        std::llround(start_beat * static_cast<double>(score.divisions)));
    const int raw_end = static_cast<int>(
        std::llround(end_beat * static_cast<double>(score.divisions)));
    const int start_tick = std::max(0, raw_start);
    const int clamped_end = std::max(start_tick, raw_end);
    int remaining = std::max(min_dur, clamped_end - start_tick);

    int cur_tick = start_tick;
    while (remaining > 0) {
      const int measure_idx = cur_tick / ticks_per_measure;
      const int measure_end = (measure_idx + 1) * ticks_per_measure;
      const int seg_dur = std::min(remaining, measure_end - cur_tick);

      QuantizedNote qn;
      qn.midi_pitch = note.midi_pitch;
      qn.start_tick = cur_tick;
      qn.duration_ticks = seg_dur;
      qn.velocity = std::clamp(note.velocity, 0.0f, 1.0f);
      qn.tie_stop = (cur_tick > start_tick);
      qn.tie_start = (seg_dur < remaining);
      ensure_measure(measure_idx).notes.push_back(qn);

      cur_tick += seg_dur;
      remaining -= seg_dur;
    }
  }

  for (auto& measure : score.measures) {
    auto& mnotes = measure.notes;
    std::sort(mnotes.begin(), mnotes.end(),
              [](const QuantizedNote& a, const QuantizedNote& b) {
                if (a.start_tick != b.start_tick) {
                  return a.start_tick < b.start_tick;
                }
                return a.midi_pitch < b.midi_pitch;
              });

    // Deduplicate identical (start_tick, midi_pitch) entries within a measure.
    std::vector<QuantizedNote> deduped;
    deduped.reserve(mnotes.size());
    for (const auto& qn : mnotes) {
      if (!deduped.empty() &&
          deduped.back().start_tick == qn.start_tick &&
          deduped.back().midi_pitch == qn.midi_pitch) {
        auto& prev = deduped.back();
        prev.duration_ticks = std::max(prev.duration_ticks, qn.duration_ticks);
        prev.velocity = std::max(prev.velocity, qn.velocity);
        prev.tie_start = prev.tie_start || qn.tie_start;
        prev.tie_stop = prev.tie_stop || qn.tie_stop;
      } else {
        deduped.push_back(qn);
      }
    }
    mnotes = std::move(deduped);

    for (std::size_t i = 0; i < mnotes.size(); ++i) {
      mnotes[i].is_chord =
          (i > 0 && mnotes[i].start_tick == mnotes[i - 1].start_tick);
    }
  }

  return score;
}

}  // namespace overtone::notation
