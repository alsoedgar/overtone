#ifndef OVT_NOTATION_QUANTIZER_H_
#define OVT_NOTATION_QUANTIZER_H_


#include <vector>

#include "overtone/core/types.h"

namespace overtone::notation {

struct QuantizeConfig {
  int divisions = 4;  // Ticks per quarter note (4=16th, 12=16th+triplets).
  int min_duration_ticks = 1;
};

struct QuantizedNote {
  int midi_pitch = 60;
  int start_tick = 0;  // Global tick offset from the start of measure 1.
  int duration_ticks = 1;
  float velocity = 0.8f;
  bool tie_start = false;
  bool tie_stop = false;
  bool is_chord = false;  // True for 2nd+ simultaneous notes at start_tick.
};

struct QuantizedMeasure {
  int number = 1;  // 1-based measure index.
  std::vector<QuantizedNote> notes;
};

struct QuantizedScore {
  overtone::core::KeySignature key;
  overtone::core::TimeSignature time_signature{};
  double bpm = 120.0;
  int divisions = 4;
  std::vector<QuantizedMeasure> measures;
};

// Maps note timestamps to beat time via piecewise-linear interpolation over
// grid.beats_sec (extrapolating using grid.bpm), snaps to the tick grid, splits
// notes crossing barlines into tied segments, and flags chord tones.
QuantizedScore QuantizeNotes(
    const std::vector<overtone::core::NoteEvent>& notes,
    const overtone::core::BeatGrid& grid,
    const overtone::core::KeySignature& key = {},
    const QuantizeConfig& config = {});

}  // namespace overtone::notation

#endif  // OVT_NOTATION_QUANTIZER_H_
