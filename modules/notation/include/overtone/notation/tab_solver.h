#ifndef OVT_NOTATION_TAB_SOLVER_H_
#define OVT_NOTATION_TAB_SOLVER_H_


#include <cstddef>
#include <string>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/notation/quantizer.h"

namespace overtone::notation {

struct Tuning {
  std::string name;
  // MusicXML 4.0 convention: open_midi[0] is string 1 (highest-pitched).
  std::vector<int> open_midi;
  int max_fret = 24;
};

Tuning GuitarStandardTuning();
Tuning GuitarDropDTuning();
Tuning BassStandardTuning();
Tuning UkuleleStandardTuning();

struct TabSolverConfig {
  double fret_span_weight = 4.2;
  double comfort_span = 4.0;
  double stretch_penalty = 15.0;
  double shift_weight = 2.4;
  double string_skip_weight = 1.0;
  double high_fret_weight = 0.55;
  double open_string_bonus = -1.2;
  std::size_t max_states_per_step = 128;
};

// Assigns playable (string, fret) positions across onset-grouped score events
// using Viterbi dynamic programming. Simultaneous notes never share a string.
// Out-of-range pitches are octave-folded by the fewest octaves needed to fit
// within [min(open_midi), max(open_midi) + max_fret], preserving pitch class;
// TabNote::midi_pitch always equals open_midi[string_number - 1] + fret.
// Notes are skipped only if the tuning has no playable positions at all.
std::vector<overtone::core::TabNote> SolveTablature(
    const QuantizedScore& score,
    const Tuning& tuning = GuitarStandardTuning(),
    const TabSolverConfig& config = {});

}  // namespace overtone::notation

#endif  // OVT_NOTATION_TAB_SOLVER_H_
