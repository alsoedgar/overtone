#ifndef OVT_NOTATION_ASCII_TAB_H_
#define OVT_NOTATION_ASCII_TAB_H_


#include <string>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/notation/tab_solver.h"

namespace overtone::notation {

// Formats tablature notes into wrapped multi-staff ASCII tablature.
std::string RenderAsciiTab(
    const std::vector<overtone::core::TabNote>& tab_notes,
    const Tuning& tuning = GuitarStandardTuning(),
    int divisions = 4,
    int beats_per_measure = 4,
    int chars_per_measure = 32);

struct ScrollingTabOptions {
  int start_tick = 0;
  int window_ticks = 32;
  int playhead_tick = -1;  // < 0 hides playhead highlight.
  int max_width_chars = 80;
  bool use_ansi = false;
  bool show_beat_ruler = true;
};

// Renders a single unwrapped horizontal scrolling window clamped to
// max_width_chars with collision-safe fret placement and optional playhead.
std::string RenderScrollingAsciiTab(
    const std::vector<overtone::core::TabNote>& tab_notes,
    const Tuning& tuning,
    int divisions,
    int beats_per_measure,
    const ScrollingTabOptions& options = {});

}  // namespace overtone::notation

#endif  // OVT_NOTATION_ASCII_TAB_H_
