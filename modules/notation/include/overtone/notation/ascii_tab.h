#ifndef OVT_NOTATION_ASCII_TAB_H_
#define OVT_NOTATION_ASCII_TAB_H_

#include "overtone/core/types.h"
#include "overtone/notation/tab_solver.h"

#include <string>
#include <vector>

namespace overtone::notation {

// Formats tablature notes into wrapped multi-staff ASCII tablature.
std::string RenderAsciiTab(
    const std::vector<overtone::core::TabNote>& tab_notes,
    const Tuning& tuning = GuitarStandardTuning(),
    int divisions = 4,
    int beats_per_measure = 4,
    int chars_per_measure = 32);

}  // namespace overtone::notation

#endif  // OVT_NOTATION_ASCII_TAB_H_
