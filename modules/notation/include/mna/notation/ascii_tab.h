#ifndef MNA_NOTATION_ASCII_TAB_H_
#define MNA_NOTATION_ASCII_TAB_H_

#include "mna/core/types.h"
#include "mna/notation/tab_solver.h"

#include <string>
#include <vector>

namespace mna::notation {

// Formats tablature notes into wrapped multi-staff ASCII tablature.
std::string RenderAsciiTab(
    const std::vector<mna::core::TabNote>& tab_notes,
    const Tuning& tuning = GuitarStandardTuning(),
    int divisions = 4,
    int beats_per_measure = 4,
    int chars_per_measure = 32);

}  // namespace mna::notation

#endif  // MNA_NOTATION_ASCII_TAB_H_
