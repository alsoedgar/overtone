#ifndef MNA_NOTATION_KEY_ESTIMATOR_H_
#define MNA_NOTATION_KEY_ESTIMATOR_H_

#include "mna/core/types.h"

#include <vector>

namespace mna::notation {

// Estimates musical key via Pearson correlation of a duration-and-velocity-
// weighted 12-bin pitch-class profile against Krumhansl-Kessler (1990) major
// and minor probe-tone profiles.
mna::core::KeySignature EstimateKey(
    const std::vector<mna::core::NoteEvent>& notes);

// Estimates musical key from raw audio by folding STFT magnitudes into a
// 12-bin chroma profile and scoring with the Krumhansl-Schmuckler correlator.
mna::core::KeySignature EstimateKeyFromAudio(
    const mna::core::AudioBuffer& audio);

}  // namespace mna::notation

#endif  // MNA_NOTATION_KEY_ESTIMATOR_H_
