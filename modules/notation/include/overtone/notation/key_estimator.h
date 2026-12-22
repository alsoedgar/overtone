#ifndef OVT_NOTATION_KEY_ESTIMATOR_H_
#define OVT_NOTATION_KEY_ESTIMATOR_H_

#include "overtone/core/types.h"

#include <vector>

namespace overtone::notation {

// Estimates musical key via Pearson correlation of a duration-and-velocity-
// weighted 12-bin pitch-class profile against Krumhansl-Kessler (1990) major
// and minor probe-tone profiles.
overtone::core::KeySignature EstimateKey(
    const std::vector<overtone::core::NoteEvent>& notes);

// Estimates musical key from raw audio by folding STFT magnitudes into a
// 12-bin chroma profile and scoring with the Krumhansl-Schmuckler correlator.
overtone::core::KeySignature EstimateKeyFromAudio(
    const overtone::core::AudioBuffer& audio);

}  // namespace overtone::notation

#endif  // OVT_NOTATION_KEY_ESTIMATOR_H_
