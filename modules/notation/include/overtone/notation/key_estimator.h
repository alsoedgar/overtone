#ifndef OVT_NOTATION_KEY_ESTIMATOR_H_
#define OVT_NOTATION_KEY_ESTIMATOR_H_


#include <array>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::notation {

// Computes a normalized 12-bin chroma profile (C=0..B=11) from STFT magnitudes
// using the given A4 tuning reference. Returns zeros on silence.
std::array<double, 12> ComputeChromaProfile(
    const overtone::core::AudioBuffer& audio, double reference_a4_hz = 440.0);

// Estimates musical key via Pearson correlation of a duration-and-velocity-
// weighted 12-bin pitch-class profile against Krumhansl-Kessler (1990) major
// and minor probe-tone profiles.
overtone::core::KeySignature EstimateKey(
    const std::vector<overtone::core::NoteEvent>& notes);

// Estimates musical key from raw audio by folding STFT magnitudes into a
// 12-bin chroma profile and scoring with the Krumhansl-Schmuckler correlator.
overtone::core::KeySignature EstimateKeyFromAudio(
    const overtone::core::AudioBuffer& audio, double reference_a4_hz = 440.0);

}  // namespace overtone::notation

#endif  // OVT_NOTATION_KEY_ESTIMATOR_H_
