#ifndef OVT_NOTATION_CHORD_ESTIMATOR_H_
#define OVT_NOTATION_CHORD_ESTIMATOR_H_


#include <array>
#include <string>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::notation {

enum class ChordQuality {
  kNone,
  kMajor,
  kMinor,
  kDim,
  kAug,
  kSus2,
  kSus4,
  kMaj7,
  kDom7,
  kMin7,
  kHalfDim7,
  kDim7,
  kPower5,
};

struct ChordEvent {
  double start_sec = 0.0;
  double end_sec = 0.0;
  int root_pitch_class = -1;
  int bass_pitch_class = -1;
  ChordQuality quality = ChordQuality::kNone;
  std::string symbol;
  float confidence = 0.0f;
  std::vector<int> pitch_classes;
};

struct ChordEstimatorConfig {
  int beats_per_chord = 1;
  float min_confidence = 0.35f;
  float transition_penalty = 0.15f;
  double reference_a4_hz = 440.0;
};

// Scores a 12-bin chroma vector against rotated chord templates using Pearson
// correlation with a mild bass-note tie-break. Returns "N/C" on silence or when
// raw template correlation falls below min_confidence.
ChordEvent EstimateChordFromPitchClasses(
    const std::array<double, 12>& chroma,
    int bass_pitch_class = -1,
    float min_confidence = 0.35f);

// Estimates a chord timeline from note events aligned to grid using Viterbi
// smoothing and merges consecutive identical chords.
std::vector<ChordEvent> EstimateChords(
    const std::vector<overtone::core::NoteEvent>& notes,
    const overtone::core::BeatGrid& grid,
    const ChordEstimatorConfig& config = {});

// Estimates a chord timeline from raw audio via per-segment STFT chroma folding
// and Viterbi smoothing, merging consecutive identical chords.
std::vector<ChordEvent> EstimateChordsFromAudio(
    const overtone::core::AudioBuffer& audio,
    const overtone::core::BeatGrid& grid,
    const ChordEstimatorConfig& config = {});

}  // namespace overtone::notation

#endif  // OVT_NOTATION_CHORD_ESTIMATOR_H_
