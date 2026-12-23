#ifndef OVT_CNN_TRANSCRIBER_DATASET_H_
#define OVT_CNN_TRANSCRIBER_DATASET_H_


#include <cstdint>
#include <vector>

#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/types.h"
#include "overtone/spectral/cqt.h"

namespace overtone::cnn_transcriber {

struct DatasetNote {
  double start_sec = 0.0;
  double end_sec = 0.0;
  int midi_pitch = 60;
  float amplitude = 0.5f;
};

struct DatasetClip {
  CqtFeatureSet features;
  // Row-major [frame * num_pitches + pitch], binary {0.0f, 1.0f}.
  std::vector<float> frame_targets;
  std::vector<float> onset_targets;
  std::vector<DatasetNote> notes;
};

struct DatasetSpec {
  int num_clips = 80;
  double clip_duration_sec = 1.6;
  std::uint32_t seed = 1337;
};

std::vector<DatasetClip> GenerateSyntheticDataset(
    const CqtCnnConfig& config, const overtone::spectral::CqtKernelBank& bank,
    const DatasetSpec& spec);

// Evaluates frame-level and onset-level metrics at fixed probability thresholds
// and note-level onset event metrics (+/-50 ms tolerance) after decoding.
struct EvalMetrics {
  double frame_loss = 0.0;
  double onset_loss = 0.0;
  double frame_precision = 0.0;
  double frame_recall = 0.0;
  double frame_f1 = 0.0;
  double onset_precision = 0.0;
  double onset_recall = 0.0;
  double onset_f1 = 0.0;
  double note_onset_precision = 0.0;
  double note_onset_recall = 0.0;
  double note_onset_f1 = 0.0;
};

EvalMetrics EvaluateDataset(CqtPitchOnsetCnn& model,
                            const std::vector<DatasetClip>& clips,
                            const CqtCnnConfig& config,
                            float frame_pos_weight = 1.0f,
                            float onset_pos_weight = 1.0f);

}  // namespace overtone::cnn_transcriber

#endif  // OVT_CNN_TRANSCRIBER_DATASET_H_
