#ifndef MNA_CNN_TRANSCRIBER_CQT_CNN_H_
#define MNA_CNN_TRANSCRIBER_CQT_CNN_H_

#include "mna/core/types.h"
#include "mna/ml/layers.h"
#include "mna/ml/tensor.h"
#include "mna/spectral/cqt.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mna::cnn_transcriber {

struct CqtCnnConfig {
  int sample_rate = 16000;
  int hop_size = 256;
  int min_midi = 48;
  int num_pitches = 36;
  int bins_per_semitone = 1;
  int context_frames = 5;
  float log_compression = 10.0f;
  float frame_threshold = 0.5f;
  float onset_threshold = 0.5f;
  double min_note_duration_sec = 0.045;
};

struct CqtFeatureSet {
  int num_frames = 0;
  int num_pitches = 0;
  // Row-major [frame * num_pitches + pitch].
  std::vector<float> mag_ch;
  std::vector<float> delta_pos_ch;
  std::vector<float> harm2_ch;
  // Uncompressed CQT magnitude per (frame, pitch) for note velocity estimation.
  std::vector<float> raw_mag;

  bool empty() const { return num_frames <= 0 || num_pitches <= 0; }
};

struct CnnLogits {
  // Each tensor has shape [N, num_pitches, 1, 1].
  mna::ml::Tensor frame_logits;
  mna::ml::Tensor onset_logits;
};

struct CnnPrediction {
  int num_frames = 0;
  int num_pitches = 0;
  // Row-major [frame * num_pitches + pitch], probabilities in [0, 1].
  std::vector<float> frame_probs;
  std::vector<float> onset_probs;

  float frame_prob(int frame, int pitch) const {
    return frame_probs[static_cast<std::size_t>(frame) *
                           static_cast<std::size_t>(num_pitches) +
                       static_cast<std::size_t>(pitch)];
  }

  float onset_prob(int frame, int pitch) const {
    return onset_probs[static_cast<std::size_t>(frame) *
                           static_cast<std::size_t>(num_pitches) +
                       static_cast<std::size_t>(pitch)];
  }
};

// Builds the CQT configuration spanning an extra octave above the target pitch
// range so the 2nd harmonic (+12 semitones) is populated for every pitch bin.
mna::spectral::CqtConfig MakeCqtConfig(const CqtCnnConfig& config);

CqtFeatureSet ExtractCqtFeatures(const mna::core::AudioBuffer& audio,
                                 const CqtCnnConfig& config);

CqtFeatureSet ExtractCqtFeatures(const mna::core::AudioBuffer& audio,
                                 const mna::spectral::CqtKernelBank& bank,
                                 const CqtCnnConfig& config);

// Builds a [N, 3, num_pitches, context_frames] input tensor centered at each
// requested frame index with zero-padding beyond clip boundaries.
mna::ml::Tensor BuildContextBatch(const CqtFeatureSet& features,
                                  const std::vector<int>& center_frames,
                                  int context_frames);

// Computes positive-weighted binary cross-entropy loss directly on raw logits
// by delegating unweighted BCE evaluation to mna::ml and weighting gradients
// for sparse positive targets.
float WeightedBceWithLogitsLoss(const mna::ml::Tensor& logits,
                                const mna::ml::Tensor& target,
                                mna::ml::Tensor& d_logits, float pos_weight);

float Sigmoid(float x);

// Pure C++20 3-channel CQT CNN with frame and onset prediction heads:
//   Conv2d(3 -> 12, k=3, p=1) + LeakyReLu(0.1)
//   Conv2d(12 -> 16, k=3, p=1) + LeakyReLu(0.1)
//   Conv2d(16 -> 4, k=3, p=1) + LeakyReLu(0.1)
//   Center-frame slice [N, 4, num_pitches, 1] -> dual Linear heads [N, P, 1, 1]
//   plus a pitch-local Conv2d(16 -> 2, k=3, p=1) residual logit path.
class CqtPitchOnsetCnn {
 public:
  explicit CqtPitchOnsetCnn(const CqtCnnConfig& config = {},
                            std::uint32_t seed = 42);

  CnnLogits Forward(const mna::ml::Tensor& input);
  mna::ml::Tensor Backward(const mna::ml::Tensor& d_frame_logits,
                           const mna::ml::Tensor& d_onset_logits);

  CnnPrediction PredictClip(const CqtFeatureSet& features, int batch_size = 32);

  std::vector<mna::ml::Parameter*> Parameters();
  std::size_t NumParameters() const;

  void SaveWeights(const std::string& path);
  void LoadWeights(const std::string& path);

  const CqtCnnConfig& config() const { return config_; }

 private:
  CqtCnnConfig config_;
  mna::ml::Conv2d conv1_;
  mna::ml::LeakyReLu act1_;
  mna::ml::Conv2d conv2_;
  mna::ml::LeakyReLu act2_;
  mna::ml::Conv2d conv3_;
  mna::ml::LeakyReLu act3_;
  mna::ml::Conv2d local_head_;
  mna::ml::Linear frame_head_;
  mna::ml::Linear onset_head_;

  int cached_n_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  int cached_center_w_ = 0;
};

// Decodes frame and onset probability matrices into note events via onset peak
// picking, frame-threshold region growing, and minimum-duration filtering.
std::vector<mna::core::NoteEvent> DecodeNotes(
    const CnnPrediction& prediction, const CqtFeatureSet& features,
    const CqtCnnConfig& config, const std::string& instrument = "other");

class CqtCnnTranscriber : public mna::core::Transcriber {
 public:
  explicit CqtCnnTranscriber(const CqtCnnConfig& config = {});
  CqtCnnTranscriber(const std::string& weights_path,
                    const CqtCnnConfig& config = {});

  std::string Name() const override { return "CqtCnnTranscriber"; }

  void LoadWeights(const std::string& weights_path);
  const CqtCnnConfig& config() const { return config_; }

  // Not concurrently reentrant because internal layer caches are updated.
  std::vector<mna::core::NoteEvent> Transcribe(
      const mna::core::AudioBuffer& audio,
      const std::string& instrument = "other") const override;

 private:
  CqtCnnConfig config_;
  mna::spectral::CqtKernelBank kernel_bank_;
  mutable CqtPitchOnsetCnn model_;
};

}  // namespace mna::cnn_transcriber

#endif  // MNA_CNN_TRANSCRIBER_CQT_CNN_H_
