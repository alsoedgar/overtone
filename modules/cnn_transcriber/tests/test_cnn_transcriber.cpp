#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/synth.h"
#include "overtone/ml/optimizer.h"
#include "overtone/test/check.h"

namespace {

double L2Norm(const std::vector<float>& v) {
  double sum = 0.0;
  for (float x : v) {
    sum += static_cast<double>(x) * static_cast<double>(x);
  }
  return std::sqrt(sum);
}

bool ContainsPitch(const std::vector<overtone::core::NoteEvent>& notes,
                   int midi) {
  for (const auto& n : notes) {
    if (n.midi_pitch == midi) {
      return true;
    }
  }
  return false;
}

}  // namespace

OVT_TEST(NonzeroGradientsAllConvLayers) {
  overtone::cnn_transcriber::CqtCnnConfig cfg;
  overtone::cnn_transcriber::CqtPitchOnsetCnn model(cfg, 123);

  const std::vector<overtone::core::SynthNoteSpec> notes = {
      {0.05, 0.45, 60, 0.6f, 4},
      {0.05, 0.45, 64, 0.5f, 4},
  };
  const overtone::core::AudioBuffer audio =
      overtone::core::SynthNotes(notes, cfg.sample_rate, 0.6);
  const overtone::cnn_transcriber::CqtFeatureSet feat =
      overtone::cnn_transcriber::ExtractCqtFeatures(audio, cfg);

  const overtone::ml::Tensor x = overtone::cnn_transcriber::BuildContextBatch(
      feat, {4, 10}, cfg.context_frames);
  overtone::ml::Tensor y_frame(2, cfg.num_pitches, 1, 1);
  overtone::ml::Tensor y_onset(2, cfg.num_pitches, 1, 1);
  y_frame.at(0, 60 - cfg.min_midi, 0, 0) = 1.0f;
  y_frame.at(1, 60 - cfg.min_midi, 0, 0) = 1.0f;
  y_onset.at(0, 64 - cfg.min_midi, 0, 0) = 1.0f;

  auto params = model.Parameters();
  for (auto* p : params) {
    p->value.ZeroGrad();
  }

  const auto logits = model.Forward(x);
  overtone::ml::Tensor d_frame;
  overtone::ml::Tensor d_onset;
  (void)overtone::cnn_transcriber::WeightedBceWithLogitsLoss(
      logits.frame_logits, y_frame, d_frame, 3.0f);
  (void)overtone::cnn_transcriber::WeightedBceWithLogitsLoss(
      logits.onset_logits, y_onset, d_onset, 10.0f);
  (void)model.Backward(d_frame, d_onset);

  for (auto* p : params) {
    OVT_EXPECT_TRUE(L2Norm(p->value.grad) > 1e-8);
  }
}

OVT_TEST(SaveLoadWeightsRoundTripExact) {
  overtone::cnn_transcriber::CqtCnnConfig cfg;
  overtone::cnn_transcriber::CqtPitchOnsetCnn model_a(cfg, 77);
  overtone::cnn_transcriber::CqtPitchOnsetCnn model_b(cfg, 999);

  const std::vector<overtone::core::SynthNoteSpec> notes = {
      {0.05, 0.35, 67, 0.6f, 4},
  };
  const overtone::core::AudioBuffer audio =
      overtone::core::SynthNotes(notes, cfg.sample_rate, 0.5);
  const overtone::cnn_transcriber::CqtFeatureSet feat =
      overtone::cnn_transcriber::ExtractCqtFeatures(audio, cfg);

  const auto pred_a = model_a.PredictClip(feat);
  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() / "ovt_cnn_roundtrip_test.ovtmlw";
  model_a.SaveWeights(tmp_path.string());
  model_b.LoadWeights(tmp_path.string());
  std::filesystem::remove(tmp_path);

  const auto pred_b = model_b.PredictClip(feat);
  OVT_EXPECT_EQ(pred_a.frame_probs.size(), pred_b.frame_probs.size());
  OVT_EXPECT_EQ(pred_a.onset_probs.size(), pred_b.onset_probs.size());
  for (std::size_t i = 0; i < pred_a.frame_probs.size(); ++i) {
    OVT_EXPECT_NEAR(pred_a.frame_probs[i], pred_b.frame_probs[i], 1e-7);
    OVT_EXPECT_NEAR(pred_a.onset_probs[i], pred_b.onset_probs[i], 1e-7);
  }
}

OVT_TEST(ShortTrainingReducesLossSharply) {
  overtone::cnn_transcriber::CqtCnnConfig cfg;
  overtone::cnn_transcriber::CqtPitchOnsetCnn model(cfg, 19);
  overtone::ml::AdamConfig adam_cfg;
  adam_cfg.learning_rate = 5e-3f;
  overtone::ml::AdamOptimizer optimizer(model.Parameters(), adam_cfg);

  const std::vector<overtone::core::SynthNoteSpec> notes = {
      {0.05, 0.30, 57, 0.6f, 4},
      {0.35, 0.60, 62, 0.6f, 4},
  };
  const overtone::core::AudioBuffer audio =
      overtone::core::SynthNotes(notes, cfg.sample_rate, 0.7);
  const overtone::cnn_transcriber::CqtFeatureSet feat =
      overtone::cnn_transcriber::ExtractCqtFeatures(audio, cfg);

  const int n = std::min(feat.num_frames, 24);
  std::vector<int> frames;
  overtone::ml::Tensor y_frame(n, cfg.num_pitches, 1, 1);
  overtone::ml::Tensor y_onset(n, cfg.num_pitches, 1, 1);
  const double frame_sec =
      static_cast<double>(cfg.hop_size) / static_cast<double>(cfg.sample_rate);
  for (int i = 0; i < n; ++i) {
    const int t = i * std::max(1, feat.num_frames / n);
    frames.push_back(t);
    const double sec = static_cast<double>(t) * frame_sec;
    for (const auto& note : notes) {
      if (sec >= note.start_sec && sec < note.end_sec) {
        y_frame.at(i, note.midi_pitch - cfg.min_midi, 0, 0) = 1.0f;
      }
      if (std::abs(sec - note.start_sec) <= 0.5 * frame_sec) {
        y_onset.at(i, note.midi_pitch - cfg.min_midi, 0, 0) = 1.0f;
      }
    }
  }
  const overtone::ml::Tensor x = overtone::cnn_transcriber::BuildContextBatch(
      feat, frames, cfg.context_frames);

  float initial_loss = 0.0f;
  float final_loss = 0.0f;
  for (int step = 0; step < 30; ++step) {
    optimizer.ZeroGrad();
    const auto logits = model.Forward(x);
    overtone::ml::Tensor df, do_t;
    const float lf = overtone::cnn_transcriber::WeightedBceWithLogitsLoss(
        logits.frame_logits, y_frame, df, 3.0f);
    const float lo = overtone::cnn_transcriber::WeightedBceWithLogitsLoss(
        logits.onset_logits, y_onset, do_t, 8.0f);
    if (step == 0) {
      initial_loss = lf + lo;
    }
    final_loss = lf + lo;
    (void)model.Backward(df, do_t);
    optimizer.Step();
  }
  OVT_EXPECT_TRUE(final_loss < initial_loss * 0.25f);
}

OVT_TEST(TrainedTranscriberHandlesMelodyAndChord) {
  const std::string weights_path =
      std::string(OVT_CNN_MODELS_DIR) + "/cqt_cnn_synth.ovtmlw";
  OVT_EXPECT_TRUE(std::filesystem::exists(weights_path));

  overtone::cnn_transcriber::CqtCnnConfig cfg;
  overtone::cnn_transcriber::CqtCnnTranscriber transcriber(weights_path, cfg);

  // Unseen monophonic melody (D4, F#4, A4, D5).
  const std::vector<overtone::core::SynthNoteSpec> melody = {
      {0.08, 0.34, 62, 0.6f, 4},
      {0.40, 0.66, 66, 0.55f, 4},
      {0.72, 0.98, 69, 0.65f, 4},
      {1.04, 1.32, 74, 0.6f, 4},
  };
  const overtone::core::AudioBuffer melody_audio =
      overtone::core::SynthNotes(melody, cfg.sample_rate, 1.45);
  const auto melody_pred = transcriber.Transcribe(melody_audio, "melody");
  for (const auto& expected : melody) {
    bool matched = false;
    for (const auto& pred : melody_pred) {
      if (pred.midi_pitch == expected.midi_pitch &&
          std::abs(pred.start_sec - expected.start_sec) <= 0.06) {
        matched = true;
        break;
      }
    }
    OVT_EXPECT_TRUE(matched);
  }
  OVT_EXPECT_TRUE(melody_pred.size() <= melody.size() + 2);

  // Unseen C major triad (C4=60, E4=64, G4=67).
  const std::vector<overtone::core::SynthNoteSpec> chord = {
      {0.10, 0.85, 60, 0.5f, 4},
      {0.10, 0.85, 64, 0.5f, 4},
      {0.10, 0.85, 67, 0.5f, 4},
  };
  const overtone::core::AudioBuffer chord_audio =
      overtone::core::SynthNotes(chord, cfg.sample_rate, 1.0);
  const auto chord_pred = transcriber.Transcribe(chord_audio, "chord");
  OVT_EXPECT_TRUE(ContainsPitch(chord_pred, 60));
  OVT_EXPECT_TRUE(ContainsPitch(chord_pred, 64));
  OVT_EXPECT_TRUE(ContainsPitch(chord_pred, 67));
  OVT_EXPECT_TRUE(chord_pred.size() <= 5);
}

OVT_MAIN()
