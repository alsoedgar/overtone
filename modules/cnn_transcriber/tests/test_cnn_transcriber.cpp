#include "mna/cnn_transcriber/cqt_cnn.h"
#include "mna/core/synth.h"
#include "mna/ml/optimizer.h"
#include "mna/test/check.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace {

double L2Norm(const std::vector<float>& v) {
  double sum = 0.0;
  for (float x : v) {
    sum += static_cast<double>(x) * static_cast<double>(x);
  }
  return std::sqrt(sum);
}

bool ContainsPitch(const std::vector<mna::core::NoteEvent>& notes, int midi) {
  for (const auto& n : notes) {
    if (n.midi_pitch == midi) {
      return true;
    }
  }
  return false;
}

}  // namespace

MNA_TEST(NonzeroGradientsAllConvLayers) {
  mna::cnn_transcriber::CqtCnnConfig cfg;
  mna::cnn_transcriber::CqtPitchOnsetCnn model(cfg, 123);

  const std::vector<mna::core::SynthNoteSpec> notes = {
      {0.05, 0.45, 60, 0.6f, 4},
      {0.05, 0.45, 64, 0.5f, 4},
  };
  const mna::core::AudioBuffer audio =
      mna::core::SynthNotes(notes, cfg.sample_rate, 0.6);
  const mna::cnn_transcriber::CqtFeatureSet feat =
      mna::cnn_transcriber::ExtractCqtFeatures(audio, cfg);

  const mna::ml::Tensor x =
      mna::cnn_transcriber::BuildContextBatch(feat, {4, 10}, cfg.context_frames);
  mna::ml::Tensor y_frame(2, cfg.num_pitches, 1, 1);
  mna::ml::Tensor y_onset(2, cfg.num_pitches, 1, 1);
  y_frame.at(0, 60 - cfg.min_midi, 0, 0) = 1.0f;
  y_frame.at(1, 60 - cfg.min_midi, 0, 0) = 1.0f;
  y_onset.at(0, 64 - cfg.min_midi, 0, 0) = 1.0f;

  auto params = model.Parameters();
  for (auto* p : params) {
    p->value.ZeroGrad();
  }

  const auto logits = model.Forward(x);
  mna::ml::Tensor d_frame;
  mna::ml::Tensor d_onset;
  (void)mna::cnn_transcriber::WeightedBceWithLogitsLoss(
      logits.frame_logits, y_frame, d_frame, 3.0f);
  (void)mna::cnn_transcriber::WeightedBceWithLogitsLoss(
      logits.onset_logits, y_onset, d_onset, 10.0f);
  (void)model.Backward(d_frame, d_onset);

  for (auto* p : params) {
    MNA_EXPECT_TRUE(L2Norm(p->value.grad) > 1e-8);
  }
}

MNA_TEST(SaveLoadWeightsRoundTripExact) {
  mna::cnn_transcriber::CqtCnnConfig cfg;
  mna::cnn_transcriber::CqtPitchOnsetCnn model_a(cfg, 77);
  mna::cnn_transcriber::CqtPitchOnsetCnn model_b(cfg, 999);

  const std::vector<mna::core::SynthNoteSpec> notes = {
      {0.05, 0.35, 67, 0.6f, 4},
  };
  const mna::core::AudioBuffer audio =
      mna::core::SynthNotes(notes, cfg.sample_rate, 0.5);
  const mna::cnn_transcriber::CqtFeatureSet feat =
      mna::cnn_transcriber::ExtractCqtFeatures(audio, cfg);

  const auto pred_a = model_a.PredictClip(feat);
  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() / "mna_cnn_roundtrip_test.mnamlw";
  model_a.SaveWeights(tmp_path.string());
  model_b.LoadWeights(tmp_path.string());
  std::filesystem::remove(tmp_path);

  const auto pred_b = model_b.PredictClip(feat);
  MNA_EXPECT_EQ(pred_a.frame_probs.size(), pred_b.frame_probs.size());
  MNA_EXPECT_EQ(pred_a.onset_probs.size(), pred_b.onset_probs.size());
  for (std::size_t i = 0; i < pred_a.frame_probs.size(); ++i) {
    MNA_EXPECT_NEAR(pred_a.frame_probs[i], pred_b.frame_probs[i], 1e-7);
    MNA_EXPECT_NEAR(pred_a.onset_probs[i], pred_b.onset_probs[i], 1e-7);
  }
}

MNA_TEST(ShortTrainingReducesLossSharply) {
  mna::cnn_transcriber::CqtCnnConfig cfg;
  mna::cnn_transcriber::CqtPitchOnsetCnn model(cfg, 19);
  mna::ml::AdamConfig adam_cfg;
  adam_cfg.learning_rate = 5e-3f;
  mna::ml::AdamOptimizer optimizer(model.Parameters(), adam_cfg);

  const std::vector<mna::core::SynthNoteSpec> notes = {
      {0.05, 0.30, 57, 0.6f, 4},
      {0.35, 0.60, 62, 0.6f, 4},
  };
  const mna::core::AudioBuffer audio =
      mna::core::SynthNotes(notes, cfg.sample_rate, 0.7);
  const mna::cnn_transcriber::CqtFeatureSet feat =
      mna::cnn_transcriber::ExtractCqtFeatures(audio, cfg);

  const int n = std::min(feat.num_frames, 24);
  std::vector<int> frames;
  mna::ml::Tensor y_frame(n, cfg.num_pitches, 1, 1);
  mna::ml::Tensor y_onset(n, cfg.num_pitches, 1, 1);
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
  const mna::ml::Tensor x =
      mna::cnn_transcriber::BuildContextBatch(feat, frames, cfg.context_frames);

  float initial_loss = 0.0f;
  float final_loss = 0.0f;
  for (int step = 0; step < 30; ++step) {
    optimizer.ZeroGrad();
    const auto logits = model.Forward(x);
    mna::ml::Tensor df, do_t;
    const float lf = mna::cnn_transcriber::WeightedBceWithLogitsLoss(
        logits.frame_logits, y_frame, df, 3.0f);
    const float lo = mna::cnn_transcriber::WeightedBceWithLogitsLoss(
        logits.onset_logits, y_onset, do_t, 8.0f);
    if (step == 0) {
      initial_loss = lf + lo;
    }
    final_loss = lf + lo;
    (void)model.Backward(df, do_t);
    optimizer.Step();
  }
  MNA_EXPECT_TRUE(final_loss < initial_loss * 0.25f);
}

MNA_TEST(TrainedTranscriberHandlesMelodyAndChord) {
  const std::string weights_path =
      std::string(MNA_CNN_MODELS_DIR) + "/cqt_cnn_synth.mnamlw";
  MNA_EXPECT_TRUE(std::filesystem::exists(weights_path));

  mna::cnn_transcriber::CqtCnnConfig cfg;
  mna::cnn_transcriber::CqtCnnTranscriber transcriber(weights_path, cfg);

  // Unseen monophonic melody (D4, F#4, A4, D5).
  const std::vector<mna::core::SynthNoteSpec> melody = {
      {0.08, 0.34, 62, 0.6f, 4},
      {0.40, 0.66, 66, 0.55f, 4},
      {0.72, 0.98, 69, 0.65f, 4},
      {1.04, 1.32, 74, 0.6f, 4},
  };
  const mna::core::AudioBuffer melody_audio =
      mna::core::SynthNotes(melody, cfg.sample_rate, 1.45);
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
    MNA_EXPECT_TRUE(matched);
  }
  MNA_EXPECT_TRUE(melody_pred.size() <= melody.size() + 2);

  // Unseen C major triad (C4=60, E4=64, G4=67).
  const std::vector<mna::core::SynthNoteSpec> chord = {
      {0.10, 0.85, 60, 0.5f, 4},
      {0.10, 0.85, 64, 0.5f, 4},
      {0.10, 0.85, 67, 0.5f, 4},
  };
  const mna::core::AudioBuffer chord_audio =
      mna::core::SynthNotes(chord, cfg.sample_rate, 1.0);
  const auto chord_pred = transcriber.Transcribe(chord_audio, "chord");
  MNA_EXPECT_TRUE(ContainsPitch(chord_pred, 60));
  MNA_EXPECT_TRUE(ContainsPitch(chord_pred, 64));
  MNA_EXPECT_TRUE(ContainsPitch(chord_pred, 67));
  MNA_EXPECT_TRUE(chord_pred.size() <= 5);
}

MNA_MAIN()
