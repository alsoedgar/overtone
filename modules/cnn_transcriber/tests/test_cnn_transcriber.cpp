#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "dataset.h"
#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/synth.h"
#include "overtone/ml/optimizer.h"
#include "overtone/test/check.h"

namespace overtone::cnn_transcriber {
std::vector<DatasetClip> GenerateSyntheticDatasetWithOptions(
    const CqtCnnConfig& config, const overtone::spectral::CqtKernelBank& bank,
    const DatasetSpec& spec, bool soft_onsets);
}  // namespace overtone::cnn_transcriber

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

OVT_TEST(InferenceEvalMatchesTrainingForwardAndPreservesCache) {
  overtone::cnn_transcriber::CqtCnnConfig cfg;
  overtone::cnn_transcriber::CqtPitchOnsetCnn model(cfg, 314);
  const overtone::spectral::CqtKernelBank bank(
      overtone::cnn_transcriber::MakeCqtConfig(cfg), 1.0);

  overtone::cnn_transcriber::DatasetSpec spec;
  spec.num_clips = 4;
  spec.clip_duration_sec = 0.6;
  spec.seed = 2026;
  const auto clips =
      overtone::cnn_transcriber::GenerateSyntheticDataset(cfg, bank, spec);
  OVT_EXPECT_TRUE(!clips.empty());

  // Compute reference metrics using training Forward pass.
  double f_loss_ref = 0.0;
  double o_loss_ref = 0.0;
  std::size_t elems = 0;
  int f_tp = 0, f_fp = 0, f_fn = 0;
  int o_tp = 0, o_fp = 0, o_fn = 0;
  for (const auto& clip : clips) {
    const int n_f = clip.features.num_frames;
    const int n_p = clip.features.num_pitches;
    std::vector<int> frames;
    for (int t = 0; t < n_f; ++t) frames.push_back(t);
    const overtone::ml::Tensor x =
        overtone::cnn_transcriber::BuildContextBatch(
            clip.features, frames, cfg.context_frames);
    const auto logits = model.Forward(x);
    const auto pred = model.PredictClip(clip.features, 16);
    for (int t = 0; t < n_f; ++t) {
      for (int p = 0; p < n_p; ++p) {
        const std::size_t idx =
            static_cast<std::size_t>(t * n_p + p);
        const double fz =
            static_cast<double>(logits.frame_logits.at(t, p, 0, 0));
        const double oz =
            static_cast<double>(logits.onset_logits.at(t, p, 0, 0));
        const float fp = overtone::cnn_transcriber::Sigmoid(
            static_cast<float>(fz));
        const float op = overtone::cnn_transcriber::Sigmoid(
            static_cast<float>(oz));
        OVT_EXPECT_NEAR(pred.frame_probs[idx], fp, 1e-6);
        OVT_EXPECT_NEAR(pred.onset_probs[idx], op, 1e-6);

        const double fy = static_cast<double>(clip.frame_targets[idx]);
        const double oy = static_cast<double>(clip.onset_targets[idx]);
        const double fw = (fy > 0.5) ? 3.0 : 1.0;
        const double ow = (oy > 0.5) ? 12.0 : 1.0;
        f_loss_ref += fw * (std::max(fz, 0.0) - fz * fy +
                            std::log1p(std::exp(-std::abs(fz))));
        o_loss_ref += ow * (std::max(oz, 0.0) - oz * oy +
                            std::log1p(std::exp(-std::abs(oz))));
        ++elems;

        const bool f_p = fp >= cfg.frame_threshold;
        const bool f_t = fy > 0.5;
        if (f_p && f_t) ++f_tp;
        else if (f_p) ++f_fp;
        else if (f_t) ++f_fn;
        const bool o_p = op >= cfg.onset_threshold;
        const bool o_t = oy > 0.5;
        if (o_p && o_t) ++o_tp;
        else if (o_p) ++o_fp;
        else if (o_t) ++o_fn;
      }
    }
  }

  // Run Forward on a small batch, evaluate in inference mode, and verify
  // Backward still succeeds against the cached Forward batch.
  std::vector<int> two_frames = {0, 1};
  const auto x_small = overtone::cnn_transcriber::BuildContextBatch(
      clips[0].features, two_frames, cfg.context_frames);
  const auto l_small = model.Forward(x_small);
  const auto metrics = overtone::cnn_transcriber::EvaluateDataset(
      model, clips, cfg, 3.0f, 12.0f);
  OVT_EXPECT_NEAR(metrics.frame_loss, f_loss_ref / elems, 1e-4);
  OVT_EXPECT_NEAR(metrics.onset_loss, o_loss_ref / elems, 1e-4);
  const double f_f1_ref =
      (2 * f_tp + f_fp + f_fn > 0)
          ? (2.0 * f_tp / (2.0 * f_tp + f_fp + f_fn))
          : 0.0;
  const double o_f1_ref =
      (2 * o_tp + o_fp + o_fn > 0)
          ? (2.0 * o_tp / (2.0 * o_tp + o_fp + o_fn))
          : 0.0;
  OVT_EXPECT_NEAR(metrics.frame_f1, f_f1_ref, 1e-9);
  OVT_EXPECT_NEAR(metrics.onset_f1, o_f1_ref, 1e-9);

  overtone::ml::Tensor df(l_small.frame_logits.n, l_small.frame_logits.c, 1, 1);
  overtone::ml::Tensor d_on(l_small.onset_logits.n, l_small.onset_logits.c, 1,
                            1);
  df.data[0] = 1.0f;
  d_on.data[0] = 1.0f;
  const auto dx = model.Backward(df, d_on);
  OVT_EXPECT_EQ(dx.n, 2);
}

OVT_TEST(SoftOnsetsPlaceHalfAtAdjacentFrames) {
  overtone::cnn_transcriber::CqtCnnConfig cfg;
  const overtone::spectral::CqtKernelBank bank(
      overtone::cnn_transcriber::MakeCqtConfig(cfg), 1.0);
  overtone::cnn_transcriber::DatasetSpec spec;
  spec.num_clips = 6;
  spec.clip_duration_sec = 0.9;
  spec.seed = 9001;

  const auto hard =
      overtone::cnn_transcriber::GenerateSyntheticDatasetWithOptions(
          cfg, bank, spec, false);
  const auto soft =
      overtone::cnn_transcriber::GenerateSyntheticDatasetWithOptions(
          cfg, bank, spec, true);
  OVT_EXPECT_EQ(hard.size(), soft.size());

  int hard_ones = 0;
  int soft_halves = 0;
  for (std::size_t ci = 0; ci < hard.size(); ++ci) {
    const int n_f = hard[ci].features.num_frames;
    const int n_p = hard[ci].features.num_pitches;
    OVT_EXPECT_EQ(hard[ci].onset_targets.size(), soft[ci].onset_targets.size());
    for (int t = 0; t < n_f; ++t) {
      for (int p = 0; p < n_p; ++p) {
        const std::size_t idx = static_cast<std::size_t>(t * n_p + p);
        const float hv = hard[ci].onset_targets[idx];
        const float sv = soft[ci].onset_targets[idx];
        OVT_EXPECT_TRUE(hv == 0.0f || hv == 1.0f);
        OVT_EXPECT_TRUE(sv == 0.0f || sv == 0.5f || sv == 1.0f);
        if (hv == 1.0f) {
          ++hard_ones;
          OVT_EXPECT_EQ(sv, 1.0f);
          if (t > 0) {
            const float prev =
                soft[ci].onset_targets[static_cast<std::size_t>((t - 1) * n_p +
                                                                p)];
            OVT_EXPECT_TRUE(prev == 0.5f || prev == 1.0f);
          }
          if (t + 1 < n_f) {
            const float next =
                soft[ci].onset_targets[static_cast<std::size_t>((t + 1) * n_p +
                                                                p)];
            OVT_EXPECT_TRUE(next == 0.5f || next == 1.0f);
          }
        }
        if (sv == 0.5f) {
          ++soft_halves;
        }
      }
    }
  }
  OVT_EXPECT_TRUE(hard_ones > 0);
  OVT_EXPECT_TRUE(soft_halves > 0);
}

OVT_MAIN()
