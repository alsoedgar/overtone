#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "dataset.h"
#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/ml/optimizer.h"

namespace {

struct TrainOptions {
  int epochs = 12;
  int train_clips = 64;
  int val_clips = 24;
  int batch_size = 16;
  double clip_duration_sec = 1.5;
  float lr = 3e-3f;
  float weight_decay = 1e-4f;
  float frame_pos_weight = 3.0f;
  float onset_pos_weight = 12.0f;
  float onset_loss_weight = 1.5f;
  std::uint32_t seed = 42;
  std::string output_path =
      "modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw";
};

std::string RequireValue(int& i, int argc, char** argv, const char* flag) {
  if (i + 1 >= argc) {
    throw std::invalid_argument(std::string("Missing value for ") + flag);
  }
  return argv[++i];
}

TrainOptions ParseArgs(int argc, char** argv) {
  TrainOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--epochs") {
      opts.epochs = std::stoi(RequireValue(i, argc, argv, "--epochs"));
    } else if (arg == "--train-clips") {
      opts.train_clips =
          std::stoi(RequireValue(i, argc, argv, "--train-clips"));
    } else if (arg == "--val-clips") {
      opts.val_clips = std::stoi(RequireValue(i, argc, argv, "--val-clips"));
    } else if (arg == "--batch-size") {
      opts.batch_size = std::stoi(RequireValue(i, argc, argv, "--batch-size"));
    } else if (arg == "--lr") {
      opts.lr = std::stof(RequireValue(i, argc, argv, "--lr"));
    } else if (arg == "--seed") {
      opts.seed = static_cast<std::uint32_t>(
          std::stoul(RequireValue(i, argc, argv, "--seed")));
    } else if (arg == "--output") {
      opts.output_path = RequireValue(i, argc, argv, "--output");
    } else if (arg == "--frame-pos-weight") {
      opts.frame_pos_weight =
          std::stof(RequireValue(i, argc, argv, "--frame-pos-weight"));
    } else if (arg == "--onset-pos-weight") {
      opts.onset_pos_weight =
          std::stof(RequireValue(i, argc, argv, "--onset-pos-weight"));
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: train_cqt_cnn [--epochs N] [--train-clips N] "
                   "[--val-clips N]\n"
                << "                     [--batch-size N] [--lr F] [--seed N]\n"
                << "                     [--frame-pos-weight F] "
                   "[--onset-pos-weight F]\n"
                << "                     [--output <path.ovtmlw>]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }
  return opts;
}

struct FrameSample {
  int clip_idx = 0;
  int frame_idx = 0;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const TrainOptions opts = ParseArgs(argc, argv);
    const auto t0 = std::chrono::steady_clock::now();

    overtone::cnn_transcriber::CqtCnnConfig config;
    const overtone::spectral::CqtKernelBank bank(
        overtone::cnn_transcriber::MakeCqtConfig(config), 1.0);

    std::cout << "Generating synthetic dataset (train=" << opts.train_clips
              << ", val=" << opts.val_clips
              << ", duration=" << opts.clip_duration_sec << "s)...\n";
    overtone::cnn_transcriber::DatasetSpec train_spec;
    train_spec.num_clips = opts.train_clips;
    train_spec.clip_duration_sec = opts.clip_duration_sec;
    train_spec.seed = opts.seed * 1009u + 17u;

    overtone::cnn_transcriber::DatasetSpec val_spec;
    val_spec.num_clips = opts.val_clips;
    val_spec.clip_duration_sec = opts.clip_duration_sec;
    val_spec.seed = opts.seed * 2027u + 911u;

    const std::vector<overtone::cnn_transcriber::DatasetClip> train_clips =
        overtone::cnn_transcriber::GenerateSyntheticDataset(config, bank,
                                                            train_spec);
    const std::vector<overtone::cnn_transcriber::DatasetClip> val_clips =
        overtone::cnn_transcriber::GenerateSyntheticDataset(config, bank,
                                                            val_spec);

    std::vector<FrameSample> samples;
    for (std::size_t ci = 0; ci < train_clips.size(); ++ci) {
      for (int t = 0; t < train_clips[ci].features.num_frames; ++t) {
        samples.push_back(FrameSample{static_cast<int>(ci), t});
      }
    }

    overtone::cnn_transcriber::CqtPitchOnsetCnn model(config, opts.seed);
    std::cout << "Model params: " << model.NumParameters()
              << " | Train frames: " << samples.size()
              << " | pos_w(frame=" << opts.frame_pos_weight
              << ", onset=" << opts.onset_pos_weight << ")\n";

    const overtone::cnn_transcriber::EvalMetrics init_val =
        overtone::cnn_transcriber::EvaluateDataset(
            model, val_clips, config, opts.frame_pos_weight,
            opts.onset_pos_weight);
    std::cout << std::fixed << std::setprecision(4)
              << "Baseline val | f_bce=" << init_val.frame_loss
              << " o_bce=" << init_val.onset_loss
              << " | frame F1=" << init_val.frame_f1
              << " | onset_frm F1=" << init_val.onset_f1
              << " | note_on F1=" << init_val.note_onset_f1 << "\n";

    overtone::ml::AdamConfig adam_cfg;
    adam_cfg.learning_rate = opts.lr;
    adam_cfg.weight_decay = opts.weight_decay;
    adam_cfg.grad_clip_norm = 5.0f;
    overtone::ml::AdamOptimizer optimizer(model.Parameters(), adam_cfg);

    std::mt19937 rng(opts.seed + 777u);
    const int p_count = config.num_pitches;
    const int half = config.context_frames / 2;

    double best_score = -1.0;
    overtone::cnn_transcriber::EvalMetrics best_metrics = init_val;
    int best_epoch = 0;

    const std::filesystem::path out_path(opts.output_path);
    if (out_path.has_parent_path()) {
      std::filesystem::create_directories(out_path.parent_path());
    }

    for (int epoch = 1; epoch <= opts.epochs; ++epoch) {
      std::shuffle(samples.begin(), samples.end(), rng);
      double tr_frame_loss = 0.0;
      double tr_onset_loss = 0.0;
      int batches = 0;

      for (std::size_t start = 0; start < samples.size();
           start += static_cast<std::size_t>(opts.batch_size)) {
        const std::size_t end = std::min(
            samples.size(), start + static_cast<std::size_t>(opts.batch_size));
        const int n = static_cast<int>(end - start);

        overtone::ml::Tensor x(n, 3, p_count, config.context_frames);
        overtone::ml::Tensor y_frame(n, p_count, 1, 1);
        overtone::ml::Tensor y_onset(n, p_count, 1, 1);

        for (int bi = 0; bi < n; ++bi) {
          const FrameSample s = samples[start + static_cast<std::size_t>(bi)];
          const auto& clip = train_clips[static_cast<std::size_t>(s.clip_idx)];
          for (int wi = 0; wi < config.context_frames; ++wi) {
            const int t = s.frame_idx + wi - half;
            if (t < 0 || t >= clip.features.num_frames) {
              continue;
            }
            const std::size_t src_row =
                static_cast<std::size_t>(t) * static_cast<std::size_t>(p_count);
            for (int p = 0; p < p_count; ++p) {
              x.at(bi, 0, p, wi) = clip.features.mag_ch[src_row + p];
              x.at(bi, 1, p, wi) = clip.features.delta_pos_ch[src_row + p];
              x.at(bi, 2, p, wi) = clip.features.harm2_ch[src_row + p];
            }
          }
          const std::size_t tgt_row =
              static_cast<std::size_t>(s.frame_idx) *
              static_cast<std::size_t>(p_count);
          for (int p = 0; p < p_count; ++p) {
            y_frame.at(bi, p, 0, 0) = clip.frame_targets[tgt_row + p];
            y_onset.at(bi, p, 0, 0) = clip.onset_targets[tgt_row + p];
          }
        }

        optimizer.ZeroGrad();
        const overtone::cnn_transcriber::CnnLogits logits = model.Forward(x);

        overtone::ml::Tensor d_frame;
        overtone::ml::Tensor d_onset;
        const float f_loss =
            overtone::cnn_transcriber::WeightedBceWithLogitsLoss(
                logits.frame_logits, y_frame, d_frame, opts.frame_pos_weight);
        const float o_loss =
            overtone::cnn_transcriber::WeightedBceWithLogitsLoss(
                logits.onset_logits, y_onset, d_onset, opts.onset_pos_weight);
        for (float& g : d_onset.data) {
          g *= opts.onset_loss_weight;
        }

        (void)model.Backward(d_frame, d_onset);
        optimizer.Step();

        tr_frame_loss += f_loss;
        tr_onset_loss += o_loss;
        ++batches;
      }

      const double b_denom = (batches > 0) ? static_cast<double>(batches) : 1.0;
      const overtone::cnn_transcriber::EvalMetrics val =
          overtone::cnn_transcriber::EvaluateDataset(
              model, val_clips, config, opts.frame_pos_weight,
              opts.onset_pos_weight);

      const double score = 0.5 * val.frame_f1 + 0.5 * val.note_onset_f1;
      if (score >= best_score) {
        best_score = score;
        best_metrics = val;
        best_epoch = epoch;
        model.SaveWeights(opts.output_path);
      }

      std::cout << "Epoch " << std::setw(2) << epoch << "/" << opts.epochs
                << " | tr(f=" << (tr_frame_loss / b_denom)
                << ", o=" << (tr_onset_loss / b_denom)
                << ") | val(f=" << val.frame_loss << ", o=" << val.onset_loss
                << ") | frm P/R/F1=" << val.frame_precision << "/"
                << val.frame_recall << "/" << val.frame_f1
                << " | on_frm P/R/F1=" << val.onset_precision << "/"
                << val.onset_recall << "/" << val.onset_f1
                << " | note_on P/R/F1=" << val.note_onset_precision << "/"
                << val.note_onset_recall << "/" << val.note_onset_f1 << "\n";
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(t1 - t0).count();
    std::cout << "\nBest checkpoint: epoch " << best_epoch
              << " | saved to " << opts.output_path << "\n"
              << "Held-out frame P/R/F1:      " << best_metrics.frame_precision
              << " / " << best_metrics.frame_recall << " / "
              << best_metrics.frame_f1 << "\n"
              << "Held-out onset(frm) P/R/F1: " << best_metrics.onset_precision
              << " / " << best_metrics.onset_recall << " / "
              << best_metrics.onset_f1 << "\n"
              << "Held-out note_onset P/R/F1: "
              << best_metrics.note_onset_precision << " / "
              << best_metrics.note_onset_recall << " / "
              << best_metrics.note_onset_f1 << "\n"
              << "Elapsed: " << std::setprecision(2) << elapsed << "s\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "train_cqt_cnn error: " << e.what() << "\n";
    return 1;
  }
}
