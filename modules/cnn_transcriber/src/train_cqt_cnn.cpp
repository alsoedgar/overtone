#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dataset.h"
#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/ml/tensor.h"

namespace overtone::cnn_transcriber {
std::vector<DatasetClip> GenerateSyntheticDatasetWithOptions(
    const CqtCnnConfig& config, const overtone::spectral::CqtKernelBank& bank,
    const DatasetSpec& spec, bool soft_onsets);
}  // namespace overtone::cnn_transcriber

namespace {

constexpr double kNoteOnsetToleranceSec = 0.050;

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
  float frame_thresh = 0.5f;
  float onset_thresh = 0.5f;
  bool soft_onsets = false;
  bool cosine_lr = false;
  std::uint32_t seed = 42;
  std::string output_path =
      "modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw";
};

// AdamW optimizer supporting dynamic per-epoch learning rate updates for
// cosine annealing without resetting first/second moment estimates.
class ScheduledAdamW {
 public:
  ScheduledAdamW(std::vector<overtone::ml::Parameter*> params, float lr,
                 float weight_decay, float grad_clip_norm = 5.0f)
      : params_(std::move(params)),
        lr_(lr),
        weight_decay_(weight_decay),
        grad_clip_norm_(grad_clip_norm) {
    m_.reserve(params_.size());
    v_.reserve(params_.size());
    for (auto* p : params_) {
      p->value.EnsureGrad();
      m_.emplace_back(p->value.data.size(), 0.0f);
      v_.emplace_back(p->value.data.size(), 0.0f);
    }
  }

  void SetLearningRate(float lr) { lr_ = lr; }

  void ZeroGrad() {
    for (auto* p : params_) {
      p->value.ZeroGrad();
    }
  }

  void Step() {
    double norm_sq = 0.0;
    for (const auto* p : params_) {
      for (float g : p->value.grad) {
        const double gd = static_cast<double>(g);
        norm_sq += gd * gd;
      }
    }
    const double global_norm = std::sqrt(norm_sq);
    double clip_scale = 1.0;
    if (grad_clip_norm_ > 0.0f && std::isfinite(global_norm) &&
        global_norm > static_cast<double>(grad_clip_norm_)) {
      clip_scale = static_cast<double>(grad_clip_norm_) / global_norm;
    }

    ++t_;
    constexpr double kBeta1 = 0.9;
    constexpr double kBeta2 = 0.999;
    constexpr double kEps = 1e-8;
    const double lr = static_cast<double>(lr_);
    const double decay_factor = 1.0 - lr * static_cast<double>(weight_decay_);
    const double bc1 = 1.0 - std::pow(kBeta1, static_cast<double>(t_));
    const double bc2 = 1.0 - std::pow(kBeta2, static_cast<double>(t_));

    for (std::size_t idx = 0; idx < params_.size(); ++idx) {
      auto& w_vec = params_[idx]->value.data;
      const auto& g_vec = params_[idx]->value.grad;
      auto& m_vec = m_[idx];
      auto& v_vec = v_[idx];
      for (std::size_t i = 0; i < w_vec.size(); ++i) {
        const double g = static_cast<double>(g_vec[i]) * clip_scale;
        const double m =
            kBeta1 * static_cast<double>(m_vec[i]) + (1.0 - kBeta1) * g;
        const double v =
            kBeta2 * static_cast<double>(v_vec[i]) + (1.0 - kBeta2) * g * g;
        m_vec[i] = static_cast<float>(m);
        v_vec[i] = static_cast<float>(v);
        double w = static_cast<double>(w_vec[i]);
        if (weight_decay_ > 0.0f) {
          w *= decay_factor;
        }
        w -= lr * (m / bc1) / (std::sqrt(v / bc2) + kEps);
        w_vec[i] = static_cast<float>(w);
      }
    }
  }

 private:
  std::vector<overtone::ml::Parameter*> params_;
  float lr_ = 0.0f;
  float weight_decay_ = 0.0f;
  float grad_clip_norm_ = 5.0f;
  std::vector<std::vector<float>> m_;
  std::vector<std::vector<float>> v_;
  std::uint64_t t_ = 0;
};

double SafeDiv(double num, double den) {
  return (den > 0.0) ? (num / den) : 0.0;
}

double ComputeF1(double p, double r) {
  return (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
}

void PrintThresholdSweep(
    overtone::cnn_transcriber::CqtPitchOnsetCnn& model,
    const std::vector<overtone::cnn_transcriber::DatasetClip>& val_clips,
    const overtone::cnn_transcriber::CqtCnnConfig& base_cfg) {
  std::vector<overtone::cnn_transcriber::CnnPrediction> preds;
  preds.reserve(val_clips.size());
  for (const auto& clip : val_clips) {
    preds.push_back(model.PredictClip(clip.features, 32));
  }

  static constexpr std::array<float, 9> kThresholds = {
      0.30f, 0.40f, 0.50f, 0.60f, 0.70f, 0.75f, 0.80f, 0.85f, 0.90f};

  float best_f_th = base_cfg.frame_threshold;
  double best_f_f1 = -1.0;
  float best_o_th = base_cfg.onset_threshold;
  double best_o_f1 = -1.0;

  std::cout << "\nValidation threshold calibration sweep:\n"
            << "  thresh | frame P/R/F1         | onset(frm) P/R/F1\n";
  for (float th : kThresholds) {
    double f_tp = 0.0, f_fp = 0.0, f_fn = 0.0;
    double o_tp = 0.0, o_fp = 0.0, o_fn = 0.0;
    for (std::size_t ci = 0; ci < val_clips.size(); ++ci) {
      const auto& clip = val_clips[ci];
      const auto& pred = preds[ci];
      const std::size_t count = pred.frame_probs.size();
      if (clip.frame_targets.size() < count ||
          clip.onset_targets.size() < count) {
        continue;
      }
      for (std::size_t i = 0; i < count; ++i) {
        const bool fp = pred.frame_probs[i] >= th;
        const bool ft = clip.frame_targets[i] > 0.5f;
        if (fp && ft) {
          f_tp += 1.0;
        } else if (fp) {
          f_fp += 1.0;
        } else if (ft) {
          f_fn += 1.0;
        }
        const bool op = pred.onset_probs[i] >= th;
        const bool ot = clip.onset_targets[i] > 0.5f;
        if (op && ot) {
          o_tp += 1.0;
        } else if (op) {
          o_fp += 1.0;
        } else if (ot) {
          o_fn += 1.0;
        }
      }
    }
    const double f_p = SafeDiv(f_tp, f_tp + f_fp);
    const double f_r = SafeDiv(f_tp, f_tp + f_fn);
    const double f_f1 = ComputeF1(f_p, f_r);
    const double o_p = SafeDiv(o_tp, o_tp + o_fp);
    const double o_r = SafeDiv(o_tp, o_tp + o_fn);
    const double o_f1 = ComputeF1(o_p, o_r);
    if (f_f1 > best_f_f1) {
      best_f_f1 = f_f1;
      best_f_th = th;
    }
    if (o_f1 > best_o_f1) {
      best_o_f1 = o_f1;
      best_o_th = th;
    }
    std::cout << std::fixed << std::setprecision(2) << "   " << th
              << std::setprecision(4) << "  | " << f_p << "/" << f_r << "/"
              << f_f1 << " | " << o_p << "/" << o_r << "/" << o_f1 << "\n";
  }

  overtone::cnn_transcriber::CqtCnnConfig tuned_cfg = base_cfg;
  tuned_cfg.frame_threshold = best_f_th;
  tuned_cfg.onset_threshold = best_o_th;
  double note_tp = 0.0, note_fp = 0.0, note_fn = 0.0;
  for (std::size_t ci = 0; ci < val_clips.size(); ++ci) {
    const auto& clip = val_clips[ci];
    const auto decoded = overtone::cnn_transcriber::DecodeNotes(
        preds[ci], clip.features, tuned_cfg, "other");
    std::vector<bool> ref_matched(clip.notes.size(), false);
    for (const auto& ev : decoded) {
      int best_idx = -1;
      double best_dt = kNoteOnsetToleranceSec + 1.0;
      for (std::size_t ri = 0; ri < clip.notes.size(); ++ri) {
        if (ref_matched[ri] || clip.notes[ri].midi_pitch != ev.midi_pitch) {
          continue;
        }
        const double dt = std::abs(clip.notes[ri].start_sec - ev.start_sec);
        if (dt <= kNoteOnsetToleranceSec && dt < best_dt) {
          best_dt = dt;
          best_idx = static_cast<int>(ri);
        }
      }
      if (best_idx >= 0) {
        ref_matched[static_cast<std::size_t>(best_idx)] = true;
        note_tp += 1.0;
      } else {
        note_fp += 1.0;
      }
    }
    for (bool matched : ref_matched) {
      if (!matched) {
        note_fn += 1.0;
      }
    }
  }
  const double note_p = SafeDiv(note_tp, note_tp + note_fp);
  const double note_r = SafeDiv(note_tp, note_tp + note_fn);
  const double note_f1 = ComputeF1(note_p, note_r);
  std::cout << std::setprecision(2) << "Suggested thresholds: frame="
            << best_f_th << " (F1=" << std::setprecision(4) << best_f_f1
            << "), onset=" << std::setprecision(2) << best_o_th
            << " (F1=" << std::setprecision(4) << best_o_f1 << ")"
            << " | note_on P/R/F1=" << note_p << "/" << note_r << "/"
            << note_f1 << "\n";
}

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
    } else if (arg == "--frame-thresh") {
      opts.frame_thresh =
          std::stof(RequireValue(i, argc, argv, "--frame-thresh"));
    } else if (arg == "--onset-thresh") {
      opts.onset_thresh =
          std::stof(RequireValue(i, argc, argv, "--onset-thresh"));
    } else if (arg == "--soft-onsets") {
      opts.soft_onsets = true;
    } else if (arg == "--cosine-lr") {
      opts.cosine_lr = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: train_cqt_cnn [--epochs N] [--train-clips N] "
                   "[--val-clips N]\n"
                << "                     [--batch-size N] [--lr F] [--seed N]\n"
                << "                     [--frame-pos-weight F] "
                   "[--onset-pos-weight F]\n"
                << "                     [--frame-thresh F] "
                   "[--onset-thresh F]\n"
                << "                     [--soft-onsets] [--cosine-lr]\n"
                << "                     [--output <path.ovtmlw>]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }
  if (opts.epochs <= 0 || opts.batch_size <= 0 || opts.train_clips <= 0 ||
      opts.val_clips <= 0) {
    throw std::invalid_argument(
        "epochs, batch-size, train-clips, and val-clips must be positive.");
  }
  if (!(opts.frame_thresh > 0.0f && opts.frame_thresh < 1.0f) ||
      !(opts.onset_thresh > 0.0f && opts.onset_thresh < 1.0f)) {
    throw std::invalid_argument(
        "frame-thresh and onset-thresh must lie in (0, 1).");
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
    config.frame_threshold = opts.frame_thresh;
    config.onset_threshold = opts.onset_thresh;
    const overtone::spectral::CqtKernelBank bank(
        overtone::cnn_transcriber::MakeCqtConfig(config), 1.0);

    std::cout << "Generating synthetic dataset (train=" << opts.train_clips
              << ", val=" << opts.val_clips
              << ", duration=" << opts.clip_duration_sec
              << "s, soft_onsets=" << (opts.soft_onsets ? "on" : "off")
              << ")...\n";
    overtone::cnn_transcriber::DatasetSpec train_spec;
    train_spec.num_clips = opts.train_clips;
    train_spec.clip_duration_sec = opts.clip_duration_sec;
    train_spec.seed = opts.seed * 1009u + 17u;

    overtone::cnn_transcriber::DatasetSpec val_spec;
    val_spec.num_clips = opts.val_clips;
    val_spec.clip_duration_sec = opts.clip_duration_sec;
    val_spec.seed = opts.seed * 2027u + 911u;

    const std::vector<overtone::cnn_transcriber::DatasetClip> train_clips =
        overtone::cnn_transcriber::GenerateSyntheticDatasetWithOptions(
            config, bank, train_spec, opts.soft_onsets);
    const std::vector<overtone::cnn_transcriber::DatasetClip> val_clips =
        overtone::cnn_transcriber::GenerateSyntheticDatasetWithOptions(
            config, bank, val_spec, false);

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

    ScheduledAdamW optimizer(model.Parameters(), opts.lr, opts.weight_decay);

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
      float epoch_lr = opts.lr;
      if (opts.cosine_lr) {
        const double progress =
            (opts.epochs > 1)
                ? static_cast<double>(epoch - 1) /
                      static_cast<double>(opts.epochs - 1)
                : 0.0;
        const float min_lr = 0.05f * opts.lr;
        epoch_lr =
            min_lr +
            0.5f * (opts.lr - min_lr) *
                static_cast<float>(1.0 + std::cos(std::numbers::pi * progress));
        optimizer.SetLearningRate(epoch_lr);
      }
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
    if (best_epoch > 0) {
      model.LoadWeights(opts.output_path);
    }
    PrintThresholdSweep(model, val_clips, config);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "train_cqt_cnn error: " << e.what() << "\n";
    return 1;
  }
}
