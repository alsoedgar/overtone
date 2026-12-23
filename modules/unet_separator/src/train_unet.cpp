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
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "dataset.h"
#include "overtone/core/dsp.h"
#include "overtone/ml/losses.h"
#include "overtone/ml/optimizer.h"
#include "overtone/unet_separator/spectral_unet.h"

namespace {

using overtone::core::StemSet;
using overtone::ml::AdamConfig;
using overtone::ml::AdamOptimizer;
using overtone::ml::MseLoss;
using overtone::ml::Tensor;
using overtone::unet_separator::BandMapping;
using overtone::unet_separator::BuildBandMapping;
using overtone::unet_separator::EvaluateSdrDb;
using overtone::unet_separator::ExtractPatchesFromClips;
using overtone::unet_separator::GenerateSyntheticClip;
using overtone::unet_separator::kNumStems;
using overtone::unet_separator::kStemBass;
using overtone::unet_separator::kStemDrums;
using overtone::unet_separator::kStemOther;
using overtone::unet_separator::kStemVocals;
using overtone::unet_separator::SpectralPatchSample;
using overtone::unet_separator::SpectralUNet;
using overtone::unet_separator::StemName;
using overtone::unet_separator::SyntheticClip;
using overtone::unet_separator::UNetConfig;
using overtone::unet_separator::UNetSeparator;

struct TrainArgs {
  int epochs = 24;
  int train_clips = 24;
  int val_clips = 6;
  float lr = 4e-3f;
  std::uint32_t seed = 42;
  double clip_duration_sec = 1.6;
  float mag_weight = 0.0f;
  int stride_frames = 0;  // 0 uses config.patch_frames.
  bool augment = false;
  bool cosine_lr = false;
  std::string output = "modules/unet_separator/models/unet_synth.ovtmlw";
};

enum class ParseStatus {
  kOk,
  kHelp,
  kError,
};

ParseStatus ParseArgs(int argc, char** argv, TrainArgs& args) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto need_value = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        return nullptr;
      }
      return argv[++i];
    };

    if (flag == "--epochs") {
      const char* v = need_value("--epochs");
      if (!v) return ParseStatus::kError;
      args.epochs = std::atoi(v);
    } else if (flag == "--train-clips") {
      const char* v = need_value("--train-clips");
      if (!v) return ParseStatus::kError;
      args.train_clips = std::atoi(v);
    } else if (flag == "--val-clips") {
      const char* v = need_value("--val-clips");
      if (!v) return ParseStatus::kError;
      args.val_clips = std::atoi(v);
    } else if (flag == "--lr") {
      const char* v = need_value("--lr");
      if (!v) return ParseStatus::kError;
      args.lr = static_cast<float>(std::atof(v));
    } else if (flag == "--seed") {
      const char* v = need_value("--seed");
      if (!v) return ParseStatus::kError;
      args.seed = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (flag == "--duration") {
      const char* v = need_value("--duration");
      if (!v) return ParseStatus::kError;
      args.clip_duration_sec = std::atof(v);
    } else if (flag == "--mag-weight") {
      const char* v = need_value("--mag-weight");
      if (!v) return ParseStatus::kError;
      args.mag_weight = static_cast<float>(std::atof(v));
    } else if (flag == "--stride") {
      const char* v = need_value("--stride");
      if (!v) return ParseStatus::kError;
      args.stride_frames = std::atoi(v);
    } else if (flag == "--augment") {
      args.augment = true;
    } else if (flag == "--cosine-lr") {
      args.cosine_lr = true;
    } else if (flag == "--output") {
      const char* v = need_value("--output");
      if (!v) return ParseStatus::kError;
      args.output = v;
    } else if (flag == "--help" || flag == "-h") {
      std::cout << "Usage: train_unet [--epochs N] [--train-clips N] "
                   "[--val-clips N] [--lr F] [--seed U] [--duration SEC] "
                   "[--mag-weight F] [--stride N] [--augment] [--cosine-lr] "
                   "[--output PATH]\n";
      return ParseStatus::kHelp;
    } else {
      std::cerr << "Unknown argument: " << flag << "\n";
      return ParseStatus::kError;
    }
  }
  if (args.epochs <= 0 || args.train_clips <= 0 || args.val_clips <= 0 ||
      args.lr <= 0.0f || args.clip_duration_sec <= 0.2 ||
      args.mag_weight < 0.0f || args.stride_frames < 0) {
    std::cerr << "Invalid hyperparameter values.\n";
    return ParseStatus::kError;
  }
  return ParseStatus::kOk;
}

// Computes MSE against ideal ratio masks, optionally weighted per TF bin by
// (0.1 + mag_weight * input_mag) so active harmonic and transient bins
// dominate.
float WeightedMaskMseLoss(const Tensor& pred, const Tensor& target,
                          const Tensor& input_mag, float mag_weight,
                          Tensor& d_pred) {
  if (mag_weight <= 0.0f) {
    return MseLoss(pred, target, d_pred);
  }
  d_pred = Tensor(pred.n, pred.c, pred.h, pred.w);
  const std::size_t hw =
      static_cast<std::size_t>(pred.h) * static_cast<std::size_t>(pred.w);
  const std::size_t c_sz = static_cast<std::size_t>(pred.c);
  double weighted_sq_sum = 0.0;
  double weight_sum_per_ch = 0.0;
  // Compute w once per TF pixel across all channels instead of C times.
  for (int ni = 0; ni < pred.n; ++ni) {
    const std::size_t in_base = static_cast<std::size_t>(ni) * hw;
    const std::size_t n_base = static_cast<std::size_t>(ni) * c_sz * hw;
    for (std::size_t p = 0; p < hw; ++p) {
      const float w = 0.1f + mag_weight * input_mag.data[in_base + p];
      weight_sum_per_ch += static_cast<double>(w);
      for (std::size_t ci = 0; ci < c_sz; ++ci) {
        const std::size_t idx = n_base + ci * hw + p;
        const float diff = pred.data[idx] - target.data[idx];
        weighted_sq_sum += static_cast<double>(w * diff * diff);
        d_pred.data[idx] = w * diff;
      }
    }
  }
  const double weight_sum = weight_sum_per_ch * static_cast<double>(pred.c);
  const float scale =
      (weight_sum > 0.0) ? static_cast<float>(2.0 / weight_sum) : 0.0f;
  for (float& g : d_pred.data) {
    g *= scale;
  }
  return (weight_sum > 0.0) ? static_cast<float>(weighted_sq_sum / weight_sum)
                            : 0.0f;
}

struct ValMetrics {
  float weighted_loss = 0.0f;
  float unweighted_mse = 0.0f;
};

ValMetrics EvaluateMaskLoss(const SpectralUNet& model,
                            const std::vector<SpectralPatchSample>& patches,
                            float mag_weight) {
  if (patches.empty()) return {};
  double weighted_sum = 0.0;
  double unweighted_sum = 0.0;
  Tensor d_pred;
  for (const SpectralPatchSample& p : patches) {
    const Tensor pred = model.ForwardInference(p.input);
    unweighted_sum += static_cast<double>(MseLoss(pred, p.target, d_pred));
    if (mag_weight > 0.0f) {
      weighted_sum += static_cast<double>(WeightedMaskMseLoss(
          pred, p.target, p.input, mag_weight, d_pred));
    }
  }
  const double inv = 1.0 / static_cast<double>(patches.size());
  const float unweighted = static_cast<float>(unweighted_sum * inv);
  const float weighted =
      (mag_weight > 0.0f) ? static_cast<float>(weighted_sum * inv) : unweighted;
  return {weighted, unweighted};
}

struct EvalSummary {
  std::array<double, kNumStems> stem_sdr = {0.0, 0.0, 0.0, 0.0};
  double mute_vocals_sdr = 0.0;
  double half_vocals_sdr = 0.0;
};

EvalSummary EvaluateDatasetSdr(const SpectralUNet& model,
                               const UNetConfig& config,
                               const std::vector<SyntheticClip>& clips) {
  EvalSummary out;
  if (clips.empty()) return out;
  const UNetSeparator sep(model, config);
  for (const SyntheticClip& clip : clips) {
    const StemSet est = sep.Separate(clip.mix);
    out.stem_sdr[kStemVocals] += EvaluateSdrDb(clip.stems.vocals, est.vocals);
    out.stem_sdr[kStemBass] += EvaluateSdrDb(clip.stems.bass, est.bass);
    out.stem_sdr[kStemDrums] += EvaluateSdrDb(clip.stems.drums, est.drums);
    out.stem_sdr[kStemOther] += EvaluateSdrDb(clip.stems.other, est.other);

    overtone::core::AudioBuffer ref_mute = clip.mix;
    overtone::core::AudioBuffer est_mute = clip.mix;
    overtone::core::AudioBuffer ref_half = clip.mix;
    overtone::core::AudioBuffer est_half = clip.mix;
    for (std::size_t i = 0; i < clip.mix.samples.size(); ++i) {
      const float rv = clip.stems.vocals.samples[i];
      const float ev = est.vocals.samples[i];
      ref_mute.samples[i] -= rv;
      est_mute.samples[i] -= ev;
      ref_half.samples[i] -= 0.5f * rv;
      est_half.samples[i] -= 0.5f * ev;
    }
    out.mute_vocals_sdr += EvaluateSdrDb(ref_mute, est_mute);
    out.half_vocals_sdr += EvaluateSdrDb(ref_half, est_half);
  }
  const double inv_n = 1.0 / static_cast<double>(clips.size());
  for (double& v : out.stem_sdr) {
    v *= inv_n;
  }
  out.mute_vocals_sdr *= inv_n;
  out.half_vocals_sdr *= inv_n;
  return out;
}

std::array<double, kNumStems> EvaluateOracleIrmSdr(
    const UNetConfig& config, const BandMapping& mapping,
    const std::vector<SyntheticClip>& clips) {
  std::array<double, kNumStems> sums = {0.0, 0.0, 0.0, 0.0};
  if (clips.empty()) return sums;
  const std::size_t pad = static_cast<std::size_t>(config.fft_size);
  auto pad_audio = [pad](const overtone::core::AudioBuffer& src) {
    overtone::core::AudioBuffer out;
    out.sample_rate = src.sample_rate;
    out.channels = 1;
    out.samples.assign(src.num_frames() + 2 * pad, 0.0f);
    std::copy(src.samples.begin(), src.samples.end(),
              out.samples.begin() + static_cast<std::ptrdiff_t>(pad));
    return out;
  };
  for (const SyntheticClip& clip : clips) {
    const std::size_t orig_frames = clip.mix.num_frames();
    const overtone::core::AudioBuffer mix_pad = pad_audio(clip.mix);
    const overtone::core::Spectrogram mix_spec =
        overtone::core::Stft(mix_pad, config.fft_size, config.hop_size,
                             overtone::core::WindowType::kHann);
    const int nf = mix_spec.num_frames;
    const int nb = mix_spec.num_bins;
    const int fb = config.freq_bins;
    const std::vector<float> sp[kNumStems] = {
        overtone::unet_separator::ComputeBandPower(
            overtone::core::Stft(pad_audio(clip.stems.vocals), config.fft_size,
                            config.hop_size, overtone::core::WindowType::kHann),
            mapping),
        overtone::unet_separator::ComputeBandPower(
            overtone::core::Stft(pad_audio(clip.stems.bass), config.fft_size,
                            config.hop_size, overtone::core::WindowType::kHann),
            mapping),
        overtone::unet_separator::ComputeBandPower(
            overtone::core::Stft(pad_audio(clip.stems.drums), config.fft_size,
                            config.hop_size, overtone::core::WindowType::kHann),
            mapping),
        overtone::unet_separator::ComputeBandPower(
            overtone::core::Stft(pad_audio(clip.stems.other), config.fft_size,
                            config.hop_size, overtone::core::WindowType::kHann),
            mapping),
    };
    const std::size_t band_plane =
        static_cast<std::size_t>(nf) * static_cast<std::size_t>(fb);
    std::vector<float> band_masks(
        static_cast<std::size_t>(kNumStems) * band_plane, 0.25f);
    for (std::size_t i = 0; i < band_plane; ++i) {
      const float tot = sp[0][i] + sp[1][i] + sp[2][i] + sp[3][i];
      if (tot > config.eps) {
        const float inv = 1.0f / tot;
        for (int s = 0; s < kNumStems; ++s) {
          band_masks[static_cast<std::size_t>(s) * band_plane + i] =
              sp[s][i] * inv;
        }
      }
    }
    const std::vector<float> full_masks =
        overtone::unet_separator::ExpandAndNormalizeBandMasks(
            band_masks, nf, mapping, config.eps);
    const std::size_t stft_plane =
        static_cast<std::size_t>(nf) * static_cast<std::size_t>(nb);
    const overtone::core::AudioBuffer* refs[kNumStems] = {
        &clip.stems.vocals, &clip.stems.bass, &clip.stems.drums,
        &clip.stems.other};
    for (int s = 0; s < kNumStems; ++s) {
      overtone::core::Spectrogram mspec = mix_spec;
      const std::size_t off = static_cast<std::size_t>(s) * stft_plane;
      for (std::size_t i = 0; i < stft_plane; ++i) {
        mspec.data[i] *= full_masks[off + i];
      }
      const overtone::core::AudioBuffer full_est = overtone::core::Istft(
          mspec, static_cast<int>(mix_pad.num_frames()),
          overtone::core::WindowType::kHann);
      overtone::core::AudioBuffer est;
      est.sample_rate = clip.mix.sample_rate;
      est.channels = 1;
      est.samples.assign(
          full_est.samples.begin() + static_cast<std::ptrdiff_t>(pad),
          full_est.samples.begin() +
              static_cast<std::ptrdiff_t>(pad + orig_frames));
      sums[static_cast<std::size_t>(s)] += EvaluateSdrDb(*refs[s], est);
    }
  }
  const double inv_n = 1.0 / static_cast<double>(clips.size());
  for (double& v : sums) v *= inv_n;
  return sums;
}

void PrintSdrLine(const char* label,
                  const std::array<double, kNumStems>& sdr) {
  const double mean =
      0.25 * (sdr[0] + sdr[1] + sdr[2] + sdr[3]);
  std::cout << label << " SDR (dB):";
  for (int s = 0; s < kNumStems; ++s) {
    std::cout << " " << StemName(s) << "=" << std::fixed << std::setprecision(2)
              << sdr[static_cast<std::size_t>(s)];
  }
  std::cout << " | mean=" << std::fixed << std::setprecision(2) << mean << "\n";
}

void PrintStemMaskStats(const SpectralUNet& model,
                        const std::vector<SpectralPatchSample>& patches) {
  if (patches.empty()) return;
  std::array<double, kNumStems> mse = {0.0, 0.0, 0.0, 0.0};
  std::array<double, kNumStems> t_mean = {0.0, 0.0, 0.0, 0.0};
  std::array<double, kNumStems> p_mean = {0.0, 0.0, 0.0, 0.0};
  std::size_t count = 0;
  for (const SpectralPatchSample& patch : patches) {
    const Tensor pred = model.ForwardInference(patch.input);
    const std::size_t hw =
        static_cast<std::size_t>(pred.h) * static_cast<std::size_t>(pred.w);
    for (int s = 0; s < kNumStems; ++s) {
      const std::size_t off = static_cast<std::size_t>(s) * hw;
      for (std::size_t i = 0; i < hw; ++i) {
        const double p = static_cast<double>(pred.data[off + i]);
        const double t = static_cast<double>(patch.target.data[off + i]);
        const double d = p - t;
        mse[static_cast<std::size_t>(s)] += d * d;
        t_mean[static_cast<std::size_t>(s)] += t;
        p_mean[static_cast<std::size_t>(s)] += p;
      }
    }
    count += hw;
  }
  const double inv = 1.0 / static_cast<double>(count);
  std::cout << "Val per-stem MSE (t_mean -> p_mean):";
  for (int s = 0; s < kNumStems; ++s) {
    const std::size_t si = static_cast<std::size_t>(s);
    std::cout << " " << StemName(s) << "=" << std::fixed << std::setprecision(4)
              << (mse[si] * inv) << "(" << std::setprecision(2)
              << (t_mean[si] * inv) << "->" << (p_mean[si] * inv) << ")";
  }
  std::cout << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  TrainArgs args;
  const ParseStatus status = ParseArgs(argc, argv, args);
  if (status == ParseStatus::kHelp) {
    return 0;
  }
  if (status != ParseStatus::kOk) {
    return 1;
  }

  const auto start_time = std::chrono::steady_clock::now();
  const UNetConfig config;
  const BandMapping mapping = BuildBandMapping(config);

  std::vector<SyntheticClip> train_clips;
  train_clips.reserve(static_cast<std::size_t>(args.train_clips));
  for (int i = 0; i < args.train_clips; ++i) {
    train_clips.push_back(GenerateSyntheticClip(
        args.seed + 1000u + static_cast<std::uint32_t>(i),
        config.sample_rate, args.clip_duration_sec, args.augment));
  }

  std::vector<SyntheticClip> val_clips;
  val_clips.reserve(static_cast<std::size_t>(args.val_clips));
  for (int i = 0; i < args.val_clips; ++i) {
    val_clips.push_back(GenerateSyntheticClip(
        args.seed + 100000u + static_cast<std::uint32_t>(i),
        config.sample_rate, args.clip_duration_sec));
  }

  const int train_stride =
      (args.stride_frames > 0) ? args.stride_frames : config.patch_frames;
  const std::vector<SpectralPatchSample> train_patches =
      ExtractPatchesFromClips(train_clips, config, mapping, train_stride);
  const std::vector<SpectralPatchSample> val_patches =
      ExtractPatchesFromClips(val_clips, config, mapping, config.patch_frames);

  if (train_patches.empty() || val_patches.empty()) {
    std::cerr << "No complete patches. Increase --duration.\n";
    return 1;
  }
  SpectralUNet model(args.seed, config.leaky_alpha);
  std::size_t param_count = 0;
  for (const auto* p : model.Parameters()) {
    param_count += p->value.size();
  }

  std::cout << "SpectralUNet trainer: params=" << param_count
            << " train_patches=" << train_patches.size()
            << " val_patches=" << val_patches.size()
            << " epochs=" << args.epochs << " lr=" << args.lr
            << " cosine_lr=" << (args.cosine_lr ? "on" : "off")
            << " mag_weight=" << args.mag_weight
            << " stride=" << train_stride << " seed=" << args.seed << "\n";

  const ValMetrics init_val =
      EvaluateMaskLoss(model, val_patches, args.mag_weight);
  const EvalSummary init_eval = EvaluateDatasetSdr(model, config, val_clips);
  const auto oracle_sdr = EvaluateOracleIrmSdr(config, mapping, val_clips);
  PrintSdrLine("Oracle", oracle_sdr);
  std::cout << "Before training | val_loss=" << std::fixed
            << std::setprecision(5) << init_val.weighted_loss
            << " | val_mse=" << init_val.unweighted_mse << "\n";
  PrintSdrLine("Before", init_eval.stem_sdr);
  std::cout << "Before remix SDR (dB): mute_vocals=" << std::fixed
            << std::setprecision(2) << init_eval.mute_vocals_sdr
            << " half_vocals=" << init_eval.half_vocals_sdr << "\n";

  AdamConfig adam_cfg;
  adam_cfg.learning_rate = args.lr;
  adam_cfg.grad_clip_norm = 5.0f;
  auto params = model.Parameters();
  AdamOptimizer optimizer(params, adam_cfg);

  std::vector<std::vector<float>> prev_weights;
  if (args.cosine_lr) {
    prev_weights.resize(params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
      prev_weights[i].resize(params[i]->value.data.size());
    }
  }

  std::vector<std::size_t> order(train_patches.size());
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 shuffle_rng(args.seed + 777u);
  Tensor d_pred;

  float best_val_loss = init_val.weighted_loss;
  float best_val_mse = init_val.unweighted_mse;
  SpectralUNet best_model(args.seed, config.leaky_alpha);
  model.CopyWeightsTo(best_model);

  for (int epoch = 1; epoch <= args.epochs; ++epoch) {
    const double cosine_t =
        static_cast<double>(epoch - 1) /
        static_cast<double>(std::max(1, args.epochs - 1));
    const double lr_scale =
        args.cosine_lr
            ? (0.05 + 0.95 * 0.5 * (1.0 + std::cos(std::numbers::pi *
                                                   cosine_t)))
            : 1.0;

    std::shuffle(order.begin(), order.end(), shuffle_rng);
    double train_loss_sum = 0.0;
    for (std::size_t idx : order) {
      const SpectralPatchSample& patch = train_patches[idx];
      optimizer.ZeroGrad();
      const Tensor pred = model.Forward(patch.input);
      const float loss = WeightedMaskMseLoss(pred, patch.target, patch.input,
                                             args.mag_weight, d_pred);
      model.Backward(d_pred);
      if (args.cosine_lr && lr_scale < 1.0) {
        for (std::size_t i = 0; i < params.size(); ++i) {
          prev_weights[i] = params[i]->value.data;
        }
        optimizer.Step();
        // Since AdamOptimizer uses weight_decay == 0, linearly scaling the
        // step delta applies exact cosine LR decay without touching m/v state.
        for (std::size_t i = 0; i < params.size(); ++i) {
          auto& w = params[i]->value.data;
          const auto& prev = prev_weights[i];
          for (std::size_t j = 0; j < w.size(); ++j) {
            const double p = static_cast<double>(prev[j]);
            w[j] = static_cast<float>(
                p + lr_scale * (static_cast<double>(w[j]) - p));
          }
        }
      } else {
        optimizer.Step();
      }
      train_loss_sum += static_cast<double>(loss);
    }

    const float train_loss =
        static_cast<float>(train_loss_sum / static_cast<double>(order.size()));
    const ValMetrics val =
        EvaluateMaskLoss(model, val_patches, args.mag_weight);
    if (val.weighted_loss < best_val_loss) {
      best_val_loss = val.weighted_loss;
      best_val_mse = val.unweighted_mse;
      model.CopyWeightsTo(best_model);
    }

    std::cout << "Epoch " << std::setw(2) << epoch << "/" << args.epochs
              << " | lr=" << std::scientific << std::setprecision(2)
              << (static_cast<double>(args.lr) * lr_scale)
              << " | train_loss=" << std::fixed << std::setprecision(5)
              << train_loss << " | val_loss=" << val.weighted_loss
              << " | val_mse=" << val.unweighted_mse << "\n";
  }

  best_model.CopyWeightsTo(model);
  const EvalSummary final_eval = EvaluateDatasetSdr(model, config, val_clips);
  const double elapsed_sec = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();

  std::cout << "After training (best checkpoint) | val_loss=" << std::fixed
            << std::setprecision(5) << best_val_loss
            << " | val_mse=" << best_val_mse
            << " | elapsed=" << std::setprecision(2) << elapsed_sec << "s\n";
  PrintSdrLine("After ", final_eval.stem_sdr);
  std::cout << "After  remix SDR (dB): mute_vocals=" << std::fixed
            << std::setprecision(2) << final_eval.mute_vocals_sdr
            << " half_vocals=" << final_eval.half_vocals_sdr << "\n";
  PrintStemMaskStats(model, val_patches);

  const std::filesystem::path out_path(args.output);
  if (out_path.has_parent_path()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  model.SaveWeights(args.output);
  const auto file_bytes = std::filesystem::file_size(out_path);
  std::cout << "Saved checkpoint: " << args.output << " (" << file_bytes
            << " bytes)\n";
  return 0;
}
