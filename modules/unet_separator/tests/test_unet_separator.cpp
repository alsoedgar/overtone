#include "dataset.h"
#include "mna/ml/losses.h"
#include "mna/ml/optimizer.h"
#include "mna/test/check.h"
#include "mna/unet_separator/spectral_unet.h"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <random>
#include <vector>

namespace {

using mna::core::AudioBuffer;
using mna::core::StemSet;
using mna::ml::AdamConfig;
using mna::ml::AdamOptimizer;
using mna::ml::MseLoss;
using mna::ml::Parameter;
using mna::ml::Tensor;
using mna::unet_separator::BandMapping;
using mna::unet_separator::BuildBandMapping;
using mna::unet_separator::EvaluateSdrDb;
using mna::unet_separator::ExtractPatchesFromClips;
using mna::unet_separator::GenerateSyntheticClip;
using mna::unet_separator::kNumStems;
using mna::unet_separator::kStemBass;
using mna::unet_separator::kStemDrums;
using mna::unet_separator::kStemOther;
using mna::unet_separator::kStemVocals;
using mna::unet_separator::SpectralPatchSample;
using mna::unet_separator::SpectralUNet;
using mna::unet_separator::SyntheticClip;
using mna::unet_separator::UNetConfig;
using mna::unet_separator::UNetSeparator;

double GradL2Norm(const Tensor& t) {
  double sum = 0.0;
  for (float g : t.grad) {
    sum += static_cast<double>(g) * static_cast<double>(g);
  }
  return std::sqrt(sum);
}

bool AllFinite(const std::vector<float>& values) {
  for (float v : values) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

double MeanSdrDb(const StemSet& ref, const StemSet& est) {
  return 0.25 * (EvaluateSdrDb(ref.vocals, est.vocals) +
                 EvaluateSdrDb(ref.bass, est.bass) +
                 EvaluateSdrDb(ref.drums, est.drums) +
                 EvaluateSdrDb(ref.other, est.other));
}

struct TempFileGuard {
  std::filesystem::path path;
  ~TempFileGuard() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

}  // namespace

MNA_TEST(unet_shapes_and_finite_nonzero_gradients) {
  SpectralUNet model(123, 0.1f);
  Tensor input(2, 1, 16, 8);
  std::mt19937 rng(456);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (float& v : input.data) v = dist(rng);

  const Tensor pred = model.Forward(input);
  MNA_EXPECT_EQ(pred.n, 2);
  MNA_EXPECT_EQ(pred.c, kNumStems);
  MNA_EXPECT_EQ(pred.h, 16);
  MNA_EXPECT_EQ(pred.w, 8);
  for (float v : pred.data) {
    MNA_EXPECT_TRUE(std::isfinite(v));
    MNA_EXPECT_TRUE(v > 0.0f && v < 1.0f);
  }

  Tensor target(2, kNumStems, 16, 8);
  for (float& v : target.data) v = dist(rng);

  model.ZeroGrad();
  Tensor d_pred;
  const float loss = MseLoss(pred, target, d_pred);
  MNA_EXPECT_TRUE(std::isfinite(loss) && loss > 0.0f);

  const Tensor d_in = model.Backward(d_pred);
  MNA_EXPECT_TRUE(d_in.HasSameShape(input));
  MNA_EXPECT_TRUE(AllFinite(d_in.data));

  for (const Parameter* p : model.Parameters()) {
    MNA_EXPECT_TRUE(AllFinite(p->value.grad));
    MNA_EXPECT_TRUE(GradL2Norm(p->value) > 0.0);
  }

  // Spot-check analytical gradient against central finite differences across
  // encoder, bottleneck, decoder, skip path, and output head.
  const float eps = 5e-3f;
  auto eval_loss = [&]() -> double {
    const Tensor p = model.Forward(input);
    Tensor unused;
    return static_cast<double>(MseLoss(p, target, unused));
  };
  for (Parameter* p : model.Parameters()) {
    const std::size_t idx = p->value.data.size() / 2;
    const float orig = p->value.data[idx];
    const double analytical = static_cast<double>(p->value.grad[idx]);
    p->value.data[idx] = orig + eps;
    const double fp = eval_loss();
    p->value.data[idx] = orig - eps;
    const double fm = eval_loss();
    p->value.data[idx] = orig;
    const double numerical = (fp - fm) / (2.0 * static_cast<double>(eps));
    const double tol = std::max(5e-4, 5e-2 * std::max(std::abs(analytical),
                                                      std::abs(numerical)));
    MNA_EXPECT_NEAR(analytical, numerical, tol);
  }
}

MNA_TEST(unet_weight_save_load_roundtrip) {
  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() / "mna_unet_roundtrip_test.mnamlw";
  TempFileGuard guard{tmp_path};

  SpectralUNet src(77, 0.1f);
  Tensor input(1, 1, 64, 16);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input.data[i] = static_cast<float>(i % 19) / 18.0f;
  }
  const Tensor expected = src.Forward(input);
  src.SaveWeights(tmp_path.string());

  SpectralUNet dst(999, 0.1f);
  dst.LoadWeights(tmp_path.string());
  const Tensor actual = dst.Forward(input);

  MNA_EXPECT_TRUE(actual.HasSameShape(expected));
  for (std::size_t i = 0; i < expected.size(); ++i) {
    MNA_EXPECT_NEAR(actual.data[i], expected.data[i], 0.0);
  }
}

MNA_TEST(unet_short_training_decreases_loss_and_lifts_val_accuracy) {
  const UNetConfig config;
  const BandMapping mapping = BuildBandMapping(config);
  const std::vector<SyntheticClip> train_clips = {
      GenerateSyntheticClip(2001, config.sample_rate, 0.8),
      GenerateSyntheticClip(2002, config.sample_rate, 0.8),
      GenerateSyntheticClip(2003, config.sample_rate, 0.8),
  };
  const std::vector<SyntheticClip> val_clips = {
      GenerateSyntheticClip(9001, config.sample_rate, 0.8),
  };

  const std::vector<SpectralPatchSample> train_patches =
      ExtractPatchesFromClips(train_clips, config, mapping, config.patch_frames);
  const std::vector<SpectralPatchSample> val_patches =
      ExtractPatchesFromClips(val_clips, config, mapping, config.patch_frames);
  MNA_EXPECT_TRUE(train_patches.size() >= 6);
  MNA_EXPECT_TRUE(val_patches.size() >= 2);

  SpectralUNet model(42, config.leaky_alpha);
  auto eval_loss_and_acc = [&](const std::vector<SpectralPatchSample>& set) {
    double mse = 0.0;
    std::size_t correct = 0;
    std::size_t total = 0;
    Tensor d_pred;
    for (const SpectralPatchSample& p : set) {
      const Tensor pred = model.Forward(p.input);
      mse += static_cast<double>(MseLoss(pred, p.target, d_pred));
      for (int h = 0; h < pred.h; ++h) {
        for (int w = 0; w < pred.w; ++w) {
          int best_p = 0;
          int best_t = 0;
          for (int s = 1; s < kNumStems; ++s) {
            if (pred.at(0, s, h, w) > pred.at(0, best_p, h, w)) best_p = s;
            if (p.target.at(0, s, h, w) > p.target.at(0, best_t, h, w)) {
              best_t = s;
            }
          }
          if (best_p == best_t) ++correct;
          ++total;
        }
      }
    }
    return std::pair<double, double>{
        mse / static_cast<double>(set.size()),
        static_cast<double>(correct) / static_cast<double>(total)};
  };

  const auto before_train = eval_loss_and_acc(train_patches);
  const auto before_val = eval_loss_and_acc(val_patches);

  AdamConfig adam_cfg;
  adam_cfg.learning_rate = 5e-3f;
  AdamOptimizer opt(model.Parameters(), adam_cfg);
  Tensor d_pred;
  for (int epoch = 0; epoch < 6; ++epoch) {
    for (const SpectralPatchSample& p : train_patches) {
      opt.ZeroGrad();
      const Tensor pred = model.Forward(p.input);
      (void)MseLoss(pred, p.target, d_pred);
      model.Backward(d_pred);
      opt.Step();
    }
  }

  const auto after_train = eval_loss_and_acc(train_patches);
  const auto after_val = eval_loss_and_acc(val_patches);

  MNA_EXPECT_TRUE(after_train.first < before_train.first);
  MNA_EXPECT_TRUE(after_val.first < before_val.first);
  MNA_EXPECT_TRUE(after_val.second > before_val.second);
}

MNA_TEST(unet_separator_partition_of_unity_and_trained_sdr_gain) {
  const UNetConfig config;
  const SyntheticClip test_clip =
      GenerateSyntheticClip(250001, config.sample_rate, 1.4);

  const SpectralUNet untrained(42, config.leaky_alpha);
  const UNetSeparator untrained_sep(untrained, config);
  const StemSet untrained_stems = untrained_sep.Separate(test_clip.mix);
  const double untrained_sdr = MeanSdrDb(test_clip.stems, untrained_stems);

  MNA_EXPECT_TRUE(std::filesystem::exists(MNA_UNET_MODEL_PATH));
  const UNetSeparator trained_sep(MNA_UNET_MODEL_PATH, config);
  const StemSet stems = trained_sep.Separate(test_clip.mix);

  const std::size_t n = test_clip.mix.num_frames();
  MNA_EXPECT_EQ(stems.vocals.num_frames(), n);
  MNA_EXPECT_EQ(stems.bass.num_frames(), n);
  MNA_EXPECT_EQ(stems.drums.num_frames(), n);
  MNA_EXPECT_EQ(stems.other.num_frames(), n);
  MNA_EXPECT_EQ(stems.vocals.sample_rate, test_clip.mix.sample_rate);
  MNA_EXPECT_EQ(stems.bass.sample_rate, test_clip.mix.sample_rate);
  MNA_EXPECT_EQ(stems.drums.sample_rate, test_clip.mix.sample_rate);
  MNA_EXPECT_EQ(stems.other.sample_rate, test_clip.mix.sample_rate);

  // Partition-of-unity sum reconstructs the mixture cleanly.
  AudioBuffer sum;
  sum.sample_rate = test_clip.mix.sample_rate;
  sum.channels = test_clip.mix.channels;
  sum.samples.resize(test_clip.mix.samples.size(), 0.0f);
  for (std::size_t i = 0; i < sum.samples.size(); ++i) {
    sum.samples[i] = stems.vocals.samples[i] + stems.bass.samples[i] +
                     stems.drums.samples[i] + stems.other.samples[i];
  }
  const double recon_sdr = EvaluateSdrDb(test_clip.mix, sum);
  MNA_EXPECT_TRUE(recon_sdr > 40.0);

  const double trained_sdr = MeanSdrDb(test_clip.stems, stems);
  MNA_EXPECT_TRUE(trained_sdr > untrained_sdr + 2.0);
}

MNA_MAIN()
