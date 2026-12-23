#ifndef OVT_UNET_SEPARATOR_SPECTRAL_UNET_H_
#define OVT_UNET_SEPARATOR_SPECTRAL_UNET_H_


#include <cstdint>
#include <string>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/ml/layers.h"
#include "overtone/ml/tensor.h"

namespace overtone::unet_separator {

// Stem channel order across masks, tensors, and metrics.
constexpr int kNumStems = 4;
constexpr int kStemVocals = 0;
constexpr int kStemBass = 1;
constexpr int kStemDrums = 2;
constexpr int kStemOther = 3;

const char* StemName(int stem_index);

struct UNetConfig {
  int sample_rate = 16000;
  int fft_size = 512;
  int hop_size = 128;
  int patch_frames = 16;
  int freq_bins = 64;
  float leaky_alpha = 0.1f;
  float log_scale = 4.0f;
  float eps = 1e-8f;

  int stft_bins() const { return fft_size / 2 + 1; }
};

void ValidateUNetConfig(const UNetConfig& config);

// Monotone mel-spaced partition of [0, stft_bins) into freq_bins non-empty
// contiguous intervals, with centers for smooth mask expansion back to STFT.
struct BandMapping {
  int stft_bins = 0;
  int freq_bins = 0;
  std::vector<int> band_start;
  std::vector<int> band_end;     // Exclusive upper bin index.
  std::vector<float> band_center;
};

BandMapping BuildBandMapping(const UNetConfig& config);

// Pools STFT power [num_frames, stft_bins] into [num_frames, freq_bins].
std::vector<float> ComputeBandPower(const overtone::core::Spectrogram& spec,
                                    const BandMapping& mapping);

// Builds gain-invariant log-compressed patch input [1, 1, freq_bins, frames].
overtone::ml::Tensor BuildNormalizedPatchInput(
    const std::vector<float>& band_mag, int total_frames, int start_frame,
    int patch_frames, int freq_bins, float log_scale);

// Smoothly interpolates [num_frames, freq_bins] masks for kNumStems back to
// [num_frames, stft_bins] and renormalizes so stem masks sum to 1 per TF bin.
std::vector<float> ExpandAndNormalizeBandMasks(
    const std::vector<float>& band_masks, int num_frames,
    const BandMapping& mapping, float eps);

// Compact pure-C++20 2D spectral U-Net:
//   Enc1: Conv2d(1->8, k3, p1) + LeakyReLU -> MaxPool2d (skip1: [N,8,F,T])
//   Enc2: Conv2d(8->12, k3, p1) + LeakyReLU -> MaxPool2d
//         (skip2: [N,12,F/2,T/2])
//   Bottleneck: Conv2d(12->16, k3, p1) + LeakyReLU
//   Dec2: Upsample2d -> Concat(skip2) [28ch] -> Conv2d(28->12, k3, p1) +
//         LeakyReLU
//   Dec1: Upsample2d -> Concat(skip1) [20ch] -> Conv2d(20->8, k3, p1) +
//         LeakyReLU
//   Head: Conv2d(8->4, k1, p0) + Sigmoid
class SpectralUNet {
 public:
  explicit SpectralUNet(std::uint32_t seed = 42, float leaky_alpha = 0.1f);

  // Input shape: [N, 1, H, W] with H, W >= 4 and divisible by 4.
  // Output shape: [N, 4, H, W] with mask values in (0, 1).
  overtone::ml::Tensor Forward(const overtone::ml::Tensor& input);
  // Thread-safe inference pass without caching training activations.
  overtone::ml::Tensor ForwardInference(
      const overtone::ml::Tensor& input) const;
  overtone::ml::Tensor Backward(const overtone::ml::Tensor& d_out);

  std::vector<overtone::ml::Parameter*> Parameters();
  std::vector<const overtone::ml::Parameter*> Parameters() const;
  void ZeroGrad();
  void CopyWeightsTo(SpectralUNet& target) const;

  void SaveWeights(const std::string& path) const;
  void LoadWeights(const std::string& path);

  float leaky_alpha() const { return leaky_alpha_; }

 private:
  float leaky_alpha_ = 0.1f;

  overtone::ml::Conv2d enc1_conv_;
  overtone::ml::LeakyReLu enc1_act_;
  overtone::ml::MaxPool2d2x2 enc1_pool_;

  overtone::ml::Conv2d enc2_conv_;
  overtone::ml::LeakyReLu enc2_act_;
  overtone::ml::MaxPool2d2x2 enc2_pool_;

  overtone::ml::Conv2d bottleneck_conv_;
  overtone::ml::LeakyReLu bottleneck_act_;

  overtone::ml::Upsample2dNearest dec2_up_;
  overtone::ml::Conv2d dec2_conv_;
  overtone::ml::LeakyReLu dec2_act_;

  overtone::ml::Upsample2dNearest dec1_up_;
  overtone::ml::Conv2d dec1_conv_;
  overtone::ml::LeakyReLu dec1_act_;

  overtone::ml::Conv2d head_conv_;
  overtone::ml::Sigmoid head_act_;

  int cached_u2_ch_ = 0;
  int cached_u1_ch_ = 0;
};

// Sliding-window 4-stem source separator backed by SpectralUNet masks.
class UNetSeparator : public overtone::core::Separator {
 public:
  explicit UNetSeparator(UNetConfig config = {});
  explicit UNetSeparator(const SpectralUNet& model, UNetConfig config = {});
  explicit UNetSeparator(const std::string& weights_path,
                         UNetConfig config = {});

  std::string Name() const override;
  overtone::core::StemSet Separate(
      const overtone::core::AudioBuffer& mix) const override;

  void LoadWeights(const std::string& weights_path);
  const UNetConfig& config() const { return config_; }
  const SpectralUNet& model() const { return model_; }
  SpectralUNet& model() { return model_; }

 private:
  UNetConfig config_;
  BandMapping mapping_;
  SpectralUNet model_;
};

// Global energy-ratio SDR in dB:
// 10 * log10((||ref||^2 + eps) / (||ref - est||^2 + eps)).
double EvaluateSdrDb(const overtone::core::AudioBuffer& ref,
                     const overtone::core::AudioBuffer& est);

}  // namespace overtone::unet_separator

#endif  // OVT_UNET_SEPARATOR_SPECTRAL_UNET_H_
