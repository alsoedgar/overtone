#include "overtone/unet_separator/spectral_unet.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/ml/serialization.h"

namespace overtone::unet_separator {
namespace {

using overtone::core::AudioBuffer;
using overtone::core::IsPowerOfTwo;
using overtone::core::Istft;
using overtone::core::ResampleAudio;
using overtone::core::Spectrogram;
using overtone::core::StemSet;
using overtone::core::Stft;
using overtone::core::WindowType;
using overtone::ml::ConcatChannels;
using overtone::ml::Parameter;
using overtone::ml::SplitChannelsGrad;
using overtone::ml::Tensor;

constexpr float kSilencePeakThreshold = 1e-12f;
constexpr double kSdrEpsilon = 1e-12;

double HzToMel(double hz) {
  return 2595.0 * std::log10(1.0 + hz / 700.0);
}

double MelToHz(double mel) {
  return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

AudioBuffer MakeZeroBuffer(int sample_rate, int channels, std::size_t frames) {
  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = channels;
  if (channels > 0 && frames > 0) {
    out.samples.assign(frames * static_cast<std::size_t>(channels), 0.0f);
  }
  return out;
}

AudioBuffer InterleaveChannels(const std::vector<AudioBuffer>& channels,
                               int sample_rate, std::size_t num_frames) {
  const int num_ch = static_cast<int>(channels.size());
  AudioBuffer out = MakeZeroBuffer(sample_rate, num_ch, num_frames);
  for (int ch = 0; ch < num_ch; ++ch) {
    const auto& src = channels[static_cast<std::size_t>(ch)].samples;
    const std::size_t copy_n = std::min(num_frames, src.size());
    for (std::size_t i = 0; i < copy_n; ++i) {
      out.at(i, ch) = src[i];
    }
  }
  return out;
}

Spectrogram MakeEmptyLike(const Spectrogram& ref) {
  Spectrogram out;
  out.sample_rate = ref.sample_rate;
  out.fft_size = ref.fft_size;
  out.hop_size = ref.hop_size;
  out.num_frames = ref.num_frames;
  out.num_bins = ref.num_bins;
  out.data.assign(ref.data.size(), {0.0f, 0.0f});
  return out;
}

std::vector<float> ComputeJointBandMag(const std::vector<Spectrogram>& specs,
                                       const BandMapping& mapping) {
  const int num_frames = specs[0].num_frames;
  const int freq_bins = mapping.freq_bins;
  const std::size_t num_ch = specs.size();
  const float inv_ch = 1.0f / static_cast<float>(num_ch);
  std::vector<float> band_mag(
      static_cast<std::size_t>(num_frames) *
          static_cast<std::size_t>(freq_bins),
      0.0f);

  for (int f = 0; f < num_frames; ++f) {
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(freq_bins);
    for (int b = 0; b < freq_bins; ++b) {
      const int k0 = mapping.band_start[static_cast<std::size_t>(b)];
      const int k1 = mapping.band_end[static_cast<std::size_t>(b)];
      float power = 0.0f;
      for (int k = k0; k < k1; ++k) {
        float bin_pow = 0.0f;
        for (std::size_t ch = 0; ch < num_ch; ++ch) {
          bin_pow += specs[ch].Power(f, k);
        }
        power += bin_pow * inv_ch;
      }
      band_mag[row + static_cast<std::size_t>(b)] = std::sqrt(power);
    }
  }
  return band_mag;
}

std::vector<float> MakePatchWindow(int patch_frames) {
  std::vector<float> w(static_cast<std::size_t>(patch_frames), 1.0f);
  if (patch_frames <= 1) return w;
  for (int t = 0; t < patch_frames; ++t) {
    const double phase =
        (static_cast<double>(t) + 0.5) / static_cast<double>(patch_frames);
    const float hann = static_cast<float>(
        0.5 - 0.5 * std::cos(2.0 * std::numbers::pi_v<double> * phase));
    w[static_cast<std::size_t>(t)] = std::max(0.1f, hann);
  }
  return w;
}

Tensor AddTensors(const Tensor& a, const Tensor& b) {
  if (!a.HasSameShape(b)) {
    throw std::invalid_argument("AddTensors: shape mismatch.");
  }
  Tensor out(a.n, a.c, a.h, a.w);
  for (std::size_t i = 0; i < a.size(); ++i) {
    out.data[i] = a.data[i] + b.data[i];
  }
  return out;
}

}  // namespace

const char* StemName(int stem_index) {
  switch (stem_index) {
    case kStemVocals:
      return "vocals";
    case kStemBass:
      return "bass";
    case kStemDrums:
      return "drums";
    case kStemOther:
      return "other";
    default:
      return "unknown";
  }
}

void ValidateUNetConfig(const UNetConfig& config) {
  if (config.sample_rate <= 0) {
    throw std::invalid_argument("UNetConfig::sample_rate must be positive.");
  }
  if (config.fft_size < 16 ||
      !IsPowerOfTwo(static_cast<std::size_t>(config.fft_size))) {
    throw std::invalid_argument(
        "UNetConfig::fft_size must be a power of two >= 16.");
  }
  if (config.hop_size <= 0) {
    throw std::invalid_argument("UNetConfig::hop_size must be positive.");
  }
  if (config.patch_frames < 4 || (config.patch_frames % 4) != 0) {
    throw std::invalid_argument(
        "UNetConfig::patch_frames must be >= 4 and divisible by 4.");
  }
  if (config.freq_bins < 4 || (config.freq_bins % 4) != 0 ||
      config.freq_bins > config.stft_bins()) {
    throw std::invalid_argument(
        "UNetConfig::freq_bins must be >= 4, divisible by 4, and <= "
        "stft_bins.");
  }
  if (!std::isfinite(config.log_scale) || config.log_scale <= 0.0f) {
    throw std::invalid_argument(
        "UNetConfig::log_scale must be finite and positive.");
  }
  if (!std::isfinite(config.eps) || config.eps <= 0.0f) {
    throw std::invalid_argument("UNetConfig::eps must be finite and positive.");
  }
}

BandMapping BuildBandMapping(const UNetConfig& config) {
  ValidateUNetConfig(config);
  BandMapping mapping;
  mapping.stft_bins = config.stft_bins();
  mapping.freq_bins = config.freq_bins;
  mapping.band_start.resize(static_cast<std::size_t>(config.freq_bins));
  mapping.band_end.resize(static_cast<std::size_t>(config.freq_bins));
  mapping.band_center.resize(static_cast<std::size_t>(config.freq_bins));

  const double nyquist = 0.5 * static_cast<double>(config.sample_rate);
  const double mel_max = HzToMel(nyquist);
  const double bin_hz = static_cast<double>(config.sample_rate) /
                        static_cast<double>(config.fft_size);

  std::vector<int> edges(static_cast<std::size_t>(config.freq_bins + 1), 0);
  edges[0] = 0;
  edges[static_cast<std::size_t>(config.freq_bins)] = mapping.stft_bins;

  for (int b = 1; b < config.freq_bins; ++b) {
    const double mel = mel_max * static_cast<double>(b) /
                       static_cast<double>(config.freq_bins);
    const int ideal = static_cast<int>(std::llround(MelToHz(mel) / bin_hz));
    // Guarantee every band covers at least one STFT bin.
    const int min_edge = edges[static_cast<std::size_t>(b - 1)] + 1;
    const int max_edge = mapping.stft_bins - (config.freq_bins - b);
    edges[static_cast<std::size_t>(b)] = std::clamp(ideal, min_edge, max_edge);
  }

  for (int b = 0; b < config.freq_bins; ++b) {
    const std::size_t bs = static_cast<std::size_t>(b);
    mapping.band_start[bs] = edges[bs];
    mapping.band_end[bs] = edges[bs + 1];
    mapping.band_center[bs] =
        0.5f * static_cast<float>(edges[bs] + edges[bs + 1] - 1);
  }
  return mapping;
}

std::vector<float> ComputeBandPower(const Spectrogram& spec,
                                    const BandMapping& mapping) {
  if (spec.num_bins != mapping.stft_bins) {
    throw std::invalid_argument(
        "ComputeBandPower: spectrogram bin count does not match BandMapping.");
  }
  std::vector<float> power(
      static_cast<std::size_t>(spec.num_frames) *
          static_cast<std::size_t>(mapping.freq_bins),
      0.0f);
  for (int f = 0; f < spec.num_frames; ++f) {
    const std::size_t row = static_cast<std::size_t>(f) *
                            static_cast<std::size_t>(mapping.freq_bins);
    for (int b = 0; b < mapping.freq_bins; ++b) {
      const int k0 = mapping.band_start[static_cast<std::size_t>(b)];
      const int k1 = mapping.band_end[static_cast<std::size_t>(b)];
      float sum = 0.0f;
      for (int k = k0; k < k1; ++k) {
        sum += spec.Power(f, k);
      }
      power[row + static_cast<std::size_t>(b)] = sum;
    }
  }
  return power;
}

Tensor BuildNormalizedPatchInput(const std::vector<float>& band_mag,
                                 int total_frames, int start_frame,
                                 int patch_frames, int freq_bins,
                                 float log_scale) {
  Tensor input = Tensor::Zeros(1, 1, freq_bins, patch_frames);
  float peak = 0.0f;
  for (int t = 0; t < patch_frames; ++t) {
    const int f = start_frame + t;
    if (f < 0 || f >= total_frames) continue;
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(freq_bins);
    for (int b = 0; b < freq_bins; ++b) {
      peak = std::max(peak, band_mag[row + static_cast<std::size_t>(b)]);
    }
  }
  if (peak <= 1e-6f) {
    return input;
  }

  // Exact gain invariance: f(g * mag) == f(mag) for any g * peak > 1e-6.
  const float inv_peak = 1.0f / peak;
  const float inv_denom = 1.0f / std::log1p(log_scale);
  for (int t = 0; t < patch_frames; ++t) {
    const int f = start_frame + t;
    if (f < 0 || f >= total_frames) continue;
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(freq_bins);
    for (int b = 0; b < freq_bins; ++b) {
      const float norm_mag =
          band_mag[row + static_cast<std::size_t>(b)] * inv_peak;
      input.at(0, 0, b, t) = std::log1p(log_scale * norm_mag) * inv_denom;
    }
  }
  return input;
}

std::vector<float> ExpandAndNormalizeBandMasks(
    const std::vector<float>& band_masks, int num_frames,
    const BandMapping& mapping, float eps) {
  const int freq_bins = mapping.freq_bins;
  const int stft_bins = mapping.stft_bins;
  const std::size_t expected_in =
      static_cast<std::size_t>(kNumStems) *
      static_cast<std::size_t>(num_frames) *
      static_cast<std::size_t>(freq_bins);
  if (band_masks.size() != expected_in) {
    throw std::invalid_argument(
        "ExpandAndNormalizeBandMasks: input mask size mismatch.");
  }

  // Precompute piecewise-linear interpolation weights between band centers.
  std::vector<int> left_band(static_cast<std::size_t>(stft_bins), 0);
  std::vector<int> right_band(static_cast<std::size_t>(stft_bins), 0);
  std::vector<float> right_weight(static_cast<std::size_t>(stft_bins), 0.0f);

  int b_cur = 0;
  for (int k = 0; k < stft_bins; ++k) {
    const float kf = static_cast<float>(k);
    if (kf <= mapping.band_center[0]) {
      left_band[static_cast<std::size_t>(k)] = 0;
      right_band[static_cast<std::size_t>(k)] = 0;
      right_weight[static_cast<std::size_t>(k)] = 0.0f;
      continue;
    }
    if (kf >= mapping.band_center[static_cast<std::size_t>(freq_bins - 1)]) {
      left_band[static_cast<std::size_t>(k)] = freq_bins - 1;
      right_band[static_cast<std::size_t>(k)] = freq_bins - 1;
      right_weight[static_cast<std::size_t>(k)] = 0.0f;
      continue;
    }
    while (b_cur + 1 < freq_bins &&
           mapping.band_center[static_cast<std::size_t>(b_cur + 1)] < kf) {
      ++b_cur;
    }
    const float c0 = mapping.band_center[static_cast<std::size_t>(b_cur)];
    const float c1 = mapping.band_center[static_cast<std::size_t>(b_cur + 1)];
    const float t = (c1 > c0) ? ((kf - c0) / (c1 - c0)) : 0.0f;
    left_band[static_cast<std::size_t>(k)] = b_cur;
    right_band[static_cast<std::size_t>(k)] = b_cur + 1;
    right_weight[static_cast<std::size_t>(k)] = t;
  }

  const std::size_t band_plane = static_cast<std::size_t>(num_frames) *
                                 static_cast<std::size_t>(freq_bins);
  const std::size_t stft_plane = static_cast<std::size_t>(num_frames) *
                                 static_cast<std::size_t>(stft_bins);
  std::vector<float> full_masks(
      static_cast<std::size_t>(kNumStems) * stft_plane, 0.0f);

  for (int f = 0; f < num_frames; ++f) {
    const std::size_t b_row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(freq_bins);
    const std::size_t s_row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(stft_bins);
    for (int k = 0; k < stft_bins; ++k) {
      const std::size_t ks = static_cast<std::size_t>(k);
      const int lb = left_band[ks];
      const int rb = right_band[ks];
      const float rw = right_weight[ks];
      const float lw = 1.0f - rw;

      float vals[kNumStems] = {};
      float sum = 0.0f;
      for (int s = 0; s < kNumStems; ++s) {
        const std::size_t offset =
            static_cast<std::size_t>(s) * band_plane + b_row;
        const float v = std::max(
            0.0f, lw * band_masks[offset + static_cast<std::size_t>(lb)] +
                      rw * band_masks[offset + static_cast<std::size_t>(rb)]);
        vals[s] = v;
        sum += v;
      }

      if (sum > eps) {
        const float inv_sum = 1.0f / sum;
        for (int s = 0; s < kNumStems; ++s) {
          full_masks[static_cast<std::size_t>(s) * stft_plane + s_row + ks] =
              vals[s] * inv_sum;
        }
      } else {
        constexpr float kUniform = 1.0f / static_cast<float>(kNumStems);
        for (int s = 0; s < kNumStems; ++s) {
          full_masks[static_cast<std::size_t>(s) * stft_plane + s_row + ks] =
              kUniform;
        }
      }
    }
  }
  return full_masks;
}

SpectralUNet::SpectralUNet(std::uint32_t seed, float leaky_alpha)
    : leaky_alpha_(leaky_alpha),
      enc1_conv_(1, 8, 3, 1, 1, seed + 1u, "enc1.conv"),
      enc1_act_(leaky_alpha),
      enc2_conv_(8, 12, 3, 1, 1, seed + 2u, "enc2.conv"),
      enc2_act_(leaky_alpha),
      bottleneck_conv_(12, 16, 3, 1, 1, seed + 3u, "bottleneck.conv"),
      bottleneck_act_(leaky_alpha),
      dec2_conv_(28, 12, 3, 1, 1, seed + 4u, "dec2.conv"),
      dec2_act_(leaky_alpha),
      dec1_conv_(20, 8, 3, 1, 1, seed + 5u, "dec1.conv"),
      dec1_act_(leaky_alpha),
      head_conv_(8, kNumStems, 1, 1, 0, seed + 6u, "head.conv") {
}

Tensor SpectralUNet::Forward(const Tensor& input) {
  if (input.n <= 0 || input.c != 1 || input.h < 4 || input.w < 4 ||
      (input.h % 4) != 0 || (input.w % 4) != 0) {
    throw std::invalid_argument(
        "SpectralUNet::Forward: expects [N, 1, H, W] with H, W >= 4 and "
        "divisible by 4.");
  }

  const Tensor skip1 = enc1_act_.Forward(enc1_conv_.Forward(input));
  const Tensor pool1 = enc1_pool_.Forward(skip1);

  const Tensor skip2 = enc2_act_.Forward(enc2_conv_.Forward(pool1));
  const Tensor pool2 = enc2_pool_.Forward(skip2);

  const Tensor bottleneck =
      bottleneck_act_.Forward(bottleneck_conv_.Forward(pool2));

  const Tensor up2 = dec2_up_.Forward(bottleneck, skip2.h, skip2.w);
  cached_u2_ch_ = up2.c;
  const Tensor cat2 = ConcatChannels(up2, skip2);
  const Tensor dec2 = dec2_act_.Forward(dec2_conv_.Forward(cat2));

  const Tensor up1 = dec1_up_.Forward(dec2, skip1.h, skip1.w);
  cached_u1_ch_ = up1.c;
  const Tensor cat1 = ConcatChannels(up1, skip1);
  const Tensor dec1 = dec1_act_.Forward(dec1_conv_.Forward(cat1));

  return head_act_.Forward(head_conv_.Forward(dec1));
}

Tensor SpectralUNet::ForwardInference(const Tensor& input) const {
  if (input.n <= 0 || input.c != 1 || input.h < 4 || input.w < 4 ||
      (input.h % 4) != 0 || (input.w % 4) != 0) {
    throw std::invalid_argument(
        "SpectralUNet::ForwardInference: expects [N, 1, H, W] with H, W >= 4 "
        "and divisible by 4.");
  }

  Tensor skip1;
  enc1_conv_.ForwardInference(input, skip1);
  enc1_act_.ForwardInPlace(skip1);
  Tensor pool1;
  enc1_pool_.ForwardInference(skip1, pool1);

  Tensor skip2;
  enc2_conv_.ForwardInference(pool1, skip2);
  enc2_act_.ForwardInPlace(skip2);
  Tensor pool2;
  enc2_pool_.ForwardInference(skip2, pool2);

  Tensor bottleneck;
  bottleneck_conv_.ForwardInference(pool2, bottleneck);
  bottleneck_act_.ForwardInPlace(bottleneck);

  Tensor up2;
  dec2_up_.ForwardInference(bottleneck, skip2.h, skip2.w, up2);
  const Tensor cat2 = ConcatChannels(up2, skip2);
  Tensor dec2;
  dec2_conv_.ForwardInference(cat2, dec2);
  dec2_act_.ForwardInPlace(dec2);

  Tensor up1;
  dec1_up_.ForwardInference(dec2, skip1.h, skip1.w, up1);
  const Tensor cat1 = ConcatChannels(up1, skip1);
  Tensor dec1;
  dec1_conv_.ForwardInference(cat1, dec1);
  dec1_act_.ForwardInPlace(dec1);

  Tensor out;
  head_conv_.ForwardInference(dec1, out);
  head_act_.ForwardInPlace(out);
  return out;
}

Tensor SpectralUNet::Backward(const Tensor& d_out) {
  const Tensor d_head = head_conv_.Backward(head_act_.Backward(d_out));
  const Tensor d_cat1 = dec1_conv_.Backward(dec1_act_.Backward(d_head));

  Tensor d_up1;
  Tensor d_skip1_dec;
  SplitChannelsGrad(d_cat1, cached_u1_ch_, d_up1, d_skip1_dec);
  const Tensor d_dec2 = dec1_up_.Backward(d_up1);

  const Tensor d_cat2 = dec2_conv_.Backward(dec2_act_.Backward(d_dec2));
  Tensor d_up2;
  Tensor d_skip2_dec;
  SplitChannelsGrad(d_cat2, cached_u2_ch_, d_up2, d_skip2_dec);
  const Tensor d_bottleneck = dec2_up_.Backward(d_up2);

  const Tensor d_pool2 =
      bottleneck_conv_.Backward(bottleneck_act_.Backward(d_bottleneck));
  const Tensor d_skip2_pool = enc2_pool_.Backward(d_pool2);
  const Tensor d_skip2 = AddTensors(d_skip2_pool, d_skip2_dec);

  const Tensor d_pool1 = enc2_conv_.Backward(enc2_act_.Backward(d_skip2));
  const Tensor d_skip1_pool = enc1_pool_.Backward(d_pool1);
  const Tensor d_skip1 = AddTensors(d_skip1_pool, d_skip1_dec);

  return enc1_conv_.Backward(enc1_act_.Backward(d_skip1));
}

std::vector<Parameter*> SpectralUNet::Parameters() {
  std::vector<Parameter*> all;
  auto append = [&all](std::vector<Parameter*> part) {
    all.insert(all.end(), part.begin(), part.end());
  };
  append(enc1_conv_.Parameters());
  append(enc2_conv_.Parameters());
  append(bottleneck_conv_.Parameters());
  append(dec2_conv_.Parameters());
  append(dec1_conv_.Parameters());
  append(head_conv_.Parameters());
  return all;
}

std::vector<const Parameter*> SpectralUNet::Parameters() const {
  return {
      &enc1_conv_.weight(),       &enc1_conv_.bias(),
      &enc2_conv_.weight(),       &enc2_conv_.bias(),
      &bottleneck_conv_.weight(), &bottleneck_conv_.bias(),
      &dec2_conv_.weight(),       &dec2_conv_.bias(),
      &dec1_conv_.weight(),       &dec1_conv_.bias(),
      &head_conv_.weight(),       &head_conv_.bias(),
  };
}

void SpectralUNet::ZeroGrad() {
  for (Parameter* p : Parameters()) {
    p->value.ZeroGrad();
  }
}

void SpectralUNet::CopyWeightsTo(SpectralUNet& target) const {
  const auto src = Parameters();
  auto dst = target.Parameters();
  if (src.size() != dst.size()) {
    throw std::runtime_error(
        "SpectralUNet::CopyWeightsTo: param count mismatch.");
  }
  for (std::size_t i = 0; i < src.size(); ++i) {
    dst[i]->value.data = src[i]->value.data;
    dst[i]->value.EnsureGrad();
  }
}

void SpectralUNet::SaveWeights(const std::string& path) const {
  const auto const_params = Parameters();
  std::vector<Parameter*> mutable_ptrs;
  mutable_ptrs.reserve(const_params.size());
  for (const Parameter* p : const_params) {
    mutable_ptrs.push_back(const_cast<Parameter*>(p));
  }
  overtone::ml::SaveWeights(path, mutable_ptrs);
}

void SpectralUNet::LoadWeights(const std::string& path) {
  auto params = Parameters();
  overtone::ml::LoadWeights(path, params);
}

UNetSeparator::UNetSeparator(UNetConfig config)
    : config_(config),
      mapping_(BuildBandMapping(config_)),
      model_(42, config_.leaky_alpha) {
}

UNetSeparator::UNetSeparator(const SpectralUNet& model, UNetConfig config)
    : config_(config),
      mapping_(BuildBandMapping(config_)),
      model_(42, model.leaky_alpha()) {
  model.CopyWeightsTo(model_);
}

UNetSeparator::UNetSeparator(const std::string& weights_path, UNetConfig config)
    : config_(config),
      mapping_(BuildBandMapping(config_)),
      model_(42, config_.leaky_alpha) {
  LoadWeights(weights_path);
}

std::string UNetSeparator::Name() const { return "SpectralUNet-4Stem"; }

void UNetSeparator::LoadWeights(const std::string& weights_path) {
  model_.LoadWeights(weights_path);
}

StemSet UNetSeparator::Separate(const AudioBuffer& mix) const {
  StemSet stems;
  const std::size_t orig_frames = mix.num_frames();
  if (mix.empty() || orig_frames == 0) {
    stems.vocals = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    stems.bass = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    stems.drums = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    stems.other = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    return stems;
  }
  const float peak = mix.PeakAbs();
  if (!std::isfinite(peak) || peak <= kSilencePeakThreshold) {
    stems.vocals = MakeZeroBuffer(mix.sample_rate, mix.channels, orig_frames);
    stems.bass = MakeZeroBuffer(mix.sample_rate, mix.channels, orig_frames);
    stems.drums = MakeZeroBuffer(mix.sample_rate, mix.channels, orig_frames);
    stems.other = MakeZeroBuffer(mix.sample_rate, mix.channels, orig_frames);
    return stems;
  }

  const bool needs_resample = (mix.sample_rate != config_.sample_rate);
  const AudioBuffer work_mix =
      needs_resample ? ResampleAudio(mix, config_.sample_rate) : mix;
  const std::size_t work_frames = work_mix.num_frames();
  const int num_ch = work_mix.channels;

  // Pad by fft_size on both sides so every real sample lies in the interior
  // constant-overlap-add region of the Hann STFT/ISTFT (win_sq_sum == 1.5).
  const std::size_t pad = static_cast<std::size_t>(config_.fft_size);
  const std::size_t padded_frames = work_frames + 2 * pad;

  std::vector<Spectrogram> specs;
  specs.reserve(static_cast<std::size_t>(num_ch));
  for (int ch = 0; ch < num_ch; ++ch) {
    AudioBuffer padded = MakeZeroBuffer(config_.sample_rate, 1, padded_frames);
    if (num_ch == 1) {
      std::copy(work_mix.samples.begin(), work_mix.samples.end(),
                padded.samples.begin() + static_cast<std::ptrdiff_t>(pad));
    } else {
      for (std::size_t i = 0; i < work_frames; ++i) {
        padded.samples[pad + i] = work_mix.at(i, ch);
      }
    }
    specs.push_back(
        Stft(padded, config_.fft_size, config_.hop_size, WindowType::kHann));
  }

  const int num_frames = specs[0].num_frames;
  const int num_bins = specs[0].num_bins;
  const int freq_bins = config_.freq_bins;
  const int patch_frames = config_.patch_frames;
  const std::vector<float> band_mag = ComputeJointBandMag(specs, mapping_);

  const std::size_t band_plane = static_cast<std::size_t>(num_frames) *
                                 static_cast<std::size_t>(freq_bins);
  std::vector<float> mask_accum(
      static_cast<std::size_t>(kNumStems) * band_plane, 0.0f);
  std::vector<float> weight_accum(static_cast<std::size_t>(num_frames), 0.0f);

  std::vector<int> starts;
  if (num_frames <= patch_frames) {
    starts.push_back(0);
  } else {
    const int stride = std::max(1, patch_frames / 2);
    for (int s = 0; s + patch_frames < num_frames; s += stride) {
      starts.push_back(s);
    }
    starts.push_back(num_frames - patch_frames);
  }

  const std::vector<float> patch_window = MakePatchWindow(patch_frames);
  for (int start : starts) {
    const Tensor patch_in =
        BuildNormalizedPatchInput(band_mag, num_frames, start, patch_frames,
                                  freq_bins, config_.log_scale);
    const Tensor patch_out = model_.ForwardInference(patch_in);

    const int valid_t = std::min(patch_frames, num_frames - start);
    for (int t = 0; t < valid_t; ++t) {
      const float w = patch_window[static_cast<std::size_t>(t)];
      const int f = start + t;
      weight_accum[static_cast<std::size_t>(f)] += w;
      const std::size_t f_row =
          static_cast<std::size_t>(f) * static_cast<std::size_t>(freq_bins);
      for (int s = 0; s < kNumStems; ++s) {
        const std::size_t s_off = static_cast<std::size_t>(s) * band_plane;
        for (int b = 0; b < freq_bins; ++b) {
          mask_accum[s_off + f_row + static_cast<std::size_t>(b)] +=
              w * patch_out.at(0, s, b, t);
        }
      }
    }
  }

  for (int f = 0; f < num_frames; ++f) {
    const float inv_w =
        1.0f / std::max(weight_accum[static_cast<std::size_t>(f)], config_.eps);
    const std::size_t f_row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(freq_bins);
    for (int s = 0; s < kNumStems; ++s) {
      const std::size_t s_off = static_cast<std::size_t>(s) * band_plane;
      for (int b = 0; b < freq_bins; ++b) {
        mask_accum[s_off + f_row + static_cast<std::size_t>(b)] *= inv_w;
      }
    }
  }

  std::vector<float> full_masks = ExpandAndNormalizeBandMasks(
      mask_accum, num_frames, mapping_, config_.eps);
  const std::size_t stft_plane =
      static_cast<std::size_t>(num_frames) * static_cast<std::size_t>(num_bins);
  const int expected_padded_frames = static_cast<int>(padded_frames);

  if (num_ch == 2) {
    // The network sees channel magnitudes only. Estimate positive L/R
    // correlation over three frames to keep wide instruments in the backing
    // track. Leave a floor for panned sources and roll off upper bass spill.
    const auto bins = static_cast<std::size_t>(num_bins);
    const float hz_per_bin = 0.5f * config_.sample_rate / (num_bins - 1);
    auto stereo_power = [&](std::size_t i) {
      const auto& left = specs[0].data[i];
      const auto& right = specs[1].data[i];
      return std::pair{std::norm(left) + std::norm(right),
                       2.0f * (left * std::conj(right)).real()};
    };
    for (std::size_t i = 0; i < stft_plane; ++i) {
      const auto [p0, c0] = stereo_power(i < bins ? i : i - bins);
      const auto [p1, c1] = stereo_power(i);
      const auto [p2, c2] = stereo_power(i + bins >= stft_plane ? i : i + bins);
      const float power = p0 + 2.0f * p1 + p2;
      const float projected = c0 + 2.0f * c1 + c2;
      const float center = std::clamp(projected / std::max(1e-24f, power),
                                      0.0f, 1.0f);
      const float confidence = center * center;
      full_masks[kStemVocals * stft_plane + i] *= 0.20f + 0.80f * confidence;
      const float hz = static_cast<float>(i % bins) * hz_per_bin;
      const float rolloff = std::clamp((hz - 125.0f) / 250.0f, 0.0f, 1.0f);
      full_masks[kStemBass * stft_plane + i] *=
          (0.35f + 0.65f * confidence) * (1.0f - 0.65f * rolloff);
      full_masks[kStemDrums * stft_plane + i] *= 0.70f + 0.30f * confidence;
    }
  }

  auto reconstruct_stem = [&](int stem_idx) -> AudioBuffer {
    const std::size_t s_off = static_cast<std::size_t>(stem_idx) * stft_plane;
    std::vector<AudioBuffer> ch_buffers(static_cast<std::size_t>(num_ch));
    for (int ch = 0; ch < num_ch; ++ch) {
      const Spectrogram& src = specs[static_cast<std::size_t>(ch)];
      Spectrogram masked = MakeEmptyLike(src);
      for (std::size_t i = 0; i < stft_plane; ++i) {
        masked.data[i] = src.data[i] * full_masks[s_off + i];
      }
      const AudioBuffer full_ch =
          Istft(masked, expected_padded_frames, WindowType::kHann);
      AudioBuffer cropped = MakeZeroBuffer(config_.sample_rate, 1, work_frames);
      std::copy_n(full_ch.samples.begin() + static_cast<std::ptrdiff_t>(pad),
                  work_frames, cropped.samples.begin());
      ch_buffers[static_cast<std::size_t>(ch)] = std::move(cropped);
    }
    AudioBuffer stem =
        InterleaveChannels(ch_buffers, config_.sample_rate, work_frames);
    if (needs_resample) {
      stem = ResampleAudio(stem, mix.sample_rate);
      stem.samples.resize(orig_frames * static_cast<std::size_t>(mix.channels),
                          0.0f);
      stem.sample_rate = mix.sample_rate;
      stem.channels = mix.channels;
    }
    return stem;
  };

  stems.vocals = reconstruct_stem(kStemVocals);
  stems.bass = reconstruct_stem(kStemBass);
  stems.drums = reconstruct_stem(kStemDrums);
  // A downsampled network cannot recover the full input bandwidth. Keep
  // those frequencies and any overlap-add error in the backing track.
  stems.other = mix;
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    stems.other.samples[i] -= stems.vocals.samples[i] + stems.bass.samples[i] +
                              stems.drums.samples[i];
  }
  return stems;
}

double EvaluateSdrDb(const AudioBuffer& ref, const AudioBuffer& est) {
  const std::size_t count = std::min(ref.samples.size(), est.samples.size());
  if (count == 0) return 0.0;
  double sig_energy = 0.0;
  double err_energy = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double r = static_cast<double>(ref.samples[i]);
    const double e = static_cast<double>(est.samples[i]);
    const double diff = r - e;
    sig_energy += r * r;
    err_energy += diff * diff;
  }
  return 10.0 *
         std::log10((sig_energy + kSdrEpsilon) / (err_energy + kSdrEpsilon));
}

}  // namespace overtone::unet_separator
