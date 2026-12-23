#include "overtone/cnn_transcriber/cqt_cnn.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "overtone/ml/serialization.h"

namespace overtone::cnn_transcriber {
namespace {

constexpr int kInputChannels = 3;
constexpr int kConv1Channels = 12;
constexpr int kConv2Channels = 16;
constexpr int kConv3Channels = 4;
constexpr float kLeakyAlpha = 0.1f;
constexpr int kMinOnsetGapFrames = 3;
constexpr float kMinVelocity = 0.15f;
constexpr float kSilencePeakFloor = 1e-4f;

void ValidateConfig(const CqtCnnConfig& config) {
  if (config.sample_rate <= 0 || config.hop_size <= 0) {
    throw std::invalid_argument(
        "CqtCnnConfig: sample_rate and hop_size must be positive.");
  }
  if (config.num_pitches <= 0 || config.bins_per_semitone <= 0) {
    throw std::invalid_argument(
        "CqtCnnConfig: num_pitches and bins_per_semitone must be positive.");
  }
  if (config.context_frames <= 0 || (config.context_frames % 2) == 0) {
    throw std::invalid_argument(
        "CqtCnnConfig: context_frames must be a positive odd integer.");
  }
  if (!std::isfinite(config.log_compression) ||
      config.log_compression <= 0.0f) {
    throw std::invalid_argument(
        "CqtCnnConfig: log_compression must be finite and positive.");
  }
}

void SliceColumnsInto(const overtone::ml::Tensor& input, int start_w, int width,
                      overtone::ml::Tensor& out) {
  const std::size_t expected = static_cast<std::size_t>(input.n) *
                               static_cast<std::size_t>(input.c) *
                               static_cast<std::size_t>(input.h) *
                               static_cast<std::size_t>(width);
  if (out.n != input.n || out.c != input.c || out.h != input.h ||
      out.w != width || out.data.size() != expected) {
    out = overtone::ml::Tensor(input.n, input.c, input.h, width);
  }
  const std::size_t in_w = static_cast<std::size_t>(input.w);
  const std::size_t out_w = static_cast<std::size_t>(width);
  const std::size_t planes =
      static_cast<std::size_t>(input.n) * static_cast<std::size_t>(input.c);
  for (std::size_t p = 0; p < planes; ++p) {
    const float* in_plane =
        input.data.data() + p * static_cast<std::size_t>(input.h) * in_w;
    float* out_plane =
        out.data.data() + p * static_cast<std::size_t>(input.h) * out_w;
    for (int hi = 0; hi < input.h; ++hi) {
      const float* src = in_plane + static_cast<std::size_t>(hi) * in_w +
                         static_cast<std::size_t>(start_w);
      float* dst = out_plane + static_cast<std::size_t>(hi) * out_w;
      std::copy_n(src, out_w, dst);
    }
  }
}

overtone::ml::Tensor SliceColumns(const overtone::ml::Tensor& input,
                                  int start_w, int width) {
  overtone::ml::Tensor out;
  SliceColumnsInto(input, start_w, width, out);
  return out;
}

void FillContextBatch(const CqtFeatureSet& features,
                      const std::vector<int>& center_frames, int context_frames,
                      overtone::ml::Tensor& batch) {
  const int n = static_cast<int>(center_frames.size());
  const int p_count = features.num_pitches;
  const int half = context_frames / 2;
  const std::size_t expected = static_cast<std::size_t>(n) *
                               static_cast<std::size_t>(kInputChannels) *
                               static_cast<std::size_t>(p_count) *
                               static_cast<std::size_t>(context_frames);
  if (batch.n != n || batch.c != kInputChannels || batch.h != p_count ||
      batch.w != context_frames || batch.data.size() != expected) {
    batch = overtone::ml::Tensor(n, kInputChannels, p_count, context_frames);
  } else {
    std::fill(batch.data.begin(), batch.data.end(), 0.0f);
  }
  for (int ni = 0; ni < n; ++ni) {
    const int center = center_frames[static_cast<std::size_t>(ni)];
    for (int wi = 0; wi < context_frames; ++wi) {
      const int t = center + wi - half;
      if (t < 0 || t >= features.num_frames) {
        continue;
      }
      const std::size_t src_row =
          static_cast<std::size_t>(t) * static_cast<std::size_t>(p_count);
      for (int p = 0; p < p_count; ++p) {
        batch.at(ni, 0, p, wi) = features.mag_ch[src_row + p];
        batch.at(ni, 1, p, wi) = features.delta_pos_ch[src_row + p];
        batch.at(ni, 2, p, wi) = features.harm2_ch[src_row + p];
      }
    }
  }
}

void AccumulateColumnsGrad(const overtone::ml::Tensor& d_strip, int start_w,
                           overtone::ml::Tensor& d_full) {
  const std::size_t strip_w = static_cast<std::size_t>(d_strip.w);
  const std::size_t full_w = static_cast<std::size_t>(d_full.w);
  const std::size_t planes =
      static_cast<std::size_t>(d_strip.n) * static_cast<std::size_t>(d_strip.c);
  for (std::size_t p = 0; p < planes; ++p) {
    const float* src_plane =
        d_strip.data.data() + p * static_cast<std::size_t>(d_strip.h) * strip_w;
    float* dst_plane =
        d_full.data.data() + p * static_cast<std::size_t>(d_full.h) * full_w;
    for (int hi = 0; hi < d_strip.h; ++hi) {
      const float* src = src_plane + static_cast<std::size_t>(hi) * strip_w;
      float* dst = dst_plane + static_cast<std::size_t>(hi) * full_w +
                   static_cast<std::size_t>(start_w);
      for (std::size_t wi = 0; wi < strip_w; ++wi) {
        dst[wi] += src[wi];
      }
    }
  }
}

void FillHeadBias(overtone::ml::Parameter& bias, float value) {
  std::fill(bias.value.data.begin(), bias.value.data.end(), value);
}

}  // namespace

float Sigmoid(float x) {
  if (x >= 0.0f) {
    const float e = std::exp(-x);
    return 1.0f / (1.0f + e);
  }
  const float e = std::exp(x);
  return e / (1.0f + e);
}

overtone::spectral::CqtConfig MakeCqtConfig(const CqtCnnConfig& config) {
  ValidateConfig(config);
  overtone::spectral::CqtConfig cqt_cfg;
  cqt_cfg.sample_rate = config.sample_rate;
  cqt_cfg.hop_size = config.hop_size;
  cqt_cfg.min_midi = config.min_midi;
  // Include one extra octave so every target pitch has a valid 2nd harmonic
  // bin.
  cqt_cfg.num_semitones = config.num_pitches + 12;
  cqt_cfg.bins_per_semitone = config.bins_per_semitone;
  cqt_cfg.sparsity_threshold = 0.005f;
  cqt_cfg.window_type = overtone::core::WindowType::kHann;
  return cqt_cfg;
}

CqtFeatureSet ExtractCqtFeatures(const overtone::core::AudioBuffer& audio,
                                 const CqtCnnConfig& config) {
  overtone::spectral::CqtKernelBank bank(MakeCqtConfig(config), 1.0);
  return ExtractCqtFeatures(audio, bank, config);
}

CqtFeatureSet ExtractCqtFeatures(const overtone::core::AudioBuffer& audio,
                                 const overtone::spectral::CqtKernelBank& bank,
                                 const CqtCnnConfig& config) {
  ValidateConfig(config);
  CqtFeatureSet feat;
  feat.num_pitches = config.num_pitches;
  if (audio.empty()) {
    return feat;
  }

  const overtone::spectral::CqtSpectrogram spec = bank.Compute(audio);
  if (spec.num_frames <= 0 || spec.num_bins <= 0) {
    return feat;
  }

  const int num_frames = spec.num_frames;
  const int num_pitches = config.num_pitches;
  const int bps = config.bins_per_semitone;
  const int total_bins = spec.num_bins;

  feat.num_frames = num_frames;
  const std::size_t out_size = static_cast<std::size_t>(num_frames) *
                               static_cast<std::size_t>(num_pitches);
  feat.mag_ch.assign(out_size, 0.0f);
  feat.delta_pos_ch.assign(out_size, 0.0f);
  feat.harm2_ch.assign(out_size, 0.0f);
  feat.raw_mag.assign(out_size, 0.0f);

  // Max-pool sub-semitone bins when bins_per_semitone > 1 and track clip peak
  // across the extended grid so log compression stays gain-invariant.
  const int num_semi = total_bins / bps;
  const std::size_t grid_size = static_cast<std::size_t>(num_frames) *
                                static_cast<std::size_t>(num_semi);
  std::vector<float> pooled_storage;
  const float* pooled_ptr = nullptr;
  float peak_raw = 0.0f;
  if (bps == 1) {
    pooled_ptr = spec.magnitudes.data();
    for (std::size_t i = 0; i < grid_size; ++i) {
      peak_raw = std::max(peak_raw, pooled_ptr[i]);
    }
  } else {
    pooled_storage.assign(grid_size, 0.0f);
    for (int t = 0; t < num_frames; ++t) {
      const std::size_t dst_row =
          static_cast<std::size_t>(t) * static_cast<std::size_t>(num_semi);
      for (int s = 0; s < num_semi; ++s) {
        float val = 0.0f;
        for (int k = 0; k < bps; ++k) {
          val = std::max(val, spec.mag(t, s * bps + k));
        }
        pooled_storage[dst_row + static_cast<std::size_t>(s)] = val;
        peak_raw = std::max(peak_raw, val);
      }
    }
    pooled_ptr = pooled_storage.data();
  }

  const float inv_peak =
      (peak_raw > kSilencePeakFloor) ? (1.0f / peak_raw) : 0.0f;
  const float log_k = config.log_compression;
  const float inv_log_norm = 1.0f / std::log1p(log_k);

  std::vector<float> log_grid(grid_size, 0.0f);
  if (inv_peak > 0.0f) {
    for (std::size_t i = 0; i < grid_size; ++i) {
      log_grid[i] =
          std::log1p(log_k * pooled_ptr[i] * inv_peak) * inv_log_norm;
    }
  }

  for (int t = 0; t < num_frames; ++t) {
    const std::size_t src_row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_semi);
    const std::size_t prev_row =
        static_cast<std::size_t>(t - 1) * static_cast<std::size_t>(num_semi);
    const std::size_t dst_row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_pitches);
    for (int p = 0; p < num_pitches; ++p) {
      const float cur_raw = (p < num_semi) ? pooled_ptr[src_row + p] : 0.0f;
      const float cur = (p < num_semi) ? log_grid[src_row + p] : 0.0f;
      const float prev =
          (t > 0 && p < num_semi) ? log_grid[prev_row + p] : 0.0f;
      const int harm2_idx = p + 12;
      const float h2 =
          (harm2_idx < num_semi) ? log_grid[src_row + harm2_idx] : 0.0f;

      feat.raw_mag[dst_row + p] = cur_raw;
      feat.mag_ch[dst_row + p] = cur;
      feat.delta_pos_ch[dst_row + p] = std::max(0.0f, cur - prev);
      feat.harm2_ch[dst_row + p] = h2;
    }
  }

  return feat;
}

overtone::ml::Tensor BuildContextBatch(const CqtFeatureSet& features,
                                  const std::vector<int>& center_frames,
                                  int context_frames) {
  if (features.empty() || center_frames.empty()) {
    throw std::invalid_argument(
        "BuildContextBatch: features and center_frames must be non-empty.");
  }
  if (context_frames <= 0 || (context_frames % 2) == 0) {
    throw std::invalid_argument(
        "BuildContextBatch: context_frames must be a positive odd integer.");
  }

  overtone::ml::Tensor batch;
  FillContextBatch(features, center_frames, context_frames, batch);
  return batch;
}

float WeightedBceWithLogitsLoss(const overtone::ml::Tensor& logits,
                                const overtone::ml::Tensor& target,
                                overtone::ml::Tensor& d_logits,
                                float pos_weight) {
  if (!std::isfinite(pos_weight) || pos_weight <= 0.0f) {
    throw std::invalid_argument(
        "WeightedBceWithLogitsLoss: pos_weight must be finite and positive.");
  }
  if (!logits.HasSameShape(target)) {
    throw std::invalid_argument(
        "WeightedBceWithLogitsLoss: pred and target shapes must match.");
  }
  if (logits.empty() || target.empty()) {
    throw std::invalid_argument(
        "WeightedBceWithLogitsLoss: inputs must be non-empty.");
  }
  const std::size_t expected =
      static_cast<std::size_t>(logits.n) * static_cast<std::size_t>(logits.c) *
      static_cast<std::size_t>(logits.h) * static_cast<std::size_t>(logits.w);
  if (logits.data.size() != expected || target.data.size() != expected) {
    throw std::invalid_argument(
        "WeightedBceWithLogitsLoss: tensor data size does not match shape.");
  }
  if (!d_logits.HasSameShape(logits) || d_logits.data.size() != expected) {
    d_logits = overtone::ml::Tensor(logits.n, logits.c, logits.h, logits.w);
  } else {
    d_logits.EnsureGrad();
  }

  const std::size_t count = logits.size();
  const double inv_count = 1.0 / static_cast<double>(count);
  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double z = static_cast<double>(logits.data[i]);
    const double y = static_cast<double>(target.data[i]);
    const double w = (y > 0.5) ? static_cast<double>(pos_weight) : 1.0;
    const double exp_neg_abs = std::exp(-std::abs(z));
    const double bce = std::max(z, 0.0) - z * y + std::log1p(exp_neg_abs);
    const double sig =
        (z >= 0.0) ? (1.0 / (1.0 + exp_neg_abs))
                   : (exp_neg_abs / (1.0 + exp_neg_abs));
    sum += w * bce;
    d_logits.data[i] = static_cast<float>((sig - y) * inv_count * w);
  }
  return static_cast<float>(sum * inv_count);
}

CqtPitchOnsetCnn::CqtPitchOnsetCnn(const CqtCnnConfig& config,
                                   std::uint32_t seed)
    : config_(config),
      conv1_(kInputChannels, kConv1Channels, 3, 1, 1, seed + 1u, "conv1"),
      act1_(kLeakyAlpha),
      conv2_(kConv1Channels, kConv2Channels, 3, 1, 1, seed + 2u, "conv2"),
      act2_(kLeakyAlpha),
      conv3_(kConv2Channels, kConv3Channels, 3, 1, 1, seed + 3u, "conv3"),
      act3_(kLeakyAlpha),
      local_head_(kConv2Channels, 2, 3, 1, 1, seed + 4u, "local_head"),
      frame_head_(kConv3Channels * config.num_pitches, config.num_pitches,
                  seed + 5u, overtone::ml::InitMode::kXavier, "frame_head"),
      onset_head_(kConv3Channels * config.num_pitches, config.num_pitches,
                  seed + 6u, overtone::ml::InitMode::kXavier, "onset_head") {
  ValidateConfig(config_);
  // Negative prior biases match sparse frame/onset targets for stable start.
  FillHeadBias(frame_head_.bias(), -2.0f);
  FillHeadBias(onset_head_.bias(), -3.5f);
}

CnnLogits CqtPitchOnsetCnn::Forward(const overtone::ml::Tensor& input) {
  if (input.c != kInputChannels || input.h != config_.num_pitches ||
      input.w != config_.context_frames) {
    throw std::invalid_argument(
        "CqtPitchOnsetCnn::Forward: expected [N, 3, num_pitches, "
        "context_frames].");
  }

  cached_n_ = input.n;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_center_w_ = input.w / 2;

  const overtone::ml::Tensor h1 = act1_.Forward(conv1_.Forward(input));
  const overtone::ml::Tensor h2 = act2_.Forward(conv2_.Forward(h1));
  const overtone::ml::Tensor h3 = act3_.Forward(conv3_.Forward(h2));
  const overtone::ml::Tensor h3_center = SliceColumns(h3, cached_center_w_, 1);

  // For a k=3, s=1, p=1 head, only columns [center_w - 1, center_w + 1]
  // contribute to the center output column.
  overtone::ml::Tensor local_out;
  int local_col = cached_center_w_;
  if (cached_w_ >= 3) {
    const overtone::ml::Tensor h2_strip =
        SliceColumns(h2, cached_center_w_ - 1, 3);
    local_out = local_head_.Forward(h2_strip);
    local_col = 1;
  } else {
    local_out = local_head_.Forward(h2);
  }
  overtone::ml::Tensor frame_logits = frame_head_.Forward(h3_center);
  overtone::ml::Tensor onset_logits = onset_head_.Forward(h3_center);

  for (int ni = 0; ni < cached_n_; ++ni) {
    for (int p = 0; p < cached_h_; ++p) {
      frame_logits.at(ni, p, 0, 0) += local_out.at(ni, 0, p, local_col);
      onset_logits.at(ni, p, 0, 0) += local_out.at(ni, 1, p, local_col);
    }
  }

  return CnnLogits{std::move(frame_logits), std::move(onset_logits)};
}

overtone::ml::Tensor CqtPitchOnsetCnn::Backward(
    const overtone::ml::Tensor& d_frame_logits,
    const overtone::ml::Tensor& d_onset_logits) {
  if (cached_n_ <= 0) {
    throw std::invalid_argument(
        "CqtPitchOnsetCnn::Backward called before Forward.");
  }

  const overtone::ml::Tensor d_h3_from_frame =
      frame_head_.Backward(d_frame_logits);
  const overtone::ml::Tensor d_h3_from_onset =
      onset_head_.Backward(d_onset_logits);

  overtone::ml::Tensor d_h3_center(cached_n_, kConv3Channels, cached_h_, 1);
  for (std::size_t i = 0; i < d_h3_center.data.size(); ++i) {
    d_h3_center.data[i] = d_h3_from_frame.data[i] + d_h3_from_onset.data[i];
  }

  overtone::ml::Tensor d_h3_full(cached_n_, kConv3Channels, cached_h_,
                                 cached_w_);
  AccumulateColumnsGrad(d_h3_center, cached_center_w_, d_h3_full);

  const overtone::ml::Tensor d_h2_main =
      conv3_.Backward(act3_.Backward(d_h3_full));
  overtone::ml::Tensor d_h2(cached_n_, kConv2Channels, cached_h_, cached_w_);
  if (cached_w_ >= 3) {
    overtone::ml::Tensor d_local(cached_n_, 2, cached_h_, 3);
    for (int ni = 0; ni < cached_n_; ++ni) {
      for (int p = 0; p < cached_h_; ++p) {
        d_local.at(ni, 0, p, 1) = d_frame_logits.at(ni, p, 0, 0);
        d_local.at(ni, 1, p, 1) = d_onset_logits.at(ni, p, 0, 0);
      }
    }
    const overtone::ml::Tensor d_h2_local = local_head_.Backward(d_local);
    std::copy_n(d_h2_main.data.data(), d_h2_main.data.size(), d_h2.data.data());
    AccumulateColumnsGrad(d_h2_local, cached_center_w_ - 1, d_h2);
  } else {
    overtone::ml::Tensor d_local(cached_n_, 2, cached_h_, cached_w_);
    for (int ni = 0; ni < cached_n_; ++ni) {
      for (int p = 0; p < cached_h_; ++p) {
        d_local.at(ni, 0, p, cached_center_w_) = d_frame_logits.at(ni, p, 0, 0);
        d_local.at(ni, 1, p, cached_center_w_) = d_onset_logits.at(ni, p, 0, 0);
      }
    }
    const overtone::ml::Tensor d_h2_local = local_head_.Backward(d_local);
    for (std::size_t i = 0; i < d_h2.data.size(); ++i) {
      d_h2.data[i] = d_h2_main.data[i] + d_h2_local.data[i];
    }
  }

  const overtone::ml::Tensor d_h1 = conv2_.Backward(act2_.Backward(d_h2));
  return conv1_.Backward(act1_.Backward(d_h1));
}

CnnPrediction CqtPitchOnsetCnn::PredictClip(const CqtFeatureSet& features,
                                            int batch_size) {
  CnnPrediction pred;
  pred.num_frames = features.num_frames;
  pred.num_pitches = features.num_pitches;
  if (features.empty()) {
    return pred;
  }
  if (batch_size <= 0) {
    batch_size = 32;
  }

  const int total_frames = features.num_frames;
  const int p_count = features.num_pitches;
  const std::size_t out_size = static_cast<std::size_t>(total_frames) *
                               static_cast<std::size_t>(p_count);
  pred.frame_probs.assign(out_size, 0.0f);
  pred.onset_probs.assign(out_size, 0.0f);

  std::vector<int> frame_indices;
  frame_indices.reserve(static_cast<std::size_t>(batch_size));
  overtone::ml::Tensor batch;
  overtone::ml::Tensor h1;
  overtone::ml::Tensor h2;
  overtone::ml::Tensor h3;
  overtone::ml::Tensor h2_strip;
  overtone::ml::Tensor h3_center;
  overtone::ml::Tensor local_out;
  overtone::ml::Tensor frame_logits;
  overtone::ml::Tensor onset_logits;
  const int center_w = config_.context_frames / 2;
  for (int start = 0; start < total_frames; start += batch_size) {
    const int end = std::min(total_frames, start + batch_size);
    frame_indices.clear();
    for (int t = start; t < end; ++t) {
      frame_indices.push_back(t);
    }

    FillContextBatch(features, frame_indices, config_.context_frames, batch);
    conv1_.ForwardInference(batch, h1);
    act1_.ForwardInPlace(h1);
    conv2_.ForwardInference(h1, h2);
    act2_.ForwardInPlace(h2);
    conv3_.ForwardInference(h2, h3);
    act3_.ForwardInPlace(h3);
    SliceColumnsInto(h3, center_w, 1, h3_center);

    int local_col = center_w;
    if (h2.w >= 3) {
      SliceColumnsInto(h2, center_w - 1, 3, h2_strip);
      local_head_.ForwardInference(h2_strip, local_out);
      local_col = 1;
    } else {
      local_head_.ForwardInference(h2, local_out);
    }
    frame_head_.ForwardInference(h3_center, frame_logits);
    onset_head_.ForwardInference(h3_center, onset_logits);

    for (int bi = 0; bi < end - start; ++bi) {
      const int t = start + bi;
      const std::size_t dst_row =
          static_cast<std::size_t>(t) * static_cast<std::size_t>(p_count);
      for (int p = 0; p < p_count; ++p) {
        pred.frame_probs[dst_row + p] =
            Sigmoid(frame_logits.at(bi, p, 0, 0) +
                    local_out.at(bi, 0, p, local_col));
        pred.onset_probs[dst_row + p] =
            Sigmoid(onset_logits.at(bi, p, 0, 0) +
                    local_out.at(bi, 1, p, local_col));
      }
    }
  }

  return pred;
}

std::vector<overtone::ml::Parameter*> CqtPitchOnsetCnn::Parameters() {
  std::vector<overtone::ml::Parameter*> params;
  auto append = [&params](std::vector<overtone::ml::Parameter*> layer_params) {
    params.insert(params.end(), layer_params.begin(), layer_params.end());
  };
  append(conv1_.Parameters());
  append(conv2_.Parameters());
  append(conv3_.Parameters());
  append(local_head_.Parameters());
  append(frame_head_.Parameters());
  append(onset_head_.Parameters());
  return params;
}

std::size_t CqtPitchOnsetCnn::NumParameters() const {
  auto count_conv = [](const overtone::ml::Conv2d& layer) -> std::size_t {
    return layer.weight().value.size() + layer.bias().value.size();
  };
  auto count_lin = [](const overtone::ml::Linear& layer) -> std::size_t {
    return layer.weight().value.size() + layer.bias().value.size();
  };
  return count_conv(conv1_) + count_conv(conv2_) + count_conv(conv3_) +
         count_conv(local_head_) + count_lin(frame_head_) +
         count_lin(onset_head_);
}

void CqtPitchOnsetCnn::SaveWeights(const std::string& path) {
  overtone::ml::SaveWeights(path, Parameters());
}

void CqtPitchOnsetCnn::LoadWeights(const std::string& path) {
  std::vector<overtone::ml::Parameter*> params = Parameters();
  overtone::ml::LoadWeights(path, params);
}

std::vector<overtone::core::NoteEvent> DecodeNotes(
    const CnnPrediction& prediction, const CqtFeatureSet& features,
    const CqtCnnConfig& config, const std::string& instrument) {
  std::vector<overtone::core::NoteEvent> notes;
  const int num_frames = prediction.num_frames;
  const int num_pitches = prediction.num_pitches;
  if (num_frames <= 0 || num_pitches <= 0 ||
      features.num_frames != num_frames ||
      features.num_pitches != num_pitches) {
    return notes;
  }

  float global_peak_mag = 0.0f;
  for (float v : features.raw_mag) {
    global_peak_mag = std::max(global_peak_mag, v);
  }
  const float inv_peak =
      (global_peak_mag > kSilencePeakFloor) ? (1.0f / global_peak_mag) : 0.0f;
  const double frame_sec = static_cast<double>(config.hop_size) /
                           static_cast<double>(config.sample_rate);

  for (int p = 0; p < num_pitches; ++p) {
    std::vector<int> peaks;
    int last_peak = -kMinOnsetGapFrames - 1;
    for (int t = 0; t < num_frames; ++t) {
      const float cur = prediction.onset_prob(t, p);
      if (cur < config.onset_threshold) {
        continue;
      }
      const float left = (t > 0) ? prediction.onset_prob(t - 1, p) : 0.0f;
      const float right =
          (t + 1 < num_frames) ? prediction.onset_prob(t + 1, p) : 0.0f;
      if (cur > left && cur >= right) {
        if (t - last_peak >= kMinOnsetGapFrames) {
          peaks.push_back(t);
          last_peak = t;
        } else if (!peaks.empty() &&
                   cur > prediction.onset_prob(peaks.back(), p)) {
          peaks.back() = t;
          last_peak = t;
        }
      }
    }

    for (std::size_t i = 0; i < peaks.size(); ++i) {
      const int onset_t = peaks[i];
      const int limit_t =
          (i + 1 < peaks.size()) ? peaks[i + 1] : num_frames;

      // Allow the frame probability to cross threshold within 2 frames (~32 ms)
      // of the onset peak to accommodate attack ramps and CQT window lag.
      int start_t = -1;
      for (int dt = 0; dt <= 2 && onset_t + dt < limit_t; ++dt) {
        if (prediction.frame_prob(onset_t + dt, p) >= config.frame_threshold) {
          start_t = onset_t + dt;
          break;
        }
      }
      if (start_t < 0) {
        continue;
      }

      int end_t = start_t;
      float frame_prob_sum = prediction.frame_prob(start_t, p);
      float note_peak_mag =
          features.raw_mag[static_cast<std::size_t>(start_t) *
                               static_cast<std::size_t>(num_pitches) +
                           static_cast<std::size_t>(p)];
      int active_count = 1;

      for (int t = start_t + 1; t < limit_t; ++t) {
        const float fp = prediction.frame_prob(t, p);
        const bool bridge_gap =
            (t + 1 < limit_t &&
             prediction.frame_prob(t + 1, p) >= config.frame_threshold);
        if (fp >= config.frame_threshold || bridge_gap) {
          end_t = t;
          frame_prob_sum += fp;
          note_peak_mag = std::max(
              note_peak_mag,
              features.raw_mag[static_cast<std::size_t>(t) *
                                   static_cast<std::size_t>(num_pitches) +
                               static_cast<std::size_t>(p)]);
          ++active_count;
        } else {
          break;
        }
      }

      const double start_sec = static_cast<double>(onset_t) * frame_sec;
      const double end_sec = static_cast<double>(end_t + 1) * frame_sec;
      if (end_sec - start_sec < config.min_note_duration_sec) {
        continue;
      }

      const float mean_frame_prob =
          frame_prob_sum / static_cast<float>(active_count);
      const float onset_conf = prediction.onset_prob(onset_t, p);
      const float vel =
          std::clamp(note_peak_mag * inv_peak, kMinVelocity, 1.0f);

      overtone::core::NoteEvent ev;
      ev.start_sec = start_sec;
      ev.end_sec = end_sec;
      ev.midi_pitch = config.min_midi + p;
      ev.velocity = vel;
      ev.confidence = std::clamp(0.5f * onset_conf + 0.5f * mean_frame_prob,
                                 0.0f, 1.0f);
      ev.instrument = instrument;
      notes.push_back(std::move(ev));
    }
  }

  std::sort(notes.begin(), notes.end(),
            [](const overtone::core::NoteEvent& a,
               const overtone::core::NoteEvent& b) {
              if (a.start_sec != b.start_sec) {
                return a.start_sec < b.start_sec;
              }
              return a.midi_pitch < b.midi_pitch;
            });
  return notes;
}

CqtCnnTranscriber::CqtCnnTranscriber(const CqtCnnConfig& config)
    : config_(config),
      kernel_bank_(MakeCqtConfig(config), 1.0),
      model_(config) {
}

CqtCnnTranscriber::CqtCnnTranscriber(const std::string& weights_path,
                                     const CqtCnnConfig& config)
    : CqtCnnTranscriber(config) {
  LoadWeights(weights_path);
}

void CqtCnnTranscriber::LoadWeights(const std::string& weights_path) {
  model_.LoadWeights(weights_path);
}

std::vector<overtone::core::NoteEvent> CqtCnnTranscriber::Transcribe(
    const overtone::core::AudioBuffer& audio,
    const std::string& instrument) const {
  if (audio.empty()) {
    return {};
  }
  const CqtFeatureSet features =
      ExtractCqtFeatures(audio, kernel_bank_, config_);
  if (features.empty()) {
    return {};
  }
  const CnnPrediction prediction = model_.PredictClip(features);
  return DecodeNotes(prediction, features, config_, instrument);
}

}  // namespace overtone::cnn_transcriber
