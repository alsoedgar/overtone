#include "overtone/ml/layers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace overtone::ml {
namespace {

void ValidateTensorStorage(const Tensor& t, const char* ctx) {
  if (t.n < 0 || t.c < 0 || t.h < 0 || t.w < 0) {
    throw std::invalid_argument(std::string(ctx) +
                                ": negative tensor dimension.");
  }
  const std::size_t expected =
      static_cast<std::size_t>(t.n) * static_cast<std::size_t>(t.c) *
      static_cast<std::size_t>(t.h) * static_cast<std::size_t>(t.w);
  if (t.data.size() != expected) {
    throw std::invalid_argument(std::string(ctx) +
                                ": tensor data size does not match shape.");
  }
}

void InitNormal(Tensor& weight, float stddev, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, stddev);
  for (float& v : weight.data) {
    v = dist(rng);
  }
}

float StableSigmoid(float x) {
  if (x >= 0.0f) {
    const float e = std::exp(-x);
    return 1.0f / (1.0f + e);
  }
  const float e = std::exp(x);
  return e / (1.0f + e);
}

void EnsureOutputShape(Tensor& out, int n, int c, int h, int w) {
  const std::size_t expected =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(c) *
      static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  if (out.n == n && out.c == c && out.h == h && out.w == w &&
      out.data.size() == expected) {
    return;
  }
  out = Tensor(n, c, h, w, false);
}

void ValidateLinearInput(const Tensor& input, int in_features,
                         const char* ctx) {
  ValidateTensorStorage(input, ctx);
  if (input.n <= 0) {
    throw std::invalid_argument(std::string(ctx) +
                                ": batch size must be positive.");
  }
  const std::size_t sample_size = static_cast<std::size_t>(input.c) *
                                  static_cast<std::size_t>(input.h) *
                                  static_cast<std::size_t>(input.w);
  if (sample_size != static_cast<std::size_t>(in_features)) {
    throw std::invalid_argument(
        std::string(ctx) +
        ": flattened C*H*W does not match in_features.");
  }
}

void ComputeLinearForward(const Tensor& input, const Parameter& weight,
                          const Parameter& bias, int in_features,
                          int out_features, Tensor& out) {
  EnsureOutputShape(out, input.n, out_features, 1, 1);
  const float* w_data = weight.value.data.data();
  const float* b_data = bias.value.data.data();
  const float* x_data = input.data.data();
  float* y_data = out.data.data();

  for (int ni = 0; ni < input.n; ++ni) {
    const float* x_row = x_data + static_cast<std::size_t>(ni) *
                                      static_cast<std::size_t>(in_features);
    float* y_row = y_data + static_cast<std::size_t>(ni) *
                                static_cast<std::size_t>(out_features);
    for (int oi = 0; oi < out_features; ++oi) {
      const float* w_row = w_data + static_cast<std::size_t>(oi) *
                                        static_cast<std::size_t>(in_features);
      float sum = b_data[oi];
      for (int ii = 0; ii < in_features; ++ii) {
        sum += x_row[ii] * w_row[ii];
      }
      y_row[oi] = sum;
    }
  }
}

// Returns half-open output width range [ow_lo, ow_hi) for which
// ow * stride - padding + kw lies within [0, in_w).
std::pair<int, int> ComputeOutputWidthRange(int in_w, int out_w, int stride,
                                            int padding, int kw) {
  const std::int64_t offset =
      static_cast<std::int64_t>(kw) - static_cast<std::int64_t>(padding);
  std::int64_t ow_lo = 0;
  if (offset < 0) {
    ow_lo = (-offset + stride - 1) / stride;
  }
  const std::int64_t max_iw_term =
      static_cast<std::int64_t>(in_w) - 1 - offset;
  if (max_iw_term < 0) {
    return {0, 0};
  }
  const std::int64_t ow_hi = std::min(static_cast<std::int64_t>(out_w),
                                      max_iw_term / stride + 1);
  if (ow_lo >= ow_hi) {
    return {0, 0};
  }
  return {static_cast<int>(ow_lo), static_cast<int>(ow_hi)};
}

std::pair<int, int> ValidateConv2dInput(const Tensor& input, int in_channels,
                                        int kernel_size, int stride,
                                        int padding, const char* ctx) {
  ValidateTensorStorage(input, ctx);
  if (input.n <= 0 || input.c != in_channels || input.h <= 0 || input.w <= 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": invalid input shape for configured in_channels.");
  }
  const std::int64_t h_num =
      static_cast<std::int64_t>(input.h) + 2LL * padding - kernel_size;
  const std::int64_t w_num =
      static_cast<std::int64_t>(input.w) + 2LL * padding - kernel_size;
  if (h_num < 0 || w_num < 0) {
    throw std::invalid_argument(
        std::string(ctx) +
        ": kernel exceeds padded input spatial dimensions.");
  }
  return {static_cast<int>(h_num / stride + 1),
          static_cast<int>(w_num / stride + 1)};
}

void ComputeConv2dForward(const Tensor& input, const Parameter& weight,
                          const Parameter& bias, int in_channels,
                          int out_channels, int kernel_size, int stride,
                          int padding, int out_h, int out_w, Tensor& out) {
  EnsureOutputShape(out, input.n, out_channels, out_h, out_w);
  const float* x_data = input.data.data();
  const float* w_data = weight.value.data.data();
  const float* b_data = bias.value.data.data();
  float* y_data = out.data.data();

  const std::size_t in_hw =
      static_cast<std::size_t>(input.h) * static_cast<std::size_t>(input.w);
  const std::size_t out_hw =
      static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
  const std::size_t k_sq = static_cast<std::size_t>(kernel_size) *
                           static_cast<std::size_t>(kernel_size);
  const std::size_t in_ch_sz = static_cast<std::size_t>(in_channels);
  const std::size_t out_ch_sz = static_cast<std::size_t>(out_channels);

  if (kernel_size == 1 && stride == 1 && padding == 0) {
    for (int ni = 0; ni < input.n; ++ni) {
      const float* x_batch =
          x_data + static_cast<std::size_t>(ni) * in_ch_sz * in_hw;
      float* y_batch =
          y_data + static_cast<std::size_t>(ni) * out_ch_sz * out_hw;
      for (int oc = 0; oc < out_channels; ++oc) {
        float* y_plane = y_batch + static_cast<std::size_t>(oc) * out_hw;
        const float* w_oc = w_data + static_cast<std::size_t>(oc) * in_ch_sz;
        const float bias_val = b_data[oc];
        const float w0 = w_oc[0];
        for (std::size_t i = 0; i < in_hw; ++i) {
          y_plane[i] = bias_val + x_batch[i] * w0;
        }
        for (int ic = 1; ic < in_channels; ++ic) {
          const float* x_plane = x_batch + static_cast<std::size_t>(ic) * in_hw;
          const float w_val = w_oc[ic];
          for (std::size_t i = 0; i < in_hw; ++i) {
            y_plane[i] += x_plane[i] * w_val;
          }
        }
      }
    }
    return;
  }

  if (kernel_size == 3 && stride == 1 && padding == 1) {
    const int in_h = input.h;
    const int in_w = input.w;
    for (int ni = 0; ni < input.n; ++ni) {
      const float* x_batch =
          x_data + static_cast<std::size_t>(ni) * in_ch_sz * in_hw;
      float* y_batch =
          y_data + static_cast<std::size_t>(ni) * out_ch_sz * out_hw;
      for (int oc = 0; oc < out_channels; ++oc) {
        float* y_plane = y_batch + static_cast<std::size_t>(oc) * out_hw;
        std::fill_n(y_plane, out_hw, b_data[oc]);
        const float* w_oc =
            w_data + static_cast<std::size_t>(oc) * in_ch_sz * 9u;
        for (int ic = 0; ic < in_channels; ++ic) {
          const float* x_plane = x_batch + static_cast<std::size_t>(ic) * in_hw;
          const float* w_plane = w_oc + static_cast<std::size_t>(ic) * 9u;
          for (int oh = 0; oh < in_h; ++oh) {
            float* y_row = y_plane + static_cast<std::size_t>(oh) *
                                         static_cast<std::size_t>(in_w);
            for (int kh = 0; kh < 3; ++kh) {
              const int ih = oh + kh - 1;
              if (ih < 0 || ih >= in_h) {
                continue;
              }
              const float* x_row = x_plane + static_cast<std::size_t>(ih) *
                                                 static_cast<std::size_t>(in_w);
              const float w0 = w_plane[kh * 3 + 0];
              const float w1 = w_plane[kh * 3 + 1];
              const float w2 = w_plane[kh * 3 + 2];
              y_row[0] += x_row[0] * w1;
              if (in_w > 1) {
                y_row[0] += x_row[1] * w2;
                for (int ow = 1; ow < in_w - 1; ++ow) {
                  y_row[ow] +=
                      x_row[ow - 1] * w0 + x_row[ow] * w1 + x_row[ow + 1] * w2;
                }
                y_row[in_w - 1] +=
                    x_row[in_w - 2] * w0 + x_row[in_w - 1] * w1;
              }
            }
          }
        }
      }
    }
    return;
  }

  std::array<std::pair<int, int>, 16> width_ranges{};
  const bool cache_ranges =
      kernel_size <= static_cast<int>(width_ranges.size());
  if (cache_ranges) {
    for (int kw = 0; kw < kernel_size; ++kw) {
      width_ranges[static_cast<std::size_t>(kw)] =
          ComputeOutputWidthRange(input.w, out_w, stride, padding, kw);
    }
  }

  for (int ni = 0; ni < input.n; ++ni) {
    const float* x_batch =
        x_data + static_cast<std::size_t>(ni) * in_ch_sz * in_hw;
    float* y_batch = y_data + static_cast<std::size_t>(ni) * out_ch_sz * out_hw;
    for (int oc = 0; oc < out_channels; ++oc) {
      float* y_plane = y_batch + static_cast<std::size_t>(oc) * out_hw;
      std::fill_n(y_plane, out_hw, b_data[oc]);
      const float* w_oc =
          w_data + static_cast<std::size_t>(oc) * in_ch_sz * k_sq;
      for (int ic = 0; ic < in_channels; ++ic) {
        const float* x_plane = x_batch + static_cast<std::size_t>(ic) * in_hw;
        const float* w_plane = w_oc + static_cast<std::size_t>(ic) * k_sq;
        for (int oh = 0; oh < out_h; ++oh) {
          float* y_row = y_plane + static_cast<std::size_t>(oh) *
                                       static_cast<std::size_t>(out_w);
          const int ih_base = oh * stride - padding;
          for (int kh = 0; kh < kernel_size; ++kh) {
            const int ih = ih_base + kh;
            if (ih < 0 || ih >= input.h) {
              continue;
            }
            const float* x_row =
                x_plane + static_cast<std::size_t>(ih) *
                              static_cast<std::size_t>(input.w);
            const float* w_row =
                w_plane + static_cast<std::size_t>(kh) *
                              static_cast<std::size_t>(kernel_size);
            for (int kw = 0; kw < kernel_size; ++kw) {
              const auto [ow_lo, ow_hi] =
                  cache_ranges
                      ? width_ranges[static_cast<std::size_t>(kw)]
                      : ComputeOutputWidthRange(input.w, out_w, stride, padding,
                                                kw);
              if (ow_lo >= ow_hi) {
                continue;
              }
              const float w_val = w_row[kw];
              const int offset = kw - padding;
              if (stride == 1) {
                const float* x_in = x_row + (ow_lo + offset);
                float* y_out = y_row + ow_lo;
                const int count = ow_hi - ow_lo;
                for (int i = 0; i < count; ++i) {
                  y_out[i] += x_in[i] * w_val;
                }
              } else {
                int iw = ow_lo * stride + offset;
                for (int ow = ow_lo; ow < ow_hi; ++ow, iw += stride) {
                  y_row[ow] += x_row[iw] * w_val;
                }
              }
            }
          }
        }
      }
    }
  }
}

void ComputeUpsample2dNearest(const Tensor& input, int target_h, int target_w,
                              Tensor& out) {
  EnsureOutputShape(out, input.n, input.c, target_h, target_w);
  const std::size_t in_hw =
      static_cast<std::size_t>(input.h) * static_cast<std::size_t>(input.w);
  const std::size_t out_hw =
      static_cast<std::size_t>(target_h) * static_cast<std::size_t>(target_w);
  const std::size_t planes =
      static_cast<std::size_t>(input.n) * static_cast<std::size_t>(input.c);

  if (static_cast<std::int64_t>(target_h) == 2LL * input.h &&
      static_cast<std::int64_t>(target_w) == 2LL * input.w) {
    for (std::size_t p = 0; p < planes; ++p) {
      const float* in_plane = input.data.data() + p * in_hw;
      float* out_plane = out.data.data() + p * out_hw;
      for (int ih = 0; ih < input.h; ++ih) {
        const float* in_row = in_plane + static_cast<std::size_t>(ih) *
                                             static_cast<std::size_t>(input.w);
        float* out_row0 = out_plane + static_cast<std::size_t>(ih * 2) *
                                          static_cast<std::size_t>(target_w);
        float* out_row1 = out_row0 + static_cast<std::size_t>(target_w);
        for (int iw = 0; iw < input.w; ++iw) {
          const float v = in_row[iw];
          out_row0[iw * 2] = v;
          out_row0[iw * 2 + 1] = v;
          out_row1[iw * 2] = v;
          out_row1[iw * 2 + 1] = v;
        }
      }
    }
    return;
  }

  std::vector<int> src_h(static_cast<std::size_t>(target_h));
  std::vector<int> src_w(static_cast<std::size_t>(target_w));
  for (int oh = 0; oh < target_h; ++oh) {
    src_h[static_cast<std::size_t>(oh)] = std::min(
        static_cast<int>(static_cast<std::int64_t>(oh) * input.h / target_h),
        input.h - 1);
  }
  for (int ow = 0; ow < target_w; ++ow) {
    src_w[static_cast<std::size_t>(ow)] = std::min(
        static_cast<int>(static_cast<std::int64_t>(ow) * input.w / target_w),
        input.w - 1);
  }

  for (std::size_t p = 0; p < planes; ++p) {
    const float* in_plane = input.data.data() + p * in_hw;
    float* out_plane = out.data.data() + p * out_hw;
    for (int oh = 0; oh < target_h; ++oh) {
      const float* in_row =
          in_plane +
          static_cast<std::size_t>(src_h[static_cast<std::size_t>(oh)]) *
              static_cast<std::size_t>(input.w);
      float* out_row = out_plane + static_cast<std::size_t>(oh) *
                                       static_cast<std::size_t>(target_w);
      for (int ow = 0; ow < target_w; ++ow) {
        out_row[ow] = in_row[src_w[static_cast<std::size_t>(ow)]];
      }
    }
  }
}

void CheckCachedShapeMatches(int n, int c, int h, int w, const Tensor& d_out,
                             const char* ctx) {
  if (n <= 0 || c <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument(std::string(ctx) +
                                ": Backward called before Forward.");
  }
  ValidateTensorStorage(d_out, ctx);
  if (d_out.n != n || d_out.c != c || d_out.h != h || d_out.w != w) {
    throw std::invalid_argument(std::string(ctx) +
                                ": d_out shape does not match cached shape.");
  }
}

}  // namespace

Linear::Linear(int in_features, int out_features, std::uint32_t seed,
               InitMode init_mode, const std::string& name_prefix)
    : in_features_(in_features), out_features_(out_features) {
  if (in_features <= 0 || out_features <= 0) {
    throw std::invalid_argument(
        "Linear: in_features and out_features must be positive.");
  }
  weight_.name = name_prefix + ".weight";
  weight_.value = Tensor(out_features, in_features, 1, 1, false);
  bias_.name = name_prefix + ".bias";
  bias_.value = Tensor(out_features, 1, 1, 1, false);

  const float stddev =
      (init_mode == InitMode::kHe)
          ? std::sqrt(2.0f / static_cast<float>(in_features))
          : std::sqrt(2.0f / static_cast<float>(in_features + out_features));
  InitNormal(weight_.value, stddev, seed);
}

Tensor Linear::Forward(const Tensor& input) {
  ValidateLinearInput(input, in_features_, "Linear::Forward");

  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_input_ = input.data;

  Tensor out;
  ComputeLinearForward(input, weight_, bias_, in_features_, out_features_, out);
  return out;
}

void Linear::ForwardInference(const Tensor& input, Tensor& out) const {
  ValidateLinearInput(input, in_features_, "Linear::ForwardInference");
  ComputeLinearForward(input, weight_, bias_, in_features_, out_features_, out);
}

Tensor Linear::Backward(const Tensor& d_out) {
  if (cached_n_ <= 0) {
    throw std::invalid_argument("Linear::Backward called before Forward.");
  }
  ValidateTensorStorage(d_out, "Linear::Backward");
  const std::size_t out_sample_size = static_cast<std::size_t>(d_out.c) *
                                      static_cast<std::size_t>(d_out.h) *
                                      static_cast<std::size_t>(d_out.w);
  if (d_out.n != cached_n_ ||
      out_sample_size != static_cast<std::size_t>(out_features_)) {
    throw std::invalid_argument(
        "Linear::Backward: d_out shape does not match [N, out_features].");
  }

  weight_.value.EnsureGrad();
  bias_.value.EnsureGrad();

  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_, false);
  const float* w_data = weight_.value.data.data();
  const float* x_data = cached_input_.data();
  const float* dy_data = d_out.data.data();
  float* dw_data = weight_.value.grad.data();
  float* db_data = bias_.value.grad.data();
  float* dx_data = d_input.data.data();

  for (int ni = 0; ni < cached_n_; ++ni) {
    const float* x_row = x_data + static_cast<std::size_t>(ni) *
                                      static_cast<std::size_t>(in_features_);
    const float* dy_row = dy_data + static_cast<std::size_t>(ni) *
                                        static_cast<std::size_t>(out_features_);
    float* dx_row = dx_data + static_cast<std::size_t>(ni) *
                                  static_cast<std::size_t>(in_features_);
    for (int oi = 0; oi < out_features_; ++oi) {
      const float go = dy_row[oi];
      db_data[oi] += go;
      const float* w_row = w_data + static_cast<std::size_t>(oi) *
                                        static_cast<std::size_t>(in_features_);
      float* dw_row = dw_data + static_cast<std::size_t>(oi) *
                                    static_cast<std::size_t>(in_features_);
      for (int ii = 0; ii < in_features_; ++ii) {
        dw_row[ii] += go * x_row[ii];
        dx_row[ii] += go * w_row[ii];
      }
    }
  }
  return d_input;
}

std::vector<Parameter*> Linear::Parameters() {
  return {&weight_, &bias_};
}

Conv2d::Conv2d(int in_channels, int out_channels, int kernel_size, int stride,
               int padding, std::uint32_t seed, const std::string& name_prefix)
    : in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding) {
  if (in_channels <= 0 || out_channels <= 0 || kernel_size <= 0 ||
      stride <= 0 || padding < 0) {
    throw std::invalid_argument(
        "Conv2d: channels, kernel_size, and stride must be positive and "
        "padding non-negative.");
  }
  weight_.name = name_prefix + ".weight";
  weight_.value =
      Tensor(out_channels, in_channels, kernel_size, kernel_size, false);
  bias_.name = name_prefix + ".bias";
  bias_.value = Tensor(out_channels, 1, 1, 1, false);

  const float fan_in =
      static_cast<float>(in_channels * kernel_size * kernel_size);
  InitNormal(weight_.value, std::sqrt(2.0f / fan_in), seed);
}

Tensor Conv2d::Forward(const Tensor& input) {
  const auto [out_h, out_w] = ValidateConv2dInput(
      input, in_channels_, kernel_size_, stride_, padding_, "Conv2d::Forward");

  cached_n_ = input.n;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_out_h_ = out_h;
  cached_out_w_ = out_w;
  cached_input_ = input.data;

  Tensor out;
  ComputeConv2dForward(input, weight_, bias_, in_channels_, out_channels_,
                       kernel_size_, stride_, padding_, out_h, out_w, out);
  return out;
}

void Conv2d::ForwardInference(const Tensor& input, Tensor& out) const {
  const auto [out_h, out_w] =
      ValidateConv2dInput(input, in_channels_, kernel_size_, stride_, padding_,
                          "Conv2d::ForwardInference");
  ComputeConv2dForward(input, weight_, bias_, in_channels_, out_channels_,
                       kernel_size_, stride_, padding_, out_h, out_w, out);
}

Tensor Conv2d::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, out_channels_, cached_out_h_,
                          cached_out_w_, d_out, "Conv2d::Backward");

  weight_.value.EnsureGrad();
  bias_.value.EnsureGrad();

  Tensor d_input(cached_n_, in_channels_, cached_h_, cached_w_, false);
  const float* x_data = cached_input_.data();
  const float* w_data = weight_.value.data.data();
  const float* dy_data = d_out.data.data();
  float* dx_data = d_input.data.data();
  float* dw_data = weight_.value.grad.data();
  float* db_data = bias_.value.grad.data();

  const std::size_t in_hw =
      static_cast<std::size_t>(cached_h_) * static_cast<std::size_t>(cached_w_);
  const std::size_t out_hw = static_cast<std::size_t>(cached_out_h_) *
                             static_cast<std::size_t>(cached_out_w_);
  const std::size_t k_sq = static_cast<std::size_t>(kernel_size_) *
                           static_cast<std::size_t>(kernel_size_);

  // Bias gradient is independent of in_channels, so accumulate once per output
  // plane.
  for (int ni = 0; ni < cached_n_; ++ni) {
    const float* dy_batch =
        dy_data + static_cast<std::size_t>(ni) *
                      static_cast<std::size_t>(out_channels_) * out_hw;
    for (int oc = 0; oc < out_channels_; ++oc) {
      const float* dy_plane = dy_batch + static_cast<std::size_t>(oc) * out_hw;
      float sum = 0.0f;
      for (std::size_t idx = 0; idx < out_hw; ++idx) {
        sum += dy_plane[idx];
      }
      db_data[oc] += sum;
    }
  }

  for (int ni = 0; ni < cached_n_; ++ni) {
    const float* x_batch = x_data + static_cast<std::size_t>(ni) *
                                        static_cast<std::size_t>(in_channels_) *
                                        in_hw;
    float* dx_batch = dx_data + static_cast<std::size_t>(ni) *
                                    static_cast<std::size_t>(in_channels_) *
                                    in_hw;
    const float* dy_batch =
        dy_data + static_cast<std::size_t>(ni) *
                      static_cast<std::size_t>(out_channels_) * out_hw;
    for (int oc = 0; oc < out_channels_; ++oc) {
      const float* dy_plane = dy_batch + static_cast<std::size_t>(oc) * out_hw;
      const float* w_oc = w_data + static_cast<std::size_t>(oc) *
                                       static_cast<std::size_t>(in_channels_) *
                                       k_sq;
      float* dw_oc = dw_data + static_cast<std::size_t>(oc) *
                                   static_cast<std::size_t>(in_channels_) *
                                   k_sq;
      for (int ic = 0; ic < in_channels_; ++ic) {
        const float* x_plane = x_batch + static_cast<std::size_t>(ic) * in_hw;
        float* dx_plane = dx_batch + static_cast<std::size_t>(ic) * in_hw;
        const float* w_plane = w_oc + static_cast<std::size_t>(ic) * k_sq;
        float* dw_plane = dw_oc + static_cast<std::size_t>(ic) * k_sq;
        for (int oh = 0; oh < cached_out_h_; ++oh) {
          const float* dy_row =
              dy_plane + static_cast<std::size_t>(oh) *
                             static_cast<std::size_t>(cached_out_w_);
          const int ih_base = oh * stride_ - padding_;
          for (int kh = 0; kh < kernel_size_; ++kh) {
            const int ih = ih_base + kh;
            if (ih < 0 || ih >= cached_h_) {
              continue;
            }
            const float* x_row =
                x_plane + static_cast<std::size_t>(ih) *
                              static_cast<std::size_t>(cached_w_);
            float* dx_row = dx_plane + static_cast<std::size_t>(ih) *
                                           static_cast<std::size_t>(cached_w_);
            const float* w_row =
                w_plane + static_cast<std::size_t>(kh) *
                              static_cast<std::size_t>(kernel_size_);
            float* dw_row =
                dw_plane + static_cast<std::size_t>(kh) *
                               static_cast<std::size_t>(kernel_size_);
            for (int kw = 0; kw < kernel_size_; ++kw) {
              const auto [ow_lo, ow_hi] = ComputeOutputWidthRange(
                  cached_w_, cached_out_w_, stride_, padding_, kw);
              if (ow_lo >= ow_hi) {
                continue;
              }
              const float w_val = w_row[kw];
              const int offset = kw - padding_;
              float dw_acc = 0.0f;
              if (stride_ == 1) {
                const float* x_in = x_row + (ow_lo + offset);
                float* dx_in = dx_row + (ow_lo + offset);
                const float* dy_in = dy_row + ow_lo;
                const int count = ow_hi - ow_lo;
                for (int i = 0; i < count; ++i) {
                  const float go = dy_in[i];
                  dw_acc += go * x_in[i];
                  dx_in[i] += go * w_val;
                }
              } else {
                int iw = ow_lo * stride_ + offset;
                for (int ow = ow_lo; ow < ow_hi; ++ow, iw += stride_) {
                  const float go = dy_row[ow];
                  dw_acc += go * x_row[iw];
                  dx_row[iw] += go * w_val;
                }
              }
              dw_row[kw] += dw_acc;
            }
          }
        }
      }
    }
  }
  return d_input;
}

std::vector<Parameter*> Conv2d::Parameters() {
  return {&weight_, &bias_};
}

Tensor MaxPool2d2x2::Forward(const Tensor& input) {
  ValidateTensorStorage(input, "MaxPool2d2x2::Forward");
  if (input.n <= 0 || input.c <= 0 || input.h < 2 || input.w < 2) {
    throw std::invalid_argument(
        "MaxPool2d2x2::Forward: requires N, C > 0 and H, W >= 2.");
  }

  const int out_h = input.h / 2;
  const int out_w = input.w / 2;

  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_out_h_ = out_h;
  cached_out_w_ = out_w;

  Tensor out(input.n, input.c, out_h, out_w, false);
  argmax_indices_.resize(out.size());

  const std::size_t in_hw =
      static_cast<std::size_t>(input.h) * static_cast<std::size_t>(input.w);
  const std::size_t out_hw =
      static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
  const std::size_t in_w = static_cast<std::size_t>(input.w);
  const std::size_t out_w_sz = static_cast<std::size_t>(out_w);
  const std::size_t planes =
      static_cast<std::size_t>(input.n) * static_cast<std::size_t>(input.c);

  for (std::size_t p = 0; p < planes; ++p) {
    const std::size_t plane_base = p * in_hw;
    const float* in_plane = input.data.data() + plane_base;
    float* out_plane = out.data.data() + p * out_hw;
    std::size_t* argmax_plane = argmax_indices_.data() + p * out_hw;
    for (int oh = 0; oh < out_h; ++oh) {
      const std::size_t row0_off = static_cast<std::size_t>(oh * 2) * in_w;
      const std::size_t row1_off = row0_off + in_w;
      const float* in_row0 = in_plane + row0_off;
      const float* in_row1 = in_plane + row1_off;
      float* out_row = out_plane + static_cast<std::size_t>(oh) * out_w_sz;
      std::size_t* argmax_row =
          argmax_plane + static_cast<std::size_t>(oh) * out_w_sz;
      for (int ow = 0; ow < out_w; ++ow) {
        const std::size_t iw0 = static_cast<std::size_t>(ow * 2);
        const float v00 = in_row0[iw0];
        const float v01 = in_row0[iw0 + 1];
        const float v10 = in_row1[iw0];
        const float v11 = in_row1[iw0 + 1];
        float best_val = v00;
        std::size_t best_rel = row0_off + iw0;
        if (v01 > best_val) {
          best_val = v01;
          best_rel = row0_off + iw0 + 1;
        }
        if (v10 > best_val) {
          best_val = v10;
          best_rel = row1_off + iw0;
        }
        if (v11 > best_val) {
          best_val = v11;
          best_rel = row1_off + iw0 + 1;
        }
        out_row[ow] = best_val;
        argmax_row[ow] = plane_base + best_rel;
      }
    }
  }
  return out;
}

void MaxPool2d2x2::ForwardInference(const Tensor& input, Tensor& out) const {
  ValidateTensorStorage(input, "MaxPool2d2x2::ForwardInference");
  if (input.n <= 0 || input.c <= 0 || input.h < 2 || input.w < 2) {
    throw std::invalid_argument(
        "MaxPool2d2x2::ForwardInference: requires N, C > 0 and H, W >= 2.");
  }

  const int out_h = input.h / 2;
  const int out_w = input.w / 2;
  EnsureOutputShape(out, input.n, input.c, out_h, out_w);

  const std::size_t in_hw =
      static_cast<std::size_t>(input.h) * static_cast<std::size_t>(input.w);
  const std::size_t out_hw =
      static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
  const std::size_t in_w = static_cast<std::size_t>(input.w);
  const std::size_t out_w_sz = static_cast<std::size_t>(out_w);
  const std::size_t planes =
      static_cast<std::size_t>(input.n) * static_cast<std::size_t>(input.c);

  for (std::size_t p = 0; p < planes; ++p) {
    const float* in_plane = input.data.data() + p * in_hw;
    float* out_plane = out.data.data() + p * out_hw;
    for (int oh = 0; oh < out_h; ++oh) {
      const float* in_row0 = in_plane + static_cast<std::size_t>(oh * 2) * in_w;
      const float* in_row1 = in_row0 + in_w;
      float* out_row = out_plane + static_cast<std::size_t>(oh) * out_w_sz;
      for (int ow = 0; ow < out_w; ++ow) {
        const std::size_t iw0 = static_cast<std::size_t>(ow * 2);
        float best_val = in_row0[iw0];
        if (in_row0[iw0 + 1] > best_val) best_val = in_row0[iw0 + 1];
        if (in_row1[iw0] > best_val) best_val = in_row1[iw0];
        if (in_row1[iw0 + 1] > best_val) best_val = in_row1[iw0 + 1];
        out_row[ow] = best_val;
      }
    }
  }
}

Tensor MaxPool2d2x2::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_out_h_, cached_out_w_,
                          d_out, "MaxPool2d2x2::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_, false);
  const std::size_t total = d_out.size();
  for (std::size_t i = 0; i < total; ++i) {
    d_input.data[argmax_indices_[i]] += d_out.data[i];
  }
  return d_input;
}

Tensor Upsample2dNearest::Forward(const Tensor& input) {
  return Forward(input, input.h * 2, input.w * 2);
}

Tensor Upsample2dNearest::Forward(const Tensor& input, int target_h,
                                  int target_w) {
  ValidateTensorStorage(input, "Upsample2dNearest::Forward");
  if (input.n <= 0 || input.c <= 0 || input.h <= 0 || input.w <= 0 ||
      target_h <= 0 || target_w <= 0) {
    throw std::invalid_argument(
        "Upsample2dNearest::Forward: input and target dimensions must be "
        "positive.");
  }

  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_in_h_ = input.h;
  cached_in_w_ = input.w;
  cached_out_h_ = target_h;
  cached_out_w_ = target_w;

  Tensor out;
  ComputeUpsample2dNearest(input, target_h, target_w, out);
  return out;
}

void Upsample2dNearest::ForwardInference(const Tensor& input,
                                         Tensor& out) const {
  ForwardInference(input, input.h * 2, input.w * 2, out);
}

void Upsample2dNearest::ForwardInference(const Tensor& input, int target_h,
                                         int target_w, Tensor& out) const {
  ValidateTensorStorage(input, "Upsample2dNearest::ForwardInference");
  if (input.n <= 0 || input.c <= 0 || input.h <= 0 || input.w <= 0 ||
      target_h <= 0 || target_w <= 0) {
    throw std::invalid_argument(
        "Upsample2dNearest::ForwardInference: input and target dimensions must "
        "be positive.");
  }
  ComputeUpsample2dNearest(input, target_h, target_w, out);
}

Tensor Upsample2dNearest::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_out_h_, cached_out_w_,
                          d_out, "Upsample2dNearest::Backward");

  Tensor d_input(cached_n_, cached_c_, cached_in_h_, cached_in_w_, false);
  std::vector<int> src_h(static_cast<std::size_t>(cached_out_h_));
  std::vector<int> src_w(static_cast<std::size_t>(cached_out_w_));
  for (int oh = 0; oh < cached_out_h_; ++oh) {
    src_h[static_cast<std::size_t>(oh)] = std::min(
        static_cast<int>(static_cast<std::int64_t>(oh) * cached_in_h_ /
                         cached_out_h_),
        cached_in_h_ - 1);
  }
  for (int ow = 0; ow < cached_out_w_; ++ow) {
    src_w[static_cast<std::size_t>(ow)] = std::min(
        static_cast<int>(static_cast<std::int64_t>(ow) * cached_in_w_ /
                         cached_out_w_),
        cached_in_w_ - 1);
  }

  const std::size_t in_hw = static_cast<std::size_t>(cached_in_h_) *
                            static_cast<std::size_t>(cached_in_w_);
  const std::size_t out_hw = static_cast<std::size_t>(cached_out_h_) *
                             static_cast<std::size_t>(cached_out_w_);

  for (int ni = 0; ni < cached_n_; ++ni) {
    for (int ci = 0; ci < cached_c_; ++ci) {
      const std::size_t plane_idx =
          static_cast<std::size_t>(ni) * static_cast<std::size_t>(cached_c_) +
          static_cast<std::size_t>(ci);
      float* dx_plane = d_input.data.data() + plane_idx * in_hw;
      const float* dy_plane = d_out.data.data() + plane_idx * out_hw;
      for (int oh = 0; oh < cached_out_h_; ++oh) {
        float* dx_row = dx_plane + static_cast<std::size_t>(
                                       src_h[static_cast<std::size_t>(oh)]) *
                                       static_cast<std::size_t>(cached_in_w_);
        const float* dy_row =
            dy_plane + static_cast<std::size_t>(oh) *
                           static_cast<std::size_t>(cached_out_w_);
        for (int ow = 0; ow < cached_out_w_; ++ow) {
          dx_row[src_w[static_cast<std::size_t>(ow)]] += dy_row[ow];
        }
      }
    }
  }
  return d_input;
}

Tensor ConcatChannels(const Tensor& a, const Tensor& b) {
  ValidateTensorStorage(a, "ConcatChannels");
  ValidateTensorStorage(b, "ConcatChannels");
  if (a.n != b.n || a.h != b.h || a.w != b.w) {
    throw std::invalid_argument(
        "ConcatChannels: tensors must share N, H, and W dimensions.");
  }

  Tensor out(a.n, a.c + b.c, a.h, a.w, false);
  const std::size_t hw =
      static_cast<std::size_t>(a.h) * static_cast<std::size_t>(a.w);
  const std::size_t block_a = static_cast<std::size_t>(a.c) * hw;
  const std::size_t block_b = static_cast<std::size_t>(b.c) * hw;
  const std::size_t block_out = block_a + block_b;

  for (int ni = 0; ni < a.n; ++ni) {
    const float* src_a = a.data.data() + static_cast<std::size_t>(ni) * block_a;
    const float* src_b = b.data.data() + static_cast<std::size_t>(ni) * block_b;
    float* dst = out.data.data() + static_cast<std::size_t>(ni) * block_out;
    std::copy_n(src_a, block_a, dst);
    std::copy_n(src_b, block_b, dst + block_a);
  }
  return out;
}

void SplitChannelsGrad(const Tensor& d_out, int ch_a, Tensor& d_a,
                       Tensor& d_b) {
  ValidateTensorStorage(d_out, "SplitChannelsGrad");
  if (ch_a < 0 || ch_a > d_out.c) {
    throw std::invalid_argument(
        "SplitChannelsGrad: ch_a must be in [0, d_out.c].");
  }
  const int ch_b = d_out.c - ch_a;
  d_a = Tensor(d_out.n, ch_a, d_out.h, d_out.w, false);
  d_b = Tensor(d_out.n, ch_b, d_out.h, d_out.w, false);

  const std::size_t hw =
      static_cast<std::size_t>(d_out.h) * static_cast<std::size_t>(d_out.w);
  const std::size_t block_a = static_cast<std::size_t>(ch_a) * hw;
  const std::size_t block_b = static_cast<std::size_t>(ch_b) * hw;
  const std::size_t block_out = block_a + block_b;

  for (int ni = 0; ni < d_out.n; ++ni) {
    const float* src =
        d_out.data.data() + static_cast<std::size_t>(ni) * block_out;
    std::copy_n(src, block_a,
                d_a.data.data() + static_cast<std::size_t>(ni) * block_a);
    std::copy_n(src + block_a, block_b,
                d_b.data.data() + static_cast<std::size_t>(ni) * block_b);
  }
}

Tensor ReLu::Forward(const Tensor& input) {
  ValidateTensorStorage(input, "ReLu::Forward");
  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_input_ = input.data;

  Tensor out(input.n, input.c, input.h, input.w, false);
  const std::size_t total = input.size();
  for (std::size_t i = 0; i < total; ++i) {
    out.data[i] = cached_input_[i] > 0.0f ? cached_input_[i] : 0.0f;
  }
  return out;
}

void ReLu::ForwardInPlace(Tensor& x) const {
  ValidateTensorStorage(x, "ReLu::ForwardInPlace");
  for (float& v : x.data) {
    v = v > 0.0f ? v : 0.0f;
  }
}

Tensor ReLu::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "ReLu::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_, false);
  const std::size_t total = d_out.size();
  for (std::size_t i = 0; i < total; ++i) {
    d_input.data[i] = cached_input_[i] > 0.0f ? d_out.data[i] : 0.0f;
  }
  return d_input;
}

LeakyReLu::LeakyReLu(float alpha) : alpha_(alpha) {
  if (!std::isfinite(alpha)) {
    throw std::invalid_argument("LeakyReLu: alpha must be finite.");
  }
}

Tensor LeakyReLu::Forward(const Tensor& input) {
  ValidateTensorStorage(input, "LeakyReLu::Forward");
  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_input_ = input.data;

  Tensor out(input.n, input.c, input.h, input.w, false);
  const std::size_t total = input.size();
  for (std::size_t i = 0; i < total; ++i) {
    const float x = cached_input_[i];
    out.data[i] = x > 0.0f ? x : alpha_ * x;
  }
  return out;
}

void LeakyReLu::ForwardInPlace(Tensor& x) const {
  ValidateTensorStorage(x, "LeakyReLu::ForwardInPlace");
  for (float& v : x.data) {
    v = v > 0.0f ? v : alpha_ * v;
  }
}

Tensor LeakyReLu::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "LeakyReLu::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_, false);
  const std::size_t total = d_out.size();
  for (std::size_t i = 0; i < total; ++i) {
    d_input.data[i] =
        cached_input_[i] > 0.0f ? d_out.data[i] : alpha_ * d_out.data[i];
  }
  return d_input;
}

Tensor Sigmoid::Forward(const Tensor& input) {
  ValidateTensorStorage(input, "Sigmoid::Forward");
  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_h_ = input.h;
  cached_w_ = input.w;

  Tensor out(input.n, input.c, input.h, input.w, false);
  const std::size_t total = input.size();
  cached_output_.resize(total);
  for (std::size_t i = 0; i < total; ++i) {
    const float s = StableSigmoid(input.data[i]);
    cached_output_[i] = s;
    out.data[i] = s;
  }
  return out;
}

void Sigmoid::ForwardInPlace(Tensor& x) const {
  ValidateTensorStorage(x, "Sigmoid::ForwardInPlace");
  for (float& v : x.data) {
    v = StableSigmoid(v);
  }
}

Tensor Sigmoid::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "Sigmoid::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_, false);
  const std::size_t total = d_out.size();
  for (std::size_t i = 0; i < total; ++i) {
    const float s = cached_output_[i];
    d_input.data[i] = d_out.data[i] * s * (1.0f - s);
  }
  return d_input;
}

Tensor Tanh::Forward(const Tensor& input) {
  ValidateTensorStorage(input, "Tanh::Forward");
  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_h_ = input.h;
  cached_w_ = input.w;

  Tensor out(input.n, input.c, input.h, input.w, false);
  const std::size_t total = input.size();
  cached_output_.resize(total);
  for (std::size_t i = 0; i < total; ++i) {
    const float t = std::tanh(input.data[i]);
    cached_output_[i] = t;
    out.data[i] = t;
  }
  return out;
}

void Tanh::ForwardInPlace(Tensor& x) const {
  ValidateTensorStorage(x, "Tanh::ForwardInPlace");
  for (float& v : x.data) {
    v = std::tanh(v);
  }
}

Tensor Tanh::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "Tanh::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_, false);
  const std::size_t total = d_out.size();
  for (std::size_t i = 0; i < total; ++i) {
    const float t = cached_output_[i];
    d_input.data[i] = d_out.data[i] * (1.0f - t * t);
  }
  return d_input;
}

}  // namespace overtone::ml
