#include "overtone/ml/layers.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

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
  weight_.value = Tensor(out_features, in_features, 1, 1);
  bias_.name = name_prefix + ".bias";
  bias_.value = Tensor(out_features, 1, 1, 1);

  const float stddev =
      (init_mode == InitMode::kHe)
          ? std::sqrt(2.0f / static_cast<float>(in_features))
          : std::sqrt(2.0f / static_cast<float>(in_features + out_features));
  InitNormal(weight_.value, stddev, seed);
}

Tensor Linear::Forward(const Tensor& input) {
  ValidateTensorStorage(input, "Linear::Forward");
  if (input.n <= 0) {
    throw std::invalid_argument("Linear::Forward: batch size must be positive.");
  }
  const std::size_t sample_size = static_cast<std::size_t>(input.c) *
                                  static_cast<std::size_t>(input.h) *
                                  static_cast<std::size_t>(input.w);
  if (sample_size != static_cast<std::size_t>(in_features_)) {
    throw std::invalid_argument(
        "Linear::Forward: flattened C*H*W does not match in_features.");
  }

  cached_n_ = input.n;
  cached_c_ = input.c;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_input_ = input.data;

  Tensor out(input.n, out_features_, 1, 1);
  const float* w_data = weight_.value.data.data();
  const float* b_data = bias_.value.data.data();
  const float* x_data = cached_input_.data();
  float* y_data = out.data.data();

  for (int ni = 0; ni < input.n; ++ni) {
    const float* x_row =
        x_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(in_features_);
    float* y_row =
        y_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(out_features_);
    for (int oi = 0; oi < out_features_; ++oi) {
      const float* w_row =
          w_data + static_cast<std::size_t>(oi) * static_cast<std::size_t>(in_features_);
      float sum = b_data[oi];
      for (int ii = 0; ii < in_features_; ++ii) {
        sum += x_row[ii] * w_row[ii];
      }
      y_row[oi] = sum;
    }
  }
  return out;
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

  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_);
  const float* w_data = weight_.value.data.data();
  const float* x_data = cached_input_.data();
  const float* dy_data = d_out.data.data();
  float* dw_data = weight_.value.grad.data();
  float* db_data = bias_.value.grad.data();
  float* dx_data = d_input.data.data();

  for (int ni = 0; ni < cached_n_; ++ni) {
    const float* x_row =
        x_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(in_features_);
    const float* dy_row =
        dy_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(out_features_);
    float* dx_row =
        dx_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(in_features_);
    for (int oi = 0; oi < out_features_; ++oi) {
      const float go = dy_row[oi];
      db_data[oi] += go;
      const float* w_row =
          w_data + static_cast<std::size_t>(oi) * static_cast<std::size_t>(in_features_);
      float* dw_row =
          dw_data + static_cast<std::size_t>(oi) * static_cast<std::size_t>(in_features_);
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
  if (in_channels <= 0 || out_channels <= 0 || kernel_size <= 0 || stride <= 0 ||
      padding < 0) {
    throw std::invalid_argument(
        "Conv2d: channels, kernel_size, and stride must be positive and "
        "padding non-negative.");
  }
  weight_.name = name_prefix + ".weight";
  weight_.value = Tensor(out_channels, in_channels, kernel_size, kernel_size);
  bias_.name = name_prefix + ".bias";
  bias_.value = Tensor(out_channels, 1, 1, 1);

  const float fan_in = static_cast<float>(in_channels * kernel_size * kernel_size);
  InitNormal(weight_.value, std::sqrt(2.0f / fan_in), seed);
}

Tensor Conv2d::Forward(const Tensor& input) {
  ValidateTensorStorage(input, "Conv2d::Forward");
  if (input.n <= 0 || input.c != in_channels_ || input.h <= 0 || input.w <= 0) {
    throw std::invalid_argument(
        "Conv2d::Forward: invalid input shape for configured in_channels.");
  }

  const std::int64_t h_num =
      static_cast<std::int64_t>(input.h) + 2LL * padding_ - kernel_size_;
  const std::int64_t w_num =
      static_cast<std::int64_t>(input.w) + 2LL * padding_ - kernel_size_;
  if (h_num < 0 || w_num < 0) {
    throw std::invalid_argument(
        "Conv2d::Forward: kernel exceeds padded input spatial dimensions.");
  }

  const int out_h = static_cast<int>(h_num / stride_ + 1);
  const int out_w = static_cast<int>(w_num / stride_ + 1);

  cached_n_ = input.n;
  cached_h_ = input.h;
  cached_w_ = input.w;
  cached_out_h_ = out_h;
  cached_out_w_ = out_w;
  cached_input_ = input.data;

  Tensor out(input.n, out_channels_, out_h, out_w);
  const float* x_data = cached_input_.data();
  const float* w_data = weight_.value.data.data();
  const float* b_data = bias_.value.data.data();
  float* y_data = out.data.data();

  const std::size_t in_hw =
      static_cast<std::size_t>(input.h) * static_cast<std::size_t>(input.w);
  const std::size_t out_hw =
      static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
  const std::size_t k_sq =
      static_cast<std::size_t>(kernel_size_) * static_cast<std::size_t>(kernel_size_);

  for (int ni = 0; ni < input.n; ++ni) {
    const float* x_batch =
        x_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(in_channels_) * in_hw;
    float* y_batch =
        y_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(out_channels_) * out_hw;
    for (int oc = 0; oc < out_channels_; ++oc) {
      float* y_plane = y_batch + static_cast<std::size_t>(oc) * out_hw;
      std::fill_n(y_plane, out_hw, b_data[oc]);
      const float* w_oc =
          w_data + static_cast<std::size_t>(oc) * static_cast<std::size_t>(in_channels_) * k_sq;
      for (int ic = 0; ic < in_channels_; ++ic) {
        const float* x_plane = x_batch + static_cast<std::size_t>(ic) * in_hw;
        const float* w_plane = w_oc + static_cast<std::size_t>(ic) * k_sq;
        for (int oh = 0; oh < out_h; ++oh) {
          float* y_row = y_plane + static_cast<std::size_t>(oh) * static_cast<std::size_t>(out_w);
          const int ih_base = oh * stride_ - padding_;
          for (int kh = 0; kh < kernel_size_; ++kh) {
            const int ih = ih_base + kh;
            if (ih < 0 || ih >= input.h) {
              continue;
            }
            const float* x_row =
                x_plane + static_cast<std::size_t>(ih) * static_cast<std::size_t>(input.w);
            const float* w_row =
                w_plane + static_cast<std::size_t>(kh) * static_cast<std::size_t>(kernel_size_);
            for (int ow = 0; ow < out_w; ++ow) {
              const int iw_base = ow * stride_ - padding_;
              float sum = 0.0f;
              for (int kw = 0; kw < kernel_size_; ++kw) {
                const int iw = iw_base + kw;
                if (iw >= 0 && iw < input.w) {
                  sum += x_row[iw] * w_row[kw];
                }
              }
              y_row[ow] += sum;
            }
          }
        }
      }
    }
  }
  return out;
}

Tensor Conv2d::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, out_channels_, cached_out_h_, cached_out_w_,
                          d_out, "Conv2d::Backward");

  weight_.value.EnsureGrad();
  bias_.value.EnsureGrad();

  Tensor d_input(cached_n_, in_channels_, cached_h_, cached_w_);
  const float* x_data = cached_input_.data();
  const float* w_data = weight_.value.data.data();
  const float* dy_data = d_out.data.data();
  float* dx_data = d_input.data.data();
  float* dw_data = weight_.value.grad.data();
  float* db_data = bias_.value.grad.data();

  const std::size_t in_hw =
      static_cast<std::size_t>(cached_h_) * static_cast<std::size_t>(cached_w_);
  const std::size_t out_hw =
      static_cast<std::size_t>(cached_out_h_) * static_cast<std::size_t>(cached_out_w_);
  const std::size_t k_sq =
      static_cast<std::size_t>(kernel_size_) * static_cast<std::size_t>(kernel_size_);

  // Bias gradient is independent of in_channels, so accumulate once per output plane.
  for (int ni = 0; ni < cached_n_; ++ni) {
    const float* dy_batch =
        dy_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(out_channels_) * out_hw;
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
    const float* x_batch =
        x_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(in_channels_) * in_hw;
    float* dx_batch =
        dx_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(in_channels_) * in_hw;
    const float* dy_batch =
        dy_data + static_cast<std::size_t>(ni) * static_cast<std::size_t>(out_channels_) * out_hw;
    for (int oc = 0; oc < out_channels_; ++oc) {
      const float* dy_plane = dy_batch + static_cast<std::size_t>(oc) * out_hw;
      const float* w_oc =
          w_data + static_cast<std::size_t>(oc) * static_cast<std::size_t>(in_channels_) * k_sq;
      float* dw_oc =
          dw_data + static_cast<std::size_t>(oc) * static_cast<std::size_t>(in_channels_) * k_sq;
      for (int ic = 0; ic < in_channels_; ++ic) {
        const float* x_plane = x_batch + static_cast<std::size_t>(ic) * in_hw;
        float* dx_plane = dx_batch + static_cast<std::size_t>(ic) * in_hw;
        const float* w_plane = w_oc + static_cast<std::size_t>(ic) * k_sq;
        float* dw_plane = dw_oc + static_cast<std::size_t>(ic) * k_sq;
        for (int oh = 0; oh < cached_out_h_; ++oh) {
          const float* dy_row =
              dy_plane + static_cast<std::size_t>(oh) * static_cast<std::size_t>(cached_out_w_);
          const int ih_base = oh * stride_ - padding_;
          for (int kh = 0; kh < kernel_size_; ++kh) {
            const int ih = ih_base + kh;
            if (ih < 0 || ih >= cached_h_) {
              continue;
            }
            const float* x_row =
                x_plane + static_cast<std::size_t>(ih) * static_cast<std::size_t>(cached_w_);
            float* dx_row =
                dx_plane + static_cast<std::size_t>(ih) * static_cast<std::size_t>(cached_w_);
            const float* w_row =
                w_plane + static_cast<std::size_t>(kh) * static_cast<std::size_t>(kernel_size_);
            float* dw_row =
                dw_plane + static_cast<std::size_t>(kh) * static_cast<std::size_t>(kernel_size_);
            for (int ow = 0; ow < cached_out_w_; ++ow) {
              const float go = dy_row[ow];
              const int iw_base = ow * stride_ - padding_;
              for (int kw = 0; kw < kernel_size_; ++kw) {
                const int iw = iw_base + kw;
                if (iw >= 0 && iw < cached_w_) {
                  dw_row[kw] += go * x_row[iw];
                  dx_row[iw] += go * w_row[kw];
                }
              }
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

  Tensor out(input.n, input.c, out_h, out_w);
  argmax_indices_.resize(out.size());

  std::size_t out_pos = 0;
  for (int ni = 0; ni < input.n; ++ni) {
    for (int ci = 0; ci < input.c; ++ci) {
      for (int oh = 0; oh < out_h; ++oh) {
        const int ih0 = oh * 2;
        for (int ow = 0; ow < out_w; ++ow) {
          const int iw0 = ow * 2;
          std::size_t best_idx = input.index(ni, ci, ih0, iw0);
          float best_val = input.data[best_idx];

          const std::size_t idx01 = input.index(ni, ci, ih0, iw0 + 1);
          if (input.data[idx01] > best_val) {
            best_val = input.data[idx01];
            best_idx = idx01;
          }
          const std::size_t idx10 = input.index(ni, ci, ih0 + 1, iw0);
          if (input.data[idx10] > best_val) {
            best_val = input.data[idx10];
            best_idx = idx10;
          }
          const std::size_t idx11 = input.index(ni, ci, ih0 + 1, iw0 + 1);
          if (input.data[idx11] > best_val) {
            best_val = input.data[idx11];
            best_idx = idx11;
          }

          out.data[out_pos] = best_val;
          argmax_indices_[out_pos] = best_idx;
          ++out_pos;
        }
      }
    }
  }
  return out;
}

Tensor MaxPool2d2x2::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_out_h_, cached_out_w_,
                          d_out, "MaxPool2d2x2::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_);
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

  Tensor out(input.n, input.c, target_h, target_w);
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

  const std::size_t in_hw =
      static_cast<std::size_t>(input.h) * static_cast<std::size_t>(input.w);
  const std::size_t out_hw =
      static_cast<std::size_t>(target_h) * static_cast<std::size_t>(target_w);

  for (int ni = 0; ni < input.n; ++ni) {
    for (int ci = 0; ci < input.c; ++ci) {
      const std::size_t plane_idx =
          static_cast<std::size_t>(ni) * static_cast<std::size_t>(input.c) +
          static_cast<std::size_t>(ci);
      const float* in_plane = input.data.data() + plane_idx * in_hw;
      float* out_plane = out.data.data() + plane_idx * out_hw;
      for (int oh = 0; oh < target_h; ++oh) {
        const float* in_row =
            in_plane + static_cast<std::size_t>(src_h[static_cast<std::size_t>(oh)]) *
                           static_cast<std::size_t>(input.w);
        float* out_row =
            out_plane + static_cast<std::size_t>(oh) * static_cast<std::size_t>(target_w);
        for (int ow = 0; ow < target_w; ++ow) {
          out_row[ow] = in_row[src_w[static_cast<std::size_t>(ow)]];
        }
      }
    }
  }
  return out;
}

Tensor Upsample2dNearest::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_out_h_, cached_out_w_,
                          d_out, "Upsample2dNearest::Backward");

  Tensor d_input(cached_n_, cached_c_, cached_in_h_, cached_in_w_);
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

  const std::size_t in_hw =
      static_cast<std::size_t>(cached_in_h_) * static_cast<std::size_t>(cached_in_w_);
  const std::size_t out_hw =
      static_cast<std::size_t>(cached_out_h_) * static_cast<std::size_t>(cached_out_w_);

  for (int ni = 0; ni < cached_n_; ++ni) {
    for (int ci = 0; ci < cached_c_; ++ci) {
      const std::size_t plane_idx =
          static_cast<std::size_t>(ni) * static_cast<std::size_t>(cached_c_) +
          static_cast<std::size_t>(ci);
      float* dx_plane = d_input.data.data() + plane_idx * in_hw;
      const float* dy_plane = d_out.data.data() + plane_idx * out_hw;
      for (int oh = 0; oh < cached_out_h_; ++oh) {
        float* dx_row =
            dx_plane + static_cast<std::size_t>(src_h[static_cast<std::size_t>(oh)]) *
                           static_cast<std::size_t>(cached_in_w_);
        const float* dy_row =
            dy_plane + static_cast<std::size_t>(oh) * static_cast<std::size_t>(cached_out_w_);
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

  Tensor out(a.n, a.c + b.c, a.h, a.w);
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
  d_a = Tensor(d_out.n, ch_a, d_out.h, d_out.w);
  d_b = Tensor(d_out.n, ch_b, d_out.h, d_out.w);

  const std::size_t hw =
      static_cast<std::size_t>(d_out.h) * static_cast<std::size_t>(d_out.w);
  const std::size_t block_a = static_cast<std::size_t>(ch_a) * hw;
  const std::size_t block_b = static_cast<std::size_t>(ch_b) * hw;
  const std::size_t block_out = block_a + block_b;

  for (int ni = 0; ni < d_out.n; ++ni) {
    const float* src = d_out.data.data() + static_cast<std::size_t>(ni) * block_out;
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

  Tensor out(input.n, input.c, input.h, input.w);
  const std::size_t total = input.size();
  for (std::size_t i = 0; i < total; ++i) {
    out.data[i] = cached_input_[i] > 0.0f ? cached_input_[i] : 0.0f;
  }
  return out;
}

Tensor ReLu::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "ReLu::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_);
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

  Tensor out(input.n, input.c, input.h, input.w);
  const std::size_t total = input.size();
  for (std::size_t i = 0; i < total; ++i) {
    const float x = cached_input_[i];
    out.data[i] = x > 0.0f ? x : alpha_ * x;
  }
  return out;
}

Tensor LeakyReLu::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "LeakyReLu::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_);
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

  Tensor out(input.n, input.c, input.h, input.w);
  const std::size_t total = input.size();
  cached_output_.resize(total);
  for (std::size_t i = 0; i < total; ++i) {
    const float s = StableSigmoid(input.data[i]);
    cached_output_[i] = s;
    out.data[i] = s;
  }
  return out;
}

Tensor Sigmoid::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "Sigmoid::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_);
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

  Tensor out(input.n, input.c, input.h, input.w);
  const std::size_t total = input.size();
  cached_output_.resize(total);
  for (std::size_t i = 0; i < total; ++i) {
    const float t = std::tanh(input.data[i]);
    cached_output_[i] = t;
    out.data[i] = t;
  }
  return out;
}

Tensor Tanh::Backward(const Tensor& d_out) {
  CheckCachedShapeMatches(cached_n_, cached_c_, cached_h_, cached_w_, d_out,
                          "Tanh::Backward");
  Tensor d_input(cached_n_, cached_c_, cached_h_, cached_w_);
  const std::size_t total = d_out.size();
  for (std::size_t i = 0; i < total; ++i) {
    const float t = cached_output_[i];
    d_input.data[i] = d_out.data[i] * (1.0f - t * t);
  }
  return d_input;
}

}  // namespace overtone::ml
