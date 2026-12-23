#ifndef OVT_ML_LAYERS_H_
#define OVT_ML_LAYERS_H_


#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "overtone/ml/tensor.h"

namespace overtone::ml {

enum class InitMode {
  kHe,
  kXavier,
};

// Fully connected layer mapping [N, C, H, W] (with C*H*W == in_features) to
// [N, out_features, 1, 1]. Backward accumulates into weight and bias grads.
class Linear {
 public:
  Linear(int in_features, int out_features, std::uint32_t seed = 42,
         InitMode init_mode = InitMode::kHe,
         const std::string& name_prefix = "linear");

  Tensor Forward(const Tensor& input);
  void ForwardInference(const Tensor& input, Tensor& out) const;
  Tensor Backward(const Tensor& d_out);

  std::vector<Parameter*> Parameters();

  int in_features() const { return in_features_; }
  int out_features() const { return out_features_; }
  const Parameter& weight() const { return weight_; }
  Parameter& weight() { return weight_; }
  const Parameter& bias() const { return bias_; }
  Parameter& bias() { return bias_; }

 private:
  int in_features_ = 0;
  int out_features_ = 0;
  Parameter weight_;
  Parameter bias_;

  int cached_n_ = 0;
  int cached_c_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  std::vector<float> cached_input_;
};

// 2D cross-correlation over NCHW tensors with square kernel_size x kernel_size
// weights. Backward accumulates into weight and bias grads.
class Conv2d {
 public:
  Conv2d(int in_channels, int out_channels, int kernel_size, int stride = 1,
         int padding = 0, std::uint32_t seed = 42,
         const std::string& name_prefix = "conv2d");

  Tensor Forward(const Tensor& input);
  void ForwardInference(const Tensor& input, Tensor& out) const;
  Tensor Backward(const Tensor& d_out);

  std::vector<Parameter*> Parameters();

  int in_channels() const { return in_channels_; }
  int out_channels() const { return out_channels_; }
  int kernel_size() const { return kernel_size_; }
  int stride() const { return stride_; }
  int padding() const { return padding_; }
  const Parameter& weight() const { return weight_; }
  Parameter& weight() { return weight_; }
  const Parameter& bias() const { return bias_; }
  Parameter& bias() { return bias_; }

 private:
  int in_channels_ = 0;
  int out_channels_ = 0;
  int kernel_size_ = 0;
  int stride_ = 1;
  int padding_ = 0;
  Parameter weight_;
  Parameter bias_;

  int cached_n_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  int cached_out_h_ = 0;
  int cached_out_w_ = 0;
  std::vector<float> cached_input_;
};

// 2x2 stride-2 spatial max pooling; odd spatial extents are floored.
class MaxPool2d2x2 {
 public:
  Tensor Forward(const Tensor& input);
  void ForwardInference(const Tensor& input, Tensor& out) const;
  Tensor Backward(const Tensor& d_out);

 private:
  int cached_n_ = 0;
  int cached_c_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  int cached_out_h_ = 0;
  int cached_out_w_ = 0;
  std::vector<std::size_t> argmax_indices_;
};

// Nearest-neighbor spatial upsampling by 2x or to an explicit (target_h,
// target_w) so decoder skips align with odd encoder spectrogram dimensions.
class Upsample2dNearest {
 public:
  Tensor Forward(const Tensor& input);
  Tensor Forward(const Tensor& input, int target_h, int target_w);
  void ForwardInference(const Tensor& input, Tensor& out) const;
  void ForwardInference(const Tensor& input, int target_h, int target_w,
                        Tensor& out) const;
  Tensor Backward(const Tensor& d_out);

 private:
  int cached_n_ = 0;
  int cached_c_ = 0;
  int cached_in_h_ = 0;
  int cached_in_w_ = 0;
  int cached_out_h_ = 0;
  int cached_out_w_ = 0;
};

// Concatenates two tensors along the channel axis (axis 1 in NCHW).
Tensor ConcatChannels(const Tensor& a, const Tensor& b);

// Splits upstream channel-concatenation gradients into d_a (first ch_a
// channels) and d_b (remaining channels). Gradient values are written to .data.
void SplitChannelsGrad(const Tensor& d_out, int ch_a, Tensor& d_a, Tensor& d_b);

class ReLu {
 public:
  Tensor Forward(const Tensor& input);
  void ForwardInPlace(Tensor& x) const;
  Tensor Backward(const Tensor& d_out);

 private:
  int cached_n_ = 0;
  int cached_c_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  std::vector<float> cached_input_;
};

class LeakyReLu {
 public:
  explicit LeakyReLu(float alpha = 0.01f);

  Tensor Forward(const Tensor& input);
  void ForwardInPlace(Tensor& x) const;
  Tensor Backward(const Tensor& d_out);

  float alpha() const { return alpha_; }

 private:
  float alpha_ = 0.01f;
  int cached_n_ = 0;
  int cached_c_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  std::vector<float> cached_input_;
};

class Sigmoid {
 public:
  Tensor Forward(const Tensor& input);
  void ForwardInPlace(Tensor& x) const;
  Tensor Backward(const Tensor& d_out);

 private:
  int cached_n_ = 0;
  int cached_c_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  std::vector<float> cached_output_;
};

class Tanh {
 public:
  Tensor Forward(const Tensor& input);
  void ForwardInPlace(Tensor& x) const;
  Tensor Backward(const Tensor& d_out);

 private:
  int cached_n_ = 0;
  int cached_c_ = 0;
  int cached_h_ = 0;
  int cached_w_ = 0;
  std::vector<float> cached_output_;
};

}  // namespace overtone::ml

#endif  // OVT_ML_LAYERS_H_
