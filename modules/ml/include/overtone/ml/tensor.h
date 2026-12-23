#ifndef OVT_ML_TENSOR_H_
#define OVT_ML_TENSOR_H_

#include <cstddef>
#include <string>
#include <vector>

namespace overtone::ml {

// Contiguous 4D NCHW float32 tensor with paired gradient storage.
struct Tensor {
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
  std::vector<float> data;
  std::vector<float> grad;

  Tensor() = default;
  Tensor(int n_dim, int c_dim, int h_dim, int w_dim, bool allocate_grad = true);

  static Tensor Zeros(int n_dim, int c_dim, int h_dim, int w_dim,
                      bool allocate_grad = true);
  static Tensor FromVector(int n_dim, int c_dim, int h_dim, int w_dim,
                           std::vector<float> values,
                           bool allocate_grad = true);

  std::size_t size() const { return data.size(); }
  bool empty() const { return data.empty(); }

  std::size_t index(int ni, int ci, int hi, int wi) const {
    return ((static_cast<std::size_t>(ni) * static_cast<std::size_t>(c) +
             static_cast<std::size_t>(ci)) *
                static_cast<std::size_t>(h) +
            static_cast<std::size_t>(hi)) *
               static_cast<std::size_t>(w) +
           static_cast<std::size_t>(wi);
  }

  float& at(int ni, int ci, int hi, int wi) {
    return data[index(ni, ci, hi, wi)];
  }

  float at(int ni, int ci, int hi, int wi) const {
    return data[index(ni, ci, hi, wi)];
  }

  float& grad_at(int ni, int ci, int hi, int wi) {
    EnsureGrad();
    return grad[index(ni, ci, hi, wi)];
  }

  float grad_at(int ni, int ci, int hi, int wi) const {
    if (grad.empty()) {
      return 0.0f;
    }
    return grad[index(ni, ci, hi, wi)];
  }

  bool HasSameShape(const Tensor& other) const {
    return n == other.n && c == other.c && h == other.h && w == other.w;
  }

  void EnsureGrad();
  void ZeroGrad();
  void Fill(float value);
};

struct Parameter {
  std::string name;
  Tensor value;
};

}  // namespace overtone::ml

#endif  // OVT_ML_TENSOR_H_
