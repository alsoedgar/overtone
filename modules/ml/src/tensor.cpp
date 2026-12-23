#include "overtone/ml/tensor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace overtone::ml {
namespace {

std::size_t ComputeElementCount(int n_dim, int c_dim, int h_dim, int w_dim) {
  if (n_dim < 0 || c_dim < 0 || h_dim < 0 || w_dim < 0) {
    throw std::invalid_argument("Tensor dimensions must be non-negative.");
  }
  const std::size_t dims[4] = {
      static_cast<std::size_t>(n_dim),
      static_cast<std::size_t>(c_dim),
      static_cast<std::size_t>(h_dim),
      static_cast<std::size_t>(w_dim),
  };
  std::size_t count = 1;
  for (const std::size_t d : dims) {
    if (d == 0) {
      return 0;
    }
    if (count > std::numeric_limits<std::size_t>::max() / d) {
      throw std::overflow_error("Tensor element count overflows size_t.");
    }
    count *= d;
  }
  return count;
}

}  // namespace

Tensor::Tensor(int n_dim, int c_dim, int h_dim, int w_dim, bool allocate_grad)
    : n(n_dim), c(c_dim), h(h_dim), w(w_dim) {
  const std::size_t count = ComputeElementCount(n_dim, c_dim, h_dim, w_dim);
  data.assign(count, 0.0f);
  if (allocate_grad) {
    grad.assign(count, 0.0f);
  }
}

Tensor Tensor::Zeros(int n_dim, int c_dim, int h_dim, int w_dim,
                     bool allocate_grad) {
  return Tensor(n_dim, c_dim, h_dim, w_dim, allocate_grad);
}

Tensor Tensor::FromVector(int n_dim, int c_dim, int h_dim, int w_dim,
                          std::vector<float> values, bool allocate_grad) {
  const std::size_t expected = ComputeElementCount(n_dim, c_dim, h_dim, w_dim);
  if (values.size() != expected) {
    throw std::invalid_argument(
        "Tensor::FromVector value count does not match NCHW shape.");
  }
  Tensor t;
  t.n = n_dim;
  t.c = c_dim;
  t.h = h_dim;
  t.w = w_dim;
  t.data = std::move(values);
  if (allocate_grad) {
    t.grad.assign(expected, 0.0f);
  }
  return t;
}

void Tensor::EnsureGrad() {
  if (grad.size() != data.size()) {
    grad.assign(data.size(), 0.0f);
  }
}

void Tensor::ZeroGrad() {
  if (grad.size() != data.size()) {
    grad.assign(data.size(), 0.0f);
  } else {
    std::fill(grad.begin(), grad.end(), 0.0f);
  }
}

void Tensor::Fill(float value) {
  std::fill(data.begin(), data.end(), value);
}

}  // namespace overtone::ml
