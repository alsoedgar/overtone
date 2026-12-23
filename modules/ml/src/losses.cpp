#include "overtone/ml/losses.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace overtone::ml {
namespace {

void ValidateLossInputs(const Tensor& pred, const Tensor& target,
                        Tensor& d_pred, const char* ctx) {
  if (!pred.HasSameShape(target)) {
    throw std::invalid_argument(std::string(ctx) +
                                ": pred and target shapes must match.");
  }
  if (pred.empty() || target.empty()) {
    throw std::invalid_argument(std::string(ctx) +
                                ": inputs must be non-empty.");
  }
  const std::size_t expected =
      static_cast<std::size_t>(pred.n) * static_cast<std::size_t>(pred.c) *
      static_cast<std::size_t>(pred.h) * static_cast<std::size_t>(pred.w);
  if (pred.data.size() != expected || target.data.size() != expected) {
    throw std::invalid_argument(std::string(ctx) +
                                ": tensor data size does not match shape.");
  }
  if (!d_pred.HasSameShape(pred) || d_pred.data.size() != expected) {
    d_pred = Tensor(pred.n, pred.c, pred.h, pred.w);
  } else {
    d_pred.EnsureGrad();
  }
}

double StableSigmoidDouble(double z) {
  if (z >= 0.0) {
    const double e = std::exp(-z);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(z);
  return e / (1.0 + e);
}

}  // namespace

float MseLoss(const Tensor& pred, const Tensor& target, Tensor& d_pred) {
  ValidateLossInputs(pred, target, d_pred, "MseLoss");
  const std::size_t count = pred.size();
  const double inv_count = 1.0 / static_cast<double>(count);
  const double grad_scale = 2.0 * inv_count;

  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double diff =
        static_cast<double>(pred.data[i]) - static_cast<double>(target.data[i]);
    sum += diff * diff;
    d_pred.data[i] = static_cast<float>(grad_scale * diff);
  }
  return static_cast<float>(sum * inv_count);
}

float L1Loss(const Tensor& pred, const Tensor& target, Tensor& d_pred) {
  ValidateLossInputs(pred, target, d_pred, "L1Loss");
  const std::size_t count = pred.size();
  const double inv_count = 1.0 / static_cast<double>(count);

  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double diff =
        static_cast<double>(pred.data[i]) - static_cast<double>(target.data[i]);
    sum += std::abs(diff);
    if (diff > 0.0) {
      d_pred.data[i] = static_cast<float>(inv_count);
    } else if (diff < 0.0) {
      d_pred.data[i] = static_cast<float>(-inv_count);
    } else {
      d_pred.data[i] = 0.0f;
    }
  }
  return static_cast<float>(sum * inv_count);
}

float BinaryCrossEntropyLoss(const Tensor& probs, const Tensor& target,
                             Tensor& d_probs, float eps) {
  if (!(eps > 0.0f && eps < 0.5f)) {
    throw std::invalid_argument(
        "BinaryCrossEntropyLoss: eps must lie in (0, 0.5).");
  }
  ValidateLossInputs(probs, target, d_probs, "BinaryCrossEntropyLoss");

  const std::size_t count = probs.size();
  const double inv_count = 1.0 / static_cast<double>(count);
  const double eps_d = static_cast<double>(eps);
  const double hi_d = 1.0 - eps_d;

  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double p =
        std::clamp(static_cast<double>(probs.data[i]), eps_d, hi_d);
    const double y = static_cast<double>(target.data[i]);
    sum -= y * std::log(p) + (1.0 - y) * std::log(1.0 - p);
    d_probs.data[i] =
        static_cast<float>(((p - y) / (p * (1.0 - p))) * inv_count);
  }
  return static_cast<float>(sum * inv_count);
}

float BinaryCrossEntropyWithLogitsLoss(const Tensor& logits,
                                       const Tensor& target, Tensor& d_logits) {
  ValidateLossInputs(logits, target, d_logits,
                     "BinaryCrossEntropyWithLogitsLoss");

  const std::size_t count = logits.size();
  const double inv_count = 1.0 / static_cast<double>(count);

  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double z = static_cast<double>(logits.data[i]);
    const double y = static_cast<double>(target.data[i]);
    sum += std::max(z, 0.0) - z * y + std::log1p(std::exp(-std::abs(z)));
    d_logits.data[i] =
        static_cast<float>((StableSigmoidDouble(z) - y) * inv_count);
  }
  return static_cast<float>(sum * inv_count);
}

}  // namespace overtone::ml
