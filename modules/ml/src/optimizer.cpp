#include "overtone/ml/optimizer.h"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace overtone::ml {

AdamOptimizer::AdamOptimizer(std::vector<Parameter*> params, AdamConfig config)
    : params_(std::move(params)), config_(config) {
  if (!std::isfinite(config_.learning_rate) || config_.learning_rate < 0.0f) {
    throw std::invalid_argument(
        "AdamOptimizer: learning_rate must be finite and non-negative.");
  }
  if (!(config_.beta1 >= 0.0f && config_.beta1 < 1.0f) ||
      !(config_.beta2 >= 0.0f && config_.beta2 < 1.0f)) {
    throw std::invalid_argument(
        "AdamOptimizer: beta1 and beta2 must lie in [0, 1).");
  }
  if (!std::isfinite(config_.eps) || config_.eps <= 0.0f) {
    throw std::invalid_argument("AdamOptimizer: eps must be finite and > 0.");
  }
  if (!std::isfinite(config_.weight_decay) || config_.weight_decay < 0.0f) {
    throw std::invalid_argument(
        "AdamOptimizer: weight_decay must be finite and non-negative.");
  }
  if (!std::isfinite(config_.grad_clip_norm) || config_.grad_clip_norm < 0.0f) {
    throw std::invalid_argument(
        "AdamOptimizer: grad_clip_norm must be finite and non-negative.");
  }

  m_.reserve(params_.size());
  v_.reserve(params_.size());
  for (Parameter* p : params_) {
    if (p == nullptr) {
      throw std::invalid_argument("AdamOptimizer: null Parameter pointer.");
    }
    p->value.EnsureGrad();
    m_.emplace_back(p->value.data.size(), 0.0f);
    v_.emplace_back(p->value.data.size(), 0.0f);
  }
}

void AdamOptimizer::ZeroGrad() {
  for (Parameter* p : params_) {
    p->value.ZeroGrad();
  }
}

void AdamOptimizer::Step() {
  double norm_sq = 0.0;
  for (std::size_t idx = 0; idx < params_.size(); ++idx) {
    Parameter* p = params_[idx];
    if (p->value.data.size() != p->value.grad.size() ||
        p->value.data.size() != m_[idx].size()) {
      throw std::invalid_argument(
          "AdamOptimizer::Step: parameter size changed after construction.");
    }
    for (const float g : p->value.grad) {
      const double gd = static_cast<double>(g);
      norm_sq += gd * gd;
    }
  }

  const double global_norm = std::sqrt(norm_sq);
  double clip_scale = 1.0;
  if (config_.grad_clip_norm > 0.0f && std::isfinite(global_norm) &&
      global_norm > static_cast<double>(config_.grad_clip_norm)) {
    clip_scale = static_cast<double>(config_.grad_clip_norm) / global_norm;
  }

  ++t_;
  const double beta1 = static_cast<double>(config_.beta1);
  const double beta2 = static_cast<double>(config_.beta2);
  const double one_minus_b1 = 1.0 - beta1;
  const double one_minus_b2 = 1.0 - beta2;
  const double lr = static_cast<double>(config_.learning_rate);
  const double eps = static_cast<double>(config_.eps);
  const double decay_factor =
      1.0 - lr * static_cast<double>(config_.weight_decay);
  const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(t_));
  const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(t_));

  for (std::size_t idx = 0; idx < params_.size(); ++idx) {
    Parameter* p = params_[idx];
    std::vector<float>& w_vec = p->value.data;
    const std::vector<float>& g_vec = p->value.grad;
    std::vector<float>& m_vec = m_[idx];
    std::vector<float>& v_vec = v_[idx];
    const std::size_t count = w_vec.size();

    for (std::size_t i = 0; i < count; ++i) {
      const double g = static_cast<double>(g_vec[i]) * clip_scale;
      const double m = beta1 * static_cast<double>(m_vec[i]) + one_minus_b1 * g;
      const double v =
          beta2 * static_cast<double>(v_vec[i]) + one_minus_b2 * g * g;
      m_vec[i] = static_cast<float>(m);
      v_vec[i] = static_cast<float>(v);

      const double m_hat = m / bc1;
      const double v_hat = v / bc2;
      double w = static_cast<double>(w_vec[i]);
      if (config_.weight_decay > 0.0f) {
        w *= decay_factor;
      }
      w -= lr * m_hat / (std::sqrt(v_hat) + eps);
      w_vec[i] = static_cast<float>(w);
    }
  }
}

}  // namespace overtone::ml
