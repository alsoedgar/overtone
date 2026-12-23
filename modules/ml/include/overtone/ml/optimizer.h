#ifndef OVT_ML_OPTIMIZER_H_
#define OVT_ML_OPTIMIZER_H_


#include <cstdint>
#include <vector>

#include "overtone/ml/tensor.h"

namespace overtone::ml {

struct AdamConfig {
  float learning_rate = 1e-3f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0.0f;
  // Set <= 0 to disable global L2 gradient norm clipping.
  float grad_clip_norm = 5.0f;
};

// AdamW optimizer with global L2 gradient clipping and bias correction.
class AdamOptimizer {
 public:
  explicit AdamOptimizer(std::vector<Parameter*> params,
                         AdamConfig config = {});

  void ZeroGrad();
  void Step();

  std::uint64_t step_count() const { return t_; }
  const AdamConfig& config() const { return config_; }

 private:
  std::vector<Parameter*> params_;
  AdamConfig config_;
  std::vector<std::vector<float>> m_;
  std::vector<std::vector<float>> v_;
  std::uint64_t t_ = 0;
};

}  // namespace overtone::ml

#endif  // OVT_ML_OPTIMIZER_H_
