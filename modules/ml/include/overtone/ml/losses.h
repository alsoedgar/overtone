#ifndef OVT_ML_LOSSES_H_
#define OVT_ML_LOSSES_H_

#include "overtone/ml/tensor.h"

namespace overtone::ml {

// Mean squared error; writes exact gradient w.r.t. pred into d_pred.data.
float MseLoss(const Tensor& pred, const Tensor& target, Tensor& d_pred);

// Mean absolute error; writes subgradient w.r.t. pred into d_pred.data.
float L1Loss(const Tensor& pred, const Tensor& target, Tensor& d_pred);

// Binary cross-entropy over probabilities clamped to [eps, 1 - eps].
// Gradient is evaluated on the clamped probability so saturated predictions
// remain trainable instead of stalling at zero gradient.
float BinaryCrossEntropyLoss(const Tensor& probs, const Tensor& target,
                             Tensor& d_probs, float eps = 1e-6f);

// Numerically stable binary cross-entropy directly on raw logits:
//   max(z, 0) - z * y + log(1 + exp(-|z|)), grad = (sigmoid(z) - y) / count.
float BinaryCrossEntropyWithLogitsLoss(const Tensor& logits,
                                       const Tensor& target, Tensor& d_logits);

}  // namespace overtone::ml

#endif  // OVT_ML_LOSSES_H_
