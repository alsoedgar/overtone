#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "overtone/ml/layers.h"
#include "overtone/ml/losses.h"
#include "overtone/ml/optimizer.h"
#include "overtone/ml/serialization.h"
#include "overtone/ml/tensor.h"
#include "overtone/test/check.h"

using overtone::ml::AdamConfig;
using overtone::ml::AdamOptimizer;
using overtone::ml::BinaryCrossEntropyLoss;
using overtone::ml::BinaryCrossEntropyWithLogitsLoss;
using overtone::ml::ConcatChannels;
using overtone::ml::Conv2d;
using overtone::ml::InitMode;
using overtone::ml::L1Loss;
using overtone::ml::LeakyReLu;
using overtone::ml::Linear;
using overtone::ml::LoadWeights;
using overtone::ml::MaxPool2d2x2;
using overtone::ml::MseLoss;
using overtone::ml::Parameter;
using overtone::ml::ReLu;
using overtone::ml::SaveWeights;
using overtone::ml::Sigmoid;
using overtone::ml::SplitChannelsGrad;
using overtone::ml::Tanh;
using overtone::ml::Tensor;
using overtone::ml::Upsample2dNearest;

namespace {

double DotDouble(const Tensor& a, const Tensor& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    sum += static_cast<double>(a.data[i]) * static_cast<double>(b.data[i]);
  }
  return sum;
}

Tensor MakeRandomTensor(int n, int c, int h, int w, std::uint32_t seed,
                        float low = -1.0f, float high = 1.0f) {
  Tensor t(n, c, h, w);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  for (float& v : t.data) {
    v = dist(rng);
  }
  return t;
}

void ExpectGradMatch(const std::vector<float>& analytical,
                     std::vector<float>& target_buf,
                     const std::function<double()>& eval_fn, float eps,
                     double atol, double rtol) {
  OVT_EXPECT_EQ(analytical.size(), target_buf.size());
  for (std::size_t i = 0; i < target_buf.size(); ++i) {
    const float orig = target_buf[i];
    target_buf[i] = orig + eps;
    const double fp = eval_fn();
    target_buf[i] = orig - eps;
    const double fm = eval_fn();
    target_buf[i] = orig;

    const double numerical = (fp - fm) / (2.0 * static_cast<double>(eps));
    const double a = static_cast<double>(analytical[i]);
    const double tol =
        std::max(atol, rtol * std::max(std::abs(a), std::abs(numerical)));
    OVT_EXPECT_NEAR(a, numerical, tol);
  }
}

template <typename Fn>
bool ThrowsInvalidOrRuntime(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

struct TempFileGuard {
  std::filesystem::path path;
  ~TempFileGuard() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

}  // namespace

OVT_TEST(tensor_basics_and_validation) {
  Tensor z = Tensor::Zeros(2, 3, 4, 5);
  OVT_EXPECT_EQ(z.size(), static_cast<std::size_t>(120));
  OVT_EXPECT_EQ(z.grad.size(), static_cast<std::size_t>(120));

  z.at(1, 2, 3, 4) = 7.5f;
  z.grad_at(1, 2, 3, 4) = -2.25f;
  OVT_EXPECT_EQ(z.data.back(), 7.5f);
  OVT_EXPECT_EQ(z.grad.back(), -2.25f);

  z.ZeroGrad();
  OVT_EXPECT_EQ(z.grad.back(), 0.0f);
  z.Fill(3.0f);
  OVT_EXPECT_EQ(z.at(0, 0, 0, 0), 3.0f);

  Tensor from_vec = Tensor::FromVector(1, 2, 1, 2, {1.0f, 2.0f, 3.0f, 4.0f});
  OVT_EXPECT_EQ(from_vec.at(0, 1, 0, 1), 4.0f);
  OVT_EXPECT_TRUE(from_vec.HasSameShape(Tensor::Zeros(1, 2, 1, 2)));
  OVT_EXPECT_TRUE(!from_vec.HasSameShape(z));

  OVT_EXPECT_TRUE(ThrowsInvalidOrRuntime([] { (void)Tensor(-1, 1, 1, 1); }));
  OVT_EXPECT_TRUE(ThrowsInvalidOrRuntime(
      [] { (void)Tensor::FromVector(1, 1, 1, 3, {1.0f, 2.0f}); }));
}

OVT_TEST(linear_finite_difference_grad_check) {
  Linear layer(12, 5, 101, InitMode::kXavier, "fc");
  Tensor x = MakeRandomTensor(2, 2, 2, 3, 202);
  Tensor d_out = MakeRandomTensor(2, 5, 1, 1, 303);

  const Tensor y = layer.Forward(x);
  OVT_EXPECT_EQ(y.n, 2);
  OVT_EXPECT_EQ(y.c, 5);
  OVT_EXPECT_EQ(y.h, 1);
  OVT_EXPECT_EQ(y.w, 1);

  layer.weight().value.ZeroGrad();
  layer.bias().value.ZeroGrad();
  const Tensor d_x = layer.Backward(d_out);
  OVT_EXPECT_TRUE(d_x.HasSameShape(x));

  const auto eval = [&]() { return DotDouble(layer.Forward(x), d_out); };
  ExpectGradMatch(d_x.data, x.data, eval, 5e-3f, 2e-3, 1e-2);
  ExpectGradMatch(layer.weight().value.grad, layer.weight().value.data, eval,
                  5e-3f, 2e-3, 1e-2);
  ExpectGradMatch(layer.bias().value.grad, layer.bias().value.data, eval, 5e-3f,
                  2e-3, 1e-2);
}

OVT_TEST(conv2d_finite_difference_grad_check) {
  Conv2d conv(2, 3, 3, 1, 1, 404, "c1");
  Tensor x = MakeRandomTensor(2, 2, 4, 5, 505);
  Tensor d_out = MakeRandomTensor(2, 3, 4, 5, 606);

  const Tensor y = conv.Forward(x);
  OVT_EXPECT_EQ(y.n, 2);
  OVT_EXPECT_EQ(y.c, 3);
  OVT_EXPECT_EQ(y.h, 4);
  OVT_EXPECT_EQ(y.w, 5);

  conv.weight().value.ZeroGrad();
  conv.bias().value.ZeroGrad();
  const Tensor d_x = conv.Backward(d_out);
  OVT_EXPECT_TRUE(d_x.HasSameShape(x));

  const auto eval = [&]() { return DotDouble(conv.Forward(x), d_out); };
  ExpectGradMatch(d_x.data, x.data, eval, 5e-3f, 3e-3, 1.5e-2);
  ExpectGradMatch(conv.weight().value.grad, conv.weight().value.data, eval,
                  5e-3f, 3e-3, 1.5e-2);
  ExpectGradMatch(conv.bias().value.grad, conv.bias().value.data, eval, 5e-3f,
                  3e-3, 1.5e-2);

  // Also check strided conv2d shapes and input gradient.
  Conv2d conv_s2(2, 2, 3, 2, 1, 707, "c2");
  Tensor x2 = MakeRandomTensor(1, 2, 5, 6, 808);
  Tensor y2 = conv_s2.Forward(x2);
  OVT_EXPECT_EQ(y2.h, 3);
  OVT_EXPECT_EQ(y2.w, 3);
  Tensor d_out2 = MakeRandomTensor(1, 2, 3, 3, 909);
  const Tensor d_x2 = conv_s2.Backward(d_out2);
  ExpectGradMatch(
      d_x2.data, x2.data,
      [&]() { return DotDouble(conv_s2.Forward(x2), d_out2); }, 5e-3f, 3e-3,
      1.5e-2);
}

OVT_TEST(maxpool2d_odd_spatial_grad_check) {
  MaxPool2d2x2 pool;
  Tensor x(2, 2, 5, 7);
  // Distinct spacing avoids tie flips under finite-difference perturbation.
  for (std::size_t i = 0; i < x.size(); ++i) {
    x.data[i] = static_cast<float>((i * 37u) % x.size()) * 0.1f;
  }
  const Tensor y = pool.Forward(x);
  OVT_EXPECT_EQ(y.n, 2);
  OVT_EXPECT_EQ(y.c, 2);
  OVT_EXPECT_EQ(y.h, 2);
  OVT_EXPECT_EQ(y.w, 3);

  Tensor d_out = MakeRandomTensor(2, 2, 2, 3, 111);
  const Tensor d_x = pool.Backward(d_out);
  OVT_EXPECT_TRUE(d_x.HasSameShape(x));
  // Trailing odd row/column must receive zero gradient.
  for (int ni = 0; ni < 2; ++ni) {
    for (int ci = 0; ci < 2; ++ci) {
      for (int wi = 0; wi < 7; ++wi) {
        OVT_EXPECT_EQ(d_x.at(ni, ci, 4, wi), 0.0f);
      }
      for (int hi = 0; hi < 5; ++hi) {
        OVT_EXPECT_EQ(d_x.at(ni, ci, hi, 6), 0.0f);
      }
    }
  }
  ExpectGradMatch(
      d_x.data, x.data, [&]() { return DotDouble(pool.Forward(x), d_out); },
      5e-3f, 2e-3, 1e-2);
}

OVT_TEST(upsample_and_concat_grad_check) {
  Upsample2dNearest up2;
  Tensor x = MakeRandomTensor(2, 2, 2, 3, 222);
  const Tensor y2 = up2.Forward(x);
  OVT_EXPECT_EQ(y2.h, 4);
  OVT_EXPECT_EQ(y2.w, 6);
  Tensor d_out2 = MakeRandomTensor(2, 2, 4, 6, 333);
  const Tensor d_x2 = up2.Backward(d_out2);
  ExpectGradMatch(
      d_x2.data, x.data, [&]() { return DotDouble(up2.Forward(x), d_out2); },
      5e-3f, 2e-3, 1e-2);

  // Explicit odd target size for U-Net skip connection alignment.
  Upsample2dNearest up_odd;
  const Tensor y_odd = up_odd.Forward(x, 5, 7);
  OVT_EXPECT_EQ(y_odd.h, 5);
  OVT_EXPECT_EQ(y_odd.w, 7);
  Tensor d_out_odd = MakeRandomTensor(2, 2, 5, 7, 444);
  const Tensor d_x_odd = up_odd.Backward(d_out_odd);
  ExpectGradMatch(
      d_x_odd.data, x.data,
      [&]() { return DotDouble(up_odd.Forward(x, 5, 7), d_out_odd); }, 5e-3f,
      2e-3, 1e-2);

  Tensor a = MakeRandomTensor(2, 2, 3, 4, 555);
  Tensor b = MakeRandomTensor(2, 3, 3, 4, 666);
  const Tensor cat = ConcatChannels(a, b);
  OVT_EXPECT_EQ(cat.c, 5);
  Tensor d_cat = MakeRandomTensor(2, 5, 3, 4, 777);
  Tensor d_a;
  Tensor d_b;
  SplitChannelsGrad(d_cat, a.c, d_a, d_b);
  OVT_EXPECT_TRUE(d_a.HasSameShape(a));
  OVT_EXPECT_TRUE(d_b.HasSameShape(b));
  ExpectGradMatch(
      d_a.data, a.data,
      [&]() { return DotDouble(ConcatChannels(a, b), d_cat); }, 5e-3f, 2e-3,
      1e-2);
  ExpectGradMatch(
      d_b.data, b.data,
      [&]() { return DotDouble(ConcatChannels(a, b), d_cat); }, 5e-3f, 2e-3,
      1e-2);
}

OVT_TEST(activations_grad_check) {
  Tensor x = MakeRandomTensor(2, 2, 3, 3, 888, -2.0f, 2.0f);
  // Keep values away from kink at 0 for ReLu / LeakyReLu finite differences.
  for (float& v : x.data) {
    if (std::abs(v) < 0.1f) {
      v = v >= 0.0f ? 0.25f : -0.25f;
    }
  }
  Tensor d_out = MakeRandomTensor(2, 2, 3, 3, 999);

  ReLu relu;
  (void)relu.Forward(x);
  const Tensor d_relu = relu.Backward(d_out);
  ExpectGradMatch(
      d_relu.data, x.data, [&]() { return DotDouble(relu.Forward(x), d_out); },
      2e-3f, 2e-3, 1e-2);

  LeakyReLu lrelu(0.15f);
  (void)lrelu.Forward(x);
  const Tensor d_lrelu = lrelu.Backward(d_out);
  ExpectGradMatch(
      d_lrelu.data, x.data,
      [&]() { return DotDouble(lrelu.Forward(x), d_out); }, 2e-3f, 2e-3, 1e-2);

  Sigmoid sig;
  const Tensor s_out = sig.Forward(x);
  const Tensor d_sig = sig.Backward(d_out);
  OVT_EXPECT_TRUE(s_out.size() == x.size());
  ExpectGradMatch(
      d_sig.data, x.data, [&]() { return DotDouble(sig.Forward(x), d_out); },
      2e-3f, 2e-3, 1e-2);

  // Verify Sigmoid numerical stability on extreme magnitudes.
  Tensor extreme = Tensor::FromVector(1, 1, 1, 2, {-80.0f, 80.0f});
  const Tensor s_ext = sig.Forward(extreme);
  OVT_EXPECT_TRUE(std::isfinite(s_ext.data[0]) && std::isfinite(s_ext.data[1]));
  OVT_EXPECT_NEAR(s_ext.data[0], 0.0, 1e-6);
  OVT_EXPECT_NEAR(s_ext.data[1], 1.0, 1e-6);

  Tanh th;
  (void)th.Forward(x);
  const Tensor d_th = th.Backward(d_out);
  ExpectGradMatch(
      d_th.data, x.data, [&]() { return DotDouble(th.Forward(x), d_out); },
      2e-3f, 2e-3, 1e-2);
}

OVT_TEST(losses_grad_check) {
  Tensor pred = MakeRandomTensor(2, 2, 2, 3, 123, -1.5f, 1.5f);
  Tensor target = MakeRandomTensor(2, 2, 2, 3, 456, 0.0f, 1.0f);
  Tensor d_pred;

  (void)MseLoss(pred, target, d_pred);
  ExpectGradMatch(
      d_pred.data, pred.data,
      [&]() {
        Tensor tmp;
        return static_cast<double>(MseLoss(pred, target, tmp));
      },
      2e-3f, 1e-3, 1e-2);

  // Keep differences away from 0 for L1 subgradient finite-difference check.
  Tensor l1_pred = pred;
  for (std::size_t i = 0; i < l1_pred.size(); ++i) {
    if (std::abs(l1_pred.data[i] - target.data[i]) < 0.1f) {
      l1_pred.data[i] += 0.25f;
    }
  }
  (void)L1Loss(l1_pred, target, d_pred);
  ExpectGradMatch(
      d_pred.data, l1_pred.data,
      [&]() {
        Tensor tmp;
        return static_cast<double>(L1Loss(l1_pred, target, tmp));
      },
      2e-3f, 1e-3, 1e-2);

  Tensor probs = MakeRandomTensor(2, 2, 2, 3, 789, 0.05f, 0.95f);
  (void)BinaryCrossEntropyLoss(probs, target, d_pred);
  ExpectGradMatch(
      d_pred.data, probs.data,
      [&]() {
        Tensor tmp;
        return static_cast<double>(BinaryCrossEntropyLoss(probs, target, tmp));
      },
      1e-3f, 2e-3, 1e-2);

  Tensor sat_probs = Tensor::FromVector(1, 1, 1, 2, {0.0f, 1.0f});
  Tensor sat_tgt = Tensor::FromVector(1, 1, 1, 2, {1.0f, 0.0f});
  const float sat_loss = BinaryCrossEntropyLoss(sat_probs, sat_tgt, d_pred);
  OVT_EXPECT_TRUE(std::isfinite(sat_loss));
  OVT_EXPECT_TRUE(std::isfinite(d_pred.data[0]) &&
                  std::isfinite(d_pred.data[1]));

  (void)BinaryCrossEntropyWithLogitsLoss(pred, target, d_pred);
  ExpectGradMatch(
      d_pred.data, pred.data,
      [&]() {
        Tensor tmp;
        return static_cast<double>(
            BinaryCrossEntropyWithLogitsLoss(pred, target, tmp));
      },
      2e-3f, 1e-3, 1e-2);

  // Extreme logits should remain finite with near-exact asymptotics.
  Tensor ext_logits = Tensor::FromVector(1, 1, 1, 2, {50.0f, -50.0f});
  Tensor ext_tgt = Tensor::FromVector(1, 1, 1, 2, {0.0f, 1.0f});
  const float ext_loss =
      BinaryCrossEntropyWithLogitsLoss(ext_logits, ext_tgt, d_pred);
  OVT_EXPECT_NEAR(ext_loss, 50.0, 1e-3);
  OVT_EXPECT_NEAR(d_pred.data[0], 0.5, 1e-5);
  OVT_EXPECT_NEAR(d_pred.data[1], -0.5, 1e-5);
}

OVT_TEST(adam_optimizer_clip_and_decay) {
  Parameter p{"p", Tensor::FromVector(1, 1, 1, 2, {10.0f, -10.0f})};
  AdamConfig cfg;
  cfg.learning_rate = 0.1f;
  cfg.weight_decay = 0.5f;
  cfg.grad_clip_norm = 1.0f;

  AdamOptimizer opt({&p}, cfg);
  p.value.grad = {0.0f, 0.0f};
  opt.Step();
  OVT_EXPECT_EQ(opt.step_count(), static_cast<std::uint64_t>(1));
  OVT_EXPECT_NEAR(p.value.data[0], 9.5, 1e-5);
  OVT_EXPECT_NEAR(p.value.data[1], -9.5, 1e-5);

  // Very large gradients get globally clipped so step magnitude stays bounded.
  p.value.data = {0.0f, 0.0f};
  p.value.grad = {3000.0f, 4000.0f};
  AdamConfig clip_cfg;
  clip_cfg.learning_rate = 0.1f;
  clip_cfg.grad_clip_norm = 1.0f;
  AdamOptimizer clip_opt({&p}, clip_cfg);
  clip_opt.Step();
  OVT_EXPECT_NEAR(p.value.data[0], -0.1, 1e-4);
  OVT_EXPECT_NEAR(p.value.data[1], -0.1, 1e-4);
  clip_opt.ZeroGrad();
  OVT_EXPECT_EQ(p.value.grad[0], 0.0f);
  OVT_EXPECT_EQ(p.value.grad[1], 0.0f);
}

OVT_TEST(xor_mlp_convergence) {
  Linear fc1(2, 8, 17, InitMode::kXavier, "fc1");
  Tanh act1;
  Linear fc2(8, 1, 29, InitMode::kXavier, "fc2");
  Sigmoid act2;

  std::vector<Parameter*> params = fc1.Parameters();
  for (Parameter* p : fc2.Parameters()) {
    params.push_back(p);
  }
  AdamConfig cfg;
  cfg.learning_rate = 0.05f;
  cfg.grad_clip_norm = 5.0f;
  AdamOptimizer opt(params, cfg);

  const Tensor x = Tensor::FromVector(
      4, 2, 1, 1, {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f});
  const Tensor y = Tensor::FromVector(4, 1, 1, 1, {0.0f, 1.0f, 1.0f, 0.0f});

  float loss = 1.0f;
  Tensor d_probs;
  Tensor probs;
  for (int step = 0; step < 400; ++step) {
    opt.ZeroGrad();
    const Tensor h = act1.Forward(fc1.Forward(x));
    probs = act2.Forward(fc2.Forward(h));
    loss = BinaryCrossEntropyLoss(probs, y, d_probs);
    const Tensor d_h = fc2.Backward(act2.Backward(d_probs));
    (void)fc1.Backward(act1.Backward(d_h));
    opt.Step();
  }

  OVT_EXPECT_TRUE(loss < 0.05f);
  int correct = 0;
  for (int i = 0; i < 4; ++i) {
    const float pred_label =
        probs.data[static_cast<std::size_t>(i)] >= 0.5f ? 1.0f : 0.0f;
    if (pred_label == y.data[static_cast<std::size_t>(i)]) {
      ++correct;
    }
  }
  OVT_EXPECT_EQ(correct, 4);
}

OVT_TEST(tiny_unet_reconstructs_bar_masks) {
  // Odd spatial size 7x7 exercises MaxPool flooring and explicit skip
  // alignment.
  constexpr int kH = 7;
  constexpr int kW = 7;

  Conv2d enc1(1, 4, 3, 1, 1, 11, "enc1");
  LeakyReLu a1(0.1f);
  MaxPool2d2x2 pool;
  Conv2d bot(4, 6, 3, 1, 1, 22, "bot");
  LeakyReLu a2(0.1f);
  Upsample2dNearest up;
  Conv2d dec1(10, 4, 3, 1, 1, 33, "dec1");
  LeakyReLu a3(0.1f);
  Conv2d out_conv(4, 1, 1, 1, 0, 44, "out");

  std::vector<Parameter*> params;
  for (Conv2d* layer : {&enc1, &bot, &dec1, &out_conv}) {
    for (Parameter* p : layer->Parameters()) {
      params.push_back(p);
    }
  }
  AdamConfig cfg;
  cfg.learning_rate = 0.03f;
  cfg.grad_clip_norm = 5.0f;
  AdamOptimizer opt(params, cfg);

  auto make_bar_batch = [&](std::uint32_t noise_seed, float noise_amp) {
    // 4 samples: two horizontal bars and two vertical bars at distinct
    // positions.
    Tensor inp(4, 1, kH, kW);
    Tensor tgt(4, 1, kH, kW);
    std::mt19937 rng(noise_seed);
    std::uniform_real_distribution<float> noise(-noise_amp, noise_amp);
    const int positions[4] = {1, 5, 2, 4};
    for (int ni = 0; ni < 4; ++ni) {
      const bool horizontal = (ni < 2);
      const int pos = positions[ni];
      for (int hi = 0; hi < kH; ++hi) {
        for (int wi = 0; wi < kW; ++wi) {
          const float mask =
              ((horizontal && hi == pos) || (!horizontal && wi == pos)) ? 1.0f
                                                                        : 0.0f;
          tgt.at(ni, 0, hi, wi) = mask;
          inp.at(ni, 0, hi, wi) = mask + noise(rng);
        }
      }
    }
    return std::pair<Tensor, Tensor>{std::move(inp), std::move(tgt)};
  };

  auto forward = [&](const Tensor& x) {
    const Tensor e1 = a1.Forward(enc1.Forward(x));
    const Tensor p1 = pool.Forward(e1);
    const Tensor b = a2.Forward(bot.Forward(p1));
    const Tensor u = up.Forward(b, e1.h, e1.w);
    const Tensor cat = ConcatChannels(e1, u);
    const Tensor d = a3.Forward(dec1.Forward(cat));
    return out_conv.Forward(d);
  };

  Tensor d_logits;
  for (int step = 0; step < 250; ++step) {
    const auto [train_x, train_y] =
        make_bar_batch(static_cast<std::uint32_t>(1000 + step), 0.1f);
    opt.ZeroGrad();
    const Tensor logits = forward(train_x);
    (void)BinaryCrossEntropyWithLogitsLoss(logits, train_y, d_logits);

    const Tensor d_d = out_conv.Backward(d_logits);
    const Tensor d_cat = dec1.Backward(a3.Backward(d_d));
    Tensor d_e1_skip;
    Tensor d_u;
    SplitChannelsGrad(d_cat, enc1.out_channels(), d_e1_skip, d_u);
    const Tensor d_b = up.Backward(d_u);
    const Tensor d_p1 = bot.Backward(a2.Backward(d_b));
    Tensor d_e1_main = pool.Backward(d_p1);
    for (std::size_t i = 0; i < d_e1_main.size(); ++i) {
      d_e1_main.data[i] += d_e1_skip.data[i];
    }
    (void)enc1.Backward(a1.Backward(d_e1_main));
    opt.Step();
  }

  const auto [test_x, test_y] = make_bar_batch(99999u, 0.15f);
  const Tensor test_logits = forward(test_x);
  const float test_loss =
      BinaryCrossEntropyWithLogitsLoss(test_logits, test_y, d_logits);
  OVT_EXPECT_TRUE(test_loss < 0.02f);

  for (std::size_t i = 0; i < test_logits.size(); ++i) {
    const float pred = test_logits.data[i] >= 0.0f ? 1.0f : 0.0f;
    OVT_EXPECT_EQ(pred, test_y.data[i]);
  }
}

OVT_TEST(serialization_roundtrip_and_validation) {
  TempFileGuard guard{std::filesystem::temp_directory_path() /
                      "ovt_ml_weights_test.bin"};
  const std::string path = guard.path.string();

  Linear l1(4, 3, 55, InitMode::kHe, "layer1");
  Conv2d c1(2, 2, 3, 1, 1, 66, "conv1");
  std::vector<Parameter*> src = l1.Parameters();
  for (Parameter* p : c1.Parameters()) {
    src.push_back(p);
  }
  SaveWeights(path, src);

  Linear l1_dst(4, 3, 999, InitMode::kHe, "layer1");
  Conv2d c1_dst(2, 2, 3, 1, 1, 888, "conv1");
  std::vector<Parameter*> dst = l1_dst.Parameters();
  for (Parameter* p : c1_dst.Parameters()) {
    dst.push_back(p);
  }
  OVT_EXPECT_TRUE(dst[0]->value.data != src[0]->value.data);
  LoadWeights(path, dst);
  for (std::size_t i = 0; i < src.size(); ++i) {
    OVT_EXPECT_EQ(dst[i]->value.data.size(), src[i]->value.data.size());
    for (std::size_t j = 0; j < src[i]->value.data.size(); ++j) {
      OVT_EXPECT_EQ(dst[i]->value.data[j], src[i]->value.data[j]);
    }
  }

  // Reject mismatched shape.
  Linear bad_shape(5, 3, 1, InitMode::kHe, "layer1");
  std::vector<Parameter*> bad_params = bad_shape.Parameters();
  for (Parameter* p : c1_dst.Parameters()) {
    bad_params.push_back(p);
  }
  const auto saved_copy = bad_params[0]->value.data;
  OVT_EXPECT_TRUE(
      ThrowsInvalidOrRuntime([&] { LoadWeights(path, bad_params); }));
  // Verify strong exception safety (weights unchanged on failed load).
  OVT_EXPECT_TRUE(bad_params[0]->value.data == saved_copy);

  // Reject mismatched parameter name.
  Linear bad_name(4, 3, 1, InitMode::kHe, "wrong_name");
  std::vector<Parameter*> bad_name_params = bad_name.Parameters();
  for (Parameter* p : c1_dst.Parameters()) {
    bad_name_params.push_back(p);
  }
  OVT_EXPECT_TRUE(
      ThrowsInvalidOrRuntime([&] { LoadWeights(path, bad_name_params); }));

  // Reject mismatched parameter count.
  std::vector<Parameter*> short_params = l1_dst.Parameters();
  OVT_EXPECT_TRUE(
      ThrowsInvalidOrRuntime([&] { LoadWeights(path, short_params); }));

  // Reject corrupted magic header.
  {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(0);
    f.put('X');
  }
  OVT_EXPECT_TRUE(ThrowsInvalidOrRuntime([&] { LoadWeights(path, dst); }));
}

OVT_TEST(forward_inference_and_in_place_match_forward) {
  auto expect_exact = [](const Tensor& a, const Tensor& b) {
    OVT_EXPECT_TRUE(a.HasSameShape(b));
    for (std::size_t i = 0; i < a.size(); ++i) {
      OVT_EXPECT_EQ(a.data[i], b.data[i]);
    }
  };

  auto ref_conv2d = [](const Conv2d& layer, const Tensor& input) {
    const int k = layer.kernel_size();
    const int s = layer.stride();
    const int p = layer.padding();
    const int out_h = (input.h + 2 * p - k) / s + 1;
    const int out_w = (input.w + 2 * p - k) / s + 1;
    Tensor out(input.n, layer.out_channels(), out_h, out_w);
    for (int ni = 0; ni < input.n; ++ni) {
      for (int oc = 0; oc < layer.out_channels(); ++oc) {
        for (int oh = 0; oh < out_h; ++oh) {
          for (int ow = 0; ow < out_w; ++ow) {
            float sum = layer.bias().value.at(oc, 0, 0, 0);
            for (int ic = 0; ic < layer.in_channels(); ++ic) {
              for (int kh = 0; kh < k; ++kh) {
                const int ih = oh * s - p + kh;
                if (ih < 0 || ih >= input.h) continue;
                for (int kw = 0; kw < k; ++kw) {
                  const int iw = ow * s - p + kw;
                  if (iw < 0 || iw >= input.w) continue;
                  sum += input.at(ni, ic, ih, iw) *
                         layer.weight().value.at(oc, ic, kh, kw);
                }
              }
            }
            out.at(ni, oc, oh, ow) = sum;
          }
        }
      }
    }
    return out;
  };

  auto expect_near_tensor = [](const Tensor& a, const Tensor& b, double tol) {
    OVT_EXPECT_TRUE(a.HasSameShape(b));
    for (std::size_t i = 0; i < a.size(); ++i) {
      OVT_EXPECT_NEAR(a.data[i], b.data[i], tol);
    }
  };

  // Linear: verify fresh output, buffer reuse, and preserved backward cache.
  Linear fc(12, 5, 101, InitMode::kXavier, "fc");
  const Tensor fc_x = MakeRandomTensor(2, 2, 2, 3, 202);
  const Tensor fc_other = MakeRandomTensor(2, 2, 2, 3, 203);
  const Tensor fc_y = fc.Forward(fc_x);
  Tensor fc_out;
  fc.ForwardInference(fc_x, fc_out);
  expect_exact(fc_y, fc_out);
  const float* fc_ptr = fc_out.data.data();
  fc.ForwardInference(fc_other, fc_out);
  OVT_EXPECT_TRUE(fc_out.data.data() == fc_ptr);
  const Tensor fc_dout = MakeRandomTensor(2, 5, 1, 1, 204);
  const Tensor fc_dx_after_inf = fc.Backward(fc_dout);
  (void)fc.Forward(fc_x);
  const Tensor fc_dx_ref = fc.Backward(fc_dout);
  expect_exact(fc_dx_after_inf, fc_dx_ref);

  // Conv2d: k=3/s=1/p=1, k=1/s=1/p=0, strided k=3/s=2/p=1, k=5/s=1/p=2, w=1.
  struct ConvCase {
    int in_c;
    int out_c;
    int k;
    int s;
    int p;
    int h;
    int w;
    std::uint32_t seed;
  };
  const ConvCase cases[] = {
      {3, 4, 3, 1, 1, 6, 7, 301},
      {3, 5, 1, 1, 0, 5, 4, 302},
      {2, 3, 3, 2, 1, 7, 8, 303},
      {2, 3, 5, 1, 2, 6, 5, 304},
      {2, 3, 3, 1, 1, 4, 1, 305},
  };
  for (const ConvCase& cc : cases) {
    Conv2d conv(cc.in_c, cc.out_c, cc.k, cc.s, cc.p, cc.seed, "c");
    const Tensor x = MakeRandomTensor(2, cc.in_c, cc.h, cc.w, cc.seed + 10u);
    const Tensor y = conv.Forward(x);
    expect_near_tensor(y, ref_conv2d(conv, x), 1e-5);
    Tensor out;
    conv.ForwardInference(x, out);
    expect_exact(y, out);
    const float* ptr = out.data.data();
    conv.ForwardInference(x, out);
    OVT_EXPECT_TRUE(out.data.data() == ptr);
    expect_exact(y, out);
  }

  // MaxPool2d2x2: even and odd spatial dims.
  MaxPool2d2x2 pool;
  for (const auto& [h, w] : std::vector<std::pair<int, int>>{{4, 6}, {5, 7}}) {
    const Tensor x =
        MakeRandomTensor(2, 3, h, w, static_cast<std::uint32_t>(h * 31 + w));
    const Tensor y = pool.Forward(x);
    Tensor out;
    pool.ForwardInference(x, out);
    expect_exact(y, out);
    const float* ptr = out.data.data();
    pool.ForwardInference(x, out);
    OVT_EXPECT_TRUE(out.data.data() == ptr);
  }

  // Upsample2dNearest: exact 2x fast path and odd explicit target size.
  Upsample2dNearest up;
  const Tensor ux = MakeRandomTensor(2, 3, 3, 4, 401);
  const Tensor uy2 = up.Forward(ux);
  Tensor uout2;
  up.ForwardInference(ux, uout2);
  expect_exact(uy2, uout2);
  const float* uptr2 = uout2.data.data();
  up.ForwardInference(ux, uout2);
  OVT_EXPECT_TRUE(uout2.data.data() == uptr2);

  const Tensor uy_odd = up.Forward(ux, 5, 7);
  Tensor uout_odd;
  up.ForwardInference(ux, 5, 7, uout_odd);
  expect_exact(uy_odd, uout_odd);

  // Activations: ForwardInPlace matches Forward across all activation layers.
  const Tensor ax = MakeRandomTensor(2, 2, 3, 4, 501, -4.0f, 4.0f);
  ReLu relu;
  Tensor r_buf = ax;
  relu.ForwardInPlace(r_buf);
  expect_exact(relu.Forward(ax), r_buf);

  LeakyReLu lrelu(0.15f);
  Tensor lr_buf = ax;
  lrelu.ForwardInPlace(lr_buf);
  expect_exact(lrelu.Forward(ax), lr_buf);

  Sigmoid sig;
  Tensor s_buf = ax;
  sig.ForwardInPlace(s_buf);
  expect_exact(sig.Forward(ax), s_buf);
  Tensor extreme = Tensor::FromVector(1, 1, 1, 2, {-80.0f, 80.0f});
  sig.ForwardInPlace(extreme);
  OVT_EXPECT_NEAR(extreme.data[0], 0.0, 1e-6);
  OVT_EXPECT_NEAR(extreme.data[1], 1.0, 1e-6);

  Tanh th;
  Tensor t_buf = ax;
  th.ForwardInPlace(t_buf);
  expect_exact(th.Forward(ax), t_buf);
}

OVT_MAIN()
