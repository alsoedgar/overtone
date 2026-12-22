#include "overtone/core/dsp.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace overtone::core {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr int kSincHalfTaps = 16;

double Sinc(double x) {
  if (std::abs(x) < 1e-12) return 1.0;
  const double px = std::numbers::pi_v<double> * x;
  return std::sin(px) / px;
}

}  // namespace

bool IsPowerOfTwo(std::size_t n) { return n > 0 && (n & (n - 1)) == 0; }

std::size_t NextPowerOfTwo(std::size_t n) {
  if (n <= 1) return 1;
  std::size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

std::vector<float> MakeWindow(int size, WindowType type, bool periodic) {
  if (size <= 0) return {};
  std::vector<float> w(static_cast<std::size_t>(size), 1.0f);
  if (size == 1 || type == WindowType::kRectangular) return w;

  const double denom =
      periodic ? static_cast<double>(size) : static_cast<double>(size - 1);
  for (int i = 0; i < size; ++i) {
    const double x = static_cast<double>(i) / denom;
    switch (type) {
      case WindowType::kHann:
        w[static_cast<std::size_t>(i)] =
            static_cast<float>(0.5 - 0.5 * std::cos(kTwoPi * x));
        break;
      case WindowType::kHamming:
        w[static_cast<std::size_t>(i)] =
            static_cast<float>(0.54 - 0.46 * std::cos(kTwoPi * x));
        break;
      case WindowType::kBlackmanHarris:
        w[static_cast<std::size_t>(i)] = static_cast<float>(
            0.35875 - 0.48829 * std::cos(kTwoPi * x) +
            0.14128 * std::cos(2.0 * kTwoPi * x) -
            0.01168 * std::cos(3.0 * kTwoPi * x));
        break;
      case WindowType::kRectangular:
        break;
    }
  }
  return w;
}

void FftInPlace(std::vector<std::complex<float>>& buf, bool inverse) {
  const std::size_t n = buf.size();
  if (n <= 1) return;
  if (!IsPowerOfTwo(n)) {
    throw std::invalid_argument(
        "FftInPlace requires a power-of-two buffer size");
  }

  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(buf[i], buf[j]);
  }

  const double sign = inverse ? 1.0 : -1.0;
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double angle = sign * kTwoPi / static_cast<double>(len);
    const std::complex<double> wlen(std::cos(angle), std::sin(angle));
    const std::size_t half = len >> 1;
    for (std::size_t i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      for (std::size_t j = 0; j < half; ++j) {
        const std::complex<double> u(buf[i + j].real(), buf[i + j].imag());
        const std::complex<double> v =
            w * std::complex<double>(buf[i + j + half].real(),
                                     buf[i + j + half].imag());
        const auto sum = u + v;
        const auto diff = u - v;
        buf[i + j] = {static_cast<float>(sum.real()),
                      static_cast<float>(sum.imag())};
        buf[i + j + half] = {static_cast<float>(diff.real()),
                             static_cast<float>(diff.imag())};
        w *= wlen;
      }
    }
  }

  if (inverse) {
    const float inv_n = 1.0f / static_cast<float>(n);
    for (auto& c : buf) c *= inv_n;
  }
}

Spectrogram Stft(const AudioBuffer& input, int fft_size, int hop_size,
                 WindowType window_type) {
  if (fft_size <= 0 || !IsPowerOfTwo(static_cast<std::size_t>(fft_size))) {
    throw std::invalid_argument("Stft fft_size must be a positive power of two");
  }
  if (hop_size <= 0) {
    throw std::invalid_argument("Stft hop_size must be positive");
  }

  const AudioBuffer mono = input.channels == 1 ? input : input.ToMono();
  Spectrogram spec;
  spec.sample_rate = mono.sample_rate;
  spec.fft_size = fft_size;
  spec.hop_size = hop_size;
  spec.num_bins = fft_size / 2 + 1;
  if (mono.samples.empty()) return spec;

  const int n_samples = static_cast<int>(mono.samples.size());
  const int num_frames =
      (n_samples <= fft_size) ? 1 : (1 + (n_samples - 1) / hop_size);
  spec.num_frames = num_frames;
  spec.data.assign(static_cast<std::size_t>(num_frames) *
                       static_cast<std::size_t>(spec.num_bins),
                   {0.0f, 0.0f});

  const std::vector<float> window = MakeWindow(fft_size, window_type, true);
  std::vector<std::complex<float>> fft_buf(static_cast<std::size_t>(fft_size));

  for (int f = 0; f < num_frames; ++f) {
    const int start = f * hop_size;
    for (int i = 0; i < fft_size; ++i) {
      const int idx = start + i;
      const float sample =
          (idx < n_samples) ? mono.samples[static_cast<std::size_t>(idx)] : 0.0f;
      fft_buf[static_cast<std::size_t>(i)] = {
          sample * window[static_cast<std::size_t>(i)], 0.0f};
    }
    FftInPlace(fft_buf, false);
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
    for (int b = 0; b < spec.num_bins; ++b) {
      spec.data[row + static_cast<std::size_t>(b)] =
          fft_buf[static_cast<std::size_t>(b)];
    }
  }
  return spec;
}

AudioBuffer Istft(const Spectrogram& spec, int expected_num_frames,
                  WindowType window_type) {
  AudioBuffer out;
  out.sample_rate = spec.sample_rate;
  out.channels = 1;
  if (spec.num_frames <= 0 || spec.fft_size <= 0 || spec.hop_size <= 0) {
    return out;
  }
  const int fft_size = spec.fft_size;
  const int hop_size = spec.hop_size;
  if (!IsPowerOfTwo(static_cast<std::size_t>(fft_size))) {
    throw std::invalid_argument("Istft fft_size must be a power of two");
  }

  const std::size_t total_len =
      static_cast<std::size_t>((spec.num_frames - 1) * hop_size + fft_size);
  std::vector<float> accum(total_len, 0.0f);
  std::vector<float> win_sq_sum(total_len, 0.0f);

  const std::vector<float> window = MakeWindow(fft_size, window_type, true);
  std::vector<std::complex<float>> fft_buf(static_cast<std::size_t>(fft_size));

  for (int f = 0; f < spec.num_frames; ++f) {
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
    fft_buf[0] = {spec.data[row].real(), 0.0f};
    for (int b = 1; b < fft_size / 2; ++b) {
      const auto c = spec.data[row + static_cast<std::size_t>(b)];
      fft_buf[static_cast<std::size_t>(b)] = c;
      fft_buf[static_cast<std::size_t>(fft_size - b)] = std::conj(c);
    }
    fft_buf[static_cast<std::size_t>(fft_size / 2)] = {
        spec.data[row + static_cast<std::size_t>(fft_size / 2)].real(), 0.0f};

    FftInPlace(fft_buf, true);

    const std::size_t start = static_cast<std::size_t>(f * hop_size);
    for (int i = 0; i < fft_size; ++i) {
      const float w = window[static_cast<std::size_t>(i)];
      accum[start + static_cast<std::size_t>(i)] +=
          fft_buf[static_cast<std::size_t>(i)].real() * w;
      win_sq_sum[start + static_cast<std::size_t>(i)] += w * w;
    }
  }

  for (std::size_t i = 0; i < total_len; ++i) {
    if (win_sq_sum[i] > 1e-6f) {
      accum[i] /= win_sq_sum[i];
    }
  }

  if (expected_num_frames >= 0) {
    accum.resize(static_cast<std::size_t>(expected_num_frames), 0.0f);
  }
  out.samples = std::move(accum);
  return out;
}

std::vector<float> ComputeMagnitudeSpectrogram(const Spectrogram& spec) {
  std::vector<float> mag(spec.data.size(), 0.0f);
  for (std::size_t i = 0; i < spec.data.size(); ++i) {
    mag[i] = std::abs(spec.data[i]);
  }
  return mag;
}

std::vector<float> ComputeSpectralFlux(const Spectrogram& spec,
                                       bool log_compress, float log_c) {
  if (spec.num_frames <= 0 || spec.num_bins <= 0) return {};
  std::vector<float> flux(static_cast<std::size_t>(spec.num_frames), 0.0f);
  std::vector<float> prev(static_cast<std::size_t>(spec.num_bins), 0.0f);
  std::vector<float> curr(static_cast<std::size_t>(spec.num_bins), 0.0f);

  for (int f = 0; f < spec.num_frames; ++f) {
    float sum = 0.0f;
    for (int b = 0; b < spec.num_bins; ++b) {
      float m = spec.Mag(f, b);
      if (log_compress) m = std::log1p(log_c * m);
      curr[static_cast<std::size_t>(b)] = m;
      if (f > 0) {
        const float d = m - prev[static_cast<std::size_t>(b)];
        if (d > 0.0f) sum += d;
      }
    }
    flux[static_cast<std::size_t>(f)] = sum;
    std::swap(prev, curr);
  }
  return flux;
}

std::vector<float> ResampleLinear(const std::vector<float>& input, int src_sr,
                                  int dst_sr) {
  if (input.empty() || src_sr <= 0 || dst_sr <= 0) return {};
  if (src_sr == dst_sr) return input;

  const double ratio = static_cast<double>(src_sr) / static_cast<double>(dst_sr);
  const std::size_t out_len = std::max<std::size_t>(
      1, static_cast<std::size_t>(
             std::llround(static_cast<double>(input.size()) / ratio)));
  std::vector<float> out(out_len, 0.0f);
  const std::size_t last = input.size() - 1;
  for (std::size_t i = 0; i < out_len; ++i) {
    const double pos = static_cast<double>(i) * ratio;
    const std::size_t i0 = std::min(last, static_cast<std::size_t>(pos));
    const std::size_t i1 = std::min(last, i0 + 1);
    const float frac = static_cast<float>(pos - static_cast<double>(i0));
    out[i] = input[i0] * (1.0f - frac) + input[i1] * frac;
  }
  return out;
}

AudioBuffer ResampleAudio(const AudioBuffer& input, int dst_sr) {
  AudioBuffer out;
  out.sample_rate = dst_sr;
  out.channels = input.channels;
  if (input.empty() || dst_sr <= 0 || input.sample_rate <= 0) return out;
  if (input.sample_rate == dst_sr) return input;

  const std::size_t in_frames = input.num_frames();
  const double step =
      static_cast<double>(input.sample_rate) / static_cast<double>(dst_sr);
  const std::size_t out_frames = std::max<std::size_t>(
      1, static_cast<std::size_t>(
             std::llround(static_cast<double>(in_frames) / step)));
  out.samples.assign(out_frames * static_cast<std::size_t>(input.channels),
                     0.0f);

  if (dst_sr > input.sample_rate) {
    for (int ch = 0; ch < input.channels; ++ch) {
      const auto ch_in = input.Channel(ch);
      const auto ch_out =
          ResampleLinear(ch_in.samples, input.sample_rate, dst_sr);
      const std::size_t copy_n = std::min(out_frames, ch_out.size());
      for (std::size_t i = 0; i < copy_n; ++i) {
        out.at(i, ch) = ch_out[i];
      }
    }
    return out;
  }

  // Cutoff slightly below target Nyquist to suppress transition-band aliasing.
  const double cutoff = 0.90 * static_cast<double>(dst_sr) /
                        static_cast<double>(input.sample_rate);
  const double kernel_radius = static_cast<double>(kSincHalfTaps) / cutoff;
  const int max_taps = static_cast<int>(std::ceil(kernel_radius));

  for (std::size_t i = 0; i < out_frames; ++i) {
    const double center = static_cast<double>(i) * step;
    const int c_int = static_cast<int>(std::floor(center));
    for (int ch = 0; ch < input.channels; ++ch) {
      double sum = 0.0;
      double wsum = 0.0;
      for (int k = -max_taps; k <= max_taps; ++k) {
        const int idx = c_int + k;
        if (idx < 0 || static_cast<std::size_t>(idx) >= in_frames) continue;
        const double x = static_cast<double>(idx) - center;
        const double norm = x / kernel_radius;
        if (std::abs(norm) >= 1.0) continue;
        const double hann =
            0.5 * (1.0 + std::cos(std::numbers::pi_v<double> * norm));
        const double w = cutoff * Sinc(cutoff * x) * hann;
        sum += static_cast<double>(input.at(static_cast<std::size_t>(idx), ch)) *
               w;
        wsum += w;
      }
      if (wsum > 1e-12) {
        out.at(i, ch) = static_cast<float>(sum / wsum);
      }
    }
  }
  return out;
}

float ComputeMedian(std::vector<float>& scratch) {
  if (scratch.empty()) return 0.0f;
  const std::size_t mid = scratch.size() / 2;
  std::nth_element(scratch.begin(),
                   scratch.begin() + static_cast<std::ptrdiff_t>(mid),
                   scratch.end());
  const float high = scratch[mid];
  if ((scratch.size() & 1u) != 0) return high;
  const float low = *std::max_element(
      scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5f * (low + high);
}

}  // namespace overtone::core
