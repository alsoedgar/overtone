#include "overtone/spectral/cqt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace overtone::spectral {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
// Keeps repeated octave bins safely inside the flat passband of the 2x
// anti-aliasing decimator (cutoff at 0.225 cycles/sample).
constexpr double kDecimSafeMaxNormFreq = 0.40;
constexpr double kNyquistGuardNormFreq = 0.49;
constexpr int kDecimHalfTaps = 64;
constexpr double kDecimCutoffCycles = 0.225;

double Sinc(double x) {
  if (std::abs(x) < 1e-12) return 1.0;
  const double px = std::numbers::pi_v<double> * x;
  return std::sin(px) / px;
}

// Precomputes a zero-phase Blackman-Harris windowed-sinc low-pass FIR kernel
// (half_taps + 1 coefficients from lag 0..kDecimHalfTaps) with unit DC gain.
std::vector<float> MakeDecimatorHalfKernel() {
  constexpr int kFullLen = 2 * kDecimHalfTaps + 1;
  const std::vector<float> win = overtone::core::MakeWindow(
      kFullLen, overtone::core::WindowType::kBlackmanHarris, false);
  std::vector<double> half(static_cast<std::size_t>(kDecimHalfTaps + 1), 0.0);

  double sum = 0.0;
  for (int k = 0; k <= kDecimHalfTaps; ++k) {
    const double h =
        2.0 * kDecimCutoffCycles * Sinc(2.0 * kDecimCutoffCycles * k) *
        static_cast<double>(win[static_cast<std::size_t>(kDecimHalfTaps + k)]);
    half[static_cast<std::size_t>(k)] = h;
    sum += (k == 0) ? h : 2.0 * h;
  }

  std::vector<float> out(half.size(), 0.0f);
  if (sum > 0.0) {
    for (std::size_t k = 0; k < half.size(); ++k) {
      out[k] = static_cast<float>(half[k] / sum);
    }
  }
  return out;
}

float DecimateEdgeSample(const float* in_ptr, std::ptrdiff_t in_n,
                         std::ptrdiff_t center, const float* kernel) {
  float acc = kernel[0] * in_ptr[center];
  for (int k = 1; k <= kDecimHalfTaps; ++k) {
    const std::ptrdiff_t left = center - k;
    const std::ptrdiff_t right = center + k;
    float pair_sum = 0.0f;
    if (left >= 0) {
      pair_sum += in_ptr[left];
    }
    if (right < in_n) {
      pair_sum += in_ptr[right];
    }
    acc += kernel[k] * pair_sum;
  }
  return acc;
}

// Zero-phase 2x anti-aliased decimation where output sample i aligns with
// input sample 2 * i.
std::vector<float> DecimateByTwo(const std::vector<float>& input) {
  if (input.empty()) return {};
  static const std::vector<float> kHalfKernel = MakeDecimatorHalfKernel();

  const std::size_t in_len = input.size();
  const std::size_t out_len = (in_len + 1) / 2;
  std::vector<float> out(out_len, 0.0f);

  const float* in_ptr = input.data();
  const float* kernel = kHalfKernel.data();
  const std::ptrdiff_t in_n = static_cast<std::ptrdiff_t>(in_len);

  const std::size_t i_left_end =
      std::min(out_len, static_cast<std::size_t>((kDecimHalfTaps + 1) / 2));
  std::size_t i_right_start = i_left_end;
  if (in_len > static_cast<std::size_t>(kDecimHalfTaps)) {
    const std::size_t interior_end =
        (in_len - 1 - static_cast<std::size_t>(kDecimHalfTaps)) / 2 + 1;
    i_right_start = std::max(i_left_end, std::min(out_len, interior_end));
  }

  for (std::size_t i = 0; i < i_left_end; ++i) {
    out[i] = DecimateEdgeSample(in_ptr, in_n,
                                static_cast<std::ptrdiff_t>(2 * i), kernel);
  }
  for (std::size_t i = i_left_end; i < i_right_start; ++i) {
    const std::size_t center = 2 * i;
    float acc = kernel[0] * in_ptr[center];
    for (int k = 1; k <= kDecimHalfTaps; ++k) {
      const std::size_t offset = static_cast<std::size_t>(k);
      acc += kernel[k] * (in_ptr[center - offset] + in_ptr[center + offset]);
    }
    out[i] = acc;
  }
  for (std::size_t i = i_right_start; i < out_len; ++i) {
    out[i] = DecimateEdgeSample(in_ptr, in_n,
                                static_cast<std::ptrdiff_t>(2 * i), kernel);
  }
  return out;
}

void ValidateConfig(const CqtConfig& config, double frequency_scale) {
  if (config.sample_rate <= 0) {
    throw std::invalid_argument("CqtConfig sample_rate must be positive");
  }
  if (config.hop_size <= 0) {
    throw std::invalid_argument("CqtConfig hop_size must be positive");
  }
  if (config.num_semitones <= 0) {
    throw std::invalid_argument("CqtConfig num_semitones must be positive");
  }
  if (config.bins_per_semitone <= 0) {
    throw std::invalid_argument("CqtConfig bins_per_semitone must be positive");
  }
  if (!std::isfinite(frequency_scale) || frequency_scale <= 0.0) {
    throw std::invalid_argument("CQT frequency_scale must be finite and > 0");
  }
}

void AccumulateSparse(const std::vector<std::complex<float>>& spectrum,
                      const std::vector<SparseKernelEntry>& kernel,
                      float* out_mag) {
  std::complex<float> acc(0.0f, 0.0f);
  for (const SparseKernelEntry& entry : kernel) {
    acc += spectrum[static_cast<std::size_t>(entry.bin)] * entry.weight;
  }
  *out_mag = std::abs(acc);
}

}  // namespace

CqtKernelBank::CqtKernelBank(const CqtConfig& config, double frequency_scale)
    : config_(config), frequency_scale_(frequency_scale) {
  ValidateConfig(config_, frequency_scale_);
  if (config_.sparsity_threshold < 0.0f) {
    config_.sparsity_threshold = 0.0f;
  }
  num_bins_ = config_.num_semitones * config_.bins_per_semitone;
  bins_per_octave_ = 12 * config_.bins_per_semitone;
  q_factor_ =
      1.0 / (std::pow(2.0, 1.0 / static_cast<double>(bins_per_octave_)) - 1.0);
  BuildKernels();
}

double CqtKernelBank::BinToMidi(int bin) const {
  return static_cast<double>(config_.min_midi) +
         static_cast<double>(bin) /
             static_cast<double>(config_.bins_per_semitone);
}

double CqtKernelBank::BinToHz(int bin) const {
  return overtone::core::MidiToHz(BinToMidi(bin));
}

const std::vector<SparseKernelEntry>& CqtKernelBank::OctaveKernel(
    int octave_bin) const {
  if (octave_bin < 0 || octave_bin >= bins_per_octave_) {
    throw std::out_of_range("CqtKernelBank::OctaveKernel index out of range");
  }
  return octave_kernels_[static_cast<std::size_t>(octave_bin)];
}

const std::vector<SparseKernelEntry>& CqtKernelBank::HighKernel(int bin) const {
  const int high_offset = bin - (anchor_bin_ + 1);
  if (high_offset < 0 ||
      static_cast<std::size_t>(high_offset) >= high_kernels_.size()) {
    throw std::out_of_range("CqtKernelBank::HighKernel index out of range");
  }
  return high_kernels_[static_cast<std::size_t>(high_offset)];
}

std::vector<SparseKernelEntry> CqtKernelBank::BuildSingleKernel(
    double freq_hz) const {
  const double sr = static_cast<double>(config_.sample_rate);
  if (freq_hz <= 0.0 || freq_hz >= kNyquistGuardNormFreq * sr) {
    return {};
  }

  const int win_len =
      std::max(1, static_cast<int>(std::ceil(q_factor_ * sr / freq_hz)));
  const int offset = (fft_size_ - win_len) / 2;
  const std::vector<float> win =
      overtone::core::MakeWindow(win_len, config_.window_type, true);

  double win_sum = 0.0;
  for (float w : win) {
    win_sum += static_cast<double>(w);
  }
  if (win_sum <= 1e-12) return {};

  // Scale by 2 / sum(w) so a unit-amplitude real sinusoid produces magnitude 1.
  const double norm = 2.0 / win_sum;
  std::vector<std::complex<float>> buf(static_cast<std::size_t>(fft_size_),
                                       {0.0f, 0.0f});
  const double half_span = 0.5 * static_cast<double>(win_len - 1);
  for (int n = 0; n < win_len; ++n) {
    const double t = static_cast<double>(n) - half_span;
    const double phase = kTwoPi * freq_hz * t / sr;
    const double mag =
        norm * static_cast<double>(win[static_cast<std::size_t>(n)]);
    buf[static_cast<std::size_t>(offset + n)] = {
        static_cast<float>(mag * std::cos(phase)),
        static_cast<float>(mag * std::sin(phase))};
  }

  overtone::core::FftInPlace(buf, false);

  const float inv_n = 1.0f / static_cast<float>(fft_size_);
  float max_mag = 0.0f;
  for (auto& c : buf) {
    c = std::conj(c) * inv_n;
    max_mag = std::max(max_mag, std::abs(c));
  }

  const float thresh = config_.sparsity_threshold * max_mag;
  std::vector<SparseKernelEntry> sparse;
  for (int m = 0; m < fft_size_; ++m) {
    const std::complex<float> w = buf[static_cast<std::size_t>(m)];
    if (std::abs(w) >= thresh && std::abs(w) > 0.0f) {
      sparse.push_back(SparseKernelEntry{m, w});
    }
  }
  return sparse;
}

void CqtKernelBank::BuildKernels() {
  const double sr = static_cast<double>(config_.sample_rate);
  const double safe_max_hz = kDecimSafeMaxNormFreq * sr;
  const double nyquist_guard_hz = kNyquistGuardNormFreq * sr;

  // Locate the highest bin safely inside the decimator passband. Any bins
  // above anchor_bin_ (up to Nyquist) are computed directly at octave 0.
  anchor_bin_ = -1;
  for (int b = num_bins_ - 1; b >= 0; --b) {
    if (frequency_scale_ * BinToHz(b) <= safe_max_hz) {
      anchor_bin_ = b;
      break;
    }
  }

  int max_win_len = 1;
  if (anchor_bin_ >= 0) {
    num_octaves_ = (anchor_bin_ + bins_per_octave_) / bins_per_octave_;
    const int lowest_ref_bin = std::max(0, anchor_bin_ - bins_per_octave_ + 1);
    const double lowest_template_hz =
        frequency_scale_ * BinToHz(lowest_ref_bin);
    if (lowest_template_hz > 0.0 && lowest_template_hz < nyquist_guard_hz) {
      max_win_len = std::max(
          max_win_len,
          static_cast<int>(std::ceil(q_factor_ * sr / lowest_template_hz)));
    }
  }

  const int num_high = num_bins_ - (anchor_bin_ + 1);
  for (int i = 0; i < num_high; ++i) {
    const int bin = anchor_bin_ + 1 + i;
    const double f = frequency_scale_ * BinToHz(bin);
    if (f > 0.0 && f < nyquist_guard_hz) {
      max_win_len = std::max(
          max_win_len, static_cast<int>(std::ceil(q_factor_ * sr / f)));
    }
  }

  fft_size_ = static_cast<int>(
      overtone::core::NextPowerOfTwo(static_cast<std::size_t>(max_win_len)));

  octave_kernels_.assign(static_cast<std::size_t>(bins_per_octave_), {});
  if (anchor_bin_ >= 0) {
    for (int k = 0; k < bins_per_octave_; ++k) {
      const int ref_bin = anchor_bin_ - bins_per_octave_ + 1 + k;
      if (ref_bin < 0) continue;
      octave_kernels_[static_cast<std::size_t>(k)] =
          BuildSingleKernel(frequency_scale_ * BinToHz(ref_bin));
    }
  }

  high_kernels_.assign(static_cast<std::size_t>(std::max(0, num_high)), {});
  for (int i = 0; i < num_high; ++i) {
    const int bin = anchor_bin_ + 1 + i;
    high_kernels_[static_cast<std::size_t>(i)] =
        BuildSingleKernel(frequency_scale_ * BinToHz(bin));
  }
}

CqtSpectrogram CqtKernelBank::Compute(
    const overtone::core::AudioBuffer& audio) const {
  CqtSpectrogram out;
  out.sample_rate = config_.sample_rate;
  out.hop_size = config_.hop_size;
  out.min_midi = config_.min_midi;
  out.bins_per_semitone = config_.bins_per_semitone;
  out.num_bins = num_bins_;
  out.frequencies_hz.resize(static_cast<std::size_t>(num_bins_));
  for (int b = 0; b < num_bins_; ++b) {
    out.frequencies_hz[static_cast<std::size_t>(b)] =
        static_cast<float>(BinToHz(b));
  }

  if (audio.empty()) return out;

  overtone::core::AudioBuffer owned_mono;
  const overtone::core::AudioBuffer* mono_ptr = &audio;
  if (audio.channels != 1) {
    owned_mono = audio.ToMono();
    mono_ptr = &owned_mono;
  }
  if (mono_ptr->sample_rate > 0 &&
      mono_ptr->sample_rate != config_.sample_rate) {
    owned_mono = overtone::core::ResampleAudio(*mono_ptr, config_.sample_rate);
    mono_ptr = &owned_mono;
  }
  if (mono_ptr->empty()) return out;

  const std::size_t total_samples = mono_ptr->samples.size();
  const int num_frames =
      1 + static_cast<int>((total_samples - 1) /
                           static_cast<std::size_t>(config_.hop_size));
  out.num_frames = num_frames;
  out.magnitudes.assign(static_cast<std::size_t>(num_frames) *
                            static_cast<std::size_t>(num_bins_),
                        0.0f);

  std::vector<float> decimated;
  const std::vector<float>* oct_signal = &mono_ptr->samples;
  const std::size_t fft_n = static_cast<std::size_t>(fft_size_);
  const std::size_t half_n = fft_n / 2;
  const overtone::core::FftPlan plan(fft_n);
  std::vector<float> real_buf(fft_n, 0.0f);
  std::vector<std::complex<float>> fft_buf(fft_n);
  const std::ptrdiff_t half_fft = static_cast<std::ptrdiff_t>(half_n);

  const int total_passes =
      std::max(num_octaves_, high_kernels_.empty() ? 0 : 1);
  for (int oct = 0; oct < total_passes; ++oct) {
    if (oct > 0) {
      decimated = DecimateByTwo(*oct_signal);
      oct_signal = &decimated;
    }
    if (oct_signal->empty()) break;

    const bool has_high = (oct == 0) && !high_kernels_.empty();
    const bool has_template = (oct < num_octaves_) && (anchor_bin_ >= 0);
    const int oct_high_bin = anchor_bin_ - oct * bins_per_octave_;
    const int oct_low_bin =
        std::max(0, oct_high_bin - bins_per_octave_ + 1);
    const double decim_factor = std::ldexp(1.0, oct);
    const std::ptrdiff_t sig_len =
        static_cast<std::ptrdiff_t>(oct_signal->size());

    std::ptrdiff_t prev_center = -1;
    bool have_prev_center = false;
    for (int f = 0; f < num_frames; ++f) {
      const std::ptrdiff_t center = static_cast<std::ptrdiff_t>(std::llround(
          static_cast<double>(f) * static_cast<double>(config_.hop_size) /
          decim_factor));
      if (!have_prev_center || center != prev_center) {
        const std::ptrdiff_t start = center - half_fft;
        const std::ptrdiff_t copy_start = std::max<std::ptrdiff_t>(0, start);
        const std::ptrdiff_t copy_end = std::min<std::ptrdiff_t>(
            sig_len, start + static_cast<std::ptrdiff_t>(fft_n));
        if (copy_start < copy_end) {
          const std::size_t head_pad =
              static_cast<std::size_t>(copy_start - start);
          const std::size_t copy_len =
              static_cast<std::size_t>(copy_end - copy_start);
          if (head_pad > 0) {
            std::fill_n(real_buf.data(), head_pad, 0.0f);
          }
          std::copy_n(oct_signal->data() + static_cast<std::size_t>(copy_start),
                      copy_len, real_buf.data() + head_pad);
          const std::size_t tail_start = head_pad + copy_len;
          if (tail_start < fft_n) {
            std::fill_n(real_buf.data() + tail_start, fft_n - tail_start, 0.0f);
          }
        } else {
          std::fill_n(real_buf.data(), fft_n, 0.0f);
        }
        plan.ExecuteReal(real_buf.data(), fft_buf.data());
        for (std::size_t k = 1; k < half_n; ++k) {
          fft_buf[fft_n - k] = std::conj(fft_buf[k]);
        }
        prev_center = center;
        have_prev_center = true;
      }

      const std::size_t row =
          static_cast<std::size_t>(f) * static_cast<std::size_t>(num_bins_);

      if (has_template) {
        const int base_bin = oct_high_bin - bins_per_octave_ + 1;
        for (int b = oct_low_bin; b <= oct_high_bin; ++b) {
          const int local_k = b - base_bin;
          AccumulateSparse(fft_buf,
                           octave_kernels_[static_cast<std::size_t>(local_k)],
                           &out.magnitudes[row + static_cast<std::size_t>(b)]);
        }
      }

      if (has_high) {
        for (std::size_t i = 0; i < high_kernels_.size(); ++i) {
          const int b = anchor_bin_ + 1 + static_cast<int>(i);
          AccumulateSparse(fft_buf, high_kernels_[i],
                           &out.magnitudes[row + static_cast<std::size_t>(b)]);
        }
      }
    }
  }

  return out;
}

CqtSpectrogram ComputeCqt(const overtone::core::AudioBuffer& audio,
                          const CqtConfig& config) {
  CqtKernelBank bank(config, 1.0);
  return bank.Compute(audio);
}

std::vector<CqtSpectrogram> ComputeHarmonicCqt(
    const overtone::core::AudioBuffer& audio,
    const std::vector<float>& harmonics, const CqtConfig& config) {
  std::vector<CqtSpectrogram> results;
  results.reserve(harmonics.size());
  for (float h : harmonics) {
    CqtKernelBank bank(config, static_cast<double>(h));
    results.push_back(bank.Compute(audio));
  }
  return results;
}

}  // namespace overtone::spectral
