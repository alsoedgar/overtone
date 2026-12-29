#include "overtone/separation/hpss_separator.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"

namespace overtone::separation {
namespace {

constexpr double kWienerEpsilon = 1e-30;
constexpr float kFloatWienerSafeThreshold = 1e-24f;
constexpr double kFlatnessFloor = 1e-12;
constexpr float kSilencePeakThreshold = 1e-12f;
constexpr float kMidSidePowerEpsilon = 1e-24f;
// Least-squares fit on stereo vocal/accompaniment pairs. See
// ml/benchmarks/stereo_mask.py for training and held-out validation.
constexpr float kNarrowMaskWeight = 0.228206f;
constexpr float kVocalLowMinFadeHz = 100.0f;
constexpr float kVocalHighMaxFadeHz = 400.0f;
constexpr float kVocalSibilanceHighHz = 8000.0f;
constexpr float kVocalSibilanceFadeHz = 1600.0f;
constexpr int kTransposeBlock = 16;
constexpr std::size_t kParallelMinCells = 32768u;

std::size_t ChooseWorkerCount(std::size_t total_cells, int items) {
  if (total_cells < kParallelMinCells || items < 2) return 1u;
  const unsigned hw = std::thread::hardware_concurrency();
  const std::size_t cap = hw ? static_cast<std::size_t>(hw) : 1u;
  return std::max<std::size_t>(
      1u, std::min<std::size_t>({cap, std::size_t{8},
                                  static_cast<std::size_t>(items)}));
}

template <typename Fn>
void ParallelForRange(int count, std::size_t num_threads, Fn&& fn) {
  if (num_threads <= 1u || count < 2) {
    fn(0, count);
    return;
  }
  const int chunk =
      static_cast<int>((static_cast<std::size_t>(count) + num_threads - 1u) /
                       num_threads);
  std::vector<std::thread> workers;
  workers.reserve(num_threads - 1u);
  for (std::size_t t = 1u; t < num_threads; ++t) {
    const int begin = static_cast<int>(t) * chunk;
    if (begin >= count) break;
    const int end = std::min(count, begin + chunk);
    workers.emplace_back([&fn, begin, end]() { fn(begin, end); });
  }
  fn(0, std::min(count, chunk));
  for (auto& w : workers) w.join();
}

using overtone::core::AudioBuffer;
using overtone::core::IsPowerOfTwo;
using overtone::core::Istft;
using overtone::core::Spectrogram;
using overtone::core::StemSet;
using overtone::core::Stft;
using overtone::core::WindowType;

struct HpssAnalysis {
  std::vector<Spectrogram> specs;
  // Row-major [frame * num_bins + bin]; mask_p is always (1.0f - mask_h).
  std::vector<float> mask_h;
  std::vector<float> joint_mag;
  double harmonic_energy = 0.0;
  double percussive_energy = 0.0;
  float spectral_flatness = 0.0f;
  int num_frames = 0;
  int num_bins = 0;
};

int NormalizeOddKernel(int kernel) {
  return (kernel % 2 == 0) ? (kernel + 1) : kernel;
}

void ValidateCrossoverHz(float hz, const char* name) {
  if (!std::isfinite(hz) || hz < 0.0f) {
    throw std::invalid_argument(std::string(name) +
                                " must be finite and non-negative");
  }
}

void ValidateConfig(const HpssConfig& cfg) {
  if (cfg.fft_size <= 0 ||
      !IsPowerOfTwo(static_cast<std::size_t>(cfg.fft_size))) {
    throw std::invalid_argument(
        "HpssConfig::fft_size must be a positive power of two");
  }
  if (cfg.hop_size <= 0) {
    throw std::invalid_argument("HpssConfig::hop_size must be positive");
  }
  if (cfg.harmonic_kernel < 1 || cfg.percussive_kernel < 1) {
    throw std::invalid_argument(
        "HpssConfig median filter kernels must be >= 1");
  }
  if (!std::isfinite(cfg.wiener_power) || cfg.wiener_power <= 0.0f) {
    throw std::invalid_argument(
        "HpssConfig::wiener_power must be finite and positive");
  }
  if (!std::isfinite(cfg.mono_vocal_weight) || cfg.mono_vocal_weight < 0.0f ||
      cfg.mono_vocal_weight > 1.0f) {
    throw std::invalid_argument(
        "HpssConfig::mono_vocal_weight must be finite and in [0, 1]");
  }
  ValidateCrossoverHz(cfg.bass_low_hz, "HpssConfig::bass_low_hz");
  ValidateCrossoverHz(cfg.bass_high_hz, "HpssConfig::bass_high_hz");
  ValidateCrossoverHz(cfg.vocal_low_hz, "HpssConfig::vocal_low_hz");
  ValidateCrossoverHz(cfg.vocal_high_hz, "HpssConfig::vocal_high_hz");
  if (cfg.bass_high_hz < cfg.bass_low_hz) {
    throw std::invalid_argument(
        "HpssConfig::bass_high_hz must be >= bass_low_hz");
  }
  if (cfg.vocal_high_hz < cfg.vocal_low_hz) {
    throw std::invalid_argument(
        "HpssConfig::vocal_high_hz must be >= vocal_low_hz");
  }
}

void TransposeBlocked(const std::vector<float>& src, int rows, int cols,
                      std::vector<float>& dst) {
  const std::size_t rows_sz = static_cast<std::size_t>(rows);
  const std::size_t cols_sz = static_cast<std::size_t>(cols);
  dst.resize(rows_sz * cols_sz);
  for (int r0 = 0; r0 < rows; r0 += kTransposeBlock) {
    const int r1 = std::min(r0 + kTransposeBlock, rows);
    for (int c0 = 0; c0 < cols; c0 += kTransposeBlock) {
      const int c1 = std::min(c0 + kTransposeBlock, cols);
      for (int r = r0; r < r1; ++r) {
        const std::size_t src_row = static_cast<std::size_t>(r) * cols_sz;
        for (int c = c0; c < c1; ++c) {
          dst[static_cast<std::size_t>(c) * rows_sz +
              static_cast<std::size_t>(r)] =
              src[src_row + static_cast<std::size_t>(c)];
        }
      }
    }
  }
}

// Maintains the exact sorted truncated window
// [max(0, i-half), min(n-1, i+half)] across a contiguous 1D slice using binary
// search and memmove.
template <typename EmitFn>
void RunSlidingMedian1D(const float* src, int n, int kernel,
                        std::vector<float>& window, EmitFn&& emit) {
  if (n <= 0) return;
  const int half = kernel / 2;
  if (half == 0) {
    for (int i = 0; i < n; ++i) emit(i, src[i]);
    return;
  }

  const int init_len = std::min(n, half + 1);
  window.resize(static_cast<std::size_t>(init_len));
  for (int i = 0; i < init_len; ++i) {
    window[static_cast<std::size_t>(i)] =
        std::isfinite(src[i]) ? src[i] : 0.0f;
  }
  std::sort(window.begin(), window.end());

  auto safe_val = [](float v) { return std::isfinite(v) ? v : 0.0f; };

  auto current_median = [&window]() -> float {
    const std::size_t len = window.size();
    const std::size_t mid = len / 2;
    if ((len & 1u) != 0) return window[mid];
    return 0.5f * (window[mid - 1] + window[mid]);
  };

  emit(0, current_median());

  for (int i = 1; i < n; ++i) {
    const bool remove_old = (i > half);
    const bool add_new = (i + half < n);

    if (remove_old && add_new) {
      const float old_val = safe_val(src[i - half - 1]);
      const float new_val = safe_val(src[i + half]);
      if (old_val != new_val) {
        float* const data = window.data();
        const std::size_t len = window.size();
        const std::size_t rm_idx = std::min(
            len - 1,
            static_cast<std::size_t>(
                std::lower_bound(data, data + len, old_val) - data));
        if (new_val > old_val) {
          const std::size_t ins_idx = static_cast<std::size_t>(
              std::lower_bound(data + rm_idx + 1, data + len, new_val) - data);
          const std::size_t pos = ins_idx > rm_idx ? (ins_idx - 1) : rm_idx;
          if (pos > rm_idx) {
            std::memmove(data + rm_idx, data + rm_idx + 1,
                         (pos - rm_idx) * sizeof(float));
          }
          data[pos] = new_val;
        } else {
          const std::size_t ins_idx = static_cast<std::size_t>(
              std::lower_bound(data, data + rm_idx, new_val) - data);
          if (rm_idx > ins_idx) {
            std::memmove(data + ins_idx + 1, data + ins_idx,
                         (rm_idx - ins_idx) * sizeof(float));
          }
          data[ins_idx] = new_val;
        }
      }
    } else if (add_new) {
      const float new_val = safe_val(src[i + half]);
      const std::size_t len = window.size();
      const std::size_t ins_idx = static_cast<std::size_t>(
          std::lower_bound(window.data(), window.data() + len, new_val) -
          window.data());
      window.push_back(0.0f);
      float* const data = window.data();
      if (ins_idx < len) {
        std::memmove(data + ins_idx + 1, data + ins_idx,
                     (len - ins_idx) * sizeof(float));
      }
      data[ins_idx] = new_val;
    } else if (remove_old) {
      const float old_val = safe_val(src[i - half - 1]);
      const std::size_t len = window.size();
      float* const data = window.data();
      const std::size_t rm_idx = std::min(
          len - 1,
          static_cast<std::size_t>(
              std::lower_bound(data, data + len, old_val) - data));
      if (rm_idx + 1 < len) {
        std::memmove(data + rm_idx, data + rm_idx + 1,
                     (len - rm_idx - 1) * sizeof(float));
      }
      window.pop_back();
    }

    emit(i, current_median());
  }
}

float ComputeWienerMaskH(float h_med, float p_med, bool use_square_power,
                         double wiener_exp) {
  if (use_square_power) {
    const float hp = h_med * h_med;
    const float pp = p_med * p_med;
    const float sum = hp + pp;
    if (sum > kFloatWienerSafeThreshold && std::isfinite(sum)) {
      return hp / sum;
    }
    const double hd = static_cast<double>(h_med);
    const double pd = static_cast<double>(p_med);
    const double hpd = hd * hd;
    const double ppd = pd * pd;
    const double sumd = hpd + ppd;
    return (sumd > kWienerEpsilon) ? static_cast<float>(hpd / sumd) : 0.5f;
  }
  const double hd = static_cast<double>(h_med);
  const double pd = static_cast<double>(p_med);
  const double hpd = std::pow(hd, wiener_exp);
  const double ppd = std::pow(pd, wiener_exp);
  const double sumd = hpd + ppd;
  return (sumd > kWienerEpsilon) ? static_cast<float>(hpd / sumd) : 0.5f;
}

AudioBuffer MakeZeroBuffer(int sample_rate, int channels, std::size_t frames) {
  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = channels;
  if (channels > 0 && frames > 0) {
    out.samples.assign(frames * static_cast<std::size_t>(channels), 0.0f);
  }
  return out;
}

AudioBuffer InterleaveChannels(const std::vector<AudioBuffer>& channels,
                               int sample_rate, std::size_t num_frames,
                               std::size_t offset) {
  const int num_ch = static_cast<int>(channels.size());
  AudioBuffer out = MakeZeroBuffer(sample_rate, num_ch, num_frames);
  for (int ch = 0; ch < num_ch; ++ch) {
    const auto& src = channels[static_cast<std::size_t>(ch)].samples;
    if (offset >= src.size()) continue;
    const std::size_t copy_n = std::min(num_frames, src.size() - offset);
    for (std::size_t i = 0; i < copy_n; ++i) {
      out.at(i, ch) = src[offset + i];
    }
  }
  return out;
}

Spectrogram MakeEmptyLike(const Spectrogram& ref) {
  Spectrogram out;
  out.sample_rate = ref.sample_rate;
  out.fft_size = ref.fft_size;
  out.hop_size = ref.hop_size;
  out.num_frames = ref.num_frames;
  out.num_bins = ref.num_bins;
  out.data.assign(ref.data.size(), {0.0f, 0.0f});
  return out;
}

// Computes joint stereo/multichannel magnitude sqrt(mean(|X_c|^2)) so
// out-of-phase content retains full energy in the HPSS median estimates.
std::vector<float> ComputeJointMagnitude(
    const std::vector<Spectrogram>& specs) {
  const std::size_t count = specs[0].data.size();
  std::vector<float> mag(count, 0.0f);
  const std::size_t num_ch = specs.size();
  if (num_ch == 1) {
    for (std::size_t i = 0; i < count; ++i) {
      mag[i] = std::abs(specs[0].data[i]);
    }
    return mag;
  }

  const float inv_ch = 1.0f / static_cast<float>(num_ch);
  for (std::size_t i = 0; i < count; ++i) {
    float pow_sum = 0.0f;
    for (std::size_t ch = 0; ch < num_ch; ++ch) {
      pow_sum += std::norm(specs[ch].data[i]);
    }
    mag[i] = std::sqrt(pow_sum * inv_ch);
  }
  return mag;
}

HpssAnalysis AnalyzeHpss(const AudioBuffer& mix, const HpssConfig& cfg,
                         bool keep_joint_mag, bool compute_stats) {
  HpssAnalysis result;
  const int num_ch = mix.channels;
  result.specs.reserve(static_cast<std::size_t>(num_ch));
  for (int ch = 0; ch < num_ch; ++ch) {
    // The periodic Hann window is zero at sample zero. Center the first
    // analysis window on the first real sample and crop after synthesis.
    const std::size_t offset = static_cast<std::size_t>(cfg.fft_size / 2);
    const std::size_t frames = mix.num_frames();
    // Shorter inputs otherwise use just one frame, leaving their last
    // samples near a window zero when they fill half the FFT.
    const std::size_t padded =
        std::max(offset + frames, static_cast<std::size_t>(cfg.fft_size) + 1);
    AudioBuffer ch_buf = MakeZeroBuffer(mix.sample_rate, 1, padded);
    for (std::size_t i = 0; i < frames; ++i) {
      ch_buf.samples[offset + i] = mix.at(i, ch);
    }
    result.specs.push_back(
        Stft(ch_buf, cfg.fft_size, cfg.hop_size, WindowType::kHann));
  }

  result.num_frames = result.specs[0].num_frames;
  result.num_bins = result.specs[0].num_bins;
  const std::size_t total = static_cast<std::size_t>(result.num_frames) *
                            static_cast<std::size_t>(result.num_bins);
  result.mask_h.assign(total, 0.5f);
  if (total == 0) return result;

  std::vector<float> mag = ComputeJointMagnitude(result.specs);
  const int h_kernel = NormalizeOddKernel(cfg.harmonic_kernel);
  const int v_kernel = NormalizeOddKernel(cfg.percussive_kernel);
  const bool use_square_power = (cfg.wiener_power == 2.0f);
  const double wiener_exp = static_cast<double>(cfg.wiener_power);
  const int num_frames = result.num_frames;
  const int num_bins = result.num_bins;
  const std::size_t frames_sz = static_cast<std::size_t>(num_frames);
  const std::size_t bins_sz = static_cast<std::size_t>(num_bins);

  const std::size_t window_cap =
      static_cast<std::size_t>(std::max(h_kernel, v_kernel));

  // Truncate filter windows at boundaries instead of zero-padding so edges
  // and DC/low-bass bins are not pulled toward zero.
  // Pass 1 (percussive / frequency axis): write p_med into mask_h temporarily.
  const std::size_t pass1_threads = ChooseWorkerCount(total, num_frames);
  ParallelForRange(num_frames, pass1_threads, [&](int f0, int f1) {
    std::vector<float> window;
    window.reserve(window_cap);
    for (int f = f0; f < f1; ++f) {
      const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
      const float* src_row = mag.data() + row;
      float* dst_row = result.mask_h.data() + row;
      RunSlidingMedian1D(src_row, num_bins, v_kernel, window,
                         [dst_row](int b, float med) { dst_row[b] = med; });
    }
  });

  // Pass 2 (harmonic / time axis): transpose mag in 16x16 blocks for contiguous
  // reads along time, then overwrite p_med in place with the Wiener soft mask.
  std::vector<float> mag_t;
  TransposeBlocked(mag, num_frames, num_bins, mag_t);
  const std::size_t pass2_threads = ChooseWorkerCount(total, num_bins);
  ParallelForRange(num_bins, pass2_threads, [&](int b0, int b1) {
    std::vector<float> window;
    window.reserve(window_cap);
    for (int b = b0; b < b1; ++b) {
      const float* src_col =
          mag_t.data() + static_cast<std::size_t>(b) * frames_sz;
      const std::size_t bin_offset = static_cast<std::size_t>(b);
      RunSlidingMedian1D(
          src_col, num_frames, h_kernel, window, [&](int f, float h_med) {
            const std::size_t idx =
                static_cast<std::size_t>(f) * bins_sz + bin_offset;
            const float p_med = result.mask_h[idx];
            result.mask_h[idx] =
                ComputeWienerMaskH(h_med, p_med, use_square_power, wiener_exp);
          });
    }
  });

  if (compute_stats) {
    double harm_e = 0.0;
    double perc_e = 0.0;
    double flatness_sum = 0.0;
    int active_frames = 0;
    for (int f = 0; f < num_frames; ++f) {
      const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
      double log_sum = 0.0;
      double lin_sum = 0.0;
      float frame_max = 0.0f;
      for (int b = 0; b < num_bins; ++b) {
        const std::size_t idx = row + static_cast<std::size_t>(b);
        const float m_raw = mag[idx];
        if (m_raw > frame_max) frame_max = m_raw;
        const double m = std::max(kFlatnessFloor, static_cast<double>(m_raw));
        log_sum += std::log(m);
        lin_sum += m;

        const double p =
            static_cast<double>(m_raw) * static_cast<double>(m_raw);
        const double mh_d = static_cast<double>(result.mask_h[idx]);
        const double mp_d = 1.0 - mh_d;
        harm_e += p * mh_d * mh_d;
        perc_e += p * mp_d * mp_d;
      }
      if (frame_max > 0.0f && num_bins > 0) {
        const double inv_bins = 1.0 / static_cast<double>(num_bins);
        const double geom_mean = std::exp(log_sum * inv_bins);
        const double arith_mean = lin_sum * inv_bins;
        flatness_sum += std::clamp(geom_mean / arith_mean, 0.0, 1.0);
        ++active_frames;
      }
    }
    result.harmonic_energy = harm_e;
    result.percussive_energy = perc_e;
    if (active_frames > 0) {
      result.spectral_flatness = static_cast<float>(
          flatness_sum / static_cast<double>(active_frames));
    }
  }

  if (keep_joint_mag) {
    result.joint_mag = std::move(mag);
  }
  return result;
}

float BassWeight(float hz, const HpssConfig& cfg) {
  if (hz <= cfg.bass_low_hz) return 1.0f;
  if (hz >= cfg.bass_high_hz) return 0.0f;
  const float t = (hz - cfg.bass_low_hz) / (cfg.bass_high_hz - cfg.bass_low_hz);
  return 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * t));
}

float VocalBandWeight(float hz, const HpssConfig& cfg, float w_bass) {
  const float remaining = std::max(0.0f, 1.0f - w_bass);
  if (remaining <= 0.0f || cfg.vocal_high_hz <= cfg.vocal_low_hz) return 0.0f;

  // When vocal_low_hz <= bass_low_hz, (1 - w_bass) already provides the smooth
  // low-edge crossover ramp.
  const float effective_high_hz =
      cfg.include_vocal_sibilance
          ? std::max(cfg.vocal_high_hz, kVocalSibilanceHighHz)
          : cfg.vocal_high_hz;
  const float max_fade_hz = cfg.include_vocal_sibilance ? kVocalSibilanceFadeHz
                                                        : kVocalHighMaxFadeHz;

  float w_low = 1.0f;
  if (cfg.vocal_low_hz > cfg.bass_low_hz) {
    const float low_end = std::max(
        cfg.vocal_low_hz,
        std::min(effective_high_hz,
                 std::max(cfg.bass_high_hz,
                          cfg.vocal_low_hz + kVocalLowMinFadeHz)));
    if (hz <= cfg.vocal_low_hz) {
      w_low = 0.0f;
    } else if (hz < low_end) {
      const float t = (hz - cfg.vocal_low_hz) / (low_end - cfg.vocal_low_hz);
      w_low = 0.5f * (1.0f - std::cos(std::numbers::pi_v<float> * t));
    }
  }

  float w_high = 1.0f;
  const float high_bw =
      std::min(max_fade_hz, 0.25f * (effective_high_hz - cfg.vocal_low_hz));
  const float high_start = effective_high_hz - 0.5f * high_bw;
  const float high_end = effective_high_hz + 0.5f * high_bw;
  if (high_end <= high_start) {
    w_high = (hz <= effective_high_hz) ? 1.0f : 0.0f;
  } else if (hz >= high_end) {
    w_high = 0.0f;
  } else if (hz > high_start) {
    const float t = (hz - high_start) / (high_end - high_start);
    w_high = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * t));
  }

  return remaining * w_low * w_high;
}

HpssDiagnostics RunSeparate(const AudioBuffer& mix, const HpssConfig& cfg,
                            bool include_masks, bool compute_stats) {
  HpssDiagnostics diag;
  const std::size_t frames = mix.num_frames();
  if (mix.empty() || frames == 0) {
    diag.stems.vocals = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    diag.stems.bass = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    diag.stems.drums = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    diag.stems.other = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    return diag;
  }
  const float peak = mix.PeakAbs();
  if (!std::isfinite(peak) || peak <= kSilencePeakThreshold) {
    diag.stems.vocals = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    diag.stems.bass = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    diag.stems.drums = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    diag.stems.other = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    return diag;
  }

  HpssAnalysis hpss = AnalyzeHpss(mix, cfg, include_masks, compute_stats);
  const int num_ch = mix.channels;
  const bool is_stereo = (num_ch == 2);
  const int num_frames = hpss.num_frames;
  const int num_bins = hpss.num_bins;
  const std::size_t bins_sz = static_cast<std::size_t>(num_bins);

  std::vector<float> bass_w(bins_sz, 0.0f);
  std::vector<float> vocal_band_w(bins_sz, 0.0f);
  for (int b = 0; b < num_bins; ++b) {
    const float hz = static_cast<float>(hpss.specs[0].BinToHz(b));
    const float wb = BassWeight(hz, cfg);
    bass_w[static_cast<std::size_t>(b)] = wb;
    vocal_band_w[static_cast<std::size_t>(b)] = VocalBandWeight(hz, cfg, wb);
  }

  // Synthesize one stem at a time per channel so peak memory holds only the
  // input spectrograms plus one temporary masked spectrogram instead of 5x.
  const std::size_t offset = static_cast<std::size_t>(cfg.fft_size / 2);
  const int expected_frames = static_cast<int>(frames + offset);
  const std::size_t total_bins =
      static_cast<std::size_t>(num_frames) * bins_sz;
  std::vector<float> center_w;
  if (is_stereo) {
    center_w.resize(total_bins, 0.5f);
    auto mid_total_power = [&](std::size_t pos) {
      const std::complex<float> xl = hpss.specs[0].data[pos];
      const std::complex<float> xr = hpss.specs[1].data[pos];
      const std::complex<float> mid = 0.5f * (xl + xr);
      const std::complex<float> side = 0.5f * (xl - xr);
      const float mid_pow = std::norm(mid);
      return std::pair<float, float>{mid_pow, mid_pow + std::norm(side)};
    };
    for (int f = 0; f < num_frames; ++f) {
      const int f_prev = std::max(0, f - 1);
      const int f_next = std::min(num_frames - 1, f + 1);
      const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
      const std::size_t row_prev = static_cast<std::size_t>(f_prev) * bins_sz;
      const std::size_t row_next = static_cast<std::size_t>(f_next) * bins_sz;
      for (int b = 0; b < num_bins; ++b) {
        const std::size_t bs = static_cast<std::size_t>(b);
        const std::size_t idx = row + bs;
        // Smooth the powers before computing the normalized cross energy.
        const auto [mp_p, tp_p] = mid_total_power(row_prev + bs);
        const auto [mp_c, tp_c] = mid_total_power(idx);
        const auto [mp_n, tp_n] = mid_total_power(row_next + bs);
        const float mid_pow = 0.25f * mp_p + 0.5f * mp_c + 0.25f * mp_n;
        const float total_pow = 0.25f * tp_p + 0.5f * tp_c + 0.25f * tp_n;
        float cw = 0.5f;
        if (std::isfinite(mid_pow) && std::isfinite(total_pow) &&
            total_pow > kMidSidePowerEpsilon) {
          // A hard-panned signal has equal mid and side power. Its
          // contribution to the centered vocal should be zero.
          const float center =
              std::clamp(2.0f * mid_pow / total_pow - 1.0f, 0.0f, 1.0f);
          const float broad = center * center;
          const float fourth = broad * broad;
          cw = broad + kNarrowMaskWeight * (fourth * fourth - broad);
        }
        center_w[idx] = cw;
      }
    }
  }

  std::vector<AudioBuffer> vocal_ch(static_cast<std::size_t>(num_ch));
  std::vector<AudioBuffer> bass_ch(static_cast<std::size_t>(num_ch));
  std::vector<AudioBuffer> drum_ch(static_cast<std::size_t>(num_ch));
  Spectrogram tmp = MakeEmptyLike(hpss.specs[0]);
  for (int ch = 0; ch < num_ch; ++ch) {
    const std::size_t c = static_cast<std::size_t>(ch);
    const auto& src = hpss.specs[c];
    for (int stem_idx = 0; stem_idx < 3; ++stem_idx) {
      for (int f = 0; f < num_frames; ++f) {
        const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
        for (int b = 0; b < num_bins; ++b) {
          const std::size_t idx = row + static_cast<std::size_t>(b);
          const float mh = hpss.mask_h[idx];
          const float wb = bass_w[static_cast<std::size_t>(b)];
          const float wv_band = vocal_band_w[static_cast<std::size_t>(b)];
          const float cw = is_stereo ? center_w[idx] : cfg.mono_vocal_weight;
          const float wv = wv_band * cw;
          float scale = 0.0f;
          if (stem_idx == 0) {
            scale = mh * wv;
          } else if (stem_idx == 1) {
            scale = mh * wb * (is_stereo ? 0.35f + 0.65f * cw : 1.0f);
          } else {
            scale = (1.0f - mh) * (is_stereo ? 0.70f + 0.30f * cw : 1.0f);
          }
          tmp.data[idx] = src.data[idx] * scale;
        }
      }
      if (stem_idx == 0) {
        vocal_ch[c] = Istft(tmp, expected_frames, WindowType::kHann);
      } else if (stem_idx == 1) {
        bass_ch[c] = Istft(tmp, expected_frames, WindowType::kHann);
      } else {
        drum_ch[c] = Istft(tmp, expected_frames, WindowType::kHann);
      }
    }
  }

  auto& stems = diag.stems;
  stems.vocals = InterleaveChannels(vocal_ch, mix.sample_rate, frames, offset);
  stems.bass = InterleaveChannels(bass_ch, mix.sample_rate, frames, offset);
  stems.drums = InterleaveChannels(drum_ch, mix.sample_rate, frames, offset);
  // The fourth mask is the complement of the first three. Subtraction
  // saves one inverse transform per channel and preserves the original mix.
  stems.other = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
  for (std::size_t i = 0; i < stems.other.samples.size(); ++i) {
    const float estimated = stems.vocals.samples[i] + stems.bass.samples[i] +
                            stems.drums.samples[i];
    stems.other.samples[i] = mix.samples[i] - estimated;
  }

  if (compute_stats) {
    diag.harmonic_energy = static_cast<float>(hpss.harmonic_energy);
    diag.percussive_energy = static_cast<float>(hpss.percussive_energy);
    const double total_e = hpss.harmonic_energy + hpss.percussive_energy;
    if (total_e > 0.0) {
      diag.harmonic_ratio =
          static_cast<float>(hpss.harmonic_energy / total_e);
      diag.percussive_ratio =
          static_cast<float>(hpss.percussive_energy / total_e);
    }
    diag.spectral_flatness = hpss.spectral_flatness;
    diag.num_frames = hpss.num_frames;
    diag.num_bins = hpss.num_bins;
  }
  if (include_masks) {
    diag.mask_h = std::move(hpss.mask_h);
    diag.joint_mag = std::move(hpss.joint_mag);
  }
  return diag;
}

}  // namespace

HpssSeparator::HpssSeparator(HpssConfig config) : config_(config) {
  ValidateConfig(config_);
}

std::string HpssSeparator::Name() const { return "HPSS-Wiener"; }

HpssResult HpssSeparator::SeparateHarmonicPercussive(
    const AudioBuffer& mix) const {
  HpssResult out;
  const std::size_t frames = mix.num_frames();
  if (mix.empty() || frames == 0) {
    out.harmonic = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    out.percussive = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    return out;
  }
  if (mix.PeakAbs() <= kSilencePeakThreshold) {
    out.harmonic = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    out.percussive = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    return out;
  }

  const HpssAnalysis hpss = AnalyzeHpss(mix, config_, false, false);
  const int num_ch = mix.channels;
  const std::size_t offset = static_cast<std::size_t>(config_.fft_size / 2);
  const int expected_frames = static_cast<int>(frames + offset);
  std::vector<AudioBuffer> harm_ch(static_cast<std::size_t>(num_ch));

  for (int ch = 0; ch < num_ch; ++ch) {
    const auto& src = hpss.specs[static_cast<std::size_t>(ch)];
    Spectrogram h_spec = MakeEmptyLike(src);
    for (std::size_t i = 0; i < src.data.size(); ++i) {
      const float mh = hpss.mask_h[i];
      h_spec.data[i] = src.data[i] * mh;
    }
    harm_ch[static_cast<std::size_t>(ch)] =
        Istft(h_spec, expected_frames, WindowType::kHann);
  }

  out.harmonic = InterleaveChannels(harm_ch, mix.sample_rate, frames, offset);
  out.percussive = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
  for (std::size_t i = 0; i < out.percussive.samples.size(); ++i) {
    out.percussive.samples[i] = mix.samples[i] - out.harmonic.samples[i];
  }
  return out;
}

StemSet HpssSeparator::Separate(const AudioBuffer& mix) const {
  return RunSeparate(mix, config_, false, false).stems;
}

HpssDiagnostics HpssSeparator::SeparateWithDiagnostics(
    const AudioBuffer& mix, bool include_masks) const {
  return RunSeparate(mix, config_, include_masks, true);
}

}  // namespace overtone::separation
