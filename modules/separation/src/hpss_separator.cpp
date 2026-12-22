#include "overtone/separation/hpss_separator.h"

#include "overtone/core/dsp.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace overtone::separation {
namespace {

constexpr double kWienerEpsilon = 1e-30;
constexpr float kSilencePeakThreshold = 1e-12f;
constexpr float kMidSidePowerEpsilon = 1e-24f;
constexpr float kVocalLowMinFadeHz = 100.0f;
constexpr float kVocalHighMaxFadeHz = 400.0f;

using overtone::core::AudioBuffer;
using overtone::core::ComputeMedian;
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
  int num_frames = 0;
  int num_bins = 0;
};

int NormalizeOddKernel(int kernel) {
  return (kernel % 2 == 0) ? (kernel + 1) : kernel;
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
                               int sample_rate, std::size_t num_frames) {
  const int num_ch = static_cast<int>(channels.size());
  AudioBuffer out = MakeZeroBuffer(sample_rate, num_ch, num_frames);
  for (int ch = 0; ch < num_ch; ++ch) {
    const auto& src = channels[static_cast<std::size_t>(ch)].samples;
    const std::size_t copy_n = std::min(num_frames, src.size());
    for (std::size_t i = 0; i < copy_n; ++i) {
      out.at(i, ch) = src[i];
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

HpssAnalysis AnalyzeHpss(const AudioBuffer& mix, const HpssConfig& cfg) {
  HpssAnalysis result;
  const int num_ch = mix.channels;
  result.specs.reserve(static_cast<std::size_t>(num_ch));
  for (int ch = 0; ch < num_ch; ++ch) {
    const AudioBuffer ch_buf = (num_ch == 1) ? mix : mix.Channel(ch);
    result.specs.push_back(
        Stft(ch_buf, cfg.fft_size, cfg.hop_size, WindowType::kHann));
  }

  result.num_frames = result.specs[0].num_frames;
  result.num_bins = result.specs[0].num_bins;
  const std::size_t total = static_cast<std::size_t>(result.num_frames) *
                            static_cast<std::size_t>(result.num_bins);
  result.mask_h.assign(total, 0.5f);
  if (total == 0) return result;

  const std::vector<float> mag = ComputeJointMagnitude(result.specs);
  const int h_kernel = NormalizeOddKernel(cfg.harmonic_kernel);
  const int v_kernel = NormalizeOddKernel(cfg.percussive_kernel);
  const int h_half = h_kernel / 2;
  const int v_half = v_kernel / 2;
  const bool use_square_power = (cfg.wiener_power == 2.0f);
  const double wiener_exp = static_cast<double>(cfg.wiener_power);

  std::vector<float> scratch;
  scratch.reserve(static_cast<std::size_t>(std::max(h_kernel, v_kernel)));
  const int num_frames = result.num_frames;
  const int num_bins = result.num_bins;
  const std::size_t bins_sz = static_cast<std::size_t>(num_bins);

  // Truncate filter windows at boundaries instead of zero-padding so edges
  // and DC/low-bass bins are not pulled toward zero.
  for (int f = 0; f < num_frames; ++f) {
    const int f0 = std::max(0, f - h_half);
    const int f1 = std::min(num_frames - 1, f + h_half);
    const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
    for (int b = 0; b < num_bins; ++b) {
      scratch.clear();
      for (int fk = f0; fk <= f1; ++fk) {
        scratch.push_back(mag[static_cast<std::size_t>(fk) * bins_sz +
                              static_cast<std::size_t>(b)]);
      }
      const float h_med = ComputeMedian(scratch);

      const int b0 = std::max(0, b - v_half);
      const int b1 = std::min(num_bins - 1, b + v_half);
      scratch.clear();
      for (int bk = b0; bk <= b1; ++bk) {
        scratch.push_back(mag[row + static_cast<std::size_t>(bk)]);
      }
      const float p_med = ComputeMedian(scratch);

      const double hd = static_cast<double>(h_med);
      const double pd = static_cast<double>(p_med);
      const double hp = use_square_power ? (hd * hd) : std::pow(hd, wiener_exp);
      const double pp = use_square_power ? (pd * pd) : std::pow(pd, wiener_exp);
      const double sum = hp + pp;
      result.mask_h[row + static_cast<std::size_t>(b)] =
          (sum > kWienerEpsilon) ? static_cast<float>(hp / sum) : 0.5f;
    }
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
  float w_low = 1.0f;
  if (cfg.vocal_low_hz > cfg.bass_low_hz) {
    const float low_end = std::max(
        cfg.vocal_low_hz,
        std::min(cfg.vocal_high_hz,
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
      std::min(kVocalHighMaxFadeHz, 0.25f * (cfg.vocal_high_hz - cfg.vocal_low_hz));
  const float high_start = cfg.vocal_high_hz - 0.5f * high_bw;
  const float high_end = cfg.vocal_high_hz + 0.5f * high_bw;
  if (high_end <= high_start) {
    w_high = (hz <= cfg.vocal_high_hz) ? 1.0f : 0.0f;
  } else if (hz >= high_end) {
    w_high = 0.0f;
  } else if (hz > high_start) {
    const float t = (hz - high_start) / (high_end - high_start);
    w_high = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * t));
  }

  return remaining * w_low * w_high;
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

  const HpssAnalysis hpss = AnalyzeHpss(mix, config_);
  const int num_ch = mix.channels;
  const int expected_frames = static_cast<int>(frames);
  std::vector<AudioBuffer> harm_ch(static_cast<std::size_t>(num_ch));
  std::vector<AudioBuffer> perc_ch(static_cast<std::size_t>(num_ch));

  for (int ch = 0; ch < num_ch; ++ch) {
    const auto& src = hpss.specs[static_cast<std::size_t>(ch)];
    Spectrogram h_spec = MakeEmptyLike(src);
    Spectrogram p_spec = MakeEmptyLike(src);
    for (std::size_t i = 0; i < src.data.size(); ++i) {
      const float mh = hpss.mask_h[i];
      const float mp = 1.0f - mh;
      h_spec.data[i] = src.data[i] * mh;
      p_spec.data[i] = src.data[i] * mp;
    }
    harm_ch[static_cast<std::size_t>(ch)] =
        Istft(h_spec, expected_frames, WindowType::kHann);
    perc_ch[static_cast<std::size_t>(ch)] =
        Istft(p_spec, expected_frames, WindowType::kHann);
  }

  out.harmonic = InterleaveChannels(harm_ch, mix.sample_rate, frames);
  out.percussive = InterleaveChannels(perc_ch, mix.sample_rate, frames);
  return out;
}

StemSet HpssSeparator::Separate(const AudioBuffer& mix) const {
  StemSet stems;
  const std::size_t frames = mix.num_frames();
  if (mix.empty() || frames == 0) {
    stems.vocals = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    stems.bass = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    stems.drums = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    stems.other = MakeZeroBuffer(mix.sample_rate, mix.channels, 0);
    return stems;
  }
  if (mix.PeakAbs() <= kSilencePeakThreshold) {
    stems.vocals = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    stems.bass = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    stems.drums = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    stems.other = MakeZeroBuffer(mix.sample_rate, mix.channels, frames);
    return stems;
  }

  const HpssAnalysis hpss = AnalyzeHpss(mix, config_);
  const int num_ch = mix.channels;
  const bool is_stereo = (num_ch == 2);
  const int num_frames = hpss.num_frames;
  const int num_bins = hpss.num_bins;
  const std::size_t bins_sz = static_cast<std::size_t>(num_bins);

  std::vector<float> bass_w(bins_sz, 0.0f);
  std::vector<float> vocal_band_w(bins_sz, 0.0f);
  for (int b = 0; b < num_bins; ++b) {
    const float hz = static_cast<float>(hpss.specs[0].BinToHz(b));
    const float wb = BassWeight(hz, config_);
    bass_w[static_cast<std::size_t>(b)] = wb;
    vocal_band_w[static_cast<std::size_t>(b)] =
        VocalBandWeight(hz, config_, wb);
  }

  std::vector<Spectrogram> vocal_specs(static_cast<std::size_t>(num_ch));
  std::vector<Spectrogram> bass_specs(static_cast<std::size_t>(num_ch));
  std::vector<Spectrogram> drum_specs(static_cast<std::size_t>(num_ch));
  std::vector<Spectrogram> other_specs(static_cast<std::size_t>(num_ch));
  for (int ch = 0; ch < num_ch; ++ch) {
    const auto& ref = hpss.specs[static_cast<std::size_t>(ch)];
    vocal_specs[static_cast<std::size_t>(ch)] = MakeEmptyLike(ref);
    bass_specs[static_cast<std::size_t>(ch)] = MakeEmptyLike(ref);
    drum_specs[static_cast<std::size_t>(ch)] = MakeEmptyLike(ref);
    other_specs[static_cast<std::size_t>(ch)] = MakeEmptyLike(ref);
  }

  // Partition-of-unity invariant per time-frequency bin:
  // mask_p + mask_h * (w_bass + w_vocal + w_other) == 1.0f.
  for (int f = 0; f < num_frames; ++f) {
    const std::size_t row = static_cast<std::size_t>(f) * bins_sz;
    for (int b = 0; b < num_bins; ++b) {
      const std::size_t idx = row + static_cast<std::size_t>(b);
      const float mh = hpss.mask_h[idx];
      const float mp = 1.0f - mh;

      const float wb = bass_w[static_cast<std::size_t>(b)];
      const float wv_band = vocal_band_w[static_cast<std::size_t>(b)];
      float center_weight = 1.0f;
      if (is_stereo) {
        const std::complex<float> xl = hpss.specs[0].data[idx];
        const std::complex<float> xr = hpss.specs[1].data[idx];
        const std::complex<float> mid = 0.5f * (xl + xr);
        const std::complex<float> side = 0.5f * (xl - xr);
        const float mid_pow = std::norm(mid);
        const float total_pow = mid_pow + std::norm(side);
        center_weight =
            (total_pow > kMidSidePowerEpsilon) ? (mid_pow / total_pow) : 0.5f;
      }

      const float wv = wv_band * center_weight;
      const float wo = std::max(0.0f, (1.0f - wb) - wv);

      const float scale_b = mh * wb;
      const float scale_v = mh * wv;
      const float scale_o = mh * wo;
      for (int ch = 0; ch < num_ch; ++ch) {
        const std::size_t c = static_cast<std::size_t>(ch);
        const std::complex<float> x = hpss.specs[c].data[idx];
        drum_specs[c].data[idx] = x * mp;
        bass_specs[c].data[idx] = x * scale_b;
        vocal_specs[c].data[idx] = x * scale_v;
        other_specs[c].data[idx] = x * scale_o;
      }
    }
  }

  const int expected_frames = static_cast<int>(frames);
  std::vector<AudioBuffer> vocal_ch(static_cast<std::size_t>(num_ch));
  std::vector<AudioBuffer> bass_ch(static_cast<std::size_t>(num_ch));
  std::vector<AudioBuffer> drum_ch(static_cast<std::size_t>(num_ch));
  std::vector<AudioBuffer> other_ch(static_cast<std::size_t>(num_ch));
  for (int ch = 0; ch < num_ch; ++ch) {
    const std::size_t c = static_cast<std::size_t>(ch);
    vocal_ch[c] = Istft(vocal_specs[c], expected_frames, WindowType::kHann);
    bass_ch[c] = Istft(bass_specs[c], expected_frames, WindowType::kHann);
    drum_ch[c] = Istft(drum_specs[c], expected_frames, WindowType::kHann);
    other_ch[c] = Istft(other_specs[c], expected_frames, WindowType::kHann);
  }

  stems.vocals = InterleaveChannels(vocal_ch, mix.sample_rate, frames);
  stems.bass = InterleaveChannels(bass_ch, mix.sample_rate, frames);
  stems.drums = InterleaveChannels(drum_ch, mix.sample_rate, frames);
  stems.other = InterleaveChannels(other_ch, mix.sample_rate, frames);
  return stems;
}

}  // namespace overtone::separation
