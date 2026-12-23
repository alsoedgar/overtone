#include "overtone/core/dsp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace overtone::core {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr int kSincHalfTaps = 16;
constexpr int kResamplePhases = 256;
constexpr std::size_t kMaxPolyphaseTableFloats = 4u * 1024u * 1024u;
constexpr std::size_t kMaxCachedPolyphaseTables = 8u;
constexpr std::size_t kMaxCachedPolyphaseFloats = 8u * 1024u * 1024u;
constexpr std::size_t kMaxThreadLocalFftPlans = 32u;
constexpr std::size_t kMaxThreadLocalWindows = 32u;

double Sinc(double x) {
  if (std::abs(x) < 1e-12) return 1.0;
  const double px = std::numbers::pi_v<double> * x;
  return std::sin(px) / px;
}

const FftPlan& GetCachedFftPlan(std::size_t n) {
  struct Entry {
    std::size_t size = 0;
    std::uint64_t last_used = 0;
    std::unique_ptr<FftPlan> plan;
  };
  thread_local std::vector<Entry> cache;
  thread_local std::uint64_t tick = 0;
  ++tick;
  for (Entry& entry : cache) {
    if (entry.size == n) {
      entry.last_used = tick;
      return *entry.plan;
    }
  }
  auto plan = std::make_unique<FftPlan>(n);
  const FftPlan* ptr = plan.get();
  if (cache.size() >= kMaxThreadLocalFftPlans) {
    auto lru = std::min_element(
        cache.begin(), cache.end(),
        [](const Entry& a, const Entry& b) {
          return a.last_used < b.last_used;
        });
    lru->size = n;
    lru->last_used = tick;
    lru->plan = std::move(plan);
  } else {
    cache.push_back(Entry{n, tick, std::move(plan)});
  }
  return *ptr;
}

const std::vector<float>& GetCachedWindow(int size, WindowType type,
                                          bool periodic) {
  struct Entry {
    int size = 0;
    WindowType type = WindowType::kHann;
    bool periodic = true;
    std::uint64_t last_used = 0;
    std::unique_ptr<std::vector<float>> window;
  };
  thread_local std::vector<Entry> cache;
  thread_local std::uint64_t tick = 0;
  ++tick;
  for (Entry& entry : cache) {
    if (entry.size == size && entry.type == type &&
        entry.periodic == periodic) {
      entry.last_used = tick;
      return *entry.window;
    }
  }
  auto win =
      std::make_unique<std::vector<float>>(MakeWindow(size, type, periodic));
  const std::vector<float>* ptr = win.get();
  if (cache.size() >= kMaxThreadLocalWindows) {
    auto lru = std::min_element(
        cache.begin(), cache.end(),
        [](const Entry& a, const Entry& b) {
          return a.last_used < b.last_used;
        });
    lru->size = size;
    lru->type = type;
    lru->periodic = periodic;
    lru->last_used = tick;
    lru->window = std::move(win);
  } else {
    cache.push_back(Entry{size, type, periodic, tick, std::move(win)});
  }
  return *ptr;
}

struct PolyphaseTable {
  std::int64_t max_taps = 0;
  std::size_t taps_per_phase = 0;
  std::vector<float> weights;
};

std::shared_ptr<const PolyphaseTable> GetCachedPolyphaseTable(
    int src_sr, int dst_sr, double cutoff, double kernel_radius,
    std::int64_t max_taps, std::size_t taps_per_phase,
    std::size_t table_entries) {
  struct Key {
    int src_sr = 0;
    int dst_sr = 0;
    int half_taps = 0;
    int phases = 0;
    bool operator==(const Key& other) const {
      return src_sr == other.src_sr && dst_sr == other.dst_sr &&
             half_taps == other.half_taps && phases == other.phases;
    }
  };
  struct Entry {
    Key key;
    std::uint64_t last_used = 0;
    std::shared_ptr<const PolyphaseTable> table;
  };
  // All upsampling calls share cutoff == 0.90, so normalize them to (0, 0).
  const Key key{dst_sr < src_sr ? src_sr : 0, dst_sr < src_sr ? dst_sr : 0,
                kSincHalfTaps, kResamplePhases};
  static std::mutex cache_mutex;
  static std::vector<Entry> cache;
  static std::size_t cached_floats = 0;
  static std::uint64_t tick = 0;

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    ++tick;
    for (Entry& entry : cache) {
      if (entry.key == key) {
        entry.last_used = tick;
        return entry.table;
      }
    }
  }

  auto built = std::make_shared<PolyphaseTable>();
  built->max_taps = max_taps;
  built->taps_per_phase = taps_per_phase;
  built->weights.assign(table_entries, 0.0f);
  for (int p = 0; p <= kResamplePhases; ++p) {
    const double phase =
        static_cast<double>(p) / static_cast<double>(kResamplePhases);
    float* row =
        built->weights.data() + static_cast<std::size_t>(p) * taps_per_phase;
    for (std::int64_t k = -max_taps; k <= max_taps; ++k) {
      const double x = static_cast<double>(k) - phase;
      const double norm = x / kernel_radius;
      if (std::abs(norm) >= 1.0) continue;
      const double hann =
          0.5 * (1.0 + std::cos(std::numbers::pi_v<double> * norm));
      row[static_cast<std::size_t>(k + max_taps)] =
          static_cast<float>(cutoff * Sinc(cutoff * x) * hann);
    }
  }

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    ++tick;
    for (Entry& entry : cache) {
      if (entry.key == key) {
        entry.last_used = tick;
        return entry.table;
      }
    }
    if (table_entries <= kMaxCachedPolyphaseFloats) {
      while (!cache.empty() &&
             (cache.size() >= kMaxCachedPolyphaseTables ||
              cached_floats + table_entries > kMaxCachedPolyphaseFloats)) {
        auto lru = std::min_element(
            cache.begin(), cache.end(),
            [](const Entry& a, const Entry& b) {
              return a.last_used < b.last_used;
            });
        cached_floats -= lru->table->weights.size();
        cache.erase(lru);
      }
      cached_floats += table_entries;
      cache.push_back(Entry{key, tick, built});
    }
  }
  return built;
}

}  // namespace

bool IsPowerOfTwo(std::size_t n) { return n > 0 && (n & (n - 1)) == 0; }

std::size_t NextPowerOfTwo(std::size_t n) {
  if (n <= 1) return 1;
  constexpr std::size_t kMaxPow2 =
      (std::numeric_limits<std::size_t>::max() >> 1) + 1;
  if (n > kMaxPow2) {
    throw std::length_error("NextPowerOfTwo input exceeds size_t range");
  }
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

FftPlan::FftPlan(std::size_t size) : n_(size) {
  if (!IsPowerOfTwo(size)) {
    throw std::invalid_argument(
        "FftPlan requires a positive power-of-two size");
  }

  bit_rev_.assign(n_, 0);
  if (n_ > 1) {
    for (std::size_t i = 1, j = 0; i < n_; ++i) {
      std::size_t bit = n_ >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      bit_rev_[i] = j;
    }
  }

  if (n_ >= 8) {
    const std::size_t tw_size = n_ - 4;
    tw_cos_.resize(tw_size);
    tw_sin_.resize(tw_size);
    std::size_t offset = 0;
    for (std::size_t len = 8; len <= n_; len <<= 1) {
      const std::size_t half = len >> 1;
      for (std::size_t j = 0; j < half; ++j) {
        const double angle =
            -kTwoPi * static_cast<double>(j) / static_cast<double>(len);
        tw_cos_[offset + j] = static_cast<float>(std::cos(angle));
        tw_sin_[offset + j] = static_cast<float>(std::sin(angle));
      }
      offset += half;
    }
  }

  if (n_ >= 4) {
    const std::size_t half = n_ >> 1;
    real_tw_cos_.resize(half);
    real_tw_sin_.resize(half);
    for (std::size_t k = 0; k < half; ++k) {
      const double angle =
          -kTwoPi * static_cast<double>(k) / static_cast<double>(n_);
      real_tw_cos_[k] = static_cast<float>(std::cos(angle));
      real_tw_sin_[k] = static_cast<float>(std::sin(angle));
    }
  }
}

void FftPlan::ExecuteSized(std::complex<float>* buf, std::size_t n,
                           bool inverse) const {
  if (n <= 1) return;

  // bit_rev_[i] holds log2(n_)-bit reversals; right-shifting yields the
  // exact reversal when executing a power-of-two sub-transform of size n.
  std::size_t shift = 0;
  for (std::size_t s = n; s < n_; s <<= 1) {
    ++shift;
  }
  const std::size_t* br = bit_rev_.data();
  if (shift == 0) {
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t j = br[i];
      if (i < j) std::swap(buf[i], buf[j]);
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t j = br[i] >> shift;
      if (i < j) std::swap(buf[i], buf[j]);
    }
  }

  // Unrolled len == 2 stage (twiddle = 1 + 0i).
  for (std::size_t i = 0; i < n; i += 2) {
    const float ar = buf[i].real();
    const float ai = buf[i].imag();
    const float br_val = buf[i + 1].real();
    const float bi_val = buf[i + 1].imag();
    buf[i] = {ar + br_val, ai + bi_val};
    buf[i + 1] = {ar - br_val, ai - bi_val};
  }

  // Unrolled len == 4 stage (twiddles = 1 and -i for forward, +i for inverse).
  if (n >= 4) {
    const float imag_sign = inverse ? 1.0f : -1.0f;
    for (std::size_t i = 0; i < n; i += 4) {
      const float a0r = buf[i].real();
      const float a0i = buf[i].imag();
      const float b0r = buf[i + 2].real();
      const float b0i = buf[i + 2].imag();
      buf[i] = {a0r + b0r, a0i + b0i};
      buf[i + 2] = {a0r - b0r, a0i - b0i};

      const float a1r = buf[i + 1].real();
      const float a1i = buf[i + 1].imag();
      const float raw_r = buf[i + 3].real();
      const float raw_i = buf[i + 3].imag();
      const float b1r = -imag_sign * raw_i;
      const float b1i = imag_sign * raw_r;
      buf[i + 1] = {a1r + b1r, a1i + b1i};
      buf[i + 3] = {a1r - b1r, a1i - b1i};
    }
  }

  if (n >= 8) {
    std::size_t offset = 0;
    const std::size_t last_len = inverse ? n : 0;
    if (!inverse) {
      for (std::size_t len = 8; len <= n; len <<= 1) {
        const std::size_t half = len >> 1;
        const float* tc = tw_cos_.data() + offset;
        const float* ts = tw_sin_.data() + offset;
        for (std::size_t i = 0; i < n; i += len) {
          std::complex<float>* u_ptr = buf + i;
          std::complex<float>* v_ptr = u_ptr + half;
          for (std::size_t j = 0; j < half; ++j) {
            const float wr = tc[j];
            const float wi = ts[j];
            const float ur = u_ptr[j].real();
            const float ui = u_ptr[j].imag();
            const float xr = v_ptr[j].real();
            const float xi = v_ptr[j].imag();
            const float vr = wr * xr - wi * xi;
            const float vi = wr * xi + wi * xr;
            u_ptr[j] = {ur + vr, ui + vi};
            v_ptr[j] = {ur - vr, ui - vi};
          }
        }
        offset += half;
      }
      return;
    }

    for (std::size_t len = 8; len < last_len; len <<= 1) {
      const std::size_t half = len >> 1;
      const float* tc = tw_cos_.data() + offset;
      const float* ts = tw_sin_.data() + offset;
      for (std::size_t i = 0; i < n; i += len) {
        std::complex<float>* u_ptr = buf + i;
        std::complex<float>* v_ptr = u_ptr + half;
        for (std::size_t j = 0; j < half; ++j) {
          const float wr = tc[j];
          const float wi = ts[j];
          const float ur = u_ptr[j].real();
          const float ui = u_ptr[j].imag();
          const float xr = v_ptr[j].real();
          const float xi = v_ptr[j].imag();
          const float vr = wr * xr + wi * xi;
          const float vi = wr * xi - wi * xr;
          u_ptr[j] = {ur + vr, ui + vi};
          v_ptr[j] = {ur - vr, ui - vi};
        }
      }
      offset += half;
    }

    // Fuse 1/n scaling into the final inverse butterfly stage.
    const std::size_t half = last_len >> 1;
    const float* tc = tw_cos_.data() + offset;
    const float* ts = tw_sin_.data() + offset;
    const float inv_n = 1.0f / static_cast<float>(n);
    std::complex<float>* u_ptr = buf;
    std::complex<float>* v_ptr = buf + half;
    for (std::size_t j = 0; j < half; ++j) {
      const float wr = tc[j];
      const float wi = ts[j];
      const float ur = u_ptr[j].real();
      const float ui = u_ptr[j].imag();
      const float xr = v_ptr[j].real();
      const float xi = v_ptr[j].imag();
      const float vr = wr * xr + wi * xi;
      const float vi = wr * xi - wi * xr;
      u_ptr[j] = {(ur + vr) * inv_n, (ui + vi) * inv_n};
      v_ptr[j] = {(ur - vr) * inv_n, (ui - vi) * inv_n};
    }
    return;
  }

  if (inverse) {
    const float inv_n = 1.0f / static_cast<float>(n);
    for (std::size_t i = 0; i < n; ++i) {
      buf[i] *= inv_n;
    }
  }
}

void FftPlan::Execute(std::complex<float>* buf, bool inverse) const {
  ExecuteSized(buf, n_, inverse);
}

void FftPlan::ExecuteReal(const float* in,
                          std::complex<float>* out_bins) const {
  if (n_ == 1) {
    out_bins[0] = {in[0], 0.0f};
    return;
  }
  if (n_ == 2) {
    out_bins[0] = {in[0] + in[1], 0.0f};
    out_bins[1] = {in[0] - in[1], 0.0f};
    return;
  }

  const std::size_t m = n_ >> 1;
  std::array<std::complex<float>, 2048> stack_scratch;
  std::vector<std::complex<float>> heap_scratch;
  std::complex<float>* scratch = stack_scratch.data();
  if (m > stack_scratch.size()) {
    heap_scratch.resize(m);
    scratch = heap_scratch.data();
  }

  for (std::size_t r = 0; r < m; ++r) {
    scratch[r] = {in[2 * r], in[2 * r + 1]};
  }
  ExecuteSized(scratch, m, false);

  out_bins[0] = {scratch[0].real() + scratch[0].imag(), 0.0f};
  out_bins[m] = {scratch[0].real() - scratch[0].imag(), 0.0f};

  const std::size_t half_m = m >> 1;
  for (std::size_t k = 1; k < half_m; ++k) {
    const float ar = scratch[k].real();
    const float ai = scratch[k].imag();
    const float br = scratch[m - k].real();
    const float bi = scratch[m - k].imag();

    const float er = 0.5f * (ar + br);
    const float ei = 0.5f * (ai - bi);
    const float or_ = 0.5f * (ai + bi);
    const float oi = 0.5f * (br - ar);

    const float wr = real_tw_cos_[k];
    const float wi = real_tw_sin_[k];
    const float tr = wr * or_ - wi * oi;
    const float ti = wr * oi + wi * or_;

    out_bins[k] = {er + tr, ei + ti};
    out_bins[m - k] = {er - tr, ti - ei};
  }

  out_bins[half_m] = {scratch[half_m].real(), -scratch[half_m].imag()};
}

void FftPlan::ExecuteInverseReal(const std::complex<float>* in_bins,
                                 float* out) const {
  if (n_ == 1) {
    out[0] = in_bins[0].real();
    return;
  }
  if (n_ == 2) {
    out[0] = 0.5f * (in_bins[0].real() + in_bins[1].real());
    out[1] = 0.5f * (in_bins[0].real() - in_bins[1].real());
    return;
  }

  const std::size_t m = n_ >> 1;
  std::array<std::complex<float>, 2048> stack_scratch;
  std::vector<std::complex<float>> heap_scratch;
  std::complex<float>* scratch = stack_scratch.data();
  if (m > stack_scratch.size()) {
    heap_scratch.resize(m);
    scratch = heap_scratch.data();
  }

  const float x0 = in_bins[0].real();
  const float xm = in_bins[m].real();
  scratch[0] = {0.5f * (x0 + xm), 0.5f * (x0 - xm)};

  const std::size_t half_m = m >> 1;
  for (std::size_t k = 1; k < half_m; ++k) {
    const float xkr = in_bins[k].real();
    const float xki = in_bins[k].imag();
    const float xmkr = in_bins[m - k].real();
    const float xmki = -in_bins[m - k].imag();

    const float er = 0.5f * (xkr + xmkr);
    const float ei = 0.5f * (xki + xmki);
    const float tr = 0.5f * (xkr - xmkr);
    const float ti = 0.5f * (xki - xmki);

    // Multiply by conj(W_N^k) = (wr, -wi).
    const float wr = real_tw_cos_[k];
    const float wi = real_tw_sin_[k];
    const float or_ = wr * tr + wi * ti;
    const float oi = wr * ti - wi * tr;

    scratch[k] = {er - oi, ei + or_};
    scratch[m - k] = {er + oi, or_ - ei};
  }

  scratch[half_m] = {in_bins[half_m].real(), -in_bins[half_m].imag()};
  ExecuteSized(scratch, m, true);

  for (std::size_t r = 0; r < m; ++r) {
    out[2 * r] = scratch[r].real();
    out[2 * r + 1] = scratch[r].imag();
  }
}

void FftInPlace(std::vector<std::complex<float>>& buf, bool inverse) {
  const std::size_t n = buf.size();
  if (n <= 1) return;
  if (!IsPowerOfTwo(n)) {
    throw std::invalid_argument(
        "FftInPlace requires a power-of-two buffer size");
  }
  GetCachedFftPlan(n).Execute(buf.data(), inverse);
}

Spectrogram Stft(const AudioBuffer& input, int fft_size, int hop_size,
                 WindowType window_type) {
  if (fft_size <= 0 || !IsPowerOfTwo(static_cast<std::size_t>(fft_size))) {
    throw std::invalid_argument(
        "Stft fft_size must be a positive power of two");
  }
  if (hop_size <= 0) {
    throw std::invalid_argument("Stft hop_size must be positive");
  }

  AudioBuffer mono_storage;
  const AudioBuffer& mono =
      (input.channels == 1) ? input : (mono_storage = input.ToMono());

  Spectrogram spec;
  spec.sample_rate = mono.sample_rate;
  spec.fft_size = fft_size;
  spec.hop_size = hop_size;
  spec.num_bins = fft_size / 2 + 1;
  if (mono.samples.empty()) return spec;

  const std::size_t n_samples = mono.samples.size();
  const std::size_t fft_n = static_cast<std::size_t>(fft_size);
  const std::size_t hop_n = static_cast<std::size_t>(hop_size);
  const int num_frames =
      (n_samples <= fft_n)
          ? 1
          : static_cast<int>(1 + (n_samples - 1) / hop_n);
  spec.num_frames = num_frames;
  spec.data.assign(static_cast<std::size_t>(num_frames) *
                       static_cast<std::size_t>(spec.num_bins),
                   {0.0f, 0.0f});

  const std::vector<float>& window =
      GetCachedWindow(fft_size, window_type, true);
  const FftPlan& plan = GetCachedFftPlan(fft_n);
  std::vector<float> frame_buf(fft_n, 0.0f);

  for (int f = 0; f < num_frames; ++f) {
    const std::size_t start = static_cast<std::size_t>(f) * hop_n;
    const std::size_t copy_n =
        start < n_samples ? std::min(fft_n, n_samples - start) : 0;
    for (std::size_t i = 0; i < copy_n; ++i) {
      frame_buf[i] = mono.samples[start + i] * window[i];
    }
    if (copy_n < fft_n) {
      std::fill(frame_buf.begin() + static_cast<std::ptrdiff_t>(copy_n),
                frame_buf.end(), 0.0f);
    }
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
    plan.ExecuteReal(frame_buf.data(), spec.data.data() + row);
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
  const std::size_t fft_n = static_cast<std::size_t>(fft_size);
  if (!IsPowerOfTwo(fft_n)) {
    throw std::invalid_argument("Istft fft_size must be a power of two");
  }

  const std::size_t total_len =
      static_cast<std::size_t>(spec.num_frames - 1) *
          static_cast<std::size_t>(hop_size) +
      fft_n;
  std::vector<float> accum(total_len, 0.0f);
  std::vector<float> win_sq_sum(total_len, 0.0f);

  const std::vector<float>& window =
      GetCachedWindow(fft_size, window_type, true);
  const FftPlan& plan = GetCachedFftPlan(fft_n);
  std::vector<float> frame_buf(fft_n, 0.0f);

  for (int f = 0; f < spec.num_frames; ++f) {
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
    plan.ExecuteInverseReal(spec.data.data() + row, frame_buf.data());

    const std::size_t start =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(hop_size);
    for (std::size_t i = 0; i < fft_n; ++i) {
      const float w = window[i];
      accum[start + i] += frame_buf[i] * w;
      win_sq_sum[start + i] += w * w;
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
    const auto c = spec.data[i];
    mag[i] = std::sqrt(c.real() * c.real() + c.imag() * c.imag());
  }
  return mag;
}

std::vector<float> ComputeSpectralFlux(const Spectrogram& spec,
                                       bool log_compress, float log_c) {
  if (spec.num_frames <= 0 || spec.num_bins <= 0) return {};
  std::vector<float> flux(static_cast<std::size_t>(spec.num_frames), 0.0f);
  std::vector<float> prev(static_cast<std::size_t>(spec.num_bins), 0.0f);

  for (int f = 0; f < spec.num_frames; ++f) {
    const std::size_t row =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(spec.num_bins);
    float sum = 0.0f;
    for (int b = 0; b < spec.num_bins; ++b) {
      const auto c = spec.data[row + static_cast<std::size_t>(b)];
      float m = std::sqrt(c.real() * c.real() + c.imag() * c.imag());
      if (log_compress) m = std::log1p(log_c * m);
      if (f > 0) {
        const float d = m - prev[static_cast<std::size_t>(b)];
        if (d > 0.0f) sum += d;
      }
      prev[static_cast<std::size_t>(b)] = m;
    }
    flux[static_cast<std::size_t>(f)] = sum;
  }
  return flux;
}

std::vector<float> ResampleLinear(const std::vector<float>& input, int src_sr,
                                  int dst_sr) {
  if (input.empty() || src_sr <= 0 || dst_sr <= 0) return {};
  if (src_sr == dst_sr) return input;

  const double ratio =
      static_cast<double>(src_sr) / static_cast<double>(dst_sr);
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
  const int ch_count = input.channels;
  const std::size_t ch_size = static_cast<std::size_t>(ch_count);
  const double step =
      static_cast<double>(input.sample_rate) / static_cast<double>(dst_sr);
  const std::size_t out_frames = std::max<std::size_t>(
      1, static_cast<std::size_t>(
             std::llround(static_cast<double>(in_frames) / step)));
  out.samples.assign(out_frames * ch_size, 0.0f);

  // Cutoff slightly below the lower Nyquist rate suppresses aliasing when
  // downsampling and spectral imaging when upsampling.
  const double cutoff =
      (dst_sr < input.sample_rate)
          ? (0.90 * static_cast<double>(dst_sr) /
             static_cast<double>(input.sample_rate))
          : 0.90;
  const double kernel_radius = static_cast<double>(kSincHalfTaps) / cutoff;
  const std::int64_t max_taps =
      static_cast<std::int64_t>(std::ceil(kernel_radius));
  const std::size_t taps_per_phase = static_cast<std::size_t>(2 * max_taps + 1);
  const std::size_t table_entries =
      static_cast<std::size_t>(kResamplePhases + 1) * taps_per_phase;

  std::array<float, 8> inline_acc{};
  std::vector<float> heap_acc;
  float* acc = inline_acc.data();
  if (ch_size > inline_acc.size()) {
    heap_acc.assign(ch_size, 0.0f);
    acc = heap_acc.data();
  }

  const std::int64_t in_frames_i = static_cast<std::int64_t>(in_frames);
  if (table_entries <= kMaxPolyphaseTableFloats) {
    const auto poly = GetCachedPolyphaseTable(
        input.sample_rate, dst_sr, cutoff, kernel_radius, max_taps,
        taps_per_phase, table_entries);
    const float* table_data = poly->weights.data();
    const float* in_data = input.samples.data();
    float* out_data = out.samples.data();

    if (ch_count == 1) {
      for (std::size_t i = 0; i < out_frames; ++i) {
        const double center = static_cast<double>(i) * step;
        const double c_floor = std::floor(center);
        const std::int64_t c_int = static_cast<std::int64_t>(c_floor);
        const double pf =
            (center - c_floor) * static_cast<double>(kResamplePhases);
        const int p0 = std::clamp(static_cast<int>(pf), 0, kResamplePhases - 1);
        const float alpha = static_cast<float>(pf - static_cast<double>(p0));
        const float one_minus_alpha = 1.0f - alpha;
        const float* row0 =
            table_data + static_cast<std::size_t>(p0) * taps_per_phase;
        const float* row1 = row0 + taps_per_phase;

        const std::int64_t k_start = std::max(-max_taps, -c_int);
        const std::int64_t k_end = std::min(max_taps, in_frames_i - 1 - c_int);
        const std::size_t t_start =
            static_cast<std::size_t>(k_start + max_taps);
        const std::size_t count = static_cast<std::size_t>(k_end - k_start + 1);
        const float* r0 = row0 + t_start;
        const float* r1 = row1 + t_start;
        const float* in_ptr =
            in_data + static_cast<std::size_t>(c_int + k_start);

        float acc0 = 0.0f;
        float wsum = 0.0f;
        if (alpha == 0.0f) {
          for (std::size_t t = 0; t < count; ++t) {
            const float w = r0[t];
            acc0 += in_ptr[t] * w;
            wsum += w;
          }
        } else {
          for (std::size_t t = 0; t < count; ++t) {
            const float w = r0[t] * one_minus_alpha + r1[t] * alpha;
            acc0 += in_ptr[t] * w;
            wsum += w;
          }
        }
        if (wsum > 1e-6f) {
          out_data[i] = acc0 / wsum;
        }
      }
      return out;
    }

    if (ch_count == 2) {
      for (std::size_t i = 0; i < out_frames; ++i) {
        const double center = static_cast<double>(i) * step;
        const double c_floor = std::floor(center);
        const std::int64_t c_int = static_cast<std::int64_t>(c_floor);
        const double pf =
            (center - c_floor) * static_cast<double>(kResamplePhases);
        const int p0 = std::clamp(static_cast<int>(pf), 0, kResamplePhases - 1);
        const float alpha = static_cast<float>(pf - static_cast<double>(p0));
        const float one_minus_alpha = 1.0f - alpha;
        const float* row0 =
            table_data + static_cast<std::size_t>(p0) * taps_per_phase;
        const float* row1 = row0 + taps_per_phase;

        const std::int64_t k_start = std::max(-max_taps, -c_int);
        const std::int64_t k_end = std::min(max_taps, in_frames_i - 1 - c_int);
        const std::size_t t_start =
            static_cast<std::size_t>(k_start + max_taps);
        const std::size_t count = static_cast<std::size_t>(k_end - k_start + 1);
        const float* r0 = row0 + t_start;
        const float* r1 = row1 + t_start;
        const float* in_ptr =
            in_data + static_cast<std::size_t>(c_int + k_start) * 2u;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float wsum = 0.0f;
        if (alpha == 0.0f) {
          for (std::size_t t = 0; t < count; ++t) {
            const float w = r0[t];
            acc0 += in_ptr[t * 2u] * w;
            acc1 += in_ptr[t * 2u + 1u] * w;
            wsum += w;
          }
        } else {
          for (std::size_t t = 0; t < count; ++t) {
            const float w = r0[t] * one_minus_alpha + r1[t] * alpha;
            acc0 += in_ptr[t * 2u] * w;
            acc1 += in_ptr[t * 2u + 1u] * w;
            wsum += w;
          }
        }
        if (wsum > 1e-6f) {
          const float inv_w = 1.0f / wsum;
          out_data[i * 2u] = acc0 * inv_w;
          out_data[i * 2u + 1u] = acc1 * inv_w;
        }
      }
      return out;
    }

    for (std::size_t i = 0; i < out_frames; ++i) {
      const double center = static_cast<double>(i) * step;
      const double c_floor = std::floor(center);
      const std::int64_t c_int = static_cast<std::int64_t>(c_floor);
      const double pf =
          (center - c_floor) * static_cast<double>(kResamplePhases);
      const int p0 = std::clamp(static_cast<int>(pf), 0, kResamplePhases - 1);
      const float alpha = static_cast<float>(pf - static_cast<double>(p0));
      const float one_minus_alpha = 1.0f - alpha;
      const float* row0 =
          table_data + static_cast<std::size_t>(p0) * taps_per_phase;
      const float* row1 = row0 + taps_per_phase;

      const std::int64_t k_start = std::max(-max_taps, -c_int);
      const std::int64_t k_end = std::min(max_taps, in_frames_i - 1 - c_int);
      const std::size_t t_start = static_cast<std::size_t>(k_start + max_taps);
      const std::size_t count = static_cast<std::size_t>(k_end - k_start + 1);
      const float* r0 = row0 + t_start;
      const float* r1 = row1 + t_start;
      const float* in_ptr =
          in_data + static_cast<std::size_t>(c_int + k_start) * ch_size;

      std::fill(acc, acc + ch_size, 0.0f);
      float wsum = 0.0f;
      for (std::size_t t = 0; t < count; ++t) {
        const float w = r0[t] * one_minus_alpha + r1[t] * alpha;
        const float* in_frame = in_ptr + t * ch_size;
        for (int ch = 0; ch < ch_count; ++ch) {
          acc[ch] += in_frame[ch] * w;
        }
        wsum += w;
      }
      if (wsum > 1e-6f) {
        const float inv_w = 1.0f / wsum;
        float* out_frame = out_data + i * ch_size;
        for (int ch = 0; ch < ch_count; ++ch) {
          out_frame[ch] = acc[ch] * inv_w;
        }
      }
    }
    return out;
  }

  // Fallback for extreme decimation ratios where a polyphase table is huge.
  for (std::size_t i = 0; i < out_frames; ++i) {
    const double center = static_cast<double>(i) * step;
    const std::int64_t c_int = static_cast<std::int64_t>(std::floor(center));
    const std::int64_t k_start = std::max(-max_taps, -c_int);
    const std::int64_t k_end = std::min(max_taps, in_frames_i - 1 - c_int);
    std::fill(acc, acc + ch_size, 0.0f);
    double wsum = 0.0;
    for (std::int64_t k = k_start; k <= k_end; ++k) {
      const std::int64_t idx = c_int + k;
      const double x = static_cast<double>(idx) - center;
      const double norm = x / kernel_radius;
      if (std::abs(norm) >= 1.0) continue;
      const double hann =
          0.5 * (1.0 + std::cos(std::numbers::pi_v<double> * norm));
      const float w = static_cast<float>(cutoff * Sinc(cutoff * x) * hann);
      const float* in_frame =
          input.samples.data() + static_cast<std::size_t>(idx) * ch_size;
      for (int ch = 0; ch < ch_count; ++ch) {
        acc[ch] += in_frame[ch] * w;
      }
      wsum += static_cast<double>(w);
    }
    if (wsum > 1e-12) {
      const float inv_w = static_cast<float>(1.0 / wsum);
      float* out_frame = out.samples.data() + i * ch_size;
      for (int ch = 0; ch < ch_count; ++ch) {
        out_frame[ch] = acc[ch] * inv_w;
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
