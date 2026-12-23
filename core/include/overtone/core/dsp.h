#ifndef OVT_CORE_DSP_H_
#define OVT_CORE_DSP_H_


#include <complex>
#include <cstddef>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::core {

enum class WindowType {
  kHann,
  kHamming,
  kBlackmanHarris,
  kRectangular,
};

bool IsPowerOfTwo(std::size_t n);
std::size_t NextPowerOfTwo(std::size_t n);

std::vector<float> MakeWindow(int size, WindowType type = WindowType::kHann,
                              bool periodic = true);

// Reusable radix-2 Cooley-Tukey FFT plan with precomputed bit-reversal indices
// and flat float SoA twiddle tables. Forward transforms are unscaled; inverse
// transforms divide by size().
class FftPlan {
 public:
  explicit FftPlan(std::size_t size);

  std::size_t size() const { return n_; }

  // Executes an in-place complex FFT on |buf| of length size().
  void Execute(std::complex<float>* buf, bool inverse = false) const;

  // Executes a real-to-complex FFT on |in| (length size()), writing
  // size() / 2 + 1 Hermitian bins to |out_bins|.
  void ExecuteReal(const float* in, std::complex<float>* out_bins) const;

  // Executes a complex-to-real inverse FFT on |in_bins|
  // (length size() / 2 + 1), writing size() real samples to |out|.
  void ExecuteInverseReal(const std::complex<float>* in_bins, float* out) const;

 private:
  void ExecuteSized(std::complex<float>* buf, std::size_t n,
                    bool inverse) const;

  std::size_t n_ = 0;
  std::vector<std::size_t> bit_rev_;
  // Twiddle tables for stages len = 8, 16, ..., n_ stored as contiguous halves
  // (stage len begins at offset len / 2 - 4). Shorter prefixes are reused for
  // half-size real FFTs.
  std::vector<float> tw_cos_;
  std::vector<float> tw_sin_;
  // Length n_ / 2 forward twiddles e^(-i * 2pi * k / n_) for real pack/unpack.
  std::vector<float> real_tw_cos_;
  std::vector<float> real_tw_sin_;
};

// In-place iterative radix-2 Cooley-Tukey FFT. Forward transform is unscaled;
// inverse transform divides by buf.size().
void FftInPlace(std::vector<std::complex<float>>& buf, bool inverse = false);

// Computes forward STFT using a periodic analysis window (mixes stereo to
// mono).
Spectrogram Stft(const AudioBuffer& input, int fft_size = 2048,
                 int hop_size = 512,
                 WindowType window_type = WindowType::kHann);

// Inverse STFT using squared-window overlap-add normalization for COLA
// accuracy.
AudioBuffer Istft(const Spectrogram& spec, int expected_num_frames = -1,
                  WindowType window_type = WindowType::kHann);

std::vector<float> ComputeMagnitudeSpectrogram(const Spectrogram& spec);

// Half-wave rectified spectral flux onset novelty curve (length == num_frames).
std::vector<float> ComputeSpectralFlux(const Spectrogram& spec,
                                       bool log_compress = true,
                                       float log_c = 10.0f);

std::vector<float> ResampleLinear(const std::vector<float>& input, int src_sr,
                                  int dst_sr);

// Applies polyphase windowed-sinc filtering for both downsampling and
// upsampling to suppress aliasing and imaging.
AudioBuffer ResampleAudio(const AudioBuffer& input, int dst_sr);

// Mutates scratch via std::nth_element to return the median in linear time.
float ComputeMedian(std::vector<float>& scratch);

}  // namespace overtone::core

#endif  // OVT_CORE_DSP_H_
