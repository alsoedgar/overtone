#ifndef OVT_CORE_DSP_H_
#define OVT_CORE_DSP_H_

#include "overtone/core/types.h"

#include <complex>
#include <cstddef>
#include <vector>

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

// In-place iterative radix-2 Cooley-Tukey FFT. Forward transform is unscaled;
// inverse transform divides by buf.size().
void FftInPlace(std::vector<std::complex<float>>& buf, bool inverse = false);

// Computes forward STFT using a periodic analysis window (mixes stereo to mono).
Spectrogram Stft(const AudioBuffer& input, int fft_size = 2048,
                 int hop_size = 512, WindowType window_type = WindowType::kHann);

// Inverse STFT using squared-window overlap-add normalization for COLA accuracy.
AudioBuffer Istft(const Spectrogram& spec, int expected_num_frames = -1,
                  WindowType window_type = WindowType::kHann);

std::vector<float> ComputeMagnitudeSpectrogram(const Spectrogram& spec);

// Half-wave rectified spectral flux onset novelty curve (length == num_frames).
std::vector<float> ComputeSpectralFlux(const Spectrogram& spec,
                                       bool log_compress = true,
                                       float log_c = 10.0f);

std::vector<float> ResampleLinear(const std::vector<float>& input, int src_sr,
                                  int dst_sr);

// Applies windowed-sinc low-pass filtering when downsampling to avoid aliasing.
AudioBuffer ResampleAudio(const AudioBuffer& input, int dst_sr);

// Mutates scratch via std::nth_element to return the median in linear time.
float ComputeMedian(std::vector<float>& scratch);

}  // namespace overtone::core

#endif  // OVT_CORE_DSP_H_
