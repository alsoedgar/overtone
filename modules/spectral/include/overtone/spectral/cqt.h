#ifndef OVT_SPECTRAL_CQT_H_
#define OVT_SPECTRAL_CQT_H_


#include <complex>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/core/types.h"

namespace overtone::spectral {

struct CqtConfig {
  int sample_rate = 22050;
  int hop_size = 256;
  int min_midi = 21;
  int num_semitones = 88;
  int bins_per_semitone = 3;
  // Drops kernel DFT bins below this fraction of each bin's peak magnitude.
  float sparsity_threshold = 0.005f;
  overtone::core::WindowType window_type = overtone::core::WindowType::kHann;
};

struct CqtSpectrogram {
  int sample_rate = 22050;
  int hop_size = 256;
  int min_midi = 21;
  int bins_per_semitone = 3;
  int num_frames = 0;
  int num_bins = 0;
  std::vector<float> frequencies_hz;
  // Row-major layout: [frame * num_bins + bin].
  std::vector<float> magnitudes;

  float mag(int frame, int bin) const {
    return magnitudes[static_cast<std::size_t>(frame) *
                          static_cast<std::size_t>(num_bins) +
                      static_cast<std::size_t>(bin)];
  }

  double FrameToSec(int frame) const {
    if (sample_rate <= 0) return 0.0;
    return static_cast<double>(frame) * static_cast<double>(hop_size) /
           static_cast<double>(sample_rate);
  }

  double BinToMidi(int bin) const {
    if (bins_per_semitone <= 0) return static_cast<double>(min_midi);
    return static_cast<double>(min_midi) +
           static_cast<double>(bin) / static_cast<double>(bins_per_semitone);
  }

  double BinToHz(int bin) const {
    return overtone::core::MidiToHz(BinToMidi(bin));
  }
};

struct SparseKernelEntry {
  int bin = 0;
  std::complex<float> weight = {0.0f, 0.0f};
};

// Precomputed sparse spectral CQT kernel bank using a single top-octave
// template combined with recursive 2x anti-aliased octave decimation.
class CqtKernelBank {
 public:
  explicit CqtKernelBank(const CqtConfig& config = {},
                         double frequency_scale = 1.0);

  const CqtConfig& config() const { return config_; }
  double frequency_scale() const { return frequency_scale_; }
  int num_bins() const { return num_bins_; }
  int bins_per_octave() const { return bins_per_octave_; }
  int fft_size() const { return fft_size_; }
  double q_factor() const { return q_factor_; }
  int num_octaves() const { return num_octaves_; }
  int anchor_bin() const { return anchor_bin_; }

  // Returns sparse weights K[m] = conj(FFT(g)[m]) / fft_size for a bin inside
  // the repeating octave template ([0, bins_per_octave_)).
  const std::vector<SparseKernelEntry>& OctaveKernel(int octave_bin) const;

  // Returns sparse weights for bins above anchor_bin() that sit between the
  // decimator passband limit and Nyquist, evaluated directly at octave 0.
  const std::vector<SparseKernelEntry>& HighKernel(int bin) const;

  // Computes the magnitude CQT spectrogram aligned to frame centers
  // t_f = f * hop_size / sample_rate. Resamples input if its sample rate
  // differs from config().sample_rate.
  CqtSpectrogram Compute(const overtone::core::AudioBuffer& audio) const;

  double BinToMidi(int bin) const;
  double BinToHz(int bin) const;

 private:
  void BuildKernels();
  std::vector<SparseKernelEntry> BuildSingleKernel(double freq_hz) const;

  CqtConfig config_;
  double frequency_scale_ = 1.0;
  int num_bins_ = 0;
  int bins_per_octave_ = 0;
  int anchor_bin_ = -1;
  int num_octaves_ = 0;
  int fft_size_ = 0;
  double q_factor_ = 0.0;
  std::vector<std::vector<SparseKernelEntry>> octave_kernels_;
  std::vector<std::vector<SparseKernelEntry>> high_kernels_;
};

CqtSpectrogram ComputeCqt(const overtone::core::AudioBuffer& audio,
                          const CqtConfig& config = {});

// Computes one CQT spectrogram per harmonic multiplier on a shared base pitch
// grid so output frames and bins align directly across harmonic channels.
std::vector<CqtSpectrogram> ComputeHarmonicCqt(
    const overtone::core::AudioBuffer& audio,
    const std::vector<float>& harmonics, const CqtConfig& config = {});

}  // namespace overtone::spectral

#endif  // OVT_SPECTRAL_CQT_H_
