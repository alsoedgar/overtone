#ifndef OVT_TRANSCRIPTION_ONSET_DETECTOR_H_
#define OVT_TRANSCRIPTION_ONSET_DETECTOR_H_


#include <vector>

#include "overtone/core/types.h"

namespace overtone::transcription {

struct OnsetConfig {
  int fft_size = 1024;
  int hop_size = 256;
  int median_window_frames = 15;
  float threshold_scale = 1.4f;
  float threshold_offset = 0.05f;
  double min_interval_sec = 0.05;
};

// Detects note onset timestamps (seconds) via half-wave rectified spectral
// flux, an adaptive moving-median threshold, local peak picking, and a
// minimum inter-onset refractory period.
std::vector<double> DetectOnsets(const overtone::core::AudioBuffer& audio,
                                 const OnsetConfig& config = {});

}  // namespace overtone::transcription

#endif  // OVT_TRANSCRIPTION_ONSET_DETECTOR_H_
