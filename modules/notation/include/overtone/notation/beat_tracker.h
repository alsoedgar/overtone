#ifndef OVT_NOTATION_BEAT_TRACKER_H_
#define OVT_NOTATION_BEAT_TRACKER_H_

#include "overtone/core/types.h"

namespace overtone::notation {

struct BeatTrackerConfig {
  int fft_size = 1024;
  int hop_size = 256;
  double min_bpm = 60.0;
  double max_bpm = 200.0;
  double prior_bpm = 120.0;
  double prior_sigma_oct = 1.0;
  double alpha = 100.0;
  int beats_per_measure = 4;
};

// Dynamic-programming beat tracker (Ellis, 2007) over a normalized
// spectral-flux onset envelope with a log-Gaussian tempo prior.
overtone::core::BeatGrid TrackBeats(const overtone::core::AudioBuffer& audio,
                               const BeatTrackerConfig& config = {});

}  // namespace overtone::notation

#endif  // OVT_NOTATION_BEAT_TRACKER_H_
