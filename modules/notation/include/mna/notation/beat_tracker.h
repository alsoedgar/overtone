#ifndef MNA_NOTATION_BEAT_TRACKER_H_
#define MNA_NOTATION_BEAT_TRACKER_H_

#include "mna/core/types.h"

namespace mna::notation {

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
mna::core::BeatGrid TrackBeats(const mna::core::AudioBuffer& audio,
                               const BeatTrackerConfig& config = {});

}  // namespace mna::notation

#endif  // MNA_NOTATION_BEAT_TRACKER_H_
