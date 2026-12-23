#ifndef OVT_CORE_SYNTH_H_
#define OVT_CORE_SYNTH_H_


#include <cstdint>
#include <string>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::core {

struct SynthNoteSpec {
  double start_sec = 0.0;
  double end_sec = 0.5;
  int midi_pitch = 60;
  float amplitude = 0.5f;
  int num_harmonics = 4;  // 1 produces a pure sine wave.
};

AudioBuffer SynthNotes(const std::vector<SynthNoteSpec>& notes,
                       int sample_rate = 44100,
                       double total_duration_sec = 0.0);

void AddDrumHit(AudioBuffer& buffer, double time_sec, const std::string& kind,
                float gain = 0.7f);

AudioBuffer AddWhiteNoiseSnr(const AudioBuffer& clean, double snr_db,
                             std::uint32_t seed = 42);

}  // namespace overtone::core

#endif  // OVT_CORE_SYNTH_H_
