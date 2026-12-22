#ifndef MNA_CORE_SYNTH_H_
#define MNA_CORE_SYNTH_H_

#include "mna/core/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mna::core {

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

}  // namespace mna::core

#endif  // MNA_CORE_SYNTH_H_
