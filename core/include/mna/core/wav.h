#ifndef MNA_CORE_WAV_H_
#define MNA_CORE_WAV_H_

#include "mna/core/types.h"

#include <string>

namespace mna::core {

// Reads PCM (8/16/24/32-bit int) or IEEE float32 WAV files.
AudioBuffer ReadWav(const std::string& path);

void WriteWavPcm16(const std::string& path, const AudioBuffer& audio);
void WriteWavFloat32(const std::string& path, const AudioBuffer& audio);

}  // namespace mna::core

#endif  // MNA_CORE_WAV_H_
