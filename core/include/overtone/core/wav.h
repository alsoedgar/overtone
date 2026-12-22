#ifndef OVT_CORE_WAV_H_
#define OVT_CORE_WAV_H_

#include "overtone/core/types.h"

#include <string>

namespace overtone::core {

// Reads PCM (8/16/24/32-bit int) or IEEE float32 WAV files.
AudioBuffer ReadWav(const std::string& path);

void WriteWavPcm16(const std::string& path, const AudioBuffer& audio);
void WriteWavFloat32(const std::string& path, const AudioBuffer& audio);

}  // namespace overtone::core

#endif  // OVT_CORE_WAV_H_
