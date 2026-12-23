#ifndef OVT_CORE_WAV_H_
#define OVT_CORE_WAV_H_


#include <cstddef>
#include <cstdint>
#include <istream>
#include <string>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::core {

struct WavHeader {
  std::uint16_t audio_format = 0;     // 1 = PCM, 3 = IEEE float.
  std::uint16_t channels = 0;
  std::uint32_t sample_rate = 0;
  std::uint16_t bits_per_sample = 0;
  std::uint16_t block_align = 0;
  std::uint32_t data_size = 0;        // 0xFFFFFFFF indicates unknown length.
  std::uint64_t data_offset = 0;      // Byte offset of data payload in stream.
};

// Parses RIFF/WAVE chunks forward-only (safe on non-seekable streams) and
// leaves |in| positioned at the first byte of the data payload. Pass 0 for
// |stream_size_or_zero| when the total stream length is unknown.
WavHeader ParseWavHeader(std::istream& in,
                         std::uint64_t stream_size_or_zero = 0);

// Decodes packed PCM (8/16/24/32-bit int) or IEEE float32 samples to float.
void DecodeWavSamples(const std::uint8_t* src, std::size_t sample_count,
                      std::uint16_t audio_format, std::uint16_t bits_per_sample,
                      float* dst);

// Reads PCM (8/16/24/32-bit int) or IEEE float32 WAV files.
AudioBuffer ReadWav(const std::string& path);

// Encodes an AudioBuffer as a RIFF/WAVE PCM16 byte vector, truncating trailing
// unaligned samples and mapping non-finite samples to 0.0f.
std::vector<std::uint8_t> EncodeWavPcm16(const AudioBuffer& audio);

// Exact size of EncodeWavPcm16, including its RIFF header.
std::size_t WavPcm16Size(const AudioBuffer& audio);

// Encodes only [offset, offset + length) of the full file. Offsets are in
// bytes and may split a sample. Throws if the range is outside the file.
std::vector<std::uint8_t> EncodeWavPcm16Range(const AudioBuffer& audio,
                                             std::size_t offset,
                                             std::size_t length);

void WriteWavPcm16(const std::string& path, const AudioBuffer& audio);
void WriteWavFloat32(const std::string& path, const AudioBuffer& audio);

}  // namespace overtone::core

#endif  // OVT_CORE_WAV_H_
