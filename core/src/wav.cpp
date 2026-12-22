#include "overtone/core/wav.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace overtone::core {
namespace {

uint16_t ReadU16Le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadU32Le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

void WriteU16Le(std::ostream& out, uint16_t v) {
  const uint8_t b[2] = {static_cast<uint8_t>(v & 0xFFu),
                        static_cast<uint8_t>((v >> 8) & 0xFFu)};
  out.write(reinterpret_cast<const char*>(b), 2);
}

void WriteU32Le(std::ostream& out, uint32_t v) {
  const uint8_t b[4] = {static_cast<uint8_t>(v & 0xFFu),
                        static_cast<uint8_t>((v >> 8) & 0xFFu),
                        static_cast<uint8_t>((v >> 16) & 0xFFu),
                        static_cast<uint8_t>((v >> 24) & 0xFFu)};
  out.write(reinterpret_cast<const char*>(b), 4);
}

float ReadSample(const uint8_t* p, uint16_t format, uint16_t bits_per_sample) {
  if (format == 3 && bits_per_sample == 32) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(float));
    return v;
  }
  if (format == 1) {
    if (bits_per_sample == 8) {
      return (static_cast<float>(p[0]) - 128.0f) / 128.0f;
    }
    if (bits_per_sample == 16) {
      const int16_t s = static_cast<int16_t>(ReadU16Le(p));
      return static_cast<float>(s) / 32768.0f;
    }
    if (bits_per_sample == 24) {
      int32_t s = static_cast<int32_t>(p[0]) |
                  (static_cast<int32_t>(p[1]) << 8) |
                  (static_cast<int32_t>(p[2]) << 16);
      if (s & 0x00800000) s |= ~0x00FFFFFF;  // Sign-extend 24-bit integer.
      return static_cast<float>(s) / 8388608.0f;
    }
    if (bits_per_sample == 32) {
      const int32_t s = static_cast<int32_t>(ReadU32Le(p));
      return static_cast<float>(static_cast<double>(s) / 2147483648.0);
    }
  }
  throw std::runtime_error("Unsupported WAV sample format or bit depth");
}

}  // namespace

AudioBuffer ReadWav(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open WAV file for reading: " + path);
  }

  char riff[12];
  in.read(riff, 12);
  if (!in || std::memcmp(riff, "RIFF", 4) != 0 ||
      std::memcmp(riff + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Invalid RIFF/WAVE header: " + path);
  }

  bool has_fmt = false;
  bool has_data = false;
  uint16_t audio_format = 0;
  uint16_t channels = 0;
  uint32_t sample_rate = 0;
  uint16_t bits_per_sample = 0;
  std::vector<uint8_t> raw_data;

  while (in) {
    char chunk_header[8];
    in.read(chunk_header, 8);
    if (!in) break;
    const uint32_t chunk_size =
        ReadU32Le(reinterpret_cast<const uint8_t*>(chunk_header + 4));

    if (std::memcmp(chunk_header, "fmt ", 4) == 0) {
      if (chunk_size < 16) {
        throw std::runtime_error("Corrupt WAV fmt chunk");
      }
      std::vector<uint8_t> fmt(chunk_size);
      in.read(reinterpret_cast<char*>(fmt.data()), chunk_size);
      if (!in) {
        throw std::runtime_error("Truncated WAV fmt chunk");
      }
      audio_format = ReadU16Le(fmt.data());
      channels = ReadU16Le(fmt.data() + 2);
      sample_rate = ReadU32Le(fmt.data() + 4);
      bits_per_sample = ReadU16Le(fmt.data() + 14);
      // WAVE_FORMAT_EXTENSIBLE stores the base format code at SubFormat[0..1].
      if (audio_format == 0xFFFEu && chunk_size >= 40) {
        audio_format = ReadU16Le(fmt.data() + 24);
      }
      has_fmt = true;
    } else if (std::memcmp(chunk_header, "data", 4) == 0) {
      raw_data.resize(chunk_size);
      in.read(reinterpret_cast<char*>(raw_data.data()), chunk_size);
      if (!in) {
        throw std::runtime_error("Truncated WAV data chunk");
      }
      has_data = true;
    } else {
      in.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
    }

    if (chunk_size & 1u) {
      in.seekg(1, std::ios::cur);  // RIFF chunks are padded to even byte size.
    }
  }

  if (!has_fmt || !has_data) {
    throw std::runtime_error("WAV file missing fmt or data chunk: " + path);
  }
  if (channels == 0 || sample_rate == 0 || bits_per_sample == 0 ||
      (bits_per_sample % 8) != 0) {
    throw std::runtime_error("Invalid WAV audio parameters: " + path);
  }

  const std::size_t bytes_per_sample = static_cast<std::size_t>(bits_per_sample / 8);
  const std::size_t num_samples = raw_data.size() / bytes_per_sample;
  const std::size_t aligned_samples =
      (num_samples / static_cast<std::size_t>(channels)) *
      static_cast<std::size_t>(channels);

  AudioBuffer out;
  out.sample_rate = static_cast<int>(sample_rate);
  out.channels = static_cast<int>(channels);
  out.samples.resize(aligned_samples);

  for (std::size_t i = 0; i < aligned_samples; ++i) {
    out.samples[i] = ReadSample(raw_data.data() + i * bytes_per_sample,
                                audio_format, bits_per_sample);
  }
  return out;
}

void WriteWavPcm16(const std::string& path, const AudioBuffer& audio) {
  if (audio.channels <= 0 || audio.sample_rate <= 0) {
    throw std::invalid_argument("Invalid AudioBuffer for WriteWavPcm16");
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open WAV file for writing: " + path);
  }

  const uint16_t channels = static_cast<uint16_t>(audio.channels);
  const uint32_t sample_rate = static_cast<uint32_t>(audio.sample_rate);
  const uint16_t bits_per_sample = 16;
  const uint16_t block_align = static_cast<uint16_t>(channels * 2);
  const uint32_t byte_rate = sample_rate * block_align;
  const uint32_t data_size = static_cast<uint32_t>(audio.samples.size() * 2);

  out.write("RIFF", 4);
  WriteU32Le(out, 36 + data_size);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  WriteU32Le(out, 16);
  WriteU16Le(out, 1);
  WriteU16Le(out, channels);
  WriteU32Le(out, sample_rate);
  WriteU32Le(out, byte_rate);
  WriteU16Le(out, block_align);
  WriteU16Le(out, bits_per_sample);
  out.write("data", 4);
  WriteU32Le(out, data_size);

  for (float s : audio.samples) {
    const float clamped = std::clamp(s, -1.0f, 1.0f);
    const int scaled = static_cast<int>(std::lrintf(clamped * 32767.0f));
    const int16_t pcm = static_cast<int16_t>(std::clamp(scaled, -32768, 32767));
    WriteU16Le(out, static_cast<uint16_t>(pcm));
  }
  if (!out) {
    throw std::runtime_error("Error writing WAV PCM16 file: " + path);
  }
}

void WriteWavFloat32(const std::string& path, const AudioBuffer& audio) {
  if (audio.channels <= 0 || audio.sample_rate <= 0) {
    throw std::invalid_argument("Invalid AudioBuffer for WriteWavFloat32");
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open WAV file for writing: " + path);
  }

  const uint16_t channels = static_cast<uint16_t>(audio.channels);
  const uint32_t sample_rate = static_cast<uint32_t>(audio.sample_rate);
  const uint16_t bits_per_sample = 32;
  const uint16_t block_align = static_cast<uint16_t>(channels * 4);
  const uint32_t byte_rate = sample_rate * block_align;
  const uint32_t data_size = static_cast<uint32_t>(audio.samples.size() * 4);

  out.write("RIFF", 4);
  WriteU32Le(out, 36 + data_size);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  WriteU32Le(out, 16);
  WriteU16Le(out, 3);
  WriteU16Le(out, channels);
  WriteU32Le(out, sample_rate);
  WriteU32Le(out, byte_rate);
  WriteU16Le(out, block_align);
  WriteU16Le(out, bits_per_sample);
  out.write("data", 4);
  WriteU32Le(out, data_size);

  out.write(reinterpret_cast<const char*>(audio.samples.data()),
            static_cast<std::streamsize>(data_size));
  if (!out) {
    throw std::runtime_error("Error writing WAV float32 file: " + path);
  }
}

}  // namespace overtone::core
