#include "overtone/core/wav.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace overtone::core {
namespace {

constexpr std::uint32_t kUnknownDataSize = 0xFFFFFFFFu;
constexpr std::uint32_t kMaxFmtChunkBytes = 65536u;
constexpr std::uint64_t kMaxWavDataBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint16_t kFormatPcm = 1u;
constexpr std::uint16_t kFormatIeeeFloat = 3u;
constexpr std::uint16_t kFormatExtensible = 0xFFFEu;

// KSDATAFORMAT_SUBTYPE_PCM and KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.
constexpr std::array<std::uint8_t, 16> kSubFormatPcm = {
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
};
constexpr std::array<std::uint8_t, 16> kSubFormatIeeeFloat = {
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
};

std::uint16_t ReadU16Le(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0]) |
         (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t ReadU32Le(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) |
         (static_cast<std::uint32_t>(p[3]) << 24);
}

void StoreU16Le(std::uint8_t* dst, std::uint16_t v) {
  dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
  dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

void StoreU32Le(std::uint8_t* dst, std::uint32_t v) {
  dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
  dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
  dst[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
  dst[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}

void WriteU16Le(std::ostream& out, std::uint16_t v) {
  const std::uint8_t b[2] = {static_cast<std::uint8_t>(v & 0xFFu),
                             static_cast<std::uint8_t>((v >> 8) & 0xFFu)};
  out.write(reinterpret_cast<const char*>(b), 2);
}

void WriteU32Le(std::ostream& out, std::uint32_t v) {
  const std::uint8_t b[4] = {static_cast<std::uint8_t>(v & 0xFFu),
                             static_cast<std::uint8_t>((v >> 8) & 0xFFu),
                             static_cast<std::uint8_t>((v >> 16) & 0xFFu),
                             static_cast<std::uint8_t>((v >> 24) & 0xFFu)};
  out.write(reinterpret_cast<const char*>(b), 4);
}

void SkipStreamBytes(std::istream& in, std::uint64_t count) {
  std::array<char, 4096> scratch{};
  std::uint64_t remaining = count;
  while (remaining > 0) {
    const std::size_t to_read = static_cast<std::size_t>(
        std::min<std::uint64_t>(remaining, scratch.size()));
    in.read(scratch.data(), static_cast<std::streamsize>(to_read));
    if (!in) {
      throw std::runtime_error("Truncated WAV stream while skipping chunk");
    }
    remaining -= to_read;
  }
}

void ParseFmtChunk(const std::vector<std::uint8_t>& fmt, WavHeader& header) {
  if (fmt.size() < 16) {
    throw std::runtime_error("Corrupt WAV fmt chunk");
  }
  std::uint16_t audio_format = ReadU16Le(fmt.data());
  const std::uint16_t channels = ReadU16Le(fmt.data() + 2);
  const std::uint32_t sample_rate = ReadU32Le(fmt.data() + 4);
  const std::uint16_t block_align = ReadU16Le(fmt.data() + 12);
  const std::uint16_t bits_per_sample = ReadU16Le(fmt.data() + 14);

  if (audio_format == kFormatExtensible) {
    if (fmt.size() < 40) {
      throw std::runtime_error("Truncated WAVE_FORMAT_EXTENSIBLE fmt chunk");
    }
    const std::uint16_t cb_size = ReadU16Le(fmt.data() + 16);
    if (cb_size < 22) {
      throw std::runtime_error("Invalid WAVE_FORMAT_EXTENSIBLE extension size");
    }
    const std::uint16_t valid_bits = ReadU16Le(fmt.data() + 18);
    if (valid_bits != 0 && valid_bits > bits_per_sample) {
      throw std::runtime_error(
          "Invalid WAVE_FORMAT_EXTENSIBLE valid bit depth");
    }
    const std::uint8_t* subformat = fmt.data() + 24;
    if (std::memcmp(subformat, kSubFormatPcm.data(), kSubFormatPcm.size()) ==
        0) {
      audio_format = kFormatPcm;
    } else if (std::memcmp(subformat, kSubFormatIeeeFloat.data(),
                           kSubFormatIeeeFloat.size()) == 0) {
      audio_format = kFormatIeeeFloat;
    } else {
      throw std::runtime_error(
          "Unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID");
    }
  }

  if (channels == 0 || sample_rate == 0 || bits_per_sample == 0 ||
      (bits_per_sample % 8) != 0) {
    throw std::runtime_error("Invalid WAV audio parameters");
  }

  const bool supported =
      (audio_format == kFormatPcm &&
       (bits_per_sample == 8 || bits_per_sample == 16 ||
        bits_per_sample == 24 || bits_per_sample == 32)) ||
      (audio_format == kFormatIeeeFloat && bits_per_sample == 32);
  if (!supported) {
    throw std::runtime_error("Unsupported WAV sample format or bit depth");
  }

  const std::uint32_t expected_block_align =
      static_cast<std::uint32_t>(channels) *
      static_cast<std::uint32_t>(bits_per_sample / 8);
  if (expected_block_align == 0 ||
      expected_block_align > std::numeric_limits<std::uint16_t>::max()) {
    throw std::runtime_error("WAV block_align exceeds 16-bit range");
  }
  if (block_align == 0) {
    throw std::runtime_error("WAV block_align must be positive");
  }
  if (block_align != expected_block_align) {
    throw std::runtime_error("Invalid WAV block_align in fmt chunk");
  }

  header.audio_format = audio_format;
  header.channels = channels;
  header.sample_rate = sample_rate;
  header.bits_per_sample = bits_per_sample;
  header.block_align = static_cast<std::uint16_t>(expected_block_align);
}

void ValidateRemaining(std::uint64_t pos, std::uint64_t chunk_size,
                       std::uint64_t stream_size, const char* context) {
  if (stream_size == 0) return;
  if (pos > stream_size || chunk_size > stream_size - pos) {
    throw std::runtime_error(context);
  }
}

void ValidateWriteParams(const AudioBuffer& audio,
                         std::uint16_t bytes_per_sample,
                         const char* func_name) {
  if (audio.channels <= 0 || audio.channels > 65535 || audio.sample_rate <= 0) {
    throw std::invalid_argument(std::string("Invalid AudioBuffer for ") +
                                func_name);
  }
  const std::uint64_t block_align =
      static_cast<std::uint64_t>(audio.channels) * bytes_per_sample;
  if (block_align > std::numeric_limits<std::uint16_t>::max()) {
    throw std::overflow_error(std::string("WAV block_align overflow in ") +
                              func_name);
  }
  const std::uint64_t byte_rate =
      static_cast<std::uint64_t>(audio.sample_rate) * block_align;
  if (byte_rate > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error(std::string("WAV byte_rate overflow in ") +
                              func_name);
  }
  const std::uint64_t max_samples =
      (static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) -
       36ULL) /
      bytes_per_sample;
  if (static_cast<std::uint64_t>(audio.samples.size()) > max_samples) {
    throw std::overflow_error(std::string("WAV data size exceeds uint32 in ") +
                              func_name);
  }
}

constexpr std::size_t kPcmHeaderBytes = 44;

std::size_t Pcm16Size(const AudioBuffer& audio, const char* func_name) {
  ValidateWriteParams(audio, 2, func_name);
  const auto channels = static_cast<std::size_t>(audio.channels);
  const auto samples = audio.samples.size() / channels * channels;
  const auto available = std::numeric_limits<std::size_t>::max() -
                         kPcmHeaderBytes;
  if (samples > available / 2u) {
    throw std::overflow_error("WAV byte count overflow");
  }
  return kPcmHeaderBytes + samples * 2u;
}

void WritePcm16Header(const AudioBuffer& audio, std::uint32_t data_size,
                      std::uint8_t header[kPcmHeaderBytes]) {
  const std::uint16_t channels = static_cast<std::uint16_t>(audio.channels);
  const std::uint32_t sample_rate =
      static_cast<std::uint32_t>(audio.sample_rate);
  const std::uint16_t bits_per_sample = 16;
  const std::uint16_t block_align = static_cast<std::uint16_t>(channels * 2u);
  const std::uint32_t byte_rate = sample_rate * block_align;

  std::memcpy(header + 0, "RIFF", 4);
  StoreU32Le(header + 4, 36u + data_size);
  std::memcpy(header + 8, "WAVE", 4);
  std::memcpy(header + 12, "fmt ", 4);
  StoreU32Le(header + 16, 16u);
  StoreU16Le(header + 20, kFormatPcm);
  StoreU16Le(header + 22, channels);
  StoreU32Le(header + 24, sample_rate);
  StoreU32Le(header + 28, byte_rate);
  StoreU16Le(header + 32, block_align);
  StoreU16Le(header + 34, bits_per_sample);
  std::memcpy(header + 36, "data", 4);
  StoreU32Le(header + 40, data_size);
}

std::uint16_t Pcm16Bits(float sample) {
  const float clean = std::isfinite(sample) ? sample : 0.0f;
  const float clamped = std::clamp(clean, -1.0f, 1.0f);
  return static_cast<std::uint16_t>(std::llrintf(clamped * 32767.0f));
}

void EncodePcm16Samples(const float* samples, std::size_t count,
                        std::uint8_t* dst) {
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint16_t bits = Pcm16Bits(samples[i]);
    dst[i * 2u] = static_cast<std::uint8_t>(bits & 0xFFu);
    dst[i * 2u + 1u] = static_cast<std::uint8_t>((bits >> 8) & 0xFFu);
  }
}

std::vector<std::uint8_t> EncodePcm16Bytes(const AudioBuffer& audio,
                                           std::size_t total,
                                           std::size_t offset,
                                           std::size_t length) {
  if (offset > total || length > total - offset) {
    throw std::out_of_range("PCM16 byte range outside WAV file");
  }
  if (length == 0) {
    return {};
  }
  std::vector<std::uint8_t> out(length);
  std::uint8_t* dst = out.data();
  std::size_t pos = 0;
  if (offset < kPcmHeaderBytes) {
    std::array<std::uint8_t, kPcmHeaderBytes> header{};
    const auto size = static_cast<std::uint32_t>(total - kPcmHeaderBytes);
    WritePcm16Header(audio, size, header.data());
    const std::size_t copy_n = std::min(length, kPcmHeaderBytes - offset);
    std::memcpy(dst, header.data() + offset, copy_n);
    pos += copy_n;
    if (pos == length) {
      return out;
    }
    offset = kPcmHeaderBytes;
  }

  // A range may begin on a high byte or end on a low byte. Keep the inner
  // loop over complete samples identical for full files and range reads.
  std::size_t i = (offset - kPcmHeaderBytes) / 2;
  if ((offset & 1u) != 0 && pos < length) {
    const auto high = Pcm16Bits(audio.samples[i++]) >> 8;
    dst[pos++] = static_cast<std::uint8_t>(high);
  }
  const std::size_t pairs = (length - pos) / 2;
  EncodePcm16Samples(audio.samples.data() + i, pairs, dst + pos);
  i += pairs;
  pos += pairs * 2u;
  if (pos < length) {
    dst[pos] = static_cast<std::uint8_t>(Pcm16Bits(audio.samples[i]) & 0xFFu);
  }
  return out;
}

}  // namespace

void DecodeWavSamples(const std::uint8_t* src, std::size_t sample_count,
                      std::uint16_t audio_format, std::uint16_t bits_per_sample,
                      float* dst) {
  if (sample_count == 0) return;
  if (audio_format == kFormatIeeeFloat && bits_per_sample == 32) {
    std::memcpy(dst, src, sample_count * sizeof(float));
    for (std::size_t i = 0; i < sample_count; ++i) {
      if (!std::isfinite(dst[i])) {
        throw std::runtime_error("Non-finite float32 sample in WAV input");
      }
    }
    return;
  }
  if (audio_format == kFormatPcm) {
    if (bits_per_sample == 8) {
      for (std::size_t i = 0; i < sample_count; ++i) {
        dst[i] = (static_cast<float>(src[i]) - 128.0f) / 128.0f;
      }
      return;
    }
    if (bits_per_sample == 16) {
      for (std::size_t i = 0; i < sample_count; ++i) {
        const std::int16_t s =
            static_cast<std::int16_t>(ReadU16Le(src + i * 2));
        dst[i] = static_cast<float>(s) / 32768.0f;
      }
      return;
    }
    if (bits_per_sample == 24) {
      for (std::size_t i = 0; i < sample_count; ++i) {
        const std::uint8_t* p = src + i * 3;
        std::int32_t s = static_cast<std::int32_t>(p[0]) |
                         (static_cast<std::int32_t>(p[1]) << 8) |
                         (static_cast<std::int32_t>(p[2]) << 16);
        if (s & 0x00800000) s |= ~0x00FFFFFF;  // Sign-extend 24-bit integer.
        dst[i] = static_cast<float>(s) / 8388608.0f;
      }
      return;
    }
    if (bits_per_sample == 32) {
      for (std::size_t i = 0; i < sample_count; ++i) {
        const std::int32_t s =
            static_cast<std::int32_t>(ReadU32Le(src + i * 4));
        dst[i] = static_cast<float>(static_cast<double>(s) / 2147483648.0);
      }
      return;
    }
  }
  throw std::runtime_error("Unsupported WAV sample format or bit depth");
}

WavHeader ParseWavHeader(std::istream& in, std::uint64_t stream_size_or_zero) {
  if (stream_size_or_zero != 0 && stream_size_or_zero < 12) {
    throw std::runtime_error("Truncated RIFF/WAVE header");
  }
  char riff[12];
  in.read(riff, 12);
  if (!in || std::memcmp(riff, "RIFF", 4) != 0 ||
      std::memcmp(riff + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Invalid RIFF/WAVE header");
  }

  std::uint64_t pos = 12;
  bool has_fmt = false;
  WavHeader header;

  while (in) {
    if (stream_size_or_zero != 0 && stream_size_or_zero - pos < 8) {
      break;
    }
    char chunk_header[8];
    in.read(chunk_header, 8);
    if (!in) break;
    pos += 8;

    const std::uint32_t chunk_size =
        ReadU32Le(reinterpret_cast<const std::uint8_t*>(chunk_header + 4));

    if (std::memcmp(chunk_header, "fmt ", 4) == 0) {
      if (chunk_size < 16 || chunk_size > kMaxFmtChunkBytes) {
        throw std::runtime_error("Invalid WAV fmt chunk size");
      }
      ValidateRemaining(pos, chunk_size, stream_size_or_zero,
                        "WAV fmt chunk exceeds stream length");
      std::vector<std::uint8_t> fmt(chunk_size);
      in.read(reinterpret_cast<char*>(fmt.data()),
              static_cast<std::streamsize>(chunk_size));
      if (!in) {
        throw std::runtime_error("Truncated WAV fmt chunk");
      }
      pos += chunk_size;
      ParseFmtChunk(fmt, header);
      has_fmt = true;
    } else if (std::memcmp(chunk_header, "data", 4) == 0) {
      if (!has_fmt) {
        throw std::runtime_error("WAV data chunk precedes fmt chunk");
      }
      if (chunk_size != kUnknownDataSize) {
        ValidateRemaining(pos, chunk_size, stream_size_or_zero,
                          "WAV data chunk exceeds stream length");
      }
      header.data_size = chunk_size;
      header.data_offset = pos;
      return header;
    } else {
      ValidateRemaining(pos, chunk_size, stream_size_or_zero,
                        "WAV chunk exceeds stream length");
      SkipStreamBytes(in, chunk_size);
      pos += chunk_size;
    }

    if ((chunk_size & 1u) != 0) {
      // RIFF chunks are padded to even byte boundaries.
      if (stream_size_or_zero == 0 || pos < stream_size_or_zero) {
        SkipStreamBytes(in, 1);
        pos += 1;
      }
    }
  }

  throw std::runtime_error("WAV stream missing fmt or data chunk");
}

AudioBuffer ReadWav(const std::string& path) {
  std::ifstream in(std::filesystem::path(path), std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open WAV file for reading: " + path);
  }

  in.seekg(0, std::ios::end);
  const std::streampos end_pos = in.tellg();
  if (end_pos < 0) {
    throw std::runtime_error("Failed to determine WAV file size: " + path);
  }
  const std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
  in.seekg(0, std::ios::beg);
  if (file_size < 12) {
    throw std::runtime_error("Invalid RIFF/WAVE header: " + path);
  }

  char riff[12];
  in.read(riff, 12);
  if (!in || std::memcmp(riff, "RIFF", 4) != 0 ||
      std::memcmp(riff + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Invalid RIFF/WAVE header: " + path);
  }

  std::uint64_t pos = 12;
  bool has_fmt = false;
  bool has_data = false;
  WavHeader header;
  std::vector<std::uint8_t> raw_data;

  while (in && file_size - pos >= 8) {
    char chunk_header[8];
    in.read(chunk_header, 8);
    if (!in) break;
    pos += 8;

    const std::uint32_t chunk_size =
        ReadU32Le(reinterpret_cast<const std::uint8_t*>(chunk_header + 4));

    if (std::memcmp(chunk_header, "fmt ", 4) == 0) {
      if (chunk_size < 16 || chunk_size > kMaxFmtChunkBytes) {
        throw std::runtime_error("Invalid WAV fmt chunk size: " + path);
      }
      ValidateRemaining(pos, chunk_size, file_size,
                        "WAV fmt chunk exceeds file size");
      std::vector<std::uint8_t> fmt(chunk_size);
      in.read(reinterpret_cast<char*>(fmt.data()),
              static_cast<std::streamsize>(chunk_size));
      if (!in) {
        throw std::runtime_error("Truncated WAV fmt chunk: " + path);
      }
      pos += chunk_size;
      ParseFmtChunk(fmt, header);
      has_fmt = true;
    } else if (std::memcmp(chunk_header, "data", 4) == 0) {
      if (!has_fmt) {
        throw std::runtime_error("WAV data chunk precedes fmt chunk: " + path);
      }
      const std::uint64_t remaining = file_size - pos;
      const std::uint64_t bytes_to_read =
          (chunk_size == kUnknownDataSize)
              ? remaining
              : static_cast<std::uint64_t>(chunk_size);
      ValidateRemaining(pos, bytes_to_read, file_size,
                        "WAV data chunk exceeds file size");
      if (bytes_to_read > kMaxWavDataBytes) {
        throw std::runtime_error("WAV data chunk exceeds maximum size limit: " +
                                 path);
      }
      raw_data.resize(static_cast<std::size_t>(bytes_to_read));
      if (bytes_to_read > 0) {
        in.read(reinterpret_cast<char*>(raw_data.data()),
                static_cast<std::streamsize>(bytes_to_read));
        if (!in) {
          throw std::runtime_error("Truncated WAV data chunk: " + path);
        }
      }
      pos += bytes_to_read;
      header.data_size = chunk_size;
      has_data = true;
      break;
    } else {
      ValidateRemaining(pos, chunk_size, file_size,
                        "WAV chunk exceeds file size");
      in.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
      if (!in) {
        throw std::runtime_error("Failed to skip WAV chunk: " + path);
      }
      pos += chunk_size;
    }

    if ((chunk_size & 1u) != 0 && pos < file_size) {
      in.seekg(1, std::ios::cur);
      if (!in) {
        throw std::runtime_error("Failed to skip WAV pad byte: " + path);
      }
      pos += 1;
    }
  }

  if (!has_fmt || !has_data) {
    throw std::runtime_error("WAV file missing fmt or data chunk: " + path);
  }

  const std::size_t bytes_per_sample =
      static_cast<std::size_t>(header.bits_per_sample / 8);
  const std::size_t num_samples = raw_data.size() / bytes_per_sample;
  const std::size_t channels = static_cast<std::size_t>(header.channels);
  const std::size_t aligned_samples = (num_samples / channels) * channels;

  AudioBuffer out;
  out.sample_rate = static_cast<int>(header.sample_rate);
  out.channels = static_cast<int>(header.channels);
  out.samples.resize(aligned_samples);
  DecodeWavSamples(raw_data.data(), aligned_samples, header.audio_format,
                   header.bits_per_sample, out.samples.data());
  return out;
}

std::vector<std::uint8_t> EncodeWavPcm16(const AudioBuffer& audio) {
  const auto total = WavPcm16Size(audio);
  return EncodePcm16Bytes(audio, total, 0, total);
}

std::size_t WavPcm16Size(const AudioBuffer& audio) {
  return Pcm16Size(audio, "EncodeWavPcm16");
}

std::vector<std::uint8_t> EncodeWavPcm16Range(const AudioBuffer& audio,
                                             std::size_t offset,
                                             std::size_t length) {
  return EncodePcm16Bytes(audio, WavPcm16Size(audio), offset, length);
}

void WriteWavPcm16(const std::string& path, const AudioBuffer& audio) {
  const auto total = Pcm16Size(audio, "WriteWavPcm16");
  const std::size_t data_bytes = total - kPcmHeaderBytes;
  const std::size_t aligned_samples = data_bytes / 2u;

  std::ofstream out(std::filesystem::path(path), std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open WAV file for writing: " + path);
  }
  std::array<std::uint8_t, kPcmHeaderBytes> header{};
  WritePcm16Header(audio, static_cast<std::uint32_t>(data_bytes),
                   header.data());
  out.write(reinterpret_cast<const char*>(header.data()),
            static_cast<std::streamsize>(header.size()));

  if (aligned_samples > 0 && out) {
    constexpr std::size_t kChunkSamples = 128u * 1024u;  // 256 KB PCM16 chunk.
    std::vector<std::uint8_t> chunk(
        std::min(aligned_samples, kChunkSamples) * 2u);
    std::size_t offset = 0;
    while (offset < aligned_samples && out) {
      const std::size_t count =
          std::min(kChunkSamples, aligned_samples - offset);
      EncodePcm16Samples(audio.samples.data() + offset, count, chunk.data());
      out.write(reinterpret_cast<const char*>(chunk.data()),
                static_cast<std::streamsize>(count * 2u));
      offset += count;
    }
  }
  if (!out) {
    throw std::runtime_error("Error writing WAV PCM16 file: " + path);
  }
}

void WriteWavFloat32(const std::string& path, const AudioBuffer& audio) {
  ValidateWriteParams(audio, 4, "WriteWavFloat32");
  if ((audio.samples.size() % static_cast<std::size_t>(audio.channels)) != 0) {
    throw std::invalid_argument(
        "Unaligned sample buffer in WriteWavFloat32");
  }
  std::ofstream out(std::filesystem::path(path), std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open WAV file for writing: " + path);
  }

  const std::uint16_t channels = static_cast<std::uint16_t>(audio.channels);
  const std::uint32_t sample_rate =
      static_cast<std::uint32_t>(audio.sample_rate);
  const std::uint16_t bits_per_sample = 32;
  const std::uint16_t block_align = static_cast<std::uint16_t>(channels * 4u);
  const std::uint32_t byte_rate = sample_rate * block_align;
  const std::uint32_t data_size =
      static_cast<std::uint32_t>(audio.samples.size() * 4u);

  out.write("RIFF", 4);
  WriteU32Le(out, 36u + data_size);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  WriteU32Le(out, 16u);
  WriteU16Le(out, kFormatIeeeFloat);
  WriteU16Le(out, channels);
  WriteU32Le(out, sample_rate);
  WriteU32Le(out, byte_rate);
  WriteU16Le(out, block_align);
  WriteU16Le(out, bits_per_sample);
  out.write("data", 4);
  WriteU32Le(out, data_size);

  std::array<float, 4096> chunk{};
  std::size_t offset = 0;
  while (offset < audio.samples.size()) {
    const std::size_t n = std::min(chunk.size(), audio.samples.size() - offset);
    for (std::size_t i = 0; i < n; ++i) {
      const float s = audio.samples[offset + i];
      chunk[i] = std::isfinite(s) ? s : 0.0f;
    }
    out.write(reinterpret_cast<const char*>(chunk.data()),
              static_cast<std::streamsize>(n * sizeof(float)));
    offset += n;
  }
  if (!out) {
    throw std::runtime_error("Error writing WAV float32 file: " + path);
  }
}

}  // namespace overtone::core
