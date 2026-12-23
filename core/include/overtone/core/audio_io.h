#ifndef OVT_CORE_AUDIO_IO_H_
#define OVT_CORE_AUDIO_IO_H_


#include <cstddef>
#include <cstdint>
#include <string>

#include "overtone/core/types.h"

namespace overtone::core {

enum class AudioFormat {
  kUnknown,
  kWav,
  kFlac,
  kOgg,
  kOpus,
  kMp3,
  kM4a,
  kWebm,
};

const char* AudioFormatName(AudioFormat format);

struct AudioMetadata {
  AudioFormat format = AudioFormat::kUnknown;
  int sample_rate = 0;
  int channels = 0;
  std::uint64_t num_frames = 0;
  double duration_sec = 0.0;
  std::string codec_name;
};

struct DecodeOptions {
  int target_sample_rate = 0;  // 0 preserves the source sample rate.
  int target_channels = 0;     // 0 preserves source channels; 1 mixes to mono.
  std::size_t max_bytes = 512ULL * 1024ULL * 1024ULL;
  bool allow_ffmpeg = true;
  std::string ffmpeg_path = "ffmpeg";
  std::string ffprobe_path = "ffprobe";
};

class AudioDecoder {
 public:
  virtual ~AudioDecoder() = default;
  virtual std::string Name() const = 0;
  virtual bool CanDecode(AudioFormat format) const = 0;
  virtual AudioBuffer Decode(const std::string& path,
                             const DecodeOptions& options = {}) const = 0;
};

AudioFormat DetectAudioFormatFromBytes(const std::uint8_t* data,
                                       std::size_t size);

// Sniffs leading magic bytes and falls back to lowercase file extension.
AudioFormat DetectAudioFormat(const std::string& path);

bool IsFfmpegAvailable(const std::string& ffmpeg_path = "ffmpeg");

class WavDecoder final : public AudioDecoder {
 public:
  std::string Name() const override { return "wav"; }
  bool CanDecode(AudioFormat format) const override {
    return format == AudioFormat::kWav;
  }
  AudioBuffer Decode(const std::string& path,
                     const DecodeOptions& options = {}) const override;
};

class FfmpegDecoder final : public AudioDecoder {
 public:
  std::string Name() const override { return "ffmpeg"; }
  bool CanDecode(AudioFormat format) const override {
    return format != AudioFormat::kUnknown;
  }
  AudioBuffer Decode(const std::string& path,
                     const DecodeOptions& options = {}) const override;
};

// Reads WAV natively and falls back to ffmpeg for compressed formats when
// options.allow_ffmpeg is true.
AudioBuffer ReadAudio(const std::string& path,
                      const DecodeOptions& options = {});

// Writes WAV natively and falls back to ffmpeg for other extensions when
// allow_ffmpeg is true.
void WriteAudio(const std::string& path, const AudioBuffer& audio,
                bool allow_ffmpeg = true,
                const std::string& ffmpeg_path = "ffmpeg");

}  // namespace overtone::core

#endif  // OVT_CORE_AUDIO_IO_H_
