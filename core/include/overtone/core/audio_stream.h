#ifndef OVT_CORE_AUDIO_STREAM_H_
#define OVT_CORE_AUDIO_STREAM_H_


#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <istream>
#include <memory>
#include <string>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/core/wav.h"

namespace overtone::core {

// Lock-free single-producer, single-consumer ring buffer for interleaved float
// audio frames. Capacity is rounded up to the next power of two.
class AudioRingBuffer {
 public:
  AudioRingBuffer(std::size_t capacity_frames, int channels);

  AudioRingBuffer(const AudioRingBuffer&) = delete;
  AudioRingBuffer& operator=(const AudioRingBuffer&) = delete;

  std::size_t capacity() const { return capacity_; }
  int channels() const { return channels_; }

  std::size_t available_read() const;
  std::size_t available_write() const;
  std::uint64_t dropped_frames() const {
    return dropped_frames_.load(std::memory_order_relaxed);
  }

  // Producer only: writes up to frame_count frames without blocking or
  // allocating. Any overflow frames are counted in dropped_frames().
  std::size_t Write(const float* interleaved_frames, std::size_t frame_count);

  // Consumer only: reads and removes up to max_frames frames.
  std::size_t Read(float* out_interleaved_frames, std::size_t max_frames);

  // Consumer only: copies up to max_frames frames without advancing read_pos_.
  std::size_t Peek(float* out_interleaved_frames, std::size_t max_frames) const;

  // Consumer only: drops up to max_frames buffered frames.
  std::size_t Discard(std::size_t max_frames);

  // Resets indices and dropped frame counter. Caller must ensure producer and
  // consumer are quiescent.
  void Reset();

 private:
  static constexpr std::size_t kCacheLineBytes = 64;

  std::size_t capacity_ = 0;
  std::size_t mask_ = 0;
  int channels_ = 1;
  std::vector<float> buffer_;

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
  alignas(kCacheLineBytes) std::atomic<std::size_t> write_pos_{0};
  alignas(kCacheLineBytes) std::atomic<std::size_t> read_pos_{0};
  alignas(kCacheLineBytes) std::atomic<std::uint64_t> dropped_frames_{0};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
};

class AudioFrameSource {
 public:
  virtual ~AudioFrameSource() = default;
  virtual int sample_rate() const = 0;
  virtual int channels() const = 0;
  virtual std::size_t ReadFrames(float* out_interleaved,
                                 std::size_t max_frames) = 0;
  virtual bool eof() const = 0;
};

class BufferFrameSource final : public AudioFrameSource {
 public:
  explicit BufferFrameSource(const AudioBuffer& buffer);
  explicit BufferFrameSource(AudioBuffer&& buffer);

  int sample_rate() const override { return buffer_.sample_rate; }
  int channels() const override { return buffer_.channels; }
  std::size_t ReadFrames(float* out_interleaved,
                         std::size_t max_frames) override;
  bool eof() const override { return cursor_ >= total_frames_; }

 private:
  AudioBuffer buffer_;
  std::size_t total_frames_ = 0;
  std::size_t cursor_ = 0;
};

// Streams PCM (8/16/24/32-bit int) or IEEE float32 WAV audio from a file path
// or caller-owned input stream, including unknown-length (0xFFFFFFFF) streams.
class WavStreamFrameSource final : public AudioFrameSource {
 public:
  explicit WavStreamFrameSource(const std::string& path);
  explicit WavStreamFrameSource(std::istream& stream,
                                std::uint64_t stream_size_or_zero = 0);

  WavStreamFrameSource(const WavStreamFrameSource&) = delete;
  WavStreamFrameSource& operator=(const WavStreamFrameSource&) = delete;

  int sample_rate() const override {
    return static_cast<int>(header_.sample_rate);
  }
  int channels() const override { return static_cast<int>(header_.channels); }
  bool has_known_length() const { return has_known_length_; }
  std::uint64_t total_frames() const { return total_frames_; }

  std::size_t ReadFrames(float* out_interleaved,
                         std::size_t max_frames) override;
  bool eof() const override { return eof_; }

 private:
  void InitFromStream(std::istream& stream, std::uint64_t stream_size_or_zero);

  std::unique_ptr<std::ifstream> owned_stream_;
  std::istream* stream_ = nullptr;
  WavHeader header_{};
  bool has_known_length_ = false;
  std::uint64_t total_frames_ = 0;
  std::uint64_t bytes_remaining_ = 0;
  bool eof_ = false;
  std::vector<std::uint8_t> scratch_;
};

class RingBufferFrameSource final : public AudioFrameSource {
 public:
  RingBufferFrameSource(AudioRingBuffer& ring, int sample_rate);

  int sample_rate() const override { return sample_rate_; }
  int channels() const override { return ring_.channels(); }

  void set_eof(bool ended) {
    end_of_stream_.store(ended, std::memory_order_release);
  }

  std::size_t ReadFrames(float* out_interleaved,
                         std::size_t max_frames) override;
  bool eof() const override;

 private:
  AudioRingBuffer& ring_;
  int sample_rate_ = 0;
  std::atomic<bool> end_of_stream_{false};
};

// Overlap-retain sliding window reader backed by an AudioFrameSource.
class WindowedFrameReader {
 public:
  WindowedFrameReader(AudioFrameSource& source, std::size_t window_frames,
                      std::size_t hop_frames);

  std::size_t window_frames() const { return window_frames_; }
  std::size_t hop_frames() const { return hop_frames_; }
  int channels() const { return channels_; }

  // Writes window_frames() interleaved frames (zero-padded on the trailing
  // partial window) to |out_window_interleaved|. Returns false when no new
  // frames are available from the underlying source.
  bool ReadNext(float* out_window_interleaved,
                std::size_t* valid_frames_out = nullptr);

  // Clears retained overlap history without rewinding the underlying source.
  void Reset();

 private:
  AudioFrameSource& source_;
  std::size_t window_frames_ = 0;
  std::size_t hop_frames_ = 0;
  int channels_ = 1;
  bool started_ = false;
  std::size_t prev_valid_ = 0;
  std::vector<float> history_;
};

}  // namespace overtone::core

#endif  // OVT_CORE_AUDIO_STREAM_H_
