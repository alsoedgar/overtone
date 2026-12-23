#include "overtone/core/audio_stream.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include "overtone/core/dsp.h"

namespace overtone::core {
namespace {

constexpr std::uint32_t kUnknownDataSize = 0xFFFFFFFFu;
constexpr std::size_t kStreamScratchFrames = 4096;

}  // namespace

AudioRingBuffer::AudioRingBuffer(std::size_t capacity_frames, int channels)
    : capacity_(NextPowerOfTwo(capacity_frames)),
      mask_(capacity_ - 1),
      channels_(channels) {
  if (capacity_frames == 0 || channels <= 0) {
    throw std::invalid_argument(
        "AudioRingBuffer requires positive capacity_frames and channels");
  }
  buffer_.assign(capacity_ * static_cast<std::size_t>(channels_), 0.0f);
}

std::size_t AudioRingBuffer::available_read() const {
  const std::size_t w = write_pos_.load(std::memory_order_acquire);
  const std::size_t r = read_pos_.load(std::memory_order_acquire);
  return std::min(w - r, capacity_);
}

std::size_t AudioRingBuffer::available_write() const {
  return capacity_ - available_read();
}

std::size_t AudioRingBuffer::Write(const float* interleaved_frames,
                                   std::size_t frame_count) {
  if (frame_count == 0) return 0;
  const std::size_t w = write_pos_.load(std::memory_order_relaxed);
  const std::size_t r = read_pos_.load(std::memory_order_acquire);
  const std::size_t avail = capacity_ - (w - r);
  const std::size_t to_write = std::min(frame_count, avail);
  if (to_write < frame_count) {
    dropped_frames_.fetch_add(
        static_cast<std::uint64_t>(frame_count - to_write),
        std::memory_order_relaxed);
  }
  if (to_write == 0) return 0;

  const std::size_t ch = static_cast<std::size_t>(channels_);
  const std::size_t start = w & mask_;
  const std::size_t first = std::min(to_write, capacity_ - start);
  const std::size_t second = to_write - first;

  std::memcpy(buffer_.data() + start * ch, interleaved_frames,
              first * ch * sizeof(float));
  if (second > 0) {
    std::memcpy(buffer_.data(), interleaved_frames + first * ch,
                second * ch * sizeof(float));
  }

  write_pos_.store(w + to_write, std::memory_order_release);
  return to_write;
}

std::size_t AudioRingBuffer::Peek(float* out_interleaved_frames,
                                  std::size_t max_frames) const {
  if (max_frames == 0) return 0;
  const std::size_t w = write_pos_.load(std::memory_order_acquire);
  const std::size_t r = read_pos_.load(std::memory_order_relaxed);
  const std::size_t avail = w - r;
  const std::size_t to_read = std::min(max_frames, avail);
  if (to_read == 0) return 0;

  const std::size_t ch = static_cast<std::size_t>(channels_);
  const std::size_t start = r & mask_;
  const std::size_t first = std::min(to_read, capacity_ - start);
  const std::size_t second = to_read - first;

  std::memcpy(out_interleaved_frames, buffer_.data() + start * ch,
              first * ch * sizeof(float));
  if (second > 0) {
    std::memcpy(out_interleaved_frames + first * ch, buffer_.data(),
                second * ch * sizeof(float));
  }
  return to_read;
}

std::size_t AudioRingBuffer::Read(float* out_interleaved_frames,
                                  std::size_t max_frames) {
  if (max_frames == 0) return 0;
  const std::size_t r = read_pos_.load(std::memory_order_relaxed);
  const std::size_t got = Peek(out_interleaved_frames, max_frames);
  if (got > 0) {
    read_pos_.store(r + got, std::memory_order_release);
  }
  return got;
}

std::size_t AudioRingBuffer::Discard(std::size_t max_frames) {
  if (max_frames == 0) return 0;
  const std::size_t w = write_pos_.load(std::memory_order_acquire);
  const std::size_t r = read_pos_.load(std::memory_order_relaxed);
  const std::size_t avail = w - r;
  const std::size_t drop = std::min(max_frames, avail);
  if (drop > 0) {
    read_pos_.store(r + drop, std::memory_order_release);
  }
  return drop;
}

void AudioRingBuffer::Reset() {
  write_pos_.store(0, std::memory_order_release);
  read_pos_.store(0, std::memory_order_release);
  dropped_frames_.store(0, std::memory_order_release);
}

BufferFrameSource::BufferFrameSource(const AudioBuffer& buffer)
    : buffer_(buffer), total_frames_(buffer_.num_frames()) {}

BufferFrameSource::BufferFrameSource(AudioBuffer&& buffer)
    : buffer_(std::move(buffer)), total_frames_(buffer_.num_frames()) {}

std::size_t BufferFrameSource::ReadFrames(float* out_interleaved,
                                          std::size_t max_frames) {
  if (max_frames == 0 || cursor_ >= total_frames_ || buffer_.channels <= 0) {
    return 0;
  }
  const std::size_t to_read = std::min(max_frames, total_frames_ - cursor_);
  const std::size_t ch = static_cast<std::size_t>(buffer_.channels);
  std::memcpy(out_interleaved, buffer_.samples.data() + cursor_ * ch,
              to_read * ch * sizeof(float));
  cursor_ += to_read;
  return to_read;
}

WavStreamFrameSource::WavStreamFrameSource(const std::string& path)
    : owned_stream_(std::make_unique<std::ifstream>(std::filesystem::path(path),
                                                    std::ios::binary)) {
  if (!owned_stream_ || !(*owned_stream_)) {
    throw std::runtime_error("Failed to open WAV stream file: " + path);
  }
  owned_stream_->seekg(0, std::ios::end);
  const std::streampos end_pos = owned_stream_->tellg();
  std::uint64_t size = 0;
  if (end_pos >= 0) {
    size = static_cast<std::uint64_t>(end_pos);
    owned_stream_->seekg(0, std::ios::beg);
  } else {
    owned_stream_->clear();
  }
  InitFromStream(*owned_stream_, size);
}

WavStreamFrameSource::WavStreamFrameSource(std::istream& stream,
                                           std::uint64_t stream_size_or_zero) {
  InitFromStream(stream, stream_size_or_zero);
}

void WavStreamFrameSource::InitFromStream(std::istream& stream,
                                          std::uint64_t stream_size_or_zero) {
  stream_ = &stream;
  header_ = ParseWavHeader(*stream_, stream_size_or_zero);
  if (header_.data_size == kUnknownDataSize) {
    has_known_length_ = false;
    total_frames_ = 0;
    bytes_remaining_ = 0;
    eof_ = false;
  } else {
    has_known_length_ = true;
    bytes_remaining_ = header_.data_size;
    total_frames_ = header_.data_size / header_.block_align;
    eof_ = (total_frames_ == 0);
  }
  scratch_.resize(kStreamScratchFrames *
                  static_cast<std::size_t>(header_.block_align));
}

std::size_t WavStreamFrameSource::ReadFrames(float* out_interleaved,
                                             std::size_t max_frames) {
  if (eof_ || max_frames == 0) return 0;

  const std::size_t block_align = static_cast<std::size_t>(header_.block_align);
  const std::size_t ch = static_cast<std::size_t>(header_.channels);
  const std::size_t chunk_cap_frames = scratch_.size() / block_align;
  std::size_t frames_read = 0;

  while (frames_read < max_frames) {
    std::size_t batch_frames =
        std::min(max_frames - frames_read, chunk_cap_frames);
    if (has_known_length_) {
      const std::uint64_t avail_frames = bytes_remaining_ / block_align;
      if (avail_frames == 0) {
        eof_ = true;
        break;
      }
      batch_frames = std::min<std::size_t>(
          batch_frames, static_cast<std::size_t>(avail_frames));
    }

    const std::size_t request_bytes = batch_frames * block_align;
    stream_->read(reinterpret_cast<char*>(scratch_.data()),
                  static_cast<std::streamsize>(request_bytes));
    const std::size_t got_bytes = static_cast<std::size_t>(stream_->gcount());
    if (got_bytes == 0) {
      eof_ = true;
      break;
    }

    const std::size_t got_frames = got_bytes / block_align;
    if (has_known_length_) {
      bytes_remaining_ -= std::min<std::uint64_t>(bytes_remaining_, got_bytes);
      if (bytes_remaining_ < block_align) {
        eof_ = true;
      }
    }
    if (got_frames > 0) {
      DecodeWavSamples(scratch_.data(), got_frames * ch, header_.audio_format,
                       header_.bits_per_sample,
                       out_interleaved + frames_read * ch);
      frames_read += got_frames;
    }
    if (got_bytes < request_bytes) {
      if (stream_->eof() || stream_->bad()) {
        eof_ = true;
      }
      break;
    }
  }
  return frames_read;
}

RingBufferFrameSource::RingBufferFrameSource(AudioRingBuffer& ring,
                                             int sample_rate)
    : ring_(ring), sample_rate_(sample_rate) {
  if (sample_rate <= 0) {
    throw std::invalid_argument(
        "RingBufferFrameSource requires positive sample_rate");
  }
}

std::size_t RingBufferFrameSource::ReadFrames(float* out_interleaved,
                                              std::size_t max_frames) {
  return ring_.Read(out_interleaved, max_frames);
}

bool RingBufferFrameSource::eof() const {
  return end_of_stream_.load(std::memory_order_acquire) &&
         ring_.available_read() == 0;
}

WindowedFrameReader::WindowedFrameReader(AudioFrameSource& source,
                                         std::size_t window_frames,
                                         std::size_t hop_frames)
    : source_(source),
      window_frames_(window_frames),
      hop_frames_(hop_frames),
      channels_(source.channels()) {
  if (window_frames_ == 0 || hop_frames_ == 0 || channels_ <= 0) {
    throw std::invalid_argument(
        "WindowedFrameReader requires positive window_frames, hop_frames, and "
        "channels");
  }
  history_.assign(window_frames_ * static_cast<std::size_t>(channels_), 0.0f);
}

bool WindowedFrameReader::ReadNext(float* out_window_interleaved,
                                   std::size_t* valid_frames_out) {
  const std::size_t ch = static_cast<std::size_t>(channels_);
  std::size_t valid = 0;

  if (!started_) {
    const std::size_t got = source_.ReadFrames(history_.data(), window_frames_);
    if (got == 0) return false;
    if (got < window_frames_) {
      std::fill(history_.begin() + static_cast<std::ptrdiff_t>(got * ch),
                history_.end(), 0.0f);
    }
    started_ = true;
    valid = got;
  } else if (hop_frames_ < window_frames_) {
    const std::size_t overlap = window_frames_ - hop_frames_;
    std::memmove(history_.data(), history_.data() + hop_frames_ * ch,
                 overlap * ch * sizeof(float));
    const std::size_t got =
        source_.ReadFrames(history_.data() + overlap * ch, hop_frames_);
    if (got == 0) return false;
    if (got < hop_frames_) {
      std::fill(
          history_.begin() + static_cast<std::ptrdiff_t>((overlap + got) * ch),
          history_.end(), 0.0f);
    }
    const std::size_t retained =
        prev_valid_ > hop_frames_ ? (prev_valid_ - hop_frames_) : 0;
    valid = std::min(retained, overlap) + got;
  } else {
    std::size_t to_skip = hop_frames_ - window_frames_;
    while (to_skip > 0) {
      const std::size_t chunk = std::min(to_skip, window_frames_);
      const std::size_t skipped = source_.ReadFrames(history_.data(), chunk);
      if (skipped == 0) return false;
      to_skip -= skipped;
    }
    const std::size_t got = source_.ReadFrames(history_.data(), window_frames_);
    if (got == 0) return false;
    if (got < window_frames_) {
      std::fill(history_.begin() + static_cast<std::ptrdiff_t>(got * ch),
                history_.end(), 0.0f);
    }
    valid = got;
  }

  prev_valid_ = valid;
  std::memcpy(out_window_interleaved, history_.data(),
              history_.size() * sizeof(float));
  if (valid_frames_out != nullptr) {
    *valid_frames_out = valid;
  }
  return true;
}

void WindowedFrameReader::Reset() {
  started_ = false;
  prev_valid_ = 0;
  std::fill(history_.begin(), history_.end(), 0.0f);
}

}  // namespace overtone::core
