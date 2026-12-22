#ifndef OVT_AUDIO_CAPTURE_CAPTURE_DEVICE_H_
#define OVT_AUDIO_CAPTURE_CAPTURE_DEVICE_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "overtone/core/audio_stream.h"

namespace overtone::audio_capture {

enum class CaptureMode {
  kMicrophone,
  kLoopback,
};

struct CaptureDeviceInfo {
  int index = -1;
  std::string name;
  bool is_default = false;
  bool is_loopback = false;
};

struct CaptureConfig {
  CaptureMode mode = CaptureMode::kMicrophone;
  int device_index = -1;  // -1 picks the system default device.
  int sample_rate = 44100;
  int channels = 2;
  std::size_t ring_capacity_frames = 65536;
};

// Enumerates available capture or loopback (WASAPI playback) devices.
std::vector<CaptureDeviceInfo> ListCaptureDevices(CaptureMode mode);

// Real-time audio capture wrapper writing interleaved float32 samples into an
// internal lock-free SPSC AudioRingBuffer.
class CaptureDevice {
 public:
  explicit CaptureDevice(CaptureConfig config = {});
  ~CaptureDevice();

  CaptureDevice(const CaptureDevice&) = delete;
  CaptureDevice& operator=(const CaptureDevice&) = delete;

  bool Start(std::string* out_error = nullptr);
  void Stop();

  bool running() const { return running_.load(std::memory_order_acquire); }
  int sample_rate() const { return config_.sample_rate; }
  int channels() const { return config_.channels; }
  CaptureMode mode() const { return config_.mode; }
  overtone::core::AudioRingBuffer& ring_buffer() { return ring_; }
  const overtone::core::AudioRingBuffer& ring_buffer() const { return ring_; }

 private:
  struct Impl;

  CaptureConfig config_;
  overtone::core::AudioRingBuffer ring_;
  std::atomic<bool> running_{false};
  std::unique_ptr<Impl> impl_;
};

}  // namespace overtone::audio_capture

#endif  // OVT_AUDIO_CAPTURE_CAPTURE_DEVICE_H_
