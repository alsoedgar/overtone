#include "overtone/audio_capture/capture_device.h"

#include <stdexcept>
#include <vector>

#include "overtone/test/check.h"

OVT_TEST(CaptureConfigValidationAndRingBuffer) {
  overtone::audio_capture::CaptureConfig cfg;
  cfg.sample_rate = 48000;
  cfg.channels = 2;
  cfg.ring_capacity_frames = 1024;
  overtone::audio_capture::CaptureDevice dev(cfg);
  OVT_EXPECT_TRUE(!dev.running());
  OVT_EXPECT_EQ(dev.sample_rate(), 48000);
  OVT_EXPECT_EQ(dev.channels(), 2);

  const std::vector<float> dummy = {0.1f, -0.1f, 0.2f, -0.2f};
  OVT_EXPECT_EQ(dev.ring_buffer().Write(dummy.data(), 2), std::size_t{2});
  OVT_EXPECT_EQ(dev.ring_buffer().available_read(), std::size_t{2});

  overtone::audio_capture::CaptureConfig bad = cfg;
  bad.channels = 0;
  bool threw = false;
  try {
    overtone::audio_capture::CaptureDevice bad_dev(bad);
    (void)bad_dev;
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  OVT_EXPECT_TRUE(threw);
}

OVT_TEST(EnumerateDevicesDoesNotCrash) {
  const auto mics = overtone::audio_capture::ListCaptureDevices(
      overtone::audio_capture::CaptureMode::kMicrophone);
  const auto loops = overtone::audio_capture::ListCaptureDevices(
      overtone::audio_capture::CaptureMode::kLoopback);
  (void)mics;
  (void)loops;
  OVT_EXPECT_TRUE(true);
}

OVT_MAIN()
