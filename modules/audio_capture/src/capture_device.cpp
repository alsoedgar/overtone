#include "overtone/audio_capture/capture_device.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "miniaudio.h"

namespace overtone::audio_capture {
namespace {

void ValidateConfig(const CaptureConfig& cfg) {
  if (cfg.sample_rate <= 0 || cfg.sample_rate > 192000) {
    throw std::invalid_argument("CaptureConfig::sample_rate out of range");
  }
  if (cfg.channels <= 0 || cfg.channels > 8) {
    throw std::invalid_argument("CaptureConfig::channels out of range");
  }
  if (cfg.ring_capacity_frames == 0) {
    throw std::invalid_argument(
        "CaptureConfig::ring_capacity_frames must be positive");
  }
}

void OnAudioCallback(ma_device* device, void* /*output*/, const void* input,
                     ma_uint32 frame_count) {
  if (!device || !input || frame_count == 0) return;
  auto* ring = static_cast<overtone::core::AudioRingBuffer*>(device->pUserData);
  if (!ring) return;
  ring->Write(static_cast<const float*>(input),
              static_cast<std::size_t>(frame_count));
}

}  // namespace

struct CaptureDevice::Impl {
  ma_context context{};
  ma_device device{};
  bool has_context = false;
  bool has_device = false;
};

std::vector<CaptureDeviceInfo> ListCaptureDevices(CaptureMode mode) {
  std::vector<CaptureDeviceInfo> out;
  ma_context ctx{};
#ifdef _WIN32
  ma_backend backends[] = {ma_backend_wasapi};
  if (mode == CaptureMode::kLoopback) {
    if (ma_context_init(backends, 1, nullptr, &ctx) != MA_SUCCESS) return out;
  } else {
    if (ma_context_init(nullptr, 0, nullptr, &ctx) != MA_SUCCESS) return out;
  }
#else
  if (ma_context_init(nullptr, 0, nullptr, &ctx) != MA_SUCCESS) return out;
#endif

  ma_device_info* playback = nullptr;
  ma_uint32 playback_count = 0;
  ma_device_info* capture = nullptr;
  ma_uint32 capture_count = 0;
  if (ma_context_get_devices(&ctx, &playback, &playback_count, &capture,
                             &capture_count) == MA_SUCCESS) {
    const bool want_loopback = (mode == CaptureMode::kLoopback);
    const ma_device_info* list = want_loopback ? playback : capture;
    const ma_uint32 count = want_loopback ? playback_count : capture_count;
    out.reserve(static_cast<std::size_t>(count));
    for (ma_uint32 i = 0; i < count; ++i) {
      CaptureDeviceInfo info;
      info.index = static_cast<int>(i);
      info.name = list[i].name;
      info.is_default = (list[i].isDefault != MA_FALSE);
      info.is_loopback = want_loopback;
      out.push_back(std::move(info));
    }
  }
  ma_context_uninit(&ctx);
  return out;
}

CaptureDevice::CaptureDevice(CaptureConfig config)
    : config_(config),
      ring_(config.ring_capacity_frames, config.channels),
      impl_(std::make_unique<Impl>()) {
  ValidateConfig(config_);
}

CaptureDevice::~CaptureDevice() { Stop(); }

bool CaptureDevice::Start(std::string* out_error) {
  if (running_.load(std::memory_order_acquire)) return true;

#ifndef _WIN32
  if (config_.mode == CaptureMode::kLoopback) {
    if (out_error) {
      *out_error = "WASAPI loopback capture is only supported on Windows";
    }
    return false;
  }
#endif

#ifdef _WIN32
  ma_backend wasapi_only[] = {ma_backend_wasapi};
  const ma_result ctx_res =
      (config_.mode == CaptureMode::kLoopback)
          ? ma_context_init(wasapi_only, 1, nullptr, &impl_->context)
          : ma_context_init(nullptr, 0, nullptr, &impl_->context);
#else
  const ma_result ctx_res =
      ma_context_init(nullptr, 0, nullptr, &impl_->context);
#endif
  if (ctx_res != MA_SUCCESS) {
    if (out_error) *out_error = "Failed to initialize audio capture context";
    return false;
  }
  impl_->has_context = true;

  const ma_device_type dev_type = (config_.mode == CaptureMode::kLoopback)
                                      ? ma_device_type_loopback
                                      : ma_device_type_capture;
  ma_device_config dcfg = ma_device_config_init(dev_type);
  dcfg.capture.format = ma_format_f32;
  dcfg.capture.channels = static_cast<ma_uint32>(config_.channels);
  dcfg.sampleRate = static_cast<ma_uint32>(config_.sample_rate);
  dcfg.dataCallback = OnAudioCallback;
  dcfg.pUserData = &ring_;

  ma_device_id selected_id{};
  if (config_.device_index >= 0) {
    ma_device_info* playback = nullptr;
    ma_uint32 playback_count = 0;
    ma_device_info* capture = nullptr;
    ma_uint32 capture_count = 0;
    if (ma_context_get_devices(&impl_->context, &playback, &playback_count,
                               &capture, &capture_count) != MA_SUCCESS) {
      Stop();
      if (out_error) *out_error = "Failed to query audio devices";
      return false;
    }
    const bool want_loopback = (config_.mode == CaptureMode::kLoopback);
    const ma_device_info* list = want_loopback ? playback : capture;
    const ma_uint32 count = want_loopback ? playback_count : capture_count;
    if (static_cast<ma_uint32>(config_.device_index) >= count) {
      Stop();
      if (out_error) *out_error = "Requested audio device index out of range";
      return false;
    }
    selected_id = list[config_.device_index].id;
    dcfg.capture.pDeviceID = &selected_id;
  }

  if (ma_device_init(&impl_->context, &dcfg, &impl_->device) != MA_SUCCESS) {
    Stop();
    if (out_error) *out_error = "Failed to open audio capture device";
    return false;
  }
  impl_->has_device = true;

  ring_.Reset();
  if (ma_device_start(&impl_->device) != MA_SUCCESS) {
    Stop();
    if (out_error) *out_error = "Failed to start audio capture device";
    return false;
  }
  running_.store(true, std::memory_order_release);
  return true;
}

void CaptureDevice::Stop() {
  running_.store(false, std::memory_order_release);
  if (!impl_) return;
  if (impl_->has_device) {
    ma_device_uninit(&impl_->device);
    impl_->has_device = false;
  }
  if (impl_->has_context) {
    ma_context_uninit(&impl_->context);
    impl_->has_context = false;
  }
}

}  // namespace overtone::audio_capture
