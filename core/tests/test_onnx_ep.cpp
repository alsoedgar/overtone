#include <stdexcept>
#include <string>
#include <vector>

#include "overtone/core/onnx_ep.h"
#include "overtone/test/check.h"

namespace {

using overtone::core::onnx_ep_detail::ProviderFailures;
using overtone::core::onnx_ep_detail::ProviderOrder;
using overtone::core::onnx_ep_detail::ProviderSelection;

const std::vector<std::string> kDevices = {
    "DmlExecutionProvider", "CPUExecutionProvider", "CUDAExecutionProvider"};

OVT_TEST(registered_providers_have_stable_priority_and_cpu_fallback) {
  const std::vector<std::string> expected = {"CUDA", "DML", "CPU"};
  OVT_EXPECT_TRUE(ProviderOrder(kDevices, false) == expected);
  const std::vector<std::string> no_gpu = {"CPU"};
  OVT_EXPECT_TRUE(ProviderOrder(kDevices, true) == no_gpu);
  OVT_EXPECT_TRUE(ProviderOrder({}, false) == no_gpu);
  OVT_EXPECT_TRUE(ProviderOrder({"UnsupportedEP"}, false) == no_gpu);
  OVT_EXPECT_TRUE(
      overtone::core::IsOnnxGpuProviderName("DmlExecutionProvider"));
  OVT_EXPECT_TRUE(!overtone::core::IsOnnxGpuProviderName("CPU"));
}

OVT_TEST(cpu_override_skips_device_initialization_and_failure_history) {
  ProviderFailures failures;
  failures.Record("CUDA");
  ProviderSelection session(failures);
  std::vector<std::string> opened;
  session.Initialize(kDevices, true, [&](const std::string& ep) {
    opened.push_back(ep);
  });
  OVT_EXPECT_EQ(opened.size(), 1u);
  OVT_EXPECT_EQ(opened.front(), "CPU");
  OVT_EXPECT_EQ(session.active(), "CPU");
  OVT_EXPECT_EQ(session.fallback(), "none");
}

OVT_TEST(unavailable_driver_tries_another_accelerator_then_remembers) {
  ProviderFailures failures;
  ProviderSelection first(failures);
  ProviderSelection second(failures);
  std::vector<std::string> opened;
  auto open = [&](const std::string& ep) {
    opened.push_back(ep);
    if (ep == "CUDA") throw std::runtime_error("missing CUDA library");
  };
  first.Initialize(kDevices, false, open);
  second.Initialize(kDevices, false, open);
  const std::vector<std::string> expected = {"CUDA", "DML", "DML"};
  OVT_EXPECT_TRUE(opened == expected);
  OVT_EXPECT_EQ(first.active(), "DML");
  OVT_EXPECT_EQ(second.active(), "DML");
  OVT_EXPECT_EQ(second.fallback(), "CUDA");
}

OVT_TEST(device_loss_replays_one_window_and_moves_cached_peer_to_cpu) {
  ProviderFailures failures;
  ProviderSelection separator(failures);
  ProviderSelection pitch(failures);
  const std::vector<std::string> devices = {"DmlExecutionProvider"};
  std::string device;
  auto open = [&](const std::string& ep) { device = ep; };
  separator.Initialize(devices, false, open);
  pitch.Initialize(devices, false, open);
  int gpu_runs = 0;
  int cpu_runs = 0;
  auto run = [&] {
    if (device == "DML") {
      if (++gpu_runs == 2) throw std::runtime_error("device removed");
    } else {
      ++cpu_runs;
    }
    return 42;
  };
  OVT_EXPECT_EQ(separator.Execute(open, run), 42);
  OVT_EXPECT_EQ(separator.active(), "DML");
  OVT_EXPECT_EQ(separator.Execute(open, run), 42);
  OVT_EXPECT_EQ(separator.active(), "CPU");
  OVT_EXPECT_EQ(separator.fallback(), "DML");
  OVT_EXPECT_EQ(separator.Execute(open, run), 42);
  device = pitch.active();
  OVT_EXPECT_EQ(pitch.Execute(open, run), 42);
  OVT_EXPECT_EQ(pitch.active(), "CPU");
  OVT_EXPECT_EQ(pitch.fallback(), "DML");
  OVT_EXPECT_EQ(gpu_runs, 2);
  OVT_EXPECT_EQ(cpu_runs, 3);
}

OVT_TEST(invalid_model_does_not_disable_acceleration) {
  ProviderFailures failures;
  ProviderSelection broken(failures);
  bool rejected = false;
  try {
    broken.Initialize(kDevices, false, [](const std::string&) {
      throw std::runtime_error("malformed graph");
    });
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  OVT_EXPECT_TRUE(rejected);
  ProviderSelection healthy(failures);
  healthy.Initialize(kDevices, false, [](const std::string&) {});
  OVT_EXPECT_EQ(healthy.active(), "CUDA");
  OVT_EXPECT_EQ(healthy.fallback(), "none");
}

OVT_TEST(cpu_inference_failure_is_terminal_and_keeps_device_eligible) {
  ProviderFailures failures;
  ProviderSelection session(failures);
  auto open = [](const std::string&) {};
  session.Initialize(kDevices, false, open);
  int runs = 0;
  try {
    session.Execute(open, [&]() -> int {
      ++runs;
      throw std::runtime_error("invalid input shape");
    });
  } catch (const std::runtime_error& error) {
    OVT_EXPECT_EQ(std::string(error.what()), "invalid input shape");
    OVT_EXPECT_EQ(runs, 2);
    OVT_EXPECT_TRUE(!failures.Contains("CUDA"));
    return;
  }
  OVT_EXPECT_TRUE(false);
}

}  // namespace

OVT_MAIN()
