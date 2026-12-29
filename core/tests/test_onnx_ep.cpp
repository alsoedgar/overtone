#include <stdexcept>
#include <string>
#include <vector>

#include "overtone/core/onnx_ep.h"
#include "overtone/core/onnx_log.h"
#include "overtone/test/check.h"

namespace {

OVT_TEST(only_known_onnx_startup_warnings_are_condensed) {
  overtone::core::onnx_log::StartupWarnings warnings;
  const std::string fold =
      "Could not find a CPU kernel and hence can't constant fold ";
  OVT_EXPECT_TRUE(!warnings.Summarize(fold + "Sin node 'a'").empty());
  OVT_EXPECT_TRUE(warnings.Summarize(fold + "Cos node 'b'").empty());
  const std::string other = fold + "Add node 'c'";
  OVT_EXPECT_TRUE(warnings.Summarize(other) == other);
  OVT_EXPECT_TRUE(warnings.Summarize(other) == other);
  const std::string scatter =
      "ScatterND with reduction=='none' only guarantees to be correct if "
      "indices are not duplicated.";
  OVT_EXPECT_TRUE(!warnings.Summarize(scatter).empty());
  OVT_EXPECT_TRUE(warnings.Summarize(scatter).empty());
  OVT_EXPECT_TRUE(!warnings.Summarize("ScatterND index out of bounds").empty());
  OVT_EXPECT_TRUE(!warnings.Summarize(
      "15 Memcpy nodes are added to the graph main_graph for "
      "CUDAExecutionProvider.").empty());
  OVT_EXPECT_TRUE(warnings.Summarize(
      "Some nodes were not assigned to the preferred execution providers")
                      .empty());
}

using overtone::core::onnx_ep_detail::IsCpuDeviceOverride;
using overtone::core::onnx_ep_detail::ProviderFailures;
using overtone::core::onnx_ep_detail::ProviderOrder;
using overtone::core::onnx_ep_detail::ProviderSelection;
using overtone::core::onnx_ep_detail::SilentGpuOutputError;

const std::vector<std::string> kDevices = {
  "DmlExecutionProvider",
  "CPUExecutionProvider",
  "CUDAExecutionProvider"
};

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

OVT_TEST(cpu_device_override_trims_ascii_whitespace_and_ignores_case) {
  OVT_EXPECT_TRUE(IsCpuDeviceOverride("cpu"));
  OVT_EXPECT_TRUE(IsCpuDeviceOverride("CPU"));
  OVT_EXPECT_TRUE(IsCpuDeviceOverride("  Cpu  "));
  OVT_EXPECT_TRUE(IsCpuDeviceOverride("\tcpu\r\n"));
  OVT_EXPECT_TRUE(!IsCpuDeviceOverride("auto"));
  OVT_EXPECT_TRUE(!IsCpuDeviceOverride(""));
  OVT_EXPECT_TRUE(!IsCpuDeviceOverride("   "));
  OVT_EXPECT_TRUE(!IsCpuDeviceOverride("gpu"));
  OVT_EXPECT_TRUE(!IsCpuDeviceOverride("cuda"));
}

OVT_TEST(silent_gpu_output_falls_back_locally_without_disabling_peer) {
  ProviderFailures failures;
  ProviderSelection separator(failures);
  ProviderSelection basic_pitch(failures);
  const std::vector<std::string> devices = {"DmlExecutionProvider"};
  std::string sep_device;
  std::string pitch_device;
  auto open_sep = [&](const std::string& ep) { sep_device = ep; };
  auto open_pitch = [&](const std::string& ep) { pitch_device = ep; };
  separator.Initialize(devices, false, open_sep);
  basic_pitch.Initialize(devices, false, open_pitch);
  OVT_EXPECT_EQ(separator.active(), "DML");
  OVT_EXPECT_EQ(basic_pitch.active(), "DML");

  int sep_gpu_runs = 0;
  int sep_cpu_runs = 0;
  auto run_sep = [&] {
    if (sep_device == "DML") {
      ++sep_gpu_runs;
      throw SilentGpuOutputError("All-zero ONNX output for non-silent input");
    }
    ++sep_cpu_runs;
    return 7;
  };
  OVT_EXPECT_EQ(separator.Execute(open_sep, run_sep), 7);
  OVT_EXPECT_EQ(separator.active(), "CPU");
  OVT_EXPECT_EQ(separator.fallback(), "DML");
  OVT_EXPECT_TRUE(!failures.Contains("DML"));

  // Subsequent windows stay on CPU without retrying DirectML.
  OVT_EXPECT_EQ(separator.Execute(open_sep, run_sep), 7);
  OVT_EXPECT_EQ(sep_gpu_runs, 1);
  OVT_EXPECT_EQ(sep_cpu_runs, 2);

  // Healthy peer model (Basic Pitch) remains on DML.
  int pitch_gpu_runs = 0;
  auto run_pitch = [&] {
    OVT_EXPECT_EQ(pitch_device, "DML");
    ++pitch_gpu_runs;
    return 31;
  };
  OVT_EXPECT_EQ(basic_pitch.Execute(open_pitch, run_pitch), 31);
  OVT_EXPECT_EQ(basic_pitch.active(), "DML");
  OVT_EXPECT_EQ(basic_pitch.fallback(), "none");
  OVT_EXPECT_EQ(pitch_gpu_runs, 1);
}

OVT_TEST(silent_input_zero_output_stays_on_gpu) {
  ProviderFailures failures;
  ProviderSelection separator(failures);
  const std::vector<std::string> devices = {"DmlExecutionProvider"};
  std::string device;
  auto open = [&](const std::string& ep) { device = ep; };
  separator.Initialize(devices, false, open);
  const bool has_signal = false;
  auto run = [&] {
    const int output = 0;
    if (has_signal && device != "CPU" && output == 0) {
      throw SilentGpuOutputError("All-zero ONNX output for non-silent input");
    }
    return output;
  };
  OVT_EXPECT_EQ(separator.Execute(open, run), 0);
  OVT_EXPECT_EQ(separator.active(), "DML");
  OVT_EXPECT_EQ(separator.fallback(), "none");
  OVT_EXPECT_TRUE(!failures.Contains("DML"));
}

OVT_TEST(cpu_all_zero_output_returns_cleanly_without_throwing) {
  ProviderFailures failures;
  ProviderSelection session(failures);
  const std::vector<std::string> devices = {"DmlExecutionProvider"};
  auto open = [](const std::string&) {};
  session.Initialize(devices, true, open);
  OVT_EXPECT_EQ(session.active(), "CPU");
  const int result = session.Execute(open, [] { return 0; });
  OVT_EXPECT_EQ(result, 0);
  OVT_EXPECT_EQ(session.active(), "CPU");
  OVT_EXPECT_EQ(session.fallback(), "none");
}

OVT_TEST(non_finite_output_records_global_fallback_and_moves_peer_to_cpu) {
  ProviderFailures failures;
  ProviderSelection separator(failures);
  ProviderSelection peer(failures);
  const std::vector<std::string> devices = {"DmlExecutionProvider"};
  std::string sep_device;
  std::string peer_device;
  auto open_sep = [&](const std::string& ep) { sep_device = ep; };
  auto open_peer = [&](const std::string& ep) { peer_device = ep; };
  separator.Initialize(devices, false, open_sep);
  peer.Initialize(devices, false, open_peer);
  OVT_EXPECT_EQ(separator.Execute(open_sep, [&] {
    if (sep_device == "DML") {
      throw std::runtime_error("Non-finite ONNX output");
    }
    return 9;
  }), 9);
  OVT_EXPECT_EQ(separator.active(), "CPU");
  OVT_EXPECT_EQ(separator.fallback(), "DML");
  OVT_EXPECT_TRUE(failures.Contains("DML"));

  OVT_EXPECT_EQ(peer.Execute(open_peer, [&] {
    OVT_EXPECT_EQ(peer_device, "CPU");
    return 11;
  }), 11);
  OVT_EXPECT_EQ(peer.active(), "CPU");
  OVT_EXPECT_EQ(peer.fallback(), "DML");
}

}  // namespace

OVT_MAIN()
