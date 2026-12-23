#include <cmath>
#include <cstddef>
#include <iostream>
#include <set>
#include <string>

#include "overtone/core/onnx_ep.h"
#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/test/check.h"
#include "overtone/transcription/basic_pitch_decoder.h"

namespace {

using overtone::core::AudioBuffer;
using overtone::core::IsOnnxCpuForced;
using overtone::core::IsOnnxGpuProviderName;
using overtone::core::SynthNotes;
using overtone::transcription::OnnxBasicPitchTranscriber;

const char* model_path = nullptr;

OVT_TEST(onnx_basic_pitch_transcribes_harmonic_progression) {
  constexpr int kRate = 22050;
  constexpr double kDuration = 3.2;
  const AudioBuffer audio = SynthNotes(
      {{0.10, 0.80, 60, 0.50f, 5},   // C4
       {0.85, 1.55, 64, 0.50f, 5},   // E4
       {1.60, 2.30, 67, 0.50f, 5},   // G4
       {2.35, 3.05, 72, 0.50f, 5}},  // C5
      kRate, kDuration);

  OnnxBasicPitchTranscriber transcriber(model_path);
  const auto notes = transcriber.Transcribe(audio, "other");
  const std::string active = transcriber.ActiveProvider();
  const std::string fallback = transcriber.FallbackProvider();
  std::cout << "ActiveProvider: " << active
            << ", FallbackProvider: " << fallback
            << ", Notes: " << notes.size() << "\n";

  OVT_EXPECT_TRUE(active == "CPU" || IsOnnxGpuProviderName(active));
  if (IsOnnxCpuForced()) {
    OVT_EXPECT_EQ(active, std::string("CPU"));
    OVT_EXPECT_EQ(fallback, std::string("none"));
  }
  if (fallback != "none") {
    OVT_EXPECT_TRUE(IsOnnxGpuProviderName(fallback));
    OVT_EXPECT_EQ(active, std::string("CPU"));
  }

  OVT_EXPECT_TRUE(notes.size() >= 3);
  std::set<int> pitch_classes;
  for (const auto& note : notes) {
    OVT_EXPECT_TRUE(std::isfinite(note.start_sec));
    OVT_EXPECT_TRUE(std::isfinite(note.end_sec));
    OVT_EXPECT_TRUE(note.start_sec >= 0.0);
    OVT_EXPECT_TRUE(note.end_sec > note.start_sec);
    OVT_EXPECT_TRUE(std::isfinite(note.velocity));
    OVT_EXPECT_TRUE(note.velocity >= 0.0f && note.velocity <= 1.0f);
    OVT_EXPECT_TRUE(std::isfinite(note.confidence));
    OVT_EXPECT_TRUE(note.confidence >= 0.0f && note.confidence <= 1.0f);
    OVT_EXPECT_TRUE(note.midi_pitch >= 0 && note.midi_pitch <= 127);
    pitch_classes.insert(note.midi_pitch % 12);
  }
  OVT_EXPECT_TRUE(pitch_classes.count(0) > 0);  // C
  OVT_EXPECT_TRUE(pitch_classes.count(4) > 0);  // E
  OVT_EXPECT_TRUE(pitch_classes.count(7) > 0);  // G
}

OVT_TEST(onnx_basic_pitch_handles_empty_and_silent_audio) {
  OnnxBasicPitchTranscriber transcriber(model_path);

  AudioBuffer empty_audio;
  empty_audio.sample_rate = 22050;
  empty_audio.channels = 1;
  OVT_EXPECT_TRUE(transcriber.Transcribe(empty_audio, "other").empty());

  AudioBuffer silence;
  silence.sample_rate = 22050;
  silence.channels = 1;
  silence.samples.assign(22050, 0.0f);
  OVT_EXPECT_TRUE(transcriber.Transcribe(silence, "other").empty());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  model_path = argv[1];
  return overtone::test::RunAll();
}
