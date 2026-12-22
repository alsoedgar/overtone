#include "overtone/analysis/json_writer.h"
#include "overtone/analysis/live_analyzer.h"
#include "overtone/core/synth.h"
#include "overtone/test/check.h"

#include <cmath>
#include <limits>
#include <string>

OVT_TEST(LiveAnalyzerSnapshotAndJson) {
  constexpr int kSampleRate = 16000;
  const auto audio = overtone::core::SynthNotes(
      {{0.0, 0.9, 60, 0.4f, 3},
       {0.0, 0.9, 64, 0.4f, 3},
       {0.0, 0.9, 67, 0.4f, 3},
       {1.0, 1.9, 55, 0.4f, 3},
       {1.0, 1.9, 59, 0.4f, 3},
       {1.0, 1.9, 62, 0.4f, 3}},
      kSampleRate, 2.0);

  overtone::analysis::LiveAnalyzerConfig cfg;
  cfg.track_title = "Test \"Song\"";
  cfg.separator_backend = "hpss";
  cfg.transcriber_backend = "poly";
  cfg.instrument = "guitar";
  cfg.tab_width_chars = 64;

  overtone::analysis::LiveAnalyzer analyzer(audio, cfg);
  OVT_EXPECT_NEAR(analyzer.duration_sec(), 2.0, 1e-3);
  OVT_EXPECT_TRUE(analyzer.musicxml().find("version=\"4.0\"") != std::string::npos);

  const auto snap = analyzer.AnalyzeFrame(0.4, 3);
  OVT_EXPECT_EQ(snap.frame_index, std::uint64_t{3});
  OVT_EXPECT_EQ(snap.decomposition.stems.size(), std::size_t{4});
  OVT_EXPECT_TRUE(snap.rms > 0.05f);
  OVT_EXPECT_TRUE(!snap.dominant_freqs.empty());
  OVT_EXPECT_TRUE(!snap.spectrum.fft_db.empty());
  OVT_EXPECT_TRUE(snap.spectrum.fft_db.size() == snap.spectrum.freq_hz.size());
  OVT_EXPECT_TRUE(!snap.notation.scrolling_ascii_tab.empty());

  const float sum_hpn = snap.decomposition.harmonic_ratio +
                        snap.decomposition.percussive_ratio +
                        snap.decomposition.noise_ratio;
  OVT_EXPECT_NEAR(sum_hpn, 1.0f, 1e-3f);

  const std::string json = overtone::analysis::SnapshotToJson(snap);
  OVT_EXPECT_TRUE(json.find("\"track_title\":\"Test \\\"Song\\\"\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(json.find("\"decomposition\":") != std::string::npos);
  OVT_EXPECT_TRUE(json.find("\"dominant_freqs\":") != std::string::npos);
  OVT_EXPECT_TRUE(json.find("\"scrolling_ascii_tab\":") != std::string::npos);
}

OVT_TEST(JsonWriterHandlesSpecialCharsAndNonFinite) {
  OVT_EXPECT_EQ(overtone::analysis::EscapeJsonString("a\"b\\c\n\t"),
                std::string("a\\\"b\\\\c\\n\\t"));

  overtone::analysis::AnalysisSnapshot snap;
  snap.rms = std::numeric_limits<float>::quiet_NaN();
  const std::string json = overtone::analysis::SnapshotToJson(snap);
  OVT_EXPECT_TRUE(json.find("\"rms\":null") != std::string::npos);
}

OVT_TEST(LiveAnalyzerHandlesEmptyBuffer) {
  overtone::core::AudioBuffer empty;
  empty.sample_rate = 16000;
  empty.channels = 1;
  overtone::analysis::LiveAnalyzer analyzer(empty);
  const auto snap = analyzer.AnalyzeFrame(0.0, 0);
  OVT_EXPECT_EQ(snap.decomposition.stems.size(), std::size_t{4});
  OVT_EXPECT_EQ(snap.rms, 0.0f);
  OVT_EXPECT_EQ(snap.chord.symbol, std::string("N/C"));
}

OVT_MAIN()
