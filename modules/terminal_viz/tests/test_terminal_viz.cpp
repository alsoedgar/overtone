#include "overtone/terminal_viz/renderer.h"
#include "overtone/terminal_viz/terminal_platform.h"
#include "overtone/test/check.h"

#include <string>

namespace {

overtone::analysis::AnalysisSnapshot MakeSampleSnapshot() {
  overtone::analysis::AnalysisSnapshot s;
  s.track_title = "Demo Riff";
  s.separator_name = "HPSS-Wiener";
  s.transcriber_name = "PolyphonicSalience";
  s.time_sec = 1.5;
  s.total_duration_sec = 4.0;
  s.tempo_bpm = 120.0;
  s.key = {0, false, 0, 0.9};
  s.rms = 0.25f;
  s.peak = 0.72f;
  s.db_fs = -12.0f;
  s.chord.symbol = "Cmaj";
  s.decomposition.harmonic_ratio = 0.65f;
  s.decomposition.percussive_ratio = 0.25f;
  s.decomposition.noise_ratio = 0.10f;
  s.decomposition.spectral_flatness = 0.12f;
  s.decomposition.stems = {
      {"vocals", 0.15f, 0.4f, -16.0f, 0.45f, {}},
      {"bass", 0.10f, 0.3f, -20.0f, 0.20f, {}},
      {"drums", 0.08f, 0.5f, -22.0f, 0.15f, {}},
      {"other", 0.10f, 0.3f, -20.0f, 0.20f, {}},
  };
  s.spectrum.fft_db = {-40.0f, -28.0f, -12.0f, -18.0f, -30.0f, -45.0f,
                       -32.0f, -20.0f, -15.0f, -25.0f, -38.0f, -50.0f};
  s.dominant_freqs = {
      {440.4, 69.01, 69, "A4", 1.5, 0.5f, -6.0f, 56},
  };
  s.active_notes = {
      {69, "A4", 440.0, 1.0, 2.0, 0.8f, 0.9f, "guitar", true},
  };
  s.notation.scrolling_ascii_tab = "e|---0---|\nB|---1---|\n";
  return s;
}

}  // namespace

OVT_TEST(PlainModeStripsAnsiAndShowsAllSections) {
  overtone::terminal_viz::RenderOptions opts;
  opts.use_ansi = false;
  opts.use_utf8 = false;
  opts.width_cols = 80;
  const std::string frame =
      overtone::terminal_viz::RenderSnapshotFrame(MakeSampleSnapshot(), opts);
  OVT_EXPECT_TRUE(frame.find('\x1b') == std::string::npos);
  OVT_EXPECT_TRUE(frame.find("OVERTONE") != std::string::npos);
  OVT_EXPECT_TRUE(frame.find("440.4") != std::string::npos);
  OVT_EXPECT_TRUE(frame.find("A4") != std::string::npos);
  OVT_EXPECT_TRUE(frame.find("Cmaj") != std::string::npos);
  OVT_EXPECT_TRUE(frame.find("e|---0---|") != std::string::npos);
}

OVT_TEST(TabSectionCanBeToggledOff) {
  overtone::terminal_viz::RenderOptions opts;
  opts.use_ansi = false;
  opts.show_tab = false;
  const std::string frame =
      overtone::terminal_viz::RenderSnapshotFrame(MakeSampleSnapshot(), opts);
  OVT_EXPECT_TRUE(frame.find("e|---0---|") == std::string::npos);
}

OVT_TEST(AnsiModeAndForcePlainFlags) {
  OVT_EXPECT_TRUE(!overtone::terminal_viz::ShouldEnableAnsi(true, false));
  OVT_EXPECT_TRUE(!overtone::terminal_viz::ShouldEnableAnsi(false, true));

  overtone::terminal_viz::RenderOptions opts;
  opts.use_ansi = true;
  opts.use_utf8 = true;
  const std::string frame =
      overtone::terminal_viz::RenderSnapshotFrame(MakeSampleSnapshot(), opts);
  OVT_EXPECT_TRUE(frame.find("\x1b[") != std::string::npos);
  OVT_EXPECT_TRUE(frame.find("+1.5c") != std::string::npos);

  // UTF-8 glyphs remain active even when ANSI colors are disabled.
  opts.use_ansi = false;
  opts.use_utf8 = true;
  const std::string utf8_nocolor =
      overtone::terminal_viz::RenderSnapshotFrame(MakeSampleSnapshot(), opts);
  OVT_EXPECT_TRUE(utf8_nocolor.find("\x1b") == std::string::npos);
  OVT_EXPECT_TRUE(utf8_nocolor.find("\xe2\x96\x88") != std::string::npos);
  OVT_EXPECT_TRUE(utf8_nocolor.find("VOCALS") != std::string::npos);
}

OVT_MAIN()
