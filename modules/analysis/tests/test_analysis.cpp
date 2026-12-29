#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "overtone/analysis/json_writer.h"
#include "overtone/analysis/live_analyzer.h"
#include "overtone/core/synth.h"
#include "overtone/test/check.h"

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
  OVT_EXPECT_TRUE(analyzer.musicxml().find("version=\"4.0\"") !=
                  std::string::npos);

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
  OVT_EXPECT_EQ(analyzer.active_onnx_provider(), std::string("none"));
  OVT_EXPECT_EQ(analyzer.separator_provider(), std::string("none"));
  OVT_EXPECT_EQ(analyzer.transcriber_provider(), std::string("none"));
  const auto snap = analyzer.AnalyzeFrame(0.0, 0);
  OVT_EXPECT_EQ(snap.decomposition.stems.size(), std::size_t{4});
  OVT_EXPECT_EQ(snap.rms, 0.0f);
  OVT_EXPECT_EQ(snap.chord.symbol, std::string("N/C"));
}

OVT_TEST(FullScoreToJsonAndRenderMidiBytes) {
  constexpr int kSampleRate = 16000;
  auto mono = overtone::core::SynthNotes(
      {{0.0, 0.9, 60, 0.4f, 3},
       {0.0, 0.9, 64, 0.4f, 3},
       {0.0, 0.9, 67, 0.4f, 3},
       {1.0, 1.9, 55, 0.4f, 3},
       {1.0, 1.9, 59, 0.4f, 3},
       {1.0, 1.9, 62, 0.4f, 3}},
      kSampleRate, 2.0);
  overtone::core::AudioBuffer stereo;
  stereo.sample_rate = kSampleRate;
  stereo.channels = 2;
  stereo.samples.resize(mono.samples.size() * 2);
  for (std::size_t i = 0; i < mono.samples.size(); ++i) {
    stereo.samples[2 * i] = mono.samples[i];
    stereo.samples[2 * i + 1] = mono.samples[i] * 0.5f;
  }

  overtone::analysis::LiveAnalyzerConfig cfg;
  cfg.track_title = "Editable \"Score\"";
  cfg.instrument = "guitar";
  overtone::analysis::LiveAnalyzer analyzer(stereo, cfg);

  OVT_EXPECT_EQ(analyzer.mix().channels, 2);
  OVT_EXPECT_EQ(analyzer.mix().num_frames(), mono.num_frames());
  OVT_EXPECT_EQ(analyzer.title(), std::string("Editable \"Score\""));
  OVT_EXPECT_EQ(analyzer.active_onnx_provider(), std::string("none"));
  OVT_EXPECT_EQ(analyzer.separator_provider(), std::string("CPU"));
  OVT_EXPECT_EQ(analyzer.transcriber_provider(), std::string("CPU"));
  OVT_EXPECT_EQ(analyzer.config().instrument, std::string("guitar"));
  OVT_EXPECT_EQ(analyzer.max_fret(), analyzer.tuning().max_fret);

  const std::string json = overtone::analysis::FullScoreToJson(analyzer);
  const std::vector<std::string> required_keys = {
      "\"title\":\"Editable \\\"Score\\\"\"",
      "\"provider\":\"none\"",
      "\"separator_provider\":\"CPU\"",
      "\"transcriber_provider\":\"CPU\"",
      "\"separator_fallback_from\":\"none\"",
      "\"transcriber_fallback_from\":\"none\"",
      "\"separator_name\":",
      "\"transcriber_name\":",
      "\"fallback_note\":",
      "\"duration_sec\":",
      "\"tempo_bpm\":",
      "\"divisions\":",
      "\"beats_per_measure\":",
      "\"beat_type\":",
      "\"total_ticks\":",
      "\"tuning_name\":",
      "\"open_midi\":",
      "\"max_fret\":",
      "\"beats_sec\":",
      "\"key\":",
      "\"notes\":",
      "\"note_name\":",
      "\"pitch_bends\":",
      "\"quantized_notes\":",
      "\"tab_notes\":",
      "\"chords\":",
  };
  for (const auto& key : required_keys) {
    OVT_EXPECT_TRUE(json.find(key) != std::string::npos);
  }

  const auto midi = analyzer.RenderMidiBytes();
  OVT_EXPECT_TRUE(midi.size() > 22);
  OVT_EXPECT_EQ(std::string(midi.begin(), midi.begin() + 4),
                std::string("MThd"));
  OVT_EXPECT_EQ(std::string(midi.begin() + 14, midi.begin() + 18),
                std::string("MTrk"));
  const std::uint32_t track_len =
      (static_cast<std::uint32_t>(midi[18]) << 24) |
      (static_cast<std::uint32_t>(midi[19]) << 16) |
      (static_cast<std::uint32_t>(midi[20]) << 8) |
      static_cast<std::uint32_t>(midi[21]);
  OVT_EXPECT_EQ(static_cast<std::size_t>(track_len), midi.size() - 22);
  OVT_EXPECT_EQ(midi[midi.size() - 3], static_cast<std::uint8_t>(0xFF));
  OVT_EXPECT_EQ(midi[midi.size() - 2], static_cast<std::uint8_t>(0x2F));
  OVT_EXPECT_EQ(midi[midi.size() - 1], static_cast<std::uint8_t>(0x00));
}

OVT_TEST(TabNotesToNoteEventsPiecewiseRoundtrip) {
  constexpr int kSampleRate = 16000;
  // Non-uniform attack intervals encourage non-uniform beat positions.
  const auto audio = overtone::core::SynthNotes(
      {{0.05, 0.35, 60, 0.5f, 3},
       {0.45, 0.75, 64, 0.5f, 3},
       {0.90, 1.20, 67, 0.5f, 3},
       {1.55, 1.85, 72, 0.5f, 3},
       {2.25, 2.55, 67, 0.5f, 3},
       {2.85, 3.15, 64, 0.5f, 3}},
      kSampleRate, 3.3);
  overtone::analysis::LiveAnalyzerConfig cfg;
  cfg.instrument = "guitar";
  overtone::analysis::LiveAnalyzer analyzer(audio, cfg);

  const auto& beats = analyzer.beat_grid().beats_sec;
  if (beats.size() >= 2) {
    OVT_EXPECT_NEAR(analyzer.BeatToSec(0.5), 0.5 * (beats[0] + beats[1]), 1e-6);
    OVT_EXPECT_NEAR(analyzer.BeatToSec(0.0), std::max(0.0, beats[0]), 1e-6);
  }

  const auto& open = analyzer.tuning().open_midi;
  const std::vector<overtone::core::TabNote> tabs = {
      {1, 3, 0, 2, 3, 0.75f},
      {3, 2, 0, 6, 0, 0.5f},
      {0, 2, 0, 0, 2, 0.5f},   // Invalid string number; skipped.
      {1, -1, 0, 0, 2, 0.5f},  // Negative fret; skipped.
      {1, analyzer.max_fret() + 1, 0, 0, 2,
       0.5f},  // Out-of-range fret; skipped.
  };

  const auto events = analyzer.TabNotesToNoteEvents(tabs);
  OVT_EXPECT_EQ(events.size(), std::size_t{2});

  OVT_EXPECT_EQ(events[0].midi_pitch, open[0] + 3);
  OVT_EXPECT_NEAR(events[0].confidence, 1.0f, 1e-6f);
  OVT_EXPECT_EQ(events[0].instrument, std::string("guitar"));
  OVT_EXPECT_NEAR(events[0].start_sec, analyzer.TickToSec(2), 1e-9);
  OVT_EXPECT_NEAR(events[0].end_sec, analyzer.TickToSec(5), 1e-9);
  OVT_EXPECT_EQ(analyzer.SecToTick(events[0].start_sec), 2);
  OVT_EXPECT_EQ(analyzer.SecToTick(events[0].end_sec), 5);

  OVT_EXPECT_EQ(events[1].midi_pitch, open[2] + 2);
  OVT_EXPECT_NEAR(events[1].start_sec, analyzer.TickToSec(6), 1e-9);
  OVT_EXPECT_NEAR(events[1].end_sec, analyzer.TickToSec(7), 1e-9);
  OVT_EXPECT_EQ(analyzer.SecToTick(events[1].start_sec), 6);
  OVT_EXPECT_EQ(analyzer.SecToTick(events[1].end_sec), 7);

  // Empty analyzer falls back to 60.0 / 120.0 sec per beat.
  overtone::core::AudioBuffer empty;
  empty.sample_rate = kSampleRate;
  empty.channels = 1;
  overtone::analysis::LiveAnalyzer empty_analyzer(empty, cfg);
  OVT_EXPECT_NEAR(empty_analyzer.BeatToSec(1.5), 0.75, 1e-9);
  OVT_EXPECT_NEAR(empty_analyzer.TickToSec(4), 0.5, 1e-9);
}

OVT_TEST(EditingPitchesReplacesPreviousChordTimeline) {
  const auto audio = overtone::core::SynthNotes(
      {{0.0, 1.0, 60, 0.4f, 3}}, 16000, 1.0);
  overtone::analysis::LiveAnalyzer analyzer(audio, {});
  for (const int root : {60, 62}) {
    const std::vector<overtone::core::NoteEvent> notes = {
        {0.0, 1.0, root, 0.8f, 1.0f, "piano", {}},
        {0.0, 1.0, root + 4, 0.8f, 1.0f, "piano", {}},
        {0.0, 1.0, root + 7, 0.8f, 1.0f, "piano", {}},
    };
    analyzer.ApplyEditedNotes(notes, nullptr, true);
    OVT_EXPECT_EQ(analyzer.chords().size(), std::size_t{1});
    OVT_EXPECT_EQ(analyzer.chords().front().root_pitch_class, root % 12);
  }
}

OVT_TEST(ApplyEditedNotesModesAndChords) {
  constexpr int kSampleRate = 16000;
  const auto audio = overtone::core::SynthNotes(
      {{0.0, 0.9, 60, 0.4f, 3},
       {0.0, 0.9, 64, 0.4f, 3},
       {0.0, 0.9, 67, 0.4f, 3}},
      kSampleRate, 1.5);
  overtone::analysis::LiveAnalyzerConfig cfg;
  cfg.instrument = "guitar";
  overtone::analysis::LiveAnalyzer analyzer(audio, cfg);
  const double orig_duration = analyzer.duration_sec();
  const auto& open = analyzer.tuning().open_midi;

  // Explicit tab preservation with resolve_tab=false and last-write-wins
  // dedupe.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<overtone::core::NoteEvent> edited_notes = {
      {nan, 0.5, 60, 0.5f, 0.5f, "", {}},
      {0.0, 0.0, 62, 0.5f, 0.5f, "", {}},
      {analyzer.TickToSec(0),
       analyzer.TickToSec(4),
       64,
       1.5f,
       -0.2f,
       "",
       {{nan, 10.0}, {analyzer.TickToSec(8), 25.0}}},
      {analyzer.TickToSec(0),
       analyzer.TickToSec(4),
       59,
       0.7f,
       0.8f,
       "custom",
       {}},
  };
  const std::vector<overtone::core::TabNote> explicit_tabs = {
      {2, 5, 0, 0, 4, 0.5f},   // Replaced by next entry at (0, string 2).
      {2, 5, 99, 0, 0, 0.9f},  // midi_pitch recomputed to open[1]+5=64, dur>=1.
      {3, 4, 0, 0, 4, 0.7f},   // midi_pitch = open[2]+4 = 59.
      {9, 0, 0, 0, 4, 0.5f},   // Invalid string; dropped.
  };
  analyzer.ApplyEditedNotes(edited_notes, &explicit_tabs, false);
  OVT_EXPECT_EQ(analyzer.fallback_note(), std::string("edited"));
  OVT_EXPECT_NEAR(analyzer.duration_sec(), orig_duration, 1e-9);
  OVT_EXPECT_EQ(analyzer.target_notes().size(), std::size_t{2});
  OVT_EXPECT_EQ(analyzer.target_notes()[0].midi_pitch, 59);
  OVT_EXPECT_EQ(analyzer.target_notes()[1].midi_pitch, 64);
  OVT_EXPECT_NEAR(analyzer.target_notes()[1].velocity, 1.0f, 1e-6f);
  OVT_EXPECT_NEAR(analyzer.target_notes()[1].confidence, 0.0f, 1e-6f);
  OVT_EXPECT_EQ(analyzer.target_notes()[1].instrument, std::string("guitar"));
  OVT_EXPECT_EQ(analyzer.target_notes()[1].pitch_bends.size(), std::size_t{1});
  OVT_EXPECT_NEAR(analyzer.target_notes()[1].pitch_bends[0].time_sec,
                  analyzer.target_notes()[1].end_sec, 1e-9);

  OVT_EXPECT_EQ(analyzer.tab_notes().size(), std::size_t{2});
  OVT_EXPECT_EQ(analyzer.tab_notes()[0].string_number, 2);
  OVT_EXPECT_EQ(analyzer.tab_notes()[0].fret, 5);
  OVT_EXPECT_EQ(analyzer.tab_notes()[0].midi_pitch, open[1] + 5);
  OVT_EXPECT_EQ(analyzer.tab_notes()[0].duration_ticks, 1);
  OVT_EXPECT_EQ(analyzer.tab_notes()[1].string_number, 3);
  OVT_EXPECT_EQ(analyzer.tab_notes()[1].fret, 4);
  OVT_EXPECT_EQ(analyzer.tab_notes()[1].midi_pitch, open[2] + 4);

  // resolve_tab=true with explicit overlay matching (tick, midi_pitch).
  const std::vector<overtone::core::TabNote> overlay = {
      {2, 5, 64, 0, 4, 0.8f},
      {3, 4, 59, 0, 4, 0.8f},
  };
  analyzer.ApplyEditedNotes(edited_notes, &overlay, true);
  OVT_EXPECT_EQ(analyzer.tab_notes().size(), std::size_t{2});
  OVT_EXPECT_EQ(analyzer.tab_notes()[0].string_number, 2);
  OVT_EXPECT_EQ(analyzer.tab_notes()[0].fret, 5);
  OVT_EXPECT_EQ(analyzer.tab_notes()[1].string_number, 3);
  OVT_EXPECT_EQ(analyzer.tab_notes()[1].fret, 4);

  // resolve_tab=false with nullptr clears tab_notes.
  analyzer.ApplyEditedNotes(edited_notes, nullptr, false);
  OVT_EXPECT_TRUE(analyzer.tab_notes().empty());

  // Empty edit clears notes, tabs, chords (no audio fallback), and key.
  analyzer.ApplyEditedNotes({}, nullptr, true);
  OVT_EXPECT_EQ(analyzer.fallback_note(), std::string("edited"));
  OVT_EXPECT_NEAR(analyzer.duration_sec(), orig_duration, 1e-9);
  OVT_EXPECT_TRUE(analyzer.target_notes().empty());
  OVT_EXPECT_TRUE(analyzer.score().measures.empty());
  OVT_EXPECT_TRUE(analyzer.tab_notes().empty());
  OVT_EXPECT_TRUE(analyzer.chords().empty());
  OVT_EXPECT_EQ(analyzer.key().tonic_pitch_class, 0);
  OVT_EXPECT_TRUE(!analyzer.key().is_minor);
  OVT_EXPECT_EQ(analyzer.key().fifths, 0);
  OVT_EXPECT_NEAR(analyzer.key().correlation, 0.0, 1e-9);
  OVT_EXPECT_EQ(analyzer.total_ticks(), 0);
}

OVT_TEST(MeasureTicksSupportsCompoundMeters) {
  OVT_EXPECT_EQ(overtone::analysis::ComputeMeasureTicks(4, {6, 8}), 12);
  OVT_EXPECT_EQ(overtone::analysis::ComputeMeasureTicks(4, {3, 8}), 6);
  OVT_EXPECT_EQ(overtone::analysis::ComputeMeasureTicks(4, {7, 8}), 14);
  OVT_EXPECT_EQ(overtone::analysis::ComputeMeasureTicks(4, {4, 4}), 16);
  OVT_EXPECT_EQ(overtone::analysis::ComputeMeasureTicks(12, {6, 8}), 36);
}

OVT_TEST(FourStemPresenceOmitsGuitarAndPianoAndJsonContract) {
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
  cfg.separator_backend = "hpss";
  cfg.transcriber_backend = "poly";
  cfg.instrument = "guitar";
  cfg.hop_size = 256;
  overtone::analysis::LiveAnalyzer analyzer(audio, cfg);

  const auto& presence = analyzer.stem_presence();
  OVT_EXPECT_TRUE(presence.find("guitar") == presence.end());
  OVT_EXPECT_TRUE(presence.find("piano") == presence.end());
  OVT_EXPECT_TRUE(presence.find("vocals") != presence.end());
  OVT_EXPECT_TRUE(presence.find("bass") != presence.end());
  OVT_EXPECT_TRUE(presence.find("drums") != presence.end());
  OVT_EXPECT_TRUE(presence.find("other") != presence.end());

  // Apply an edited note with a pitch bend so tab_notes[] emits pitch_bends.
  const std::vector<overtone::core::NoteEvent> bend_notes = {
      {analyzer.TickToSec(0),
       analyzer.TickToSec(4),
       64,
       0.8f,
       0.9f,
       "guitar",
       {{analyzer.TickToSec(1), 50.0}}},
      {analyzer.TickToSec(0), analyzer.TickToSec(4), 60, 0.8f, 0.9f, "guitar",
       {}},
      {analyzer.TickToSec(0), analyzer.TickToSec(4), 67, 0.8f, 0.9f, "guitar",
       {}},
  };
  analyzer.ApplyEditedNotes(bend_notes, nullptr, true);

  const std::string json = overtone::analysis::FullScoreToJson(analyzer);
  OVT_EXPECT_TRUE(json.find("\"tonic_pitch_class\":") != std::string::npos);
  OVT_EXPECT_TRUE(json.find("\"hop_size\":256") != std::string::npos);
  OVT_EXPECT_TRUE(json.find("\"quality\":\"") != std::string::npos);
  OVT_EXPECT_TRUE(json.find("\"cents\":50.00") != std::string::npos);
  const auto tab_pos = json.find("\"tab_notes\":[");
  OVT_EXPECT_TRUE(tab_pos != std::string::npos);
  const auto bend_in_tab =
      json.find("\"pitch_bends\":[{\"time_sec\":", tab_pos);
  OVT_EXPECT_TRUE(bend_in_tab != std::string::npos);
}

OVT_TEST(LiveAnalyzerLogBandParityMonoSkipTabAndWindowSearch) {
  constexpr int kSampleRate = 16000;
  auto mono = overtone::core::SynthNotes(
      {{0.0, 0.9, 60, 0.45f, 3},
       {0.0, 0.9, 64, 0.45f, 3},
       {1.0, 1.9, 67, 0.45f, 3}},
      kSampleRate, 2.0);
  overtone::core::AudioBuffer drums;
  drums.sample_rate = kSampleRate;
  drums.channels = 1;
  drums.samples.assign(mono.samples.size(), 0.0f);
  for (int b = 0; b < 4; ++b) {
    overtone::core::AddDrumHit(drums, 0.5 * b, "kick", 0.5f);
  }
  for (std::size_t i = 0; i < mono.samples.size(); ++i) {
    mono.samples[i] += drums.samples[i];
  }
  mono.Normalize(0.9f);

  overtone::analysis::LiveAnalyzerConfig cfg;
  cfg.separator_backend = "hpss";
  cfg.transcriber_backend = "poly";
  cfg.tab_width_chars = 0;  // Skip scrolling ASCII tab rendering.
  overtone::analysis::LiveAnalyzer analyzer(mono, cfg);

  OVT_EXPECT_TRUE(analyzer.beat_grid().bpm > 0.0);
  OVT_EXPECT_TRUE(std::isfinite(analyzer.beat_grid().bpm));

  const auto snap0 = analyzer.AnalyzeFrame(0.4, 0);
  const auto snap1 = analyzer.AnalyzeFrame(1.2, 1);
  OVT_EXPECT_TRUE(snap0.notation.scrolling_ascii_tab.empty());
  OVT_EXPECT_TRUE(snap1.notation.scrolling_ascii_tab.empty());
  OVT_EXPECT_EQ(snap0.spectrum.freq_hz.size(),
                static_cast<std::size_t>(cfg.display_bands));
  OVT_EXPECT_EQ(snap0.spectrum.fft_db.size(), snap0.spectrum.freq_hz.size());

  // Verify precomputed log-band center frequencies match exact formula.
  const double nyquist = 0.5 * static_cast<double>(snap0.spectrum.sample_rate);
  const double f_lo =
      std::max(20.0, static_cast<double>(snap0.spectrum.min_hz));
  const double f_hi = std::max(
      f_lo + 1.0,
      std::min(nyquist, static_cast<double>(snap0.spectrum.max_hz)));
  const double log_ratio = std::log(f_hi / f_lo);
  for (int i = 0; i < cfg.display_bands; ++i) {
    const double t0 =
        static_cast<double>(i) / static_cast<double>(cfg.display_bands);
    const double t1 =
        static_cast<double>(i + 1) / static_cast<double>(cfg.display_bands);
    const float expected_center = static_cast<float>(
        std::sqrt((f_lo * std::exp(t0 * log_ratio)) *
                  (f_lo * std::exp(t1 * log_ratio))));
    OVT_EXPECT_NEAR(snap0.spectrum.freq_hz[static_cast<std::size_t>(i)],
                    expected_center, 1e-4f);
    OVT_EXPECT_NEAR(snap1.spectrum.freq_hz[static_cast<std::size_t>(i)],
                    expected_center, 1e-4f);
  }

  // Verify binary-searched window retains a long sustained note.
  const std::vector<overtone::core::NoteEvent> sustained = {
      {0.0, 2.0, 60, 0.8f, 0.9f, "guitar", {}},
      {1.8, 2.0, 67, 0.8f, 0.9f, "guitar", {}},
  };
  analyzer.ApplyEditedNotes(sustained, nullptr, true);
  const auto snap_mid = analyzer.AnalyzeFrame(1.4, 2);
  bool found_sustained = false;
  for (const auto& n : snap_mid.active_notes) {
    if (n.midi_pitch == 60 && n.is_active_now) found_sustained = true;
  }
  OVT_EXPECT_TRUE(found_sustained);
}

OVT_TEST(MultiCueStemPresenceScorerDetectsCleanAndRejectsBleed) {
  constexpr int kSampleRate = 16000;
  constexpr double kDurSec = 2.0;

  const auto vocals = overtone::core::SynthNotes(
      {{0.0, 1.8, 69, 0.35f, 4}}, kSampleRate, kDurSec);  // A4 (440 Hz)
  const auto bass = overtone::core::SynthNotes(
      {{0.0, 1.8, 40, 0.40f, 2}}, kSampleRate, kDurSec);  // E2 (82 Hz)
  const auto guitar = overtone::core::SynthNotes(
      {{0.0, 1.8, 59, 0.35f, 4}}, kSampleRate, kDurSec);  // B3 (247 Hz)
  const auto piano = overtone::core::SynthNotes(
      {{0.0, 1.8, 60, 0.30f, 3}, {0.0, 1.8, 64, 0.30f, 3}},
      kSampleRate, kDurSec);

  overtone::core::AudioBuffer drums;
  drums.sample_rate = kSampleRate;
  drums.channels = 1;
  drums.samples.assign(vocals.samples.size(), 0.0f);
  for (int i = 0; i < 4; ++i) {
    overtone::core::AddDrumHit(drums, 0.5 * static_cast<double>(i), "kick",
                               0.6f);
    if (i % 2 == 1) {
      overtone::core::AddDrumHit(drums, 0.5 * static_cast<double>(i), "snare",
                                 0.4f);
    }
  }

  overtone::core::AudioBuffer mix;
  mix.sample_rate = kSampleRate;
  mix.channels = 1;
  mix.samples.resize(vocals.samples.size(), 0.0f);
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    mix.samples[i] = vocals.samples[i] + bass.samples[i] + guitar.samples[i] +
                     piano.samples[i] + drums.samples[i];
  }
  mix.Normalize(0.9f);

  const auto check_clean = [&](const overtone::core::AudioBuffer& stem,
                               const char* name) {
    const auto feat =
        overtone::analysis::ComputeStemAcousticFeatures(stem, mix, name);
    const auto res = overtone::analysis::EvaluateStemPresence(feat, name, 0.1f);
    OVT_EXPECT_TRUE(res.present);
    OVT_EXPECT_TRUE(res.confidence > 0.5f);
  };
  check_clean(vocals, "vocals");
  check_clean(bass, "bass");
  check_clean(guitar, "guitar");
  check_clean(piano, "piano");

  // Broadband white-noise bleed in harmonic stems must be rejected.
  overtone::core::AudioBuffer silence;
  silence.sample_rate = kSampleRate;
  silence.channels = 1;
  silence.samples.assign(mix.samples.size(), 0.0f);
  const auto noise = overtone::core::AddWhiteNoiseSnr(
      overtone::core::SynthNotes({{0.0, kDurSec, 60, 0.1f, 1}}, kSampleRate,
                                 kDurSec),
      -30.0, 123);
  for (const char* name : {"vocals", "guitar", "piano"}) {
    const auto feat =
        overtone::analysis::ComputeStemAcousticFeatures(noise, mix, name);
    const auto res = overtone::analysis::EvaluateStemPresence(feat, name, 0.3f);
    OVT_EXPECT_TRUE(!res.present);
    OVT_EXPECT_TRUE(res.confidence < 0.35f);
  }

  // Quiet broadband guitar leakage below 15% of other_rms rejected cleanly.
  overtone::core::AudioBuffer quiet_noise = noise;
  for (float& s : quiet_noise.samples) s *= 0.25f;
  const auto leak_feat = overtone::analysis::ComputeStemAcousticFeatures(
      quiet_noise, mix, "guitar");
  const auto leak_res = overtone::analysis::EvaluateStemPresence(
      leak_feat, "guitar", 0.5f);
  OVT_EXPECT_TRUE(!leak_res.present);
  OVT_EXPECT_TRUE(leak_res.confidence <= 0.20f);

  // Percussive kick+snare track detected as drums even with high flatness.
  const auto drum_feat =
      overtone::analysis::ComputeStemAcousticFeatures(drums, mix, "drums");
  const auto drum_res =
      overtone::analysis::EvaluateStemPresence(drum_feat, "drums");
  OVT_EXPECT_TRUE(drum_res.present);
  OVT_EXPECT_TRUE(drum_res.confidence > 0.5f);

  // Sparse-but-clean vocal phrase (~5% active of a 4s track) detected cleanly.
  const auto sparse_vocal = overtone::core::SynthNotes(
      {{1.0, 1.2, 69, 0.45f, 4}}, kSampleRate, 4.0);
  const auto sparse_mix = overtone::core::SynthNotes(
      {{0.0, 3.9, 48, 0.25f, 3}, {1.0, 1.2, 69, 0.45f, 4}}, kSampleRate, 4.0);
  const auto sp_feat = overtone::analysis::ComputeStemAcousticFeatures(
      sparse_vocal, sparse_mix, "vocals");
  const auto sp_res =
      overtone::analysis::EvaluateStemPresence(sp_feat, "vocals");
  OVT_EXPECT_TRUE(sp_res.present);
  OVT_EXPECT_TRUE(sp_res.confidence >= 0.45f);

  // Silence rejected cleanly with zero confidence.
  const auto sil_feat =
      overtone::analysis::ComputeStemAcousticFeatures(silence, mix, "vocals");
  const auto sil_res =
      overtone::analysis::EvaluateStemPresence(sil_feat, "vocals");
  OVT_EXPECT_TRUE(!sil_res.present);
  OVT_EXPECT_NEAR(sil_res.confidence, 0.0f, 1e-6f);

  // LiveAnalyzer populates stem_confidence_ alongside stem_presence_.
  overtone::analysis::LiveAnalyzerConfig cfg;
  OVT_EXPECT_TRUE(cfg.separator_vocal_model_path.empty());
  OVT_EXPECT_EQ(cfg.separator_shifts, 0);
  OVT_EXPECT_NEAR(cfg.separator_overlap, 0.25f, 1e-6f);
  OVT_EXPECT_TRUE(!cfg.separator_stereo_swap);
  overtone::analysis::LiveAnalyzer analyzer(mix, cfg);
  OVT_EXPECT_EQ(analyzer.stem_confidence().size(),
                analyzer.stem_presence().size());
  for (const auto& [name, present] : analyzer.stem_presence()) {
    (void)present;
    const auto it = analyzer.stem_confidence().find(name);
    OVT_EXPECT_TRUE(it != analyzer.stem_confidence().end());
    OVT_EXPECT_TRUE(it->second >= 0.0f && it->second <= 1.0f);
  }
}

OVT_MAIN()
