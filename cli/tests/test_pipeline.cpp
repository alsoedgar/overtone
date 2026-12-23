#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

#include "overtone/analysis/json_writer.h"
#include "overtone/analysis/live_analyzer.h"
#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/audio_io.h"
#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/core/wav.h"
#include "overtone/notation/ascii_tab.h"
#include "overtone/notation/beat_tracker.h"
#include "overtone/notation/key_estimator.h"
#include "overtone/notation/musicxml_writer.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"
#include "overtone/recognition/database.h"
#include "overtone/separation/hpss_separator.h"
#include "overtone/terminal_viz/renderer.h"
#include "overtone/test/check.h"
#include "overtone/transcription/midi_writer.h"
#include "overtone/transcription/polyphonic_transcriber.h"
#include "overtone/transcription/yin_tracker.h"
#include "overtone/unet_separator/spectral_unet.h"

using overtone::cnn_transcriber::CqtCnnTranscriber;
using overtone::core::AddDrumHit;
using overtone::core::AddWhiteNoiseSnr;
using overtone::core::AudioBuffer;
using overtone::core::SynthNotes;
using overtone::notation::EstimateKey;
using overtone::notation::GuitarStandardTuning;
using overtone::notation::MusicXmlOptions;
using overtone::notation::QuantizeNotes;
using overtone::notation::RenderAsciiTab;
using overtone::notation::RenderMusicXml;
using overtone::notation::SolveTablature;
using overtone::notation::TrackBeats;
using overtone::recognition::FingerprintDatabase;
using overtone::separation::HpssSeparator;
using overtone::transcription::MidiWriteOptions;
using overtone::transcription::PolyphonicTranscriber;
using overtone::transcription::WriteMidiFile;
using overtone::transcription::YinTranscriber;
using overtone::unet_separator::UNetSeparator;

OVT_TEST(end_to_end_pipeline_all_four_stages) {
  constexpr int kSampleRate = 16000;
  constexpr double kDurationSec = 4.0;

  const AudioBuffer melody = SynthNotes(
      {{0.0, 0.45, 60, 0.40f, 3},
       {0.5, 0.95, 64, 0.40f, 3},
       {1.0, 1.45, 67, 0.40f, 3},
       {1.5, 1.95, 72, 0.40f, 3},
       {2.0, 2.45, 67, 0.40f, 3},
       {2.5, 2.95, 64, 0.40f, 3},
       {3.0, 3.90, 60, 0.40f, 3}},
      kSampleRate, kDurationSec);
  const AudioBuffer bass = SynthNotes(
      {{0.0, 1.95, 48, 0.35f, 3}, {2.0, 3.95, 43, 0.35f, 3}}, kSampleRate,
      kDurationSec);
  const AudioBuffer chord = SynthNotes(
      {{0.0, 1.95, 60, 0.25f, 4},
       {0.0, 1.95, 64, 0.25f, 4},
       {0.0, 1.95, 67, 0.25f, 4},
       {2.0, 3.95, 55, 0.25f, 4},
       {2.0, 3.95, 59, 0.25f, 4},
       {2.0, 3.95, 62, 0.25f, 4}},
      kSampleRate, kDurationSec);
  AudioBuffer drums;
  drums.sample_rate = kSampleRate;
  drums.channels = 1;
  drums.samples.assign(melody.samples.size(), 0.0f);
  for (int b = 0; b < 8; ++b) {
    AddDrumHit(drums, 0.5 * static_cast<double>(b), "kick", 0.35f);
    if (b % 2 == 1) {
      AddDrumHit(drums, 0.5 * static_cast<double>(b), "snare", 0.22f);
    }
  }

  AudioBuffer mix;
  mix.sample_rate = kSampleRate;
  mix.channels = 1;
  mix.samples.resize(melody.samples.size(), 0.0f);
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    mix.samples[i] = melody.samples[i] + bass.samples[i] + chord.samples[i] +
                     drums.samples[i];
  }
  mix.Normalize(0.9f);

  // Stage 1: Shazam-style noisy offset recognition.
  FingerprintDatabase db;
  db.AddTrack("Decoy", bass);
  db.AddTrack("TargetSong", mix);
  const AudioBuffer query = AddWhiteNoiseSnr(mix.Slice(0.75, 3.25), 5.0, 123);
  const auto matches = db.Match(query, 2);
  OVT_EXPECT_TRUE(!matches.empty());
  OVT_EXPECT_EQ(matches[0].title, std::string("TargetSong"));
  OVT_EXPECT_NEAR(matches[0].offset_sec, 0.75, 0.20);

  // Stage 2: HPSS baseline and trained U-Net stem separation.
  const auto hpss_stems = HpssSeparator().Separate(mix);
  OVT_EXPECT_EQ(hpss_stems.vocals.num_frames(), mix.num_frames());
  UNetSeparator unet(OVT_DEFAULT_UNET_MODEL);
  const auto unet_stems = unet.Separate(mix);
  OVT_EXPECT_EQ(unet_stems.vocals.num_frames(), mix.num_frames());
  OVT_EXPECT_EQ(unet_stems.bass.num_frames(), mix.num_frames());
  OVT_EXPECT_EQ(unet_stems.drums.num_frames(), mix.num_frames());
  OVT_EXPECT_EQ(unet_stems.other.num_frames(), mix.num_frames());

  // Stage 3: YIN, polyphonic salience, and trained CQT CNN transcription.
  const auto yin_notes = YinTranscriber().Transcribe(melody, "vocals");
  OVT_EXPECT_TRUE(yin_notes.size() >= 6);

  const auto poly_notes = PolyphonicTranscriber().Transcribe(chord, "guitar");
  std::set<int> poly_pcs;
  for (const auto& n : poly_notes) poly_pcs.insert(n.midi_pitch % 12);
  OVT_EXPECT_TRUE(poly_pcs.count(0) > 0 && poly_pcs.count(4) > 0 &&
                  poly_pcs.count(7) > 0);

  CqtCnnTranscriber cnn(OVT_DEFAULT_CNN_MODEL);
  const auto cnn_notes = cnn.Transcribe(melody, "vocals");
  OVT_EXPECT_TRUE(cnn_notes.size() >= 5);

  const auto midi_path =
      (std::filesystem::temp_directory_path() / "ovt_pipeline_test.mid")
          .string();
  WriteMidiFile(midi_path, poly_notes, MidiWriteOptions{});
  OVT_EXPECT_TRUE(std::filesystem::file_size(midi_path) > 20);
  std::filesystem::remove(midi_path);

  // Stage 4: Beat tracking, key estimation, quantization, Viterbi tab, XML.
  // Accept exact 120 BPM or its 60 BPM half-tempo octave on a 2-bar
  // chord/backbeat loop.
  const auto grid = TrackBeats(mix);
  const bool tempo_matches =
      std::abs(grid.bpm - 120.0) <= 5.0 || std::abs(grid.bpm - 60.0) <= 3.0;
  OVT_EXPECT_TRUE(tempo_matches);

  // The C-E-G-C-G-E-C melody resolves unambiguously to C major.
  const auto key = EstimateKey(yin_notes);
  OVT_EXPECT_EQ(key.tonic_pitch_class, 0);
  OVT_EXPECT_TRUE(!key.is_minor);

  const auto score = QuantizeNotes(poly_notes, grid, key);
  const auto tuning = GuitarStandardTuning();
  const auto tab_notes = SolveTablature(score, tuning);
  OVT_EXPECT_TRUE(!tab_notes.empty());
  for (const auto& tn : tab_notes) {
    OVT_EXPECT_EQ(
        tuning.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
            tn.fret,
        tn.midi_pitch);
  }

  MusicXmlOptions xml_opts;
  xml_opts.title = "Pipeline Integration";
  xml_opts.tuning = tuning;
  const std::string xml = RenderMusicXml(score, tab_notes, xml_opts);
  OVT_EXPECT_TRUE(xml.find("version=\"4.0\"") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<staff-details lines=\"6\">") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<fret>") != std::string::npos);

  const std::string ascii =
      RenderAsciiTab(tab_notes, tuning, score.divisions, 4);
  OVT_EXPECT_TRUE(ascii.find("e|") != std::string::npos);
  OVT_EXPECT_TRUE(ascii.find("E|") != std::string::npos);
}

OVT_TEST(live_analyzer_and_terminal_viz_integration) {
  const AudioBuffer audio = SynthNotes(
      {{0.0, 0.9, 60, 0.4f, 3},
       {0.0, 0.9, 64, 0.4f, 3},
       {0.0, 0.9, 67, 0.4f, 3},
       {1.0, 1.9, 55, 0.4f, 3},
       {1.0, 1.9, 59, 0.4f, 3},
       {1.0, 1.9, 62, 0.4f, 3}},
      16000, 2.0);
  const auto wav_path =
      (std::filesystem::temp_directory_path() / "ovt_live_int.wav").string();
  overtone::core::WriteWavPcm16(wav_path, audio);
  const AudioBuffer loaded = overtone::core::ReadAudio(wav_path);
  std::filesystem::remove(wav_path);

  overtone::analysis::LiveAnalyzerConfig cfg;
  cfg.track_title = "Integration Live";
  overtone::analysis::LiveAnalyzer analyzer(loaded, cfg);
  const auto snap = analyzer.AnalyzeFrame(0.35, 1);
  OVT_EXPECT_TRUE(!snap.dominant_freqs.empty());
  const std::string json = overtone::analysis::SnapshotToJson(snap);
  OVT_EXPECT_TRUE(json.find("\"track_title\":\"Integration Live\"") !=
                  std::string::npos);

  overtone::terminal_viz::RenderOptions ropts;
  ropts.use_ansi = false;
  ropts.use_utf8 = false;
  const std::string frame =
      overtone::terminal_viz::RenderSnapshotFrame(snap, ropts);
  OVT_EXPECT_TRUE(frame.find("OVERTONE") != std::string::npos);
  OVT_EXPECT_TRUE(frame.find("FREQS") != std::string::npos);
}

OVT_TEST(live_analyzer_reports_cpu_provider_for_builtin_backends) {
  const AudioBuffer audio = SynthNotes({{0.0, 0.9, 60, 0.4f, 3},
                                        {0.0, 0.9, 64, 0.4f, 3},
                                        {0.0, 0.9, 67, 0.4f, 3}},
                                       16000, 1.0);

  overtone::analysis::LiveAnalyzerConfig hpss_cfg;
  hpss_cfg.separator_backend = "hpss";
  hpss_cfg.transcriber_backend = "poly";
  const overtone::analysis::LiveAnalyzer hpss_analyzer(audio, hpss_cfg);
  OVT_EXPECT_EQ(hpss_analyzer.separator_provider(), std::string("CPU"));
  OVT_EXPECT_EQ(hpss_analyzer.transcriber_provider(), std::string("CPU"));
  OVT_EXPECT_EQ(hpss_analyzer.active_onnx_provider(), std::string("none"));
  OVT_EXPECT_EQ(hpss_analyzer.separator_fallback_from(), std::string("none"));
  OVT_EXPECT_EQ(hpss_analyzer.transcriber_fallback_from(), std::string("none"));

  const std::string full_json =
      overtone::analysis::FullScoreToJson(hpss_analyzer);
  OVT_EXPECT_TRUE(full_json.find("\"separator_provider\":\"CPU\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(full_json.find("\"transcriber_provider\":\"CPU\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(full_json.find("\"provider\":\"none\"") != std::string::npos);
  OVT_EXPECT_TRUE(full_json.find("\"separator_fallback_from\":\"none\"") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(full_json.find("\"transcriber_fallback_from\":\"none\"") !=
                  std::string::npos);

  overtone::analysis::LiveAnalyzerConfig unet_cfg;
  unet_cfg.separator_backend = "unet";
  unet_cfg.separator_model_path = OVT_DEFAULT_UNET_MODEL;
  unet_cfg.transcriber_backend = "cnn";
  unet_cfg.transcriber_model_path = OVT_DEFAULT_CNN_MODEL;
  const overtone::analysis::LiveAnalyzer unet_analyzer(audio, unet_cfg);
  OVT_EXPECT_EQ(unet_analyzer.separator_provider(), std::string("CPU"));
  OVT_EXPECT_EQ(unet_analyzer.transcriber_provider(), std::string("CPU"));
  OVT_EXPECT_EQ(unet_analyzer.active_onnx_provider(), std::string("none"));

  const overtone::analysis::LiveAnalyzer empty_analyzer(AudioBuffer{},
                                                        hpss_cfg);
  OVT_EXPECT_EQ(empty_analyzer.separator_provider(), std::string("none"));
  OVT_EXPECT_EQ(empty_analyzer.transcriber_provider(), std::string("none"));
  OVT_EXPECT_EQ(empty_analyzer.active_onnx_provider(), std::string("none"));
}

OVT_MAIN()
