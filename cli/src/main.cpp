#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/dsp.h"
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
#include "overtone/spectral/cqt.h"
#include "overtone/transcription/midi_writer.h"
#include "overtone/transcription/polyphonic_transcriber.h"
#include "overtone/transcription/yin_tracker.h"
#include "overtone/unet_separator/spectral_unet.h"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using overtone::cnn_transcriber::CqtCnnTranscriber;
using overtone::core::AddDrumHit;
using overtone::core::AddWhiteNoiseSnr;
using overtone::core::AudioBuffer;
using overtone::core::MidiToNoteName;
using overtone::core::NoteEvent;
using overtone::core::ReadWav;
using overtone::core::Separator;
using overtone::core::StemSet;
using overtone::core::SynthNotes;
using overtone::core::Transcriber;
using overtone::core::WriteWavPcm16;
using overtone::notation::BassStandardTuning;
using overtone::notation::EstimateKey;
using overtone::notation::GuitarDropDTuning;
using overtone::notation::GuitarStandardTuning;
using overtone::notation::MusicXmlOptions;
using overtone::notation::QuantizeNotes;
using overtone::notation::RenderAsciiTab;
using overtone::notation::SolveTablature;
using overtone::notation::TrackBeats;
using overtone::notation::Tuning;
using overtone::notation::UkuleleStandardTuning;
using overtone::notation::WriteMusicXml;
using overtone::recognition::FingerprintDatabase;
using overtone::separation::HpssSeparator;
using overtone::transcription::MidiWriteOptions;
using overtone::transcription::PolyphonicTranscriber;
using overtone::transcription::WriteMidiFile;
using overtone::transcription::YinTranscriber;
using overtone::unet_separator::EvaluateSdrDb;
using overtone::unet_separator::UNetSeparator;

namespace fs = std::filesystem;

std::string GetFlagValue(int argc, char** argv, const std::string& flag,
                         const std::string& default_value = {}) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == flag) {
      return argv[i + 1];
    }
  }
  return default_value;
}

Tuning ResolveTuning(const std::string& instrument) {
  if (instrument == "dropd") return GuitarDropDTuning();
  if (instrument == "bass") return BassStandardTuning();
  if (instrument == "ukulele") return UkuleleStandardTuning();
  return GuitarStandardTuning();
}

std::unique_ptr<Separator> MakeSeparator(const std::string& backend,
                                         const std::string& model_path) {
  if (backend == "unet") {
    const std::string path =
        model_path.empty() ? std::string(OVT_DEFAULT_UNET_MODEL) : model_path;
    return std::make_unique<UNetSeparator>(path);
  }
  if (backend == "hpss") {
    return std::make_unique<HpssSeparator>();
  }
  throw std::invalid_argument("Unknown separator backend: " + backend +
                              " (expected hpss or unet)");
}

std::unique_ptr<Transcriber> MakeTranscriber(const std::string& backend,
                                             const std::string& model_path) {
  if (backend == "yin") return std::make_unique<YinTranscriber>();
  if (backend == "poly") return std::make_unique<PolyphonicTranscriber>();
  if (backend == "cnn") {
    const std::string path =
        model_path.empty() ? std::string(OVT_DEFAULT_CNN_MODEL) : model_path;
    return std::make_unique<CqtCnnTranscriber>(path);
  }
  throw std::invalid_argument("Unknown transcriber backend: " + backend +
                              " (expected yin, poly, or cnn)");
}

void SaveStems(const StemSet& stems, const fs::path& out_dir) {
  fs::create_directories(out_dir);
  WriteWavPcm16((out_dir / "vocals.wav").string(), stems.vocals);
  WriteWavPcm16((out_dir / "bass.wav").string(), stems.bass);
  WriteWavPcm16((out_dir / "drums.wav").string(), stems.drums);
  WriteWavPcm16((out_dir / "other.wav").string(), stems.other);
}

void PrintUsage() {
  std::cout
      << "Usage:\n"
      << "  overtone index <db_path> <wav_path> <title>\n"
      << "  overtone recognize <db_path> <query_wav>\n"
      << "  overtone separate <input_wav> <out_dir> [--backend hpss|unet] "
         "[--model path]\n"
      << "  overtone transcribe <input_wav> <out_midi> "
         "[--backend yin|poly|cnn] [--model path]\n"
      << "  overtone score <input_wav> <out_musicxml> "
         "[--instrument guitar|dropd|bass|ukulele] [--backend yin|poly|cnn] "
         "[--model path]\n"
      << "  overtone pipeline <input_wav> <out_dir> "
         "[--instrument guitar|dropd|bass|ukulele] [--sep hpss|unet] "
         "[--transcribe yin|poly|cnn]\n"
      << "  overtone demo <out_dir>\n";
}

int CmdIndex(int argc, char** argv) {
  if (argc < 5) {
    PrintUsage();
    return 1;
  }
  const std::string db_path = argv[2];
  const std::string wav_path = argv[3];
  const std::string title = argv[4];

  FingerprintDatabase db;
  if (fs::exists(db_path)) {
    db.Load(db_path);
  }
  const AudioBuffer audio = ReadWav(wav_path);
  const std::uint32_t track_id = db.AddTrack(title, audio);
  db.Save(db_path);

  std::cout << "Indexed track_id=" << track_id << " title=\"" << title
            << "\" tracks=" << db.num_tracks() << " hashes=" << db.num_hashes()
            << "\n";
  return 0;
}

int CmdRecognize(int argc, char** argv) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  FingerprintDatabase db;
  db.Load(argv[2]);
  const AudioBuffer query = ReadWav(argv[3]);
  const auto matches = db.Match(query, 5);
  if (matches.empty()) {
    std::cout << "No matching tracks found.\n";
    return 0;
  }
  std::cout << std::fixed << std::setprecision(3);
  for (const auto& m : matches) {
    std::cout << m.title << " | id=" << m.track_id
              << " | aligned_hits=" << m.aligned_hits
              << " | total_hits=" << m.total_hash_hits
              << " | offset_sec=" << m.offset_sec
              << " | confidence=" << m.confidence << "\n";
  }
  return 0;
}

int CmdSeparate(int argc, char** argv) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  const std::string backend = GetFlagValue(argc, argv, "--backend", "hpss");
  const std::string model = GetFlagValue(argc, argv, "--model");
  const AudioBuffer mix = ReadWav(argv[2]);
  const auto sep = MakeSeparator(backend, model);
  const StemSet stems = sep->Separate(mix);
  SaveStems(stems, argv[3]);
  std::cout << "Separated stems with " << sep->Name() << " into " << argv[3]
            << "\n";
  return 0;
}

int CmdTranscribe(int argc, char** argv) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  const std::string backend = GetFlagValue(argc, argv, "--backend", "poly");
  const std::string model = GetFlagValue(argc, argv, "--model");
  const AudioBuffer audio = ReadWav(argv[2]);
  const auto transcriber = MakeTranscriber(backend, model);
  const auto grid = TrackBeats(audio);
  const auto notes = transcriber->Transcribe(audio, "other");
  MidiWriteOptions opts;
  opts.bpm = grid.bpm;
  WriteMidiFile(argv[3], notes, opts);
  std::cout << "Transcribed " << notes.size() << " notes with "
            << transcriber->Name() << " (bpm=" << std::fixed
            << std::setprecision(1) << grid.bpm << ") -> " << argv[3] << "\n";
  return 0;
}

int CmdScore(int argc, char** argv) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  const std::string instrument =
      GetFlagValue(argc, argv, "--instrument", "guitar");
  const std::string backend = GetFlagValue(argc, argv, "--backend", "poly");
  const std::string model = GetFlagValue(argc, argv, "--model");
  const Tuning tuning = ResolveTuning(instrument);
  const AudioBuffer audio = ReadWav(argv[2]);
  const auto transcriber = MakeTranscriber(backend, model);

  const auto grid = TrackBeats(audio);
  const auto notes = transcriber->Transcribe(audio, instrument);
  const auto key = EstimateKey(notes);
  const auto score = QuantizeNotes(notes, grid, key);
  const auto tab_notes = SolveTablature(score, tuning);

  MusicXmlOptions xml_opts;
  xml_opts.title = fs::path(argv[2]).stem().string();
  xml_opts.part_name = tuning.name;
  xml_opts.include_tab = true;
  xml_opts.tuning = tuning;
  if (!WriteMusicXml(argv[3], score, tab_notes, xml_opts)) {
    throw std::runtime_error("Failed to write MusicXML file: " +
                             std::string(argv[3]));
  }

  std::cout << "Key: " << key.Name() << " | Tempo: " << std::fixed
            << std::setprecision(1) << grid.bpm << " BPM | Notes: "
            << notes.size() << " | Tab positions: " << tab_notes.size() << "\n";
  std::cout << RenderAsciiTab(tab_notes, tuning, score.divisions,
                              grid.time_signature.numerator)
            << "\n";
  return 0;
}

int CmdPipeline(int argc, char** argv) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  const fs::path out_dir = argv[3];
  fs::create_directories(out_dir);
  const std::string instrument =
      GetFlagValue(argc, argv, "--instrument", "guitar");
  const std::string sep_backend = GetFlagValue(argc, argv, "--sep", "hpss");
  const std::string tr_backend =
      GetFlagValue(argc, argv, "--transcribe", "poly");
  const std::string sep_model = GetFlagValue(argc, argv, "--sep-model");
  const std::string tr_model = GetFlagValue(argc, argv, "--transcribe-model");

  const AudioBuffer mix = ReadWav(argv[2]);
  const auto separator = MakeSeparator(sep_backend, sep_model);
  const StemSet stems = separator->Separate(mix);
  SaveStems(stems, out_dir / "stems");

  const auto grid = TrackBeats(mix);
  const auto transcriber = MakeTranscriber(tr_backend, tr_model);
  const auto harmony_notes = transcriber->Transcribe(stems.other, instrument);
  const auto vocal_notes = transcriber->Transcribe(stems.vocals, "vocals");
  const auto bass_notes = YinTranscriber().Transcribe(stems.bass, "bass");
  const auto key = EstimateKey(harmony_notes.empty() ? vocal_notes : harmony_notes);

  MidiWriteOptions midi_opts;
  midi_opts.bpm = grid.bpm;
  WriteMidiFile((out_dir / "other.mid").string(), harmony_notes, midi_opts);
  WriteMidiFile((out_dir / "vocals.mid").string(), vocal_notes, midi_opts);
  WriteMidiFile((out_dir / "bass.mid").string(), bass_notes, midi_opts);

  const Tuning tuning = ResolveTuning(instrument);
  const auto& target_notes =
      (instrument == "bass" && !bass_notes.empty()) ? bass_notes : harmony_notes;
  const auto score = QuantizeNotes(target_notes, grid, key);
  const auto tab_notes = SolveTablature(score, tuning);

  MusicXmlOptions xml_opts;
  xml_opts.title = fs::path(argv[2]).stem().string();
  xml_opts.part_name = tuning.name;
  xml_opts.include_tab = true;
  xml_opts.tuning = tuning;
  WriteMusicXml((out_dir / "score.musicxml").string(), score, tab_notes,
                xml_opts);

  std::cout << "Pipeline finished via " << separator->Name() << " + "
            << transcriber->Name() << "\n";
  std::cout << "Tempo: " << std::fixed << std::setprecision(1) << grid.bpm
            << " BPM | Key: " << key.Name()
            << " | Notes (other/vocals/bass): " << harmony_notes.size() << "/"
            << vocal_notes.size() << "/" << bass_notes.size() << "\n";
  std::cout << RenderAsciiTab(tab_notes, tuning, score.divisions,
                              grid.time_signature.numerator)
            << "\n";
  return 0;
}

int CmdDemo(int argc, char** argv) {
  if (argc < 3) {
    PrintUsage();
    return 1;
  }
  const fs::path out_dir = argv[2];
  fs::create_directories(out_dir);

  constexpr int kSampleRate = 16000;
  constexpr double kDurationSec = 4.0;

  // Build a deterministic 120 BPM C-major progression with separable stems.
  const AudioBuffer vocals = SynthNotes(
      {{0.0, 0.45, 64, 0.35f, 4},
       {0.5, 0.95, 67, 0.35f, 4},
       {1.0, 1.45, 69, 0.35f, 4},
       {1.5, 1.95, 67, 0.35f, 4},
       {2.0, 2.45, 64, 0.35f, 4},
       {2.5, 2.95, 62, 0.35f, 4},
       {3.0, 3.90, 60, 0.35f, 4}},
      kSampleRate, kDurationSec);
  const AudioBuffer bass = SynthNotes(
      {{0.0, 1.95, 48, 0.38f, 3}, {2.0, 3.95, 43, 0.38f, 3}}, kSampleRate,
      kDurationSec);
  const AudioBuffer other = SynthNotes(
      {{0.0, 1.95, 60, 0.20f, 4},
       {0.0, 1.95, 64, 0.20f, 4},
       {0.0, 1.95, 67, 0.20f, 4},
       {2.0, 3.95, 55, 0.20f, 4},
       {2.0, 3.95, 59, 0.20f, 4},
       {2.0, 3.95, 62, 0.20f, 4}},
      kSampleRate, kDurationSec);
  AudioBuffer drums;
  drums.sample_rate = kSampleRate;
  drums.channels = 1;
  drums.samples.assign(vocals.samples.size(), 0.0f);
  for (int b = 0; b < 8; ++b) {
    AddDrumHit(drums, 0.5 * static_cast<double>(b), "kick", 0.35f);
    if (b % 2 == 1) {
      AddDrumHit(drums, 0.5 * static_cast<double>(b), "snare", 0.22f);
    }
    AddDrumHit(drums, 0.5 * static_cast<double>(b) + 0.25, "hihat", 0.14f);
  }

  AudioBuffer mix;
  mix.sample_rate = kSampleRate;
  mix.channels = 1;
  mix.samples.resize(vocals.samples.size(), 0.0f);
  for (std::size_t i = 0; i < mix.samples.size(); ++i) {
    mix.samples[i] = vocals.samples[i] + bass.samples[i] + other.samples[i] +
                     drums.samples[i];
  }
  mix.Normalize(0.9f);
  WriteWavPcm16((out_dir / "demo_mix.wav").string(), mix);

  // Stage 1: Shazam-style recognition under 5 dB white noise.
  FingerprintDatabase db;
  db.AddTrack("Decoy-Am", SynthNotes({{0.0, 2.0, 57, 0.4f, 4},
                                      {0.5, 2.0, 60, 0.4f, 4},
                                      {1.0, 2.5, 64, 0.4f, 4},
                                      {1.5, 3.0, 69, 0.4f, 4}},
                                     kSampleRate, 3.5));
  db.AddTrack("Demo-C-Major", mix);
  const AudioBuffer query = AddWhiteNoiseSnr(mix.Slice(1.0, 3.5), 5.0, 99);
  const auto matches = db.Match(query, 2);

  std::cout << "=== Stage 1: Audio Recognition ===\n";
  if (!matches.empty()) {
    std::cout << "Top match: " << matches[0].title
              << " | offset=" << std::fixed << std::setprecision(2)
              << matches[0].offset_sec << "s | aligned_hits="
              << matches[0].aligned_hits << " | confidence="
              << std::setprecision(3) << matches[0].confidence << "\n";
  }

  // Stage 2: HPSS baseline and trained pure-C++20 U-Net separator.
  const StemSet hpss_stems = HpssSeparator().Separate(mix);
  SaveStems(hpss_stems, out_dir / "stems_hpss");
  UNetSeparator unet(OVT_DEFAULT_UNET_MODEL);
  const StemSet unet_stems = unet.Separate(mix);
  SaveStems(unet_stems, out_dir / "stems_unet");
  std::cout << "\n=== Stage 2: Stem Separation (SDR vs. clean vocals) ===\n";
  std::cout << std::fixed << std::setprecision(2)
            << "HPSS vocals SDR: " << EvaluateSdrDb(vocals, hpss_stems.vocals)
            << " dB | U-Net vocals SDR: "
            << EvaluateSdrDb(vocals, unet_stems.vocals) << " dB\n";

  // Stage 3: Polyphonic salience and trained CQT CNN transcription.
  const auto poly_notes = PolyphonicTranscriber().Transcribe(other, "guitar");
  CqtCnnTranscriber cnn(OVT_DEFAULT_CNN_MODEL);
  const auto cnn_notes = cnn.Transcribe(vocals, "vocals");
  const auto grid = TrackBeats(mix);
  MidiWriteOptions midi_opts;
  midi_opts.bpm = grid.bpm;
  WriteMidiFile((out_dir / "chords_poly.mid").string(), poly_notes, midi_opts);
  WriteMidiFile((out_dir / "melody_cnn.mid").string(), cnn_notes, midi_opts);

  std::cout << "\n=== Stage 3: Audio-to-MIDI Transcription ===\n";
  std::cout << "Polyphonic chord notes: " << poly_notes.size()
            << " | CNN melody notes: " << cnn_notes.size() << "\n";
  std::cout << "CNN melody pitches:";
  for (const auto& n : cnn_notes) {
    std::cout << " " << MidiToNoteName(n.midi_pitch);
  }
  std::cout << "\n";

  // Stage 4: Beat tracking, key estimation, quantization, Viterbi tab, XML.
  const auto key = EstimateKey(poly_notes);
  const auto score = QuantizeNotes(poly_notes, grid, key);
  const Tuning guitar = GuitarStandardTuning();
  const auto tab_notes = SolveTablature(score, guitar);
  MusicXmlOptions xml_opts;
  xml_opts.title = "Demo C Major";
  xml_opts.part_name = guitar.name;
  xml_opts.include_tab = true;
  xml_opts.tuning = guitar;
  WriteMusicXml((out_dir / "demo_score.musicxml").string(), score, tab_notes,
                xml_opts);

  std::cout << "\n=== Stage 4: Sheet Music & Guitar Tab ===\n";
  std::cout << "Tempo: " << std::fixed << std::setprecision(1) << grid.bpm
            << " BPM | Key: " << key.Name()
            << " | MusicXML: " << (out_dir / "demo_score.musicxml").string()
            << "\n";
  std::cout << RenderAsciiTab(tab_notes, guitar, score.divisions,
                              grid.time_signature.numerator)
            << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    PrintUsage();
    return 1;
  }
  try {
    const std::string cmd = argv[1];
    if (cmd == "index") return CmdIndex(argc, argv);
    if (cmd == "recognize") return CmdRecognize(argc, argv);
    if (cmd == "separate") return CmdSeparate(argc, argv);
    if (cmd == "transcribe") return CmdTranscribe(argc, argv);
    if (cmd == "score") return CmdScore(argc, argv);
    if (cmd == "pipeline") return CmdPipeline(argc, argv);
    if (cmd == "demo") return CmdDemo(argc, argv);
    PrintUsage();
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
