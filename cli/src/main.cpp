#include "overtone/analysis/json_writer.h"
#include "overtone/analysis/live_analyzer.h"
#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/audio_io.h"
#include "overtone/core/dsp.h"
#include "overtone/core/onnx_ep.h"
#include "overtone/core/process.h"
#include "overtone/core/synth.h"
#include "overtone/core/tool_discovery.h"
#include "overtone/core/types.h"
#include "overtone/core/wav.h"
#include "overtone/notation/ascii_tab.h"
#include "overtone/notation/beat_tracker.h"
#include "overtone/notation/chord_estimator.h"
#include "overtone/notation/key_estimator.h"
#include "overtone/notation/musicxml_writer.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"
#include "overtone/recognition/database.h"
#include "overtone/separation/hpss_separator.h"
#include "overtone/separation/onnx_demucs_separator.h"
#include "overtone/terminal_viz/renderer.h"
#include "overtone/terminal_viz/terminal_platform.h"
#include "overtone/transcription/basic_pitch_decoder.h"
#include "overtone/transcription/midi_writer.h"
#include "overtone/transcription/polyphonic_transcriber.h"
#include "overtone/transcription/yin_tracker.h"
#include "overtone/unet_separator/spectral_unet.h"

#ifdef OVT_USE_MINIAUDIO
#include "overtone/audio_capture/capture_device.h"
#endif

#ifdef OVT_BUILD_WEB
#include "overtone/web_ui/http_server.h"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32) && defined(OVT_BUILD_WEB)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

using overtone::analysis::LiveAnalyzer;
using overtone::analysis::LiveAnalyzerConfig;
using overtone::analysis::SnapshotToJson;
using overtone::cnn_transcriber::CqtCnnTranscriber;
using overtone::core::AddDrumHit;
using overtone::core::AddWhiteNoiseSnr;
using overtone::core::AudioBuffer;
using overtone::core::MidiToNoteName;
using overtone::core::NoteEvent;
using overtone::core::ReadAudio;
using overtone::core::Separator;
using overtone::core::StemSet;
using overtone::core::SynthNotes;
using overtone::core::Transcriber;
using overtone::core::WriteWavPcm16;
using overtone::notation::BassStandardTuning;
using overtone::notation::ChordEstimatorConfig;
using overtone::notation::EstimateChords;
using overtone::notation::EstimateChordsFromAudio;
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
using overtone::separation::OnnxDemucsSeparator;
using overtone::terminal_viz::InterruptRequested;
using overtone::terminal_viz::QueryTerminalSize;
using overtone::terminal_viz::RenderOptions;
using overtone::terminal_viz::RenderSnapshotFrame;
using overtone::terminal_viz::ShouldEnableAnsi;
using overtone::terminal_viz::TerminalSession;
using overtone::transcription::MidiWriteOptions;
using overtone::transcription::OnnxBasicPitchTranscriber;
using overtone::transcription::PolyphonicTranscriber;
using overtone::transcription::WriteMidiFile;
using overtone::transcription::YinTranscriber;
using overtone::unet_separator::EvaluateSdrDb;
using overtone::unet_separator::UNetSeparator;

namespace fs = std::filesystem;

constexpr float kMinStemRmsRatio = 0.05f;
constexpr char kOvertoneVersion[] = "0.4.0";

std::atomic<bool> g_stop_requested{false};

void OnStopSignal(int /*signum*/) { g_stop_requested.store(true); }

int ParseStrictInt(const std::string& s, const std::string& flag, int min_v,
                   int max_v) {
  std::size_t idx = 0;
  std::int64_t v = 0;
  try {
    v = std::stoll(s, &idx, 10);
  } catch (const std::exception&) {
    throw std::invalid_argument("Invalid integer for " + flag + ": " + s);
  }
  if (idx != s.size() || v < min_v || v > max_v) {
    throw std::invalid_argument("Out-of-range value for " + flag + ": " + s);
  }
  return static_cast<int>(v);
}

double ParseStrictDouble(const std::string& s, const std::string& flag,
                         double min_v, double max_v) {
  std::size_t idx = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &idx);
  } catch (const std::exception&) {
    throw std::invalid_argument("Invalid number for " + flag + ": " + s);
  }
  if (idx != s.size() || !std::isfinite(v) || v < min_v || v > max_v) {
    throw std::invalid_argument("Out-of-range value for " + flag + ": " + s);
  }
  return v;
}

std::string FindLivePositionalArg(int argc, char** argv) {
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--input" || a == "--device" || a == "--viz" ||
        a == "--json-out" || a == "--fps" || a == "--window-sec" ||
        a == "--speed" || a == "--max-frames" || a == "--sep" ||
        a == "--sep-model" || a == "--vocal-model" || a == "--shifts" ||
        a == "--overlap" || a == "--transcribe" ||
        a == "--transcribe-model" || a == "--instrument") {
      ++i;
      continue;
    }
    if (!a.empty() && a[0] == '-') continue;
    return a;
  }
  return {};
}

#ifdef OVT_BUILD_WEB
std::string FindServePositionalArg(int argc, char** argv) {
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--host" || a == "--port" || a == "--ytdlp-path" ||
        a == "--caption-python" || a == "--caption-model" ||
        a == "--ffmpeg-path" || a == "--sep" || a == "--sep-model" ||
        a == "--vocal-model" || a == "--shifts" || a == "--overlap" ||
        a == "--transcribe" || a == "--transcribe-model" ||
        a == "--instrument" || a == "--fps" || a == "--window-sec") {
      ++i;
      continue;
    }
    if (!a.empty() && a[0] == '-') continue;
    return a;
  }
  return {};
}
#endif

std::string GetFlagValue(int argc, char** argv, const std::string& flag,
                         const std::string& default_value = {}) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == flag) {
      return argv[i + 1];
    }
  }
  return default_value;
}

bool HasFlag(int argc, char** argv, const std::string& flag) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == flag) {
      return true;
    }
  }
  return false;
}

Tuning ResolveTuning(const std::string& instrument) {
  if (instrument == "guitar" || instrument == "vocals" ||
      instrument == "piano" || instrument == "full" || instrument == "all") {
    return GuitarStandardTuning();
  }
  if (instrument == "dropd") return GuitarDropDTuning();
  if (instrument == "bass") return BassStandardTuning();
  if (instrument == "ukulele") return UkuleleStandardTuning();
  throw std::invalid_argument(
      "Unknown instrument: " + instrument +
      " (expected guitar, dropd, bass, ukulele, vocals, piano, or full)");
}

std::string PathToUtf8String(const fs::path& p) {
  const std::u8string u8 = p.generic_u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool IsRegularFileNoThrow(const fs::path& p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec) && !ec;
}

bool IsDirNoThrow(const fs::path& p) {
  std::error_code ec;
  return fs::is_directory(p, ec) && !ec;
}

fs::path ResolveExeDir(int argc, char** argv) {
  if (argc <= 0 || argv == nullptr || argv[0] == nullptr ||
      argv[0][0] == '\0') {
    return {};
  }
  std::error_code ec;
  const fs::path exe_path = fs::weakly_canonical(fs::path(argv[0]), ec);
  return ec ? fs::path(argv[0]).parent_path() : exe_path.parent_path();
}

std::vector<fs::path> BuildAssetRoots(const fs::path& exe_dir,
                                      const std::string& studio_root) {
  std::vector<fs::path> roots;
  if (!exe_dir.empty()) {
    fs::path cur = exe_dir;
    for (int depth = 0; depth < 4 && !cur.empty(); ++depth) {
      roots.push_back(cur);
      const fs::path parent = cur.parent_path();
      if (parent == cur) break;
      cur = parent;
    }
  }
  std::error_code ec;
  const fs::path cwd = fs::current_path(ec);
  if (!ec && !cwd.empty()) roots.push_back(cwd);
  if (!studio_root.empty()) roots.push_back(fs::path(studio_root));
#ifdef OVT_STUDIO_ROOT
  roots.push_back(fs::path(OVT_STUDIO_ROOT));
#endif
  return roots;
}

std::string ResolveStudioRoot(const fs::path& exe_dir) {
  const auto has_marker = [](const fs::path& dir) {
    return IsRegularFileNoThrow(dir / "web" / "dist" / "index.html") ||
           IsRegularFileNoThrow(dir / "ml" / "caption_audio.py") ||
           IsDirNoThrow(dir / "models") || IsDirNoThrow(dir / ".venv");
  };
  if (!exe_dir.empty()) {
    fs::path cur = exe_dir;
    for (int depth = 0; depth < 4 && !cur.empty(); ++depth) {
      if (has_marker(cur)) return PathToUtf8String(cur);
      const fs::path parent = cur.parent_path();
      if (parent == cur) break;
      cur = parent;
    }
  }
  std::error_code ec;
  const fs::path cwd = fs::current_path(ec);
  if (!ec && !cwd.empty() && has_marker(cwd)) {
    return PathToUtf8String(cwd);
  }
#ifdef OVT_STUDIO_ROOT
  return std::string(OVT_STUDIO_ROOT);
#else
  return ec ? std::string{} : PathToUtf8String(cwd);
#endif
}

std::string ResolveAssetPath(const fs::path& exe_dir,
                             const std::string& studio_root,
                             const fs::path& rel_path) {
  for (const auto& root : BuildAssetRoots(exe_dir, studio_root)) {
    const fs::path cand = root / rel_path;
    if (IsRegularFileNoThrow(cand) || IsDirNoThrow(cand)) {
      std::error_code ec;
      const fs::path canon = fs::weakly_canonical(cand, ec);
      return ec ? PathToUtf8String(cand) : PathToUtf8String(canon);
    }
  }
  return {};
}

overtone::core::DecodeOptions MakeDecodeOptions(
    int argc, char** argv, const std::string& studio_root) {
  overtone::core::DecodeOptions opts;
  const auto ffmpeg = overtone::core::DiscoverTool(
      "ffmpeg", GetFlagValue(argc, argv, "--ffmpeg-path"), studio_root);
  const auto ffprobe = overtone::core::DiscoverTool("ffprobe", {}, studio_root);
  opts.ffmpeg_path = ffmpeg.executable;
  opts.ffprobe_path = ffprobe.executable;
  return opts;
}

std::string DiscoverOnnxModelPath(bool is_separator,
                                  const std::string& explicit_path,
                                  const fs::path& exe_dir = {},
                                  const std::string& studio_root = {}) {
  if (!explicit_path.empty()) return explicit_path;
  const std::vector<const char*> candidates =
      is_separator
          ? std::vector<const char*>{
                "models/onnx/htdemucs_6s_conv.onnx",
                "models/onnx/htdemucs_6s.onnx",
                "models/onnx/htdemucs_6s_fp16weights.onnx",
                "models/onnx/htdemucs_fp16weights.onnx"}
          : std::vector<const char*>{"models/onnx/basic_pitch_nmp.onnx"};
  const auto roots = BuildAssetRoots(exe_dir, studio_root);
  for (const auto& root : roots) {
    if (root.empty()) continue;
    for (const char* rel : candidates) {
      const fs::path cand = root / rel;
      if (IsRegularFileNoThrow(cand)) return PathToUtf8String(cand);
    }
  }
  return {};
}

std::string ReadEnvVar(const char* name) {
#ifdef _MSC_VER
  char* value = nullptr;
  if (_dupenv_s(&value, nullptr, name) != 0 || value == nullptr) return {};
  std::string out(value);
  std::free(value);
  return out;
#else
  const char* value = std::getenv(name);
  return value ? std::string(value) : std::string{};
#endif
}

std::string ToLowerTrim(std::string_view s) {
  std::size_t lo = 0;
  std::size_t hi = s.size();
  while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' ||
                     s[lo] == '\n')) {
    ++lo;
  }
  while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' ||
                     s[hi - 1] == '\r' || s[hi - 1] == '\n')) {
    --hi;
  }
  std::string out;
  out.reserve(hi - lo);
  for (std::size_t i = lo; i < hi; ++i) {
    out.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(s[i]))));
  }
  return out;
}

std::string DiscoverVocalSpecialistModelPath(
    const std::string& explicit_path, const fs::path& exe_dir = {},
    const std::string& studio_root = {}) {
  const std::string raw = !explicit_path.empty()
                              ? explicit_path
                              : ReadEnvVar("OVERTONE_VOCAL_MODEL");
  if (!raw.empty()) {
    const std::string norm = ToLowerTrim(raw);
    if (norm == "off" || norm == "none" || norm == "0") return {};
    if (norm != "auto") return raw;
  }
  const std::vector<const char*> candidates = {
      "models/onnx/melband_roformer_vocals_fp16_fused.onnx"};
  const auto roots = BuildAssetRoots(exe_dir, studio_root);
  for (const auto& root : roots) {
    if (root.empty()) continue;
    for (const char* rel : candidates) {
      const fs::path cand = root / rel;
      if (IsRegularFileNoThrow(cand)) return PathToUtf8String(cand);
    }
  }
  return {};
}

std::string ResolveModelPath(const std::string& backend,
                             const std::string& explicit_path,
                             const char* default_path, bool is_separator,
                             const fs::path& exe_dir = {},
                             const std::string& studio_root = {}) {
  if (!explicit_path.empty()) return explicit_path;
  if (backend == "onnx") {
    return DiscoverOnnxModelPath(is_separator, explicit_path, exe_dir,
                                 studio_root);
  }
  if (backend != "unet" && backend != "cnn") return {};
  const std::string filename =
      (backend == "unet") ? "unet_synth.ovtmlw" : "cqt_cnn_synth.ovtmlw";
  const std::string rel = (backend == "unet")
                              ? "modules/unet_separator/models/" + filename
                              : "modules/cnn_transcriber/models/" + filename;
  for (const auto& root : BuildAssetRoots(exe_dir, studio_root)) {
    const fs::path rel_cand = root / rel;
    if (IsRegularFileNoThrow(rel_cand)) return PathToUtf8String(rel_cand);
    const fs::path local_cand = root / "models" / filename;
    if (IsRegularFileNoThrow(local_cand)) return PathToUtf8String(local_cand);
  }
  return std::string(default_path);
}

void ValidateOnnxSeparator(const std::string& model_path) {
  if (!OnnxDemucsSeparator::IsAvailable()) {
    throw std::runtime_error(
        "ONNX separator backend is disabled; rebuild with "
        "-DOVERTONE_USE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<path>");
  }
  if (model_path.empty()) {
    throw std::invalid_argument(
        "ONNX separator requires --model / --sep-model <path>");
  }
}

void ValidateOnnxTranscriber(const std::string& model_path) {
  if (!OnnxBasicPitchTranscriber::IsAvailable()) {
    throw std::runtime_error(
        "ONNX transcriber backend is disabled; rebuild with "
        "-DOVERTONE_USE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<path>");
  }
  if (model_path.empty()) {
    throw std::invalid_argument(
        "ONNX transcriber requires --model / --transcribe-model <path>");
  }
}

std::unique_ptr<Separator> MakeSeparator(
    const std::string& backend, const std::string& model_path, int argc = 0,
    char** argv = nullptr, const fs::path& exe_dir = {},
    const std::string& studio_root = {}) {
  if (backend == "unet") {
    const std::string path =
        ResolveModelPath(backend, model_path, OVT_DEFAULT_UNET_MODEL, true,
                         exe_dir, studio_root);
    return std::make_unique<UNetSeparator>(path);
  }
  if (backend == "hpss") {
    overtone::separation::HpssConfig cfg;
    if (argv && HasFlag(argc, argv, "--include-vocal-sibilance")) {
      cfg.include_vocal_sibilance = true;
    }
    return std::make_unique<HpssSeparator>(cfg);
  }
  if (backend == "onnx") {
    const std::string path =
        DiscoverOnnxModelPath(true, model_path, exe_dir, studio_root);
    ValidateOnnxSeparator(path);
    overtone::separation::DemucsConfig cfg;
    std::string explicit_vocal;
    if (argv) {
      if (HasFlag(argc, argv, "--shifts")) {
        cfg.shifts = static_cast<int>(ParseStrictDouble(
            GetFlagValue(argc, argv, "--shifts"), "--shifts", 0.0, 16.0));
      }
      if (HasFlag(argc, argv, "--overlap")) {
        cfg.overlap = static_cast<float>(ParseStrictDouble(
            GetFlagValue(argc, argv, "--overlap"), "--overlap", 0.0, 0.9));
      }
      if (HasFlag(argc, argv, "--stereo-swap")) {
        cfg.stereo_swap_tta = true;
      }
      if (HasFlag(argc, argv, "--raw-other")) {
        cfg.residual_to_other = false;
      }
      explicit_vocal = GetFlagValue(argc, argv, "--vocal-model");
      const std::string secondary_model =
          GetFlagValue(argc, argv, "--secondary-model");
      if (!secondary_model.empty() && secondary_model != path) {
        cfg.secondary_separator_model_path = secondary_model;
      }
      if (HasFlag(argc, argv, "--secondary-bass-weight")) {
        cfg.secondary_bass_weight = static_cast<float>(ParseStrictDouble(
            GetFlagValue(argc, argv, "--secondary-bass-weight"),
            "--secondary-bass-weight", 0.0, 1.0));
      }
      if (HasFlag(argc, argv, "--secondary-drums-weight")) {
        cfg.secondary_drums_weight = static_cast<float>(ParseStrictDouble(
            GetFlagValue(argc, argv, "--secondary-drums-weight"),
            "--secondary-drums-weight", 0.0, 1.0));
      }
      if (HasFlag(argc, argv, "--soft-bleed-gate")) {
        cfg.soft_bleed_gate = true;
      }
      if (HasFlag(argc, argv, "--bleed-gate-db")) {
        cfg.bleed_gate_db = static_cast<float>(ParseStrictDouble(
            GetFlagValue(argc, argv, "--bleed-gate-db"),
            "--bleed-gate-db", -120.0, -10.0));
      }
    }
    const std::string vocal_model =
        DiscoverVocalSpecialistModelPath(explicit_vocal, exe_dir, studio_root);
    if (!vocal_model.empty() && vocal_model != path) {
      cfg.vocal_specialist_model_path = vocal_model;
    }
    return std::make_unique<OnnxDemucsSeparator>(path, cfg);
  }
  throw std::invalid_argument("Unknown separator backend: " + backend +
                              " (expected hpss, unet, or onnx)");
}

std::unique_ptr<Transcriber> MakeTranscriber(const std::string& backend,
                                             const std::string& model_path) {
  if (backend == "yin") return std::make_unique<YinTranscriber>();
  if (backend == "poly") return std::make_unique<PolyphonicTranscriber>();
  if (backend == "cnn") {
    const std::string path =
        ResolveModelPath(backend, model_path, OVT_DEFAULT_CNN_MODEL, false);
    return std::make_unique<CqtCnnTranscriber>(path);
  }
  if (backend == "onnx") {
    const std::string path = DiscoverOnnxModelPath(false, model_path);
    ValidateOnnxTranscriber(path);
    return std::make_unique<OnnxBasicPitchTranscriber>(path);
  }
  throw std::invalid_argument("Unknown transcriber backend: " + backend +
                              " (expected yin, poly, cnn, or onnx)");
}

void SaveStems(const StemSet& stems, const fs::path& out_dir) {
  fs::create_directories(out_dir);
  WriteWavPcm16((out_dir / "vocals.wav").string(), stems.vocals);
  WriteWavPcm16((out_dir / "bass.wav").string(), stems.bass);
  WriteWavPcm16((out_dir / "drums.wav").string(), stems.drums);
  WriteWavPcm16((out_dir / "other.wav").string(), stems.other);
  if (!stems.guitar.empty()) {
    WriteWavPcm16((out_dir / "guitar.wav").string(), stems.guitar);
  }
  if (!stems.piano.empty()) {
    WriteWavPcm16((out_dir / "piano.wav").string(), stems.piano);
  }
}

void PrintUsage() {
  std::cout
      << "Usage:\n"
      << "  overtone index <db_path> <audio_path> <title>\n"
      << "  overtone recognize <db_path> <query_audio>\n"
      << "  overtone separate <input_audio> <out_dir> "
         "[--backend hpss|unet|onnx] [--model path] "
         "[--vocal-model off|auto|path] [--secondary-model path] "
         "[--shifts N] [--overlap F] [--stereo-swap] [--raw-other] "
         "[--soft-bleed-gate] [--bleed-gate-db F] "
         "[--include-vocal-sibilance] "
         "[--mix-out path] [--stem-gain name=F]\n"
      << "  overtone transcribe <input_audio> <out_midi> "
         "[--backend yin|poly|cnn|onnx] [--model path]\n"
      << "  overtone score <input_audio> <out_musicxml> "
         "[--instrument guitar|dropd|bass|ukulele|vocals|piano|full] "
         "[--backend yin|poly|cnn|onnx] [--model path] [--chords]\n"
      << "  overtone pipeline <input_audio> <out_dir> "
         "[--instrument guitar|dropd|bass|ukulele|vocals|piano|full] "
         "[--sep hpss|unet|onnx] [--vocal-model off|auto|path] "
         "[--transcribe yin|poly|cnn|onnx] [--sep-model path] "
         "[--transcribe-model path] [--chords]\n"
      << "  overtone live [<input_audio> | --input mic|loopback [--device N]] "
         "[--viz ansi|plain] [--no-color] [--no-tab] "
         "[--sep hpss|unet|onnx] [--sep-model path] "
         "[--vocal-model off|auto|path] "
         "[--transcribe yin|poly|cnn|onnx] [--transcribe-model path] "
         "[--instrument guitar|dropd|bass|ukulele|vocals|piano|full] [--fps N] "
         "[--window-sec F] [--speed F] [--loop] [--json-out path|-] "
         "[--max-frames N]\n"
      << "  overtone serve [input_audio] [--host 127.0.0.1] [--port 8765] "
         "[--caption-python path] [--caption-model name-or-path] "
         "[--no-open] [--no-ytdlp] [--ytdlp-path path] [--ffmpeg-path path] "
         "[--sep hpss|unet|onnx] [--sep-model path] "
         "[--vocal-model off|auto|path] "
         "[--transcribe yin|poly|cnn|onnx] [--transcribe-model path] "
         "[--instrument guitar|dropd|bass|ukulele|vocals|piano|full] [--fps N] "
         "[--window-sec F]\n"
      << "  overtone demo <out_dir>\n"
      << "\nNote: WAV is supported natively; MP3/FLAC/OGG/M4A/WebM use ffmpeg "
         "(auto-discovered from tools/, .venv/, PATH, and package "
         "managers).\n";
}

#if defined(_WIN32) && defined(OVT_BUILD_WEB)
void TryOpenBrowser(const std::string& url) {
  ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}
#endif

int CmdIndex(int argc, char** argv, const std::string& studio_root) {
  if (argc < 5) {
    PrintUsage();
    return 1;
  }
  const std::string db_path = argv[2];
  const std::string audio_path = argv[3];
  const std::string title = argv[4];

  FingerprintDatabase db;
  if (fs::exists(db_path)) {
    db.Load(db_path);
  }
  const AudioBuffer audio =
      ReadAudio(audio_path, MakeDecodeOptions(argc, argv, studio_root));
  const std::uint32_t track_id = db.AddTrack(title, audio);
  db.Save(db_path);

  std::cout << "Indexed track_id=" << track_id << " title=\"" << title
            << "\" tracks=" << db.num_tracks() << " hashes=" << db.num_hashes()
            << "\n";
  return 0;
}

int CmdRecognize(int argc, char** argv, const std::string& studio_root) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  FingerprintDatabase db;
  db.Load(argv[2]);
  const AudioBuffer query =
      ReadAudio(argv[3], MakeDecodeOptions(argc, argv, studio_root));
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

std::map<std::string, float> ParseStemGains(int argc, char** argv) {
  std::map<std::string, float> gains = {
      {"vocals", 1.0f}, {"bass", 1.0f},   {"drums", 1.0f},
      {"other", 1.0f},  {"guitar", 1.0f}, {"piano", 1.0f},
  };
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) != "--stem-gain") continue;
    if (i + 1 >= argc) {
      throw std::invalid_argument("--stem-gain requires a name=factor value");
    }
    const std::string spec = argv[++i];
    const std::size_t eq = spec.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
      throw std::invalid_argument("Invalid --stem-gain \"" + spec +
                                  "\" (expected name=factor, e.g. vocals=0)");
    }
    const std::string name = spec.substr(0, eq);
    if (gains.find(name) == gains.end()) {
      throw std::invalid_argument(
          "Unknown stem in --stem-gain: " + name +
          " (expected vocals, bass, drums, other, guitar, or piano)");
    }
    const double val =
        ParseStrictDouble(spec.substr(eq + 1), "--stem-gain", 0.0, 4.0);
    gains[name] = static_cast<float>(val);
  }
  return gains;
}

AudioBuffer MixSeparatedStems(const StemSet& stems,
                              const std::map<std::string, float>& gains,
                              int fallback_sr, int fallback_ch,
                              bool* out_scaled) {
  struct StemRef {
    const char* name;
    const AudioBuffer* buf;
  };
  const StemRef refs[] = {
      {"vocals", &stems.vocals}, {"bass", &stems.bass},
      {"drums", &stems.drums},   {"other", &stems.other},
      {"guitar", &stems.guitar}, {"piano", &stems.piano},
  };
  int sr = fallback_sr > 0 ? fallback_sr : 44100;
  int ch = fallback_ch > 0 ? fallback_ch : 1;
  std::size_t max_frames = 0;
  for (const auto& r : refs) {
    if (r.buf->empty()) continue;
    sr = r.buf->sample_rate;
    ch = std::max(ch, r.buf->channels);
    max_frames = std::max(max_frames, r.buf->num_frames());
  }
  AudioBuffer out;
  out.sample_rate = sr;
  out.channels = ch;
  out.samples.assign(max_frames * static_cast<std::size_t>(ch), 0.0f);
  for (const auto& r : refs) {
    if (r.buf->empty()) continue;
    const float gain = gains.at(r.name);
    if (gain == 0.0f) continue;
    const std::size_t frames = std::min(max_frames, r.buf->num_frames());
    const int src_ch = std::max(1, r.buf->channels);
    for (std::size_t f = 0; f < frames; ++f) {
      for (int c = 0; c < ch; ++c) {
        const int sc = (src_ch == 1) ? 0 : (c % src_ch);
        const std::size_t dst_idx =
            f * static_cast<std::size_t>(ch) + static_cast<std::size_t>(c);
        const std::size_t src_idx =
            f * static_cast<std::size_t>(src_ch) + static_cast<std::size_t>(sc);
        out.samples[dst_idx] += gain * r.buf->samples[src_idx];
      }
    }
  }
  float peak = 0.0f;
  for (float s : out.samples) {
    if (!std::isfinite(s)) continue;
    const float a = std::abs(s);
    if (a > peak) peak = a;
  }
  *out_scaled = false;
  if (peak > 1.0f) {
    const float scale = 0.99f / peak;
    for (float& s : out.samples) {
      s = std::isfinite(s) ? (s * scale) : 0.0f;
    }
    *out_scaled = true;
  }
  return out;
}

int CmdSeparate(int argc, char** argv, const fs::path& exe_dir,
                const std::string& studio_root) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  const std::string backend = GetFlagValue(argc, argv, "--backend", "hpss");
  const std::string model = GetFlagValue(argc, argv, "--model");
  const std::string mix_out = GetFlagValue(argc, argv, "--mix-out");
  const bool has_stem_gain = HasFlag(argc, argv, "--stem-gain");
  if (has_stem_gain && mix_out.empty()) {
    throw std::invalid_argument("--stem-gain requires --mix-out <path>");
  }
  const auto gains = ParseStemGains(argc, argv);
  const AudioBuffer mix =
      ReadAudio(argv[2], MakeDecodeOptions(argc, argv, studio_root));
  const auto sep =
      MakeSeparator(backend, model, argc, argv, exe_dir, studio_root);
  const StemSet stems = sep->Separate(mix);
  SaveStems(stems, argv[3]);
  std::cout << "Separated stems with " << sep->Name() << " into " << argv[3]
            << "\n";
  if (!mix_out.empty()) {
    bool scaled = false;
    const AudioBuffer remixed =
        MixSeparatedStems(stems, gains, mix.sample_rate, mix.channels, &scaled);
    const fs::path mix_path(mix_out);
    if (mix_path.has_parent_path() && !mix_path.parent_path().empty()) {
      fs::create_directories(mix_path.parent_path());
    }
    WriteWavPcm16(mix_out, remixed);
    if (scaled) {
      std::cerr << "Warning: stem mix peak exceeded 1.0; applied soft peak "
                   "scaling to avoid clipping.\n";
    }
    std::cout << "Wrote remixed WAV to " << mix_out << "\n";
  }
  if (auto* onnx = dynamic_cast<OnnxDemucsSeparator*>(sep.get())) {
    std::cout << "ONNX session provider: " << onnx->ActiveProvider() << "\n";
  }
  return 0;
}

int CmdTranscribe(int argc, char** argv, const std::string& studio_root) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  const std::string backend = GetFlagValue(argc, argv, "--backend", "poly");
  const std::string model = GetFlagValue(argc, argv, "--model");
  const AudioBuffer audio =
      ReadAudio(argv[2], MakeDecodeOptions(argc, argv, studio_root));
  const auto transcriber = MakeTranscriber(backend, model);
  const auto grid = TrackBeats(audio);
  const auto notes = transcriber->Transcribe(audio, "other");
  if (auto* onnx = dynamic_cast<OnnxBasicPitchTranscriber*>(
          transcriber.get())) {
    std::cout << "ONNX session provider: " << onnx->ActiveProvider() << "\n";
  }
  MidiWriteOptions opts;
  opts.bpm = grid.bpm;
  WriteMidiFile(argv[3], notes, opts);
  std::cout << "Transcribed " << notes.size() << " notes with "
            << transcriber->Name() << " (bpm=" << std::fixed
            << std::setprecision(1) << grid.bpm << ") -> " << argv[3] << "\n";
  return 0;
}

int CmdScore(int argc, char** argv, const std::string& studio_root) {
  if (argc < 4) {
    PrintUsage();
    return 1;
  }
  const std::string instrument =
      GetFlagValue(argc, argv, "--instrument", "guitar");
  const std::string backend = GetFlagValue(argc, argv, "--backend", "poly");
  const std::string model = GetFlagValue(argc, argv, "--model");
  const bool include_chords = HasFlag(argc, argv, "--chords");
  const Tuning tuning = ResolveTuning(instrument);
  const AudioBuffer audio =
      ReadAudio(argv[2], MakeDecodeOptions(argc, argv, studio_root));
  const auto transcriber = MakeTranscriber(backend, model);

  const auto grid = TrackBeats(audio);
  const auto notes = transcriber->Transcribe(audio, instrument);
  if (auto* onnx = dynamic_cast<OnnxBasicPitchTranscriber*>(
          transcriber.get())) {
    std::cout << "ONNX session provider: " << onnx->ActiveProvider() << "\n";
  }
  const auto key = EstimateKey(notes);
  const auto score = QuantizeNotes(notes, grid, key);
  const auto tab_notes = SolveTablature(score, tuning);

  MusicXmlOptions xml_opts;
  xml_opts.title = fs::path(argv[2]).stem().string();
  xml_opts.part_name = tuning.name;
  xml_opts.include_tab = true;
  xml_opts.tuning = tuning;
  if (include_chords) {
    ChordEstimatorConfig chord_cfg;
    xml_opts.chords = EstimateChords(notes, grid, chord_cfg);
    if (xml_opts.chords.empty()) {
      xml_opts.chords = EstimateChordsFromAudio(audio, grid, chord_cfg);
    }
    xml_opts.include_chords = !xml_opts.chords.empty();
    xml_opts.beats_sec = grid.beats_sec;
  }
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

int CmdPipeline(int argc, char** argv, const fs::path& exe_dir,
                const std::string& studio_root) {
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
  const bool include_chords = HasFlag(argc, argv, "--chords");

  const AudioBuffer mix =
      ReadAudio(argv[2], MakeDecodeOptions(argc, argv, studio_root));
  const auto separator =
      MakeSeparator(sep_backend, sep_model, argc, argv, exe_dir, studio_root);
  const StemSet stems = separator->Separate(mix);
  SaveStems(stems, out_dir / "stems");

  const auto grid = TrackBeats(mix);
  const auto transcriber = MakeTranscriber(tr_backend, tr_model);
  const float mix_rms = mix.Rms();
  const bool other_usable = stems.other.Rms() >= kMinStemRmsRatio * mix_rms;
  const bool guitar_usable =
      !stems.guitar.empty() && stems.guitar.Rms() >= kMinStemRmsRatio * mix_rms;
  const bool piano_usable =
      !stems.piano.empty() && stems.piano.Rms() >= kMinStemRmsRatio * mix_rms;

  std::vector<NoteEvent> harmony_notes;
  std::vector<NoteEvent> guitar_notes;
  std::vector<NoteEvent> piano_notes;
  std::vector<NoteEvent> vocal_notes;
  std::vector<NoteEvent> bass_notes;
  bool ran_other = false;
  bool ran_vocals = false;
  bool ran_bass = false;

  const bool restrict_instrument =
      HasFlag(argc, argv, "--instrument") &&
      instrument != "full" && instrument != "all";

  std::string target_source = "other";
  std::vector<NoteEvent> target_notes;
  if (!restrict_instrument) {
    if (other_usable) {
      harmony_notes = transcriber->Transcribe(stems.other, instrument);
      ran_other = true;
    }
    if (guitar_usable) {
      guitar_notes = transcriber->Transcribe(stems.guitar, "guitar");
    }
    if (piano_usable) {
      piano_notes = transcriber->Transcribe(stems.piano, "piano");
    }
    vocal_notes = transcriber->Transcribe(stems.vocals, "vocals");
    ran_vocals = true;
    bass_notes = YinTranscriber(overtone::transcription::MakeBassYinConfig())
                     .Transcribe(stems.bass, "bass");
    ran_bass = true;

    if (instrument == "full" || instrument == "all") {
      target_notes.insert(target_notes.end(), guitar_notes.begin(),
                          guitar_notes.end());
      target_notes.insert(target_notes.end(), piano_notes.begin(),
                          piano_notes.end());
      target_notes.insert(target_notes.end(), harmony_notes.begin(),
                          harmony_notes.end());
      target_notes.insert(target_notes.end(), vocal_notes.begin(),
                          vocal_notes.end());
      target_notes.insert(target_notes.end(), bass_notes.begin(),
                          bass_notes.end());
      target_source = "full";
    } else if (!guitar_notes.empty()) {
      target_notes = guitar_notes;
      target_source = "guitar";
    }
  } else {
    // Lazily transcribe only the requested instrument stem, then fall back.
    if (instrument == "bass") {
      bass_notes = YinTranscriber(overtone::transcription::MakeBassYinConfig())
                       .Transcribe(stems.bass, "bass");
      ran_bass = true;
      if (!bass_notes.empty()) {
        target_notes = bass_notes;
        target_source = "bass";
      }
    } else if (instrument == "piano" && piano_usable) {
      piano_notes = transcriber->Transcribe(stems.piano, "piano");
      if (!piano_notes.empty()) {
        target_notes = piano_notes;
        target_source = "piano";
      }
    } else if ((instrument == "guitar" || instrument == "dropd" ||
                instrument == "ukulele") &&
               guitar_usable) {
      guitar_notes = transcriber->Transcribe(stems.guitar, "guitar");
      if (!guitar_notes.empty()) {
        target_notes = guitar_notes;
        target_source = "guitar";
      }
    } else if (instrument == "vocals") {
      vocal_notes = transcriber->Transcribe(stems.vocals, "vocals");
      ran_vocals = true;
      if (!vocal_notes.empty()) {
        target_notes = vocal_notes;
        target_source = "vocals";
      }
    }
  }
  if (target_notes.empty() && other_usable) {
    if (!ran_other) {
      harmony_notes = transcriber->Transcribe(stems.other, instrument);
      ran_other = true;
    }
    if (!harmony_notes.empty()) {
      target_notes = harmony_notes;
      target_source = "other";
    }
  }
  if (target_notes.empty()) {
    if (!ran_vocals) {
      vocal_notes = transcriber->Transcribe(stems.vocals, "vocals");
      ran_vocals = true;
    }
    if (!vocal_notes.empty()) {
      target_notes = vocal_notes;
      target_source = "vocals (fallback)";
    } else {
      target_notes = transcriber->Transcribe(mix, instrument);
      target_source = "mix (fallback)";
    }
  }

  const auto key = EstimateKey(target_notes);

  MidiWriteOptions midi_opts;
  midi_opts.bpm = grid.bpm;
  if (!restrict_instrument || ran_other) {
    WriteMidiFile((out_dir / "other.mid").string(), harmony_notes, midi_opts);
  }
  if (!guitar_notes.empty()) {
    WriteMidiFile((out_dir / "guitar.mid").string(), guitar_notes, midi_opts);
  }
  if (!piano_notes.empty()) {
    WriteMidiFile((out_dir / "piano.mid").string(), piano_notes, midi_opts);
  }
  if (!restrict_instrument || ran_vocals) {
    WriteMidiFile((out_dir / "vocals.mid").string(), vocal_notes, midi_opts);
  }
  if (!restrict_instrument || ran_bass) {
    WriteMidiFile((out_dir / "bass.mid").string(), bass_notes, midi_opts);
  }

  const Tuning tuning = ResolveTuning(instrument);
  const auto score = QuantizeNotes(target_notes, grid, key);
  const auto tab_notes = SolveTablature(score, tuning);

  MusicXmlOptions xml_opts;
  xml_opts.title = fs::path(argv[2]).stem().string();
  xml_opts.part_name = tuning.name;
  xml_opts.include_tab = true;
  xml_opts.tuning = tuning;
  xml_opts.beats_sec = grid.beats_sec;
  if (include_chords) {
    ChordEstimatorConfig chord_cfg;
    xml_opts.chords = EstimateChords(target_notes, grid, chord_cfg);
    if (xml_opts.chords.empty()) {
      xml_opts.chords = EstimateChordsFromAudio(mix, grid, chord_cfg);
    }
    xml_opts.include_chords = !xml_opts.chords.empty();
  }
  const std::string xml_path = (out_dir / "score.musicxml").string();
  if (!WriteMusicXml(xml_path, score, tab_notes, xml_opts)) {
    throw std::runtime_error("Failed to write MusicXML file: " + xml_path);
  }

  std::cout << "Pipeline finished via " << separator->Name() << " + "
            << transcriber->Name() << "\n";
  const auto* sep = dynamic_cast<OnnxDemucsSeparator*>(separator.get());
  const auto* tr =
      dynamic_cast<OnnxBasicPitchTranscriber*>(transcriber.get());
  std::cout << "Separator provider: " << (sep ? sep->ActiveProvider() : "CPU")
            << " | Transcriber provider: "
            << (tr ? tr->ActiveProvider() : "CPU") << "\n";
  std::cout << "Tempo: " << std::fixed << std::setprecision(1) << grid.bpm
            << " BPM | Key: " << key.Name()
            << " | Source: " << target_source
            << " | Notes (other/vocals/bass): " << harmony_notes.size() << "/"
            << vocal_notes.size() << "/" << bass_notes.size() << "\n";
  std::cout << RenderAsciiTab(tab_notes, tuning, score.divisions,
                              grid.time_signature.numerator)
            << "\n";
  return 0;
}

int CmdLive(int argc, char** argv, const fs::path& exe_dir,
            const std::string& studio_root) {
  const std::string input_mode = GetFlagValue(argc, argv, "--input");
  if (!input_mode.empty() && input_mode != "file" && input_mode != "mic" &&
      input_mode != "loopback") {
    throw std::invalid_argument("Unknown --input mode: " + input_mode +
                                " (expected file, mic, or loopback)");
  }
  const bool is_live_capture =
      (input_mode == "mic" || input_mode == "loopback");
  const std::string audio_path =
      is_live_capture ? std::string() : FindLivePositionalArg(argc, argv);
  if (!is_live_capture && audio_path.empty()) {
    PrintUsage();
    return 1;
  }
  const std::string viz_mode = GetFlagValue(argc, argv, "--viz", "ansi");
  if (viz_mode != "ansi" && viz_mode != "plain") {
    throw std::invalid_argument("Unknown --viz mode: " + viz_mode +
                                " (expected ansi or plain)");
  }
  const bool no_color = HasFlag(argc, argv, "--no-color");
  const bool no_tab = HasFlag(argc, argv, "--no-tab");
  const bool loop = HasFlag(argc, argv, "--loop");
  const std::string json_out_path = GetFlagValue(argc, argv, "--json-out");
  const int fps =
      ParseStrictInt(GetFlagValue(argc, argv, "--fps", "12"), "--fps", 1, 30);
  const double window_sec = ParseStrictDouble(
      GetFlagValue(argc, argv, "--window-sec", "0.25"), "--window-sec", 0.05,
      10.0);
  const double speed = ParseStrictDouble(
      GetFlagValue(argc, argv, "--speed", "1.0"), "--speed", 0.25, 4.0);
  const int max_frames = ParseStrictInt(
      GetFlagValue(argc, argv, "--max-frames", "0"), "--max-frames", 0,
      10000000);

  LiveAnalyzerConfig cfg;
  cfg.track_title = is_live_capture
                        ? (input_mode == "loopback" ? "System Loopback"
                                                    : "Microphone")
                        : fs::path(audio_path).stem().string();
  cfg.separator_backend = GetFlagValue(argc, argv, "--sep", "hpss");
  cfg.separator_model_path = ResolveModelPath(
      cfg.separator_backend, GetFlagValue(argc, argv, "--sep-model"),
      OVT_DEFAULT_UNET_MODEL, true, exe_dir, studio_root);
  const std::string live_vocal_model = DiscoverVocalSpecialistModelPath(
      GetFlagValue(argc, argv, "--vocal-model"), exe_dir, studio_root);
  if (cfg.separator_backend == "onnx" && !live_vocal_model.empty() &&
      live_vocal_model != cfg.separator_model_path) {
    cfg.separator_vocal_model_path = live_vocal_model;
  }
  if (HasFlag(argc, argv, "--shifts")) {
    cfg.separator_shifts = static_cast<int>(ParseStrictDouble(
        GetFlagValue(argc, argv, "--shifts"), "--shifts", 0.0, 16.0));
  }
  if (HasFlag(argc, argv, "--overlap")) {
    cfg.separator_overlap = static_cast<float>(ParseStrictDouble(
        GetFlagValue(argc, argv, "--overlap"), "--overlap", 0.0, 0.9));
  }
  if (HasFlag(argc, argv, "--stereo-swap")) {
    cfg.separator_stereo_swap = true;
  }
  cfg.transcriber_backend = GetFlagValue(argc, argv, "--transcribe", "poly");
  cfg.transcriber_model_path = ResolveModelPath(
      cfg.transcriber_backend, GetFlagValue(argc, argv, "--transcribe-model"),
      OVT_DEFAULT_CNN_MODEL, false, exe_dir, studio_root);
  cfg.instrument = GetFlagValue(argc, argv, "--instrument", "guitar");
  cfg.window_sec = window_sec;
  // The browser Studio UI renders VexFlow notation rather than ASCII tabs.
  cfg.tab_width_chars = 0;

  if (cfg.separator_backend == "onnx") {
    ValidateOnnxSeparator(cfg.separator_model_path);
  }
  if (cfg.transcriber_backend == "onnx") {
    ValidateOnnxTranscriber(cfg.transcriber_model_path);
  }

  const bool force_plain = (viz_mode == "plain");
  const bool use_ansi =
      json_out_path == "-" ? false : ShouldEnableAnsi(force_plain, no_color);
  cfg.tab_use_ansi = use_ansi;
  const auto term_sz = QueryTerminalSize();
  cfg.tab_width_chars = no_tab ? 0 : std::clamp(term_sz.cols - 2, 48, 120);

  if (is_live_capture) {
#ifndef OVT_USE_MINIAUDIO
    throw std::runtime_error(
        "Live capture (--input " + input_mode +
        ") is disabled in this build; rebuild with "
        "-DOVERTONE_USE_MINIAUDIO=ON");
#else
    const int device_index = ParseStrictInt(
        GetFlagValue(argc, argv, "--device", "-1"), "--device", -1, 1024);
    overtone::audio_capture::CaptureConfig cap_cfg;
    cap_cfg.mode = (input_mode == "loopback")
                       ? overtone::audio_capture::CaptureMode::kLoopback
                       : overtone::audio_capture::CaptureMode::kMicrophone;
    cap_cfg.device_index = device_index;
    cap_cfg.sample_rate = 44100;
    cap_cfg.channels = 2;
    cap_cfg.ring_capacity_frames = 131072;

    overtone::audio_capture::CaptureDevice capture(cap_cfg);
    std::string cap_err;
    if (!capture.Start(&cap_err)) {
      throw std::runtime_error("Failed to start " + input_mode +
                               " capture: " + cap_err);
    }

    const double rolling_sec = std::clamp(std::max(window_sec, 2.5), 2.0, 4.0);
    const std::size_t rolling_frames = static_cast<std::size_t>(
        std::llround(rolling_sec * static_cast<double>(cap_cfg.sample_rate)));
    const std::size_t channels = static_cast<std::size_t>(cap_cfg.channels);
    std::vector<float> rolling(rolling_frames * channels, 0.0f);
    std::vector<float> scratch(capture.ring_buffer().capacity() * channels,
                               0.0f);

    std::ofstream json_file;
    if (!json_out_path.empty() && json_out_path != "-") {
      json_file.open(json_out_path, std::ios::out | std::ios::trunc);
      if (!json_file) {
        throw std::runtime_error("Failed to open --json-out file: " +
                                 json_out_path);
      }
    }

    TerminalSession session(use_ansi);
    if (use_ansi) session.EnterFrameScreen();
    g_stop_requested.store(false);
    auto prev_sigint = std::signal(SIGINT, OnStopSignal);
    auto prev_sigterm = std::signal(SIGTERM, OnStopSignal);

    RenderOptions render_opts;
    render_opts.width_cols = term_sz.cols;
    render_opts.use_ansi = session.ansi_active();
    render_opts.use_utf8 = session.ansi_active();
    render_opts.show_tab = !no_tab;

    const auto frame_period = std::chrono::milliseconds(1000 / fps);
    const double half_win_sec =
        0.5 * static_cast<double>(cfg.fft_size + 256) /
        static_cast<double>(cap_cfg.sample_rate);
    const double cursor_sec = std::max(0.0, rolling_sec - half_win_sec);
    std::uint64_t frame_idx = 0;
    std::unique_ptr<LiveAnalyzer> live_analyzer;

    while (!InterruptRequested() && !g_stop_requested.load()) {
      const auto tick_start = std::chrono::steady_clock::now();
      const std::size_t got = capture.ring_buffer().Read(
          scratch.data(), capture.ring_buffer().capacity());
      if (got > 0) {
        if (got >= rolling_frames) {
          const std::size_t src_off = (got - rolling_frames) * channels;
          std::copy_n(scratch.data() + src_off, rolling_frames * channels,
                      rolling.data());
        } else {
          const std::size_t keep_samples = (rolling_frames - got) * channels;
          const std::size_t drop_samples = got * channels;
          std::move(rolling.begin() + static_cast<std::ptrdiff_t>(drop_samples),
                    rolling.end(), rolling.begin());
          std::copy_n(scratch.data(), drop_samples,
                      rolling.data() + keep_samples);
        }
      }

      if (got > 0 || !live_analyzer) {
        AudioBuffer buf;
        buf.sample_rate = cap_cfg.sample_rate;
        buf.channels = cap_cfg.channels;
        buf.samples = rolling;
        live_analyzer = std::make_unique<LiveAnalyzer>(std::move(buf), cfg);
      }

      const auto snap = live_analyzer->AnalyzeFrame(cursor_sec, frame_idx);
      if (json_out_path == "-") {
        std::cout << SnapshotToJson(snap) << "\n" << std::flush;
      } else {
        if (json_file.is_open()) {
          json_file << SnapshotToJson(snap) << "\n";
        }
        const std::string rendered = RenderSnapshotFrame(snap, render_opts);
        session.WriteFrame(rendered.data(), rendered.size());
      }

      ++frame_idx;
      if (max_frames > 0 && static_cast<int>(frame_idx) >= max_frames) break;
      std::this_thread::sleep_until(tick_start + frame_period);
    }

    std::signal(SIGINT, prev_sigint);
    std::signal(SIGTERM, prev_sigterm);
    capture.Stop();
    return 0;
#endif
  }

  const AudioBuffer mix =
      ReadAudio(audio_path, MakeDecodeOptions(argc, argv, studio_root));
  LiveAnalyzer analyzer(mix, cfg);

  std::ofstream json_file;
  if (!json_out_path.empty() && json_out_path != "-") {
    json_file.open(json_out_path, std::ios::out | std::ios::trunc);
    if (!json_file) {
      throw std::runtime_error("Failed to open --json-out file: " +
                               json_out_path);
    }
  }

  TerminalSession session(use_ansi);
  if (use_ansi) session.EnterFrameScreen();

  RenderOptions render_opts;
  render_opts.width_cols = term_sz.cols;
  render_opts.use_ansi = session.ansi_active();
  render_opts.use_utf8 = session.ansi_active();
  render_opts.show_tab = !no_tab;

  const double duration = std::max(0.0, analyzer.duration_sec());
  const double frame_step_sec = (1.0 / static_cast<double>(fps)) * speed;
  const auto sleep_dur = std::chrono::milliseconds(1000 / fps);

  double cursor_sec = 0.0;
  std::uint64_t frame_idx = 0;
  while (!InterruptRequested()) {
    const auto snap = analyzer.AnalyzeFrame(cursor_sec, frame_idx);
    if (json_out_path == "-") {
      std::cout << SnapshotToJson(snap) << "\n" << std::flush;
    } else {
      if (json_file.is_open()) {
        json_file << SnapshotToJson(snap) << "\n";
      }
      const std::string rendered = RenderSnapshotFrame(snap, render_opts);
      session.WriteFrame(rendered.data(), rendered.size());
    }

    ++frame_idx;
    if (max_frames > 0 && static_cast<int>(frame_idx) >= max_frames) break;

    cursor_sec += frame_step_sec;
    if (cursor_sec > duration) {
      if (!loop) break;
      cursor_sec = (duration > 0.0) ? std::fmod(cursor_sec, duration) : 0.0;
    }
    if (session.ansi_active() || max_frames <= 0) {
      std::this_thread::sleep_for(sleep_dur);
    }
  }
  return 0;
}

AudioBuffer BuildDemoMix(AudioBuffer* out_vocals = nullptr,
                          AudioBuffer* out_other = nullptr) {
  constexpr int kSampleRate = 16000;
  constexpr double kDurationSec = 4.0;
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
  if (out_vocals) *out_vocals = vocals;
  if (out_other) *out_other = other;
  return mix;
}

int CmdServe(int argc, char** argv, const fs::path& exe_dir,
             const std::string& studio_root) {
#ifndef OVT_BUILD_WEB
  (void)argc;
  (void)argv;
  (void)exe_dir;
  (void)studio_root;
  throw std::runtime_error(
      "Web UI is disabled in this build. Reconfigure with "
      "-DOVERTONE_BUILD_WEB=ON.");
#else
  const std::string audio_path = FindServePositionalArg(argc, argv);
  const bool has_audio_arg = !audio_path.empty();
  const std::string host = GetFlagValue(argc, argv, "--host", "127.0.0.1");
  const std::uint16_t port = static_cast<std::uint16_t>(ParseStrictInt(
      GetFlagValue(argc, argv, "--port", "8765"), "--port", 0, 65535));
  const bool no_open = HasFlag(argc, argv, "--no-open");
  const bool no_ytdlp = HasFlag(argc, argv, "--no-ytdlp");
  const bool allow_ytdlp = !no_ytdlp;
  const auto ytdlp_tool = overtone::core::DiscoverTool(
      "yt-dlp", GetFlagValue(argc, argv, "--ytdlp-path"), studio_root);
  const auto ffmpeg_tool = overtone::core::DiscoverTool(
      "ffmpeg", GetFlagValue(argc, argv, "--ffmpeg-path"), studio_root);
  const auto ffprobe_tool =
      overtone::core::DiscoverTool("ffprobe", {}, studio_root);
  const auto curl_tool = overtone::core::DiscoverTool("curl", {}, studio_root);
  const std::string js_runtime = overtone::core::DiscoverJsRuntime(studio_root);
  const int fps =
      ParseStrictInt(GetFlagValue(argc, argv, "--fps", "15"), "--fps", 2, 30);
  const double window_sec = ParseStrictDouble(
      GetFlagValue(argc, argv, "--window-sec", "0.25"), "--window-sec", 0.05,
      10.0);

  const std::string explicit_sep_model =
      GetFlagValue(argc, argv, "--sep-model");
  const std::string explicit_vocal_model =
      GetFlagValue(argc, argv, "--vocal-model");
  const std::string explicit_tr_model =
      GetFlagValue(argc, argv, "--transcribe-model");

  LiveAnalyzerConfig cfg;
  cfg.track_title = has_audio_arg ? fs::path(audio_path).stem().string()
                                  : "Demo C Major";
  const std::string auto_sep_model =
      DiscoverOnnxModelPath(true, {}, exe_dir, studio_root);
  const std::string auto_vocal_model = DiscoverVocalSpecialistModelPath(
      explicit_vocal_model, exe_dir, studio_root);
  const std::string auto_tr_model =
      DiscoverOnnxModelPath(false, {}, exe_dir, studio_root);
  const std::string default_sep =
      (OnnxDemucsSeparator::IsAvailable() && !auto_sep_model.empty()) ? "onnx"
                                                                      : "hpss";
  const std::string default_tr =
      (OnnxBasicPitchTranscriber::IsAvailable() && !auto_tr_model.empty())
          ? "onnx"
          : "poly";
  cfg.separator_backend = HasFlag(argc, argv, "--sep")
                              ? GetFlagValue(argc, argv, "--sep", "hpss")
                              : default_sep;
  cfg.separator_model_path =
      ResolveModelPath(cfg.separator_backend, explicit_sep_model,
                       OVT_DEFAULT_UNET_MODEL, true, exe_dir, studio_root);
  if (cfg.separator_backend == "onnx" && !auto_vocal_model.empty() &&
      auto_vocal_model != cfg.separator_model_path) {
    cfg.separator_vocal_model_path = auto_vocal_model;
  }
  if (HasFlag(argc, argv, "--shifts")) {
    cfg.separator_shifts = static_cast<int>(ParseStrictDouble(
        GetFlagValue(argc, argv, "--shifts"), "--shifts", 0.0, 16.0));
  }
  if (HasFlag(argc, argv, "--overlap")) {
    cfg.separator_overlap = static_cast<float>(ParseStrictDouble(
        GetFlagValue(argc, argv, "--overlap"), "--overlap", 0.0, 0.9));
  }
  if (HasFlag(argc, argv, "--stereo-swap")) {
    cfg.separator_stereo_swap = true;
  }
  cfg.transcriber_backend =
      HasFlag(argc, argv, "--transcribe")
          ? GetFlagValue(argc, argv, "--transcribe", "poly")
          : default_tr;
  cfg.transcriber_model_path =
      ResolveModelPath(cfg.transcriber_backend, explicit_tr_model,
                       OVT_DEFAULT_CNN_MODEL, false, exe_dir, studio_root);
  cfg.instrument = GetFlagValue(argc, argv, "--instrument", "guitar");
  cfg.window_sec = window_sec;
  // The browser Studio UI renders VexFlow notation rather than ASCII tabs.
  cfg.tab_width_chars = 0;

  if (cfg.separator_backend == "onnx") {
    ValidateOnnxSeparator(cfg.separator_model_path);
  }
  if (cfg.transcriber_backend == "onnx") {
    ValidateOnnxTranscriber(cfg.transcriber_model_path);
  }

  std::string startup_provider = "none";
  bool startup_gpu = false;
  if (OnnxDemucsSeparator::IsAvailable()) {
    startup_provider = OnnxDemucsSeparator::DetectExecutionProvider();
    startup_gpu = OnnxDemucsSeparator::IsGpuAvailable();
  } else if (OnnxBasicPitchTranscriber::IsAvailable()) {
    startup_provider = OnnxBasicPitchTranscriber::DetectExecutionProvider();
    startup_gpu = OnnxBasicPitchTranscriber::IsGpuAvailable();
  }

  overtone::core::DecodeOptions dopts;
  dopts.ffmpeg_path = ffmpeg_tool.executable;
  dopts.ffprobe_path = ffprobe_tool.executable;
  const AudioBuffer mix =
      has_audio_arg ? ReadAudio(audio_path, dopts) : BuildDemoMix();
  std::cout << "Analyzing \"" << cfg.track_title << "\" via "
            << cfg.separator_backend << " + " << cfg.transcriber_backend
            << " (provider_candidate=" << startup_provider
            << ", gpu_provider_listed=" << (startup_gpu ? "yes" : "no")
            << ")...\n";
  // Only automatically discovered models are optional. If a downloaded
  // file is corrupt, keep the other stage and don't offer the broken file
  // again for every import. An explicit model selection must report errors.
  bool skip_sep_model = false;
  bool skip_tr_model = false;
  std::shared_ptr<LiveAnalyzer> analyzer;
  while (!analyzer) {
    try {
      analyzer = std::make_shared<LiveAnalyzer>(mix, cfg);
    } catch (const overtone::core::OnnxModelError& error) {
      if (error.is_separator() && cfg.separator_backend == "onnx" &&
          !HasFlag(argc, argv, "--sep") && explicit_sep_model.empty()) {
        skip_sep_model = true;
        cfg.separator_backend = "hpss";
        cfg.separator_model_path.clear();
        std::cerr << "Using HPSS instead of the detected separator: ";
      } else if (!error.is_separator() && cfg.transcriber_backend == "onnx" &&
                 !HasFlag(argc, argv, "--transcribe") &&
                 explicit_tr_model.empty()) {
        skip_tr_model = true;
        cfg.transcriber_backend = "poly";
        cfg.transcriber_model_path.clear();
        std::cerr << "Using polyphonic transcription instead of Basic Pitch: ";
      } else {
        throw;
      }
      std::cerr << error.what() << "\n";
    }
  }

  overtone::web_ui::WebServerConfig wcfg;
  wcfg.host = host;
  wcfg.port = port;
  wcfg.stream_fps = fps;
  wcfg.allow_ytdlp = allow_ytdlp;
  wcfg.allow_direct_url = true;
  wcfg.ytdlp_path = ytdlp_tool.executable;
  wcfg.ytdlp_prefix_args = ytdlp_tool.prefix_args;
  wcfg.ytdlp_auto_detected = ytdlp_tool.auto_detected;
  wcfg.ffmpeg_path = ffmpeg_tool.executable;
  wcfg.ffmpeg_auto_detected = ffmpeg_tool.auto_detected;
  wcfg.curl_path = curl_tool.executable;
  const std::string caption_python = overtone::core::DiscoverCaptionPython(
      GetFlagValue(argc, argv, "--caption-python"), studio_root);
  wcfg.caption_python = caption_python;
  wcfg.caption_script =
      ResolveAssetPath(exe_dir, studio_root, fs::path("ml") /
                                                 "caption_audio.py");
  if (wcfg.caption_script.empty() && !studio_root.empty()) {
    wcfg.caption_script =
        PathToUtf8String(fs::path(studio_root) / "ml" / "caption_audio.py");
  }
  wcfg.caption_model = GetFlagValue(argc, argv, "--caption-model", "tiny.en");
  wcfg.default_unet_model =
      cfg.separator_backend == "unet"
          ? cfg.separator_model_path
          : ResolveModelPath("unet", {}, OVT_DEFAULT_UNET_MODEL, true,
                             exe_dir, studio_root);
  wcfg.default_cnn_model =
      cfg.transcriber_backend == "cnn"
          ? cfg.transcriber_model_path
          : ResolveModelPath("cnn", {}, OVT_DEFAULT_CNN_MODEL, false,
                             exe_dir, studio_root);
  if (!skip_sep_model) {
    wcfg.default_onnx_sep_model = cfg.separator_backend == "onnx"
                                      ? cfg.separator_model_path
                                      : auto_sep_model;
    if (!auto_vocal_model.empty() &&
        auto_vocal_model != wcfg.default_onnx_sep_model) {
      wcfg.default_onnx_vocal_model = auto_vocal_model;
    }
  }
  if (!skip_tr_model) {
    wcfg.default_onnx_transcribe_model = cfg.transcriber_backend == "onnx"
                                             ? cfg.transcriber_model_path
                                             : auto_tr_model;
  }
  for (const auto& root : BuildAssetRoots(exe_dir, studio_root)) {
    const fs::path cand = root / "web" / "dist";
    std::error_code ec;
    if (fs::exists(cand / "index.html", ec) && !ec) {
      const fs::path canon = fs::weakly_canonical(cand, ec);
      wcfg.web_dist_dir =
          ec ? PathToUtf8String(cand) : PathToUtf8String(canon);
      break;
    }
  }
  if (wcfg.web_dist_dir.empty()) {
    std::cout << "Using the embedded UI. Run npm --prefix web run build and "
                 "restart for the full studio and track captions.\n";
  }
  overtone::web_ui::WebServer server(analyzer, wcfg);
  std::string err;
  if (!server.Start(&err)) {
    throw std::runtime_error("Failed to start web UI server: " + err);
  }

  std::string ytdlp_desc = "not found";
  if (ytdlp_tool.found) {
    ytdlp_desc = ytdlp_tool.executable;
    for (const auto& arg : ytdlp_tool.prefix_args) {
      ytdlp_desc += " " + arg;
    }
    if (ytdlp_tool.auto_detected) ytdlp_desc += " (auto)";
  }
  std::string ffmpeg_desc = "not found";
  if (ffmpeg_tool.found) {
    ffmpeg_desc = ffmpeg_tool.executable;
    if (ffmpeg_tool.auto_detected) ffmpeg_desc += " (auto)";
  }
  const bool captions_ok =
      !caption_python.empty() &&
      overtone::core::IsExecutableAvailable(caption_python);
  std::cout << "Overtone Studio UI running at " << server.url()
            << " (press Enter to stop)\n";
  if (allow_ytdlp) {
    std::cout << "Permissions: URL import is active for audio you own or have "
                 "permission to analyze (--no-ytdlp disables it; Spotify uses "
                 "the official player and a separate local file).\n";
  } else {
    std::cout << "URL import disabled (--no-ytdlp).\n";
  }
  std::cout << "Backends: separator=" << cfg.separator_backend
            << " | transcriber=" << cfg.transcriber_backend
            << " | separator_provider=" << analyzer->separator_provider()
            << " | transcriber_provider=" << analyzer->transcriber_provider()
            << "\n";
  std::cout << "Tools: yt-dlp=" << ytdlp_desc << " | ffmpeg=" << ffmpeg_desc
            << " | js=" << (js_runtime.empty() ? "not found" : js_runtime)
            << " | captions=" << (captions_ok ? caption_python : "not set")
            << " | onnx_sep="
            << ((OnnxDemucsSeparator::IsAvailable() &&
                 !wcfg.default_onnx_sep_model.empty())
                    ? wcfg.default_onnx_sep_model
                    : (OnnxDemucsSeparator::IsAvailable() ? "no model"
                                                          : "disabled"))
            << " | onnx_vocal="
            << ((OnnxDemucsSeparator::IsAvailable() &&
                 !wcfg.default_onnx_vocal_model.empty())
                    ? wcfg.default_onnx_vocal_model
                    : (OnnxDemucsSeparator::IsAvailable() ? "off"
                                                          : "disabled"))
            << " | onnx_transcribe="
            << ((OnnxBasicPitchTranscriber::IsAvailable() &&
                 !wcfg.default_onnx_transcribe_model.empty())
                    ? wcfg.default_onnx_transcribe_model
                    : (OnnxBasicPitchTranscriber::IsAvailable() ? "no model"
                                                                : "disabled"));
  if (OnnxDemucsSeparator::IsAvailable()) {
    std::cout << " | onnx_provider_listed="
              << OnnxDemucsSeparator::DetectExecutionProvider();
  } else if (OnnxBasicPitchTranscriber::IsAvailable()) {
    std::cout << " | onnx_provider_listed="
              << OnnxBasicPitchTranscriber::DetectExecutionProvider();
  }
  std::cout << "\n";
  if (!ytdlp_tool.found || !ffmpeg_tool.found) {
    std::cout << "Hint: Run start-overtone.bat (Windows) or "
                 "./start-overtone.sh (macOS/Linux) to install missing "
                 "portable tools into tools/.\n";
  }
  if (!analyzer->fallback_note().empty()) {
    std::cout << "Note: melody/chord source fell back to "
              << analyzer->fallback_note() << ".\n";
  }
#ifdef _WIN32
  if (!no_open) TryOpenBrowser(server.url());
#else
  (void)no_open;
#endif
  g_stop_requested.store(false);
  auto prev_sigint = std::signal(SIGINT, OnStopSignal);
  auto prev_sigterm = std::signal(SIGTERM, OnStopSignal);
  std::atomic<bool> stdin_done{false};
  std::thread stdin_thread([&stdin_done]() {
    std::string line;
    if (std::getline(std::cin, line)) {
      stdin_done.store(true);
    }
  });
  stdin_thread.detach();
  while (!g_stop_requested.load() && !stdin_done.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  std::signal(SIGINT, prev_sigint);
  std::signal(SIGTERM, prev_sigterm);
  server.Stop();
  return 0;
#endif
}

int CmdDemo(int argc, char** argv) {
  if (argc < 3) {
    PrintUsage();
    return 1;
  }
  const fs::path out_dir = argv[2];
  fs::create_directories(out_dir);

  constexpr int kSampleRate = 16000;
  AudioBuffer vocals;
  AudioBuffer other;
  const AudioBuffer mix = BuildDemoMix(&vocals, &other);
  WriteWavPcm16((out_dir / "demo_mix.wav").string(), mix);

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

  const auto key = EstimateKey(poly_notes);
  const auto score = QuantizeNotes(poly_notes, grid, key);
  const Tuning guitar = GuitarStandardTuning();
  const auto tab_notes = SolveTablature(score, guitar);
  const auto chords = EstimateChords(poly_notes, grid);
  MusicXmlOptions xml_opts;
  xml_opts.title = "Demo C Major";
  xml_opts.part_name = guitar.name;
  xml_opts.include_tab = true;
  xml_opts.tuning = guitar;
  xml_opts.include_chords = !chords.empty();
  xml_opts.chords = chords;
  const std::string xml_path = (out_dir / "demo_score.musicxml").string();
  if (!WriteMusicXml(xml_path, score, tab_notes, xml_opts)) {
    throw std::runtime_error("Failed to write MusicXML file: " + xml_path);
  }

  std::cout << "\n=== Stage 4: Sheet Music & Guitar Tab ===\n";
  std::cout << "Tempo: " << std::fixed << std::setprecision(1) << grid.bpm
            << " BPM | Key: " << key.Name() << " | Chords:";
  for (const auto& ch : chords) std::cout << " " << ch.symbol;
  std::cout << " | MusicXML: " << xml_path << "\n";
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
  const std::string cmd = argv[1];
  if (cmd == "--help" || cmd == "-h") {
    PrintUsage();
    return 0;
  }
  if (cmd == "--version" || cmd == "-v") {
    std::cout << "Overtone " << kOvertoneVersion << "\n";
    return 0;
  }
  const fs::path exe_dir = ResolveExeDir(argc, argv);
  const std::string studio_root = ResolveStudioRoot(exe_dir);
  try {
    if (cmd == "index") return CmdIndex(argc, argv, studio_root);
    if (cmd == "recognize") return CmdRecognize(argc, argv, studio_root);
    if (cmd == "separate") return CmdSeparate(argc, argv, exe_dir, studio_root);
    if (cmd == "transcribe") return CmdTranscribe(argc, argv, studio_root);
    if (cmd == "score") return CmdScore(argc, argv, studio_root);
    if (cmd == "pipeline") return CmdPipeline(argc, argv, exe_dir, studio_root);
    if (cmd == "live") return CmdLive(argc, argv, exe_dir, studio_root);
    if (cmd == "serve") return CmdServe(argc, argv, exe_dir, studio_root);
    if (cmd == "demo") return CmdDemo(argc, argv);
    PrintUsage();
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
