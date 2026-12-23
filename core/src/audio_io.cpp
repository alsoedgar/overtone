#include "overtone/core/audio_io.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/core/process.h"
#include "overtone/core/wav.h"

namespace overtone::core {
namespace {

constexpr std::size_t kSniffBytes = 512;
constexpr std::size_t kMaxProbeBytes = 65536;
constexpr int kVersionTimeoutMs = 5000;
constexpr int kProbeTimeoutMs = 15000;

constexpr int kMinValidSampleRate = 8000;
constexpr int kMaxValidSampleRate = 384000;
constexpr int kMinValidChannels = 1;
constexpr int kMaxValidChannels = 16;

bool HasWebmEbmlMagic(const std::uint8_t* data, std::size_t size) {
  return data != nullptr && size >= 4 && data[0] == 0x1Au &&
         data[1] == 0x45u && data[2] == 0xDFu && data[3] == 0xA3u;
}

std::string ToLowerAscii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string SafeCliPathArg(const std::string& path) {
  if (!path.empty() && path.front() == '-') {
    return "./" + path;
  }
  return path;
}

AudioFormat DetectFormatFromExtension(const std::string& path) {
  const std::string ext =
      ToLowerAscii(std::filesystem::path(path).extension().string());
  if (ext == ".wav") return AudioFormat::kWav;
  if (ext == ".flac") return AudioFormat::kFlac;
  if (ext == ".ogg" || ext == ".oga") return AudioFormat::kOgg;
  if (ext == ".opus") return AudioFormat::kOpus;
  if (ext == ".mp3") return AudioFormat::kMp3;
  if (ext == ".m4a" || ext == ".mp4" || ext == ".aac") return AudioFormat::kM4a;
  if (ext == ".webm") return AudioFormat::kWebm;
  return AudioFormat::kUnknown;
}

std::string ResolveFfprobePath(const DecodeOptions& options) {
  if (options.ffprobe_path != "ffprobe" || options.ffmpeg_path == "ffmpeg") {
    return options.ffprobe_path;
  }
  const std::filesystem::path ff(options.ffmpeg_path);
  if (ff.has_parent_path()) {
    const std::string probe_name =
        (ToLowerAscii(ff.extension().string()) == ".exe") ? "ffprobe.exe"
                                                          : "ffprobe";
    return (ff.parent_path() / probe_name).string();
  }
  return options.ffprobe_path;
}

std::string FormatMissingFfmpegError(AudioFormat format,
                                     const std::string& path,
                                     const std::string& ffmpeg_path,
                                     bool writing) {
  const std::string action = writing ? "write" : "decode";
  return "Cannot " + action + " " + AudioFormatName(format) + " file '" + path +
         "': ffmpeg ('" + ffmpeg_path +
         "') is not available. Convert the file to WAV, run "
         "start-overtone.bat (Windows) or ./start-overtone.sh (macOS/Linux), "
         "or pass --ffmpeg-path.";
}

AudioBuffer ConvertChannels(const AudioBuffer& input, int target_channels) {
  if (target_channels <= 0 || input.channels == target_channels) {
    return input;
  }
  if (target_channels == 1) {
    return input.ToMono();
  }
  if (input.channels == 1 && target_channels == 2) {
    AudioBuffer out;
    out.sample_rate = input.sample_rate;
    out.channels = 2;
    const std::size_t frames = input.num_frames();
    out.samples.resize(frames * 2);
    for (std::size_t i = 0; i < frames; ++i) {
      const float s = input.samples[i];
      out.samples[i * 2] = s;
      out.samples[i * 2 + 1] = s;
    }
    return out;
  }
  throw std::runtime_error("Unsupported channel conversion from " +
                           std::to_string(input.channels) + " to " +
                           std::to_string(target_channels));
}

bool ProbeAudioStreamParams(const std::string& ffprobe_path,
                            const std::string& path, int& sample_rate,
                            int& channels) {
  const std::vector<std::string> args = {
      "-v",
      "error",
      "-protocol_whitelist",
      "file,pipe",
      "-select_streams",
      "a:0",
      "-show_entries",
      "stream=sample_rate,channels",
      "-of",
      "default=noprint_wrappers=1:nokey=0",
      SafeCliPathArg(path),
  };
  ProcessOptions opts;
  opts.timeout_ms = kProbeTimeoutMs;
  opts.max_stdout_bytes = kMaxProbeBytes;
  opts.capture_stdout = true;
  opts.capture_stderr = true;
  const ProcessResult res = RunProcess(ffprobe_path, args, opts);
  if (!res.spawned || res.timed_out || res.stdout_limit_exceeded ||
      res.exit_code != 0) {
    return false;
  }

  const std::string text(reinterpret_cast<const char*>(res.stdout_bytes.data()),
                         res.stdout_bytes.size());
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    constexpr const char* kSrPrefix = "sample_rate=";
    constexpr const char* kChPrefix = "channels=";
    try {
      if (line.rfind(kSrPrefix, 0) == 0) {
        sample_rate = std::stoi(line.substr(std::strlen(kSrPrefix)));
      } else if (line.rfind(kChPrefix, 0) == 0) {
        channels = std::stoi(line.substr(std::strlen(kChPrefix)));
      }
    } catch (const std::exception&) {
      return false;
    }
  }
  return sample_rate > 0 && channels > 0;
}

std::string TrimAscii(const std::string& s) {
  std::size_t start = 0;
  while (start < s.size() &&
         std::isspace(static_cast<unsigned char>(s[start]))) {
    ++start;
  }
  std::size_t end = s.size();
  while (end > start &&
         std::isspace(static_cast<unsigned char>(s[end - 1]))) {
    --end;
  }
  return s.substr(start, end - start);
}

bool ParsePositiveInt(const std::string& text, int& value) {
  if (text.empty()) return false;
  std::int64_t acc = 0;
  for (char c : text) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    acc = acc * 10 + (c - '0');
    if (acc > 1000000) return false;
  }
  if (acc <= 0) return false;
  value = static_cast<int>(acc);
  return true;
}

int ParseChannelCountToken(const std::string& raw_token) {
  std::string token = ToLowerAscii(TrimAscii(raw_token));
  const std::size_t paren_pos = token.find('(');
  if (paren_pos != std::string::npos) {
    token = TrimAscii(token.substr(0, paren_pos));
  }
  if (token == "mono") return 1;
  if (token == "stereo") return 2;
  if (token == "2.1" || token == "3.0") return 3;
  if (token == "quad" || token == "4.0") return 4;
  if (token == "5.0") return 5;
  if (token == "5.1") return 6;
  if (token == "6.1") return 7;
  if (token == "7.1") return 8;
  for (const char* suffix : {" channels", " channel"}) {
    const std::size_t suffix_len = std::strlen(suffix);
    if (token.size() > suffix_len &&
        token.compare(token.size() - suffix_len, suffix_len, suffix) == 0) {
      int ch = 0;
      const std::string count_str =
          TrimAscii(token.substr(0, token.size() - suffix_len));
      if (ParsePositiveInt(count_str, ch)) {
        return ch;
      }
    }
  }
  return 0;
}

bool ProbeAudioStreamParamsViaFfmpeg(const std::string& ffmpeg_path,
                                     const std::string& path, int& sample_rate,
                                     int& channels) {
  const std::vector<std::string> args = {
      "-nostdin",
      "-hide_banner",
      "-protocol_whitelist",
      "file,pipe",
      "-threads",
      "0",
      "-i",
      SafeCliPathArg(path),
  };
  ProcessOptions opts;
  opts.timeout_ms = kProbeTimeoutMs;
  opts.max_stderr_bytes = kMaxProbeBytes;
  opts.capture_stdout = false;
  opts.capture_stderr = true;
  const ProcessResult res = RunProcess(ffmpeg_path, args, opts);
  // ffmpeg exits non-zero when invoked with -i and no output file; stderr
  // still contains the probed stream descriptions.
  if (!res.spawned || res.timed_out) {
    return false;
  }

  std::istringstream iss(res.stderr_text);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.find("Stream #") == std::string::npos) continue;
    const std::size_t audio_pos = line.find("Audio:");
    if (audio_pos == std::string::npos) continue;

    std::vector<std::string> fields;
    std::size_t pos = audio_pos + 6;
    while (pos <= line.size()) {
      const std::size_t comma = line.find(',', pos);
      if (comma == std::string::npos) {
        fields.push_back(TrimAscii(line.substr(pos)));
        break;
      }
      fields.push_back(TrimAscii(line.substr(pos, comma - pos)));
      pos = comma + 1;
    }

    int parsed_sr = 0;
    int parsed_ch = 0;
    std::size_t sr_field_idx = fields.size();
    for (std::size_t i = 0; i < fields.size(); ++i) {
      const std::string lower = ToLowerAscii(fields[i]);
      const std::size_t hz_pos = lower.find(" hz");
      if (hz_pos != std::string::npos) {
        const std::string sr_str = TrimAscii(fields[i].substr(0, hz_pos));
        if (ParsePositiveInt(sr_str, parsed_sr)) {
          sr_field_idx = i;
          break;
        }
      }
    }
    if (sr_field_idx < fields.size()) {
      for (std::size_t i = sr_field_idx + 1; i < fields.size(); ++i) {
        parsed_ch = ParseChannelCountToken(fields[i]);
        if (parsed_ch > 0) break;
      }
    }
    if (parsed_sr >= kMinValidSampleRate && parsed_sr <= kMaxValidSampleRate &&
        parsed_ch >= kMinValidChannels && parsed_ch <= kMaxValidChannels) {
      sample_rate = parsed_sr;
      channels = parsed_ch;
      return true;
    }
  }
  return false;
}

}  // namespace

const char* AudioFormatName(AudioFormat format) {
  switch (format) {
    case AudioFormat::kWav:
      return "WAV";
    case AudioFormat::kFlac:
      return "FLAC";
    case AudioFormat::kOgg:
      return "OGG";
    case AudioFormat::kOpus:
      return "Opus";
    case AudioFormat::kMp3:
      return "MP3";
    case AudioFormat::kM4a:
      return "M4A";
    case AudioFormat::kWebm:
      return "WebM";
    case AudioFormat::kUnknown:
    default:
      return "unknown";
  }
}

AudioFormat DetectAudioFormatFromBytes(const std::uint8_t* data,
                                       std::size_t size) {
  if (data == nullptr || size == 0) return AudioFormat::kUnknown;

  if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
      std::memcmp(data + 8, "WAVE", 4) == 0) {
    return AudioFormat::kWav;
  }
  if (size >= 4 && std::memcmp(data, "fLaC", 4) == 0) {
    return AudioFormat::kFlac;
  }
  if (size >= 4 && std::memcmp(data, "OggS", 4) == 0) {
    // RFC 7845: Ogg page segment count is at byte 26; packet payload follows.
    if (size >= 27) {
      const std::size_t payload_offset =
          27u + static_cast<std::size_t>(data[26]);
      if (size >= payload_offset + 8u &&
          std::memcmp(data + payload_offset, "OpusHead", 8) == 0) {
        return AudioFormat::kOpus;
      }
    }
    return AudioFormat::kOgg;
  }
  if (size >= 3 && std::memcmp(data, "ID3", 3) == 0) {
    return AudioFormat::kMp3;
  }
  if (size >= 3 && data[0] == 0xFFu && (data[1] & 0xE0u) == 0xE0u) {
    const std::uint8_t version =
        static_cast<std::uint8_t>((data[1] >> 3) & 0x03u);
    const std::uint8_t layer =
        static_cast<std::uint8_t>((data[1] >> 1) & 0x03u);
    const std::uint8_t bitrate_idx =
        static_cast<std::uint8_t>((data[2] >> 4) & 0x0Fu);
    const std::uint8_t sr_idx =
        static_cast<std::uint8_t>((data[2] >> 2) & 0x03u);
    if (version != 0x01u && layer == 0x01u && bitrate_idx != 0x00u &&
        bitrate_idx != 0x0Fu && sr_idx != 0x03u) {
      return AudioFormat::kMp3;
    }
  }
  if (size >= 12 && std::memcmp(data + 4, "ftyp", 4) == 0) {
    static constexpr std::array<const char*, 9> kBrands = {
        "M4A ", "M4B ", "M4P ", "M4V ", "mp41", "mp42", "isom", "iso2", "dash"};
    for (const char* brand : kBrands) {
      if (std::memcmp(data + 8, brand, 4) == 0) {
        return AudioFormat::kM4a;
      }
    }
  }
  if (HasWebmEbmlMagic(data, size)) {
    return AudioFormat::kWebm;
  }
  return AudioFormat::kUnknown;
}

AudioFormat DetectAudioFormat(const std::string& path) {
  std::ifstream in(std::filesystem::path(path), std::ios::binary);
  if (in) {
    std::array<std::uint8_t, kSniffBytes> header{};
    in.read(reinterpret_cast<char*>(header.data()),
            static_cast<std::streamsize>(header.size()));
    const std::size_t bytes_read = static_cast<std::size_t>(in.gcount());
    const AudioFormat sniffed =
        DetectAudioFormatFromBytes(header.data(), bytes_read);
    if (sniffed != AudioFormat::kUnknown) {
      return sniffed;
    }
  }
  return DetectFormatFromExtension(path);
}

bool IsFfmpegAvailable(const std::string& ffmpeg_path) {
  if (ffmpeg_path.empty()) return false;
  static std::mutex cache_mu;
  static std::unordered_map<std::string, bool> cache;
  {
    std::lock_guard<std::mutex> lock(cache_mu);
    const auto it = cache.find(ffmpeg_path);
    if (it != cache.end()) return it->second;
  }
  bool ok = false;
  if (IsExecutableAvailable(ffmpeg_path)) {
    ProcessOptions opts;
    opts.timeout_ms = kVersionTimeoutMs;
    opts.capture_stdout = false;
    opts.capture_stderr = false;
    const ProcessResult res = RunProcess(ffmpeg_path, {"-version"}, opts);
    ok = res.spawned && !res.timed_out && res.exit_code == 0;
  }
  std::lock_guard<std::mutex> lock(cache_mu);
  cache[ffmpeg_path] = ok;
  return ok;
}

AudioBuffer WavDecoder::Decode(const std::string& path,
                               const DecodeOptions& options) const {
  if (options.max_bytes > 0) {
    std::ifstream in(std::filesystem::path(path), std::ios::binary);
    if (in) {
      in.seekg(0, std::ios::end);
      const std::streampos end_pos = in.tellg();
      if (end_pos > 0) {
        in.seekg(0, std::ios::beg);
        const WavHeader hdr =
            ParseWavHeader(in, static_cast<std::uint64_t>(end_pos));
        if (hdr.data_size != 0xFFFFFFFFu && hdr.bits_per_sample >= 8 &&
            hdr.channels > 0 && hdr.sample_rate > 0) {
          const std::size_t bps =
              static_cast<std::size_t>(hdr.bits_per_sample / 8);
          const double frames = static_cast<double>(hdr.data_size) /
                                (static_cast<double>(bps) * hdr.channels);
          const double out_ch =
              options.target_channels > 0
                  ? static_cast<double>(options.target_channels)
                  : static_cast<double>(hdr.channels);
          const double out_frames =
              options.target_sample_rate > 0
                  ? frames * (static_cast<double>(options.target_sample_rate) /
                              static_cast<double>(hdr.sample_rate))
                  : frames;
          const double est_bytes = out_frames * out_ch * sizeof(float);
          if (est_bytes > static_cast<double>(options.max_bytes) * 1.05) {
            throw std::runtime_error(
                "Decoded WAV buffer exceeds max_bytes limit: " + path);
          }
        }
      }
    }
  }
  AudioBuffer buf = ReadWav(path);
  buf = ConvertChannels(buf, options.target_channels);
  if (options.target_sample_rate > 0 &&
      buf.sample_rate != options.target_sample_rate) {
    buf = ResampleAudio(buf, options.target_sample_rate);
  }
  if (options.max_bytes > 0 &&
      buf.samples.size() > options.max_bytes / sizeof(float)) {
    throw std::runtime_error("Decoded WAV buffer exceeds max_bytes limit: " +
                             path);
  }
  return buf;
}

AudioBuffer FfmpegDecoder::Decode(const std::string& path,
                                  const DecodeOptions& options) const {
  const AudioFormat format = DetectAudioFormat(path);
  if (!IsFfmpegAvailable(options.ffmpeg_path)) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, options.ffmpeg_path, false));
  }

  int sample_rate = options.target_sample_rate;
  int channels = options.target_channels;
  if (sample_rate <= 0 || channels <= 0) {
    int probed_sr = 0;
    int probed_ch = 0;
    const std::string ffprobe = ResolveFfprobePath(options);
    const bool probed =
        ProbeAudioStreamParams(ffprobe, path, probed_sr, probed_ch) ||
        ProbeAudioStreamParamsViaFfmpeg(options.ffmpeg_path, path, probed_sr,
                                        probed_ch);
    if (!probed) {
      throw std::runtime_error(
          "Failed to probe " + std::string(AudioFormatName(format)) +
          " stream metadata for '" + path + "' using '" + ffprobe +
          "' or '" + options.ffmpeg_path +
          "'. Convert the file to WAV or install ffmpeg/ffprobe.");
    }
    if (sample_rate <= 0) sample_rate = probed_sr;
    if (channels <= 0) channels = probed_ch;
  }

  std::vector<std::string> args = {
      "-nostdin",
      "-v",
      "error",
      "-protocol_whitelist",
      "file,pipe",
      "-threads",
      "0",
      "-i",
      SafeCliPathArg(path),
      "-vn",
      "-sn",
      "-dn",
  };
  if (options.target_sample_rate > 0) {
    args.push_back("-ar");
    args.push_back(std::to_string(options.target_sample_rate));
  }
  if (options.target_channels > 0) {
    args.push_back("-ac");
    args.push_back(std::to_string(options.target_channels));
  }
  args.push_back("-f");
  args.push_back("f32le");
  args.push_back("-acodec");
  args.push_back("pcm_f32le");
  args.push_back("pipe:1");

  ProcessOptions proc_opts;
  proc_opts.timeout_ms = 180000;
  proc_opts.max_stdout_bytes = options.max_bytes;
  proc_opts.capture_stdout = true;
  proc_opts.capture_stderr = true;
  const ProcessResult res = RunProcess(options.ffmpeg_path, args, proc_opts);
  if (!res.spawned) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, options.ffmpeg_path, false));
  }
  if (res.timed_out) {
    throw std::runtime_error(
        "ffmpeg timed out while decoding " +
        std::string(AudioFormatName(format)) + " file '" + path + "'");
  }
  if (res.stdout_limit_exceeded) {
    throw std::runtime_error(
        "Decoded " + std::string(AudioFormatName(format)) + " audio from '" +
        path + "' exceeded max_bytes limit (" +
        std::to_string(options.max_bytes) + " bytes)");
  }
  if (res.exit_code != 0) {
    throw std::runtime_error(
        "ffmpeg failed to decode " + std::string(AudioFormatName(format)) +
        " file '" + path + "' (exit code " + std::to_string(res.exit_code) +
        (res.stderr_text.empty() ? "" : ": " + res.stderr_text) +
        "). Convert the file to WAV or verify the input file is valid.");
  }

  const std::size_t frame_bytes =
      sizeof(float) * static_cast<std::size_t>(channels);
  if ((res.stdout_bytes.size() % frame_bytes) != 0) {
    throw std::runtime_error(
        "Decoded PCM stream for " + std::string(AudioFormatName(format)) +
        " file '" + path + "' is not frame-aligned");
  }

  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = channels;
  const std::size_t sample_count = res.stdout_bytes.size() / sizeof(float);
  out.samples.resize(sample_count);
  if (sample_count > 0) {
    std::memcpy(out.samples.data(), res.stdout_bytes.data(),
                sample_count * sizeof(float));
  }
  return out;
}

AudioBuffer ReadAudio(const std::string& path, const DecodeOptions& options) {
  const AudioFormat format = DetectAudioFormat(path);
  if (format == AudioFormat::kWav) {
    WavDecoder decoder;
    return decoder.Decode(path, options);
  }
  if (options.allow_ffmpeg) {
    FfmpegDecoder decoder;
    return decoder.Decode(path, options);
  }
  throw std::runtime_error(
      "Cannot decode " + std::string(AudioFormatName(format)) + " file '" +
      path +
      "' without ffmpeg enabled. Convert the file to WAV or enable/install "
      "ffmpeg.");
}

void WriteAudio(const std::string& path, const AudioBuffer& audio,
                bool allow_ffmpeg, const std::string& ffmpeg_path) {
  const AudioFormat format = DetectFormatFromExtension(path);
  if (format == AudioFormat::kWav) {
    WriteWavPcm16(path, audio);
    return;
  }
  if (!allow_ffmpeg) {
    throw std::runtime_error(
        "Cannot write " + std::string(AudioFormatName(format)) + " file '" +
        path +
        "' without ffmpeg enabled. Export as WAV or enable/install ffmpeg.");
  }
  if (audio.channels <= 0 || audio.channels > 65535 || audio.sample_rate <= 0) {
    throw std::invalid_argument("Invalid AudioBuffer for WriteAudio");
  }
  if (!IsFfmpegAvailable(ffmpeg_path)) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, ffmpeg_path, true));
  }

  const std::vector<std::string> args = {
      "-y",
      "-v",
      "error",
      "-protocol_whitelist",
      "file,pipe",
      "-f",
      "f32le",
      "-ar",
      std::to_string(audio.sample_rate),
      "-ac",
      std::to_string(audio.channels),
      "-i",
      "pipe:0",
      SafeCliPathArg(path),
  };
  std::vector<float> clean_samples(audio.samples.size());
  for (std::size_t i = 0; i < audio.samples.size(); ++i) {
    const float s = audio.samples[i];
    clean_samples[i] = std::isfinite(s) ? s : 0.0f;
  }
  ProcessOptions proc_opts;
  proc_opts.timeout_ms = 180000;
  proc_opts.capture_stdout = false;
  proc_opts.capture_stderr = true;
  if (!clean_samples.empty()) {
    proc_opts.stdin_data =
        reinterpret_cast<const std::uint8_t*>(clean_samples.data());
    proc_opts.stdin_size = clean_samples.size() * sizeof(float);
  }
  const ProcessResult res = RunProcess(ffmpeg_path, args, proc_opts);
  if (!res.spawned) {
    throw std::runtime_error(
        FormatMissingFfmpegError(format, path, ffmpeg_path, true));
  }
  if (res.timed_out) {
    throw std::runtime_error(
        "ffmpeg timed out while writing " +
        std::string(AudioFormatName(format)) + " file '" + path + "'");
  }
  if (res.exit_code != 0) {
    throw std::runtime_error(
        "ffmpeg failed to write " + std::string(AudioFormatName(format)) +
        " file '" + path + "' (exit code " + std::to_string(res.exit_code) +
        (res.stderr_text.empty() ? "" : ": " + res.stderr_text) +
        "). Export as WAV or check the output path.");
  }
}

}  // namespace overtone::core
