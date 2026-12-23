#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "overtone/core/audio_io.h"
#include "overtone/core/audio_stream.h"
#include "overtone/core/dsp.h"
#include "overtone/core/process.h"
#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/core/wav.h"
#include "overtone/test/check.h"

using overtone::core::AudioBuffer;
using overtone::core::AudioFormat;
using overtone::core::AudioRingBuffer;
using overtone::core::BufferFrameSource;
using overtone::core::ComputeSpectralFlux;
using overtone::core::DecodeOptions;
using overtone::core::DetectAudioFormat;
using overtone::core::DetectAudioFormatFromBytes;
using overtone::core::EncodeWavPcm16;
using overtone::core::FfmpegDecoder;
using overtone::core::FftInPlace;
using overtone::core::FftPlan;
using overtone::core::HzToMidi;
using overtone::core::IsExecutableAvailable;
using overtone::core::IsFfmpegAvailable;
using overtone::core::Istft;
using overtone::core::MidiToHz;
using overtone::core::MidiToNoteName;
using overtone::core::MidiToOctave;
using overtone::core::MidiToPitchClass;
using overtone::core::ParseWavHeader;
using overtone::core::ProcessOptions;
using overtone::core::ProcessResult;
using overtone::core::ReadAudio;
using overtone::core::ReadWav;
using overtone::core::ResampleAudio;
using overtone::core::RingBufferFrameSource;
using overtone::core::RunProcess;
using overtone::core::Stft;
using overtone::core::SynthNotes;
using overtone::core::WavHeader;
using overtone::core::WavStreamFrameSource;
using overtone::core::WindowedFrameReader;
using overtone::core::WindowType;
using overtone::core::WriteAudio;
using overtone::core::WriteWavFloat32;
using overtone::core::WriteWavPcm16;

namespace {

void AppendU16Le(std::string& buf, std::uint16_t v) {
  buf.push_back(static_cast<char>(v & 0xFFu));
  buf.push_back(static_cast<char>((v >> 8) & 0xFFu));
}

void AppendU32Le(std::string& buf, std::uint32_t v) {
  buf.push_back(static_cast<char>(v & 0xFFu));
  buf.push_back(static_cast<char>((v >> 8) & 0xFFu));
  buf.push_back(static_cast<char>((v >> 16) & 0xFFu));
  buf.push_back(static_cast<char>((v >> 24) & 0xFFu));
}

std::string BuildWavBytes(
    std::uint16_t format, std::uint16_t channels, std::uint32_t sample_rate,
    std::uint16_t bits_per_sample, const std::string& payload,
    std::uint32_t data_size_override = 0, bool use_override = false,
    const std::array<std::uint8_t, 16>* ext_guid = nullptr) {
  const std::uint16_t block_align =
      static_cast<std::uint16_t>(channels * (bits_per_sample / 8));
  const std::uint32_t byte_rate = sample_rate * block_align;
  const std::uint32_t data_size =
      use_override ? data_size_override
                   : static_cast<std::uint32_t>(payload.size());

  std::string out;
  out.append("RIFF", 4);
  AppendU32Le(out, use_override ? 0xFFFFFFFFu
                                : static_cast<std::uint32_t>(
                                      (ext_guid ? 60u : 36u) + payload.size()));
  out.append("WAVE", 4);
  out.append("fmt ", 4);
  if (ext_guid != nullptr) {
    AppendU32Le(out, 40u);
    AppendU16Le(out, 0xFFFEu);
    AppendU16Le(out, channels);
    AppendU32Le(out, sample_rate);
    AppendU32Le(out, byte_rate);
    AppendU16Le(out, block_align);
    AppendU16Le(out, bits_per_sample);
    AppendU16Le(out, 22u);
    AppendU16Le(out, bits_per_sample);
    AppendU32Le(out, 0u);
    out.append(reinterpret_cast<const char*>(ext_guid->data()),
               ext_guid->size());
  } else {
    AppendU32Le(out, 16u);
    AppendU16Le(out, format);
    AppendU16Le(out, channels);
    AppendU32Le(out, sample_rate);
    AppendU32Le(out, byte_rate);
    AppendU16Le(out, block_align);
    AppendU16Le(out, bits_per_sample);
  }
  out.append("data", 4);
  AppendU32Le(out, data_size);
  out.append(payload);
  return out;
}

template <typename Fn>
bool ExpectThrows(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

std::vector<std::complex<double>> NaiveDft(
    const std::vector<std::complex<float>>& x, bool inverse) {
  const std::size_t n = x.size();
  std::vector<std::complex<double>> out(n, {0.0, 0.0});
  const double sign = inverse ? 1.0 : -1.0;
  for (std::size_t k = 0; k < n; ++k) {
    std::complex<double> sum(0.0, 0.0);
    for (std::size_t t = 0; t < n; ++t) {
      const double angle =
          sign * 2.0 * std::numbers::pi_v<double> * static_cast<double>(k * t) /
          static_cast<double>(n);
      const std::complex<double> w(std::cos(angle), std::sin(angle));
      sum += std::complex<double>(x[t].real(), x[t].imag()) * w;
    }
    if (inverse) sum /= static_cast<double>(n);
    out[k] = sum;
  }
  return out;
}

}  // namespace

OVT_TEST(pitch_math_conversions) {
  OVT_EXPECT_NEAR(MidiToHz(69.0), 440.0, 1e-6);
  OVT_EXPECT_NEAR(HzToMidi(440.0), 69.0, 1e-6);
  OVT_EXPECT_NEAR(MidiToHz(60.0), 261.625565, 1e-4);
  OVT_EXPECT_EQ(MidiToNoteName(60), std::string("C4"));
  OVT_EXPECT_EQ(MidiToNoteName(61, false), std::string("C#4"));
  OVT_EXPECT_EQ(MidiToNoteName(61, true), std::string("Db4"));
  OVT_EXPECT_EQ(MidiToPitchClass(-1), 11);
  OVT_EXPECT_EQ(MidiToOctave(21), 0);
}

OVT_TEST(fft_roundtrip_and_parseval) {
  constexpr std::size_t kSize = 512;
  std::vector<std::complex<float>> x(kSize);
  double energy_time = 0.0;
  for (std::size_t i = 0; i < kSize; ++i) {
    const float v =
        std::sin(2.0f * std::numbers::pi_v<float> * 17.0f *
                 static_cast<float>(i) / static_cast<float>(kSize)) +
        0.4f * std::cos(2.0f * std::numbers::pi_v<float> * 53.0f *
                        static_cast<float>(i) / static_cast<float>(kSize));
    x[i] = {v, 0.0f};
    energy_time += static_cast<double>(v * v);
  }
  auto spec = x;
  FftInPlace(spec, false);

  double energy_freq = 0.0;
  for (const auto& c : spec) {
    energy_freq += static_cast<double>(std::norm(c));
  }
  energy_freq /= static_cast<double>(kSize);
  OVT_EXPECT_NEAR(energy_time, energy_freq, 1e-3);

  FftInPlace(spec, true);
  for (std::size_t i = 0; i < kSize; ++i) {
    OVT_EXPECT_NEAR(spec[i].real(), x[i].real(), 1e-4);
    OVT_EXPECT_NEAR(spec[i].imag(), 0.0, 1e-4);
  }
}

OVT_TEST(fft_plan_matches_naive_dft_and_real_roundtrip) {
  OVT_EXPECT_TRUE(ExpectThrows([]() { FftPlan bad(0); }));
  OVT_EXPECT_TRUE(ExpectThrows([]() { FftPlan bad(10); }));

  const std::array<std::size_t, 5> sizes = {2, 4, 16, 64, 1024};
  for (std::size_t n : sizes) {
    FftPlan plan(n);
    OVT_EXPECT_EQ(plan.size(), n);

    std::vector<std::complex<float>> x(n);
    std::vector<float> real_in(n);
    for (std::size_t i = 0; i < n; ++i) {
      const float t = static_cast<float>(i);
      const float re = std::sin(0.37f * t) + 0.5f * std::cos(1.13f * t + 0.2f);
      const float im = 0.3f * std::cos(0.71f * t) - 0.2f * std::sin(0.19f * t);
      x[i] = {re, im};
      real_in[i] = re;
    }

    auto fft_out = x;
    plan.Execute(fft_out.data(), false);
    const auto dft_out = NaiveDft(x, false);
    const double tol = n >= 1024 ? 5e-3 : 1e-3;
    for (std::size_t k = 0; k < n; ++k) {
      OVT_EXPECT_NEAR(fft_out[k].real(), dft_out[k].real(), tol);
      OVT_EXPECT_NEAR(fft_out[k].imag(), dft_out[k].imag(), tol);
    }

    plan.Execute(fft_out.data(), true);
    for (std::size_t i = 0; i < n; ++i) {
      OVT_EXPECT_NEAR(fft_out[i].real(), x[i].real(), 1e-4);
      OVT_EXPECT_NEAR(fft_out[i].imag(), x[i].imag(), 1e-4);
    }

    std::vector<std::complex<float>> real_as_complex(n);
    for (std::size_t i = 0; i < n; ++i) real_as_complex[i] = {real_in[i], 0.0f};
    const auto real_dft = NaiveDft(real_as_complex, false);

    std::vector<std::complex<float>> bins(n / 2 + 1);
    plan.ExecuteReal(real_in.data(), bins.data());
    for (std::size_t k = 0; k <= n / 2; ++k) {
      OVT_EXPECT_NEAR(bins[k].real(), real_dft[k].real(), tol);
      OVT_EXPECT_NEAR(bins[k].imag(), real_dft[k].imag(), tol);
    }

    std::vector<float> recon(n, 0.0f);
    plan.ExecuteInverseReal(bins.data(), recon.data());
    for (std::size_t i = 0; i < n; ++i) {
      OVT_EXPECT_NEAR(recon[i], real_in[i], 1e-4);
    }
  }
}

OVT_TEST(stft_istft_cola_reconstruction) {
  constexpr int kSampleRate = 16000;
  const AudioBuffer buf =
      SynthNotes({{0.0, 1.0, 64, 0.6f, 4}, {0.25, 0.9, 69, 0.4f, 3}},
                 kSampleRate, 1.0);
  const auto spec = Stft(buf, 1024, 256, WindowType::kHann);
  const auto recon =
      Istft(spec, static_cast<int>(buf.num_frames()), WindowType::kHann);

  OVT_EXPECT_EQ(recon.num_frames(), buf.num_frames());
  double max_err = 0.0;
  // Exclude edge tapers where fewer overlapping windows sum.
  for (std::size_t i = 512; i + 512 < buf.num_frames(); ++i) {
    max_err = std::max(max_err, static_cast<double>(std::abs(recon.samples[i] -
                                                             buf.samples[i])));
  }
  OVT_EXPECT_TRUE(max_err < 1e-4);
}

OVT_TEST(wav_pcm16_and_float32_roundtrip) {
  const auto tmp_pcm =
      (std::filesystem::temp_directory_path() / "ovt_test_pcm16.wav").string();
  const auto tmp_flt =
      (std::filesystem::temp_directory_path() / "ovt_test_flt32.wav").string();

  AudioBuffer src;
  src.sample_rate = 22050;
  src.channels = 2;
  src.samples.resize(2205 * 2);
  for (std::size_t i = 0; i < 2205; ++i) {
    const float t = static_cast<float>(i) / 22050.0f;
    src.at(i, 0) =
        0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * t);
    src.at(i, 1) =
        0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 660.0f * t);
  }

  WriteWavPcm16(tmp_pcm, src);
  const AudioBuffer read_pcm = ReadWav(tmp_pcm);
  OVT_EXPECT_EQ(read_pcm.sample_rate, src.sample_rate);
  OVT_EXPECT_EQ(read_pcm.channels, src.channels);
  OVT_EXPECT_EQ(read_pcm.num_frames(), src.num_frames());
  for (std::size_t i = 0; i < src.samples.size(); ++i) {
    OVT_EXPECT_NEAR(read_pcm.samples[i], src.samples[i], 1e-3);
  }

  WriteWavFloat32(tmp_flt, src);
  const AudioBuffer read_flt = ReadWav(tmp_flt);
  for (std::size_t i = 0; i < src.samples.size(); ++i) {
    OVT_EXPECT_NEAR(read_flt.samples[i], src.samples[i], 1e-6);
  }

  std::filesystem::remove(tmp_pcm);
  std::filesystem::remove(tmp_flt);
}

OVT_TEST(wav_hardening_extensible_bounds_and_nonfinite) {
  constexpr std::array<std::uint8_t, 16> kPcmGuid = {
      0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
      0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
  constexpr std::array<std::uint8_t, 16> kFloatGuid = {
      0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
      0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
  auto bad_guid = kPcmGuid;
  bad_guid[15] = 0x72;

  std::string pcm_payload;
  AppendU16Le(pcm_payload, static_cast<std::uint16_t>(16384));
  AppendU16Le(pcm_payload,
              static_cast<std::uint16_t>(static_cast<std::int16_t>(-16384)));

  const std::string ext_pcm =
      BuildWavBytes(1, 2, 48000, 16, pcm_payload, 0, false, &kPcmGuid);
  std::istringstream iss_ext_pcm(ext_pcm, std::ios::binary);
  const WavHeader h_pcm = ParseWavHeader(iss_ext_pcm, ext_pcm.size());
  OVT_EXPECT_EQ(h_pcm.audio_format, 1);
  OVT_EXPECT_EQ(h_pcm.channels, 2);
  OVT_EXPECT_EQ(h_pcm.sample_rate, 48000u);
  OVT_EXPECT_EQ(h_pcm.bits_per_sample, 16);
  OVT_EXPECT_EQ(h_pcm.data_size, 4u);

  const float flt_sample = 0.25f;
  std::string flt_payload(sizeof(float), '\0');
  std::memcpy(flt_payload.data(), &flt_sample, sizeof(float));
  const std::string ext_flt =
      BuildWavBytes(3, 1, 44100, 32, flt_payload, 0, false, &kFloatGuid);
  std::istringstream iss_ext_flt(ext_flt, std::ios::binary);
  const WavHeader h_flt = ParseWavHeader(iss_ext_flt, 0);
  OVT_EXPECT_EQ(h_flt.audio_format, 3);
  OVT_EXPECT_EQ(h_flt.bits_per_sample, 32);

  const std::string ext_bad =
      BuildWavBytes(1, 2, 48000, 16, pcm_payload, 0, false, &bad_guid);
  OVT_EXPECT_TRUE(ExpectThrows([&]() {
    std::istringstream iss(ext_bad, std::ios::binary);
    (void)ParseWavHeader(iss, ext_bad.size());
  }));

  const std::string bad_size =
      BuildWavBytes(1, 2, 48000, 16, pcm_payload, 1024u, true);
  OVT_EXPECT_TRUE(ExpectThrows([&]() {
    std::istringstream iss(bad_size, std::ios::binary);
    (void)ParseWavHeader(iss, bad_size.size());
  }));

  const std::string streamed =
      BuildWavBytes(1, 2, 48000, 16, pcm_payload, 0xFFFFFFFFu, true);
  std::istringstream iss_streamed(streamed, std::ios::binary);
  const WavHeader h_streamed = ParseWavHeader(iss_streamed, 0);
  OVT_EXPECT_EQ(h_streamed.data_size, 0xFFFFFFFFu);

  // Guard non-finite samples and excessive channel counts in writers.
  AudioBuffer bad_ch;
  bad_ch.sample_rate = 44100;
  bad_ch.channels = 70000;
  OVT_EXPECT_TRUE(ExpectThrows([&]() { WriteWavPcm16("unused.wav", bad_ch); }));

  AudioBuffer overflow_align;
  overflow_align.sample_rate = 44100;
  overflow_align.channels = 40000;
  OVT_EXPECT_TRUE(
      ExpectThrows([&]() { WriteWavPcm16("unused.wav", overflow_align); }));

  AudioBuffer nonfinite;
  nonfinite.sample_rate = 16000;
  nonfinite.channels = 1;
  nonfinite.samples = {0.5f, std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity(), -0.5f};
  const auto tmp_nf16 =
      (std::filesystem::temp_directory_path() / "ovt_test_nf16.wav").string();
  const auto tmp_nf32 =
      (std::filesystem::temp_directory_path() / "ovt_test_nf32.wav").string();
  WriteWavPcm16(tmp_nf16, nonfinite);
  WriteWavFloat32(tmp_nf32, nonfinite);
  const AudioBuffer r16 = ReadWav(tmp_nf16);
  const AudioBuffer r32 = ReadWav(tmp_nf32);
  OVT_EXPECT_NEAR(r16.samples[1], 0.0, 1e-6);
  OVT_EXPECT_NEAR(r16.samples[2], 0.0, 1e-6);
  OVT_EXPECT_NEAR(r16.samples[3], 0.0, 1e-6);
  OVT_EXPECT_NEAR(r32.samples[1], 0.0, 1e-6);
  OVT_EXPECT_NEAR(r32.samples[2], 0.0, 1e-6);
  OVT_EXPECT_NEAR(r32.samples[3], 0.0, 1e-6);
  std::filesystem::remove(tmp_nf16);
  std::filesystem::remove(tmp_nf32);
}

OVT_TEST(audio_format_detection_magic_and_extension) {
  const std::uint8_t wav[] = {'R', 'I', 'F', 'F', 0,   0,
                              0,   0,   'W', 'A', 'V', 'E'};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(wav, sizeof(wav)) ==
                  AudioFormat::kWav);

  const std::uint8_t flac[] = {'f', 'L', 'a', 'C', 0, 0, 0, 0x22};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(flac, sizeof(flac)) ==
                  AudioFormat::kFlac);

  const std::uint8_t ogg[] = {'O', 'g', 'g', 'S', 0, 2, 0, 0};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(ogg, sizeof(ogg)) ==
                  AudioFormat::kOgg);

  std::array<std::uint8_t, 36> opus{};
  std::memcpy(opus.data(), "OggS", 4);
  opus[26] = 1;
  opus[27] = 8;
  std::memcpy(opus.data() + 28, "OpusHead", 8);
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(opus.data(), opus.size()) ==
                  AudioFormat::kOpus);

  const std::uint8_t mp3_id3[] = {'I', 'D', '3', 3, 0, 0};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(mp3_id3, sizeof(mp3_id3)) ==
                  AudioFormat::kMp3);

  const std::uint8_t mp3_sync[] = {0xFF, 0xFB, 0x90, 0x64};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(mp3_sync, sizeof(mp3_sync)) ==
                  AudioFormat::kMp3);

  const std::uint8_t m4a[] = {0,   0,   0,   0x20, 'f', 't',
                              'y', 'p', 'M', '4',  'A', ' '};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(m4a, sizeof(m4a)) ==
                  AudioFormat::kM4a);
  const std::uint8_t mp4_isom[] = {0,   0,   0,   0x20, 'f', 't',
                                   'y', 'p', 'i', 's',  'o', 'm'};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(mp4_isom, sizeof(mp4_isom)) ==
                  AudioFormat::kM4a);
  OVT_EXPECT_EQ(std::string(overtone::core::AudioFormatName(AudioFormat::kM4a)),
                std::string("M4A"));

  const std::uint8_t unknown[] = {1, 2, 3, 4};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(unknown, sizeof(unknown)) ==
                  AudioFormat::kUnknown);

  OVT_EXPECT_TRUE(DetectAudioFormat("missing_file.FLAC") == AudioFormat::kFlac);
  OVT_EXPECT_TRUE(DetectAudioFormat("missing_file.opus") == AudioFormat::kOpus);
  OVT_EXPECT_TRUE(DetectAudioFormat("missing_file.MP3") == AudioFormat::kMp3);
  OVT_EXPECT_TRUE(DetectAudioFormat("missing_file.m4a") == AudioFormat::kM4a);
  OVT_EXPECT_TRUE(DetectAudioFormat("missing_file.webm") == AudioFormat::kWebm);

  const std::uint8_t webm_ebml[] = {0x1A, 0x45, 0xDF, 0xA3,
                                    0x9F, 0x42, 0x86, 0x81};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(webm_ebml, sizeof(webm_ebml)) ==
                  AudioFormat::kWebm);
  const std::uint8_t bad_mp3_sync[] = {0xFF, 0xFB, 0xFC, 0x00};
  OVT_EXPECT_TRUE(DetectAudioFormatFromBytes(bad_mp3_sync,
                                             sizeof(bad_mp3_sync)) ==
                  AudioFormat::kUnknown);
  const auto spoof_wav =
      (std::filesystem::temp_directory_path() / "ovt_test_ebml_spoof.wav")
          .string();
  {
    std::ofstream out(spoof_wav, std::ios::binary);
    out.write(reinterpret_cast<const char*>(webm_ebml), sizeof(webm_ebml));
  }
  OVT_EXPECT_TRUE(DetectAudioFormat(spoof_wav) == AudioFormat::kWebm);
  std::filesystem::remove(spoof_wav);

  // NextPowerOfTwo overflow check and non-finite float32 WAV read rejection.
  OVT_EXPECT_TRUE(ExpectThrows([]() {
    (void)overtone::core::NextPowerOfTwo(
        std::numeric_limits<std::size_t>::max());
  }));
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  float dst_val = 0.0f;
  OVT_EXPECT_TRUE(ExpectThrows([&]() {
    overtone::core::DecodeWavSamples(
        reinterpret_cast<const std::uint8_t*>(&nan_val), 1, 3, 32, &dst_val);
  }));
}

OVT_TEST(audio_io_wav_and_ffmpeg_fallback) {
  const auto tmp_wav =
      (std::filesystem::temp_directory_path() / "ovt_test_audio_io.wav")
          .string();
  const AudioBuffer src =
      SynthNotes({{0.0, 0.25, 69, 0.5f, 2}}, 22050, 0.25);
  AudioBuffer stereo;
  stereo.sample_rate = src.sample_rate;
  stereo.channels = 2;
  stereo.samples.resize(src.num_frames() * 2);
  for (std::size_t i = 0; i < src.num_frames(); ++i) {
    stereo.at(i, 0) = src.samples[i];
    stereo.at(i, 1) = src.samples[i];
  }
  WriteAudio(tmp_wav, stereo, false);

  DecodeOptions opts;
  opts.target_channels = 1;
  opts.target_sample_rate = 11025;
  opts.allow_ffmpeg = false;
  const AudioBuffer loaded = ReadAudio(tmp_wav, opts);
  OVT_EXPECT_EQ(loaded.channels, 1);
  OVT_EXPECT_EQ(loaded.sample_rate, 11025);
  OVT_EXPECT_NEAR(loaded.Rms(), src.Rms(), 0.05);
  std::filesystem::remove(tmp_wav);

  // Verify descriptive failure when compressed audio is requested without
  // ffmpeg.
  std::string err_msg;
  try {
    DecodeOptions no_ff;
    no_ff.allow_ffmpeg = false;
    (void)ReadAudio("sample.mp3", no_ff);
  } catch (const std::exception& e) {
    err_msg = e.what();
  }
  OVT_EXPECT_TRUE(err_msg.find("MP3") != std::string::npos);
  OVT_EXPECT_TRUE(err_msg.find("WAV") != std::string::npos);

  err_msg.clear();
  try {
    DecodeOptions no_ff;
    no_ff.allow_ffmpeg = false;
    (void)ReadAudio("sample.m4a", no_ff);
  } catch (const std::exception& e) {
    err_msg = e.what();
  }
  OVT_EXPECT_TRUE(err_msg.find("M4A") != std::string::npos);
  OVT_EXPECT_TRUE(err_msg.find("WAV") != std::string::npos);

  if (IsFfmpegAvailable()) {
    FfmpegDecoder decoder;
    const auto tmp_src =
        (std::filesystem::temp_directory_path() / "ovt_test_ff_src.wav")
            .string();
    WriteWavPcm16(tmp_src, src);
    DecodeOptions ff_opts;
    ff_opts.target_sample_rate = 16000;
    ff_opts.target_channels = 1;
    const AudioBuffer ff_buf = decoder.Decode(tmp_src, ff_opts);
    OVT_EXPECT_EQ(ff_buf.sample_rate, 16000);
    OVT_EXPECT_EQ(ff_buf.channels, 1);
    OVT_EXPECT_TRUE(ff_buf.num_frames() > 0);

    // Verify ffmpeg-based metadata probe fallback when ffprobe is unavailable.
    DecodeOptions fallback_opts;
    fallback_opts.ffprobe_path = "ovt_nonexistent_ffprobe_9f8e7d";
    const AudioBuffer probed_buf = decoder.Decode(tmp_src, fallback_opts);
    OVT_EXPECT_EQ(probed_buf.sample_rate, src.sample_rate);
    OVT_EXPECT_EQ(probed_buf.channels, src.channels);
    OVT_EXPECT_TRUE(probed_buf.num_frames() > 0);
    std::filesystem::remove(tmp_src);
  } else {
    FfmpegDecoder decoder;
    std::string ff_err;
    try {
      (void)decoder.Decode("sample.flac");
    } catch (const std::exception& e) {
      ff_err = e.what();
    }
    OVT_EXPECT_TRUE(ff_err.find("ffmpeg") != std::string::npos);
    OVT_EXPECT_TRUE(ff_err.find("WAV") != std::string::npos);
  }
}

OVT_TEST(wav_stream_frame_source_file_and_piped) {
  const auto tmp_wav =
      (std::filesystem::temp_directory_path() / "ovt_test_stream.wav").string();
  AudioBuffer src;
  src.sample_rate = 16000;
  src.channels = 2;
  src.samples.resize(500 * 2);
  for (std::size_t i = 0; i < 500; ++i) {
    src.at(i, 0) = static_cast<float>(i) / 1000.0f;
    src.at(i, 1) = -static_cast<float>(i) / 1000.0f;
  }
  WriteWavFloat32(tmp_wav, src);

  {
    WavStreamFrameSource file_src(tmp_wav);
    OVT_EXPECT_EQ(file_src.sample_rate(), 16000);
    OVT_EXPECT_EQ(file_src.channels(), 2);
    OVT_EXPECT_TRUE(file_src.has_known_length());
    OVT_EXPECT_EQ(file_src.total_frames(), 500u);

    std::vector<float> got(src.samples.size(), 0.0f);
    std::size_t total = 0;
    while (!file_src.eof()) {
      const std::size_t n = file_src.ReadFrames(got.data() + total * 2, 137);
      if (n == 0) break;
      total += n;
    }
    OVT_EXPECT_EQ(total, 500u);
    for (std::size_t i = 0; i < src.samples.size(); ++i) {
      OVT_EXPECT_NEAR(got[i], src.samples[i], 1e-6);
    }
  }
  std::filesystem::remove(tmp_wav);

  // Unknown-length (0xFFFFFFFF) piped stream using 24-bit PCM samples.
  std::string payload;
  const std::array<std::int32_t, 4> pcm24 = {0, 4194304, -4194304, 2097152};
  for (std::int32_t v : pcm24) {
    payload.push_back(static_cast<char>(v & 0xFF));
    payload.push_back(static_cast<char>((v >> 8) & 0xFF));
    payload.push_back(static_cast<char>((v >> 16) & 0xFF));
  }
  const std::string piped =
      BuildWavBytes(1, 2, 24000, 24, payload, 0xFFFFFFFFu, true);
  std::istringstream iss(piped, std::ios::binary);
  WavStreamFrameSource pipe_src(iss, 0);
  OVT_EXPECT_TRUE(!pipe_src.has_known_length());
  OVT_EXPECT_EQ(pipe_src.sample_rate(), 24000);
  OVT_EXPECT_EQ(pipe_src.channels(), 2);

  std::array<float, 8> out{};
  const std::size_t n1 = pipe_src.ReadFrames(out.data(), 4);
  OVT_EXPECT_EQ(n1, 2u);
  OVT_EXPECT_TRUE(pipe_src.eof());
  OVT_EXPECT_NEAR(out[0], 0.0, 1e-6);
  OVT_EXPECT_NEAR(out[1], 0.5, 1e-6);
  OVT_EXPECT_NEAR(out[2], -0.5, 1e-6);
  OVT_EXPECT_NEAR(out[3], 0.25, 1e-6);
}

OVT_TEST(audio_ring_buffer_wrap_peek_discard_and_spsc_stress) {
  AudioRingBuffer ring(6, 2);  // Rounds up to power-of-two capacity 8.
  OVT_EXPECT_EQ(ring.capacity(), 8u);
  OVT_EXPECT_EQ(ring.channels(), 2);

  const std::vector<float> first = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  OVT_EXPECT_EQ(ring.Write(first.data(), 6), 6u);
  std::vector<float> tmp(16, 0.0f);
  OVT_EXPECT_EQ(ring.Peek(tmp.data(), 4), 4u);
  OVT_EXPECT_NEAR(tmp[0], 0.0, 1e-6);
  OVT_EXPECT_NEAR(tmp[7], 7.0, 1e-6);
  OVT_EXPECT_EQ(ring.available_read(), 6u);
  OVT_EXPECT_EQ(ring.Discard(4), 4u);
  OVT_EXPECT_EQ(ring.available_read(), 2u);

  // Trigger wraparound and overrun tracking.
  const std::vector<float> second(16, 42.0f);
  OVT_EXPECT_EQ(ring.Write(second.data(), 8), 6u);
  OVT_EXPECT_EQ(ring.dropped_frames(), 2u);
  OVT_EXPECT_EQ(ring.Read(tmp.data(), 8), 8u);
  OVT_EXPECT_NEAR(tmp[0], 8.0, 1e-6);
  OVT_EXPECT_NEAR(tmp[3], 11.0, 1e-6);
  OVT_EXPECT_NEAR(tmp[4], 42.0, 1e-6);

  ring.Reset();
  OVT_EXPECT_EQ(ring.available_read(), 0u);
  OVT_EXPECT_EQ(ring.dropped_frames(), 0u);

  // Two-thread SPSC stress test with RingBufferFrameSource.
  AudioRingBuffer spsc(128, 2);
  RingBufferFrameSource spsc_src(spsc, 48000);
  constexpr std::size_t kTotalFrames = 100000;
  std::atomic<bool> mismatch{false};

  std::thread producer([&]() {
    std::array<float, 62> chunk{};
    std::size_t sent = 0;
    while (sent < kTotalFrames) {
      const std::size_t batch = std::min<std::size_t>(31, kTotalFrames - sent);
      for (std::size_t i = 0; i < batch; ++i) {
        const float v = static_cast<float>(sent + i);
        chunk[i * 2] = v;
        chunk[i * 2 + 1] = -v;
      }
      std::size_t off = 0;
      while (off < batch) {
        const std::size_t wrote =
            spsc.Write(chunk.data() + off * 2, batch - off);
        off += wrote;
        if (wrote == 0) std::this_thread::yield();
      }
      sent += batch;
    }
    spsc_src.set_eof(true);
  });

  std::thread consumer([&]() {
    std::array<float, 74> out{};
    std::size_t received = 0;
    while (!spsc_src.eof()) {
      const std::size_t got = spsc_src.ReadFrames(out.data(), 37);
      if (got == 0) {
        std::this_thread::yield();
        continue;
      }
      for (std::size_t i = 0; i < got; ++i) {
        const float expected = static_cast<float>(received + i);
        if (out[i * 2] != expected || out[i * 2 + 1] != -expected) {
          mismatch.store(true, std::memory_order_relaxed);
        }
      }
      received += got;
    }
    if (received != kTotalFrames) {
      mismatch.store(true, std::memory_order_relaxed);
    }
  });

  producer.join();
  consumer.join();
  OVT_EXPECT_TRUE(!mismatch.load());
}

OVT_TEST(buffer_source_and_windowed_frame_reader) {
  AudioBuffer buf;
  buf.sample_rate = 16000;
  buf.channels = 2;
  buf.samples.resize(10 * 2);
  for (std::size_t i = 0; i < 10; ++i) {
    buf.at(i, 0) = static_cast<float>(i);
    buf.at(i, 1) = static_cast<float>(i) + 0.5f;
  }

  BufferFrameSource src(buf);
  WindowedFrameReader reader(src, 4, 2);
  std::vector<float> win(4 * 2, -1.0f);
  std::size_t valid = 0;

  OVT_EXPECT_TRUE(reader.ReadNext(win.data(), &valid));
  OVT_EXPECT_EQ(valid, 4u);
  OVT_EXPECT_NEAR(win[0], 0.0, 1e-6);
  OVT_EXPECT_NEAR(win[6], 3.0, 1e-6);

  OVT_EXPECT_TRUE(reader.ReadNext(win.data(), &valid));
  OVT_EXPECT_EQ(valid, 4u);
  OVT_EXPECT_NEAR(win[0], 2.0, 1e-6);
  OVT_EXPECT_NEAR(win[6], 5.0, 1e-6);

  OVT_EXPECT_TRUE(reader.ReadNext(win.data(), &valid));
  OVT_EXPECT_EQ(valid, 4u);
  OVT_EXPECT_NEAR(win[0], 4.0, 1e-6);
  OVT_EXPECT_NEAR(win[6], 7.0, 1e-6);

  OVT_EXPECT_TRUE(reader.ReadNext(win.data(), &valid));
  OVT_EXPECT_EQ(valid, 4u);
  OVT_EXPECT_NEAR(win[0], 6.0, 1e-6);
  OVT_EXPECT_NEAR(win[7], 9.5, 1e-6);

  OVT_EXPECT_TRUE(!reader.ReadNext(win.data(), &valid));

  // Verify trailing zero padding when frames are not aligned to hop size.
  AudioBuffer odd_buf;
  odd_buf.sample_rate = 16000;
  odd_buf.channels = 1;
  odd_buf.samples = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  BufferFrameSource odd_src(odd_buf);
  WindowedFrameReader odd_reader(odd_src, 4, 2);
  std::vector<float> mono_win(4, -1.0f);
  OVT_EXPECT_TRUE(odd_reader.ReadNext(mono_win.data(), &valid));
  OVT_EXPECT_EQ(valid, 4u);
  OVT_EXPECT_TRUE(odd_reader.ReadNext(mono_win.data(), &valid));
  OVT_EXPECT_EQ(valid, 3u);
  OVT_EXPECT_NEAR(mono_win[0], 3.0, 1e-6);
  OVT_EXPECT_NEAR(mono_win[1], 4.0, 1e-6);
  OVT_EXPECT_NEAR(mono_win[2], 5.0, 1e-6);
  OVT_EXPECT_NEAR(mono_win[3], 0.0, 1e-6);
  OVT_EXPECT_TRUE(!odd_reader.ReadNext(mono_win.data(), &valid));
}

OVT_TEST(anti_aliased_downsample_suppresses_alias) {
  constexpr int kSrcSr = 44100;
  constexpr int kDstSr = 11025;
  const AudioBuffer hi = SynthNotes({{0.0, 0.5, 118, 0.8f, 1}}, kSrcSr, 0.5);
  const AudioBuffer ds = ResampleAudio(hi, kDstSr);
  OVT_EXPECT_EQ(ds.sample_rate, kDstSr);
  OVT_EXPECT_TRUE(ds.Rms() < 0.05f);

  const AudioBuffer lo = SynthNotes({{0.0, 0.5, 69, 0.8f, 1}}, kSrcSr, 0.5);
  const AudioBuffer ds_lo = ResampleAudio(lo, kDstSr);
  OVT_EXPECT_NEAR(ds_lo.Rms(), lo.Rms(), 0.05);

  const AudioBuffer up = ResampleAudio(lo, 48000);
  OVT_EXPECT_EQ(up.sample_rate, 48000);
  OVT_EXPECT_NEAR(up.Rms(), lo.Rms(), 0.05);
}

OVT_TEST(spectral_flux_detects_onset) {
  constexpr int kSampleRate = 22050;
  const AudioBuffer buf =
      SynthNotes({{0.3, 0.8, 60, 0.8f, 3}}, kSampleRate, 1.0);
  const auto spec = Stft(buf, 1024, 256);
  const auto flux = ComputeSpectralFlux(spec);
  int peak_frame = 0;
  for (int i = 1; i < spec.num_frames; ++i) {
    if (flux[static_cast<std::size_t>(i)] >
        flux[static_cast<std::size_t>(peak_frame)]) {
      peak_frame = i;
    }
  }
  OVT_EXPECT_NEAR(spec.FrameToSec(peak_frame), 0.3, 0.06);
}

OVT_TEST(wav_byte_ranges_match_full_encoding_including_odd_boundaries) {
  AudioBuffer audio;
  audio.sample_rate = 44100;
  audio.channels = 2;
  audio.samples = {0.25f, -0.75f, 1.5f, -1.5f,
                   std::numeric_limits<float>::quiet_NaN(), 0.1f, 0.8f};
  const auto file = EncodeWavPcm16(audio);
  OVT_EXPECT_EQ(overtone::core::WavPcm16Size(audio), file.size());
  for (std::size_t start = 0; start <= file.size(); ++start) {
    for (std::size_t end = start; end <= file.size(); ++end) {
      const auto bytes = overtone::core::EncodeWavPcm16Range(
          audio, start, end - start);
      OVT_EXPECT_EQ(bytes.size(), end - start);
      OVT_EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(),
                                 file.data() + start));
    }
  }
  OVT_EXPECT_TRUE(ExpectThrows([&]() {
    overtone::core::EncodeWavPcm16Range(audio, file.size(), 1);
  }));
  OVT_EXPECT_TRUE(ExpectThrows([&]() {
    overtone::core::EncodeWavPcm16Range(
        audio, 1, std::numeric_limits<std::size_t>::max());
  }));
}

OVT_TEST(encode_wav_pcm16_empty_roundtrip_nonfinite_and_unaligned) {
  auto bytes_to_string = [](const std::vector<std::uint8_t>& bytes) {
    return std::string(reinterpret_cast<const char*>(bytes.data()),
                       bytes.size());
  };

  // Empty buffer yields a valid 44-byte RIFF/WAVE header with data_size = 0.
  AudioBuffer empty;
  empty.sample_rate = 16000;
  empty.channels = 2;
  const std::vector<std::uint8_t> empty_bytes = EncodeWavPcm16(empty);
  OVT_EXPECT_EQ(empty_bytes.size(), 44u);
  OVT_EXPECT_EQ(std::memcmp(empty_bytes.data(), "RIFF", 4), 0);
  OVT_EXPECT_EQ(std::memcmp(empty_bytes.data() + 8, "WAVE", 4), 0);
  OVT_EXPECT_EQ(std::memcmp(empty_bytes.data() + 12, "fmt ", 4), 0);
  OVT_EXPECT_EQ(std::memcmp(empty_bytes.data() + 36, "data", 4), 0);
  const std::uint32_t empty_data_size =
      static_cast<std::uint32_t>(empty_bytes[40]) |
      (static_cast<std::uint32_t>(empty_bytes[41]) << 8) |
      (static_cast<std::uint32_t>(empty_bytes[42]) << 16) |
      (static_cast<std::uint32_t>(empty_bytes[43]) << 24);
  OVT_EXPECT_EQ(empty_data_size, 0u);
  {
    const std::string s = bytes_to_string(empty_bytes);
    std::istringstream iss(s, std::ios::binary);
    WavStreamFrameSource src(iss, s.size());
    OVT_EXPECT_EQ(src.sample_rate(), 16000);
    OVT_EXPECT_EQ(src.channels(), 2);
    OVT_EXPECT_EQ(src.total_frames(), 0u);
    float dummy = 0.0f;
    OVT_EXPECT_EQ(src.ReadFrames(&dummy, 8), 0u);
  }

  // Invalid buffer parameters throw.
  AudioBuffer invalid;
  invalid.sample_rate = 44100;
  invalid.channels = 0;
  OVT_EXPECT_TRUE(ExpectThrows([&]() { (void)EncodeWavPcm16(invalid); }));

  // Stereo roundtrip via WavStreamFrameSource.
  AudioBuffer stereo;
  stereo.sample_rate = 24000;
  stereo.channels = 2;
  stereo.samples = {0.0f, 0.5f, -0.5f, 0.25f, -0.25f, 0.75f};
  const std::vector<std::uint8_t> stereo_bytes = EncodeWavPcm16(stereo);
  OVT_EXPECT_EQ(stereo_bytes.size(), 44u + stereo.samples.size() * 2u);
  {
    const std::string s = bytes_to_string(stereo_bytes);
    std::istringstream iss(s, std::ios::binary);
    WavStreamFrameSource src(iss, s.size());
    OVT_EXPECT_EQ(src.sample_rate(), 24000);
    OVT_EXPECT_EQ(src.channels(), 2);
    OVT_EXPECT_EQ(src.total_frames(), 3u);
    std::vector<float> got(stereo.samples.size(), 0.0f);
    OVT_EXPECT_EQ(src.ReadFrames(got.data(), 3), 3u);
    for (std::size_t i = 0; i < stereo.samples.size(); ++i) {
      OVT_EXPECT_NEAR(got[i], stereo.samples[i], 1e-3);
    }
  }

  // Mono roundtrip with non-finite values mapped to 0.0f.
  AudioBuffer mono_nf;
  mono_nf.sample_rate = 16000;
  mono_nf.channels = 1;
  mono_nf.samples = {0.5f, std::numeric_limits<float>::quiet_NaN(),
                     std::numeric_limits<float>::infinity(),
                     -std::numeric_limits<float>::infinity(), -0.5f};
  const std::vector<std::uint8_t> mono_bytes = EncodeWavPcm16(mono_nf);
  OVT_EXPECT_EQ(mono_bytes.size(), 44u + mono_nf.samples.size() * 2u);
  {
    const std::string s = bytes_to_string(mono_bytes);
    std::istringstream iss(s, std::ios::binary);
    WavStreamFrameSource src(iss, s.size());
    std::vector<float> got(mono_nf.samples.size(), -1.0f);
    OVT_EXPECT_EQ(src.ReadFrames(got.data(), mono_nf.samples.size()), 5u);
    OVT_EXPECT_NEAR(got[0], 0.5, 1e-3);
    OVT_EXPECT_NEAR(got[1], 0.0, 1e-6);
    OVT_EXPECT_NEAR(got[2], 0.0, 1e-6);
    OVT_EXPECT_NEAR(got[3], 0.0, 1e-6);
    OVT_EXPECT_NEAR(got[4], -0.5, 1e-3);
  }

  // Trailing unaligned sample is truncated to whole frames.
  AudioBuffer unaligned;
  unaligned.sample_rate = 16000;
  unaligned.channels = 2;
  unaligned.samples = {0.25f, -0.25f, 0.5f, -0.5f, 0.9f};
  const std::vector<std::uint8_t> unaligned_bytes = EncodeWavPcm16(unaligned);
  OVT_EXPECT_EQ(unaligned_bytes.size(), 44u + 4u * 2u);
  {
    const std::string s = bytes_to_string(unaligned_bytes);
    std::istringstream iss(s, std::ios::binary);
    WavStreamFrameSource src(iss, s.size());
    OVT_EXPECT_EQ(src.total_frames(), 2u);
    std::vector<float> got(4, 0.0f);
    OVT_EXPECT_EQ(src.ReadFrames(got.data(), 4), 2u);
    OVT_EXPECT_NEAR(got[0], 0.25, 1e-3);
    OVT_EXPECT_NEAR(got[1], -0.25, 1e-3);
    OVT_EXPECT_NEAR(got[2], 0.5, 1e-3);
    OVT_EXPECT_NEAR(got[3], -0.5, 1e-3);
  }
}

OVT_TEST(run_process_missing_shim_capture_and_timeout) {
  const std::string missing = "ovt_nonexistent_executable_9f8e7d";
  OVT_EXPECT_TRUE(!IsExecutableAvailable(missing));
  OVT_EXPECT_TRUE(!IsExecutableAvailable(""));
  const ProcessResult miss_res = RunProcess(missing, {"--help"});
  OVT_EXPECT_TRUE(!miss_res.spawned);
  OVT_EXPECT_TRUE(!miss_res.timed_out);
  OVT_EXPECT_EQ(miss_res.exit_code, -1);

  const ProcessResult empty_res = RunProcess("", {});
  OVT_EXPECT_TRUE(!empty_res.spawned);

#if defined(_WIN32)
  // Batch shims must be rejected to avoid implicit cmd.exe invocation.
  const auto tmp_bat =
      (std::filesystem::temp_directory_path() / "ovt_test_shim.bat").string();
  {
    std::ofstream out(tmp_bat);
    out << "@echo off\r\necho blocked\r\n";
  }
  OVT_EXPECT_TRUE(!IsExecutableAvailable(tmp_bat));
  const ProcessResult bat_res = RunProcess(tmp_bat, {});
  OVT_EXPECT_TRUE(!bat_res.spawned);
  std::filesystem::remove(tmp_bat);

  OVT_EXPECT_TRUE(IsExecutableAvailable("cmd.exe"));
  const ProcessResult echo_res =
      RunProcess("cmd.exe", {"/c", "echo", "ovt_ok"});
  OVT_EXPECT_TRUE(echo_res.spawned);
  OVT_EXPECT_TRUE(!echo_res.timed_out);
  OVT_EXPECT_EQ(echo_res.exit_code, 0);
  const std::string echo_out(
      reinterpret_cast<const char*>(echo_res.stdout_bytes.data()),
      echo_res.stdout_bytes.size());
  OVT_EXPECT_TRUE(echo_out.find("ovt_ok") != std::string::npos);

  ProcessOptions err_opts;
  err_opts.max_stderr_bytes = 8u;
  const ProcessResult err_res =
      RunProcess("cmd.exe", {"/c", "echo 0123456789abcdef 1>&2"}, err_opts);
  OVT_EXPECT_TRUE(err_res.spawned);
  OVT_EXPECT_TRUE(err_res.stderr_text.size() <= 8u);

  ProcessOptions out_cap_opts;
  out_cap_opts.max_stdout_bytes = 4u;
  const ProcessResult cap_res =
      RunProcess("cmd.exe", {"/c", "echo", "0123456789abcdef"}, out_cap_opts);
  OVT_EXPECT_TRUE(cap_res.spawned);
  OVT_EXPECT_TRUE(cap_res.stdout_limit_exceeded);

  if (IsExecutableAvailable("powershell.exe")) {
    ProcessOptions to_opts;
    to_opts.timeout_ms = 200;
    to_opts.capture_stdout = true;
    to_opts.capture_stderr = true;
    const ProcessResult to_res = RunProcess(
        "powershell.exe",
        {"-NoProfile", "-NonInteractive", "-Command", "Start-Sleep -Seconds 5"},
        to_opts);
    OVT_EXPECT_TRUE(to_res.spawned);
    OVT_EXPECT_TRUE(to_res.timed_out);
    OVT_EXPECT_EQ(to_res.exit_code, -1);
    ProcessOptions bulk_opts;
    bulk_opts.timeout_ms = 15000;
    bulk_opts.capture_stdout = true;
    bulk_opts.capture_stderr = true;
    const ProcessResult bulk_res =
        RunProcess("powershell.exe",
                   {"-NoProfile", "-NonInteractive", "-Command",
                    "$b = New-Object byte[] 8388608; "
                    "[Console]::OpenStandardOutput().Write($b,0,$b.Length); "
                    "[Console]::Error.Write('done')"},
                   bulk_opts);
    OVT_EXPECT_TRUE(bulk_res.spawned);
    OVT_EXPECT_TRUE(!bulk_res.timed_out);
    OVT_EXPECT_EQ(bulk_res.exit_code, 0);
    OVT_EXPECT_EQ(bulk_res.stdout_bytes.size(),
                  static_cast<std::size_t>(8388608));
    OVT_EXPECT_TRUE(bulk_res.stderr_text.find("done") != std::string::npos);
  }
#else
  if (IsExecutableAvailable("sh")) {
    const ProcessResult echo_res = RunProcess("sh", {"-c", "echo ovt_ok"});
    OVT_EXPECT_TRUE(echo_res.spawned);
    OVT_EXPECT_TRUE(!echo_res.timed_out);
    OVT_EXPECT_EQ(echo_res.exit_code, 0);
    const std::string echo_out(
        reinterpret_cast<const char*>(echo_res.stdout_bytes.data()),
        echo_res.stdout_bytes.size());
    OVT_EXPECT_TRUE(echo_out.find("ovt_ok") != std::string::npos);

    ProcessOptions to_opts;
    to_opts.timeout_ms = 150;
    const ProcessResult to_res = RunProcess("sh", {"-c", "sleep 5"}, to_opts);
    OVT_EXPECT_TRUE(to_res.spawned);
    OVT_EXPECT_TRUE(to_res.timed_out);
  }
#endif
}

OVT_TEST(resampler_cache_mono_stereo_and_multichannel) {
  const AudioBuffer mono =
      SynthNotes({{0.0, 0.25, 64, 0.6f, 2}}, 44100, 0.25);
  const AudioBuffer ds_mono_1 = ResampleAudio(mono, 16000);
  const AudioBuffer ds_mono_2 = ResampleAudio(mono, 16000);
  OVT_EXPECT_EQ(ds_mono_1.sample_rate, 16000);
  OVT_EXPECT_EQ(ds_mono_1.channels, 1);
  OVT_EXPECT_EQ(ds_mono_1.samples.size(), ds_mono_2.samples.size());
  OVT_EXPECT_TRUE(std::equal(ds_mono_1.samples.begin(), ds_mono_1.samples.end(),
                             ds_mono_2.samples.begin()));

  const AudioBuffer up_mono_1 = ResampleAudio(ds_mono_1, 48000);
  const AudioBuffer up_mono_2 = ResampleAudio(ds_mono_1, 48000);
  OVT_EXPECT_EQ(up_mono_1.samples.size(), up_mono_2.samples.size());
  OVT_EXPECT_TRUE(std::equal(up_mono_1.samples.begin(), up_mono_1.samples.end(),
                             up_mono_2.samples.begin()));

  AudioBuffer stereo;
  stereo.sample_rate = 44100;
  stereo.channels = 2;
  stereo.samples.resize(mono.num_frames() * 2);
  for (std::size_t i = 0; i < mono.num_frames(); ++i) {
    stereo.at(i, 0) = mono.samples[i];
    stereo.at(i, 1) = -0.5f * mono.samples[i];
  }
  const AudioBuffer ds_st_1 = ResampleAudio(stereo, 16000);
  const AudioBuffer ds_st_2 = ResampleAudio(stereo, 16000);
  OVT_EXPECT_EQ(ds_st_1.channels, 2);
  OVT_EXPECT_EQ(ds_st_1.num_frames(), ds_mono_1.num_frames());
  OVT_EXPECT_TRUE(std::equal(ds_st_1.samples.begin(), ds_st_1.samples.end(),
                             ds_st_2.samples.begin()));
  for (std::size_t i = 0; i < ds_st_1.num_frames(); ++i) {
    OVT_EXPECT_NEAR(ds_st_1.at(i, 0), ds_mono_1.samples[i], 1e-6);
    OVT_EXPECT_NEAR(ds_st_1.at(i, 1), -0.5f * ds_mono_1.samples[i], 1e-6);
  }

  // Three-channel input exercises the general multichannel polyphase path.
  AudioBuffer tri;
  tri.sample_rate = 44100;
  tri.channels = 3;
  tri.samples.resize(mono.num_frames() * 3);
  for (std::size_t i = 0; i < mono.num_frames(); ++i) {
    tri.at(i, 0) = mono.samples[i];
    tri.at(i, 1) = -mono.samples[i];
    tri.at(i, 2) = 0.25f * mono.samples[i];
  }
  const AudioBuffer ds_tri = ResampleAudio(tri, 22050);
  OVT_EXPECT_EQ(ds_tri.channels, 3);
  OVT_EXPECT_TRUE(ds_tri.num_frames() > 0);
  for (std::size_t i = 0; i < ds_tri.num_frames(); ++i) {
    OVT_EXPECT_NEAR(ds_tri.at(i, 1), -ds_tri.at(i, 0), 1e-6);
    OVT_EXPECT_NEAR(ds_tri.at(i, 2), 0.25f * ds_tri.at(i, 0), 1e-6);
  }
}

OVT_TEST(wav_pcm16_streaming_multichunk_matches_encoded_bytes) {
  const auto tmp_wav =
      (std::filesystem::temp_directory_path() / "ovt_test_pcm16_stream.wav")
          .string();
  AudioBuffer audio;
  audio.sample_rate = 48000;
  audio.channels = 2;
  // Exceeds two 256 KB streaming chunks plus a partial tail chunk.
  constexpr std::size_t kFrames = 150000;
  audio.samples.resize(kFrames * 2);
  for (std::size_t i = 0; i < kFrames; ++i) {
    const float t = static_cast<float>(i) / 48000.0f;
    audio.at(i, 0) =
        0.6f * std::sin(2.0f * std::numbers::pi_v<float> * 220.0f * t);
    audio.at(i, 1) =
        0.4f * std::cos(2.0f * std::numbers::pi_v<float> * 330.0f * t);
  }
  audio.samples[10] = std::numeric_limits<float>::quiet_NaN();
  audio.samples[140000] = 2.0f;
  audio.samples[299999] = -2.0f;

  const std::vector<std::uint8_t> expected = EncodeWavPcm16(audio);
  WriteWavPcm16(tmp_wav, audio);

  {
    std::ifstream in(tmp_wav, std::ios::binary | std::ios::ate);
    OVT_EXPECT_TRUE(static_cast<bool>(in));
    const std::streamsize file_size = in.tellg();
    OVT_EXPECT_EQ(static_cast<std::size_t>(file_size), expected.size());
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> actual(expected.size());
    in.read(reinterpret_cast<char*>(actual.data()), file_size);
    OVT_EXPECT_TRUE(static_cast<bool>(in));
    OVT_EXPECT_TRUE(std::equal(actual.begin(), actual.end(), expected.begin()));
  }

  const AudioBuffer read_back = ReadWav(tmp_wav);
  OVT_EXPECT_EQ(read_back.num_frames(), kFrames);
  OVT_EXPECT_NEAR(read_back.samples[10], 0.0, 1e-6);
  OVT_EXPECT_NEAR(read_back.samples[140000], 1.0, 1e-3);
  OVT_EXPECT_NEAR(read_back.samples[299999], -1.0, 1e-3);

  AudioBuffer empty;
  empty.sample_rate = 16000;
  empty.channels = 1;
  WriteWavPcm16(tmp_wav, empty);
  {
    std::ifstream in_empty(tmp_wav, std::ios::binary | std::ios::ate);
    OVT_EXPECT_EQ(static_cast<std::size_t>(in_empty.tellg()), 44u);
  }
  std::filesystem::remove(tmp_wav);
}

OVT_TEST(fft_plan_execute_real_parity_with_complex_fft) {
  const std::array<std::size_t, 7> sizes = {1, 2, 4, 16, 512, 2048, 8192};
  for (std::size_t n : sizes) {
    FftPlan plan(n);
    std::vector<float> signal(n);
    std::vector<std::complex<float>> complex_buf(n);
    for (std::size_t i = 0; i < n; ++i) {
      const float x = static_cast<float>(i);
      const float v =
          std::sin(0.23f * x) + 0.35f * std::cos(1.07f * x + 0.4f);
      signal[i] = v;
      complex_buf[i] = {v, 0.0f};
    }

    FftInPlace(complex_buf, false);
    std::vector<std::complex<float>> bins(n / 2 + 1);
    plan.ExecuteReal(signal.data(), bins.data());
    const double fwd_tol = n >= 8192 ? 2e-2 : (n >= 2048 ? 5e-3 : 1e-3);
    for (std::size_t k = 0; k <= n / 2; ++k) {
      OVT_EXPECT_NEAR(bins[k].real(), complex_buf[k].real(), fwd_tol);
      OVT_EXPECT_NEAR(bins[k].imag(), complex_buf[k].imag(), fwd_tol);
    }

    std::vector<float> recon(n, 0.0f);
    plan.ExecuteInverseReal(bins.data(), recon.data());
    for (std::size_t i = 0; i < n; ++i) {
      OVT_EXPECT_NEAR(recon[i], signal[i], 1e-4);
    }
  }
}

OVT_MAIN()
