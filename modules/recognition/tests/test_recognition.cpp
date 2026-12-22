#include "overtone/core/synth.h"
#include "overtone/recognition/database.h"
#include "overtone/recognition/fingerprint.h"
#include "overtone/test/check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using overtone::core::AddDrumHit;
using overtone::core::AddWhiteNoiseSnr;
using overtone::core::AudioBuffer;
using overtone::core::Spectrogram;
using overtone::core::SynthNotes;
using overtone::core::SynthNoteSpec;
using overtone::recognition::ExtractPeaks;
using overtone::recognition::FingerprintConfig;
using overtone::recognition::FingerprintDatabase;
using overtone::recognition::GenerateFingerprints;
using overtone::recognition::HashEntry;
using overtone::recognition::MatchResult;
using overtone::recognition::PackHash;
using overtone::recognition::UnpackHash;

namespace {

AudioBuffer MakeCatalogTrack(std::uint32_t seed, int sample_rate = 44100,
                             double duration_sec = 10.0) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> pitch_dist(48, 84);
  std::uniform_int_distribution<int> step_ms_dist(180, 380);
  std::uniform_int_distribution<int> dur_ms_dist(180, 460);
  std::uniform_int_distribution<int> harm_dist(3, 6);
  std::uniform_real_distribution<float> amp_dist(0.28f, 0.55f);

  std::vector<SynthNoteSpec> notes;
  double t = 0.05;
  while (t < duration_sec - 0.15) {
    const double dur = static_cast<double>(dur_ms_dist(rng)) / 1000.0;
    const int lead = pitch_dist(rng);
    notes.push_back(SynthNoteSpec{t, t + dur, lead, amp_dist(rng),
                                  harm_dist(rng)});
    if ((rng() % 3u) != 0u) {
      const int chord = std::max(36, lead - 5 - static_cast<int>(rng() % 12u));
      notes.push_back(SynthNoteSpec{t + 0.03, t + dur * 0.9, chord,
                                    amp_dist(rng) * 0.7f, harm_dist(rng)});
    }
    t += static_cast<double>(step_ms_dist(rng)) / 1000.0;
  }

  AudioBuffer buf = SynthNotes(notes, sample_rate, duration_sec);
  double drum_t = 0.12 + static_cast<double>(rng() % 120u) / 1000.0;
  const double drum_step = 0.30 + static_cast<double>(rng() % 200u) / 1000.0;
  int beat = 0;
  while (drum_t < duration_sec - 0.15) {
    const std::string kind =
        (beat % 4 == 0) ? "kick" : ((beat % 2 == 1) ? "hihat" : "snare");
    AddDrumHit(buf, drum_t, kind, 0.45f);
    drum_t += drum_step;
    ++beat;
  }
  buf.Normalize(0.95f);
  return buf;
}

AudioBuffer MakeWhiteNoise(double duration_sec, int sample_rate,
                           std::uint32_t seed) {
  AudioBuffer out;
  out.sample_rate = sample_rate;
  out.channels = 1;
  out.samples.resize(static_cast<std::size_t>(duration_sec * sample_rate));
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  for (float& s : out.samples) {
    s = dist(rng);
  }
  return out;
}

AudioBuffer ScaleAudio(const AudioBuffer& src, float gain) {
  AudioBuffer out = src;
  for (float& s : out.samples) {
    s *= gain;
  }
  return out;
}

struct CatalogFixture {
  std::vector<AudioBuffer> tracks;
  FingerprintDatabase db;
};

const CatalogFixture& GetCatalog() {
  static const CatalogFixture fixture = []() {
    CatalogFixture f;
    for (std::uint32_t i = 0; i < 5; ++i) {
      AudioBuffer track = MakeCatalogTrack(1000u + i * 137u);
      const std::uint32_t tid = f.db.AddTrack("track_" + std::to_string(i), track);
      OVT_EXPECT_EQ(tid, i);
      f.tracks.push_back(std::move(track));
    }
    return f;
  }();
  return fixture;
}

}  // namespace

OVT_TEST(hash_pack_unpack_and_determinism) {
  const int cases[][3] = {
      {0, 0, 0},
      {1, 512, 64},
      {42, 317, 128},
      {1023, 1023, 4095},
  };
  for (const auto& c : cases) {
    const std::uint32_t h = PackHash(c[0], c[1], c[2]);
    int f1 = -1;
    int f2 = -1;
    int dt = -1;
    UnpackHash(h, &f1, &f2, &dt);
    OVT_EXPECT_EQ(f1, c[0]);
    OVT_EXPECT_EQ(f2, c[1]);
    OVT_EXPECT_EQ(dt, c[2]);
  }

  const AudioBuffer track = MakeCatalogTrack(777u, 44100, 4.0);
  const auto h1 = GenerateFingerprints(track);
  const auto h2 = GenerateFingerprints(track);
  OVT_EXPECT_TRUE(!h1.empty());
  OVT_EXPECT_EQ(h1.size(), h2.size());
  for (std::size_t i = 0; i < h1.size(); ++i) {
    OVT_EXPECT_EQ(h1[i].hash, h2[i].hash);
    OVT_EXPECT_EQ(h1[i].anchor_time_frame, h2[i].anchor_time_frame);
  }
}

OVT_TEST(extract_peaks_radius_and_frame_cap) {
  Spectrogram spec;
  spec.sample_rate = 11025;
  spec.fft_size = 1024;
  spec.hop_size = 256;
  spec.num_frames = 12;
  spec.num_bins = 64;
  spec.data.assign(static_cast<std::size_t>(spec.num_frames * spec.num_bins),
                   {0.0f, 0.0f});

  // DC peak must be ignored.
  spec.at(5, 0) = {100.0f, 0.0f};
  // Four distinct maxima in frame 5; frame 5 cap is 2.
  spec.at(5, 8) = {10.0f, 0.0f};
  spec.at(5, 9) = {4.0f, 0.0f};
  spec.at(5, 20) = {8.0f, 0.0f};
  spec.at(5, 32) = {6.0f, 0.0f};
  spec.at(5, 44) = {9.0f, 0.0f};
  // Suppressed by (5, 8) within time radius 3.
  spec.at(7, 8) = {9.5f, 0.0f};
  // Below -20 dB floor relative to peak 10.0.
  spec.at(5, 56) = {0.5f, 0.0f};

  FingerprintConfig cfg;
  cfg.peak_time_radius = 3;
  cfg.peak_freq_radius = 3;
  cfg.min_magnitude_db = -20.0f;
  cfg.max_peaks_per_frame = 2;

  const auto peaks = ExtractPeaks(spec, cfg);
  OVT_EXPECT_EQ(peaks.size(), static_cast<std::size_t>(2));
  OVT_EXPECT_EQ(peaks[0].time_frame, 5);
  OVT_EXPECT_EQ(peaks[0].freq_bin, 8);
  OVT_EXPECT_EQ(peaks[1].time_frame, 5);
  OVT_EXPECT_EQ(peaks[1].freq_bin, 44);
}

OVT_TEST(exact_snippet_match_and_offset) {
  const CatalogFixture& catalog = GetCatalog();
  constexpr double kStartSec = 4.30;
  constexpr double kEndSec = 7.80;
  const AudioBuffer snippet = catalog.tracks[2].Slice(kStartSec, kEndSec);

  const std::vector<MatchResult> results = catalog.db.Match(snippet, 5);
  OVT_EXPECT_TRUE(!results.empty());
  OVT_EXPECT_EQ(results[0].track_id, 2u);
  OVT_EXPECT_EQ(results[0].title, std::string("track_2"));
  OVT_EXPECT_NEAR(results[0].offset_sec, kStartSec, 0.15);
  OVT_EXPECT_TRUE(results[0].confidence > 0.5);
  if (results.size() > 1) {
    OVT_EXPECT_TRUE(results[0].aligned_hits > results[1].aligned_hits * 3);
    OVT_EXPECT_TRUE(results[0].confidence > results[1].confidence * 3.0);
  }
}

OVT_TEST(noisy_and_scaled_query_match) {
  const CatalogFixture& catalog = GetCatalog();
  constexpr double kStartSec = 3.20;
  constexpr double kEndSec = 7.20;
  const AudioBuffer clean_snippet = catalog.tracks[3].Slice(kStartSec, kEndSec);

  const double snr_levels[] = {10.0, 5.0};
  for (std::size_t i = 0; i < 2; ++i) {
    const AudioBuffer noisy = ScaleAudio(
        AddWhiteNoiseSnr(clean_snippet, snr_levels[i],
                         900u + static_cast<std::uint32_t>(i)),
        0.25f);
    const std::vector<MatchResult> results = catalog.db.Match(noisy, 5);
    OVT_EXPECT_TRUE(!results.empty());
    OVT_EXPECT_EQ(results[0].track_id, 3u);
    OVT_EXPECT_NEAR(results[0].offset_sec, kStartSec, 0.15);
    if (results.size() > 1) {
      OVT_EXPECT_TRUE(results[0].aligned_hits > results[1].aligned_hits * 2);
      OVT_EXPECT_TRUE(results[0].confidence > results[1].confidence * 2.0);
    }
  }
}

OVT_TEST(non_matching_audio_scores_lower) {
  const CatalogFixture& catalog = GetCatalog();
  const AudioBuffer true_snippet = catalog.tracks[1].Slice(2.50, 6.00);
  const auto true_results = catalog.db.Match(true_snippet, 1);
  OVT_EXPECT_TRUE(!true_results.empty());
  const MatchResult& true_match = true_results[0];

  const AudioBuffer unseen_track = MakeCatalogTrack(99999u, 44100, 4.0);
  const auto unseen_results = catalog.db.Match(unseen_track, 3);
  if (!unseen_results.empty()) {
    OVT_EXPECT_TRUE(unseen_results[0].confidence * 4.0 < true_match.confidence);
    OVT_EXPECT_TRUE(unseen_results[0].aligned_hits * 4 < true_match.aligned_hits);
  }

  const AudioBuffer white_noise = MakeWhiteNoise(4.0, 44100, 4242u);
  const auto noise_results = catalog.db.Match(white_noise, 3);
  if (!noise_results.empty()) {
    OVT_EXPECT_TRUE(noise_results[0].confidence * 4.0 < true_match.confidence);
    OVT_EXPECT_TRUE(noise_results[0].aligned_hits * 4 < true_match.aligned_hits);
  }
}

OVT_TEST(binary_save_load_roundtrip_and_validation) {
  const CatalogFixture& catalog = GetCatalog();
  const FingerprintDatabase& db = catalog.db;
  const auto tmp_path =
      (std::filesystem::temp_directory_path() / "ovt_test_fpdb.bin").string();
  db.Save(tmp_path);

  FingerprintDatabase loaded;
  loaded.Load(tmp_path);
  OVT_EXPECT_EQ(loaded.num_tracks(), db.num_tracks());
  OVT_EXPECT_EQ(loaded.num_hashes(), db.num_hashes());
  OVT_EXPECT_EQ(loaded.config().target_sample_rate,
                db.config().target_sample_rate);
  OVT_EXPECT_EQ(loaded.config().fft_size, db.config().fft_size);
  OVT_EXPECT_EQ(loaded.config().hop_size, db.config().hop_size);
  OVT_EXPECT_NEAR(loaded.config().min_magnitude_db,
                  db.config().min_magnitude_db, 1e-6);

  const AudioBuffer snippet = catalog.tracks[4].Slice(2.00, 5.50);
  const auto expected = db.Match(snippet, 5);
  const auto actual = loaded.Match(snippet, 5);
  OVT_EXPECT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    OVT_EXPECT_EQ(actual[i].track_id, expected[i].track_id);
    OVT_EXPECT_EQ(actual[i].title, expected[i].title);
    OVT_EXPECT_EQ(actual[i].aligned_hits, expected[i].aligned_hits);
    OVT_EXPECT_EQ(actual[i].total_hash_hits, expected[i].total_hash_hits);
    OVT_EXPECT_NEAR(actual[i].offset_sec, expected[i].offset_sec, 1e-9);
    OVT_EXPECT_NEAR(actual[i].confidence, expected[i].confidence, 1e-9);
  }

  // Truncated file must fail without overwriting the loaded database.
  const auto file_size = std::filesystem::file_size(tmp_path);
  const auto trunc_path =
      (std::filesystem::temp_directory_path() / "ovt_test_fpdb_trunc.bin")
          .string();
  std::filesystem::copy_file(tmp_path, trunc_path,
                             std::filesystem::copy_options::overwrite_existing);
  std::filesystem::resize_file(trunc_path, file_size - 20u);
  bool trunc_threw = false;
  try {
    loaded.Load(trunc_path);
  } catch (const std::runtime_error&) {
    trunc_threw = true;
  }
  OVT_EXPECT_TRUE(trunc_threw);
  OVT_EXPECT_EQ(loaded.num_tracks(), db.num_tracks());
  OVT_EXPECT_EQ(loaded.num_hashes(), db.num_hashes());

  // Corrupt magic header must fail without overwriting the loaded database.
  {
    std::fstream patch(tmp_path, std::ios::in | std::ios::out | std::ios::binary);
    const char bad = 'X';
    patch.seekp(0);
    patch.write(&bad, 1);
  }
  bool threw = false;
  try {
    loaded.Load(tmp_path);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  OVT_EXPECT_TRUE(threw);
  OVT_EXPECT_EQ(loaded.num_tracks(), db.num_tracks());
  OVT_EXPECT_EQ(loaded.num_hashes(), db.num_hashes());

  std::filesystem::remove(trunc_path);
  std::filesystem::remove(tmp_path);
}

OVT_TEST(empty_inputs_handled_gracefully) {
  FingerprintDatabase db;
  AudioBuffer empty;
  OVT_EXPECT_TRUE(GenerateFingerprints(empty).empty());
  OVT_EXPECT_TRUE(db.Match(empty).empty());

  db.AddTrack("track_0", MakeCatalogTrack(123u, 44100, 2.0));
  OVT_EXPECT_TRUE(db.Match(empty).empty());
  OVT_EXPECT_TRUE(db.Match(MakeCatalogTrack(123u, 44100, 2.0), 0).empty());
}

OVT_MAIN()
