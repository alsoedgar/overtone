#include "overtone/recognition/database.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace overtone::recognition {
namespace {

constexpr std::array<char, 8> kDbMagic = {'O', 'V', 'T', 'F',
                                          'P', 'D', 'B', '1'};
constexpr std::uint32_t kDbVersion = 1u;
constexpr std::uint32_t kFnvOffsetBasis = 2166136261u;
constexpr std::uint32_t kFnvPrime = 16777619u;

struct FnvWriter {
  std::ostream& out;
  std::uint32_t checksum = kFnvOffsetBasis;

  void WriteBytes(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
      checksum ^= static_cast<std::uint32_t>(bytes[i]);
      checksum *= kFnvPrime;
    }
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!out) {
      throw std::runtime_error("failed while writing fingerprint database");
    }
  }

  void WriteU32(std::uint32_t v) {
    const std::array<unsigned char, 4> buf = {
        static_cast<unsigned char>(v & 0xFFu),
        static_cast<unsigned char>((v >> 8u) & 0xFFu),
        static_cast<unsigned char>((v >> 16u) & 0xFFu),
        static_cast<unsigned char>((v >> 24u) & 0xFFu),
    };
    WriteBytes(buf.data(), buf.size());
  }

  void WriteI32(int v) { WriteU32(static_cast<std::uint32_t>(v)); }

  void WriteF32(float v) { WriteU32(std::bit_cast<std::uint32_t>(v)); }

  void WriteU64(std::uint64_t v) {
    WriteU32(static_cast<std::uint32_t>(v & 0xFFFFFFFFu));
    WriteU32(static_cast<std::uint32_t>((v >> 32u) & 0xFFFFFFFFu));
  }
};

struct FnvReader {
  std::istream& in;
  std::uint64_t remaining = 0;
  std::uint32_t checksum = kFnvOffsetBasis;

  void ReadBytes(void* data, std::size_t size, bool update_checksum = true) {
    if (size > remaining) {
      throw std::runtime_error("fingerprint database is truncated or corrupt");
    }
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
    if (!in) {
      throw std::runtime_error("failed while reading fingerprint database");
    }
    remaining -= static_cast<std::uint64_t>(size);
    if (update_checksum) {
      const auto* bytes = static_cast<const unsigned char*>(data);
      for (std::size_t i = 0; i < size; ++i) {
        checksum ^= static_cast<std::uint32_t>(bytes[i]);
        checksum *= kFnvPrime;
      }
    }
  }

  std::uint32_t ReadU32(bool update_checksum = true) {
    std::array<unsigned char, 4> buf{};
    ReadBytes(buf.data(), buf.size(), update_checksum);
    return static_cast<std::uint32_t>(buf[0]) |
           (static_cast<std::uint32_t>(buf[1]) << 8u) |
           (static_cast<std::uint32_t>(buf[2]) << 16u) |
           (static_cast<std::uint32_t>(buf[3]) << 24u);
  }

  int ReadI32() { return static_cast<int>(ReadU32()); }

  float ReadF32() { return std::bit_cast<float>(ReadU32()); }

  std::uint64_t ReadU64() {
    const std::uint64_t lo = ReadU32();
    const std::uint64_t hi = ReadU32();
    return lo | (hi << 32u);
  }
};

}  // namespace

FingerprintDatabase::FingerprintDatabase(FingerprintConfig config)
    : config_(config) {
  ValidateFingerprintConfig(config_);
}

std::uint32_t FingerprintDatabase::AddTrack(
    const std::string& title, const overtone::core::AudioBuffer& audio) {
  return AddTrackHashes(title, GenerateFingerprints(audio, config_));
}

std::uint32_t FingerprintDatabase::AddTrackHashes(
    const std::string& title, const std::vector<HashEntry>& hashes) {
  if (tracks_.size() >= std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("fingerprint database track limit exceeded");
  }
  const std::uint32_t track_id = static_cast<std::uint32_t>(tracks_.size());
  tracks_.push_back(title);
  for (const HashEntry& entry : hashes) {
    index_[entry.hash].push_back(Posting{track_id, entry.anchor_time_frame});
  }
  num_hashes_ += hashes.size();
  return track_id;
}

std::vector<MatchResult> FingerprintDatabase::Match(
    const overtone::core::AudioBuffer& query, std::size_t max_results) const {
  if (max_results == 0 || tracks_.empty() || query.empty()) {
    return {};
  }
  return MatchHashes(GenerateFingerprints(query, config_), max_results);
}

std::vector<MatchResult> FingerprintDatabase::MatchHashes(
    const std::vector<HashEntry>& query_hashes, std::size_t max_results) const {
  if (max_results == 0 || tracks_.empty() || query_hashes.empty()) {
    return {};
  }

  std::vector<std::unordered_map<std::int64_t, int>> histograms(tracks_.size());
  std::vector<int> total_hits(tracks_.size(), 0);

  for (const HashEntry& qh : query_hashes) {
    const auto it = index_.find(qh.hash);
    if (it == index_.end()) continue;
    const std::int64_t q_time = static_cast<std::int64_t>(qh.anchor_time_frame);
    for (const Posting& posting : it->second) {
      const std::int64_t delta =
          static_cast<std::int64_t>(posting.anchor_time_frame) - q_time;
      ++histograms[posting.track_id][delta];
      ++total_hits[posting.track_id];
    }
  }

  const double sec_per_frame = static_cast<double>(config_.hop_size) /
                               static_cast<double>(config_.target_sample_rate);
  const double query_count = static_cast<double>(query_hashes.size());

  std::vector<MatchResult> results;
  for (std::size_t tid = 0; tid < tracks_.size(); ++tid) {
    if (total_hits[tid] == 0) continue;

    int best_count = 0;
    std::int64_t best_delta = 0;
    for (const auto& [delta, count] : histograms[tid]) {
      if (count > best_count || (count == best_count && delta < best_delta)) {
        best_count = count;
        best_delta = delta;
      }
    }

    const std::size_t num_bins = histograms[tid].size();
    const double bg_baseline =
        num_bins > 1 ? static_cast<double>(total_hits[tid] - best_count) /
                           static_cast<double>(num_bins - 1)
                     : 0.0;
    const double excess_hits =
        std::max(0.0, static_cast<double>(best_count) - bg_baseline);
    const double hit_ratio = static_cast<double>(best_count) / query_count;
    // Combine hit fraction with excess support above the per-offset baseline
    // so neither a lone collision nor repeated choruses skew the score.
    const double peak_strength = excess_hits / (excess_hits + 10.0);
    const double confidence = std::clamp(
        std::sqrt(std::min(1.0, hit_ratio * 2.5) * peak_strength), 0.0, 1.0);

    results.push_back(MatchResult{
        static_cast<std::uint32_t>(tid),
        tracks_[tid],
        best_count,
        total_hits[tid],
        static_cast<double>(best_delta) * sec_per_frame,
        confidence,
    });
  }

  std::sort(results.begin(), results.end(),
            [](const MatchResult& a, const MatchResult& b) {
              if (a.aligned_hits != b.aligned_hits) {
                return a.aligned_hits > b.aligned_hits;
              }
              if (a.confidence != b.confidence) {
                return a.confidence > b.confidence;
              }
              if (a.total_hash_hits != b.total_hash_hits) {
                return a.total_hash_hits > b.total_hash_hits;
              }
              return a.track_id < b.track_id;
            });

  if (results.size() > max_results) {
    results.resize(max_results);
  }
  return results;
}

void FingerprintDatabase::Save(const std::string& path) const {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("cannot open fingerprint database for writing: " +
                             path);
  }

  FnvWriter writer{out};
  writer.WriteBytes(kDbMagic.data(), kDbMagic.size());
  writer.WriteU32(kDbVersion);

  writer.WriteI32(config_.target_sample_rate);
  writer.WriteI32(config_.fft_size);
  writer.WriteI32(config_.hop_size);
  writer.WriteI32(config_.peak_time_radius);
  writer.WriteI32(config_.peak_freq_radius);
  writer.WriteF32(config_.min_magnitude_db);
  writer.WriteI32(config_.max_peaks_per_frame);
  writer.WriteI32(config_.fan_value);
  writer.WriteI32(config_.min_time_delta);
  writer.WriteI32(config_.max_time_delta);
  writer.WriteI32(config_.max_freq_delta);

  writer.WriteU32(static_cast<std::uint32_t>(tracks_.size()));
  for (const std::string& title : tracks_) {
    if (title.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("track title exceeds binary format limit");
    }
    writer.WriteU32(static_cast<std::uint32_t>(title.size()));
    if (!title.empty()) {
      writer.WriteBytes(title.data(), title.size());
    }
  }

  std::vector<std::uint32_t> sorted_keys;
  sorted_keys.reserve(index_.size());
  for (const auto& [hash, postings] : index_) {
    if (!postings.empty()) {
      sorted_keys.push_back(hash);
    }
  }
  std::sort(sorted_keys.begin(), sorted_keys.end());

  writer.WriteU64(static_cast<std::uint64_t>(sorted_keys.size()));
  writer.WriteU64(static_cast<std::uint64_t>(num_hashes_));

  for (const std::uint32_t hash : sorted_keys) {
    const std::vector<Posting>& postings = index_.at(hash);
    if (postings.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("posting list exceeds binary format limit");
    }
    writer.WriteU32(hash);
    writer.WriteU32(static_cast<std::uint32_t>(postings.size()));
    for (const Posting& posting : postings) {
      writer.WriteU32(posting.track_id);
      writer.WriteU32(posting.anchor_time_frame);
    }
  }

  const std::uint32_t checksum = writer.checksum;
  writer.WriteU32(checksum);
}

void FingerprintDatabase::Load(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("cannot open fingerprint database for reading: " +
                             path);
  }
  const std::streampos end_pos = in.tellg();
  if (end_pos < 0) {
    throw std::runtime_error("cannot determine fingerprint database size: " +
                             path);
  }
  in.seekg(0, std::ios::beg);

  FnvReader reader{in, static_cast<std::uint64_t>(end_pos)};

  std::array<char, 8> magic{};
  reader.ReadBytes(magic.data(), magic.size());
  if (magic != kDbMagic) {
    throw std::runtime_error("invalid fingerprint database magic header: " +
                             path);
  }

  const std::uint32_t version = reader.ReadU32();
  if (version != kDbVersion) {
    throw std::runtime_error("unsupported fingerprint database version");
  }

  FingerprintConfig loaded_config;
  loaded_config.target_sample_rate = reader.ReadI32();
  loaded_config.fft_size = reader.ReadI32();
  loaded_config.hop_size = reader.ReadI32();
  loaded_config.peak_time_radius = reader.ReadI32();
  loaded_config.peak_freq_radius = reader.ReadI32();
  loaded_config.min_magnitude_db = reader.ReadF32();
  loaded_config.max_peaks_per_frame = reader.ReadI32();
  loaded_config.fan_value = reader.ReadI32();
  loaded_config.min_time_delta = reader.ReadI32();
  loaded_config.max_time_delta = reader.ReadI32();
  loaded_config.max_freq_delta = reader.ReadI32();
  ValidateFingerprintConfig(loaded_config);

  const std::uint32_t track_count = reader.ReadU32();
  if (static_cast<std::uint64_t>(track_count) * 4u > reader.remaining) {
    throw std::runtime_error("corrupt track count in fingerprint database");
  }

  std::vector<std::string> loaded_tracks;
  loaded_tracks.reserve(track_count);
  for (std::uint32_t i = 0; i < track_count; ++i) {
    const std::uint32_t title_len = reader.ReadU32();
    if (static_cast<std::uint64_t>(title_len) > reader.remaining) {
      throw std::runtime_error("corrupt title length in fingerprint database");
    }
    std::string title(title_len, '\0');
    if (title_len > 0) {
      reader.ReadBytes(title.data(), title_len);
    }
    loaded_tracks.push_back(std::move(title));
  }

  const std::uint64_t bucket_count = reader.ReadU64();
  const std::uint64_t expected_postings = reader.ReadU64();
  if (bucket_count > reader.remaining / 8u ||
      expected_postings > reader.remaining / 8u) {
    throw std::runtime_error("corrupt index counts in fingerprint database");
  }

  std::unordered_map<std::uint32_t, std::vector<Posting>> loaded_index;
  loaded_index.reserve(static_cast<std::size_t>(bucket_count));
  std::uint64_t actual_postings = 0;

  for (std::uint64_t b = 0; b < bucket_count; ++b) {
    const std::uint32_t hash = reader.ReadU32();
    const std::uint32_t posting_count = reader.ReadU32();
    if (static_cast<std::uint64_t>(posting_count) > reader.remaining / 8u) {
      throw std::runtime_error("corrupt posting count in fingerprint database");
    }
    auto [it, inserted] = loaded_index.emplace(hash, std::vector<Posting>{});
    if (!inserted) {
      throw std::runtime_error("duplicate hash bucket in fingerprint database");
    }
    std::vector<Posting>& postings = it->second;
    postings.reserve(posting_count);
    for (std::uint32_t p = 0; p < posting_count; ++p) {
      const std::uint32_t tid = reader.ReadU32();
      const std::uint32_t anchor = reader.ReadU32();
      if (tid >= track_count) {
        throw std::runtime_error(
            "out-of-range track_id in fingerprint database");
      }
      postings.push_back(Posting{tid, anchor});
    }
    actual_postings += posting_count;
  }

  if (actual_postings != expected_postings) {
    throw std::runtime_error("posting count mismatch in fingerprint database");
  }

  const std::uint32_t expected_checksum = reader.checksum;
  const std::uint32_t stored_checksum = reader.ReadU32(false);
  if (stored_checksum != expected_checksum) {
    throw std::runtime_error("checksum mismatch in fingerprint database: " +
                             path);
  }
  if (reader.remaining != 0) {
    throw std::runtime_error("unexpected trailing data in fingerprint database");
  }

  config_ = loaded_config;
  tracks_ = std::move(loaded_tracks);
  index_ = std::move(loaded_index);
  num_hashes_ = static_cast<std::size_t>(actual_postings);
}

}  // namespace overtone::recognition
