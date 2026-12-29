#include "overtone/recognition/database.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace overtone::recognition {
namespace {

constexpr std::array<char, 8> kDbMagic = {
    'O', 'V', 'T', 'F', 'P', 'D', 'B', '1',
};
constexpr std::uint32_t kDbLegacyVersion = 1u;
constexpr std::uint32_t kDbVersion = 2u;
constexpr double kNeighborProbeWeight = 0.5;
constexpr double kMinBackgroundBaseline = 0.5;
constexpr double kSingleBinBackgroundBaseline = 1.0;
constexpr double kTieEpsilon = 1e-12;
constexpr std::uint32_t kFnvOffsetBasis = 2166136261u;
constexpr std::uint32_t kFnvPrime = 16777619u;
constexpr std::uint32_t kMaxDbTracks = 1'000'000u;
constexpr std::uint32_t kMaxDbTitleBytes = 65536u;
constexpr std::uint64_t kMaxDbPostings = 100'000'000ULL;

struct FnvWriter {
  std::ostream& out;
  std::uint32_t checksum = kFnvOffsetBasis;

  void WriteBytes(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
      checksum ^= static_cast<std::uint32_t>(bytes[i]);
      checksum *= kFnvPrime;
    }
    out.write(static_cast<const char*>(data),
              static_cast<std::streamsize>(size));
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

  std::vector<std::unordered_map<std::int64_t, double>> weighted_hist(
      tracks_.size());
  std::vector<std::unordered_map<std::int64_t, int>> raw_hist(tracks_.size());
  std::vector<int> total_hits(tracks_.size(), 0);
  std::vector<double> total_weighted_hits(tracks_.size(), 0.0);

  const int max_dt =
      std::min(config_.max_time_delta, static_cast<int>(kHashTimeDeltaMask));
  std::unordered_set<std::uint64_t> seen_hits;

  struct Probe {
    std::uint32_t hash = 0;
    double weight = 1.0;
  };
  std::array<Probe, 3> probes{};

  for (const HashEntry& qh : query_hashes) {
    std::size_t probe_count = 1;
    probes[0] = Probe{qh.hash, 1.0};
    if (config_.query_dt_neighbors && max_dt >= config_.min_time_delta) {
      int f1 = 0;
      int f2 = 0;
      int dt = 0;
      UnpackHash(qh.hash, &f1, &f2, &dt);
      if (dt >= config_.min_time_delta && dt <= max_dt) {
        const int offsets[2] = {-1, 1};
        for (const int d_off : offsets) {
          const int cand_dt =
              std::clamp(dt + d_off, config_.min_time_delta, max_dt);
          const std::uint32_t cand_hash = PackHash(f1, f2, cand_dt);
          bool duplicate = false;
          for (std::size_t p = 0; p < probe_count; ++p) {
            if (probes[p].hash == cand_hash) {
              duplicate = true;
              break;
            }
          }
          if (!duplicate) {
            probes[probe_count++] = Probe{cand_hash, kNeighborProbeWeight};
          }
        }
      }
    }

    const std::int64_t q_time = static_cast<std::int64_t>(qh.anchor_time_frame);
    seen_hits.clear();
    for (std::size_t p = 0; p < probe_count; ++p) {
      const auto it = index_.find(probes[p].hash);
      if (it == index_.end() || it->second.empty()) continue;
      // Mild IDF down-weights common drum/noise hash buckets.
      const double idf =
          1.0 / std::log2(2.0 + static_cast<double>(it->second.size()));
      const double vote_weight = probes[p].weight * idf;
      for (const Posting& posting : it->second) {
        const std::int64_t delta =
            static_cast<std::int64_t>(posting.anchor_time_frame) - q_time;
        // A repeated posting at one anchor is still just one observation.
        // Try exact probes first so they take priority over weaker neighbors.
        const std::uint64_t hit_key =
            (static_cast<std::uint64_t>(posting.track_id) << 32u) |
            posting.anchor_time_frame;
        if (!seen_hits.insert(hit_key).second) continue;
        weighted_hist[posting.track_id][delta] += vote_weight;
        raw_hist[posting.track_id][delta] += 1;
        total_hits[posting.track_id] += 1;
        total_weighted_hits[posting.track_id] += vote_weight;
      }
    }
  }

  const double sec_per_frame = static_cast<double>(config_.hop_size) /
                               static_cast<double>(config_.target_sample_rate);
  const double query_count = static_cast<double>(query_hashes.size());
  const int tol = config_.match_time_tolerance;

  struct ScoredMatch {
    MatchResult result;
    double weighted_score = 0.0;
  };
  std::vector<ScoredMatch> scored_results;

  for (std::size_t tid = 0; tid < tracks_.size(); ++tid) {
    if (total_hits[tid] == 0) continue;

    const auto& w_hist = weighted_hist[tid];
    const auto& r_hist = raw_hist[tid];
    const std::size_t num_bins = w_hist.size();

    double best_window_weight = -1.0;
    double best_neighbor_support = -1.0;
    double best_confidence = -1.0;
    double best_center_weight = -1.0;
    int best_window_raw = 0;
    double best_centroid = 0.0;
    std::int64_t best_abs_delta = std::numeric_limits<std::int64_t>::max();

    auto compute_confidence = [&](double window_weight,
                                  std::size_t window_bins) {
      const std::size_t outside_bins =
          num_bins > window_bins ? (num_bins - window_bins) : 0;
      const double outside_weight =
          std::max(0.0, total_weighted_hits[tid] - window_weight);
      const double bg_baseline =
          outside_bins > 0
              ? std::max(kMinBackgroundBaseline,
                         outside_weight / static_cast<double>(outside_bins))
              : kSingleBinBackgroundBaseline;
      const double excess_hits = std::max(0.0, window_weight - bg_baseline);
      const double hit_ratio = window_weight / query_count;
      // Combine hit fraction with excess support above the regularized baseline
      // so lone collisions and repeated loops do not skew the score.
      const double peak_strength = excess_hits / (excess_hits + 10.0);
      return std::clamp(
          std::sqrt(std::min(1.0, hit_ratio * 2.5) * peak_strength), 0.0, 1.0);
    };

    auto score_window = [&](std::int64_t delta, double center_weight) {
      double window_weight = 0.0;
      double weighted_delta_sum = 0.0;
      int window_raw = 0;
      std::size_t window_bins = 0;

      for (std::int64_t d = delta - tol; d <= delta + tol; ++d) {
        const auto wit = w_hist.find(d);
        if (wit != w_hist.end()) {
          window_weight += wit->second;
          weighted_delta_sum += static_cast<double>(d) * wit->second;
          ++window_bins;
        }
        const auto rit = r_hist.find(d);
        if (rit != r_hist.end()) {
          window_raw += rit->second;
        }
      }

      double neighbor_support = window_weight;
      const auto left_it =
          w_hist.find(delta - static_cast<std::int64_t>(tol) - 1);
      if (left_it != w_hist.end()) neighbor_support += left_it->second;
      const auto right_it =
          w_hist.find(delta + static_cast<std::int64_t>(tol) + 1);
      if (right_it != w_hist.end()) neighbor_support += right_it->second;

      const double confidence = compute_confidence(window_weight, window_bins);
      const std::int64_t abs_delta = delta < 0 ? -delta : delta;

      bool better = false;
      if (window_weight > best_window_weight + kTieEpsilon) {
        better = true;
      } else if (std::abs(window_weight - best_window_weight) <= kTieEpsilon) {
        if (neighbor_support > best_neighbor_support + kTieEpsilon) {
          better = true;
        } else if (std::abs(neighbor_support - best_neighbor_support) <=
                   kTieEpsilon) {
          if (confidence > best_confidence + kTieEpsilon) {
            better = true;
          } else if (std::abs(confidence - best_confidence) <= kTieEpsilon) {
            if (center_weight > best_center_weight + kTieEpsilon) {
              better = true;
            } else if (std::abs(center_weight - best_center_weight) <=
                           kTieEpsilon &&
                       abs_delta < best_abs_delta) {
              better = true;
            }
          }
        }
      }

      if (better) {
        best_window_weight = window_weight;
        best_neighbor_support = neighbor_support;
        best_confidence = confidence;
        best_center_weight = center_weight;
        best_window_raw = window_raw;
        best_centroid = window_weight > 0.0
                            ? (weighted_delta_sum / window_weight)
                            : static_cast<double>(delta);
        best_abs_delta = abs_delta;
      }
    };

    for (const auto& [delta, center_weight] : w_hist) {
      score_window(delta, center_weight);
      // Jitter can split all votes across either side of the true offset.
      // A maximum-weight window can always slide until its left edge hits
      // an occupied bin. Check those windows even when the center is empty.
      const std::int64_t center = delta + tol;
      if (tol > 0 && w_hist.find(center) == w_hist.end()) {
        score_window(center, 0.0);
      }
    }

    scored_results.push_back(ScoredMatch{
        MatchResult{
            static_cast<std::uint32_t>(tid),
            tracks_[tid],
            best_window_raw,
            total_hits[tid],
            best_centroid * sec_per_frame,
            best_confidence,
        },
        best_window_weight,
    });
  }

  std::sort(scored_results.begin(), scored_results.end(),
            [](const ScoredMatch& a, const ScoredMatch& b) {
              if (std::abs(a.weighted_score - b.weighted_score) > kTieEpsilon) {
                return a.weighted_score > b.weighted_score;
              }
              if (a.result.aligned_hits != b.result.aligned_hits) {
                return a.result.aligned_hits > b.result.aligned_hits;
              }
              if (a.result.confidence != b.result.confidence) {
                return a.result.confidence > b.result.confidence;
              }
              if (a.result.total_hash_hits != b.result.total_hash_hits) {
                return a.result.total_hash_hits > b.result.total_hash_hits;
              }
              return a.result.track_id < b.result.track_id;
            });

  if (scored_results.size() > max_results) {
    scored_results.resize(max_results);
  }
  std::vector<MatchResult> results;
  results.reserve(scored_results.size());
  for (ScoredMatch& scored : scored_results) {
    results.push_back(std::move(scored.result));
  }
  return results;
}

void FingerprintDatabase::Save(const std::string& path) const {
  const std::filesystem::path target_path(path);
  const std::filesystem::path tmp_path(path + ".tmp");
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw std::runtime_error(
          "cannot open fingerprint database for writing: " + path);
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
    writer.WriteU32(config_.use_log_band_peaks ? 1u : 0u);
    writer.WriteU32(config_.use_adaptive_threshold ? 1u : 0u);
    writer.WriteU32(config_.query_dt_neighbors ? 1u : 0u);
    writer.WriteI32(config_.match_time_tolerance);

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
    out.flush();
    if (!out) {
      throw std::runtime_error("failed to flush fingerprint database: " + path);
    }
  }

  std::error_code ec;
  std::filesystem::rename(tmp_path, target_path, ec);
  if (ec) {
    std::filesystem::remove(target_path, ec);
    ec.clear();
    std::filesystem::rename(tmp_path, target_path, ec);
    if (ec) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      throw std::runtime_error("failed to replace fingerprint database: " +
                               path);
    }
  }
}

void FingerprintDatabase::Load(const std::string& path) {
  std::ifstream in(std::filesystem::path(path),
                   std::ios::binary | std::ios::ate);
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
  if (version != kDbLegacyVersion && version != kDbVersion) {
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
  if (version == kDbVersion) {
    const auto read_bool = [&reader]() {
      const std::uint32_t raw = reader.ReadU32();
      if (raw > 1u) {
        throw std::runtime_error(
            "invalid boolean flag in fingerprint database");
      }
      return raw == 1u;
    };
    loaded_config.use_log_band_peaks = read_bool();
    loaded_config.use_adaptive_threshold = read_bool();
    loaded_config.query_dt_neighbors = read_bool();
    loaded_config.match_time_tolerance = reader.ReadI32();
  } else {
    loaded_config.use_log_band_peaks = false;
    loaded_config.use_adaptive_threshold = false;
    loaded_config.query_dt_neighbors = false;
    loaded_config.match_time_tolerance = 0;
  }
  ValidateFingerprintConfig(loaded_config);

  const std::uint32_t track_count = reader.ReadU32();
  if (track_count > kMaxDbTracks ||
      static_cast<std::uint64_t>(track_count) * 4u > reader.remaining) {
    throw std::runtime_error("corrupt track count in fingerprint database");
  }

  std::vector<std::string> loaded_tracks;
  loaded_tracks.reserve(track_count);
  for (std::uint32_t i = 0; i < track_count; ++i) {
    const std::uint32_t title_len = reader.ReadU32();
    if (title_len > kMaxDbTitleBytes ||
        static_cast<std::uint64_t>(title_len) > reader.remaining) {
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
  if (bucket_count > kMaxDbPostings || expected_postings > kMaxDbPostings ||
      bucket_count > reader.remaining / 8u ||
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
    throw std::runtime_error(
        "unexpected trailing data in fingerprint database");
  }

  config_ = loaded_config;
  tracks_ = std::move(loaded_tracks);
  index_ = std::move(loaded_index);
  num_hashes_ = static_cast<std::size_t>(actual_postings);
}

}  // namespace overtone::recognition
