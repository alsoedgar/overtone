#ifndef OVT_RECOGNITION_DATABASE_H_
#define OVT_RECOGNITION_DATABASE_H_


#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/recognition/fingerprint.h"

namespace overtone::recognition {

struct MatchResult {
  std::uint32_t track_id = 0;
  std::string title;
  int aligned_hits = 0;
  int total_hash_hits = 0;
  double offset_sec = 0.0;
  double confidence = 0.0;
};

class FingerprintDatabase {
 public:
  explicit FingerprintDatabase(FingerprintConfig config = {});

  std::uint32_t AddTrack(const std::string& title,
                         const overtone::core::AudioBuffer& audio);
  std::uint32_t AddTrackHashes(const std::string& title,
                               const std::vector<HashEntry>& hashes);

  std::vector<MatchResult> Match(const overtone::core::AudioBuffer& query,
                                 std::size_t max_results = 5) const;
  std::vector<MatchResult> MatchHashes(
      const std::vector<HashEntry>& query_hashes,
      std::size_t max_results = 5) const;

  void Save(const std::string& path) const;
  void Load(const std::string& path);

  std::size_t num_tracks() const { return tracks_.size(); }
  std::size_t num_hashes() const { return num_hashes_; }
  const FingerprintConfig& config() const { return config_; }

 private:
  struct Posting {
    std::uint32_t track_id = 0;
    std::uint32_t anchor_time_frame = 0;
  };
  static_assert(sizeof(Posting) == 8, "Posting must fit in 64 bits");

  FingerprintConfig config_{};
  std::vector<std::string> tracks_;
  std::unordered_map<std::uint32_t, std::vector<Posting>> index_;
  std::size_t num_hashes_ = 0;
};

}  // namespace overtone::recognition

#endif  // OVT_RECOGNITION_DATABASE_H_
