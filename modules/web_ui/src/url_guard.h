#ifndef OVT_WEB_UI_URL_GUARD_H_
#define OVT_WEB_UI_URL_GUARD_H_

#include <string>
#include <string_view>

namespace overtone::web_ui {

enum class UrlKind {
  kSearchQuery,
  kYouTubeVideo,
  kSpotifyResource,
  kUnsupported,
};

struct ClassifiedInput {
  UrlKind kind = UrlKind::kUnsupported;
  std::string canonical_url;  // Clean reconstructed https:// URL or empty.
  std::string query;          // For kSearchQuery.
  std::string youtube_search_url;
  std::string youtube_music_search_url;
  std::string spotify_search_url;
  std::string error;
};

// Validates and classifies raw user input as a plain search query or an
// allowlisted HTTPS YouTube/Spotify resource URL.
ClassifiedInput ClassifySongInput(std::string_view raw_input);
std::string UrlDecode(std::string_view encoded);
std::string PercentEncode(std::string_view raw);
std::string SanitizeDisplayTitle(std::string_view raw_name,
                                 std::string_view fallback = "Uploaded Track");
std::string SanitizeAudioExtension(std::string_view raw_name);

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_URL_GUARD_H_
