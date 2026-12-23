#ifndef OVT_WEB_UI_URL_GUARD_H_
#define OVT_WEB_UI_URL_GUARD_H_

#include <cstddef>
#include <string>
#include <string_view>

namespace overtone::web_ui {

enum class UrlKind {
  kSearchQuery,
  kYouTubeVideo,
  kSpotifyResource,
  kSoundCloudResource,
  kBandcampResource,
  kVimeoVideo,
  kDirectAudioUrl,
  kUnsupported,
};

struct ClassifiedInput {
  UrlKind kind = UrlKind::kUnsupported;
  std::string provider;       // "youtube", "spotify", "soundcloud", ...
  std::string host;           // Normalized lower-case host for direct URLs.
  std::string canonical_url;  // Clean reconstructed URL or empty.
  std::string query;          // For kSearchQuery.
  std::string file_ext;       // For kDirectAudioUrl (e.g. ".wav").
  std::string youtube_search_url;
  std::string youtube_music_search_url;
  std::string spotify_search_url;
  std::string error;
};

// Validates a literal host against localhost, private/reserved IPv4/IPv6
// ranges, and numeric/hex/octal obfuscated IPv4 notations.
bool IsBlockedHostLiteral(std::string_view host,
                          std::string* out_error = nullptr);

// Returns true when |url| is a public http(s) URL with no userinfo, default
// port only, and a non-blocked host literal.
bool IsSafePublicHttpUrl(std::string_view url,
                         std::string* out_error = nullptr);

// Resolves |host| and returns true only if at least one address resolves and
// every returned IPv4/IPv6 address is globally routable.
bool ResolveHostIsPublic(std::string_view host,
                         std::string* out_error = nullptr);

// Validates and classifies raw user input as a plain search query, allowlisted
// HTTPS media provider URL, or safe direct public HTTP(S) audio file URL.
ClassifiedInput ClassifySongInput(std::string_view raw_input);
std::string UrlDecode(std::string_view encoded);
std::string PercentEncode(std::string_view raw);
std::string SanitizeDisplayTitle(std::string_view raw_name,
                                 std::string_view fallback = "Uploaded Track");
// Sanitizes metadata text (title, artist, album) without stripping path
// separators like '/' or '\\', preserving names like "AC/DC - Back in Black".
std::string SanitizeMetadataField(std::string_view raw,
                                  std::size_t max_bytes = 160u);
std::string SanitizeAudioExtension(std::string_view raw_name);

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_URL_GUARD_H_
