#include "url_guard.h"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace overtone::web_ui {
namespace {

constexpr std::size_t kMaxInputBytes = 2048u;
constexpr std::size_t kMaxDisplayTitleBytes = 120u;

constexpr std::array<std::string_view, 9> kAllowedAudioExtensions = {
    ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".mp4", ".aac", ".webm",
};

constexpr std::array<std::string_view, 9> kBlockedSchemePrefixes = {
    "javascript:", "data:", "vbscript:", "file:", "blob:",
    "about:",      "gopher:", "http:",   "ftp:",
};

bool IsAsciiControl(char c) {
  const auto u = static_cast<unsigned char>(c);
  return u <= 0x1Fu || u == 0x7Fu;
}

bool IsAsciiAlpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool IsAsciiDigit(char c) { return c >= '0' && c <= '9'; }

bool IsAsciiAlnum(char c) { return IsAsciiAlpha(c) || IsAsciiDigit(c); }

char ToAsciiLower(char c) {
  if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
  return c;
}

std::string AsciiLower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) out.push_back(ToAsciiLower(c));
  return out;
}

int HexDigitValue(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

bool IsUnreservedUriChar(char c) {
  return IsAsciiAlnum(c) || c == '-' || c == '.' || c == '_' || c == '~';
}

bool StartsWithAsciiInsensitive(std::string_view sv, std::string_view prefix) {
  if (sv.size() < prefix.size()) return false;
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    if (ToAsciiLower(sv[i]) != ToAsciiLower(prefix[i])) return false;
  }
  return true;
}

bool EndsWith(std::string_view sv, std::string_view suffix) {
  return sv.size() >= suffix.size() &&
         sv.substr(sv.size() - suffix.size()) == suffix;
}

std::string_view TrimSpaces(std::string_view sv) {
  while (!sv.empty() && sv.front() == ' ') sv.remove_prefix(1);
  while (!sv.empty() && sv.back() == ' ') sv.remove_suffix(1);
  return sv;
}

bool IsIpv4Literal(std::string_view host) {
  int octets = 0;
  std::size_t pos = 0;
  while (pos < host.size()) {
    if (octets >= 4) return false;
    std::size_t digits = 0;
    int value = 0;
    while (pos < host.size() && IsAsciiDigit(host[pos])) {
      value = value * 10 + (host[pos] - '0');
      ++digits;
      ++pos;
      if (value > 255) return false;
    }
    if (digits == 0) return false;
    ++octets;
    if (pos == host.size()) break;
    if (host[pos] != '.') return false;
    ++pos;
    if (pos == host.size()) return false;
  }
  return octets == 4;
}

bool IsValidYouTubeVideoId(std::string_view id) {
  if (id.size() != 11u) return false;
  for (char c : id) {
    if (!IsAsciiAlnum(c) && c != '_' && c != '-') return false;
  }
  return true;
}

bool IsValidSpotifyId(std::string_view id) {
  if (id.size() < 15u || id.size() > 32u) return false;
  for (char c : id) {
    if (!IsAsciiAlnum(c)) return false;
  }
  return true;
}

bool IsYouTubeHost(std::string_view host) {
  return host == "youtube.com" || host == "www.youtube.com" ||
         host == "m.youtube.com" || host == "music.youtube.com" ||
         host == "youtu.be";
}

// Strips at most one trailing '/' when present.
std::string_view StripSingleTrailingSlash(std::string_view path) {
  if (path.size() > 1 && path.back() == '/') path.remove_suffix(1);
  return path;
}

bool ExtractYouTubeIdFromQuery(std::string_view query,
                               std::string_view* out_id) {
  bool found = false;
  std::string_view candidate;
  std::size_t pos = 0;
  while (pos <= query.size()) {
    const std::size_t amp = query.find('&', pos);
    const std::string_view part = (amp == std::string_view::npos)
                                      ? query.substr(pos)
                                      : query.substr(pos, amp - pos);
    if (part.size() >= 2 && part[0] == 'v' && part[1] == '=') {
      const std::string_view val = part.substr(2);
      if (!IsValidYouTubeVideoId(val)) return false;
      if (found && candidate != val) return false;
      found = true;
      candidate = val;
    }
    if (amp == std::string_view::npos) break;
    pos = amp + 1;
  }
  if (!found) return false;
  *out_id = candidate;
  return true;
}

bool ExtractYouTubeVideoId(std::string_view host, std::string_view path,
                           std::string_view query, std::string_view* out_id) {
  const std::string_view clean_path = StripSingleTrailingSlash(path);
  if (host == "youtu.be") {
    if (clean_path.size() < 2 || clean_path.front() != '/') return false;
    const std::string_view id = clean_path.substr(1);
    if (!IsValidYouTubeVideoId(id)) return false;
    *out_id = id;
    return true;
  }
  if (clean_path == "/watch") {
    return ExtractYouTubeIdFromQuery(query, out_id);
  }
  constexpr std::array<std::string_view, 3> kPrefixes = {
      "/shorts/",
      "/live/",
      "/embed/",
  };
  for (std::string_view prefix : kPrefixes) {
    if (clean_path.size() > prefix.size() &&
        clean_path.substr(0, prefix.size()) == prefix) {
      const std::string_view id = clean_path.substr(prefix.size());
      if (!IsValidYouTubeVideoId(id)) return false;
      *out_id = id;
      return true;
    }
  }
  return false;
}

bool ExtractSpotifyResource(std::string_view path, std::string* out_type,
                            std::string* out_id) {
  std::string_view clean = StripSingleTrailingSlash(path);
  if (clean.empty() || clean.front() != '/') return false;
  clean.remove_prefix(1);

  // Skip optional locale prefix: intl-xx/ or intl-xx-yy/
  if (clean.size() > 8 && StartsWithAsciiInsensitive(clean, "intl-")) {
    const std::size_t slash = clean.find('/');
    if (slash != std::string_view::npos && slash >= 7 && slash <= 16) {
      bool valid_locale = true;
      for (std::size_t i = 5; i < slash; ++i) {
        if (!IsAsciiAlpha(clean[i]) && clean[i] != '-') {
          valid_locale = false;
          break;
        }
      }
      if (valid_locale) clean.remove_prefix(slash + 1);
    }
  }

  const std::size_t slash = clean.find('/');
  if (slash == std::string_view::npos) return false;
  const std::string_view type = clean.substr(0, slash);
  const std::string_view id = clean.substr(slash + 1);
  if (type != "track" && type != "album" && type != "playlist" &&
      type != "episode") {
    return false;
  }
  if (!IsValidSpotifyId(id)) return false;
  *out_type = std::string(type);
  *out_id = std::string(id);
  return true;
}

ClassifiedInput Unsupported(std::string_view error) {
  ClassifiedInput result;
  result.kind = UrlKind::kUnsupported;
  result.error = std::string(error);
  return result;
}

std::string_view ExtractBasename(std::string_view raw_name) {
  const std::size_t slash = raw_name.find_last_of("/\\");
  if (slash == std::string_view::npos) return raw_name;
  return raw_name.substr(slash + 1);
}

}  // namespace

ClassifiedInput ClassifySongInput(std::string_view raw_input) {
  if (raw_input.size() > kMaxInputBytes) {
    return Unsupported("Input exceeds maximum length of 2048 bytes");
  }
  for (char c : raw_input) {
    if (IsAsciiControl(c)) {
      return Unsupported("Input contains disallowed control characters");
    }
  }

  const std::string_view trimmed = TrimSpaces(raw_input);
  if (trimmed.empty()) {
    return Unsupported("Input is empty");
  }

  if (trimmed.size() >= 2 && trimmed[0] == '/' && trimmed[1] == '/') {
    return Unsupported("Protocol-relative URLs are not allowed");
  }

  const bool has_scheme_sep =
      trimmed.find("://") != std::string_view::npos;
  if (!has_scheme_sep) {
    for (std::string_view blocked : kBlockedSchemePrefixes) {
      if (StartsWithAsciiInsensitive(trimmed, blocked)) {
        const std::string_view after = trimmed.substr(blocked.size());
        // Allow plain search queries like "data: test" while blocking URI form.
        if (after.empty() || after.front() != ' ') {
          return Unsupported("Unsupported URL scheme");
        }
      }
    }
    ClassifiedInput result;
    result.kind = UrlKind::kSearchQuery;
    result.query = std::string(trimmed);
    const std::string encoded = PercentEncode(trimmed);
    result.youtube_search_url =
        "https://www.youtube.com/results?search_query=" + encoded;
    result.youtube_music_search_url =
        "https://music.youtube.com/search?q=" + encoded;
    result.spotify_search_url = "https://open.spotify.com/search/" + encoded;
    return result;
  }

  constexpr std::string_view kHttpsPrefix = "https://";
  if (!StartsWithAsciiInsensitive(trimmed, kHttpsPrefix)) {
    return Unsupported("Only https:// URLs are allowed");
  }
  if (trimmed.find('\\') != std::string_view::npos) {
    return Unsupported("Backslashes are not allowed in URLs");
  }

  const std::string_view after_scheme = trimmed.substr(kHttpsPrefix.size());
  const std::size_t auth_end = after_scheme.find_first_of("/?#");
  const std::string_view authority = (auth_end == std::string_view::npos)
                                         ? after_scheme
                                         : after_scheme.substr(0, auth_end);
  const std::string_view rest = (auth_end == std::string_view::npos)
                                    ? std::string_view{}
                                    : after_scheme.substr(auth_end);
  if (authority.empty()) {
    return Unsupported("URL is missing host");
  }
  if (authority.find('@') != std::string_view::npos) {
    return Unsupported("Userinfo is not allowed in URLs");
  }
  if (authority.find(' ') != std::string_view::npos) {
    return Unsupported("Spaces are not allowed in URL host");
  }
  if (authority.front() == '[') {
    return Unsupported("IP literal hosts are not allowed");
  }

  std::string_view host_raw = authority;
  const std::size_t colon = authority.find(':');
  if (colon != std::string_view::npos) {
    if (authority.find(':', colon + 1) != std::string_view::npos) {
      return Unsupported("IP literal hosts are not allowed");
    }
    host_raw = authority.substr(0, colon);
    const std::string_view port = authority.substr(colon + 1);
    if (port != "443") {
      return Unsupported("Only port 443 is allowed");
    }
  }

  const std::string host = AsciiLower(host_raw);
  if (host.empty() || host.back() == '.') {
    return Unsupported("Invalid URL host");
  }
  if (host == "localhost" || EndsWith(host, ".local") ||
      EndsWith(host, ".localhost")) {
    return Unsupported("Local hosts are not allowed");
  }
  if (IsIpv4Literal(host)) {
    return Unsupported("IP literal hosts are not allowed");
  }

  const std::size_t hash_pos = rest.find('#');
  const std::string_view no_frag =
      (hash_pos == std::string_view::npos) ? rest : rest.substr(0, hash_pos);
  const std::size_t q_pos = no_frag.find('?');
  const std::string_view path =
      (q_pos == std::string_view::npos) ? no_frag : no_frag.substr(0, q_pos);
  const std::string_view query = (q_pos == std::string_view::npos)
                                     ? std::string_view{}
                                     : no_frag.substr(q_pos + 1);

  if (IsYouTubeHost(host)) {
    std::string_view video_id;
    if (!ExtractYouTubeVideoId(host, path, query, &video_id)) {
      return Unsupported("Invalid or missing YouTube video ID");
    }
    ClassifiedInput result;
    result.kind = UrlKind::kYouTubeVideo;
    result.canonical_url =
        "https://www.youtube.com/watch?v=" + std::string(video_id);
    return result;
  }

  if (host == "open.spotify.com") {
    std::string type;
    std::string id;
    if (!ExtractSpotifyResource(path, &type, &id)) {
      return Unsupported("Unsupported Spotify path or invalid resource ID");
    }
    ClassifiedInput result;
    result.kind = UrlKind::kSpotifyResource;
    result.canonical_url = "https://open.spotify.com/" + type + "/" + id;
    return result;
  }

  return Unsupported("Host is not in the supported allowlist");
}

std::string UrlDecode(std::string_view encoded) {
  std::string out;
  out.reserve(encoded.size());
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    const char c = encoded[i];
    if (c == '%' && i + 2 < encoded.size()) {
      const int hi = HexDigitValue(encoded[i + 1]);
      const int lo = HexDigitValue(encoded[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
        continue;
      }
    }
    if (c == '+') {
      out.push_back(' ');
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string PercentEncode(std::string_view raw) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if (IsUnreservedUriChar(c)) {
      out.push_back(c);
    } else {
      const auto u = static_cast<unsigned char>(c);
      out.push_back('%');
      out.push_back(kHex[u >> 4]);
      out.push_back(kHex[u & 0x0Fu]);
    }
  }
  return out;
}

std::string SanitizeDisplayTitle(std::string_view raw_name,
                                 std::string_view fallback) {
  std::string_view name = ExtractBasename(raw_name);
  const std::size_t dot = name.rfind('.');
  if (dot != std::string_view::npos && dot > 0) {
    const std::string ext = AsciiLower(name.substr(dot));
    for (std::string_view allowed : kAllowedAudioExtensions) {
      if (ext == allowed) {
        name = name.substr(0, dot);
        break;
      }
    }
  }

  std::string clean;
  clean.reserve(name.size() < kMaxDisplayTitleBytes ? name.size()
                                                    : kMaxDisplayTitleBytes);
  for (char c : name) {
    if (!IsAsciiControl(c)) clean.push_back(c);
  }

  std::string_view trimmed = TrimSpaces(clean);
  if (trimmed.size() > kMaxDisplayTitleBytes) {
    std::size_t len = kMaxDisplayTitleBytes;
    // Avoid truncating inside a multi-byte UTF-8 sequence.
    while (len > 0 &&
           (static_cast<unsigned char>(trimmed[len]) & 0xC0u) == 0x80u) {
      --len;
    }
    trimmed = TrimSpaces(trimmed.substr(0, len));
  }
  if (trimmed.empty()) return std::string(fallback);
  return std::string(trimmed);
}

std::string SanitizeAudioExtension(std::string_view raw_name) {
  const std::string_view base = ExtractBasename(raw_name);
  const std::size_t dot = base.rfind('.');
  if (dot == std::string_view::npos) return ".bin";
  const std::string ext = AsciiLower(base.substr(dot));
  for (std::string_view allowed : kAllowedAudioExtensions) {
    if (ext == allowed) return ext;
  }
  return ".bin";
}

}  // namespace overtone::web_ui
