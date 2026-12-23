#include "url_guard.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

namespace overtone::web_ui {
namespace {

constexpr std::size_t kMaxInputBytes = 2048u;
constexpr std::size_t kMaxDisplayTitleBytes = 120u;

constexpr std::array<std::string_view, 9> kAllowedAudioExtensions = {
    ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".mp4", ".aac", ".webm",
};

constexpr std::array<std::string_view, 7> kDirectAudioExtensions = {
    ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".webm",
};

constexpr std::array<std::string_view, 9> kBlockedSchemePrefixes = {
    "javascript:", "data:", "vbscript:", "file:", "blob:",
    "about:",      "gopher:", "http:",   "ftp:",
};

constexpr std::array<std::string_view, 14> kSoundCloudReserved = {
    "discover", "search",   "stream",        "you",       "upload",
    "settings", "messages", "notifications", "signin",    "login",
    "pro",      "pages",    "terms-of-use",  "imprint",
};

constexpr std::array<std::string_view, 7> kBandcampReservedSubdomains = {
    "www", "blog", "daily", "get", "support", "merch", "help",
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

void SetError(std::string* out_error, std::string_view msg) {
  if (out_error) *out_error = std::string(msg);
}

bool IsPublicIpv4(std::uint32_t ip) {
  if ((ip & 0xFF000000u) == 0x00000000u) return false;  // 0.0.0.0/8
  if ((ip & 0xFF000000u) == 0x0A000000u) return false;  // 10.0.0.0/8
  if ((ip & 0xFFC00000u) == 0x64400000u) return false;  // 100.64.0.0/10
  if ((ip & 0xFF000000u) == 0x7F000000u) return false;  // 127.0.0.0/8
  if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return false;  // 169.254.0.0/16
  if ((ip & 0xFFF00000u) == 0xAC100000u) return false;  // 172.16.0.0/12
  if ((ip & 0xFFFFFF00u) == 0xC0000000u) return false;  // 192.0.0.0/24
  if ((ip & 0xFFFF0000u) == 0xC0A80000u) return false;  // 192.168.0.0/16
  if ((ip & 0xFFFE0000u) == 0xC6120000u) return false;  // 198.18.0.0/15
  if ((ip & 0xF0000000u) == 0xE0000000u) return false;  // 224.0.0.0/4
  if ((ip & 0xF0000000u) == 0xF0000000u) return false;  // 240.0.0.0/4
  return true;
}

std::uint32_t ReadBe32(const unsigned char* bytes) {
  return (static_cast<std::uint32_t>(bytes[0]) << 24) |
         (static_cast<std::uint32_t>(bytes[1]) << 16) |
         (static_cast<std::uint32_t>(bytes[2]) << 8) |
         static_cast<std::uint32_t>(bytes[3]);
}

bool IsPublicIpv6(const unsigned char addr[16]) {
  bool all_zero = true;
  for (int i = 0; i < 16; ++i) {
    if (addr[i] != 0) {
      all_zero = false;
      break;
    }
  }
  if (all_zero) return false;  // ::

  bool prefix_15_zero = true;
  for (int i = 0; i < 15; ++i) {
    if (addr[i] != 0) {
      prefix_15_zero = false;
      break;
    }
  }
  if (prefix_15_zero && addr[15] == 1u) return false;  // ::1

  bool prefix_12_zero = true;
  for (int i = 0; i < 12; ++i) {
    if (addr[i] != 0) {
      prefix_12_zero = false;
      break;
    }
  }
  if (prefix_12_zero) return false;  // ::/96 deprecated IPv4-compatible

  // ::ffff:0:0/96 IPv4-mapped IPv6
  bool is_v4_mapped = true;
  for (int i = 0; i < 10; ++i) {
    if (addr[i] != 0) is_v4_mapped = false;
  }
  if (is_v4_mapped && addr[10] == 0xFFu && addr[11] == 0xFFu) {
    return IsPublicIpv4(ReadBe32(addr + 12));
  }

  // 64:ff9b::/96 NAT64 well-known prefix
  static constexpr unsigned char kNat64[12] = {
      0x00, 0x64, 0xFF, 0x9B, 0, 0, 0, 0, 0, 0, 0, 0};
  if (std::memcmp(addr, kNat64, sizeof(kNat64)) == 0) {
    return IsPublicIpv4(ReadBe32(addr + 12));
  }

  if ((addr[0] & 0xFEu) == 0xFCu) return false;                      // fc00::/7
  if (addr[0] == 0xFEu && (addr[1] & 0xC0u) == 0x80u) return false;  // fe80::
  if (addr[0] == 0xFEu && (addr[1] & 0xC0u) == 0xC0u) return false;  // fec0::
  if (addr[0] == 0xFFu) return false;                                // ff00::/8
  if (addr[0] == 0x20u && addr[1] == 0x02u) {                         // 6to4
    return IsPublicIpv4(ReadBe32(addr + 2));
  }
  return true;
}

bool ParseNumericIpv4Part(std::string_view part, std::uint32_t* out_val,
                          bool* out_canonical_dec) {
  if (part.empty()) return false;
  if (part.size() >= 2 && part[0] == '0' &&
      (part[1] == 'x' || part[1] == 'X')) {
    if (part.size() == 2) return false;
    for (std::size_t i = 2; i < part.size(); ++i) {
      if (HexDigitValue(part[i]) < 0) return false;
    }
    *out_canonical_dec = false;
    *out_val = 0;
    return true;
  }
  for (char c : part) {
    if (!IsAsciiDigit(c)) return false;
  }
  if (part.size() > 1 && part[0] == '0') {
    *out_canonical_dec = false;
    *out_val = 0;
    return true;
  }
  std::uint64_t val = 0;
  for (char c : part) {
    val = val * 10u + static_cast<std::uint64_t>(c - '0');
    if (val > 255u) {
      *out_canonical_dec = false;
      *out_val = 0;
      return true;
    }
  }
  *out_val = static_cast<std::uint32_t>(val);
  *out_canonical_dec = true;
  return true;
}

bool IsValidDnsHostname(std::string_view host) {
  if (host.empty() || host.size() > 253u) return false;
  std::size_t pos = 0;
  while (pos < host.size()) {
    const std::size_t dot = host.find('.', pos);
    const std::string_view label = (dot == std::string_view::npos)
                                       ? host.substr(pos)
                                       : host.substr(pos, dot - pos);
    if (label.empty() || label.size() > 63u) return false;
    if (label.front() == '-' || label.back() == '-') return false;
    for (char c : label) {
      if (!IsAsciiAlnum(c) && c != '-') return false;
    }
    if (dot == std::string_view::npos) break;
    pos = dot + 1;
    if (pos == host.size()) return false;
  }
  return true;
}

std::string_view StripBrackets(std::string_view host) {
  if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
    return host.substr(1, host.size() - 2);
  }
  return host;
}

struct ParsedHttpUrl {
  bool ok = false;
  bool is_https = false;
  std::string host;       // Lowercase, includes [ ] for IPv6 literals.
  std::string port;       // Non-empty only if non-default.
  std::string path;
  std::string query;      // Without leading '?'.
  std::string error;
};

ParsedHttpUrl ParseHttpUrlStructure(std::string_view raw, bool allow_http) {
  ParsedHttpUrl out;
  constexpr std::string_view kHttps = "https://";
  constexpr std::string_view kHttp = "http://";
  std::size_t scheme_len = 0;
  if (StartsWithAsciiInsensitive(raw, kHttps)) {
    out.is_https = true;
    scheme_len = kHttps.size();
  } else if (allow_http && StartsWithAsciiInsensitive(raw, kHttp)) {
    out.is_https = false;
    scheme_len = kHttp.size();
  } else {
    out.error = allow_http ? "Only http:// and https:// URLs are allowed"
                           : "Only https:// URLs are allowed";
    return out;
  }

  if (raw.find('\\') != std::string_view::npos) {
    out.error = "Backslashes are not allowed in URLs";
    return out;
  }
  if (raw.find(' ') != std::string_view::npos) {
    out.error = "Spaces are not allowed in URLs";
    return out;
  }

  const std::string_view after = raw.substr(scheme_len);
  const std::size_t auth_end = after.find_first_of("/?#");
  const std::string_view authority =
      (auth_end == std::string_view::npos) ? after : after.substr(0, auth_end);
  const std::string_view rest = (auth_end == std::string_view::npos)
                                    ? std::string_view{}
                                    : after.substr(auth_end);
  if (authority.empty()) {
    out.error = "URL is missing host";
    return out;
  }
  if (authority.find('@') != std::string_view::npos) {
    out.error = "Userinfo is not allowed in URLs";
    return out;
  }

  std::string_view host_raw;
  std::string_view port_raw;
  if (authority.front() == '[') {
    const std::size_t close = authority.find(']');
    if (close == std::string_view::npos) {
      out.error = "Malformed IPv6 host literal";
      return out;
    }
    host_raw = authority.substr(0, close + 1);
    const std::string_view tail = authority.substr(close + 1);
    if (!tail.empty()) {
      if (tail.front() != ':') {
        out.error = "Invalid URL authority";
        return out;
      }
      port_raw = tail.substr(1);
    }
  } else {
    const std::size_t colon = authority.find(':');
    if (colon != std::string_view::npos) {
      if (authority.find(':', colon + 1) != std::string_view::npos) {
        out.error = "IPv6 literal hosts must be bracketed";
        return out;
      }
      host_raw = authority.substr(0, colon);
      port_raw = authority.substr(colon + 1);
    } else {
      host_raw = authority;
    }
  }

  const std::string_view default_port = out.is_https ? "443" : "80";
  if (!port_raw.empty() && port_raw != default_port) {
    out.error = out.is_https ? "Only port 443 is allowed for https:// URLs"
                             : "Only port 80 is allowed for http:// URLs";
    return out;
  }

  out.host = AsciiLower(host_raw);
  std::string host_err;
  if (IsBlockedHostLiteral(out.host, &host_err)) {
    out.error = std::move(host_err);
    return out;
  }

  const std::size_t hash_pos = rest.find('#');
  const std::string_view no_frag =
      (hash_pos == std::string_view::npos) ? rest : rest.substr(0, hash_pos);
  const std::size_t q_pos = no_frag.find('?');
  out.path = std::string(
      (q_pos == std::string_view::npos) ? no_frag : no_frag.substr(0, q_pos));
  if (q_pos != std::string_view::npos) {
    out.query = std::string(no_frag.substr(q_pos + 1));
  }
  out.ok = true;
  return out;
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

bool IsValidSlug(std::string_view slug, std::size_t min_len,
                 std::size_t max_len) {
  if (slug.size() < min_len || slug.size() > max_len) return false;
  for (char c : slug) {
    if (!IsAsciiAlnum(c) && c != '-' && c != '_') return false;
  }
  return true;
}

bool IsValidDigits(std::string_view s, std::size_t min_len,
                   std::size_t max_len) {
  if (s.size() < min_len || s.size() > max_len) return false;
  for (char c : s) {
    if (!IsAsciiDigit(c)) return false;
  }
  return true;
}

bool IsYouTubeHost(std::string_view host) {
  return host == "youtube.com" || host == "www.youtube.com" ||
         host == "m.youtube.com" || host == "music.youtube.com" ||
         host == "youtu.be" || host == "youtube-nocookie.com" ||
         host == "www.youtube-nocookie.com";
}

bool IsSoundCloudHost(std::string_view host) {
  return host == "soundcloud.com" || host == "www.soundcloud.com" ||
         host == "m.soundcloud.com" || host == "on.soundcloud.com";
}

bool IsBandcampHost(std::string_view host, std::string_view* out_sub) {
  constexpr std::string_view kSuffix = ".bandcamp.com";
  if (host.size() <= kSuffix.size() || !EndsWith(host, kSuffix)) return false;
  const std::string_view sub = host.substr(0, host.size() - kSuffix.size());
  if (sub.find('.') != std::string_view::npos || sub.size() > 63u) return false;
  if (sub.front() == '-' || sub.back() == '-') return false;
  for (char c : sub) {
    if (!IsAsciiAlnum(c) && c != '-') return false;
  }
  for (std::string_view reserved : kBandcampReservedSubdomains) {
    if (sub == reserved) return false;
  }
  *out_sub = sub;
  return true;
}

bool IsVimeoHost(std::string_view host) {
  return host == "vimeo.com" || host == "www.vimeo.com" ||
         host == "player.vimeo.com";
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
  if (host == "youtube-nocookie.com" || host == "www.youtube-nocookie.com") {
    constexpr std::array<std::string_view, 2> kNocookiePrefixes = {
        "/embed/",
        "/v/",
    };
    for (std::string_view prefix : kNocookiePrefixes) {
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
  constexpr std::array<std::string_view, 4> kPrefixes = {
      "/shorts/",
      "/live/",
      "/embed/",
      "/v/",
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

  // Skip optional locale prefix: intl-xx/ or intl-xx-yy/.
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

  if (clean.size() >= 6 && StartsWithAsciiInsensitive(clean, "embed/")) {
    clean.remove_prefix(6);
  }
  const std::size_t slash = clean.find('/');
  if (slash == std::string_view::npos) return false;
  const std::string type = AsciiLower(clean.substr(0, slash));
  const std::string_view id = clean.substr(slash + 1);
  if (type != "track" && type != "album" && type != "playlist" &&
      type != "episode") {
    return false;
  }
  if (!IsValidSpotifyId(id)) return false;
  *out_type = type;
  *out_id = std::string(id);
  return true;
}

bool ExtractSoundCloudUrl(std::string_view host, std::string_view path,
                          std::string* out_url) {
  std::string_view clean = StripSingleTrailingSlash(path);
  if (clean.empty() || clean.front() != '/') return false;
  clean.remove_prefix(1);
  if (clean.empty()) return false;

  if (host == "on.soundcloud.com") {
    if (clean.find('/') != std::string_view::npos) return false;
    if (!IsValidSlug(clean, 3u, 64u)) return false;
    *out_url = "https://on.soundcloud.com/" + std::string(clean);
    return true;
  }

  const std::size_t s1 = clean.find('/');
  if (s1 == std::string_view::npos) return false;
  const std::string_view user = clean.substr(0, s1);
  if (!IsValidSlug(user, 1u, 128u)) return false;
  const std::string lower_user = AsciiLower(user);
  for (std::string_view reserved : kSoundCloudReserved) {
    if (lower_user == reserved) return false;
  }

  const std::string_view rest = clean.substr(s1 + 1);
  const std::size_t s2 = rest.find('/');
  if (s2 == std::string_view::npos) {
    if (!IsValidSlug(rest, 1u, 200u)) return false;
    *out_url =
        "https://soundcloud.com/" + std::string(user) + "/" + std::string(rest);
    return true;
  }

  const std::string_view mid = rest.substr(0, s2);
  const std::string_view tail = rest.substr(s2 + 1);
  if (mid != "sets" || tail.find('/') != std::string_view::npos ||
      !IsValidSlug(tail, 1u, 200u)) {
    return false;
  }
  *out_url = "https://soundcloud.com/" + std::string(user) + "/sets/" +
             std::string(tail);
  return true;
}

bool ExtractBandcampUrl(std::string_view host, std::string_view path,
                        std::string* out_url) {
  std::string_view clean = StripSingleTrailingSlash(path);
  if (clean.empty() || clean.front() != '/') return false;
  clean.remove_prefix(1);
  const std::size_t slash = clean.find('/');
  if (slash == std::string_view::npos) return false;
  const std::string_view kind = clean.substr(0, slash);
  const std::string_view slug = clean.substr(slash + 1);
  if (kind != "track" && kind != "album") return false;
  if (!IsValidSlug(slug, 1u, 200u)) return false;
  *out_url = "https://" + std::string(host) + "/" + std::string(kind) + "/" +
             std::string(slug);
  return true;
}

bool ExtractVimeoVideoId(std::string_view host, std::string_view path,
                         std::string* out_id) {
  std::string_view clean = StripSingleTrailingSlash(path);
  if (clean.empty() || clean.front() != '/') return false;
  clean.remove_prefix(1);
  if (host == "player.vimeo.com") {
    constexpr std::string_view kPrefix = "video/";
    if (clean.size() <= kPrefix.size() ||
        clean.substr(0, kPrefix.size()) != kPrefix) {
      return false;
    }
    clean.remove_prefix(kPrefix.size());
  }
  if (!IsValidDigits(clean, 1u, 20u)) return false;
  *out_id = std::string(clean);
  return true;
}

std::string MatchDirectAudioExtension(std::string_view path) {
  if (path.empty() || path.front() != '/') return {};
  const std::size_t slash = path.rfind('/');
  const std::string_view base =
      (slash == std::string_view::npos) ? path : path.substr(slash + 1);
  const std::size_t dot = base.rfind('.');
  if (dot == std::string_view::npos || dot == 0) return {};
  const std::string ext = AsciiLower(base.substr(dot));
  for (std::string_view allowed : kDirectAudioExtensions) {
    if (ext == allowed) return ext;
  }
  return {};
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

bool IsBlockedHostLiteral(std::string_view host, std::string* out_error) {
  if (host.empty()) {
    SetError(out_error, "URL is missing host");
    return true;
  }
  if (host.find(' ') != std::string_view::npos) {
    SetError(out_error, "Spaces are not allowed in URL host");
    return true;
  }
  if (host.find('%') != std::string_view::npos) {
    SetError(out_error, "Percent-encoded hosts are not allowed");
    return true;
  }

  const std::string lower = AsciiLower(host);
  if (lower.front() == '[' || lower.back() == ']') {
    if (lower.size() < 4u || lower.front() != '[' || lower.back() != ']') {
      SetError(out_error, "Malformed IPv6 host literal");
      return true;
    }
    const std::string bare(lower.substr(1, lower.size() - 2));
    unsigned char addr6[16]{};
    if (inet_pton(AF_INET6, bare.c_str(), addr6) != 1) {
      SetError(out_error, "Invalid IPv6 host literal");
      return true;
    }
    if (!IsPublicIpv6(addr6)) {
      SetError(out_error, "Non-public IPv6 hosts are not allowed");
      return true;
    }
    return false;
  }
  if (lower.find(':') != std::string_view::npos) {
    SetError(out_error, "IPv6 literal hosts must be bracketed");
    return true;
  }
  if (lower.back() == '.') {
    SetError(out_error, "Trailing dot in host is not allowed");
    return true;
  }
  if (lower == "localhost" || EndsWith(lower, ".local") ||
      EndsWith(lower, ".localhost") || EndsWith(lower, ".internal")) {
    SetError(out_error, "Local hosts are not allowed");
    return true;
  }

  // Detect dotted-quad IPv4 and numeric/hex/octal obfuscated notations.
  std::array<std::string_view, 8> parts{};
  std::size_t n_parts = 0;
  std::size_t pos = 0;
  while (pos <= lower.size()) {
    const std::size_t dot = lower.find('.', pos);
    const std::string_view part = (dot == std::string::npos)
                                      ? std::string_view(lower).substr(pos)
                                      : std::string_view(lower).substr(
                                            pos, dot - pos);
    if (part.empty()) {
      SetError(out_error, "Invalid URL host");
      return true;
    }
    if (n_parts < parts.size()) {
      parts[n_parts] = part;
    }
    ++n_parts;
    if (dot == std::string::npos) break;
    pos = dot + 1;
  }

  const std::string_view last_part =
      (n_parts <= parts.size()) ? parts[n_parts - 1] : std::string_view{};
  std::uint32_t dummy = 0;
  bool dummy_canon = false;
  if (!last_part.empty() &&
      ParseNumericIpv4Part(last_part, &dummy, &dummy_canon)) {
    if (n_parts != 4u) {
      SetError(out_error,
               "Obfuscated numeric IP literal hosts are not allowed");
      return true;
    }
    std::uint32_t octets[4]{};
    for (std::size_t i = 0; i < 4u; ++i) {
      bool canon = false;
      if (!ParseNumericIpv4Part(parts[i], &octets[i], &canon) || !canon) {
        SetError(out_error,
                 "Obfuscated numeric IP literal hosts are not allowed");
        return true;
      }
    }
    const std::uint32_t ip = (octets[0] << 24) | (octets[1] << 16) |
                             (octets[2] << 8) | octets[3];
    if (!IsPublicIpv4(ip)) {
      SetError(out_error, "Non-public IPv4 hosts are not allowed");
      return true;
    }
    return false;
  }

  if (!IsValidDnsHostname(lower)) {
    SetError(out_error, "Invalid URL host");
    return true;
  }
  return false;
}

bool IsSafePublicHttpUrl(std::string_view url, std::string* out_error) {
  if (url.empty() || url.size() > kMaxInputBytes) {
    SetError(out_error, "URL length is out of bounds");
    return false;
  }
  for (char c : url) {
    if (IsAsciiControl(c)) {
      SetError(out_error, "URL contains disallowed control characters");
      return false;
    }
  }
  const ParsedHttpUrl parsed = ParseHttpUrlStructure(url, true);
  if (!parsed.ok) {
    SetError(out_error, parsed.error);
    return false;
  }
  return true;
}

bool ResolveHostIsPublic(std::string_view host, std::string* out_error) {
  if (IsBlockedHostLiteral(host, out_error)) return false;
  const std::string bare(StripBrackets(host));

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const int rc = getaddrinfo(bare.c_str(), nullptr, &hints, &res);
  if (rc != 0 || !res) {
    SetError(out_error, "Failed to resolve host");
    return false;
  }

  bool saw_any = false;
  bool all_public = true;
  for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
    saw_any = true;
    if (p->ai_family == AF_INET) {
      const auto* sin = reinterpret_cast<const sockaddr_in*>(p->ai_addr);
      if (!IsPublicIpv4(ntohl(sin->sin_addr.s_addr))) {
        SetError(out_error, "Host resolves to a non-public IPv4 address");
        all_public = false;
        break;
      }
    } else if (p->ai_family == AF_INET6) {
      const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(p->ai_addr);
      if (!IsPublicIpv6(sin6->sin6_addr.s6_addr)) {
        SetError(out_error, "Host resolves to a non-public IPv6 address");
        all_public = false;
        break;
      }
    } else {
      SetError(out_error, "Host resolved to an unsupported address family");
      all_public = false;
      break;
    }
  }
  freeaddrinfo(res);
  if (!saw_any) {
    SetError(out_error, "Host returned no DNS addresses");
    return false;
  }
  return all_public;
}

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

  if (StartsWithAsciiInsensitive(trimmed, "spotify:")) {
    const std::string_view resource = trimmed.substr(8);
    const auto sep = resource.find(':');
    if (sep == std::string_view::npos ||
        !IsValidSpotifyId(resource.substr(sep + 1))) {
      return Unsupported("Invalid Spotify URI");
    }
    const std::string type = AsciiLower(resource.substr(0, sep));
    if (type != "track" && type != "album" && type != "playlist" &&
        type != "episode") {
      return Unsupported("Unsupported Spotify resource");
    }
    return ClassifySongInput("https://open.spotify.com/" + type + "/" +
                             std::string(resource.substr(sep + 1)));
  }

  const bool has_scheme_sep = trimmed.find("://") != std::string_view::npos;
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
    // Normalize scheme-less links for supported media hosts.
    const std::size_t delim = trimmed.find_first_of("/?#");
    if (delim != std::string_view::npos &&
        trimmed.find(' ') == std::string_view::npos) {
      const std::string maybe_host = AsciiLower(trimmed.substr(0, delim));
      if (maybe_host == "open.spotify.com" || maybe_host == "youtu.be" ||
          maybe_host == "www.youtube.com" || maybe_host == "youtube.com" ||
          maybe_host == "m.youtube.com" ||
          maybe_host == "music.youtube.com" ||
          maybe_host == "youtube-nocookie.com" ||
          maybe_host == "www.youtube-nocookie.com") {
        return ClassifySongInput("https://" + std::string(trimmed));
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

  const ParsedHttpUrl parsed = ParseHttpUrlStructure(trimmed, true);
  if (!parsed.ok) {
    return Unsupported(parsed.error);
  }

  std::string_view bandcamp_sub;
  const bool is_spotify = (parsed.host == "open.spotify.com");
  const bool is_provider =
      IsYouTubeHost(parsed.host) || is_spotify ||
      IsSoundCloudHost(parsed.host) ||
      IsBandcampHost(parsed.host, &bandcamp_sub) || IsVimeoHost(parsed.host);
  if (is_provider && !is_spotify && !parsed.is_https) {
    return Unsupported("Only https:// URLs are allowed for media providers");
  }

  if (IsYouTubeHost(parsed.host)) {
    std::string_view video_id;
    if (!ExtractYouTubeVideoId(parsed.host, parsed.path, parsed.query,
                               &video_id)) {
      return Unsupported("Invalid or missing YouTube video ID");
    }
    ClassifiedInput result;
    result.kind = UrlKind::kYouTubeVideo;
    result.provider = "youtube";
    result.host = "www.youtube.com";
    result.canonical_url =
        "https://www.youtube.com/watch?v=" + std::string(video_id);
    return result;
  }

  if (parsed.host == "open.spotify.com") {
    std::string type;
    std::string id;
    if (!ExtractSpotifyResource(parsed.path, &type, &id)) {
      return Unsupported("Unsupported Spotify path or invalid resource ID");
    }
    ClassifiedInput result;
    result.kind = UrlKind::kSpotifyResource;
    result.provider = "spotify";
    result.host = "open.spotify.com";
    result.canonical_url = "https://open.spotify.com/" + type + "/" + id;
    return result;
  }

  if (IsSoundCloudHost(parsed.host)) {
    std::string canonical;
    if (!ExtractSoundCloudUrl(parsed.host, parsed.path, &canonical)) {
      return Unsupported("Unsupported SoundCloud path");
    }
    ClassifiedInput result;
    result.kind = UrlKind::kSoundCloudResource;
    result.provider = "soundcloud";
    result.host = (parsed.host == "on.soundcloud.com") ? "on.soundcloud.com"
                                                       : "soundcloud.com";
    result.canonical_url = std::move(canonical);
    return result;
  }

  if (!bandcamp_sub.empty()) {
    std::string canonical;
    if (!ExtractBandcampUrl(parsed.host, parsed.path, &canonical)) {
      return Unsupported(
          "Unsupported Bandcamp path (expected /track or /album)");
    }
    ClassifiedInput result;
    result.kind = UrlKind::kBandcampResource;
    result.provider = "bandcamp";
    result.host = parsed.host;
    result.canonical_url = std::move(canonical);
    return result;
  }

  if (IsVimeoHost(parsed.host)) {
    std::string video_id;
    if (!ExtractVimeoVideoId(parsed.host, parsed.path, &video_id)) {
      return Unsupported("Invalid or missing Vimeo video ID");
    }
    ClassifiedInput result;
    result.kind = UrlKind::kVimeoVideo;
    result.provider = "vimeo";
    result.host = "vimeo.com";
    result.canonical_url = "https://vimeo.com/" + video_id;
    return result;
  }

  const std::string ext = MatchDirectAudioExtension(parsed.path);
  if (!ext.empty()) {
    ClassifiedInput result;
    result.kind = UrlKind::kDirectAudioUrl;
    result.provider = "direct";
    result.host = parsed.host;
    result.file_ext = ext;
    result.canonical_url = (parsed.is_https ? "https://" : "http://") +
                           parsed.host + parsed.path +
                           (parsed.query.empty() ? std::string()
                                                 : ("?" + parsed.query));
    return result;
  }

  return Unsupported(
      "Host is not in the supported allowlist or a direct audio file URL");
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

std::string SanitizeMetadataField(std::string_view raw, std::size_t max_bytes) {
  std::string clean;
  clean.reserve(raw.size() < max_bytes ? raw.size() : max_bytes);
  for (char c : raw) {
    if (!IsAsciiControl(c)) clean.push_back(c);
  }
  std::string_view trimmed = TrimSpaces(clean);
  if (trimmed.size() > max_bytes) {
    std::size_t len = max_bytes;
    while (len > 0 &&
           (static_cast<unsigned char>(trimmed[len]) & 0xC0u) == 0x80u) {
      --len;
    }
    trimmed = TrimSpaces(trimmed.substr(0, len));
  }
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
