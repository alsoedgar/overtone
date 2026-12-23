#include "json_parser.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>
#include <utility>

namespace overtone::web_ui {
namespace {

constexpr std::size_t kMaxJsonBytes = 2u * 1024u * 1024u;
constexpr int kMaxJsonDepth = 16;
constexpr std::size_t kMaxArrayElements = 16384u;
constexpr std::size_t kMaxTotalValues = 262144u;
constexpr std::size_t kMaxStringLength = 8192u;

int HexDigitValue(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

bool AppendUtf8(std::uint32_t code_point, std::string* out) {
  char buf[4];
  std::size_t len = 0;
  if (code_point <= 0x7Fu) {
    buf[0] = static_cast<char>(code_point);
    len = 1;
  } else if (code_point <= 0x7FFu) {
    buf[0] = static_cast<char>(0xC0u | (code_point >> 6));
    buf[1] = static_cast<char>(0x80u | (code_point & 0x3Fu));
    len = 2;
  } else if (code_point <= 0xFFFFu) {
    buf[0] = static_cast<char>(0xE0u | (code_point >> 12));
    buf[1] = static_cast<char>(0x80u | ((code_point >> 6) & 0x3Fu));
    buf[2] = static_cast<char>(0x80u | (code_point & 0x3Fu));
    len = 3;
  } else if (code_point <= 0x10FFFFu) {
    buf[0] = static_cast<char>(0xF0u | (code_point >> 18));
    buf[1] = static_cast<char>(0x80u | ((code_point >> 12) & 0x3Fu));
    buf[2] = static_cast<char>(0x80u | ((code_point >> 6) & 0x3Fu));
    buf[3] = static_cast<char>(0x80u | (code_point & 0x3Fu));
    len = 4;
  } else {
    return false;
  }
  if (out->size() + len > kMaxStringLength) return false;
  out->append(buf, len);
  return true;
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view input) : input_(input) {}

  bool Parse(JsonValue* out, std::string* out_error) {
    if (input_.size() > kMaxJsonBytes) {
      return Fail("JSON input exceeds 2 MiB limit", out_error);
    }
    SkipWhitespace();
    if (!ParseValue(out, 0, out_error)) return false;
    SkipWhitespace();
    if (pos_ != input_.size()) {
      return Fail("Unexpected trailing content after JSON value", out_error);
    }
    return true;
  }

 private:
  bool Fail(std::string_view message, std::string* out_error) const {
    if (out_error) *out_error = std::string(message);
    return false;
  }

  void SkipWhitespace() {
    while (pos_ < input_.size()) {
      const char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool ParseHex4(std::uint32_t* out_unit) {
    if (pos_ + 4 > input_.size()) return false;
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const int d = HexDigitValue(input_[pos_ + static_cast<std::size_t>(i)]);
      if (d < 0) return false;
      value = (value << 4) | static_cast<std::uint32_t>(d);
    }
    pos_ += 4;
    *out_unit = value;
    return true;
  }

  bool ParseUnicodeEscape(std::string* out, std::string* out_error) {
    std::uint32_t unit = 0;
    if (!ParseHex4(&unit)) {
      return Fail("Invalid \\uXXXX escape sequence", out_error);
    }
    std::uint32_t code_point = unit;
    if (unit >= 0xD800u && unit <= 0xDBFFu) {
      if (pos_ + 2 > input_.size() || input_[pos_] != '\\' ||
          input_[pos_ + 1] != 'u') {
        return Fail("Lone UTF-16 high surrogate in string", out_error);
      }
      pos_ += 2;
      std::uint32_t low = 0;
      if (!ParseHex4(&low) || low < 0xDC00u || low > 0xDFFFu) {
        return Fail("Invalid UTF-16 low surrogate in string", out_error);
      }
      code_point =
          0x10000u + (((unit - 0xD800u) << 10) | (low - 0xDC00u));
    } else if (unit >= 0xDC00u && unit <= 0xDFFFu) {
      return Fail("Unexpected UTF-16 low surrogate in string", out_error);
    }
    if (!AppendUtf8(code_point, out)) {
      return Fail("String exceeds maximum length", out_error);
    }
    return true;
  }

  static bool IsValidUtf8(std::string_view s) {
    std::size_t i = 0;
    while (i < s.size()) {
      const auto b0 = static_cast<unsigned char>(s[i]);
      if (b0 <= 0x7Fu) {
        ++i;
      } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (i + 1 >= s.size()) return false;
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b1 & 0xC0u) != 0x80u) return false;
        i += 2;
      } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (i + 2 >= s.size()) return false;
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
        if (b0 == 0xE0u && b1 < 0xA0u) return false;
        if (b0 == 0xEDu && b1 >= 0xA0u) return false;
        i += 3;
      } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (i + 3 >= s.size()) return false;
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        const auto b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u ||
            (b3 & 0xC0u) != 0x80u) {
          return false;
        }
        if (b0 == 0xF0u && b1 < 0x90u) return false;
        if (b0 == 0xF4u && b1 >= 0x90u) return false;
        i += 4;
      } else {
        return false;
      }
    }
    return true;
  }

  bool ParseString(std::string* out, std::string* out_error) {
    if (pos_ >= input_.size() || input_[pos_] != '"') {
      return Fail("Expected string starting with '\"'", out_error);
    }
    ++pos_;
    out->clear();
    while (pos_ < input_.size()) {
      const char c = input_[pos_++];
      if (c == '"') {
        if (!IsValidUtf8(*out)) {
          return Fail("Invalid UTF-8 sequence in JSON string", out_error);
        }
        return true;
      }
      if (static_cast<unsigned char>(c) < 0x20u ||
          static_cast<unsigned char>(c) == 0x7Fu) {
        return Fail("Unescaped control character in JSON string", out_error);
      }
      if (c == '\\') {
        if (pos_ >= input_.size()) {
          return Fail("Unterminated escape sequence in JSON string", out_error);
        }
        const char esc = input_[pos_++];
        char decoded = '\0';
        switch (esc) {
          case '"':
            decoded = '"';
            break;
          case '\\':
            decoded = '\\';
            break;
          case '/':
            decoded = '/';
            break;
          case 'b':
            decoded = '\b';
            break;
          case 'f':
            decoded = '\f';
            break;
          case 'n':
            decoded = '\n';
            break;
          case 'r':
            decoded = '\r';
            break;
          case 't':
            decoded = '\t';
            break;
          case 'u':
            if (!ParseUnicodeEscape(out, out_error)) return false;
            continue;
          default:
            return Fail("Invalid escape character in JSON string", out_error);
        }
        if (out->size() + 1 > kMaxStringLength) {
          return Fail("String exceeds maximum length", out_error);
        }
        out->push_back(decoded);
      } else {
        if (out->size() + 1 > kMaxStringLength) {
          return Fail("String exceeds maximum length", out_error);
        }
        out->push_back(c);
      }
    }
    return Fail("Unterminated JSON string", out_error);
  }

  bool ParseNumber(JsonValue* out, std::string* out_error) {
    const std::size_t start = pos_;
    if (pos_ < input_.size() && input_[pos_] == '-') ++pos_;
    if (pos_ >= input_.size()) return Fail("Invalid JSON number", out_error);

    if (input_[pos_] == '0') {
      ++pos_;
      if (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        return Fail("Leading zero is not allowed in JSON number", out_error);
      }
    } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      return Fail("Invalid JSON number", out_error);
    }

    if (pos_ < input_.size() && input_[pos_] == '.') {
      ++pos_;
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        return Fail("Trailing decimal point in JSON number", out_error);
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
    }

    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < input_.size() &&
          (input_[pos_] == '+' || input_[pos_] == '-')) {
        ++pos_;
      }
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        return Fail("Invalid exponent in JSON number", out_error);
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
    }

    const char* begin = input_.data() + start;
    const char* end = input_.data() + pos_;
    double val = 0.0;
    const auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc() || res.ptr != end || !std::isfinite(val)) {
      return Fail("JSON number out of finite double range", out_error);
    }
    out->type = JsonValue::Type::kNumber;
    out->num_val = val;
    return true;
  }

  bool ParseLiteral(std::string_view literal) {
    if (input_.substr(pos_, literal.size()) != literal) return false;
    pos_ += literal.size();
    return true;
  }

  bool ParseArray(JsonValue* out, int depth, std::string* out_error) {
    if (depth + 1 > kMaxJsonDepth) {
      return Fail("JSON nesting depth exceeds limit", out_error);
    }
    ++pos_;  // Consume '['.
    out->type = JsonValue::Type::kArray;
    SkipWhitespace();
    if (pos_ < input_.size() && input_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      if (out->arr_val.size() >= kMaxArrayElements) {
        return Fail("JSON array exceeds element limit", out_error);
      }
      JsonValue elem;
      if (!ParseValue(&elem, depth + 1, out_error)) return false;
      out->arr_val.push_back(std::move(elem));
      SkipWhitespace();
      if (pos_ >= input_.size()) {
        return Fail("Unterminated JSON array", out_error);
      }
      if (input_[pos_] == ',') {
        ++pos_;
        SkipWhitespace();
        if (pos_ >= input_.size() || input_[pos_] == ']') {
          return Fail("Trailing comma is not allowed in JSON array", out_error);
        }
        continue;
      }
      if (input_[pos_] == ']') {
        ++pos_;
        return true;
      }
      return Fail("Expected ',' or ']' in JSON array", out_error);
    }
  }

  bool ParseObject(JsonValue* out, int depth, std::string* out_error) {
    if (depth + 1 > kMaxJsonDepth) {
      return Fail("JSON nesting depth exceeds limit", out_error);
    }
    ++pos_;  // Consume '{'.
    out->type = JsonValue::Type::kObject;
    SkipWhitespace();
    if (pos_ < input_.size() && input_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      if (pos_ >= input_.size() || input_[pos_] != '"') {
        return Fail("Expected string key in JSON object", out_error);
      }
      std::string key;
      if (!ParseString(&key, out_error)) return false;
      SkipWhitespace();
      if (pos_ >= input_.size() || input_[pos_] != ':') {
        return Fail("Expected ':' after JSON object key", out_error);
      }
      ++pos_;
      SkipWhitespace();
      JsonValue val;
      if (!ParseValue(&val, depth + 1, out_error)) return false;
      if (out->Find(key) != nullptr) {
        return Fail("Duplicate key in JSON object", out_error);
      }
      out->obj_val.emplace_back(std::move(key), std::move(val));
      SkipWhitespace();
      if (pos_ >= input_.size()) {
        return Fail("Unterminated JSON object", out_error);
      }
      if (input_[pos_] == ',') {
        ++pos_;
        SkipWhitespace();
        if (pos_ >= input_.size() || input_[pos_] == '}') {
          return Fail("Trailing comma is not allowed in JSON object",
                      out_error);
        }
        continue;
      }
      if (input_[pos_] == '}') {
        ++pos_;
        return true;
      }
      return Fail("Expected ',' or '}' in JSON object", out_error);
    }
  }

  bool ParseValue(JsonValue* out, int depth, std::string* out_error) {
    if (total_values_ >= kMaxTotalValues) {
      return Fail("JSON total value count exceeds limit", out_error);
    }
    ++total_values_;
    if (pos_ >= input_.size()) {
      return Fail("Unexpected end of JSON input", out_error);
    }
    const char c = input_[pos_];
    if (c == 'n') {
      if (!ParseLiteral("null")) return Fail("Invalid JSON literal", out_error);
      out->type = JsonValue::Type::kNull;
      return true;
    }
    if (c == 't') {
      if (!ParseLiteral("true")) return Fail("Invalid JSON literal", out_error);
      out->type = JsonValue::Type::kBool;
      out->bool_val = true;
      return true;
    }
    if (c == 'f') {
      if (!ParseLiteral("false")) {
        return Fail("Invalid JSON literal", out_error);
      }
      out->type = JsonValue::Type::kBool;
      out->bool_val = false;
      return true;
    }
    if (c == '"') {
      out->type = JsonValue::Type::kString;
      return ParseString(&out->str_val, out_error);
    }
    if (c == '[') return ParseArray(out, depth, out_error);
    if (c == '{') return ParseObject(out, depth, out_error);
    if (c == '-' || (c >= '0' && c <= '9')) {
      return ParseNumber(out, out_error);
    }
    return Fail("Unexpected token in JSON input", out_error);
  }

  std::string_view input_;
  std::size_t pos_ = 0;
  std::size_t total_values_ = 0;
};

}  // namespace

const JsonValue* JsonValue::Find(std::string_view key) const {
  if (!IsObject()) return nullptr;
  for (const auto& entry : obj_val) {
    if (entry.first == key) return &entry.second;
  }
  return nullptr;
}

bool ParseJson(std::string_view input, JsonValue* out, std::string* out_error) {
  if (!out) {
    if (out_error) *out_error = "Output JsonValue pointer is null";
    return false;
  }
  if (out_error) out_error->clear();
  *out = JsonValue{};
  JsonParser parser(input);
  if (!parser.Parse(out, out_error)) {
    *out = JsonValue{};
    return false;
  }
  return true;
}

}  // namespace overtone::web_ui
