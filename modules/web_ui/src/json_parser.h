#ifndef OVT_WEB_UI_JSON_PARSER_H_
#define OVT_WEB_UI_JSON_PARSER_H_

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace overtone::web_ui {

struct JsonValue {
  enum class Type {
    kNull,
    kBool,
    kNumber,
    kString,
    kArray,
    kObject,
  };

  Type type = Type::kNull;
  bool bool_val = false;
  double num_val = 0.0;
  std::string str_val;
  std::vector<JsonValue> arr_val;
  std::vector<std::pair<std::string, JsonValue>> obj_val;

  bool IsNull() const { return type == Type::kNull; }
  bool IsBool() const { return type == Type::kBool; }
  bool IsNumber() const { return type == Type::kNumber; }
  bool IsString() const { return type == Type::kString; }
  bool IsArray() const { return type == Type::kArray; }
  bool IsObject() const { return type == Type::kObject; }

  const JsonValue* Find(std::string_view key) const;
};

// Strict RFC 8259 recursive-descent parser with hard resource limits.
// Never throws; returns false and populates out_error on failure.
bool ParseJson(std::string_view input, JsonValue* out, std::string* out_error);

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_JSON_PARSER_H_
