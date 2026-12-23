#include "overtone/ml/serialization.h"

#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace overtone::ml {
namespace {

constexpr char kMagic[8] = {'O', 'V', 'T', 'M', 'L', 'W', '0', '1'};
constexpr std::uint32_t kFormatVersion = 1;

void WriteU32Le(std::ostream& out, std::uint32_t value) {
  const char bytes[4] = {
      static_cast<char>(value & 0xFFu),
      static_cast<char>((value >> 8) & 0xFFu),
      static_cast<char>((value >> 16) & 0xFFu),
      static_cast<char>((value >> 24) & 0xFFu),
  };
  out.write(bytes, 4);
}

void WriteI32Le(std::ostream& out, std::int32_t value) {
  WriteU32Le(out, std::bit_cast<std::uint32_t>(value));
}

void WriteF32Le(std::ostream& out, float value) {
  WriteU32Le(out, std::bit_cast<std::uint32_t>(value));
}

std::uint32_t ReadU32Le(std::istream& in, const char* what) {
  unsigned char bytes[4] = {0, 0, 0, 0};
  if (!in.read(reinterpret_cast<char*>(bytes), 4)) {
    throw std::runtime_error(std::string("LoadWeights: failed to read ") +
                             what + ".");
  }
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8) |
         (static_cast<std::uint32_t>(bytes[2]) << 16) |
         (static_cast<std::uint32_t>(bytes[3]) << 24);
}

std::int32_t ReadI32Le(std::istream& in, const char* what) {
  return std::bit_cast<std::int32_t>(ReadU32Le(in, what));
}

float ReadF32Le(std::istream& in, const char* what) {
  return std::bit_cast<float>(ReadU32Le(in, what));
}

}  // namespace

void SaveWeights(const std::string& path,
                 const std::vector<Parameter*>& params) {
  if (params.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("SaveWeights: too many parameters.");
  }

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("SaveWeights: failed to open file for writing: " +
                             path);
  }

  out.write(kMagic, sizeof(kMagic));
  WriteU32Le(out, kFormatVersion);
  WriteU32Le(out, static_cast<std::uint32_t>(params.size()));

  for (const Parameter* p : params) {
    if (p == nullptr) {
      throw std::invalid_argument("SaveWeights: null Parameter pointer.");
    }
    const Tensor& t = p->value;
    if (t.n < 0 || t.c < 0 || t.h < 0 || t.w < 0) {
      throw std::invalid_argument("SaveWeights: negative tensor dimension in " +
                                  p->name);
    }
    const std::size_t expected =
        static_cast<std::size_t>(t.n) * static_cast<std::size_t>(t.c) *
        static_cast<std::size_t>(t.h) * static_cast<std::size_t>(t.w);
    if (t.data.size() != expected) {
      throw std::invalid_argument(
          "SaveWeights: tensor data size does not match shape in " + p->name);
    }
    if (p->name.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("SaveWeights: parameter name too long.");
    }

    WriteU32Le(out, static_cast<std::uint32_t>(p->name.size()));
    if (!p->name.empty()) {
      out.write(p->name.data(), static_cast<std::streamsize>(p->name.size()));
    }
    WriteI32Le(out, static_cast<std::int32_t>(t.n));
    WriteI32Le(out, static_cast<std::int32_t>(t.c));
    WriteI32Le(out, static_cast<std::int32_t>(t.h));
    WriteI32Le(out, static_cast<std::int32_t>(t.w));
    for (const float v : t.data) {
      WriteF32Le(out, v);
    }
  }

  out.flush();
  if (!out) {
    throw std::runtime_error("SaveWeights: write failed for file: " + path);
  }
}

void LoadWeights(const std::string& path, std::vector<Parameter*>& params) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("LoadWeights: failed to open file for reading: " +
                             path);
  }
  const std::streamoff file_size = in.tellg();
  if (file_size < static_cast<std::streamoff>(sizeof(kMagic) + 8)) {
    throw std::runtime_error("LoadWeights: file is truncated: " + path);
  }
  in.seekg(0, std::ios::beg);

  char magic[sizeof(kMagic)] = {};
  if (!in.read(magic, sizeof(magic)) ||
      std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error("LoadWeights: invalid magic header.");
  }

  const std::uint32_t version = ReadU32Le(in, "version");
  if (version != kFormatVersion) {
    throw std::runtime_error("LoadWeights: unsupported format version.");
  }

  const std::uint32_t param_count = ReadU32Le(in, "param_count");
  if (static_cast<std::size_t>(param_count) != params.size()) {
    throw std::runtime_error("LoadWeights: parameter count mismatch.");
  }

  // Stage all loaded buffers so validation errors leave params unmodified.
  std::vector<std::vector<float>> staged(params.size());
  for (std::size_t i = 0; i < params.size(); ++i) {
    Parameter* p = params[i];
    if (p == nullptr) {
      throw std::invalid_argument("LoadWeights: null Parameter pointer.");
    }

    const std::uint32_t name_len = ReadU32Le(in, "name_len");
    const std::streamoff cur_pos = in.tellg();
    if (cur_pos < 0 ||
        static_cast<std::uint64_t>(name_len) >
            static_cast<std::uint64_t>(file_size - cur_pos)) {
      throw std::runtime_error("LoadWeights: corrupted parameter name length.");
    }

    std::string name(name_len, '\0');
    if (name_len > 0 &&
        !in.read(name.data(), static_cast<std::streamsize>(name_len))) {
      throw std::runtime_error("LoadWeights: failed to read parameter name.");
    }
    if (name != p->name) {
      throw std::runtime_error(
          "LoadWeights: parameter name mismatch at index " + std::to_string(i) +
          " (expected '" + p->name + "', got '" + name + "').");
    }

    const std::int32_t n = ReadI32Le(in, "shape.n");
    const std::int32_t c = ReadI32Le(in, "shape.c");
    const std::int32_t h = ReadI32Le(in, "shape.h");
    const std::int32_t w = ReadI32Le(in, "shape.w");
    const Tensor& t = p->value;
    if (n != t.n || c != t.c || h != t.h || w != t.w) {
      throw std::runtime_error(
          "LoadWeights: shape mismatch for parameter '" + p->name + "'.");
    }

    const std::size_t count =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(c) *
        static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    const std::streamoff data_pos = in.tellg();
    if (data_pos < 0 ||
        static_cast<std::uint64_t>(count) * 4u >
            static_cast<std::uint64_t>(file_size - data_pos)) {
      throw std::runtime_error("LoadWeights: truncated weight payload for '" +
                               p->name + "'.");
    }

    staged[i].resize(count);
    for (std::size_t j = 0; j < count; ++j) {
      staged[i][j] = ReadF32Le(in, "weight value");
    }
  }

  if (in.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error("LoadWeights: unexpected trailing bytes in file.");
  }

  for (std::size_t i = 0; i < params.size(); ++i) {
    params[i]->value.data = std::move(staged[i]);
    params[i]->value.EnsureGrad();
  }
}

}  // namespace overtone::ml
