#include "core/json.h"

#include <cmath>
#include <cstdio>

namespace vx {

std::string json_escape(std::string_view s) {
  std::string o;
  o.reserve(s.size() + 2);
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
          if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
          } else {
            o += static_cast<char>(c);
          }
      }
      ++i;
      continue;
    }
    if (c >= 0xC2 && c <= 0xDF && i + 1 < n) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      if (b1 >= 0x80 && b1 <= 0xBF) {
        o.append(s.data() + i, 2);
        i += 2;
        continue;
      }
    } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const bool b1_ok = (c == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                       : (c == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                     : (b1 >= 0x80 && b1 <= 0xBF);
      if (b1_ok && b2 >= 0x80 && b2 <= 0xBF) {
        o.append(s.data() + i, 3);
        i += 3;
        continue;
      }
    } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
      const bool b1_ok = (c == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                       : (c == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                                     : (b1 >= 0x80 && b1 <= 0xBF);
      if (b1_ok && b2 >= 0x80 && b2 <= 0xBF && b3 >= 0x80 && b3 <= 0xBF) {
        o.append(s.data() + i, 4);
        i += 4;
        continue;
      }
    }
    // Invalid, truncated, overlong, or surrogate UTF-8 byte -> UTF-8 U+FFFD replacement character.
    o.append("\xEF\xBF\xBD", 3);
    ++i;
  }
  return o;
}

void JsonWriter::sep() {
  if (after_key_) {
    after_key_ = false;
    return;
  }
  if (!first_.empty()) {
    if (!first_.back()) out_ += ',';
    first_.back() = false;
  }
}

JsonWriter& JsonWriter::begin_object() { sep(); out_ += '{'; first_.push_back(true); return *this; }
JsonWriter& JsonWriter::end_object() { out_ += '}'; first_.pop_back(); return *this; }
JsonWriter& JsonWriter::begin_array() { sep(); out_ += '['; first_.push_back(true); return *this; }
JsonWriter& JsonWriter::end_array() { out_ += ']'; first_.pop_back(); return *this; }

JsonWriter& JsonWriter::key(std::string_view k) {
  sep();
  out_ += '"';
  out_ += json_escape(k);
  out_ += "\":";
  after_key_ = true;
  return *this;
}

JsonWriter& JsonWriter::value(std::string_view v) {
  sep();
  out_ += '"';
  out_ += json_escape(v);
  out_ += '"';
  return *this;
}

JsonWriter& JsonWriter::value(double v) {
  sep();
  if (!std::isfinite(v)) {
    out_ += "null";
  } else {
    char b[32];
    std::snprintf(b, sizeof b, "%.9g", v);
    out_ += b;
  }
  return *this;
}

JsonWriter& JsonWriter::value(int64_t v) { sep(); out_ += std::to_string(v); return *this; }
JsonWriter& JsonWriter::value(uint64_t v) { sep(); out_ += std::to_string(v); return *this; }
JsonWriter& JsonWriter::value(bool v) { sep(); out_ += v ? "true" : "false"; return *this; }
JsonWriter& JsonWriter::null() { sep(); out_ += "null"; return *this; }
JsonWriter& JsonWriter::raw(std::string_view raw_json) { sep(); out_.append(raw_json); return *this; }

}  // namespace vx
