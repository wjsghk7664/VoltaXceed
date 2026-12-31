#include "server/openai_server.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <thread>

#include "core/error.h"
#include "core/json.h"
#include "core/version.h"
#include "platform/platform.h"
#include "server/protocol_adapters.h"
#include "server/webui_html.h"

#if defined(AXD_HAVE_CUDA)
#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif
#endif

namespace axd::server {

namespace {

void append_utf8_cp(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string ascii_upper(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  }
  return out;
}

std::string_view trim_sv(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

std::string replace_all(std::string_view src, std::string_view from, std::string_view to) {
  if (from.empty()) return std::string(src);
  std::string out;
  out.reserve(src.size());
  size_t pos = 0;
  while (pos < src.size()) {
    const size_t found = src.find(from, pos);
    if (found == std::string_view::npos) {
      out.append(src.substr(pos));
      break;
    }
    out.append(src.substr(pos, found - pos));
    out.append(to);
    pos = found + from.size();
  }
  return out;
}

class JsonDomParser {
 public:
  explicit JsonDomParser(std::string_view s) : s_(s) {}

  JsonValue parse_root() {
    skip_ws();
    if (pos_ >= s_.size()) throw std::runtime_error("Empty JSON payload");
    JsonValue v = parse_value(0);
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::runtime_error("Trailing characters after JSON root at byte " + std::to_string(pos_));
    }
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
    return s_[pos_];
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX escape in JSON");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + (c - 'A'));
      else throw std::runtime_error("Invalid hex digit in \\uXXXX escape");
    }
    return v;
  }

  std::string parse_string_raw() {
    if (peek() != '"') throw std::runtime_error("Expected '\"' at byte " + std::to_string(pos_));
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (static_cast<uint8_t>(c) < 0x20u) {
        throw std::runtime_error("Unescaped control character in JSON string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape sequence in JSON string");
      const char esc = s_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
              const size_t saved = pos_;
              pos_ += 2;
              const uint32_t lo = parse_hex4();
              if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
              } else {
                pos_ = saved;
                cp = 0xFFFDu;
              }
            } else {
              cp = 0xFFFDu;
            }
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
          }
          append_utf8_cp(out, cp);
          break;
        }
        default:
          throw std::runtime_error("Invalid JSON string escape");
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonValue parse_number() {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      throw std::runtime_error("Invalid JSON number at byte " + std::to_string(start));
    }
    if (s_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid fractional number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid exponent in JSON number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    const std::string tok(s_.substr(start, pos_ - start));
    JsonValue v;
    v.kind = JsonValue::Kind::Number;
    errno = 0;
    char* endd = nullptr;
    const double dv = std::strtod(tok.c_str(), &endd);
    if (errno == ERANGE || !std::isfinite(dv) || !endd || *endd != '\0') {
      throw std::runtime_error("JSON number out of range at byte " + std::to_string(start));
    }
    v.num = dv;
    if (!is_float) {
      errno = 0;
      char* endp = nullptr;
      const long long iv = std::strtoll(tok.c_str(), &endp, 10);
      if (errno == 0 && endp && *endp == '\0') {
        v.is_int = true;
        v.i64 = static_cast<int64_t>(iv);
      }
    }
    return v;
  }

  JsonValue parse_value(int depth) {
    if (depth > 128) throw std::runtime_error("JSON nesting depth exceeds 128");
    skip_ws();
    const char c = peek();
    if (c == '"') {
      JsonValue v;
      v.kind = JsonValue::Kind::String;
      v.str = parse_string_raw();
      return v;
    }
    if (c == '{') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Object;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_string_raw();
        skip_ws();
        if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
        ++pos_;
        JsonValue val = parse_value(depth + 1);
        v.obj.emplace_back(std::move(k), std::move(val));
        skip_ws();
        const char sep = peek();
        if (sep == '}') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        ++pos_;
      }
      return v;
    }
    if (c == '[') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Array;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return v;
      }
      while (true) {
        v.arr.push_back(parse_value(depth + 1));
        skip_ws();
        const char sep = peek();
        if (sep == ']') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        ++pos_;
      }
      return v;
    }
    if (c == 't') {
      if (s_.substr(pos_, 4) != "true") throw std::runtime_error("Invalid token (expected true)");
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = true;
      return v;
    }
    if (c == 'f') {
      if (s_.substr(pos_, 5) != "false") throw std::runtime_error("Invalid token (expected false)");
      pos_ += 5;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = false;
      return v;
    }
    if (c == 'n') {
      if (s_.substr(pos_, 4) != "null") throw std::runtime_error("Invalid token (expected null)");
      pos_ += 4;
      return JsonValue{};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    throw std::runtime_error("Unexpected character in JSON at byte " + std::to_string(pos_));
  }

  std::string_view s_;
  size_t pos_ = 0;
};

void dump_json_impl(const JsonValue& v, std::string& out) {
  switch (v.kind) {
    case JsonValue::Kind::Null:
      out += "null";
      break;
    case JsonValue::Kind::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Kind::Number: {
      char buf[64];
      if (v.is_int) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.i64));
      } else if (std::isfinite(v.num)) {
        std::snprintf(buf, sizeof(buf), "%.15g", v.num);
      } else {
        std::snprintf(buf, sizeof(buf), "null");
      }
      out += buf;
      break;
    }
    case JsonValue::Kind::String:
      out.push_back('"');
      out += vx::json_escape(v.str);
      out.push_back('"');
      break;
    case JsonValue::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        dump_json_impl(v.arr[i], out);
      }
      out.push_back(']');
      break;
    case JsonValue::Kind::Object:
      out.push_back('{');
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('"');
        out += vx::json_escape(v.obj[i].first);
        out += "\":";
        dump_json_impl(v.obj[i].second, out);
      }
      out.push_back('}');
      break;
  }
}

std::string json_quote(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  out += vx::json_escape(s);
  out.push_back('"');
  return out;
}

std::string escape_muse_text(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  const size_t slen = kImagePlaceholderSentinel.size();
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + slen <= s.size() && s.substr(i, slen) == kImagePlaceholderSentinel) {
      out += "<|patch|>";
      i += slen - 1;
    } else if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
      out += "< |";
      ++i;
    } else if (i + 7 <= s.size() && s.substr(i, 7) == "<image>") {
      out += "< image>";
      i += 6;
    } else if (i + 7 <= s.size() && s.substr(i, 7) == "<video>") {
      out += "< video>";
      i += 6;
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string escape_muse_header(std::string_view s) {
  std::string out = escape_muse_text(s);
  for (char& c : out) {
    if (c == '\r' || c == '\n') c = ' ';
  }
  return out;
}

std::string escape_muse_attr(std::string_view s) {
  std::string h = escape_muse_header(s);
  std::string out;
  out.reserve(h.size() + 8);
  for (char c : h) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

std::string unescape_xml_attr(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '&') {
      if (s.substr(i).starts_with("&amp;")) { out.push_back('&'); i += 4; continue; }
      if (s.substr(i).starts_with("&quot;")) { out.push_back('"'); i += 5; continue; }
      if (s.substr(i).starts_with("&#39;")) { out.push_back('\''); i += 4; continue; }
      if (s.substr(i).starts_with("&apos;")) { out.push_back('\''); i += 5; continue; }
      if (s.substr(i).starts_with("&lt;")) { out.push_back('<'); i += 3; continue; }
      if (s.substr(i).starts_with("&gt;")) { out.push_back('>'); i += 3; continue; }
    }
    out.push_back(s[i]);
  }
  return out;
}

std::string render_muse_fn_line(const ToolDef& fn) {
  std::string full_name = fn.namespace_name.empty() ? fn.name : (fn.namespace_name + "." + fn.name);
  if (fn.defer_loading) {
    std::string desc = fn.description;
    if (!desc.empty()) desc.push_back(' ');
    desc += "[deferred: use tool_search to load full schema]";
    return "\n{\"name\": " + escape_muse_text(json_quote(full_name)) +
           ", \"description\": " + escape_muse_text(json_quote(desc)) +
           ", \"defer_loading\": true}";
  }
  std::string p_str;
  if (!fn.parameters.is_object() || fn.parameters.obj.empty()) {
    p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
  } else {
    JsonValue pcopy = fn.parameters;
    if (!pcopy.find("additionalProperties")) {
      JsonValue f;
      f.kind = JsonValue::Kind::Bool;
      f.b = false;
      pcopy.obj.emplace_back("additionalProperties", std::move(f));
    }
    p_str = pcopy.dump();
  }
  return "\n{\"name\": " + escape_muse_text(json_quote(full_name)) +
         ", \"description\": " + escape_muse_text(json_quote(fn.description)) +
         ", \"parameters\": " + escape_muse_text(p_str) + "}";
}

std::string render_muse_tool_defs(const std::vector<ToolDef>& tools, bool parallel_tool_calls) {
  std::string out;
  out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
  out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
  out += "<atem:function_calls>\n"
         "<atem:invoke name=\"$FUNCTION_NAME\">\n"
         "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
         "...\n"
         "</atem:invoke>\n"
         "</atem:function_calls>\n\n";
  out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
         "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
  out += "Here are the functions available in JSONSchema format:\n";

  std::string meta;
  std::string fns;
  bool has_loose = false;
  std::vector<std::string> emitted_ns;
  for (const auto& t : tools) {
    if (!t.namespace_name.empty()) {
      if (std::find(emitted_ns.begin(), emitted_ns.end(), t.namespace_name) == emitted_ns.end()) {
        emitted_ns.push_back(t.namespace_name);
        meta += "\n{\"name\": " + escape_muse_text(json_quote(t.namespace_name)) + ", \"description\": \"\"}";
      }
    } else if (!has_loose) {
      has_loose = true;
      meta += "\n{\"name\": \"\", \"description\": \"\"}";
    }
    fns += render_muse_fn_line(t);
  }
  out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
  out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
  out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
  out += "to=example_tool_name_1.example_function_name_1\n\n";
  out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
         "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "to=example_tool_name_2.example_function_name_2\n\n";
  out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
         "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
         "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "Tool Use Constraints:\n";
  if (parallel_tool_calls) {
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
  } else {
    out += "You can only invoke one tool call per assistant turn.";
  }
  return out;
}

std::string render_muse_valid_recipients(const std::vector<ToolDef>& tools) {
  std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
  std::string out;
  out += "Use the appropriate recipient for each message:\n\n";
  out += "- \"self\": private reasoning and tool planning.\n";
  out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
  if (!tools.empty()) {
    std::vector<std::string> tool_names;
    std::string first_loose;
    for (const auto& t : tools) {
      if (!t.namespace_name.empty()) {
        const std::string ns_pat = t.namespace_name + ".*";
        if (std::find(tool_names.begin(), tool_names.end(), ns_pat) == tool_names.end()) {
          tool_names.push_back(ns_pat);
        }
      } else if (first_loose.empty()) {
        first_loose = t.name;
        tool_names.push_back("[func_name] (e.g., " + first_loose + ")");
      }
    }
    std::sort(tool_names.begin(), tool_names.end());
    for (const auto& tn : tool_names) {
      recipients.push_back("\"" + escape_muse_header(tn) + "\"");
    }
    out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  }
  recipients.push_back("\"user\"");
  out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
  out += "# Valid recipients: ";
  for (size_t i = 0; i < recipients.size(); ++i) {
    if (i > 0) out += ", ";
    out += recipients[i];
  }
  out.push_back('.');
  return out;
}

std::string render_muse_atem_call(const ToolCall& tc) {
  std::string out;
  out += "<atem:function_calls>\n<atem:invoke name=\"";
  out += escape_muse_attr(tc.name);
  out += "\">\n";
  if (!tc.arguments.empty()) {
    try {
      const JsonValue args = JsonValue::parse(tc.arguments);
      if (args.is_object()) {
        for (const auto& [k, v] : args.obj) {
          out += "<atem:parameter name=\"";
          out += escape_muse_attr(k);
          out += "\">";
          if (v.is_bool()) {
            out += v.b ? "true" : "false";
          } else if (v.is_null()) {
            out += "null";
          } else if (v.is_object() || v.is_array()) {
            out += escape_muse_text(v.dump());
          } else if (v.is_string()) {
            out += escape_muse_text(v.str);
          } else {
            out += escape_muse_text(v.dump());
          }
          out += "</atem:parameter>\n";
        }
      }
    } catch (...) {
      // Malformed historical arguments: omit parameters rather than crashing the request.
    }
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

bool parse_strict_json_number_sv(std::string_view sv, JsonValue& out) {
  if (sv.empty()) return false;
  size_t i = 0;
  if (sv[i] == '-') ++i;
  if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
  if (sv[i] == '0') {
    ++i;
    if (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) return false;  // reject leading zero like "01234"
  } else {
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  bool is_float = false;
  if (i < sv.size() && sv[i] == '.') {
    is_float = true;
    ++i;
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  if (i < sv.size() && (sv[i] == 'e' || sv[i] == 'E')) {
    is_float = true;
    ++i;
    if (i < sv.size() && (sv[i] == '+' || sv[i] == '-')) ++i;
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  if (i != sv.size()) return false;
  const std::string s(sv);
  errno = 0;
  char* endd = nullptr;
  const double dv = std::strtod(s.c_str(), &endd);
  if (errno == ERANGE || !std::isfinite(dv) || !endd || *endd != '\0') return false;
  out = JsonValue{};
  out.kind = JsonValue::Kind::Number;
  out.num = dv;
  if (!is_float) {
    errno = 0;
    char* endp = nullptr;
    const long long iv = std::strtoll(s.c_str(), &endp, 10);
    if (errno == 0 && endp && *endp == '\0') {
      out.is_int = true;
      out.i64 = static_cast<int64_t>(iv);
    }
  }
  return true;
}

JsonValue coerce_atem_param_value(std::string_view raw_val, const JsonValue* prop_schema) {
  const std::string_view tr = trim_sv(raw_val);
  auto make_str = [&](std::string_view s) {
    JsonValue v;
    v.kind = JsonValue::Kind::String;
    v.str.assign(s);
    return v;
  };

  // Inspect declared schema types (supports `"type": "integer"` and `"type": ["integer", "null"]`).
  bool allows_str = false, allows_int = false, allows_num = false, allows_bool = false;
  bool allows_null = false, allows_arr = false, allows_obj = false, has_typed_schema = false;
  auto mark_type = [&](std::string_view t) {
    if (t == "string") { allows_str = true; has_typed_schema = true; }
    else if (t == "integer") { allows_int = true; has_typed_schema = true; }
    else if (t == "number") { allows_num = true; has_typed_schema = true; }
    else if (t == "boolean") { allows_bool = true; has_typed_schema = true; }
    else if (t == "null") { allows_null = true; has_typed_schema = true; }
    else if (t == "array") { allows_arr = true; has_typed_schema = true; }
    else if (t == "object") { allows_obj = true; has_typed_schema = true; }
  };
  if (prop_schema && prop_schema->is_object()) {
    if (const JsonValue* tv = prop_schema->find("type")) {
      if (tv->is_string()) {
        mark_type(tv->str);
      } else if (tv->is_array()) {
        for (const auto& elem : tv->arr) {
          if (elem.is_string()) mark_type(elem.str);
        }
      }
    }
    const JsonValue* un = prop_schema->find("anyOf");
    if (!un) un = prop_schema->find("oneOf");
    if (un && un->is_array()) {
      for (const auto& br : un->arr) {
        if (br.is_object()) {
          if (const JsonValue* btv = br.find("type"); btv && btv->is_string()) mark_type(btv->str);
        }
      }
    }
  }

  if (has_typed_schema) {
    if (allows_str && !allows_int && !allows_num && !allows_bool && !allows_null && !allows_arr && !allows_obj) {
      return make_str(raw_val);
    }
    if (allows_null && tr == "null") {
      return JsonValue{};
    }
    if (allows_bool && (tr == "true" || tr == "false")) {
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = (tr == "true");
      return v;
    }
    if ((allows_int || allows_num)) {
      JsonValue nv;
      if (parse_strict_json_number_sv(tr, nv)) {
        if (allows_num || nv.is_int) return nv;
      }
    }
    if (allows_arr || allows_obj) {
      try {
        JsonValue pv = JsonValue::parse(tr);
        if ((allows_arr && pv.is_array()) || (allows_obj && pv.is_object())) {
          return pv;
        }
      } catch (...) {}
    }
    return make_str(raw_val);
  }

  // Unspecified schema: infer JSON native scalars/containers cleanly while keeping leading-zero strings intact.
  if (tr == "true" || tr == "false") {
    JsonValue v;
    v.kind = JsonValue::Kind::Bool;
    v.b = (tr == "true");
    return v;
  }
  if (tr == "null") {
    return JsonValue{};
  }
  if (!tr.empty() && (tr.front() == '{' || tr.front() == '[')) {
    try {
      return JsonValue::parse(tr);
    } catch (...) {}
  }
  JsonValue nv;
  if (parse_strict_json_number_sv(tr, nv)) {
    return nv;
  }
  return make_str(raw_val);
}

const ToolDef* find_tool_def(const std::vector<ToolDef>& tools, std::string_view name) {
  for (const auto& t : tools) {
    if (t.namespace_name.empty()) {
      if (t.name == name) return &t;
    } else {
      if ((t.namespace_name + "." + t.name) == name || t.name == name) return &t;
    }
  }
  return nullptr;
}

bool is_tool_call_permitted(std::string_view name,
                            const std::vector<ToolDef>& tools,
                            bool tools_enabled,
                            ToolChoiceMode tool_choice,
                            std::string_view forced_tool_name) {
  if (!tools_enabled || tool_choice == ToolChoiceMode::None) return false;
  if (!tools.empty() && find_tool_def(tools, name) == nullptr) return false;
  if (tool_choice == ToolChoiceMode::Named && !forced_tool_name.empty() && name != forced_tool_name) {
    return false;
  }
  return true;
}

bool extract_attr_value(std::string_view tag_attrs, std::string_view attr_name, std::string& out_val) {
  size_t pos = 0;
  while (pos < tag_attrs.size()) {
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    const size_t name_start = pos;
    while (pos < tag_attrs.size() && tag_attrs[pos] != '=' && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    const std::string_view cur_name = tag_attrs.substr(name_start, pos - name_start);
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    if (pos >= tag_attrs.size() || tag_attrs[pos] != '=') {
      while (pos < tag_attrs.size() && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
      continue;
    }
    ++pos;
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    if (pos >= tag_attrs.size()) break;
    std::string_view val_sv;
    if (tag_attrs[pos] == '"' || tag_attrs[pos] == '\'') {
      const char q = tag_attrs[pos++];
      const size_t vstart = pos;
      while (pos < tag_attrs.size() && tag_attrs[pos] != q) ++pos;
      val_sv = tag_attrs.substr(vstart, pos - vstart);
      if (pos < tag_attrs.size()) ++pos;
    } else {
      const size_t vstart = pos;
      while (pos < tag_attrs.size() && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
      val_sv = tag_attrs.substr(vstart, pos - vstart);
    }
    if (cur_name == attr_name) {
      out_val = unescape_xml_attr(val_sv);
      return true;
    }
  }
  return false;
}

std::string resolve_tool_name_from_history(const ChatMessage& m, const std::vector<ChatMessage>& messages) {
  if (!m.name.empty()) return m.name;
  if (!m.tool_call_id.empty()) {
    for (const auto& prev : messages) {
      for (const auto& tc : prev.tool_calls) {
        if (tc.id == m.tool_call_id && !tc.name.empty()) return tc.name;
      }
    }
    return m.tool_call_id;
  }
  return "tool";
}

std::string render_hermes_tool_defs(const std::vector<ToolDef>& tools,
                                    ToolChoiceMode tool_choice,
                                    std::string_view forced_tool_name,
                                    bool parallel_tool_calls) {
  std::string out;
  out += "# Tools\n\n";
  out += "You may call one or more functions to assist with the user query.\n\n";
  out += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
  for (const auto& t : tools) {
    const std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "." + t.name);
    std::string p_str;
    if (t.parameters.is_object() && !t.parameters.obj.empty()) {
      p_str = t.parameters.dump();
    } else {
      p_str = "{\"type\":\"object\",\"properties\":{}}";
    }
    out += "\n{\"type\":\"function\",\"function\":{\"name\":" + json_quote(full_name) +
           ",\"description\":" + json_quote(t.description) +
           ",\"parameters\":" + p_str + "}}";
  }
  out += "\n</tools>\n\n";
  out += "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n";
  out += "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
  if (tool_choice == ToolChoiceMode::Required) {
    out += "\n\nYou must call at least one of the available tools using <tool_call></tool_call>.";
  } else if (tool_choice == ToolChoiceMode::Named && !forced_tool_name.empty()) {
    out += "\n\nYou must invoke the function " + json_quote(forced_tool_name) + " using <tool_call></tool_call>.";
  }
  if (!parallel_tool_calls) {
    out += "\nCall at most one function in this turn.";
  }
  return out;
}

std::string render_hermes_tool_call(const ToolCall& tc) {
  std::string args_json = "{}";
  if (!tc.arguments.empty()) {
    try {
      const JsonValue parsed = JsonValue::parse(tc.arguments);
      if (parsed.is_object()) args_json = parsed.dump();
    } catch (...) {}
  }
  return "<tool_call>\n{\"name\": " + json_quote(tc.name) + ", \"arguments\": " + args_json + "}\n</tool_call>";
}

std::string render_gemma4_text(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  const size_t slen = kImagePlaceholderSentinel.size();
  static constexpr std::string_view kImgTok = "<|image|>";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + slen <= s.size() && s.substr(i, slen) == kImagePlaceholderSentinel) {
      out += kImgTok;
      i += slen - 1;
    } else if (i + kImgTok.size() <= s.size() && s.substr(i, kImgTok.size()) == kImgTok) {
      out += "< |image|>";
      i += kImgTok.size() - 1;
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string strip_gemma4_thinking(std::string_view text) {
  static constexpr std::string_view kChanOpen = "<|channel>";
  static constexpr std::string_view kChanClose = "<channel|>";
  std::string out;
  out.reserve(text.size());
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t open_pos = text.find(kChanOpen, pos);
    if (open_pos == std::string_view::npos) {
      out.append(text.substr(pos));
      break;
    }
    out.append(text.substr(pos, open_pos - pos));
    const size_t close_pos = text.find(kChanClose, open_pos + kChanOpen.size());
    if (close_pos == std::string_view::npos) break;
    pos = close_pos + kChanClose.size();
  }
  return std::string(trim_sv(out));
}

std::vector<size_t> sorted_obj_indices(const JsonValue& obj) {
  std::vector<size_t> idx(obj.obj.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
    return obj.obj[a].first < obj.obj[b].first;
  });
  return idx;
}

void format_gemma4_argument_impl(const JsonValue& v, bool escape_keys, std::string& out, int depth) {
  if (depth > 128) {
    out += "null";
    return;
  }
  switch (v.kind) {
    case JsonValue::Kind::String:
      out += "<|\"|>";
      out += v.str;
      out += "<|\"|>";
      break;
    case JsonValue::Kind::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Kind::Null:
      out += "null";
      break;
    case JsonValue::Kind::Number:
      out += v.dump();
      break;
    case JsonValue::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        format_gemma4_argument_impl(v.arr[i], escape_keys, out, depth + 1);
      }
      out.push_back(']');
      break;
    case JsonValue::Kind::Object: {
      out.push_back('{');
      const auto order = sorted_obj_indices(v);
      for (size_t i = 0; i < order.size(); ++i) {
        const auto& kv = v.obj[order[i]];
        if (i > 0) out.push_back(',');
        if (escape_keys) {
          out += "<|\"|>";
          out += kv.first;
          out += "<|\"|>";
        } else {
          out += kv.first;
        }
        out.push_back(':');
        format_gemma4_argument_impl(kv.second, escape_keys, out, depth + 1);
      }
      out.push_back('}');
      break;
    }
  }
}

std::string format_gemma4_argument(const JsonValue& v, bool escape_keys = true) {
  std::string out;
  format_gemma4_argument_impl(v, escape_keys, out, 0);
  return out;
}

void format_gemma4_parameters_impl(const JsonValue& properties, bool filter_keys, std::string& out, int depth) {
  if (!properties.is_object() || depth > 64) return;
  const auto order = sorted_obj_indices(properties);
  bool found_first = false;
  for (size_t idx : order) {
    const std::string& key = properties.obj[idx].first;
    const JsonValue& val = properties.obj[idx].second;
    if (filter_keys &&
        (key == "description" || key == "type" || key == "properties" || key == "required" || key == "nullable")) {
      continue;
    }
    if (!val.is_object()) continue;
    if (found_first) out.push_back(',');
    found_first = true;
    out += key;
    out += ":{";
    bool add_comma = false;
    if (const JsonValue* desc = val.find("description"); desc && desc->is_string() && !desc->str.empty()) {
      out += "description:<|\"|>" + desc->str + "<|\"|>";
      add_comma = true;
    }
    std::string type_upper;
    bool is_nullable = false;
    if (const JsonValue* nv = val.find("nullable"); nv && nv->is_bool() && nv->b) is_nullable = true;
    if (const JsonValue* tv = val.find("type")) {
      if (tv->is_string() && !tv->str.empty()) {
        type_upper = ascii_upper(tv->str);
      } else if (tv->is_array()) {
        for (const auto& elem : tv->arr) {
          if (!elem.is_string()) continue;
          const std::string u = ascii_upper(elem.str);
          if (u == "NULL") is_nullable = true;
          else if (type_upper.empty()) type_upper = u;
        }
      }
    }
    if (type_upper == "STRING") {
      if (const JsonValue* ev = val.find("enum"); ev && ev->is_array() && !ev->arr.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "enum:" + format_gemma4_argument(*ev, true);
      }
    } else if (type_upper == "ARRAY") {
      if (const JsonValue* iv = val.find("items"); iv && iv->is_object() && !iv->obj.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "items:{";
        const auto iorder = sorted_obj_indices(*iv);
        bool first_item = false;
        for (size_t iidx : iorder) {
          const std::string& ik = iv->obj[iidx].first;
          const JsonValue& ival = iv->obj[iidx].second;
          if (ival.is_null()) continue;
          if (first_item) out.push_back(',');
          first_item = true;
          if (ik == "properties") {
            out += "properties:{";
            if (ival.is_object()) format_gemma4_parameters_impl(ival, false, out, depth + 1);
            out.push_back('}');
          } else if (ik == "required" && ival.is_array()) {
            out += "required:[";
            for (size_t ri = 0; ri < ival.arr.size(); ++ri) {
              if (ri > 0) out.push_back(',');
              out += "<|\"|>" + ival.arr[ri].as_string() + "<|\"|>";
            }
            out.push_back(']');
          } else if (ik == "type") {
            if (ival.is_string()) {
              out += "type:<|\"|>" + ascii_upper(ival.str) + "<|\"|>";
            } else if (ival.is_array()) {
              out += "type:[";
              for (size_t ti = 0; ti < ival.arr.size(); ++ti) {
                if (ti > 0) out.push_back(',');
                out += "<|\"|>" + ascii_upper(ival.arr[ti].as_string()) + "<|\"|>";
              }
              out.push_back(']');
            } else {
              out += "type:" + format_gemma4_argument(ival, true);
            }
          } else {
            out += ik + ":" + format_gemma4_argument(ival, true);
          }
        }
        out.push_back('}');
      }
    }
    if (is_nullable) {
      if (add_comma) out.push_back(',');
      add_comma = true;
      out += "nullable:true";
    }
    if (type_upper == "OBJECT") {
      if (const JsonValue* pv = val.find("properties"); pv && pv->is_object()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "properties:{";
        format_gemma4_parameters_impl(*pv, false, out, depth + 1);
        out.push_back('}');
      } else {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "properties:{";
        format_gemma4_parameters_impl(val, true, out, depth + 1);
        out.push_back('}');
      }
      if (const JsonValue* rv = val.find("required"); rv && rv->is_array() && !rv->arr.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "required:[";
        for (size_t ri = 0; ri < rv->arr.size(); ++ri) {
          if (ri > 0) out.push_back(',');
          out += "<|\"|>" + rv->arr[ri].as_string() + "<|\"|>";
        }
        out.push_back(']');
      }
    }
    if (!type_upper.empty()) {
      if (add_comma) out.push_back(',');
      out += "type:<|\"|>" + type_upper + "<|\"|>";
    }
    out.push_back('}');
  }
}

std::string format_gemma4_function_declaration(const ToolDef& fn) {
  const std::string full_name = fn.namespace_name.empty() ? fn.name : (fn.namespace_name + "." + fn.name);
  std::string out;
  out += "declaration:" + full_name + "{description:<|\"|>" + fn.description + "<|\"|>";
  if (fn.parameters.is_object() && !fn.parameters.obj.empty()) {
    out += ",parameters:{";
    bool pfirst = false;
    if (const JsonValue* props = fn.parameters.find("properties"); props && props->is_object() && !props->obj.empty()) {
      out += "properties:{";
      format_gemma4_parameters_impl(*props, false, out, 0);
      out.push_back('}');
      pfirst = true;
    }
    if (const JsonValue* req = fn.parameters.find("required"); req && req->is_array() && !req->arr.empty()) {
      if (pfirst) out.push_back(',');
      out += "required:[";
      for (size_t i = 0; i < req->arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += "<|\"|>" + req->arr[i].as_string() + "<|\"|>";
      }
      out.push_back(']');
      pfirst = true;
    }
    std::string ptype = "OBJECT";
    if (const JsonValue* tv = fn.parameters.find("type"); tv && tv->is_string() && !tv->str.empty()) {
      ptype = ascii_upper(tv->str);
    }
    if (pfirst) out.push_back(',');
    out += "type:<|\"|>" + ptype + "<|\"|>}";
  }
  out.push_back('}');
  return "<|tool>" + std::string(trim_sv(out)) + "<tool|>";
}

std::string format_gemma4_tool_call(const ToolCall& tc) {
  std::string out = "<|tool_call>call:" + tc.name + "{";
  if (!tc.arguments.empty()) {
    bool emitted = false;
    try {
      const JsonValue parsed = JsonValue::parse(tc.arguments);
      if (parsed.is_object()) {
        const auto order = sorted_obj_indices(parsed);
        for (size_t i = 0; i < order.size(); ++i) {
          if (i > 0) out.push_back(',');
          const auto& kv = parsed.obj[order[i]];
          out += kv.first;
          out.push_back(':');
          format_gemma4_argument_impl(kv.second, /*escape_keys=*/false, out, 0);
        }
        emitted = true;
      }
    } catch (...) {}
    if (!emitted) out += tc.arguments;
  }
  out += "}<tool_call|>";
  return out;
}

std::string format_gemma4_tool_response_block(std::string_view tool_name, std::string_view content) {
  std::string out = "<|tool_response>response:";
  out.append(tool_name);
  out.push_back('{');
  const std::string_view tr = trim_sv(content);
  bool emitted_map = false;
  if (!tr.empty() && tr.front() == '{') {
    try {
      const JsonValue parsed = JsonValue::parse(tr);
      if (parsed.is_object()) {
        const auto order = sorted_obj_indices(parsed);
        for (size_t i = 0; i < order.size(); ++i) {
          if (i > 0) out.push_back(',');
          const auto& kv = parsed.obj[order[i]];
          out += kv.first;
          out.push_back(':');
          format_gemma4_argument_impl(kv.second, /*escape_keys=*/false, out, 0);
        }
        emitted_map = true;
      }
    } catch (...) {}
  }
  if (!emitted_map) {
    out += "value:<|\"|>";
    out += render_gemma4_text(content);
    out += "<|\"|>";
  }
  out += "}<tool_response|>";
  return out;
}

bool extract_one_json_tool_call(const JsonValue& obj, ToolCall& out_tc) {
  if (!obj.is_object()) return false;
  const JsonValue* fn = obj.find("function");
  const JsonValue* src = (fn && fn->is_object()) ? fn : &obj;
  const JsonValue* name_v = src->find("name");
  if (!name_v || !name_v->is_string() || name_v->str.empty()) return false;

  std::string args_str = "{}";
  const JsonValue* args_v = src->find("arguments");
  if (!args_v) args_v = src->find("parameters");
  if (args_v && !args_v->is_null()) {
    if (args_v->is_object()) {
      args_str = args_v->dump();
    } else if (args_v->is_string()) {
      const std::string_view tr = trim_sv(args_v->str);
      if (tr.empty()) {
        args_str = "{}";
      } else {
        try {
          const JsonValue parsed = JsonValue::parse(tr);
          if (parsed.is_object()) args_str = parsed.dump();
          else return false;
        } catch (...) {
          return false;
        }
      }
    } else {
      return false;
    }
  }
  out_tc = ToolCall{};
  out_tc.name = name_v->str;
  out_tc.arguments = std::move(args_str);
  return true;
}

class Gemma4CallParser {
 public:
  explicit Gemma4CallParser(std::string_view src) : s_(src) {}

  bool parse_call(ToolCall& out_tc) {
    skip_ws();
    if (!s_.substr(pos_).starts_with("call:")) return false;
    pos_ += 5;
    const size_t name_start = pos_;
    while (pos_ < s_.size() && s_[pos_] != '{' && !std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
    const std::string_view fn_name = trim_sv(s_.substr(name_start, pos_ - name_start));
    if (fn_name.empty()) return false;
    skip_ws();
    if (pos_ >= s_.size() || s_[pos_] != '{') return false;
    JsonValue args_obj;
    if (!parse_object(args_obj, 0)) return false;
    skip_ws();
    if (pos_ != s_.size()) return false;
    out_tc = ToolCall{};
    out_tc.name = std::string(fn_name);
    out_tc.arguments = args_obj.dump();
    return true;
  }

 private:
  static constexpr std::string_view kEscQuote = "<|\"|>";

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
      else break;
    }
  }

  static bool is_delim_or_ws(char c) {
    return c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' || c == '\r' || c == '\n';
  }

  bool parse_esc_string(std::string& out) {
    if (!s_.substr(pos_).starts_with(kEscQuote)) return false;
    pos_ += kEscQuote.size();
    const size_t close = s_.find(kEscQuote, pos_);
    if (close == std::string_view::npos) return false;
    out.assign(s_.substr(pos_, close - pos_));
    pos_ = close + kEscQuote.size();
    return true;
  }

  bool parse_json_string(std::string& out) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    const size_t start = pos_;
    ++pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '\\') {
        if (pos_ >= s_.size()) return false;
        ++pos_;
      } else if (c == '"') {
        try {
          const JsonValue v = JsonValue::parse(s_.substr(start, pos_ - start));
          if (!v.is_string()) return false;
          out = v.str;
          return true;
        } catch (...) {
          return false;
        }
      }
    }
    return false;
  }

  bool parse_key(std::string& out) {
    skip_ws();
    if (pos_ >= s_.size()) return false;
    if (s_.substr(pos_).starts_with(kEscQuote)) return parse_esc_string(out);
    if (s_[pos_] == '"') return parse_json_string(out);
    const size_t start = pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ':' || c == '{' || c == '}' || c == '[' || c == ']' || c == ',') break;
      ++pos_;
    }
    const std::string_view k = trim_sv(s_.substr(start, pos_ - start));
    if (k.empty()) return false;
    out.assign(k);
    return true;
  }

  bool parse_object(JsonValue& out, int depth) {
    if (depth > 128 || pos_ >= s_.size() || s_[pos_] != '{') return false;
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Object;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (pos_ < s_.size()) {
      std::string key;
      if (!parse_key(key)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return false;
      ++pos_;
      JsonValue val;
      if (!parse_value(val, depth + 1)) return false;
      out.obj.emplace_back(std::move(key), std::move(val));
      skip_ws();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == '}') {
        ++pos_;
        return true;
      }
      if (s_[pos_] != ',') return false;
      ++pos_;
      skip_ws();
    }
    return false;
  }

  bool parse_array(JsonValue& out, int depth) {
    if (depth > 128 || pos_ >= s_.size() || s_[pos_] != '[') return false;
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Array;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (pos_ < s_.size()) {
      JsonValue elem;
      if (!parse_value(elem, depth + 1)) return false;
      out.arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == ']') {
        ++pos_;
        return true;
      }
      if (s_[pos_] != ',') return false;
      ++pos_;
      skip_ws();
    }
    return false;
  }

  bool parse_value(JsonValue& out, int depth) {
    if (depth > 128) return false;
    skip_ws();
    if (pos_ >= s_.size()) return false;
    if (s_.substr(pos_).starts_with(kEscQuote)) {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_esc_string(out.str);
    }
    const char c = s_[pos_];
    if (c == '"') {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_json_string(out.str);
    }
    if (c == '{') return parse_object(out, depth);
    if (c == '[') return parse_array(out, depth);
    if (s_.substr(pos_).starts_with("true") &&
        (pos_ + 4 == s_.size() || is_delim_or_ws(s_[pos_ + 4]))) {
      pos_ += 4;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.b = true;
      return true;
    }
    if (s_.substr(pos_).starts_with("false") &&
        (pos_ + 5 == s_.size() || is_delim_or_ws(s_[pos_ + 5]))) {
      pos_ += 5;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.b = false;
      return true;
    }
    if (s_.substr(pos_).starts_with("null") &&
        (pos_ + 4 == s_.size() || is_delim_or_ws(s_[pos_ + 4]))) {
      pos_ += 4;
      out = JsonValue{};
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = pos_;
      while (pos_ < s_.size() && !is_delim_or_ws(s_[pos_])) ++pos_;
      return parse_strict_json_number_sv(s_.substr(start, pos_ - start), out);
    }
    return false;
  }

  std::string_view s_;
  size_t pos_ = 0;
};

}  // namespace

const JsonValue* JsonValue::find(std::string_view key) const {
  if (kind != Kind::Object) return nullptr;
  for (const auto& kv : obj) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

std::string JsonValue::as_string(std::string_view def) const {
  return (kind == Kind::String) ? str : std::string(def);
}

double JsonValue::as_double(double def) const {
  if (kind == Kind::Number) return is_int ? static_cast<double>(i64) : num;
  return def;
}

int64_t JsonValue::as_int64(int64_t def) const {
  if (kind == Kind::Number) return is_int ? i64 : static_cast<int64_t>(num);
  return def;
}

bool JsonValue::as_bool(bool def) const {
  return (kind == Kind::Bool) ? b : def;
}

std::string JsonValue::dump() const {
  std::string out;
  dump_json_impl(*this, out);
  return out;
}

JsonValue JsonValue::parse(std::string_view src) {
  return JsonDomParser(src).parse_root();
}

bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema) {
  if (has_json_schema) return false;
  std::string last_user;
  for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
    if (it->role == "user") {
      last_user = it->content;
      break;
    }
  }
  if (last_user.empty()) return true;

  const std::string low = ascii_lower(last_user);
  auto has = [&](std::string_view pat) -> bool {
    return low.find(pat) != std::string::npos;
  };

  // Narrow direct raw/structured/no-preamble cues so general coding & Q&A questions still think properly.
  static constexpr std::string_view kDirectCues[] = {
      "output only", "emit only", "return only", "print only", "only the numbers",
      "only python", "only code", "only json", "only a json", "json only",
      "no other text", "no markdown", "no explanation", "without explanation",
      "no comments", "csv only", "yaml only", "sql only", "count from ",
      // Korean direct raw/code/structured/JSON output cues (UTF-8)
      "\xeb\xa7\x8c \xec\xb6\x9c\xeb\xa0\xa5",                         // 만 출력
      "\xeb\xa7\x8c \xec\x9e\x91\xec\x84\xb1",                         // 만 작성
      "\xeb\xa7\x8c \xeb\xb0\x98\xed\x99\x98",                         // 만 반환
      "\xec\xbd\x94\xeb\x93\x9c\xeb\xa7\x8c",                          // 코드만
      "\xec\x88\xab\xec\x9e\x90\xeb\xa7\x8c",                          // 숫자만
      "\xeb\xb0\xb0\xec\x97\xb4\xeb\xa7\x8c",                          // 배열만
      "\xec\x84\xa4\xeb\xaa\x85 \xec\x97\x86\xec\x9d\xb4",             // 설명 없이
      "\xec\x84\xa4\xeb\xaa\x85\xec\x97\x86\xec\x9d\xb4",              // 설명없이
      "\xeb\xa7\x88\xed\x81\xac\xeb\x8b\xa4\xec\x9a\xb4 \xec\xbd\x94\xeb\x93\x9c \xeb\xb8\x94\xeb\xa1\x9d \xec\x97\x86\xec\x9d\xb4",  // 마크다운 코드 블록 없이
      "\xec\xa0\x88\xeb\x8c\x80 \xec\x93\xb0\xec\xa7\x80",             // 절대 쓰지
  };
  for (std::string_view cue : kDirectCues) {
    if (has(cue)) return false;
  }
  // Korean numeric enumeration ("1부터 200까지 출력/나열/숫자") without catching travel/time questions.
  if (has("\xeb\xb6\x80\xed\x84\xb0 ") && has("\xea\xb9\x8c\xec\xa7\x80") &&
      (has("\xec\xb6\x9c\xeb\xa0\xa5") || has("\xeb\x82\x98\xec\x97\xb4") || has("\xec\x88\xab\xec\x9e\x90"))) {
    return false;
  }
  return true;
}

model::ChatTemplateKind resolve_chat_template(model::Family family, model::ChatTemplateKind hint) {
  if (hint != model::ChatTemplateKind::Auto) return hint;
  switch (family) {
    case model::Family::MuseGlimmer: return model::ChatTemplateKind::MuseGlimmer;
    case model::Family::Gemma4:      return model::ChatTemplateKind::Gemma4;
    case model::Family::Gemma2:
    case model::Family::Gemma3:      return model::ChatTemplateKind::Gemma23;
    case model::Family::Llama:       return model::ChatTemplateKind::Llama3;
    case model::Family::Mistral:     return model::ChatTemplateKind::MistralInst;
    case model::Family::Phi:         return model::ChatTemplateKind::Phi3;
    case model::Family::DeepSeek:    return model::ChatTemplateKind::DeepSeek;
    case model::Family::Qwen:
    case model::Family::GenericDense:
    default:                         return model::ChatTemplateKind::ChatML;
  }
}

std::vector<int32_t> collect_model_extra_eos(const model::DenseModelSpec& spec, const tok::Tokenizer& tok) {
  std::vector<int32_t> out;
  const int32_t muse_eom = (spec.family == model::Family::MuseGlimmer) ? tok.find_token_id("<|eom|>") : -1;
  const int32_t muse_start = (spec.family == model::Family::MuseGlimmer) ? tok.find_token_id("<|start|>") : -1;
  const int32_t muse_msg = (spec.family == model::Family::MuseGlimmer) ? tok.find_token_id("<|message|>") : -1;
  const int32_t gemma4_chan = (spec.family == model::Family::Gemma4) ? tok.find_token_id("<channel|>") : -1;

  auto add_id = [&](int32_t id) {
    if (id < 0 || id >= tok.vocab_size()) return;
    if (id == muse_eom || id == muse_start || id == muse_msg || id == gemma4_chan) return;
    if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
  };
  auto add_tok = [&](std::string_view s) {
    if (!s.empty()) add_id(tok.find_token_id(s));
  };

  for (int32_t id : spec.extra_eos_token_ids) add_id(id);
  if (!spec.extra_eos_token_str.empty()) add_tok(spec.extra_eos_token_str);

  const auto tpl = resolve_chat_template(spec.family, spec.chat_template_hint);
  switch (tpl) {
    case model::ChatTemplateKind::MuseGlimmer:
      add_tok("<|eot|>");
      break;
    case model::ChatTemplateKind::Gemma4:
      add_tok("<turn|>");
      break;
    case model::ChatTemplateKind::Gemma23:
      add_tok("<end_of_turn>");
      break;
    case model::ChatTemplateKind::Llama3:
      add_tok("<|eot_id|>");
      add_tok("<|eom_id|>");
      add_tok("<|end_of_text|>");
      break;
    case model::ChatTemplateKind::ChatML:
      add_tok("<|im_end|>");
      add_tok("<|endoftext|>");
      break;
    case model::ChatTemplateKind::MistralInst:
      add_tok("</s>");
      add_tok("<|im_end|>");
      break;
    case model::ChatTemplateKind::Phi3:
      add_tok("<|end|>");
      add_tok("<|endoftext|>");
      add_tok("<|im_end|>");
      break;
    case model::ChatTemplateKind::DeepSeek:
      add_tok("<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>");
      add_tok("<|EOT|>");
      add_tok("</s>");
      break;
    case model::ChatTemplateKind::Exaone:
      add_tok("[|endofturn|]");
      break;
    default:
      break;
  }

  // For truly generic models with no explicit template hint, also probe standard exact special stop tokens.
  if (spec.family == model::Family::GenericDense && spec.chat_template_hint == model::ChatTemplateKind::Auto) {
    for (std::string_view s : {"<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>",
                               "<end_of_turn>", "<turn|>", "<|eot|>",
                               "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
                               "[|endofturn|]", "</s>"}) {
      add_tok(s);
    }
  }
  return out;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 const ChatFormatOptions& opts,
                                 MuseInitialChannel* out_muse_channel,
                                 bool* out_gemma4_in_thought) {
  std::string out;
  bool enable_thinking = opts.enable_thinking;
  const std::string_view reasoning_effort = opts.reasoning_effort;
  const bool tools_active = (!opts.tools.empty() && opts.tool_choice != ToolChoiceMode::None);
  const model::ChatTemplateKind tpl = resolve_chat_template(family, opts.template_hint);
  const bool continue_final =
      !messages.empty() &&
      (messages.back().role == "assistant" || messages.back().role == "model") &&
      messages.back().tool_calls.empty();
  if (out_gemma4_in_thought) {
    *out_gemma4_in_thought = (tpl == model::ChatTemplateKind::Gemma4) && enable_thinking && !continue_final;
  }

  if (tpl == model::ChatTemplateKind::MuseGlimmer) {
    size_t idx = 0;
    std::string sys_instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
      sys_instructions = escape_muse_text(messages[0].content);
      sys_instructions = replace_all(sys_instructions, "Reasoning effort", "Reasoning strength");
      sys_instructions = replace_all(sys_instructions, "Reasoning Effort", "Reasoning Strength");
      sys_instructions = replace_all(sys_instructions, "reasoning effort", "reasoning strength");
      sys_instructions = replace_all(sys_instructions, "REASONING EFFORT", "REASONING STRENGTH");
      idx = 1;
    }

    const char* strength = tools_active ? "32" : "8";
    if (reasoning_effort == "xhigh") strength = "512";
    else if (reasoning_effort == "high") strength = "256";
    else if (reasoning_effort == "medium") strength = "32";
    else if (reasoning_effort == "low") strength = "8";
    else if (reasoning_effort == "none" || reasoning_effort == "off") {
      strength = "8";
      enable_thinking = false;
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!sys_instructions.empty()) {
      sys_parts.push_back(sys_instructions);
    }
    if (tools_active) {
      sys_parts.push_back(render_muse_tool_defs(opts.tools, opts.parallel_tool_calls));
      if (opts.tool_choice == ToolChoiceMode::Required) {
        sys_parts.push_back("You must call at least one of the available tools to answer the user's request.");
      } else if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
        sys_parts.push_back("You must invoke the function `" + escape_muse_header(opts.forced_tool_name) + "` to answer the user's request.");
      }
    }
    if (!opts.response_schema_json.empty()) {
      sys_parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " +
                          escape_muse_text(opts.response_schema_json));
    }
    if (ascii_lower(sys_instructions).find("reasoning strength:") == std::string::npos) {
      sys_parts.push_back(std::string("Reasoning strength: ") + strength + ".");
    }
    sys_parts.push_back(render_muse_valid_recipients(tools_active ? opts.tools : std::vector<ToolDef>{}));

    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
      if (i > 0) out += "\n\n";
      out += sys_parts[i];
    }
    out += "<|eot|>";

    for (; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      const bool is_last_msg = (idx + 1 == messages.size());
      const bool same_next_role = (!is_last_msg && messages[idx + 1].role == m.role);
      const char* end_token = same_next_role ? "<|eom|>" : "<|eot|>";

      if (m.role == "system" || m.role == "developer") {
        out += "<|start|>system<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else if (m.role == "user") {
        out += "<|start|>user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else if (m.role == "tool") {
        std::string tname = m.name;
        if (tname.empty() && !m.tool_call_id.empty()) {
          for (const auto& prev : messages) {
            for (const auto& tc : prev.tool_calls) {
              if (tc.id == m.tool_call_id) {
                tname = tc.name;
                break;
              }
            }
            if (!tname.empty()) break;
          }
          if (tname.empty()) tname = m.tool_call_id;
        }
        if (tname.empty()) tname = "tool";
        out += "<|start|>tool " + escape_muse_header(tname) + "<|message|><tool_output name=\"" +
               escape_muse_attr(tname) + "\">\n" + escape_muse_text(m.content) + "\n</tool_output><|eot|>";
      } else if (m.role == "assistant" || m.role == "model") {
        if (!m.reasoning_content.empty()) {
          out += "<|start|>assistant to=self<|message|>" + escape_muse_text(m.reasoning_content) + "<|eom|>";
        }
        if (!m.tool_calls.empty()) {
          if (!m.content.empty()) {
            out += "<|start|>assistant to=commentary<|message|>" + escape_muse_text(m.content) + "<|eom|>";
          }
          for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
            const auto& tc = m.tool_calls[ti];
            out += "<|start|>assistant to=" + escape_muse_header(tc.name) + "<|message|>";
            out += render_muse_atem_call(tc);
            out += (ti + 1 == m.tool_calls.size()) ? end_token : "<|eom|>";
          }
        } else if (!m.content.empty() || m.reasoning_content.empty()) {
          out += "<|start|>assistant to=user<|message|>" + escape_muse_text(m.content);
          if (!(is_last_msg && continue_final)) out += "<|eot|>";
        }
      } else {
        out += "<|start|>user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      }
    }

    if (continue_final) {
      if (out_muse_channel) *out_muse_channel = MuseInitialChannel::User;
      return out;
    }

    // Generation prompt:
    // - When tools are active: NEVER force `to=user`! Match official `chat_template.jinja` (`<|start|>assistant`)
    //   or force `to=<tool_name><|message|>` when `tool_choice` forces a specific function without thinking.
    // - When no tools are active: use `to=user<|message|>` for JSON schema / no-thinking, or `to=self<|message|>` for thinking.
    if (tools_active) {
      if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty() && !enable_thinking) {
        out += "<|start|>assistant to=" + escape_muse_header(opts.forced_tool_name) + "<|message|>";
        if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Tool;
      } else {
        out += "<|start|>assistant";
        if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Header;
      }
    } else if (enable_thinking) {
      out += "<|start|>assistant to=self<|message|>";
      if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Self;
    } else {
      out += "<|start|>assistant to=user<|message|>";
      if (out_muse_channel) *out_muse_channel = MuseInitialChannel::User;
    }
    return out;
  }

  if (out_muse_channel) *out_muse_channel = MuseInitialChannel::User;

  // Native Google Gemma 4 tool-calling format when tools are active (preserves non-tool prefix exactness below!).
  if (tpl == model::ChatTemplateKind::Gemma4 && tools_active) {
    const bool has_leading_sys =
        !messages.empty() && (messages[0].role == "system" || messages[0].role == "developer");
    const size_t start_idx = has_leading_sys ? 1 : 0;

    out += "<|turn>system\n";
    if (enable_thinking) out += "<|think|>\n";
    std::string sys_text = has_leading_sys ? std::string(trim_sv(render_gemma4_text(messages[0].content))) : std::string{};
    auto append_sys_line = [&](std::string_view line) {
      if (line.empty()) return;
      if (!sys_text.empty()) sys_text += "\n";
      sys_text.append(line);
    };
    if (opts.tool_choice == ToolChoiceMode::Required) {
      append_sys_line("You must call at least one of the declared tools. Respond ONLY with a valid JSON object of the form {\"name\": \"<tool_name>\", \"arguments\": {<parameters>}}.");
    } else if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
      append_sys_line("You must invoke the function " + opts.forced_tool_name +
                      ". Respond ONLY with a valid JSON object matching its parameters schema.");
    }
    if (!opts.parallel_tool_calls) {
      append_sys_line("Call at most one tool in this turn.");
    }
    if (!opts.response_schema_json.empty()) {
      append_sys_line("Your response must strictly adhere to the following JSON schema: " + opts.response_schema_json);
    }
    out += sys_text;
    for (const auto& t : opts.tools) {
      out += format_gemma4_function_declaration(t);
    }
    out += "<turn|>\n";

    std::vector<bool> consumed(messages.size(), false);
    for (size_t i = start_idx; i < messages.size(); ++i) {
      if (consumed[i]) continue;
      const auto& m = messages[i];
      if (m.role == "tool") {
        const std::string tname = resolve_tool_name_from_history(m, messages);
        out += "<|turn>model\n" + format_gemma4_tool_response_block(tname, m.content) + "<turn|>\n";
        continue;
      }
      const bool is_model = (m.role == "assistant" || m.role == "model");
      const bool is_last_cont = (i + 1 == messages.size() && continue_final);
      const std::string role_tag = is_model ? "model" : ((m.role == "developer") ? "system" : m.role);
      out += "<|turn>" + role_tag + "\n";
      if (is_model && !m.reasoning_content.empty()) {
        out += "<|channel>thought\n" + m.reasoning_content + "<channel|>";
      }
      for (const auto& tc : m.tool_calls) {
        out += format_gemma4_tool_call(tc);
      }
      if (!m.tool_calls.empty()) {
        for (size_t k = i + 1; k < messages.size() && messages[k].role == "tool"; ++k) {
          const auto& follow = messages[k];
          std::string tname = follow.name;
          if (!follow.tool_call_id.empty()) {
            for (const auto& tc : m.tool_calls) {
              if (tc.id == follow.tool_call_id && !tc.name.empty()) { tname = tc.name; break; }
            }
          }
          if (tname.empty()) tname = resolve_tool_name_from_history(follow, messages);
          out += format_gemma4_tool_response_block(tname, follow.content);
          consumed[k] = true;
        }
      }
      std::string rendered = render_gemma4_text(m.content);
      if (is_model) rendered = strip_gemma4_thinking(rendered);
      out += rendered;
      if (!is_last_cont) out += "<turn|>\n";
    }
    if (!continue_final) {
      out += enable_thinking ? "<|turn>model\n<|channel>thought\n"
                             : "<|turn>model\n<|channel>thought\n<channel|>";
    }
    return out;
  }

  // For non-Muse models, inject tool schemas / structured JSON instructions cleanly into messages when active.
  std::vector<ChatMessage> eff_messages = messages;
  if (tools_active || !opts.response_schema_json.empty()) {
    std::string extra_sys;
    if (tools_active) {
      if (opts.tool_choice == ToolChoiceMode::Auto) {
        extra_sys += render_hermes_tool_defs(opts.tools, opts.tool_choice, opts.forced_tool_name, opts.parallel_tool_calls);
        extra_sys += "\n";
      } else {
        extra_sys += "You have access to the following tools (JSON Schema):\n";
        for (const auto& t : opts.tools) {
          const std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "." + t.name);
          extra_sys += "- " + full_name;
          if (!t.description.empty()) extra_sys += ": " + t.description;
          extra_sys += "\n  parameters: ";
          if (t.parameters.is_object() && !t.parameters.obj.empty()) {
            extra_sys += t.parameters.dump();
          } else {
            extra_sys += "{\"type\":\"object\",\"properties\":{}}";
          }
          extra_sys += "\n";
        }
        if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
          extra_sys += "You MUST call the function `" + opts.forced_tool_name +
                       "`. Respond ONLY with a valid JSON object matching its parameters schema.\n";
        } else if (opts.tool_choice == ToolChoiceMode::Required) {
          extra_sys += "You MUST invoke one of the available tools. Respond ONLY with a valid JSON object "
                       "of the form {\"name\": \"<tool_name>\", \"arguments\": {<parameters>}}.\n";
        }
      }
    }
    if (!opts.response_schema_json.empty()) {
      extra_sys += "In your final response to the user, output valid JSON adhering to this JSON Schema: " +
                   opts.response_schema_json + "\n";
    }
    if (!eff_messages.empty() && (eff_messages[0].role == "system" || eff_messages[0].role == "developer")) {
      if (!eff_messages[0].content.empty()) eff_messages[0].content += "\n\n";
      eff_messages[0].content += extra_sys;
    } else {
      ChatMessage sys_msg;
      sys_msg.role = "system";
      sys_msg.content = std::move(extra_sys);
      eff_messages.insert(eff_messages.begin(), std::move(sys_msg));
    }
  }
  for (auto& m : eff_messages) {
    if (m.role == "tool") {
      std::string tlabel = resolve_tool_name_from_history(m, messages);
      m.role = "user";
      m.content = "<tool_response name=\"" + tlabel + "\">\n" + m.content + "\n</tool_response>";
    } else if ((m.role == "assistant" || m.role == "model") && !m.tool_calls.empty()) {
      for (const auto& tc : m.tool_calls) {
        if (!m.content.empty()) m.content += "\n";
        m.content += render_hermes_tool_call(tc);
      }
    }
  }

  if (tpl == model::ChatTemplateKind::Gemma4) {
    for (size_t i = 0; i < eff_messages.size(); ++i) {
      const auto& m = eff_messages[i];
      const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
      if (m.role == "system" || m.role == "developer") {
        out += "<|turn>system\n";
        out += render_gemma4_text(m.content);
        out += "<turn|>\n";
      } else if (m.role == "assistant" || m.role == "model") {
        out += "<|turn>model\n<|channel>thought\n";
        out += m.reasoning_content;
        out += "<channel|>";
        out += render_gemma4_text(m.content);
        if (!is_last_cont) out += "<turn|>\n";
      } else {
        out += "<|turn>user\n";
        out += render_gemma4_text(m.content);
        out += "<turn|>\n";
      }
    }
    if (!continue_final) {
      out += enable_thinking ? "<|turn>model\n<|channel>thought\n"
                             : "<|turn>model\n<|channel>thought\n<channel|>";
    }
    return out;
  }

  if (tpl == model::ChatTemplateKind::Gemma23) {
    std::string pending_sys;
    for (size_t i = 0; i < eff_messages.size(); ++i) {
      const auto& m = eff_messages[i];
      const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += "<start_of_turn>model\n";
        out += m.content;
        if (!is_last_cont) out += "<end_of_turn>\n";
      } else {
        out += "<start_of_turn>user\n";
        if (!pending_sys.empty()) {
          out += pending_sys;
          out += "\n\n";
          pending_sys.clear();
        }
        out += m.content;
        out += "<end_of_turn>\n";
      }
    }
    if (!pending_sys.empty()) {
      out += "<start_of_turn>user\n" + pending_sys + "<end_of_turn>\n";
    }
    if (!continue_final) out += "<start_of_turn>model\n";
    return out;
  }

  if (tpl == model::ChatTemplateKind::Llama3) {
    for (size_t i = 0; i < eff_messages.size(); ++i) {
      const auto& m = eff_messages[i];
      const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
      const std::string role = (m.role == "developer") ? "system" : m.role;
      out += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + m.content;
      if (!is_last_cont) out += "<|eot_id|>";
    }
    if (!continue_final) out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return out;
  }

  if (tpl == model::ChatTemplateKind::MistralInst) {
    std::string pending_sys;
    for (size_t i = 0; i < eff_messages.size(); ++i) {
      const auto& m = eff_messages[i];
      const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += m.content;
        if (!is_last_cont) out += "</s>";
      } else {
        out += "[INST] ";
        if (!pending_sys.empty()) {
          out += pending_sys;
          out += "\n\n";
          pending_sys.clear();
        }
        out += m.content;
        out += " [/INST]";
      }
    }
    if (!pending_sys.empty()) {
      out += "[INST] " + pending_sys + " [/INST]";
    }
    return out;
  }

  if (tpl == model::ChatTemplateKind::Phi3) {
    for (size_t i = 0; i < eff_messages.size(); ++i) {
      const auto& m = eff_messages[i];
      const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
      const std::string role = (m.role == "developer") ? "system"
                                                       : ((m.role == "model") ? "assistant" : m.role);
      out += "<|" + role + "|>\n" + m.content;
      if (!is_last_cont) out += "<|end|>\n";
    }
    if (!continue_final) out += "<|assistant|>\n";
    return out;
  }

  if (tpl == model::ChatTemplateKind::DeepSeek) {
    std::string sys_prefix;
    static constexpr std::string_view kDsUser = "<\xef\xbd\x9c" "User\xef\xbd\x9c>";
    static constexpr std::string_view kDsAsst = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";
    static constexpr std::string_view kDsEos  = "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
    for (size_t i = 0; i < eff_messages.size(); ++i) {
      const auto& m = eff_messages[i];
      const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
      if (m.role == "system" || m.role == "developer") {
        if (!sys_prefix.empty()) sys_prefix += "\n\n";
        sys_prefix += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += kDsAsst;
        if (!m.reasoning_content.empty()) {
          out += "<think>\n" + m.reasoning_content + "\n</think>\n";
        }
        out += m.content;
        if (!is_last_cont) out += kDsEos;
      } else {
        if (!sys_prefix.empty()) {
          out += sys_prefix;
          out += "\n\n";
          sys_prefix.clear();
        }
        out += kDsUser;
        out += m.content;
      }
    }
    if (!sys_prefix.empty()) out += sys_prefix + "\n\n";
    if (!continue_final) out += kDsAsst;
    return out;
  }

  if (tpl == model::ChatTemplateKind::Exaone) {
    for (size_t i = 0; i < eff_messages.size(); ++i) {
      const auto& m = eff_messages[i];
      const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
      const std::string role = (m.role == "developer") ? "system"
                                                       : ((m.role == "model") ? "assistant" : m.role);
      out += "[|" + role + "|]" + m.content;
      if (!is_last_cont) out += "[|endofturn|]\n";
    }
    if (!continue_final) out += "[|assistant|]";
    return out;
  }

  // Qwen / ChatML / Generic default:
  for (size_t i = 0; i < eff_messages.size(); ++i) {
    const auto& m = eff_messages[i];
    const bool is_last_cont = (i + 1 == eff_messages.size() && continue_final);
    const std::string role = (m.role == "developer") ? "system" : m.role;
    out += "<|im_start|>" + role + "\n" + m.content;
    if (!is_last_cont) out += "<|im_end|>\n";
  }
  if (!continue_final) {
    out += (family == model::Family::Qwen && !enable_thinking)
               ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
               : "<|im_start|>assistant\n";
  }
  return out;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking,
                                 std::string_view reasoning_effort) {
  ChatFormatOptions opts;
  opts.enable_thinking = enable_thinking;
  opts.reasoning_effort = std::string(reasoning_effort);
  return format_chat_messages(family, messages, opts, nullptr);
}

std::vector<ToolCall> parse_atem_function_calls(std::string_view text,
                                                const std::vector<ToolDef>& tools,
                                                std::string_view fallback_tool_name) {
  std::vector<ToolCall> calls;
  size_t pos = 0;
  static constexpr std::string_view kInvOpen = "<atem:invoke";
  static constexpr std::string_view kInvClose = "</atem:invoke>";
  static constexpr std::string_view kParamOpen = "<atem:parameter";
  static constexpr std::string_view kParamClose = "</atem:parameter>";

  while (pos < text.size()) {
    const size_t inv_pos = text.find(kInvOpen, pos);
    if (inv_pos == std::string_view::npos) break;
    const size_t tag_end = text.find('>', inv_pos + kInvOpen.size());
    if (tag_end == std::string_view::npos) break;

    const std::string_view inv_attrs = text.substr(inv_pos + kInvOpen.size(), tag_end - (inv_pos + kInvOpen.size()));
    std::string fn_name;
    (void)extract_attr_value(inv_attrs, "name", fn_name);
    if (fn_name.empty()) fn_name = std::string(fallback_tool_name);

    const bool self_closing = (tag_end > inv_pos && text[tag_end - 1] == '/');
    size_t body_end = tag_end + 1;
    std::string_view body;
    if (!self_closing) {
      const size_t close_pos = text.find(kInvClose, tag_end + 1);
      if (close_pos == std::string_view::npos) {
        // Incomplete/truncated `<atem:invoke>` (e.g. hit `max_tokens`): never fabricate a partial tool call!
        break;
      }
      body = text.substr(tag_end + 1, close_pos - (tag_end + 1));
      body_end = close_pos + kInvClose.size();
    }

    const ToolDef* tdef = find_tool_def(tools, fn_name);
    const JsonValue* props_obj = (tdef && tdef->parameters.is_object()) ? tdef->parameters.find("properties") : nullptr;

    JsonValue args_obj;
    args_obj.kind = JsonValue::Kind::Object;

    size_t ppos = 0;
    bool invoke_truncated = false;
    while (ppos < body.size()) {
      const size_t p_open = body.find(kParamOpen, ppos);
      if (p_open == std::string_view::npos) break;
      const size_t p_gt = body.find('>', p_open + kParamOpen.size());
      if (p_gt == std::string_view::npos) {
        invoke_truncated = true;
        break;
      }

      const std::string_view p_attrs = body.substr(p_open + kParamOpen.size(), p_gt - (p_open + kParamOpen.size()));
      std::string pname;
      (void)extract_attr_value(p_attrs, "name", pname);

      const bool p_self_closing = (p_gt > p_open && body[p_gt - 1] == '/');
      std::string_view raw_val;
      if (p_self_closing) {
        ppos = p_gt + 1;
      } else {
        const size_t p_close = body.find(kParamClose, p_gt + 1);
        if (p_close == std::string_view::npos) {
          invoke_truncated = true;
          break;
        }
        raw_val = body.substr(p_gt + 1, p_close - (p_gt + 1));
        ppos = p_close + kParamClose.size();
      }
      if (!pname.empty()) {
        const JsonValue* pschema = (props_obj && props_obj->is_object()) ? props_obj->find(pname) : nullptr;
        args_obj.obj.emplace_back(std::move(pname), coerce_atem_param_value(raw_val, pschema));
      }
    }

    if (!invoke_truncated && !fn_name.empty()) {
      ToolCall tc;
      tc.name = std::move(fn_name);
      tc.arguments = args_obj.dump();
      calls.push_back(std::move(tc));
    }
    pos = body_end;
  }

  // Fallback for fine-tuned / uncensored variants that emit raw JSON arguments inside `to=<tool_name>`.
  if (calls.empty() && !fallback_tool_name.empty()) {
    const std::string_view tr = trim_sv(text);
    if (!tr.empty() && tr.front() == '{') {
      try {
        const JsonValue parsed = JsonValue::parse(tr);
        if (parsed.is_object()) {
          ToolCall tc;
          tc.name = std::string(fallback_tool_name);
          tc.arguments = parsed.dump();
          calls.push_back(std::move(tc));
        }
      } catch (...) {}
    }
  }

  return calls;
}

std::string build_constrained_tool_schema(const std::vector<ToolDef>& tools,
                                          ToolChoiceMode choice,
                                          std::string_view forced_tool_name) {
  if (tools.empty() || choice == ToolChoiceMode::Auto || choice == ToolChoiceMode::None) {
    return {};
  }
  auto tool_params_json = [](const ToolDef& t) -> std::string {
    if (t.parameters.is_object() && !t.parameters.obj.empty()) {
      if (t.parameters.find("properties") != nullptr &&
          t.parameters.find("additionalProperties") == nullptr) {
        JsonValue pcopy = t.parameters;
        JsonValue f;
        f.kind = JsonValue::Kind::Bool;
        f.b = false;
        pcopy.obj.emplace_back("additionalProperties", std::move(f));
        return pcopy.dump();
      }
      return t.parameters.dump();
    }
    return R"({"type":"object","properties":{},"additionalProperties":false})";
  };

  if (choice == ToolChoiceMode::Named) {
    const ToolDef* td = find_tool_def(tools, forced_tool_name);
    if (!td) return {};
    return tool_params_json(*td);
  }

  // ToolChoiceMode::Required: union over all declared tools `{name: const, arguments: <params>}`
  auto make_branch = [&](const ToolDef& t) -> std::string {
    const std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "." + t.name);
    return "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":" + json_quote(full_name) +
           "},\"arguments\":" + tool_params_json(t) +
           "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}";
  };
  if (tools.size() == 1) {
    return make_branch(tools[0]);
  }
  std::string out = "{\"oneOf\":[";
  for (size_t i = 0; i < tools.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += make_branch(tools[i]);
  }
  out += "]}";
  return out;
}

std::vector<ToolCall> parse_generic_tool_calls(std::string_view text,
                                               const std::vector<ToolDef>& tools,
                                               ToolChoiceMode choice,
                                               std::string_view forced_tool_name) {
  std::vector<ToolCall> calls;
  if (tools.empty() || choice == ToolChoiceMode::None) return calls;

  auto try_push_json_obj = [&](const JsonValue& obj, bool allow_raw_named) {
    if (!obj.is_object()) return;
    const JsonValue* fn_obj = obj.find("function");
    const JsonValue* src = (fn_obj && fn_obj->is_object()) ? fn_obj : &obj;
    const JsonValue* name_v = src->find("name");
    const JsonValue* args_v = src->find("arguments");
    if (name_v && name_v->is_string() && !name_v->str.empty() &&
        is_tool_call_permitted(name_v->str, tools, true, choice, forced_tool_name)) {
      ToolCall tc;
      tc.name = name_v->str;
      if (!args_v || args_v->is_null()) {
        tc.arguments = "{}";
      } else if (args_v->is_string()) {
        tc.arguments = args_v->str;
      } else {
        tc.arguments = args_v->dump();
      }
      calls.push_back(std::move(tc));
      return;
    }
    if (allow_raw_named && choice == ToolChoiceMode::Named && !forced_tool_name.empty() &&
        is_tool_call_permitted(forced_tool_name, tools, true, choice, forced_tool_name)) {
      ToolCall tc;
      tc.name = std::string(forced_tool_name);
      tc.arguments = obj.dump();
      calls.push_back(std::move(tc));
    }
  };

  // 1) Parse explicit `<tool_call>...</tool_call>` blocks
  static constexpr std::string_view kTcOpen = "<tool_call>";
  static constexpr std::string_view kTcClose = "</tool_call>";
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t o = text.find(kTcOpen, pos);
    if (o == std::string_view::npos) break;
    const size_t c = text.find(kTcClose, o + kTcOpen.size());
    if (c == std::string_view::npos) break;
    const std::string_view inner = trim_sv(text.substr(o + kTcOpen.size(), c - (o + kTcOpen.size())));
    try {
      const JsonValue v = JsonValue::parse(inner);
      if (v.is_object()) {
        try_push_json_obj(v, /*allow_raw_named=*/false);
      } else if (v.is_array()) {
        for (const auto& elem : v.arr) try_push_json_obj(elem, /*allow_raw_named=*/false);
      }
    } catch (...) {}
    pos = c + kTcClose.size();
  }
  if (!calls.empty()) return calls;

  // 2) Forced `Named` or `Required` raw JSON response (with optional markdown fence strip)
  std::string_view tr = trim_sv(text);
  if (tr.starts_with("```")) {
    const size_t nl = tr.find('\n');
    if (nl != std::string_view::npos) {
      tr.remove_prefix(nl + 1);
      if (const size_t endf = tr.rfind("```"); endf != std::string_view::npos) {
        tr = trim_sv(tr.substr(0, endf));
      }
    }
  }
  if (!tr.empty() && (tr.front() == '{' || tr.front() == '[')) {
    try {
      const JsonValue v = JsonValue::parse(tr);
      if (v.is_object()) {
        try_push_json_obj(v, /*allow_raw_named=*/(choice == ToolChoiceMode::Named));
      } else if (v.is_array()) {
        for (const auto& elem : v.arr) try_push_json_obj(elem, /*allow_raw_named=*/false);
      }
    } catch (...) {}
  }
  return calls;
}

MuseOutputStreamParser::MuseOutputStreamParser(const tok::Tokenizer& tok,
                                               int32_t start_tok_id,
                                               int32_t eom_tok_id,
                                               int32_t msg_tok_id,
                                               MuseInitialChannel init_channel,
                                               std::string init_tool_name,
                                               std::vector<ToolDef> tools,
                                               bool tools_enabled,
                                               ToolChoiceMode tool_choice,
                                               std::string forced_tool_name,
                                               bool parallel_tool_calls)
    : tok_(tok),
      dec_(tok),
      start_tok_id_(start_tok_id),
      eom_tok_id_(eom_tok_id),
      msg_tok_id_(msg_tok_id),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      tool_name_(std::move(init_tool_name)) {
  switch (init_channel) {
    case MuseInitialChannel::Header: mode_ = Mode::Header; break;
    case MuseInitialChannel::Self:   mode_ = Mode::BodySelf; break;
    case MuseInitialChannel::User:   mode_ = Mode::BodyUser; break;
    case MuseInitialChannel::Tool:   mode_ = tools_enabled_ ? Mode::BodyTool : Mode::Discard; break;
  }
}

void MuseOutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void MuseOutputStreamParser::apply_header(std::string_view hdr) {
  std::string_view recipient;
  const size_t to_pos = hdr.find("to=");
  if (to_pos != std::string_view::npos) {
    recipient = trim_sv(hdr.substr(to_pos + 3));
    // Stop at first whitespace if trailing tokens exist.
    size_t sp = 0;
    while (sp < recipient.size() && !std::isspace(static_cast<unsigned char>(recipient[sp]))) ++sp;
    recipient = recipient.substr(0, sp);
  }
  tool_name_.clear();
  tool_body_.clear();
  reasoning_seg_started_ = false;
  content_seg_started_ = false;

  if (recipient == "self" || recipient == "thought" || recipient == "thinking") {
    mode_ = Mode::BodySelf;
  } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
    mode_ = Mode::BodyUser;
  } else if (tools_enabled_) {
    mode_ = Mode::BodyTool;
    tool_name_ = std::string(recipient);
  } else {
    // Tools are disabled (`tool_choice: "none"` or no tools): silently discard until next segment boundary
    // so raw ATEM XML leaks into NEITHER `content_delta` NOR `reasoning_delta` NOR `tool_calls`.
    mode_ = Mode::Discard;
  }
}

void MuseOutputStreamParser::emit_user_text(std::string_view text, MuseParsedChunk& out, bool final_flush) {
  auto append_content = [&](std::string_view s) {
    if (s.empty()) return;
    if (!content_seg_started_ && has_emitted_content_) {
      out.content_delta += "\n";
    }
    out.content_delta.append(s);
    has_emitted_content_ = true;
    content_seg_started_ = true;
  };

  if (!tools_enabled_) {
    append_content(text);
    return;
  }

  atem_hold_.append(text);
  static constexpr std::string_view kOpenTag1 = "<atem:function_calls>";
  static constexpr std::string_view kOpenTag2 = "<atem:invoke";
  static constexpr std::string_view kCloseTag1 = "</atem:function_calls>";
  static constexpr std::string_view kCloseTag2 = "</atem:invoke>";

  while (!atem_hold_.empty()) {
    if (in_inline_atem_) {
      size_t cpos = atem_hold_.find(kCloseTag1);
      size_t clen = kCloseTag1.size();
      if (cpos == std::string::npos && atem_hold_.find(kOpenTag1) == std::string::npos) {
        cpos = atem_hold_.find(kCloseTag2);
        clen = kCloseTag2.size();
      }
      if (cpos != std::string::npos) {
        const std::string block = atem_hold_.substr(0, cpos + clen);
        atem_hold_.erase(0, cpos + clen);
        in_inline_atem_ = false;
        auto parsed = parse_atem_function_calls(block, tools_, "");
        emit_parsed_tool_calls(parsed, out);
        continue;
      }
      if (final_flush) {
        auto parsed = parse_atem_function_calls(atem_hold_, tools_, "");
        emit_parsed_tool_calls(parsed, out);
        atem_hold_.clear();
        in_inline_atem_ = false;
      }
      return;
    }

    const size_t p1 = atem_hold_.find(kOpenTag1);
    const size_t p2 = atem_hold_.find(kOpenTag2);
    const size_t pos = std::min(p1, p2);
    if (pos != std::string::npos) {
      if (pos > 0) append_content(std::string_view(atem_hold_).substr(0, pos));
      atem_hold_.erase(0, pos);
      in_inline_atem_ = true;
      continue;
    }

    if (final_flush) {
      append_content(atem_hold_);
      atem_hold_.clear();
      return;
    }

    // Hold back only the shortest suffix that could start `<atem:function_calls>` or `<atem:invoke`.
    size_t hold = 0;
    for (std::string_view tag : {kOpenTag1, kOpenTag2}) {
      const size_t lim = std::min(atem_hold_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(atem_hold_.data() + (atem_hold_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    }
    const size_t safe = atem_hold_.size() - hold;
    if (safe > 0) {
      append_content(std::string_view(atem_hold_).substr(0, safe));
      atem_hold_.erase(0, safe);
    }
    return;
  }
}

void MuseOutputStreamParser::flush_segment_body(MuseParsedChunk& out, bool truncated) {
  const std::string rem = dec_.flush(truncated);
  if (mode_ == Mode::Header) {
    header_buf_ += rem;
    return;
  }
  if (mode_ == Mode::Discard) {
    return;
  }
  if (mode_ == Mode::BodySelf) {
    if (!rem.empty()) {
      if (!reasoning_seg_started_ && has_emitted_reasoning_) out.reasoning_delta += "\n\n";
      out.reasoning_delta += rem;
      has_emitted_reasoning_ = true;
      reasoning_seg_started_ = true;
    }
    return;
  }
  if (mode_ == Mode::BodyTool) {
    tool_body_ += rem;
    if (!tool_body_.empty()) {
      auto parsed = parse_atem_function_calls(tool_body_, tools_, tool_name_);
      emit_parsed_tool_calls(parsed, out);
    }
    tool_body_.clear();
    tool_name_.clear();
    return;
  }
  emit_user_text(rem, out, /*final_flush=*/true);
}

void MuseOutputStreamParser::push_token(int32_t tok_id, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (eom_tok_id_ >= 0 && tok_id == eom_tok_id_) {
    flush_segment_body(out);
    mode_ = Mode::Header;
    header_buf_.clear();
    return;
  }
  if (start_tok_id_ >= 0 && tok_id == start_tok_id_) {
    if (mode_ != Mode::Header) {
      flush_segment_body(out);
    } else {
      (void)dec_.flush();
    }
    mode_ = Mode::Header;
    header_buf_.clear();
    return;
  }
  if (msg_tok_id_ >= 0 && tok_id == msg_tok_id_) {
    if (mode_ == Mode::Header) {
      header_buf_ += dec_.flush();
      apply_header(header_buf_);
      header_buf_.clear();
    }
    return;
  }

  const std::string piece = dec_.push(tok_id, /*skip_special=*/true);
  if (piece.empty()) return;

  if (mode_ == Mode::Header) {
    header_buf_ += piece;
    if (header_buf_.size() > 160) {
      // Safety fallback if a model never emits `<|message|>`.
      const std::string spilled = std::move(header_buf_);
      header_buf_.clear();
      mode_ = Mode::BodyUser;
      emit_user_text(spilled, out, /*final_flush=*/false);
    }
    return;
  }
  if (mode_ == Mode::Discard) {
    return;
  }
  if (mode_ == Mode::BodySelf) {
    if (!reasoning_seg_started_ && has_emitted_reasoning_) {
      out.reasoning_delta += "\n\n";
    }
    out.reasoning_delta += piece;
    has_emitted_reasoning_ = true;
    reasoning_seg_started_ = true;
    return;
  }
  if (mode_ == Mode::BodyTool) {
    tool_body_ += piece;
    return;
  }
  emit_user_text(piece, out, /*final_flush=*/false);
}

void MuseOutputStreamParser::finish(MuseParsedChunk& out, bool truncated) {
  out = MuseParsedChunk{};
  flush_segment_body(out, truncated);
  header_buf_.clear();
}

namespace {
std::vector<ToolCall> parse_xml_function_tool_calls(std::string_view text) {
  std::vector<ToolCall> out;
  size_t pos = 0;
  static constexpr std::string_view kFnOpen = "<function=";
  static constexpr std::string_view kFnClose = "</function>";
  static constexpr std::string_view kParamOpen = "<parameter=";
  static constexpr std::string_view kParamClose = "</parameter>";
  while (pos < text.size()) {
    const size_t fstart = text.find(kFnOpen, pos);
    if (fstart == std::string_view::npos) break;
    const size_t name_start = fstart + kFnOpen.size();
    const size_t name_end = text.find('>', name_start);
    if (name_end == std::string_view::npos) break;
    std::string fn_name(trim_sv(text.substr(name_start, name_end - name_start)));
    if (fn_name.size() >= 2 && ((fn_name.front() == '"' && fn_name.back() == '"') ||
                                (fn_name.front() == '\'' && fn_name.back() == '\''))) {
      fn_name = fn_name.substr(1, fn_name.size() - 2);
    }
    const size_t body_start = name_end + 1;
    const size_t fend = text.find(kFnClose, body_start);
    const std::string_view fn_body = (fend == std::string_view::npos)
                                         ? text.substr(body_start)
                                         : text.substr(body_start, fend - body_start);
    pos = (fend == std::string_view::npos) ? text.size() : (fend + kFnClose.size());
    if (fn_name.empty()) continue;

    vx::JsonWriter jw;
    jw.begin_object();
    size_t ppos = 0;
    while (ppos < fn_body.size()) {
      const size_t pstart = fn_body.find(kParamOpen, ppos);
      if (pstart == std::string_view::npos) break;
      const size_t kstart = pstart + kParamOpen.size();
      const size_t kend = fn_body.find('>', kstart);
      if (kend == std::string_view::npos) break;
      std::string pkey(trim_sv(fn_body.substr(kstart, kend - kstart)));
      if (pkey.size() >= 2 && ((pkey.front() == '"' && pkey.back() == '"') ||
                               (pkey.front() == '\'' && pkey.back() == '\''))) {
        pkey = pkey.substr(1, pkey.size() - 2);
      }
      const size_t vstart = kend + 1;
      const size_t vend = fn_body.find(kParamClose, vstart);
      if (vend == std::string_view::npos) break;
      std::string_view raw_val = fn_body.substr(vstart, vend - vstart);
      if (raw_val.starts_with("\r\n")) raw_val.remove_prefix(2);
      else if (raw_val.starts_with('\n')) raw_val.remove_prefix(1);
      if (raw_val.ends_with("\r\n")) raw_val.remove_suffix(2);
      else if (raw_val.ends_with('\n')) raw_val.remove_suffix(1);
      ppos = vend + kParamClose.size();
      if (pkey.empty()) continue;

      const std::string_view trimmed = trim_sv(raw_val);
      bool emitted_json = false;
      if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[' ||
                               trimmed == "true" || trimmed == "false" || trimmed == "null" ||
                               std::isdigit(static_cast<unsigned char>(trimmed.front())) ||
                               trimmed.front() == '-')) {
        try {
          const JsonValue parsed_v = JsonValue::parse(trimmed);
          jw.key(pkey).raw(parsed_v.dump());
          emitted_json = true;
        } catch (...) {
        }
      }
      if (!emitted_json) {
        jw.key(pkey).value(raw_val);
      }
    }
    jw.end_object();
    ToolCall tc;
    tc.name = std::move(fn_name);
    tc.arguments = jw.str();
    out.push_back(std::move(tc));
  }
  return out;
}
}  // namespace

std::vector<ToolCall> parse_json_tool_calls(std::string_view text) {
  std::vector<ToolCall> out;
  std::string_view sv = trim_sv(text);
  if (sv.starts_with("```")) {
    const size_t nl = sv.find('\n');
    if (nl != std::string_view::npos) {
      sv.remove_prefix(nl + 1);
      sv = trim_sv(sv);
      if (sv.ends_with("```")) {
        sv.remove_suffix(3);
        sv = trim_sv(sv);
      }
    }
  }
  if (sv.empty()) return out;
  try {
    const JsonValue root = JsonValue::parse(sv);
    if (root.is_object()) {
      ToolCall tc;
      if (extract_one_json_tool_call(root, tc)) out.push_back(std::move(tc));
    } else if (root.is_array()) {
      for (const auto& elem : root.arr) {
        ToolCall tc;
        if (extract_one_json_tool_call(elem, tc)) out.push_back(std::move(tc));
      }
    }
  } catch (...) {}
  return out;
}

std::vector<ToolCall> parse_gemma4_tool_calls(std::string_view text) {
  std::vector<ToolCall> out;
  const std::string_view tr = trim_sv(text);
  if (tr.empty()) return out;
  ToolCall tc;
  Gemma4CallParser parser(tr);
  if (parser.parse_call(tc)) {
    out.push_back(std::move(tc));
    return out;
  }
  if (tr.front() == '{' || tr.front() == '[') {
    return parse_json_tool_calls(tr);
  }
  return out;
}

Gemma4OutputStreamParser::Gemma4OutputStreamParser(const tok::Tokenizer* tok,
                                                   Gemma4ControlTokens ctrl,
                                                   bool parse_channels,
                                                   bool initial_in_thought,
                                                   std::vector<ToolDef> tools,
                                                   bool tools_enabled,
                                                   ToolChoiceMode tool_choice,
                                                   std::string forced_tool_name,
                                                   bool parallel_tool_calls)
    : dec_(tok ? std::make_unique<tok::StreamDecoder>(*tok) : nullptr),
      ctrl_(ctrl),
      parse_channels_(parse_channels),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      state_((parse_channels && initial_in_thought) ? State::Thought : State::Content) {}

void Gemma4OutputStreamParser::emit_content(std::string_view s, MuseParsedChunk& out) {
  if (trim_leading_content_nl_) {
    size_t skip = 0;
    while (skip < s.size() && (s[skip] == '\r' || s[skip] == '\n')) ++skip;
    s.remove_prefix(skip);
    if (!s.empty()) trim_leading_content_nl_ = false;
  }
  if (s.empty()) return;
  out.content_delta.append(s);
  has_emitted_content_ = true;
}

void Gemma4OutputStreamParser::emit_reasoning(std::string_view s, MuseParsedChunk& out) {
  if (s.empty()) return;
  if (!reasoning_seg_started_ && has_emitted_reasoning_) {
    out.reasoning_delta += "\n\n";
  }
  out.reasoning_delta.append(s);
  has_emitted_reasoning_ = true;
  reasoning_seg_started_ = true;
}

void Gemma4OutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void Gemma4OutputStreamParser::process(MuseParsedChunk& out, bool final_flush) {
  static constexpr std::string_view kChanOpen = "<|channel>";
  static constexpr std::string_view kChanClose = "<channel|>";
  static constexpr std::string_view kToolOpen = "<|tool_call>";
  static constexpr std::string_view kToolClose = "<tool_call|>";
  static constexpr std::string_view kRespOpen = "<|tool_response>";
  static constexpr std::string_view kRespClose = "<tool_response|>";
  static constexpr size_t kMaxToolBodyBytes = 256u * 1024u;

  while (!buf_.empty()) {
    if (state_ == State::ChannelName) {
      const size_t nl = buf_.find('\n');
      const size_t cpos = buf_.find(kChanClose);
      if (cpos != std::string::npos && (nl == std::string::npos || cpos < nl)) {
        buf_.erase(0, cpos + kChanClose.size());
        state_ = State::Content;
        continue;
      }
      if (nl != std::string::npos) {
        const std::string cname = ascii_lower(trim_sv(std::string_view(buf_).substr(0, nl)));
        buf_.erase(0, nl + 1);
        if (cname.empty() || cname == "thought" || cname == "thinking" ||
            cname == "reasoning" || cname == "analysis") {
          state_ = State::Thought;
          reasoning_seg_started_ = false;
        } else {
          state_ = State::ChannelOther;
        }
        continue;
      }
      if (final_flush) {
        buf_.clear();
        state_ = State::Content;
        return;
      }
      if (buf_.size() > 64) {
        state_ = State::Thought;
        reasoning_seg_started_ = false;
        continue;
      }
      return;
    }

    if (state_ == State::Thought || state_ == State::ChannelOther) {
      const bool is_thought = (state_ == State::Thought);
      const size_t cpos = buf_.find(kChanClose);
      if (cpos != std::string::npos) {
        if (cpos > 0) {
          const std::string_view seg = std::string_view(buf_).substr(0, cpos);
          if (is_thought) emit_reasoning(seg, out);
          else emit_content(seg, out);
        }
        buf_.erase(0, cpos + kChanClose.size());
        state_ = State::Content;
        if (is_thought) {
          reasoning_seg_started_ = false;
          trim_leading_content_nl_ = true;
        }
        continue;
      }
      if (final_flush) {
        if (is_thought) emit_reasoning(buf_, out);
        else emit_content(buf_, out);
        buf_.clear();
        return;
      }
      size_t hold = 0;
      const size_t lim = std::min(buf_.size(), kChanClose.size() - 1);
      for (size_t h = lim; h > 0; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), kChanClose.data(), h) == 0) {
          hold = h;
          break;
        }
      }
      const size_t safe = buf_.size() - hold;
      if (safe > 0) {
        const std::string_view seg = std::string_view(buf_).substr(0, safe);
        if (is_thought) emit_reasoning(seg, out);
        else emit_content(seg, out);
        buf_.erase(0, safe);
      }
      return;
    }

    if (state_ == State::ToolCall) {
      const size_t cpos = buf_.find(kToolClose);
      if (cpos != std::string::npos) {
        const std::string body = buf_.substr(0, cpos);
        buf_.erase(0, cpos + kToolClose.size());
        if (tools_enabled_) {
          auto parsed = parse_gemma4_tool_calls(body);
          emit_parsed_tool_calls(parsed, out);
        }
        state_ = State::Content;
        if (!has_emitted_content_) trim_leading_content_nl_ = true;
        continue;
      }
      if (final_flush || buf_.size() > kMaxToolBodyBytes) {
        buf_.clear();
        state_ = State::Content;
      }
      return;
    }

    if (state_ == State::DiscardToolResp) {
      const size_t cpos = buf_.find(kRespClose);
      if (cpos != std::string::npos) {
        buf_.erase(0, cpos + kRespClose.size());
        state_ = State::Content;
        continue;
      }
      if (final_flush) {
        buf_.clear();
        state_ = State::Content;
        return;
      }
      const size_t keep = std::min(buf_.size(), kRespClose.size() - 1);
      if (buf_.size() > keep) buf_.erase(0, buf_.size() - keep);
      return;
    }

    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    State next_state = State::Content;
    auto check_open = [&](std::string_view tag, State st) {
      const size_t p = buf_.find(tag);
      if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
        best_pos = p;
        best_len = tag.size();
        next_state = st;
      }
    };
    if (parse_channels_) check_open(kChanOpen, State::ChannelName);
    check_open(kToolOpen, State::ToolCall);
    check_open(kRespOpen, State::DiscardToolResp);

    if (best_pos != std::string::npos) {
      if (best_pos > 0) emit_content(std::string_view(buf_).substr(0, best_pos), out);
      buf_.erase(0, best_pos + best_len);
      state_ = next_state;
      continue;
    }

    if (final_flush) {
      emit_content(buf_, out);
      buf_.clear();
      return;
    }

    size_t hold = 0;
    auto check_hold = [&](std::string_view tag) {
      const size_t lim = std::min(buf_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    };
    if (parse_channels_) check_hold(kChanOpen);
    check_hold(kToolOpen);
    check_hold(kRespOpen);

    const size_t safe = buf_.size() - hold;
    if (safe > 0) {
      emit_content(std::string_view(buf_).substr(0, safe), out);
      buf_.erase(0, safe);
    }
    return;
  }
}

void Gemma4OutputStreamParser::push_token(int32_t tok_id, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  std::string_view ctrl_str;
  if (ctrl_.channel_open_id >= 0 && tok_id == ctrl_.channel_open_id) ctrl_str = "<|channel>";
  else if (ctrl_.channel_close_id >= 0 && tok_id == ctrl_.channel_close_id) ctrl_str = "<channel|>";
  else if (ctrl_.tool_call_open_id >= 0 && tok_id == ctrl_.tool_call_open_id) ctrl_str = "<|tool_call>";
  else if (ctrl_.tool_call_close_id >= 0 && tok_id == ctrl_.tool_call_close_id) ctrl_str = "<tool_call|>";
  else if (ctrl_.tool_resp_open_id >= 0 && tok_id == ctrl_.tool_resp_open_id) ctrl_str = "<|tool_response>";
  else if (ctrl_.tool_resp_close_id >= 0 && tok_id == ctrl_.tool_resp_close_id) ctrl_str = "<tool_response|>";
  else if (ctrl_.quote_escape_id >= 0 && tok_id == ctrl_.quote_escape_id) ctrl_str = "<|\"|>";

  if (!ctrl_str.empty()) {
    if (dec_) {
      const std::string pre = dec_->flush();
      if (!pre.empty()) buf_.append(pre);
    }
    buf_.append(ctrl_str);
    process(out, /*final_flush=*/false);
    return;
  }
  if (!dec_) return;
  const std::string piece = dec_->push(tok_id, /*skip_special=*/true);
  if (piece.empty()) return;
  buf_.append(piece);
  process(out, /*final_flush=*/false);
}

void Gemma4OutputStreamParser::push_text(std::string_view text, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (text.empty()) return;
  buf_.append(text);
  process(out, /*final_flush=*/false);
}

void Gemma4OutputStreamParser::finish(MuseParsedChunk& out, bool truncated) {
  out = MuseParsedChunk{};
  if (dec_) {
    const std::string rem = dec_->flush(truncated);
    if (!rem.empty()) buf_.append(rem);
  }
  process(out, /*final_flush=*/true);
}

TagOutputStreamParser::TagOutputStreamParser(bool parse_think_tags,
                                             bool initial_in_think,
                                             std::vector<ToolDef> tools,
                                             bool tools_enabled,
                                             ToolChoiceMode tool_choice,
                                             std::string forced_tool_name,
                                             bool parallel_tool_calls)
    : parse_think_tags_(parse_think_tags),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      state_((parse_think_tags && initial_in_think) ? State::Think : State::Content) {}

void TagOutputStreamParser::emit_content(std::string_view s, MuseParsedChunk& out) {
  if (trim_leading_content_nl_) {
    size_t skip = 0;
    while (skip < s.size() && (s[skip] == '\r' || s[skip] == '\n')) ++skip;
    s.remove_prefix(skip);
    if (!s.empty()) trim_leading_content_nl_ = false;
  }
  if (s.empty()) return;
  out.content_delta.append(s);
  has_emitted_content_ = true;
}

void TagOutputStreamParser::emit_reasoning(std::string_view s, MuseParsedChunk& out) {
  if (s.empty()) return;
  if (!reasoning_seg_started_ && has_emitted_reasoning_) {
    out.reasoning_delta += "\n\n";
  }
  out.reasoning_delta.append(s);
  has_emitted_reasoning_ = true;
  reasoning_seg_started_ = true;
}

void TagOutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void TagOutputStreamParser::process(MuseParsedChunk& out, bool final_flush) {
  static constexpr std::string_view kThinkOpen = "<think>";
  static constexpr std::string_view kThoughtOpen = "<thought>";
  static constexpr std::string_view kToolOpen = "<tool_call>";
  static constexpr std::string_view kToolClose = "</tool_call>";
  static constexpr size_t kMaxToolBodyBytes = 256u * 1024u;

  while (!buf_.empty()) {
    if (state_ == State::Think) {
      const size_t cpos = buf_.find(think_close_tag_);
      if (cpos != std::string::npos) {
        if (cpos > 0) emit_reasoning(std::string_view(buf_).substr(0, cpos), out);
        buf_.erase(0, cpos + think_close_tag_.size());
        state_ = State::Content;
        reasoning_seg_started_ = false;
        trim_leading_content_nl_ = true;
        continue;
      }
      if (final_flush) {
        emit_reasoning(buf_, out);
        buf_.clear();
        return;
      }
      size_t hold = 0;
      const size_t lim = std::min(buf_.size(), think_close_tag_.size() - 1);
      for (size_t h = lim; h > 0; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), think_close_tag_.data(), h) == 0) {
          hold = h;
          break;
        }
      }
      const size_t safe = buf_.size() - hold;
      if (safe > 0) {
        emit_reasoning(std::string_view(buf_).substr(0, safe), out);
        buf_.erase(0, safe);
      }
      return;
    }

    if (state_ == State::ToolCall) {
      const size_t cpos = buf_.find(kToolClose);
      if (cpos != std::string::npos) {
        const std::string body = buf_.substr(0, cpos);
        buf_.erase(0, cpos + kToolClose.size());
        auto parsed = parse_json_tool_calls(body);
        if (parsed.empty()) parsed = parse_xml_function_tool_calls(body);
        emit_parsed_tool_calls(parsed, out);
        state_ = State::Content;
        if (!has_emitted_content_) trim_leading_content_nl_ = true;
        continue;
      }
      if (final_flush || buf_.size() > kMaxToolBodyBytes) {
        buf_.clear();
        state_ = State::Content;
      }
      return;
    }

    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    State next_state = State::Content;
    std::string next_close;
    auto check_open = [&](std::string_view tag, State st, std::string_view close_tag) {
      const size_t p = buf_.find(tag);
      if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
        best_pos = p;
        best_len = tag.size();
        next_state = st;
        next_close = std::string(close_tag);
      }
    };
    if (parse_think_tags_) {
      check_open(kThinkOpen, State::Think, "</think>");
      check_open(kThoughtOpen, State::Think, "</thought>");
    }
    if (tools_enabled_) {
      check_open(kToolOpen, State::ToolCall, kToolClose);
    }

    if (best_pos != std::string::npos) {
      if (best_pos > 0) emit_content(std::string_view(buf_).substr(0, best_pos), out);
      buf_.erase(0, best_pos + best_len);
      state_ = next_state;
      if (next_state == State::Think) {
        think_close_tag_ = std::move(next_close);
        reasoning_seg_started_ = false;
      }
      continue;
    }

    if (final_flush) {
      emit_content(buf_, out);
      buf_.clear();
      return;
    }

    size_t hold = 0;
    auto check_hold = [&](std::string_view tag) {
      const size_t lim = std::min(buf_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    };
    if (parse_think_tags_) {
      check_hold(kThinkOpen);
      check_hold(kThoughtOpen);
    }
    if (tools_enabled_) {
      check_hold(kToolOpen);
    }

    const size_t safe = buf_.size() - hold;
    if (safe > 0) {
      emit_content(std::string_view(buf_).substr(0, safe), out);
      buf_.erase(0, safe);
    }
    return;
  }
}

void TagOutputStreamParser::push_text(std::string_view text, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (text.empty()) return;
  buf_.append(text);
  process(out, /*final_flush=*/false);
}

void TagOutputStreamParser::push_token(int32_t tok_id, const ThinkSpecialIds& ids, tok::StreamDecoder& dec,
                                       MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  std::string_view special;
  if (parse_think_tags_) {
    if (ids.think_open >= 0 && tok_id == ids.think_open) special = "<think>";
    else if (ids.think_close >= 0 && tok_id == ids.think_close) special = "</think>";
    else if (ids.thought_open >= 0 && tok_id == ids.thought_open) special = "<thought>";
    else if (ids.thought_close >= 0 && tok_id == ids.thought_close) special = "</thought>";
  }
  if (special.empty() && tools_enabled_) {
    if (ids.tool_call_open >= 0 && tok_id == ids.tool_call_open) special = "<tool_call>";
    else if (ids.tool_call_close >= 0 && tok_id == ids.tool_call_close) special = "</tool_call>";
    else if (ids.tool_call_start >= 0 && tok_id == ids.tool_call_start) special = "<tool_call>";
    else if (ids.tool_call_end >= 0 && tok_id == ids.tool_call_end) special = "</tool_call>";
    else if (ids.tool_call_pipe_open >= 0 && tok_id == ids.tool_call_pipe_open) {
      special = (state_ == State::ToolCall && ids.tool_call_pipe_close < 0) ? "</tool_call>" : "<tool_call>";
    } else if (ids.tool_call_pipe_close >= 0 && tok_id == ids.tool_call_pipe_close) {
      special = "</tool_call>";
    }
  }
  if (!special.empty()) {
    const std::string pre = dec.flush();
    if (!pre.empty()) buf_.append(pre);
    buf_.append(special);
    process(out, /*final_flush=*/false);
    return;
  }
  const std::string piece = dec.push(tok_id, /*skip_special=*/true);
  if (piece.empty()) return;
  buf_.append(piece);
  process(out, /*final_flush=*/false);
}

void TagOutputStreamParser::finish(MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  process(out, /*final_flush=*/true);
}

ThinkTagStreamParser::ThinkTagStreamParser(bool start_inside_think)
    : in_think_(start_inside_think),
      close_tag_("</think>"),
      strip_open_think_nl_(start_inside_think) {}

void ThinkTagStreamParser::append_content(std::string_view sv, std::string& content_out) {
  if (sv.empty()) return;
  if (strip_post_think_nl_) {
    while (!sv.empty() && (sv.front() == '\r' || sv.front() == '\n')) sv.remove_prefix(1);
    if (!sv.empty()) strip_post_think_nl_ = false;
  }
  if (!sv.empty()) content_out.append(sv);
}

void ThinkTagStreamParser::append_reasoning(std::string_view sv, std::string& reasoning_out) {
  if (sv.empty()) return;
  if (strip_open_think_nl_) {
    if (!sv.empty() && sv.front() == '\r') sv.remove_prefix(1);
    if (!sv.empty() && sv.front() == '\n') sv.remove_prefix(1);
    if (!sv.empty()) strip_open_think_nl_ = false;
  }
  if (sv.empty()) return;
  if (!reasoning_seg_started_ && has_emitted_reasoning_) {
    reasoning_out += "\n\n";
  }
  reasoning_out.append(sv);
  has_emitted_reasoning_ = true;
  reasoning_seg_started_ = true;
}

void ThinkTagStreamParser::push(std::string_view chunk, std::string& reasoning_out, std::string& content_out) {
  reasoning_out.clear();
  content_out.clear();
  if (chunk.empty()) return;
  pending_.append(chunk);

  static constexpr std::string_view kOpenThink = "<think>";
  static constexpr std::string_view kOpenThought = "<thought>";

  while (!pending_.empty()) {
    if (in_think_) {
      const size_t cpos = pending_.find(close_tag_);
      if (cpos != std::string::npos) {
        append_reasoning(std::string_view(pending_).substr(0, cpos), reasoning_out);
        pending_.erase(0, cpos + close_tag_.size());
        in_think_ = false;
        reasoning_seg_started_ = false;
        strip_open_think_nl_ = false;
        strip_post_think_nl_ = true;
        continue;
      }
      size_t hold = 0;
      const size_t lim = std::min(pending_.size(), close_tag_.size() - 1);
      for (size_t h = lim; h > 0; --h) {
        if (std::memcmp(pending_.data() + (pending_.size() - h), close_tag_.data(), h) == 0) {
          hold = h;
          break;
        }
      }
      const size_t safe = pending_.size() - hold;
      if (safe > 0) {
        append_reasoning(std::string_view(pending_).substr(0, safe), reasoning_out);
        pending_.erase(0, safe);
      }
      return;
    }

    const size_t p1 = pending_.find(kOpenThink);
    const size_t p2 = pending_.find(kOpenThought);
    const size_t pos = std::min(p1, p2);
    if (pos != std::string::npos) {
      if (pos > 0) append_content(std::string_view(pending_).substr(0, pos), content_out);
      const bool is_thought = (p2 == pos);
      const size_t tag_len = is_thought ? kOpenThought.size() : kOpenThink.size();
      pending_.erase(0, pos + tag_len);
      in_think_ = true;
      close_tag_ = is_thought ? "</thought>" : "</think>";
      strip_open_think_nl_ = true;
      strip_post_think_nl_ = false;
      reasoning_seg_started_ = false;
      continue;
    }

    size_t hold = 0;
    for (std::string_view tag : {kOpenThink, kOpenThought}) {
      const size_t lim = std::min(pending_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(pending_.data() + (pending_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    }
    const size_t safe = pending_.size() - hold;
    if (safe > 0) {
      append_content(std::string_view(pending_).substr(0, safe), content_out);
      pending_.erase(0, safe);
    }
    return;
  }
}

void ThinkTagStreamParser::push_token(int32_t tok_id, const ThinkSpecialIds& ids, tok::StreamDecoder& dec,
                                      std::string& reasoning_out, std::string& content_out) {
  reasoning_out.clear();
  content_out.clear();
  std::string_view special_tag;
  if (ids.think_open >= 0 && tok_id == ids.think_open) special_tag = "<think>";
  else if (ids.think_close >= 0 && tok_id == ids.think_close) special_tag = "</think>";
  else if (ids.thought_open >= 0 && tok_id == ids.thought_open) special_tag = "<thought>";
  else if (ids.thought_close >= 0 && tok_id == ids.thought_close) special_tag = "</thought>";

  if (!special_tag.empty()) {
    const std::string pre = dec.flush();
    std::string r1, c1, r2, c2;
    if (!pre.empty()) push(pre, r1, c1);
    push(special_tag, r2, c2);
    reasoning_out = r1 + r2;
    content_out = c1 + c2;
    return;
  }
  const std::string piece = dec.push(tok_id, /*skip_special=*/true);
  if (!piece.empty()) push(piece, reasoning_out, content_out);
}

void ThinkTagStreamParser::finish(std::string& reasoning_out, std::string& content_out) {
  reasoning_out.clear();
  content_out.clear();
  if (pending_.empty()) return;
  if (in_think_) {
    append_reasoning(pending_, reasoning_out);
  } else {
    append_content(pending_, content_out);
  }
  pending_.clear();
}

StopSequenceFilter::StopSequenceFilter(std::vector<std::string> stops) {
  for (auto& s : stops) {
    if (!s.empty()) stops_.push_back(std::move(s));
  }
}

bool StopSequenceFilter::push(std::string_view chunk, std::string& emit_out) {
  emit_out.clear();
  if (hit_) return true;
  if (stops_.empty()) {
    emit_out.assign(chunk);
    return false;
  }
  pending_.append(chunk);

  size_t best_pos = std::string::npos;
  const std::string* best_st = nullptr;
  for (const auto& st : stops_) {
    const size_t p = pending_.find(st);
    if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
      best_pos = p;
      best_st = &st;
    }
  }
  if (best_pos != std::string::npos) {
    emit_out = pending_.substr(0, best_pos);
    pending_.clear();
    if (best_st) matched_stop_ = *best_st;
    hit_ = true;
    return true;
  }

  size_t max_hold = 0;
  for (const auto& st : stops_) {
    const size_t lim = std::min(pending_.size(), st.size() - 1);
    for (size_t h = lim; h > max_hold; --h) {
      if (std::memcmp(pending_.data() + (pending_.size() - h), st.data(), h) == 0) {
        max_hold = h;
        break;
      }
    }
  }

  const size_t safe_len = pending_.size() - max_hold;
  if (safe_len > 0) {
    emit_out = pending_.substr(0, safe_len);
    pending_.erase(0, safe_len);
  }
  return false;
}

std::string StopSequenceFilter::flush() {
  if (hit_) return {};
  std::string out = std::move(pending_);
  pending_.clear();
  return out;
}

bool validate_openai_tool_strict_field(const JsonValue& tool_fn_obj, std::string& err_out) {
  err_out.clear();
  if (const JsonValue* sv = tool_fn_obj.find("strict"); sv && !sv->is_null() && !sv->is_bool()) {
    err_out = "Each tool function 'strict' must be a boolean";
    return false;
  }
  return true;
}

// Single-source-of-truth request policy for tool calling, constrained grammar scoping,
// and DFlash-2 speculative decoding across `/v1/chat/completions` and canonical endpoints.
//
// Invariants (Issue #9):
//   - Carrying `tools[]` with `tool_choice: "auto"` (or `"none"`) NEVER compiles an upfront
//     request-level grammar, NEVER forces full-vocab logits D2H at `T=0`, NEVER zeroes
//     `relax_r` / `relax_r_prose`, and NEVER disables DFlash-2 speculative decoding (`window_size`).
//   - Constrained JSON Schema grammar is compiled ONLY when the prompt starts directly at a
//     JSON schema output boundary (forced non-Muse tools, Muse `tool_choice=Named` with
//     `enable_thinking=false`, or non-tool `response_format`), and even then keeps full
//     grammar-guided DFlash-2 active (`window_size` preserved, `relax_r = 0.0f` lossless).
void resolve_dense_chat_spec_policy(bool is_muse,
                                    const std::vector<ChatMessage>& messages,
                                    const std::vector<ToolDef>& tools,
                                    ToolChoiceMode tool_choice,
                                    std::string_view forced_tool_name,
                                    std::string_view response_schema_json,
                                    bool explicit_thinking,
                                    bool requested_enable_thinking,
                                    std::string_view reasoning_effort,
                                    float temperature,
                                    int default_spec_window,
                                    float default_relax_r,
                                    float default_relax_r_prose,
                                    bool& out_tools_active,
                                    bool& out_forced_tool,
                                    bool& out_enable_thinking,
                                    std::string& out_grammar_schema,
                                    bool& out_constrained_tool_grammar,
                                    int& out_spec_window,
                                    float& out_relax_r,
                                    float& out_relax_r_prose,
                                    bool& out_greedy_needs_full_logits) {
  out_tools_active = (!tools.empty() && tool_choice != ToolChoiceMode::None);
  out_forced_tool = out_tools_active &&
                    (tool_choice == ToolChoiceMode::Required || tool_choice == ToolChoiceMode::Named);

  bool eff_explicit = explicit_thinking;
  bool eff_thinking = requested_enable_thinking;
  if (!eff_explicit && !reasoning_effort.empty() && reasoning_effort != "auto") {
    eff_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
    eff_explicit = true;
  }

  if (!response_schema_json.empty()) {
    eff_thinking = false;
  } else if (out_forced_tool && !is_muse) {
    eff_thinking = false;
  } else if (is_muse && !eff_explicit) {
    eff_thinking = out_tools_active ? true : should_use_muse_thinking_auto(messages, !response_schema_json.empty());
  }
  out_enable_thinking = eff_thinking;

  out_grammar_schema.clear();
  out_constrained_tool_grammar = false;
  if (out_forced_tool && (!is_muse || (tool_choice == ToolChoiceMode::Named && !out_enable_thinking))) {
    out_grammar_schema = build_constrained_tool_schema(tools, tool_choice, forced_tool_name);
    out_constrained_tool_grammar = !out_grammar_schema.empty();
  } else if (!response_schema_json.empty()) {
    if (!out_tools_active) {
      out_grammar_schema = std::string(response_schema_json);
    } else if (!out_enable_thinking) {
      const std::string tool_union = build_constrained_tool_schema(tools, ToolChoiceMode::Required, "");
      if (!tool_union.empty()) {
        out_grammar_schema = std::string(R"({"anyOf":[)") + std::string(response_schema_json) + "," + tool_union + "]}";
      } else {
        out_grammar_schema = std::string(response_schema_json);
      }
    }
  }

  const bool has_grammar = !out_grammar_schema.empty();
  out_spec_window = std::max(1, default_spec_window);
  out_relax_r = (temperature <= 0.0f && !has_grammar) ? default_relax_r : 0.0f;
  out_relax_r_prose = (temperature <= 0.0f && !has_grammar) ? default_relax_r_prose : 0.0f;
  out_greedy_needs_full_logits = has_grammar;
}

// Concise, parser-safe diagnostic suffix appended to `[REQ #...]` logs when speculation
// is skipped or operating under notable constraints (tools, grammar, logprobs).
std::string format_req_spec_diagnostic(int spec_window,
                                       int max_tokens,
                                       bool has_dflash,
                                       int dflash_max_slots,
                                       bool has_companion,
                                       int max_slots,
                                       bool uses_paged_kv,
                                       bool want_logprobs,
                                       bool has_grammar,
                                       bool constrained_tool_grammar,
                                       bool tools_active) {
  if (spec_window < 2) return " | spec=off(window=1)";
  if (max_tokens <= 1) return " | spec=off(max_tokens=1)";

  const int eff_slots = std::max(1, max_slots);
  const bool solo_fast_path = (eff_slots == 1 && !uses_paged_kv && !want_logprobs);
  const bool dflash_batched_ok = has_dflash && (dflash_max_slots >= eff_slots);

  if (has_dflash) {
    if (dflash_batched_ok || solo_fast_path) {
      if (has_grammar) {
        return constrained_tool_grammar ? " | spec=on(tool_grammar)" : " | spec=on(grammar)";
      }
      if (want_logprobs) return " | spec=on(logprobs)";
      if (tools_active) return " | spec=on(tools)";
      return {};
    }
    if (dflash_max_slots < eff_slots) return " | spec=off(dflash_slots<max_slots)";
    if (want_logprobs) return " | spec=off(logprobs)";
    return " | spec=off(batched)";
  }

  if (has_companion) {
    if (solo_fast_path) {
      if (has_grammar) {
        return constrained_tool_grammar ? " | spec=on(tool_grammar)" : " | spec=on(grammar)";
      }
      if (tools_active) return " | spec=on(tools)";
      return {};
    }
    if (want_logprobs) return " | spec=off(logprobs)";
    if (uses_paged_kv) return " | spec=off(paged_kv_no_dflash)";
    return " | spec=off(batched_no_dflash)";
  }

  if (solo_fast_path) {
    if (has_grammar) {
      return constrained_tool_grammar ? " | spec=on(suffix,tool_grammar)" : " | spec=on(suffix,grammar)";
    }
    if (tools_active) return " | spec=on(suffix,tools)";
    return {};
  }
  if (eff_slots == 1 && !uses_paged_kv && want_logprobs) {
    return " | spec=off(logprobs)";
  }
  return " | spec=off(no_drafter)";
}

#if defined(AXD_HAVE_CUDA)

namespace {

constexpr int kMaxConcurrentClients = 512;
constexpr size_t kDefaultMaxHttpBodyBytes = 64u << 20;
constexpr int kKeepAliveTimeoutMs = 15000;
constexpr int kActiveRecvTimeoutMs = 30000;
constexpr int kSendTimeoutMs = 30000;
constexpr int kKeepAliveMaxReqs = 100;

#if defined(_WIN32)
using NativeSock = SOCKET;
constexpr NativeSock kInvalidSock = INVALID_SOCKET;
void close_native_sock(NativeSock s) {
  if (s != kInvalidSock) ::closesocket(s);
}
struct WsaGuard {
  WsaGuard() {
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
      vx::fail("WSAStartup(2.2) failed");
    }
  }
  ~WsaGuard() { ::WSACleanup(); }
};
void ensure_sockets_init() {
  static WsaGuard guard;
  (void)guard;
}
void set_socket_recv_timeout(NativeSock s, int timeout_ms) {
  const DWORD tv = static_cast<DWORD>(std::max(1, timeout_ms));
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}
void set_socket_send_timeout(NativeSock s, int timeout_ms) {
  const DWORD tv = static_cast<DWORD>(std::max(1, timeout_ms));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}
int recv_with_stop_poll(NativeSock s, char* buf, size_t cap, int timeout_ms, const std::atomic<bool>& stop_flag) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
  while (!stop_flag.load(std::memory_order_acquire)) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    const int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 200));
    WSAPOLLFD pfd{};
    pfd.fd = s;
    pfd.events = POLLRDNORM;
    const int prc = ::WSAPoll(&pfd, 1, slice_ms);
    if (prc == 0) continue;
    if (prc < 0) return -1;
    if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
    const int n = ::recv(s, buf, static_cast<int>(std::min<size_t>(cap, 1u << 20)), 0);
    if (n <= 0) return n;
    return n;
  }
  return 0;
}
bool is_socket_disconnected(NativeSock s) {
  if (s == kInvalidSock) return true;
  WSAPOLLFD pfd{};
  pfd.fd = s;
  pfd.events = POLLRDNORM;
  const int rc = ::WSAPoll(&pfd, 1, 0);
  if (rc < 0) return true;
  if (rc == 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  if (pfd.revents & POLLRDNORM) {
    char b = 0;
    const int n = ::recv(s, &b, 1, MSG_PEEK);
    if (n == 0) return true;
    if (n < 0) {
      const int err = ::WSAGetLastError();
      if (err != WSAEWOULDBLOCK) return true;
    }
  }
  return false;
}
#else
using NativeSock = int;
constexpr NativeSock kInvalidSock = -1;
void close_native_sock(NativeSock s) {
  if (s >= 0) ::close(s);
}
void ensure_sockets_init() {}
void set_socket_recv_timeout(NativeSock s, int timeout_ms) {
  struct timeval tv{};
  const int clamped = std::max(1, timeout_ms);
  tv.tv_sec = clamped / 1000;
  tv.tv_usec = (clamped % 1000) * 1000;
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}
void set_socket_send_timeout(NativeSock s, int timeout_ms) {
  struct timeval tv{};
  const int clamped = std::max(1, timeout_ms);
  tv.tv_sec = clamped / 1000;
  tv.tv_usec = (clamped % 1000) * 1000;
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
ssize_t recv_with_stop_poll(NativeSock s, char* buf, size_t cap, int timeout_ms, const std::atomic<bool>& stop_flag) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
  while (!stop_flag.load(std::memory_order_acquire)) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    const int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 200));
    struct pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, slice_ms);
    if (prc == 0) continue;
    if (prc < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
    const ssize_t n = ::recv(s, buf, cap, 0);
    if (n < 0 && errno == EINTR) continue;
    return n;
  }
  return 0;
}
bool is_socket_disconnected(NativeSock s) {
  if (s < 0) return true;
  struct pollfd pfd{};
  pfd.fd = s;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, 0);
  if (rc < 0) return (errno != EINTR);
  if (rc == 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  if (pfd.revents & POLLIN) {
    char b = 0;
    const ssize_t n = ::recv(s, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
  }
  return false;
}
#endif

bool is_loopback_host(std::string_view host) {
  std::string h = ascii_lower(trim_sv(host));
  if (h == "localhost" || h == "::1" || h == "[::1]") return true;
  if (h.rfind("127.", 0) == 0) {
    int dots = 0, cur = -1;
    for (size_t i = 4; i < h.size(); ++i) {
      const char ch = h[i];
      if (ch == '.') {
        if (cur < 0 || cur > 255 || ++dots > 2) return false;
        cur = -1;
      } else if (ch >= '0' && ch <= '9') {
        cur = (cur < 0 ? 0 : cur * 10) + (ch - '0');
        if (cur > 255) return false;
      } else {
        return false;
      }
    }
    return dots == 2 && cur >= 0 && cur <= 255;
  }
  return false;
}

bool valid_port_str(std::string_view p) {
  if (p.empty() || p.size() > 5) return false;
  unsigned val = 0;
  for (char ch : p) {
    if (ch < '0' || ch > '9') return false;
    val = val * 10u + static_cast<unsigned>(ch - '0');
  }
  return val <= 65535u;
}

std::string strip_host_port(std::string_view raw) {
  raw = trim_sv(raw);
  if (raw.empty()) return {};
  if (raw.front() == '[') {
    const size_t rb = raw.find(']');
    if (rb == std::string_view::npos) return {};
    const std::string_view rest = raw.substr(rb + 1);
    if (!rest.empty() && (rest.front() != ':' || !valid_port_str(rest.substr(1)))) return {};
    return std::string(raw.substr(0, rb + 1));
  }
  const size_t colon = raw.find(':');
  if (colon != std::string_view::npos) {
    if (raw.find(':', colon + 1) != std::string_view::npos) return {};
    if (!valid_port_str(raw.substr(colon + 1))) return {};
    return std::string(raw.substr(0, colon));
  }
  return std::string(raw);
}

bool is_same_origin(std::string_view origin_hdr, std::string_view raw_host) {
  origin_hdr = trim_sv(origin_hdr);
  raw_host = trim_sv(raw_host);
  if (origin_hdr.empty() || raw_host.empty()) return false;
  std::string_view orig_authority;
  if (origin_hdr.size() > 7 && ascii_lower(origin_hdr.substr(0, 7)) == "http://") {
    orig_authority = origin_hdr.substr(7);
  } else if (origin_hdr.size() > 8 && ascii_lower(origin_hdr.substr(0, 8)) == "https://") {
    orig_authority = origin_hdr.substr(8);
  } else {
    return false;
  }
  if (orig_authority.find('/') != std::string_view::npos ||
      orig_authority.find('?') != std::string_view::npos ||
      orig_authority.find('#') != std::string_view::npos ||
      orig_authority.find('@') != std::string_view::npos) {
    return false;
  }
  return ascii_lower(orig_authority) == ascii_lower(raw_host);
}

std::string media_type_essence(std::string_view raw) {
  const size_t semi = raw.find(';');
  if (semi != std::string_view::npos) raw = raw.substr(0, semi);
  return ascii_lower(trim_sv(raw));
}

bool is_capacity_503_error(std::string_view msg) {
  return msg.find("server_overloaded") != std::string_view::npos ||
         msg.find("kv_pool_exhausted") != std::string_view::npos ||
         msg.find("KV pool exhausted") != std::string_view::npos ||
         msg.find("KV exhausted") != std::string_view::npos ||
         msg.find("paged pool exhausted") != std::string_view::npos ||
         msg.find("out of physical blocks") != std::string_view::npos ||
         msg.find("stopped") != std::string_view::npos ||
         msg.find("shutting down") != std::string_view::npos;
}

std::string format_dense_bind_error(const std::string& host, uint16_t port, int os_err) {
  const std::string addr = host + ":" + std::to_string(port);
  const int alt_port = (port < 65535) ? static_cast<int>(port) + 1 : 8081;
#if defined(_WIN32)
  if (os_err == WSAEADDRINUSE) {
    return "OpenAIServer: cannot bind " + addr + ": address already in use (another process is listening on port " +
           std::to_string(port) + "; try --port " + std::to_string(alt_port) + ")";
  }
  if (os_err == WSAEACCES) {
    return "OpenAIServer: cannot bind " + addr + ": permission denied (privileged or OS-excluded port; try --port " +
           std::to_string(port < 1024 ? 8080 : alt_port) + ")";
  }
  if (os_err == WSAEADDRNOTAVAIL) {
    return "OpenAIServer: cannot bind " + addr +
           ": address not available on local interfaces (verify --host or use 127.0.0.1 / 0.0.0.0)";
  }
  if (os_err != 0) {
    return "OpenAIServer: cannot bind " + addr + ": Winsock error " + std::to_string(os_err);
  }
#else
  if (os_err == EADDRINUSE) {
    return "OpenAIServer: cannot bind " + addr + ": address already in use (another process is listening on port " +
           std::to_string(port) + "; try --port " + std::to_string(alt_port) + ")";
  }
  if (os_err == EACCES) {
    return "OpenAIServer: cannot bind " + addr + ": permission denied (privileged port or socket policy; try --port " +
           std::to_string(port < 1024 ? 8080 : alt_port) + ")";
  }
  if (os_err == EADDRNOTAVAIL) {
    return "OpenAIServer: cannot bind " + addr +
           ": address not available on local interfaces (verify --host or use 127.0.0.1 / 0.0.0.0)";
  }
  if (os_err != 0) {
    return "OpenAIServer: cannot bind " + addr + ": " + std::string(std::strerror(os_err)) +
           " (errno=" + std::to_string(os_err) + ")";
  }
#endif
  return "OpenAIServer: bind/listen(" + addr + ") failed (port may be in use; try --port " +
         std::to_string(alt_port) + ")";
}

bool send_all(NativeSock s, std::string_view data) {
  size_t off = 0;
  while (off < data.size()) {
    const size_t rem = data.size() - off;
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<size_t>(rem, 1u << 20));
    const int n = ::send(s, data.data() + off, chunk, 0);
#elif defined(MSG_NOSIGNAL)
    const ssize_t n = ::send(s, data.data() + off, rem, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(s, data.data() + off, rem, 0);
#endif
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

std::string format_sse_wire_chunk(std::string_view payload, bool chunked) {
  if (payload.empty()) return {};
  if (!chunked) return std::string(payload);
  char hex_hdr[32];
  std::snprintf(hex_hdr, sizeof(hex_hdr), "%zx\r\n", payload.size());
  std::string framed;
  framed.reserve(std::strlen(hex_hdr) + payload.size() + 2);
  framed += hex_hdr;
  framed.append(payload);
  framed += "\r\n";
  return framed;
}

bool send_sse_chunk(NativeSock s, std::string_view payload, bool chunked) {
  if (payload.empty()) return true;
  if (!chunked) return send_all(s, payload);
  return send_all(s, format_sse_wire_chunk(payload, true));
}

bool finish_sse_chunked(NativeSock s, bool chunked) {
  if (!chunked) return true;
  return send_all(s, "0\r\n\r\n");
}

bool flush_stream_queue_now(NativeSock csock,
                            BoundedStreamQueue& stream_q,
                            std::atomic<bool>& disconnected) {
  if (disconnected.load(std::memory_order_acquire) || stream_q.is_cancelled()) {
    disconnected.store(true, std::memory_order_release);
    return false;
  }
  std::string wire;
  while (stream_q.try_pop(wire)) {
    if (!send_all(csock, wire)) {
      stream_q.cancel();
      disconnected.store(true, std::memory_order_release);
      return false;
    }
  }
  return !stream_q.is_cancelled();
}

bool drain_stream_queue_until_done(NativeSock csock,
                                   BoundedStreamQueue& stream_q,
                                   const std::vector<std::shared_ptr<spec::BatchJobHandle>>& handles,
                                   std::atomic<bool>& disconnected,
                                   const std::atomic<bool>& stop_requested,
                                   const std::function<bool()>& on_idle_tick = {}) {
  auto all_done = [&]() -> bool {
    for (const auto& h : handles) {
      if (h && !h->is_done()) return false;
    }
    return true;
  };
  auto last_idle_tick = std::chrono::steady_clock::now();
  std::string wire;
  while (!disconnected.load(std::memory_order_acquire)) {
    const auto st = stream_q.pop_wait_for(50, wire);
    if (st == BoundedStreamQueue::PopStatus::Chunk) {
      if (!send_all(csock, wire)) {
        stream_q.cancel();
        disconnected.store(true, std::memory_order_release);
        return false;
      }
      last_idle_tick = std::chrono::steady_clock::now();
      continue;
    }
    if (st == BoundedStreamQueue::PopStatus::Cancelled) {
      disconnected.store(true, std::memory_order_release);
      return false;
    }
    if (stop_requested.load(std::memory_order_acquire) || is_socket_disconnected(csock)) {
      stream_q.cancel();
      disconnected.store(true, std::memory_order_release);
      return false;
    }
    if (all_done()) {
      return flush_stream_queue_now(csock, stream_q, disconnected);
    }
    if (on_idle_tick) {
      const auto now = std::chrono::steady_clock::now();
      if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_idle_tick).count() >= 1000) {
        last_idle_tick = now;
        if (!on_idle_tick()) {
          stream_q.cancel();
          disconnected.store(true, std::memory_order_release);
          return false;
        }
        if (!flush_stream_queue_now(csock, stream_q, disconnected)) return false;
      }
    }
  }
  return false;
}

std::string base64_encode_bytes(const uint8_t* data, size_t len) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
    const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
    const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(tri >> 18) & 63u]);
    out.push_back(kTab[(tri >> 12) & 63u]);
    out.push_back((i + 1 < len) ? kTab[(tri >> 6) & 63u] : '=');
    out.push_back((i + 2 < len) ? kTab[tri & 63u] : '=');
  }
  return out;
}

bool constant_time_equal(std::string_view a, std::string_view b) {
  volatile uint8_t diff = static_cast<uint8_t>(a.size() != b.size());
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    diff |= static_cast<uint8_t>(static_cast<uint8_t>(a[i]) ^ static_cast<uint8_t>(b[i]));
  }
  return diff == 0;
}

bool verify_bearer_auth(std::string_view auth_header, std::string_view expected_key) {
  const std::string_view tr = trim_sv(auth_header);
  if (tr.size() < 7) return false;
  if (ascii_lower(tr.substr(0, 6)) != "bearer") return false;
  if (tr[6] != ' ' && tr[6] != '\t') return false;
  const std::string_view token = trim_sv(tr.substr(7));
  return constant_time_equal(token, expected_key);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string http_version = "HTTP/1.1";
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;

  std::string header(std::string_view key_lower) const {
    for (const auto& kv : headers) {
      if (kv.first == key_lower) return kv.second;
    }
    return {};
  }

  size_t header_count(std::string_view key_lower) const {
    size_t n = 0;
    for (const auto& kv : headers) {
      if (kv.first == key_lower) ++n;
    }
    return n;
  }
};

bool wants_keep_alive(const HttpRequest& req) {
  const std::string conn = ascii_lower(req.header("connection"));
  if (conn.find("close") != std::string::npos) return false;
  if (req.http_version == "HTTP/1.0") {
    return conn.find("keep-alive") != std::string::npos;
  }
  return true;
}

enum class HttpReadStatus : uint8_t {
  Ok = 0,
  Closed = 1,
  BadRequest = 2,
  PayloadTooLarge = 3,
};

HttpReadStatus read_http_request(NativeSock s,
                                 HttpRequest& req,
                                 std::string& carry_buf,
                                 const std::atomic<bool>& stop_flag,
                                 int header_timeout_ms,
                                 int body_timeout_ms,
                                 size_t max_body_bytes) {
  req = HttpRequest{};
  std::string raw = std::move(carry_buf);
  carry_buf.clear();
  raw.reserve(std::max<size_t>(4096, raw.size()));
  char buf[8192];
  size_t hdr_end = raw.find("\r\n\r\n");

  while (hdr_end == std::string::npos) {
    if (raw.size() > 65536) return HttpReadStatus::BadRequest;
    const auto n = recv_with_stop_poll(s, buf, sizeof(buf), header_timeout_ms, stop_flag);
    if (n <= 0) return raw.empty() ? HttpReadStatus::Closed : HttpReadStatus::BadRequest;
    raw.append(buf, static_cast<size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
  }

  const std::string_view hdr_block(raw.data(), hdr_end);
  const size_t line0_end = hdr_block.find("\r\n");
  const std::string_view req_line = (line0_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line0_end);
  const size_t sp1 = req_line.find(' ');
  if (sp1 == std::string::npos) return HttpReadStatus::BadRequest;
  const size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string::npos) return HttpReadStatus::BadRequest;

  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target_uri = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t qpos = target_uri.find('?');
  if (qpos != std::string_view::npos) target_uri = target_uri.substr(0, qpos);
  req.path = std::string(target_uri);
  req.http_version = std::string(trim_sv(req_line.substr(sp2 + 1)));

  size_t cur = (line0_end == std::string::npos) ? hdr_block.size() : (line0_end + 2);
  std::string cl_seen;
  bool cl_conflict = false;
  while (cur < hdr_block.size()) {
    const size_t nl = hdr_block.find("\r\n", cur);
    const std::string_view line = (nl == std::string::npos) ? hdr_block.substr(cur) : hdr_block.substr(cur, nl - cur);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string k = ascii_lower(trim_sv(line.substr(0, colon)));
      std::string v(trim_sv(line.substr(colon + 1)));
      if (k == "content-length") {
        if (!cl_seen.empty() && cl_seen != v) cl_conflict = true;
        cl_seen = v;
      }
      req.headers.emplace_back(std::move(k), std::move(v));
    }
    if (nl == std::string::npos) break;
    cur = nl + 2;
  }
  if (cl_conflict) return HttpReadStatus::BadRequest;

  const size_t body_start = hdr_end + 4;
  std::string rem_buf = raw.substr(body_start);
  const std::string te = ascii_lower(req.header("transfer-encoding"));
  const bool is_chunked = (te.find("chunked") != std::string::npos);

  size_t target_len = 0;
  bool has_cl = false;
  if (!is_chunked && !cl_seen.empty()) {
    for (char ch : cl_seen) {
      if (ch < '0' || ch > '9') return HttpReadStatus::BadRequest;
    }
    errno = 0;
    char* endp = nullptr;
    const unsigned long long cl = std::strtoull(cl_seen.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || *endp != '\0') return HttpReadStatus::PayloadTooLarge;
    if (cl > max_body_bytes) return HttpReadStatus::PayloadTooLarge;
    target_len = static_cast<size_t>(cl);
    has_cl = true;
  }

  // RFC 9110: reply `100 Continue` after validating headers/limits so curl/SDK large POST bodies proceed immediately.
  if (ascii_lower(req.header("expect")) == "100-continue") {
    if (!send_all(s, "HTTP/1.1 100 Continue\r\n\r\n")) return HttpReadStatus::Closed;
  }

  if (is_chunked) {
    size_t p = 0;
    auto ensure_bytes = [&](size_t need_more_until) -> HttpReadStatus {
      while (rem_buf.size() < need_more_until) {
        if (rem_buf.size() - p > max_body_bytes + 65536) return HttpReadStatus::PayloadTooLarge;
        const auto n = recv_with_stop_poll(s, buf, sizeof(buf), body_timeout_ms, stop_flag);
        if (n <= 0) return HttpReadStatus::BadRequest;
        rem_buf.append(buf, static_cast<size_t>(n));
      }
      return HttpReadStatus::Ok;
    };
    while (true) {
      size_t crlf = rem_buf.find("\r\n", p);
      while (crlf == std::string::npos) {
        if (rem_buf.size() - p > 8192) return HttpReadStatus::BadRequest;
        const auto st = ensure_bytes(rem_buf.size() + 1);
        if (st != HttpReadStatus::Ok) return st;
        crlf = rem_buf.find("\r\n", p);
      }
      std::string_view size_line = trim_sv(std::string_view(rem_buf).substr(p, crlf - p));
      if (const size_t semi = size_line.find(';'); semi != std::string_view::npos) {
        size_line = trim_sv(size_line.substr(0, semi));
      }
      if (size_line.empty()) return HttpReadStatus::BadRequest;
      for (char ch : size_line) {
        if (!std::isxdigit(static_cast<unsigned char>(ch))) return HttpReadStatus::BadRequest;
      }
      errno = 0;
      char* endp = nullptr;
      const std::string hex_str(size_line);
      const unsigned long long chunk_sz = std::strtoull(hex_str.c_str(), &endp, 16);
      if (errno == ERANGE || !endp || *endp != '\0' || chunk_sz > max_body_bytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      p = crlf + 2;
      if (chunk_sz == 0) {
        // Consume optional trailers + terminating CRLF so pipelined Keep-Alive requests align cleanly.
        while (true) {
          size_t tr_crlf = rem_buf.find("\r\n", p);
          while (tr_crlf == std::string::npos) {
            if (rem_buf.size() - p > 65536) return HttpReadStatus::BadRequest;
            const auto st = ensure_bytes(rem_buf.size() + 1);
            if (st != HttpReadStatus::Ok) return st;
            tr_crlf = rem_buf.find("\r\n", p);
          }
          const bool empty_line = (tr_crlf == p);
          p = tr_crlf + 2;
          if (empty_line) break;
        }
        if (p < rem_buf.size()) carry_buf = rem_buf.substr(p);
        break;
      }
      if (req.body.size() + static_cast<size_t>(chunk_sz) > max_body_bytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      const auto st = ensure_bytes(p + static_cast<size_t>(chunk_sz) + 2);
      if (st != HttpReadStatus::Ok) return st;
      // Strict RFC 9112 §7.1 chunk terminator validation
      if (rem_buf[p + static_cast<size_t>(chunk_sz)] != '\r' ||
          rem_buf[p + static_cast<size_t>(chunk_sz) + 1] != '\n') {
        return HttpReadStatus::BadRequest;
      }
      req.body.append(rem_buf.data() + p, static_cast<size_t>(chunk_sz));
      p += static_cast<size_t>(chunk_sz) + 2;
      // Compact consumed bytes after each chunk so large chunked streams never double-buffer!
      rem_buf.erase(0, p);
      p = 0;
    }
    return HttpReadStatus::Ok;
  }

  if (has_cl) {
    while (rem_buf.size() < target_len) {
      const auto n = recv_with_stop_poll(s, buf, sizeof(buf), body_timeout_ms, stop_flag);
      if (n <= 0) return HttpReadStatus::BadRequest;
      rem_buf.append(buf, static_cast<size_t>(n));
    }
    req.body = rem_buf.substr(0, target_len);
    if (rem_buf.size() > target_len) carry_buf = rem_buf.substr(target_len);
  } else if (!rem_buf.empty()) {
    carry_buf = std::move(rem_buf);
  }
  return HttpReadStatus::Ok;
}

bool send_http_response_with_cors(NativeSock s,
                                  int status_code,
                                  std::string_view status_text,
                                  std::string_view content_type,
                                  std::string_view body,
                                  std::string_view cors_block,
                                  bool head_only = false,
                                  bool keep_alive = false,
                                  std::string_view extra_headers = "") {
  std::string hdr;
  hdr.reserve(380 + cors_block.size() + extra_headers.size() + (head_only ? 0 : body.size()));
  hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + std::string(status_text) + "\r\n";
  hdr += "Content-Type: " + std::string(content_type) + "\r\n";
  hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  if (keep_alive) {
    hdr += "Connection: keep-alive\r\n";
    hdr += "Keep-Alive: timeout=15, max=100\r\n";
  } else {
    hdr += "Connection: close\r\n";
  }
  hdr.append(extra_headers);
  hdr.append(cors_block);
  hdr += "\r\n";
  if (!head_only) hdr.append(body);
  return send_all(s, hdr);
}

void write_chat_token_logprob_item(vx::JsonWriter& jw, const tok::Tokenizer& tok, const spec::TokenLogprobInfo& info) {
  const std::string bytes = tok.token_to_bytes(info.token_id);
  jw.begin_object();
  jw.key("token").value(bytes);
  jw.key("logprob").value(static_cast<double>(info.logprob));
  jw.key("bytes").begin_array();
  for (unsigned char b : bytes) jw.value(static_cast<int64_t>(b));
  jw.end_array();
  jw.key("top_logprobs").begin_array();
  for (const auto& t : info.top_logprobs) {
    const std::string tb = tok.token_to_bytes(t.id);
    jw.begin_object();
    jw.key("token").value(tb);
    jw.key("logprob").value(static_cast<double>(t.logprob));
    jw.key("bytes").begin_array();
    for (unsigned char b : tb) jw.value(static_cast<int64_t>(b));
    jw.end_array();
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
}

void write_usage_and_telemetry(vx::JsonWriter& jw,
                               int prompt_tokens,
                               int completion_tokens,
                               const spec::SpecResult& res,
                               int reasoning_tokens = 0) {
  jw.key("usage").begin_object();
  jw.key("prompt_tokens").value(prompt_tokens);
  jw.key("completion_tokens").value(completion_tokens);
  jw.key("total_tokens").value(prompt_tokens + completion_tokens);
  jw.key("prompt_tokens_details").begin_object();
  jw.key("cached_tokens").value(res.reused_prefix_tokens);
  jw.end_object();
  jw.key("completion_tokens_details").begin_object();
  jw.key("reasoning_tokens").value(std::max(0, reasoning_tokens));
  jw.end_object();
  jw.end_object();

  jw.key("timings").begin_object();
  jw.key("cache_n").value(res.reused_prefix_tokens);
  jw.key("prompt_n").value(res.prefilled_tokens);
  jw.key("prompt_ms").value(res.prefill_ms);
  jw.key("predicted_n").value(completion_tokens);
  jw.key("predicted_ms").value(res.gen_ms);
  jw.key("predicted_per_second").value(res.tok_per_sec());
  jw.end_object();

  jw.key("meta_info").begin_object();
  jw.key("reused_prefix_tokens").value(res.reused_prefix_tokens);
  jw.key("prefilled_tokens").value(res.prefilled_tokens);
  jw.key("prefill_ms").value(res.prefill_ms);
  jw.key("decode_ms").value(res.gen_ms);
  jw.key("draft_ms").value(res.draft_ms);
  jw.key("decode_tok_per_s").value(res.tok_per_sec());
  jw.key("spec_verify_ct").value(res.rounds);
  jw.key("spec_accept_length").value(res.mean_tau());
  jw.end_object();
}

// Built-in bilingual KO/EN playground HTML is served via `webui_playground_html()` in `server/webui_html.h`.

uint64_t fnv1a_hash_bytes(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ull) {
  uint64_t h = seed;
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

uint64_t hash_vision_embeds(const float* embeds_f32, size_t n_elems) {
  if (!embeds_f32 || n_elems == 0) return 0ull;
  const uint64_t h = fnv1a_hash_bytes(embeds_f32, n_elems * sizeof(float));
  return h ? h : 1ull;
}

uint64_t hash_image_source_key(std::string_view src, bool allow_local_files) {
  uint64_t h = fnv1a_hash_bytes(src.data(), src.size());
  if (allow_local_files && !src.starts_with("data:") && !src.starts_with("http://") && !src.starts_with("https://")) {
    std::error_code ec;
    const std::filesystem::path p = vx::platform::utf8_path(src);
    const auto sz = std::filesystem::file_size(p, ec);
    if (!ec) h = fnv1a_hash_bytes(&sz, sizeof(sz), h);
    const auto mt = std::filesystem::last_write_time(p, ec);
    if (!ec) {
      const auto ticks = mt.time_since_epoch().count();
      h = fnv1a_hash_bytes(&ticks, sizeof(ticks), h);
    }
  }
  return h;
}

void extract_message_content(const JsonValue* content_val,
                             std::string& out_text,
                             std::vector<std::string>& out_images) {
  out_text.clear();
  out_images.clear();
  if (!content_val || content_val->is_null()) return;
  if (content_val->is_string()) {
    out_text = content_val->str;
    return;
  }
  if (content_val->is_array()) {
    for (const auto& part : content_val->arr) {
      if (part.is_string()) {
        out_text += part.str;
      } else if (part.is_object()) {
        const auto* tp = part.find("type");
        const std::string tstr = tp ? tp->as_string("text") : "text";
        if (tstr == "text" || tstr == "input_text" || tstr == "output_text") {
          const auto* tx = part.find("text");
          if (tx && tx->is_string()) out_text += tx->str;
        } else if (tstr == "image_url" || tstr == "image" || tstr == "input_image") {
          std::string src;
          if (const auto* iu = part.find("image_url")) {
            if (iu->is_string()) src = iu->str;
            else if (iu->is_object()) {
              if (const auto* u = iu->find("url"); u && u->is_string()) src = u->str;
            }
          }
          if (src.empty()) {
            if (const auto* u = part.find("url"); u && u->is_string()) src = u->str;
            else if (const auto* im = part.find("image"); im && im->is_string()) src = im->str;
          }
          if (!src.empty()) {
            out_text += kImagePlaceholderSentinel;
            out_images.push_back(std::move(src));
          }
        }
      }
    }
  }
}

using TrackedLogprob = TrackedLogprobT<spec::TokenLogprobInfo>;
using LogprobTracker = LogprobTrackerT<spec::TokenLogprobInfo>;

bool parse_sampling_params(const JsonValue& body,
                           spec::SpecConfig& scfg,
                           int& max_tokens_out,
                           std::string& err_out,
                           int default_max_tokens = 512) {
  scfg.temperature = 0.0f;
  if (const JsonValue* tv = body.find("temperature"); tv && !tv->is_null()) {
    if (!tv->is_number()) { err_out = "'temperature' must be a number"; return false; }
    const double d = tv->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0) {
      err_out = "'temperature' must be finite and >= 0.0";
      return false;
    }
    scfg.temperature = static_cast<float>(d);
  }

  scfg.top_p = 1.0f;
  if (const JsonValue* pv = body.find("top_p"); pv && !pv->is_null()) {
    if (!pv->is_number()) { err_out = "'top_p' must be a number"; return false; }
    const double d = pv->as_double(1.0);
    if (!std::isfinite(d) || d < 0.0 || d > 1.0) {
      err_out = "'top_p' must be finite and in [0.0, 1.0]";
      return false;
    }
    if (d == 0.0) {
      scfg.temperature = 0.0f;
      scfg.top_p = 1.0f;
    } else {
      scfg.top_p = static_cast<float>(d);
    }
  }

  scfg.top_k = 0;
  if (const JsonValue* kv = body.find("top_k"); kv && !kv->is_null()) {
    if (!kv->is_number()) { err_out = "'top_k' must be an integer"; return false; }
    const int64_t k = kv->as_int64(0);
    if (k < -1) { err_out = "'top_k' must be >= -1"; return false; }
    scfg.top_k = (k <= 0) ? 0 : static_cast<int>(std::min<int64_t>(k, 1000000));
  }

  scfg.min_p = 0.0f;
  if (const JsonValue* mp = body.find("min_p"); mp && !mp->is_null()) {
    if (!mp->is_number()) { err_out = "'min_p' must be a number"; return false; }
    const double d = mp->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0 || d > 1.0) {
      err_out = "'min_p' must be finite and in [0.0, 1.0]";
      return false;
    }
    scfg.min_p = static_cast<float>(d);
  }

  scfg.presence_penalty = 0.0f;
  if (const JsonValue* pp = body.find("presence_penalty"); pp && !pp->is_null()) {
    if (!pp->is_number()) { err_out = "'presence_penalty' must be a number"; return false; }
    const double d = pp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'presence_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    scfg.presence_penalty = static_cast<float>(d);
  }

  scfg.frequency_penalty = 0.0f;
  if (const JsonValue* fp = body.find("frequency_penalty"); fp && !fp->is_null()) {
    if (!fp->is_number()) { err_out = "'frequency_penalty' must be a number"; return false; }
    const double d = fp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'frequency_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    scfg.frequency_penalty = static_cast<float>(d);
  }

  scfg.repetition_penalty = 1.0f;
  const JsonValue* rp = body.find("repetition_penalty");
  if (!rp || rp->is_null()) rp = body.find("repeat_penalty");
  if (rp && !rp->is_null()) {
    if (!rp->is_number()) { err_out = "'repetition_penalty' must be a number"; return false; }
    const double d = rp->as_double(1.0);
    if (!std::isfinite(d) || d <= 0.0 || d > 10.0) {
      err_out = "'repetition_penalty' must be finite and in (0.0, 10.0]";
      return false;
    }
    scfg.repetition_penalty = static_cast<float>(d);
  }

  scfg.logit_bias.clear();
  if (const JsonValue* lb = body.find("logit_bias"); lb && !lb->is_null()) {
    if (!lb->is_object()) { err_out = "'logit_bias' must be an object"; return false; }
    for (const auto& [k, v] : lb->obj) {
      if (!v.is_number()) { err_out = "'logit_bias' values must be numbers"; return false; }
      const double b = v.as_double(0.0);
      if (!std::isfinite(b) || b < -100.0 || b > 100.0) {
        err_out = "'logit_bias' values must be in [-100.0, 100.0]";
        return false;
      }
      errno = 0;
      char* endp = nullptr;
      const long long tid = std::strtoll(k.c_str(), &endp, 10);
      if (errno != 0 || !endp || *endp != '\0' || tid < 0 || tid > 10000000) {
        err_out = "'logit_bias' keys must be valid non-negative integer token IDs";
        return false;
      }
      scfg.logit_bias.emplace_back(static_cast<int32_t>(tid), static_cast<float>(b));
    }
  }

  max_tokens_out = default_max_tokens;
  const JsonValue* mt = body.find("max_completion_tokens");
  if (!mt || mt->is_null()) mt = body.find("max_tokens");
  if (mt && !mt->is_null()) {
    if (!mt->is_number()) { err_out = "'max_tokens' must be a positive integer"; return false; }
    const int64_t m = mt->as_int64(-1);
    if (m < 1) { err_out = "'max_tokens' must be >= 1"; return false; }
    max_tokens_out = static_cast<int>(std::min<int64_t>(m, 1048576));
  }

  scfg.ignore_eos = false;
  if (const JsonValue* ie = body.find("ignore_eos"); ie && !ie->is_null()) {
    if (!ie->is_bool()) { err_out = "'ignore_eos' must be a boolean"; return false; }
    scfg.ignore_eos = ie->b;
  }

  scfg.min_tokens = 0;
  if (const JsonValue* mint = body.find("min_tokens"); mint && !mint->is_null()) {
    const bool is_whole_num = mint->is_number() &&
                              (mint->is_int || (std::isfinite(mint->num) && std::floor(mint->num) == mint->num));
    if (!is_whole_num) { err_out = "'min_tokens' must be an integer >= 0"; return false; }
    const int64_t mv = mint->as_int64(-1);
    if (mv < 0) { err_out = "'min_tokens' must be >= 0"; return false; }
    if (mv > static_cast<int64_t>(max_tokens_out)) {
      err_out = "'min_tokens' must be <= max_tokens";
      return false;
    }
    scfg.min_tokens = static_cast<int>(mv);
  }

  if (const JsonValue* sv = body.find("seed"); sv && sv->is_number()) {
    const int64_t raw_seed = sv->as_int64(-1);
    if (raw_seed < 0) {
      scfg.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    } else {
      scfg.seed = static_cast<uint64_t>(raw_seed);
    }
  } else if (scfg.temperature > 0.0f) {
    scfg.seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  } else {
    scfg.seed = 42;
  }
  return true;
}

int32_t resolve_control_token_id(const tok::Tokenizer& tok, std::string_view token_str) {
  // Only match exact vocabulary special/control tokens; NEVER split unrecognized strings into ordinary pieces!
  return tok.find_token_id(token_str);
}

}  // namespace

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<std::shared_ptr<const vision::VisionEncodeResult>>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) {
    if (!img) vx::fail("vision: null encoded image entry");
    if (img->num_merged_tokens <= 0 || img->text_hidden_size <= 0 ||
        img->embeds_f32.size() < static_cast<size_t>(img->num_merged_tokens) * static_cast<size_t>(img->text_hidden_size)) {
      vx::fail("vision: malformed encoded image buffer (tokens={}, hidden={}, elems={})",
               img->num_merged_tokens, img->text_hidden_size, img->embeds_f32.size());
    }
    total_extra += static_cast<size_t>(img->num_merged_tokens + 2);
  }
  expanded_ids_out.reserve(raw_prompt_ids.size() + total_extra);

  size_t img_cursor = 0;
  for (int32_t id : raw_prompt_ids) {
    if (id == vspec.image_token_id && img_cursor < encoded_images.size()) {
      const auto& img = *encoded_images[img_cursor++];
      expanded_ids_out.push_back(vspec.image_start_token_id);
      const int span_off = static_cast<int>(expanded_ids_out.size());
      expanded_ids_out.insert(expanded_ids_out.end(), static_cast<size_t>(img.num_merged_tokens), vspec.image_token_id);
      expanded_ids_out.push_back(vspec.image_end_token_id);
      const size_t used_elems =
          static_cast<size_t>(img.num_merged_tokens) * static_cast<size_t>(img.text_hidden_size);
      mm_spans_out.push_back(engine::MultimodalEmbedSpan{
          span_off,
          img.num_merged_tokens,
          img.embeds_f32.data(),
          img.text_hidden_size,
          img.embeds_f32.size(),
          hash_vision_embeds(img.embeds_f32.data(), used_elems),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) {
    if (img.num_merged_tokens <= 0 || img.text_hidden_size <= 0 ||
        img.embeds_f32.size() < static_cast<size_t>(img.num_merged_tokens) * static_cast<size_t>(img.text_hidden_size)) {
      vx::fail("vision: malformed encoded image buffer (tokens={}, hidden={}, elems={})",
               img.num_merged_tokens, img.text_hidden_size, img.embeds_f32.size());
    }
    total_extra += static_cast<size_t>(img.num_merged_tokens + 2);
  }
  expanded_ids_out.reserve(raw_prompt_ids.size() + total_extra);

  size_t img_cursor = 0;
  for (int32_t id : raw_prompt_ids) {
    if (id == vspec.image_token_id && img_cursor < encoded_images.size()) {
      const auto& img = encoded_images[img_cursor++];
      expanded_ids_out.push_back(vspec.image_start_token_id);
      const int span_off = static_cast<int>(expanded_ids_out.size());
      expanded_ids_out.insert(expanded_ids_out.end(), static_cast<size_t>(img.num_merged_tokens), vspec.image_token_id);
      expanded_ids_out.push_back(vspec.image_end_token_id);
      const size_t used_elems =
          static_cast<size_t>(img.num_merged_tokens) * static_cast<size_t>(img.text_hidden_size);
      mm_spans_out.push_back(engine::MultimodalEmbedSpan{
          span_off,
          img.num_merged_tokens,
          img.embeds_f32.data(),
          img.text_hidden_size,
          img.embeds_f32.size(),
          hash_vision_embeds(img.embeds_f32.data(), used_elems),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

std::string OpenAIServer::cors_headers_block() const {
  const std::string low = ascii_lower(trim_sv(cfg_.cors_origin));
  if (low.empty() || low == "none") return {};
  return "Access-Control-Allow-Origin: " + cfg_.cors_origin + "\r\n"
         "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, "
         "openai-beta, x-stainless-lang, x-stainless-package-version, x-stainless-os, x-stainless-arch, "
         "x-stainless-runtime, x-stainless-runtime-version, x-stainless-retry-count, x-stainless-timeout\r\n"
         "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n";
}

bool OpenAIServer::send_http_response_impl(uintptr_t sock_handle,
                                           int status_code,
                                           std::string_view status_text,
                                           std::string_view content_type,
                                           std::string_view body,
                                           bool head_only,
                                           bool keep_alive,
                                           std::string_view extra_headers) const {
  return send_http_response_with_cors(static_cast<NativeSock>(sock_handle), status_code, status_text,
                                      content_type, body, cors_headers_block(), head_only, keep_alive, extra_headers);
}

bool OpenAIServer::send_json_error_impl(uintptr_t sock_handle,
                                        int status_code,
                                        std::string_view status_text,
                                        std::string_view message,
                                        bool keep_alive,
                                        std::string_view err_type,
                                        std::string_view err_code,
                                        std::string_view extra_headers) const {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("error").begin_object();
  jw.key("message").value(message);
  jw.key("type").value(status_code >= 500 ? "server_error" : err_type);
  if (!err_code.empty()) {
    jw.key("code").value(err_code);
  } else {
    jw.key("code").value(status_code);
  }
  jw.end_object();
  jw.end_object();
  return send_http_response_impl(sock_handle, status_code, status_text, "application/json; charset=utf-8",
                                 jw.str(), false, keep_alive, extra_headers);
}

std::unique_ptr<OpenAIServer::ActiveRuntime> OpenAIServer::build_active_runtime(std::unique_ptr<LoadedModelRuntime> rt) {
  if (!rt) return nullptr;
  rt->sync_raw_ptrs();
  if (!rt->target_ptr || !rt->tok_ptr) {
    vx::fail("OpenAIServer: LoadedModelRuntime missing target engine or tokenizer");
  }
  auto& target = *rt->target_ptr;
  auto* companion = rt->companion_ptr;
  auto* dflash = rt->dflash_ptr;
  auto* vision = rt->vision_ptr;
  const auto& tok = *rt->tok_ptr;

  if (companion && companion->spec().n_vocab != target.spec().n_vocab) {
    vx::fail("OpenAIServer: companion drafter n_vocab ({}) != target n_vocab ({})",
             companion->spec().n_vocab, target.spec().n_vocab);
  }
  if (vision && vision->spec().text_hidden_size != target.spec().n_embd) {
    vx::fail("OpenAIServer: vision encoder text_hidden_size ({}) != target n_embd ({})",
             vision->spec().text_hidden_size, target.spec().n_embd);
  }
  if (rt->model_id.empty()) rt->model_id = cfg_.model_id.empty() ? target.spec().name : cfg_.model_id;
  if (rt->max_context <= 0) rt->max_context = cfg_.max_context;
  if (rt->default_spec_window <= 0) rt->default_spec_window = cfg_.default_spec_window;
  if (rt->family.empty()) rt->family = model::family_name(target.spec().family);
  if (rt->size_bytes == 0) rt->size_bytes = target.spec().total_model_bytes();
  if (rt->vram_bytes == 0) rt->vram_bytes = target.spec().total_model_bytes();

  auto ar = std::make_unique<ActiveRuntime>();
  ar->owned = std::move(rt);
  const auto fam = target.spec().family;
  if (fam == model::Family::MuseGlimmer) {
    ar->start_tok_id = resolve_control_token_id(tok, "<|start|>");
    ar->thought_end_tok_id = resolve_control_token_id(tok, "<|eom|>");
    ar->content_start_tok_id = resolve_control_token_id(tok, "<|message|>");
  } else if (fam == model::Family::Gemma4) {
    ar->thought_end_tok_id = resolve_control_token_id(tok, "<channel|>");
    ar->gemma4_ctrl.channel_open_id = resolve_control_token_id(tok, "<|channel>");
    ar->gemma4_ctrl.channel_close_id = ar->thought_end_tok_id;
    ar->gemma4_ctrl.tool_call_open_id = resolve_control_token_id(tok, "<|tool_call>");
    ar->gemma4_ctrl.tool_call_close_id = resolve_control_token_id(tok, "<tool_call|>");
    ar->gemma4_ctrl.tool_resp_open_id = resolve_control_token_id(tok, "<|tool_response>");
    ar->gemma4_ctrl.tool_resp_close_id = resolve_control_token_id(tok, "<tool_response|>");
    ar->gemma4_ctrl.quote_escape_id = resolve_control_token_id(tok, "<|\"|>");
  }
  ar->think_ids = ThinkSpecialIds::resolve(tok);
  ar->extra_eos_ids = collect_model_extra_eos(target.spec(), tok);
  ar->all_end_toks = ar->extra_eos_ids;
  if (tok.eos_id() >= 0 &&
      std::find(ar->all_end_toks.begin(), ar->all_end_toks.end(), tok.eos_id()) == ar->all_end_toks.end()) {
    ar->all_end_toks.push_back(tok.eos_id());
  }
  ar->scheduler = std::make_unique<spec::ContinuousBatchScheduler>(
      target, companion, dflash, cfg_.prefill_chunk_size, cfg_.max_pending_jobs, ar->owned->auto_verify_rows);
  return ar;
}

OpenAIServer::OpenAIServer(ServerConfig cfg)
    : cfg_(std::move(cfg)),
      response_store_(std::make_unique<ResponseStateStore>(256)) {}

OpenAIServer::OpenAIServer(engine::HybridDenseEngine& target,
                           engine::HybridDenseEngine* companion_drafter,
                           spec::DFlashDrafter* dflash_drafter,
                           const tok::Tokenizer& tokenizer,
                           ServerConfig cfg,
                           vision::VisionEncoder* vision_encoder)
    : cfg_(std::move(cfg)),
      response_store_(std::make_unique<ResponseStateStore>(256)) {
  auto rt = std::make_unique<LoadedModelRuntime>();
  rt->model_id = cfg_.model_id;
  rt->max_context = cfg_.max_context;
  rt->default_spec_window = cfg_.default_spec_window;
  rt->target_ptr = &target;
  rt->companion_ptr = companion_drafter;
  rt->dflash_ptr = dflash_drafter;
  rt->vision_ptr = vision_encoder;
  rt->tok_ptr = &tokenizer;
  install_runtime(std::move(rt));
}

OpenAIServer::~OpenAIServer() {
  request_stop();
  std::unique_lock<std::mutex> lk(clients_mu_);
  clients_cv_.wait(lk, [&]() { return active_clients_.load() == 0; });
  unload_runtime();
}

void OpenAIServer::set_loading_state(bool loading, std::string pending_model, std::string load_error) {
  {
    std::lock_guard<std::mutex> clk(catalog_mu_);
    pending_model_ = loading ? std::move(pending_model) : std::string{};
    load_error_ = std::move(load_error);
  }
  loading_.store(loading);
}

bool OpenAIServer::load_initial_runtime(const std::string& model_id,
                                        std::function<std::unique_ptr<LoadedModelRuntime>()> loader,
                                        std::string& err_out) {
  err_out.clear();
  std::lock_guard<std::mutex> slk(swap_mu_);
  set_loading_state(true, model_id, {});
  try {
    std::unique_ptr<LoadedModelRuntime> loaded = loader ? loader() : nullptr;
    if (!loaded) {
      err_out = "Initial model loader returned null runtime";
      set_loading_state(false, {}, err_out);
      return false;
    }
    if (loaded->model_id.empty()) loaded->model_id = model_id;
    install_runtime(std::move(loaded));
    return true;
  } catch (const std::exception& e) {
    err_out = e.what();
    set_loading_state(false, {}, err_out);
    return false;
  }
}

void OpenAIServer::install_runtime(std::unique_ptr<LoadedModelRuntime> rt) {
  auto next_ar = build_active_runtime(std::move(rt));
  std::string new_id;
  int new_ctx = cfg_.max_context;
  int new_nlayer = 0, new_nembd = 0;
  std::string new_fam;
  uint64_t new_sz = 0;
  if (next_ar) {
    new_id = next_ar->model_id();
    new_ctx = next_ar->max_context();
    new_nlayer = next_ar->target().spec().n_layer;
    new_nembd = next_ar->target().spec().n_embd;
    new_fam = next_ar->owned->family;
    new_sz = next_ar->owned->size_bytes;
  }
  std::unique_ptr<ActiveRuntime> old_ar;
  {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    old_ar = std::move(active_rt_);
    active_rt_ = std::move(next_ar);
  }
  if (old_ar && old_ar->scheduler) old_ar->scheduler->stop();
  old_ar.reset();

  {
    std::lock_guard<std::mutex> clk(catalog_mu_);
    bool found = false;
    for (auto& c : catalog_) {
      c.loaded = (!new_id.empty() && c.id == new_id);
      if (c.loaded) {
        found = true;
        c.context_length = new_ctx;
        if (c.n_layer <= 0) c.n_layer = new_nlayer;
        if (c.n_embd <= 0) c.n_embd = new_nembd;
        if (c.family.empty()) c.family = new_fam;
        if (c.size_bytes == 0) c.size_bytes = new_sz;
      }
    }
    if (!found && !new_id.empty() && catalog_.empty()) {
      ModelCatalogInfo info;
      info.id = new_id;
      info.family = new_fam;
      info.n_layer = new_nlayer;
      info.n_embd = new_nembd;
      info.context_length = new_ctx;
      info.size_bytes = new_sz;
      info.loaded = true;
      catalog_.push_back(std::move(info));
    }
    pending_model_.clear();
    load_error_.clear();
  }
  loading_.store(false);
}

void OpenAIServer::unload_runtime() {
  std::unique_ptr<ActiveRuntime> old_ar;
  {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    old_ar = std::move(active_rt_);
  }
  if (old_ar && old_ar->scheduler) old_ar->scheduler->stop();
  old_ar.reset();
  {
    std::lock_guard<std::mutex> clk(catalog_mu_);
    for (auto& c : catalog_) c.loaded = false;
  }
}

void OpenAIServer::set_model_catalog(std::vector<ModelCatalogInfo> catalog) {
  std::string cur_id = active_model_id();
  std::lock_guard<std::mutex> clk(catalog_mu_);
  catalog_ = std::move(catalog);
  for (auto& c : catalog_) c.loaded = (!cur_id.empty() && c.id == cur_id);
}

void OpenAIServer::set_model_loader(RouterModelLoader loader) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  model_loader_ = std::move(loader);
}

std::string OpenAIServer::active_model_id() const {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  return active_rt_ ? active_rt_->model_id() : std::string{};
}

bool OpenAIServer::catalog_contains(const std::string& model_id) const {
  if (model_id.empty()) return false;
  std::lock_guard<std::mutex> clk(catalog_mu_);
  for (const auto& c : catalog_) {
    if (c.id == model_id) return true;
  }
  return false;
}

bool OpenAIServer::acquire_model_runtime(const std::string& requested_model,
                                         std::shared_lock<std::shared_mutex>& rlk_out,
                                         std::string& err_out,
                                         int& http_status_out) {
  rlk_out = {};
  err_out.clear();
  http_status_out = 200;

  while (true) {
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (loading_.load()) {
        rlk.unlock();
        if (!cfg_.router_mode) {
          http_status_out = 503;
          err_out = "Model is currently loading; retry shortly";
          return false;
        }
        // In Router Mode, serialize behind the active initial load or swap so two loaders NEVER run on GPU simultaneously!
        {
          std::lock_guard<std::mutex> slk(swap_mu_);
        }
        if (stop_requested_.load()) {
          http_status_out = 503;
          err_out = "Server is shutting down";
          return false;
        }
        continue;
      }
      if (active_rt_) {
        if (requested_model.empty() || !cfg_.router_mode || requested_model == active_rt_->model_id()) {
          if (active_rt_->scheduler && active_rt_->scheduler->has_fatal_error()) {
            http_status_out = 503;
            err_out = active_rt_->scheduler->fatal_error();
            return false;
          }
          rlk_out = std::move(rlk);  // P1-7: Keep shared_lock held atomically across inference!
          return true;
        }
      }
    }

    // Slow path: acquire swap_mu_, re-verify under runtime_mu_, validate catalog BEFORE unloading live model!
    std::lock_guard<std::mutex> slk(swap_mu_);
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (active_rt_) {
        if (requested_model.empty() || !cfg_.router_mode || requested_model == active_rt_->model_id()) {
          if (active_rt_->scheduler && active_rt_->scheduler->has_fatal_error()) {
            http_status_out = 503;
            err_out = active_rt_->scheduler->fatal_error();
            return false;
          }
          rlk_out = std::move(rlk);
          return true;
        }
      }
    }
    if (!model_loader_) {
      http_status_out = 503;
      err_out = "No model is currently loaded";
      return false;
    }
    std::string target_id = requested_model;
    if (target_id.empty()) {
      std::lock_guard<std::mutex> clk(catalog_mu_);
      if (!catalog_.empty()) target_id = catalog_.front().id;
    }
    if (target_id.empty()) {
      http_status_out = 503;
      err_out = "No model specified and catalog is empty";
      return false;
    }
    // P1-6: Validate target_id exists in catalog BEFORE calling unload_runtime() so unknown model B
    // returns 404 while preserving live model A!
    if (!catalog_contains(target_id)) {
      http_status_out = 404;
      err_out = "Model not found: " + target_id;
      return false;
    }
    // Free previous GPU runtime BEFORE loading the new model so 100% of VRAM is available.
    // `unload_runtime()` acquires `unique_lock<shared_mutex>(runtime_mu_)`, draining all in-flight leases first!
    unload_runtime();
    set_loading_state(true, target_id);
    std::unique_ptr<LoadedModelRuntime> next_rt;
    try {
      next_rt = model_loader_(target_id, err_out);
    } catch (const std::exception& e) {
      err_out = e.what();
    }
    if (!next_rt) {
      set_loading_state(false, {}, err_out);
      if (err_out.empty()) err_out = "Failed to load model: " + target_id;
      http_status_out = 500;
      return false;
    }
    install_runtime(std::move(next_rt));
    // Re-loop to acquire shared_lock on runtime_mu_ and re-verify active_rt_->model_id() matches!
  }
}

void OpenAIServer::request_stop() {
  stop_requested_.store(true);
  const uintptr_t raw = listen_sock_.exchange(~static_cast<uintptr_t>(0));
  if (raw != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(raw));
  }
}

bool OpenAIServer::bind_listening_socket() {
  if (listen_sock_.load() != ~static_cast<uintptr_t>(0)) return true;
  if (!is_loopback_host(cfg_.host) && cfg_.api_key.empty() && !cfg_.allow_unauthenticated) {
    vx::fail("OpenAIServer: refusing to listen on {} without an API key (--api-key <key>, VX_API_KEY, or explicit --allow-unauthenticated): only localhost is open by default",
             cfg_.host);
  }
  for (unsigned char ch : cfg_.cors_origin) {
    if (ch < 0x20 || ch == 0x7f) vx::fail("OpenAIServer: invalid control character in --cors-allow-origin");
  }
  ensure_sockets_init();
  stop_requested_.store(false);

  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_PASSIVE;

  const std::string port_str = std::to_string(cfg_.port);
  std::string bind_host = cfg_.host;
  if (bind_host.size() >= 2 && bind_host.front() == '[' && bind_host.back() == ']') {
    bind_host = bind_host.substr(1, bind_host.size() - 2);
  }
  const char* node = (bind_host.empty() || bind_host == "*") ? "0.0.0.0" : bind_host.c_str();
  struct addrinfo* res_ai = nullptr;
  const int gai = ::getaddrinfo(node, port_str.c_str(), &hints, &res_ai);
  if (gai != 0 || !res_ai) {
    vx::fail("OpenAIServer: getaddrinfo({}:{}) failed (rc={})", node, cfg_.port, gai);
  }

  NativeSock lsock = kInvalidSock;
  int last_os_err = 0;
  for (struct addrinfo* ai = res_ai; ai != nullptr; ai = ai->ai_next) {
    NativeSock cand = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (cand == kInvalidSock) {
#if defined(_WIN32)
      last_os_err = static_cast<int>(::WSAGetLastError());
#else
      last_os_err = errno;
#endif
      continue;
    }

    int opt = 1;
#if defined(_WIN32)
    (void)::setsockopt(cand, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    (void)::setsockopt(cand, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
    if (ai->ai_family == AF_INET6 && cfg_.host == "::") {
      int v6only = 0;
#if defined(_WIN32)
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&v6only), sizeof(v6only));
#else
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
#endif
    }
    if (::bind(cand, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0 && ::listen(cand, 256) == 0) {
      lsock = cand;
      break;
    }
#if defined(_WIN32)
    last_os_err = static_cast<int>(::WSAGetLastError());
#else
    last_os_err = errno;
#endif
    close_native_sock(cand);
  }
  ::freeaddrinfo(res_ai);

  if (lsock == kInvalidSock) {
    vx::fail("{}", format_dense_bind_error(cfg_.host, cfg_.port, last_os_err));
  }
  listen_sock_.store(static_cast<uintptr_t>(lsock));
  return true;
}

void OpenAIServer::serve_forever() {
  bind_listening_socket();
  const NativeSock lsock = static_cast<NativeSock>(listen_sock_.load());
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (active_rt_) {
      const auto& t = active_rt_->target();
      std::printf("[SERVER] CUDAXceed Dense HTTP/1.1 + SSE Server listening on http://%s:%u (max_slots=%d%s%s)\n",
                  cfg_.host.c_str(), static_cast<unsigned>(cfg_.port), t.max_slots(),
                  t.uses_paged_kv() ? ", Paged+RadixKV" : "",
                  t.kv_xq_bits() == 2 ? ", XQ-KV2"
                      : (t.kv_xq_bits() == 3 ? ", XQ-KV3"
                          : (t.kv_xq_bits() == 4 ? ", XQ-KV4"
                              : (t.uses_fp4_kv() ? ", FP4-KV" : (t.uses_int8_kv() ? ", INT8-KV" : ", FP16-KV")))));
    } else {
      std::printf("[SERVER] CUDAXceed Dense HTTP/1.1 + SSE Server listening on http://%s:%u (%s)\n",
                  cfg_.host.c_str(), static_cast<unsigned>(cfg_.port),
                  loading_.load() ? "loading model..." : (cfg_.router_mode ? "router mode" : "standby"));
    }
  }
  std::printf("[SERVER]   * WebUI Playground : http://%s:%u/  (and /ui)\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * OpenAI APIs      : /v1/models, /v1/chat/completions, /v1/completions, /v1/responses, /v1/embeddings\n");
  std::printf("[SERVER]   * Anthropic APIs   : /v1/messages, /v1/messages/count_tokens\n");
  std::printf("[SERVER]   * Ollama APIs      : /api/tags, /api/show, /api/ps, /api/version, /api/chat, /api/generate, /api/embed, /api/embeddings\n");
  std::printf("[SERVER]   * Control/Metrics  : /health, /version, /props, /slots, /metrics, /v1/models/load, /v1/models/unload\n");
  std::fflush(stdout);

  while (!stop_requested_.load()) {
#if defined(_WIN32)
    WSAPOLLFD pfd{};
    pfd.fd = lsock;
    pfd.events = POLLRDNORM;
    const int prc = ::WSAPoll(&pfd, 1, 200);
#else
    struct pollfd pfd{};
    pfd.fd = lsock;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, 200);
#endif
    if (prc == 0) continue;
    if (prc < 0) {
      if (stop_requested_.load()) break;
      continue;
    }

    sockaddr_storage cli_addr{};
#if defined(_WIN32)
    int cli_len = sizeof(cli_addr);
#else
    socklen_t cli_len = sizeof(cli_addr);
#endif
    const NativeSock csock = ::accept(lsock, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
    if (csock == kInvalidSock) {
      if (stop_requested_.load()) break;
      continue;
    }

    int nodelay = 1;
#if defined(_WIN32)
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
    set_socket_recv_timeout(csock, kActiveRecvTimeoutMs);
    set_socket_send_timeout(csock, kSendTimeoutMs);

    if (active_clients_.load() >= kMaxConcurrentClients) {
      send_json_error_impl(static_cast<uintptr_t>(csock), 503, "Service Unavailable", "Too many concurrent connections", false);
      close_native_sock(csock);
      continue;
    }

    auto release_client = [this]() {
      std::lock_guard<std::mutex> lk(clients_mu_);
      if (active_clients_.fetch_sub(1) == 1) {
        clients_cv_.notify_all();
      }
    };
    {
      std::lock_guard<std::mutex> lk(clients_mu_);
      active_clients_.fetch_add(1);
    }
    try {
      std::thread([this, csock, release_client]() {
        struct ActiveGuard {
          decltype(release_client) fn;
          ~ActiveGuard() { fn(); }
        } guard{release_client};
        this->handle_client(static_cast<uintptr_t>(csock));
      }).detach();
    } catch (const std::exception&) {
      release_client();
      try {
        send_json_error_impl(static_cast<uintptr_t>(csock), 503, "Service Unavailable",
                             "Unable to spawn client handler thread", false);
      } catch (...) {
      }
      close_native_sock(csock);
      continue;
    }
  }

  const uintptr_t rem = listen_sock_.exchange(~static_cast<uintptr_t>(0));
  if (rem != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(rem));
  }

  std::unique_lock<std::mutex> lk(clients_mu_);
  clients_cv_.wait(lk, [&]() { return active_clients_.load() == 0; });
}

void OpenAIServer::handle_client(uintptr_t sock_handle) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  struct SockCleanup {
    NativeSock s;
    ~SockCleanup() {
      if (s != kInvalidSock) {
#if defined(_WIN32)
        (void)::shutdown(s, SD_SEND);
#else
        (void)::shutdown(s, SHUT_WR);
#endif
        close_native_sock(s);
      }
    }
  } cleanup{csock};

  std::string carry_buf;
  const size_t max_body_bytes = cfg_.max_http_body_bytes > 0 ? cfg_.max_http_body_bytes : kDefaultMaxHttpBodyBytes;
  for (int req_idx = 0; req_idx < kKeepAliveMaxReqs && !stop_requested_.load(); ++req_idx) {
    const int hdr_timeout_ms = (req_idx == 0) ? kActiveRecvTimeoutMs : kKeepAliveTimeoutMs;
    set_socket_recv_timeout(csock, kActiveRecvTimeoutMs);

    HttpRequest req;
    const HttpReadStatus rstat = read_http_request(
        csock, req, carry_buf, stop_requested_, hdr_timeout_ms, kActiveRecvTimeoutMs, max_body_bytes);
    if (rstat == HttpReadStatus::Closed) return;
    if (rstat == HttpReadStatus::PayloadTooLarge) {
      const size_t lim_mib = std::max<size_t>(1, max_body_bytes >> 20);
      (void)send_json_error_impl(sock_handle, 413, "Payload Too Large",
                                 "Request body exceeds " + std::to_string(lim_mib) + " MiB limit", false);
      return;
    }
    if (rstat == HttpReadStatus::BadRequest) {
      (void)send_json_error_impl(sock_handle, 400, "Bad Request", "Malformed HTTP request", false);
      return;
    }

    const bool keep_alive = wants_keep_alive(req) && (req_idx + 1 < kKeepAliveMaxReqs) && !stop_requested_.load();
    const std::string cors_low = ascii_lower(trim_sv(cfg_.cors_origin));
    const bool cors_enabled = !cors_low.empty() && cors_low != "none";
    const bool is_health_path = (req.path == "/health" || req.path == "/v1/health");

    if (is_health_path) {
      if (req.method == "OPTIONS" && cors_enabled) {
        if (!send_http_response_impl(sock_handle, 204, "No Content", "text/plain; charset=utf-8", "", false, keep_alive) ||
            !keep_alive) {
          return;
        }
        continue;
      }
      if (req.method != "GET" && req.method != "HEAD") {
        if (!send_json_error_impl(sock_handle, 405, "Method Not Allowed", "method not allowed on /health",
                                  keep_alive, "invalid_request_error", "method_not_allowed", "Allow: GET, HEAD\r\n") ||
            !keep_alive) {
          return;
        }
        continue;
      }
    } else if (cfg_.api_key.empty() && is_loopback_host(cfg_.host)) {
      // Localhost DNS-rebinding & Browser CSRF guards (100% parity with MoE HttpServer).
      const size_t n_host = req.header_count("host");
      const std::string raw_host = req.header("host");
      const std::string host_hdr = strip_host_port(raw_host);
      if (n_host > 1 || (n_host == 0 && req.http_version == "HTTP/1.1") ||
          (n_host > 0 && (raw_host.empty() || host_hdr.empty() || !is_loopback_host(host_hdr)))) {
        if (!send_json_error_impl(
                sock_handle, 403, "Forbidden",
                "forbidden Host header on unauthenticated loopback listener (DNS rebinding guard); pass --host <addr> and --api-key <key> when serving via Docker or a reverse proxy",
                keep_alive, "invalid_request_error", "forbidden_host") ||
            !keep_alive) {
          return;
        }
        continue;
      }
      if (req.method == "OPTIONS" && cors_enabled) {
        if (!send_http_response_impl(sock_handle, 204, "No Content", "text/plain; charset=utf-8", "", false, keep_alive) ||
            !keep_alive) {
          return;
        }
        continue;
      }
      const std::string origin_hdr = req.header("origin");
      if (!origin_hdr.empty()) {
        const bool same_orig = !raw_host.empty() && is_same_origin(origin_hdr, raw_host);
        const bool cors_ok = cors_enabled && (cfg_.cors_origin == "*" || cfg_.cors_origin == origin_hdr);
        if (!same_orig && !cors_ok) {
          if (!send_json_error_impl(
                  sock_handle, 403, "Forbidden",
                  "cross-origin browser request blocked on unauthenticated localhost; pass --cors-allow-origin <origin> or --api-key <key>",
                  keep_alive, "invalid_request_error", "forbidden_origin") ||
              !keep_alive) {
            return;
          }
          continue;
        }
      }
      if (req.method == "POST" && !req.body.empty()) {
        const std::string ct = media_type_essence(req.header("content-type"));
        if (ct != "application/json") {
          if (!send_json_error_impl(sock_handle, 415, "Unsupported Media Type",
                                    "Content-Type must be application/json on POST endpoints",
                                    keep_alive, "invalid_request_error", "unsupported_media_type") ||
              !keep_alive) {
            return;
          }
          continue;
        }
      }
    } else if (req.method == "OPTIONS" && cors_enabled) {
      if (!send_http_response_impl(sock_handle, 204, "No Content", "text/plain; charset=utf-8", "", false, keep_alive) ||
          !keep_alive) {
        return;
      }
      continue;
    }

    if (req.method == "OPTIONS") {
      if (!send_http_response_impl(sock_handle, 204, "No Content", "text/plain; charset=utf-8", "", false, keep_alive) ||
          !keep_alive) {
        return;
      }
      continue;
    }

    const bool is_public_route =
        ((req.method == "GET" || req.method == "HEAD") &&
         (req.path == "/" || req.path == "/index.html" || req.path == "/ui" ||
          req.path == "/health" || req.path == "/v1/health" ||
          req.path == "/version" || req.path == "/api/version"));

    if (!cfg_.api_key.empty() && !is_public_route) {
      const bool bearer_ok = verify_bearer_auth(req.header("authorization"), cfg_.api_key);
      const bool xkey_ok = constant_time_equal(trim_sv(req.header("x-api-key")), cfg_.api_key);
      if (!bearer_ok && !xkey_ok) {
        const bool is_anthropic_path =
            (req.path == "/v1/messages" || req.path == "/messages" ||
             req.path == "/v1/messages/count_tokens" || req.path.starts_with("/v1/messages/"));
        bool sent = false;
        if (is_anthropic_path) {
          sent = send_http_response_impl(
              sock_handle, 401, "Unauthorized", "application/json; charset=utf-8",
              format_anthropic_error("authentication_error",
                                     "Invalid or missing API key (Authorization: Bearer or x-api-key)"),
              false, keep_alive);
        } else {
          sent = send_json_error_impl(sock_handle, 401, "Unauthorized",
                                      "Invalid or missing API key (Authorization: Bearer or x-api-key)",
                                      keep_alive, "invalid_request_error", "invalid_api_key");
        }
        if (!sent || !keep_alive) return;
        continue;
      }
    }

    bool ok_continue = false;
    if ((req.method == "GET" || req.method == "HEAD") &&
        (req.path == "/" || req.path == "/index.html" || req.path == "/ui")) {
      const bool wants_html = (req.path == "/ui" || req.path == "/index.html" ||
                               ascii_lower(req.header("accept")).find("text/html") != std::string::npos);
      if (wants_html) {
        ok_continue = send_http_response_impl(sock_handle, 200, "OK", "text/html; charset=utf-8",
                                              webui_playground_html(), req.method == "HEAD", keep_alive);
      } else {
        ok_continue = send_http_response_impl(sock_handle, 200, "OK", "text/plain; charset=utf-8",
                                              "Ollama is running", req.method == "HEAD", keep_alive);
      }
    } else if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/health" || req.path == "/v1/health")) {
      if (loading_.load()) {
        std::string pend;
        {
          std::lock_guard<std::mutex> clk(catalog_mu_);
          pend = pending_model_;
        }
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("status").value("loading");
        if (!pend.empty()) jw.key("model").value(pend);
        jw.end_object();
        ok_continue = send_http_response_impl(sock_handle, 503, "Service Unavailable",
                                              "application/json; charset=utf-8", jw.str(),
                                              req.method == "HEAD", keep_alive);
      } else {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        if (active_rt_ && active_rt_->scheduler && active_rt_->scheduler->has_fatal_error()) {
          vx::JsonWriter jw;
          jw.begin_object();
          jw.key("status").value("error");
          jw.key("loaded").value(false);
          jw.key("router_mode").value(cfg_.router_mode);
          jw.key("model").value(active_rt_->model_id());
          jw.key("error").value(active_rt_->scheduler->fatal_error());
          jw.end_object();
          ok_continue = send_http_response_impl(sock_handle, 503, "Service Unavailable",
                                                "application/json; charset=utf-8", jw.str(),
                                                req.method == "HEAD", keep_alive);
        } else {
          vx::JsonWriter jw;
          jw.begin_object();
          jw.key("status").value("ok");
          jw.key("loaded").value(active_rt_ != nullptr);
          jw.key("router_mode").value(cfg_.router_mode);
          if (active_rt_) {
            const auto m = active_rt_->scheduler->snapshot_metrics();
            jw.key("model").value(active_rt_->model_id());
            jw.key("family").value(model::family_name(active_rt_->target().spec().family));
            jw.key("dflash").value(active_rt_->dflash() != nullptr);
            jw.key("vision").value(active_rt_->vision() != nullptr);
            if (active_rt_->vision()) {
              jw.key("vision_mode").value(vision::vision_mode_name(active_rt_->vision()->placement().effective_mode));
              jw.key("vision_vram_layers").value(active_rt_->vision()->placement().vram_layers);
              jw.key("vision_total_layers").value(active_rt_->vision()->placement().total_layers);
            }
            jw.key("max_slots").value(m.max_slots);
            jw.key("active_slots").value(m.active_slots);
            jw.key("queued_requests").value(m.queued_requests);
            jw.key("paged_kv").value(m.uses_paged_kv);
            jw.key("kv_mode").value(
                m.kv_xq_bits == 2 ? "xq2"
                    : (m.kv_xq_bits == 3 ? "xq3"
                        : (m.kv_xq_bits == 4 ? "xq4"
                            : (m.uses_fp4_kv ? "fp4" : (m.uses_int8_kv ? "int8" : "fp16")))));
            jw.key("spec_window").value(active_rt_->owned->default_spec_window > 0
                                            ? active_rt_->owned->default_spec_window
                                            : cfg_.default_spec_window);
            jw.key("max_context").value(active_rt_->max_context());
            jw.key("default_max_tokens").value(cfg_.resolve_default_max_tokens(active_rt_->max_context()));
            double kv_used_pct = 0.0;
            if (m.uses_paged_kv && m.paged_kv.blocks_total > 0) {
              kv_used_pct = std::round((1000.0 * static_cast<double>(std::clamp(m.paged_kv.blocks_active, 0, m.paged_kv.blocks_total))) /
                                       static_cast<double>(m.paged_kv.blocks_total)) /
                            10.0;
            } else if (m.max_slots > 0) {
              kv_used_pct = std::round((1000.0 * static_cast<double>(std::clamp(m.active_slots, 0, m.max_slots))) /
                                       static_cast<double>(m.max_slots)) /
                            10.0;
            }
            jw.key("kv_used_pct").value(kv_used_pct);
          }
          jw.end_object();
          ok_continue = send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                                jw.str(), req.method == "HEAD", keep_alive);
        }
      }
    } else if ((req.method == "GET" || req.method == "HEAD") && req.path == "/props") {
      ok_continue = handle_props(sock_handle, req.method == "HEAD", keep_alive);
    } else if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/slots" || req.path == "/v1/slots")) {
      ok_continue = handle_slots(sock_handle, req.method == "HEAD", keep_alive);
    } else if ((req.method == "GET" || req.method == "HEAD") && req.path == "/metrics") {
      ok_continue = handle_metrics(sock_handle, req.method == "HEAD", keep_alive);
    } else if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
      const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
      std::vector<ModelCatalogInfo> cat_copy;
      {
        std::lock_guard<std::mutex> clk(catalog_mu_);
        cat_copy = catalog_;
      }
      const std::string active_id = active_model_id();
      int active_ctx = cfg_.max_context;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        if (active_rt_) active_ctx = active_rt_->max_context();
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("object").value("list");
      jw.key("data").begin_array();
      bool saw_active = false;
      for (const auto& c : cat_copy) {
        const bool is_ld = (!active_id.empty() && c.id == active_id);
        if (is_ld) saw_active = true;
        const int ctx_len = (is_ld && active_ctx > 0) ? active_ctx : (c.context_length > 0 ? c.context_length : active_ctx);
        jw.begin_object();
        jw.key("id").value(c.id);
        jw.key("object").value("model");
        jw.key("created").value(now_s);
        jw.key("owned_by").value("cudaxceed");
        jw.key("loaded").value(is_ld);
        if (ctx_len > 0) {
          jw.key("context_length").value(ctx_len);
          jw.key("max_model_len").value(ctx_len);
        }
        if (c.size_bytes > 0) jw.key("size_bytes").value(c.size_bytes);
        if (!c.quantization.empty()) jw.key("quantization").value(c.quantization);
        jw.end_object();
      }
      if (!saw_active && !active_id.empty()) {
        jw.begin_object();
        jw.key("id").value(active_id);
        jw.key("object").value("model");
        jw.key("created").value(now_s);
        jw.key("owned_by").value("cudaxceed");
        jw.key("loaded").value(true);
        if (active_ctx > 0) {
          jw.key("context_length").value(active_ctx);
          jw.key("max_model_len").value(active_ctx);
        }
        jw.end_object();
      }
      jw.end_array();
      jw.end_object();
      ok_continue = send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                            jw.str(), false, keep_alive);
    } else if (req.method == "POST" && req.path == "/v1/models/load") {
      ok_continue = handle_models_load(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/v1/models/unload") {
      ok_continue = handle_models_unload(sock_handle, keep_alive);
    } else if (req.method == "GET" && req.path.starts_with("/v1/models/")) {
      const std::string req_mid = req.path.substr(11);
      const std::string active_id = active_model_id();
      int active_ctx = cfg_.max_context;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        if (active_rt_) active_ctx = active_rt_->max_context();
      }
      bool found = (!active_id.empty() && req_mid == active_id);
      bool is_loaded = found;
      int entry_ctx = found ? active_ctx : 0;
      {
        std::lock_guard<std::mutex> clk(catalog_mu_);
        for (const auto& c : catalog_) {
          if (c.id == req_mid) {
            found = true;
            is_loaded = (!active_id.empty() && c.id == active_id);
            entry_ctx = (is_loaded && active_ctx > 0) ? active_ctx : (c.context_length > 0 ? c.context_length : active_ctx);
            break;
          }
        }
      }
      if (found) {
        const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(req_mid);
        jw.key("object").value("model");
        jw.key("created").value(now_s);
        jw.key("owned_by").value("cudaxceed");
        jw.key("loaded").value(is_loaded);
        if (entry_ctx > 0) {
          jw.key("context_length").value(entry_ctx);
          jw.key("max_model_len").value(entry_ctx);
        }
        jw.end_object();
        ok_continue = send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                              jw.str(), false, keep_alive);
      } else {
        ok_continue = send_json_error_impl(sock_handle, 404, "Not Found", "Model not found: " + req_mid, keep_alive);
      }
    } else if (req.method == "POST" && (req.path == "/v1/messages" || req.path == "/messages")) {
      ok_continue = handle_anthropic_messages(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
      ok_continue = handle_anthropic_count_tokens(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/v1/responses") {
      ok_continue = handle_openai_responses_create(sock_handle, req.body, keep_alive);
    } else if ((req.method == "GET" || req.method == "HEAD") && req.path.starts_with("/v1/responses/")) {
      ok_continue = handle_openai_responses_get(sock_handle, req.path.substr(14), req.method == "HEAD", keep_alive);
    } else if (req.method == "DELETE" && req.path.starts_with("/v1/responses/")) {
      ok_continue = handle_openai_responses_delete(sock_handle, req.path.substr(14), keep_alive);
    } else if ((req.method == "GET" || req.method == "HEAD") && req.path == "/version") {
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("version").value(VX_VERSION_STR);
      jw.key("engine").value(CX_BRAND_SLUG);
      jw.end_object();
      ok_continue = send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                            jw.str(), req.method == "HEAD", keep_alive);
    } else if (req.method == "GET" && req.path == "/api/version") {
      ok_continue = send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                            format_ollama_version(), false, keep_alive);
    } else if (req.method == "GET" && req.path == "/api/tags") {
      std::vector<ModelCatalogInfo> cat_copy;
      {
        std::lock_guard<std::mutex> clk(catalog_mu_);
        cat_copy = catalog_;
      }
      std::string mid, quant, fam;
      uint64_t sz = 0;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        if (active_rt_) {
          mid = active_rt_->model_id();
          quant = active_rt_->owned->quant_tag;
          fam = active_rt_->owned->family;
          sz = active_rt_->owned->size_bytes;
        }
      }
      ok_continue = send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                            format_ollama_tags(cat_copy, mid, sz, quant, fam), false, keep_alive);
    } else if (req.method == "GET" && req.path == "/api/ps") {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      const std::string body_out =
          active_rt_ ? format_ollama_ps(active_rt_->model_id(), true, active_rt_->owned->vram_bytes,
                                        active_rt_->max_context(), active_rt_->owned->quant_tag, active_rt_->owned->family)
                     : format_ollama_ps("", false, 0, 0, "", "");
      ok_continue = send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                            body_out, false, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/show") {
      ok_continue = handle_ollama_show(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/chat") {
      ok_continue = handle_ollama_chat(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/generate") {
      ok_continue = handle_ollama_generate(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/embed") {
      ok_continue = handle_ollama_embed(sock_handle, req.body, /*legacy_embeddings=*/false, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/embeddings") {
      ok_continue = handle_ollama_embed(sock_handle, req.body, /*legacy_embeddings=*/true, keep_alive);
    } else if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
      ok_continue = handle_tokenize(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/detokenize" || req.path == "/v1/detokenize")) {
      ok_continue = handle_detokenize(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/v1/embeddings" || req.path == "/embeddings")) {
      ok_continue = handle_embeddings(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
      ok_continue = handle_chat_completions(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
      ok_continue = handle_text_completions(sock_handle, req.body, keep_alive);
    } else {
      ok_continue = send_json_error_impl(sock_handle, 404, "Not Found",
                                         "Unknown endpoint: " + req.method + " " + req.path, keep_alive);
    }

    if (!ok_continue || !keep_alive) return;
  }
}

bool OpenAIServer::handle_models_load(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(), keep_alive);
  }
  if (!body.is_object()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Request body must be a JSON object", keep_alive);
  }
  const auto* mv = body.find("model");
  if (!mv || !mv->is_string() || mv->str.empty()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'model' string is required", keep_alive);
  }
  const std::string target_id = mv->str;
  std::lock_guard<std::mutex> slk(swap_mu_);
  if (!model_loader_) {
    return send_json_error_impl(sock_handle, 501, "Not Implemented",
                                "Model loading requires a configured reloader or --models-dir", keep_alive);
  }
  // P1-6: Validate target_id exists in catalog BEFORE calling unload_runtime() so unknown model B
  // returns 404 while keeping live model A serving!
  if (!catalog_contains(target_id)) {
    return send_json_error_impl(sock_handle, 404, "Not Found",
                                "Model not found: " + target_id, keep_alive);
  }
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (active_rt_ && active_rt_->model_id() == target_id &&
        (!active_rt_->scheduler || !active_rt_->scheduler->has_fatal_error())) {
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("status").value("loaded");
      jw.key("model").value(target_id);
      jw.end_object();
      return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
    }
  }
  unload_runtime();
  set_loading_state(true, target_id);
  std::string err;
  std::unique_ptr<LoadedModelRuntime> next_rt;
  try {
    next_rt = model_loader_(target_id, err);
  } catch (const std::exception& e) {
    err = e.what();
  }
  if (!next_rt) {
    set_loading_state(false, {}, err);
    return send_json_error_impl(sock_handle, 400, "Bad Request",
                                err.empty() ? ("Failed to load model: " + target_id) : err, keep_alive);
  }
  const std::string loaded_id = next_rt->model_id.empty() ? target_id : next_rt->model_id;
  install_runtime(std::move(next_rt));
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("status").value("loaded");
  jw.key("model").value(loaded_id);
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_models_unload(uintptr_t sock_handle, bool keep_alive) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  // P1-6: Never unload an unreloadable single-model server (which would permanently brick it)!
  if (!model_loader_) {
    return send_json_error_impl(sock_handle, 501, "Not Implemented",
                                "Model unload requires a reloadable model loader (start with --models-dir or vx dense serve)",
                                keep_alive);
  }
  const std::string prev = active_model_id();
  unload_runtime();
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("status").value("unloaded");
  if (!prev.empty()) jw.key("previous_model").value(prev);
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_props(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("build_info").value("cudaxceed-dense");
  jw.key("router_mode").value(cfg_.router_mode);
  if (active_rt_) {
    const auto& rt = *active_rt_;
    jw.key("model_alias").value(rt.model_id());
    jw.key("model_path").value(rt.owned->model_path);
    jw.key("total_slots").value(rt.target().max_slots());
    jw.key("default_generation_settings").begin_object();
    jw.key("n_ctx").value(rt.max_context());
    jw.key("spec_window").value(rt.owned->default_spec_window > 0 ? rt.owned->default_spec_window : cfg_.default_spec_window);
    jw.key("params").begin_object();
    jw.key("max_tokens").value(cfg_.resolve_default_max_tokens(rt.max_context()));
    jw.end_object();
    jw.end_object();
    jw.key("modalities").begin_object();
    jw.key("vision").value(rt.vision() != nullptr);
    jw.key("audio").value(false);
    jw.end_object();
  } else {
    jw.key("total_slots").value(0);
  }
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                 jw.str(), head_only, keep_alive);
}

struct OpenAIServer::PreparedCanonicalPrompt {
  ChatFormatOptions fmt_opts;
  bool is_muse = false;
  bool tools_active = false;
  bool forced_tool = false;
  bool enable_thinking = false;
  bool constrained_tool_grammar = false;
  std::string grammar_schema;
  MuseInitialChannel muse_init_chan = MuseInitialChannel::User;
  bool gemma4_init_in_thought = false;
  std::vector<int32_t> prompt_ids;
  std::vector<std::shared_ptr<const vision::VisionEncodeResult>> req_img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
};

bool OpenAIServer::prepare_canonical_prompt(ActiveRuntime& rt,
                                            const CanonicalChatRequest& creq,
                                            PreparedCanonicalPrompt& out,
                                            std::string& err_out) {
  out = PreparedCanonicalPrompt{};
  err_out.clear();
  const auto& tok = rt.tok();
  const auto& target = rt.target();
  out.is_muse = (target.spec().family == model::Family::MuseGlimmer);

  out.fmt_opts.tools = creq.tools;
  out.fmt_opts.tool_choice = creq.tool_choice;
  out.fmt_opts.forced_tool_name = creq.forced_tool_name;
  out.fmt_opts.parallel_tool_calls = creq.parallel_tool_calls;
  out.fmt_opts.response_schema_json = creq.json_schema_str;
  out.fmt_opts.template_hint = target.spec().chat_template_hint;

  const std::string eff_reasoning_effort =
      creq.reasoning_effort.empty() ? (out.is_muse ? "auto" : "") : creq.reasoning_effort;
  int unused_spec_window = 0;
  float unused_relax_r = 0.0f;
  float unused_relax_r_prose = 0.0f;
  bool unused_greedy_logits = false;
  resolve_dense_chat_spec_policy(
      out.is_muse,
      creq.messages,
      out.fmt_opts.tools,
      out.fmt_opts.tool_choice,
      out.fmt_opts.forced_tool_name,
      creq.json_schema_str,
      creq.has_enable_thinking,
      creq.has_enable_thinking ? creq.enable_thinking : false,
      eff_reasoning_effort,
      creq.has_temperature ? creq.temperature : 0.7f,
      (rt.owned->default_spec_window > 0) ? rt.owned->default_spec_window : cfg_.default_spec_window,
      cfg_.default_relax_r,
      cfg_.default_relax_r_prose,
      out.tools_active,
      out.forced_tool,
      out.enable_thinking,
      out.grammar_schema,
      out.constrained_tool_grammar,
      unused_spec_window,
      unused_relax_r,
      unused_relax_r_prose,
      unused_greedy_logits);
  out.fmt_opts.enable_thinking = out.enable_thinking;
  out.fmt_opts.reasoning_effort = eff_reasoning_effort;

  std::vector<int32_t> raw_prompt_ids;
  if (creq.raw_prompt) {
    raw_prompt_ids = tok.encode(creq.raw_prompt_text);
  } else {
    auto apply_replay = [&](std::vector<ChatMessage>& msgs) {
      if (cfg_.reasoning_replay == "none") {
        for (auto& m : msgs) m.reasoning_content.clear();
      } else if (cfg_.reasoning_replay == "last-turn") {
        int last_user = -1;
        int last_asst = -1;
        for (int i = 0; i < static_cast<int>(msgs.size()); ++i) {
          if (msgs[static_cast<size_t>(i)].role == "user") last_user = i;
          if (msgs[static_cast<size_t>(i)].role == "assistant") last_asst = i;
        }
        bool active_tool_loop = false;
        for (int i = last_user + 1; i < static_cast<int>(msgs.size()); ++i) {
          const auto& rm = msgs[static_cast<size_t>(i)];
          if (rm.role == "tool" || (rm.role == "assistant" && !rm.tool_calls.empty())) {
            active_tool_loop = true;
            break;
          }
        }
        if (!active_tool_loop) {
          for (int i = 0; i < static_cast<int>(msgs.size()); ++i) {
            if (msgs[static_cast<size_t>(i)].role == "assistant" && i < last_asst) {
              msgs[static_cast<size_t>(i)].reasoning_content.clear();
            }
          }
        }
      }
    };
    if (cfg_.reasoning_replay == "none" || cfg_.reasoning_replay == "last-turn") {
      std::vector<ChatMessage> filtered_msgs = creq.messages;
      apply_replay(filtered_msgs);
      const std::string formatted = format_chat_messages(
          target.spec().family, filtered_msgs, out.fmt_opts, &out.muse_init_chan, &out.gemma4_init_in_thought);
      raw_prompt_ids = tok.encode(formatted);
    } else {
      const std::string formatted = format_chat_messages(
          target.spec().family, creq.messages, out.fmt_opts, &out.muse_init_chan, &out.gemma4_init_in_thought);
      raw_prompt_ids = tok.encode(formatted);
    }
  }
  if (raw_prompt_ids.empty()) {
    err_out = "Encoded prompt is empty";
    return false;
  }

  std::vector<std::string> all_image_sources;
  for (const auto& m : creq.messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty()) {
    if (!rt.vision()) {
      err_out = "Image inputs require starting with --mmproj <vision.gguf>";
      return false;
    }
    std::lock_guard<std::mutex> vlk(rt.vision_mu);
    std::vector<uint64_t> req_img_hashes;
    try {
      for (size_t i = 0; i < all_image_sources.size(); ++i) {
        const uint64_t h = hash_image_source_key(all_image_sources[i], cfg_.allow_local_images);
        req_img_hashes.push_back(h);
        if (i < rt.cached_img_hashes.size() && rt.cached_img_hashes[i] == h && rt.cached_img_results[i]) {
          out.req_img_results.push_back(rt.cached_img_results[i]);
        } else {
          out.req_img_results.push_back(std::make_shared<vision::VisionEncodeResult>(
              rt.vision()->encode_source(all_image_sources[i], cfg_.allow_local_images, cfg_.allow_remote_images)));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, out.req_img_results, rt.vision()->spec(), out.prompt_ids, out.mm_spans);
      rt.cached_img_hashes = std::move(req_img_hashes);
      rt.cached_img_results = out.req_img_results;
    } catch (const std::exception& e) {
      err_out = std::string("Vision encoding failed: ") + e.what();
      return false;
    }
  } else {
    out.prompt_ids = std::move(raw_prompt_ids);
  }
  return true;
}

bool OpenAIServer::run_canonical_chat(
    ActiveRuntime& rt,
    uintptr_t sock_handle,
    const CanonicalChatRequest& creq,
    const std::function<bool(std::string_view content_delta, std::string_view reasoning_delta)>& on_delta,
    CanonicalChatResult& out_res,
    std::string& err_out,
    const std::function<bool(const ToolCall&)>& on_tool_call,
    int* http_status_out,
    const PreparedCanonicalPrompt* preprepared,
    const std::function<void(int prompt_tokens, int reused_prefix_tokens)>& on_admit,
    const std::function<bool()>& on_idle_tick,
    std::string* err_code_out,
    BoundedStreamQueue* stream_q) {
  out_res = CanonicalChatResult{};
  err_out.clear();
  if (err_code_out) err_code_out->clear();
  if (http_status_out) *http_status_out = 500;
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  const auto& tok = rt.tok();

  PreparedCanonicalPrompt owned_prep;
  const PreparedCanonicalPrompt* prep_ptr = preprepared;
  if (!prep_ptr) {
    if (!prepare_canonical_prompt(rt, creq, owned_prep, err_out)) {
      if (http_status_out) *http_status_out = 400;
      return false;
    }
    prep_ptr = &owned_prep;
  }
  const PreparedCanonicalPrompt& prep = *prep_ptr;
  const auto& fmt_opts = prep.fmt_opts;
  const bool is_muse = prep.is_muse;
  const bool tools_active = prep.tools_active;
  const bool enable_thinking = prep.enable_thinking;
  const MuseInitialChannel muse_init_chan = prep.muse_init_chan;
  const auto& prompt_ids = prep.prompt_ids;
  const auto& mm_spans = prep.mm_spans;

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = rt.max_context() - prompt_len - 16;
  if (avail_gen < 1) {
    err_out = "Prompt length (" + std::to_string(prompt_len) + ") exceeds server --ctx " + std::to_string(rt.max_context());
    if (http_status_out) *http_status_out = 400;
    if (err_code_out) *err_code_out = "context_length_exceeded";
    return false;
  }
  const int max_tokens = std::min(creq.has_max_tokens ? creq.max_tokens : cfg_.resolve_default_max_tokens(rt.max_context()),
                                  avail_gen);

  const std::string& grammar_schema = prep.grammar_schema;
  const bool constrained_tool_grammar = prep.constrained_tool_grammar;

  std::unique_ptr<spec::JsonSchemaGrammar> grammar;
  if (!grammar_schema.empty()) {
    try {
      std::shared_ptr<const spec::VocabByteTrie> trie;
      {
        std::lock_guard<std::mutex> tlk(rt.trie_mu);
        if (!rt.vocab_trie) rt.vocab_trie = spec::VocabByteTrie::build(tok);
        trie = rt.vocab_trie;
      }
      grammar = std::make_unique<spec::JsonSchemaGrammar>(grammar_schema, std::move(trie), rt.all_end_toks);
    } catch (const std::exception& e) {
      err_out = std::string("Invalid JSON Schema: ") + e.what();
      if (http_status_out) *http_status_out = 400;
      return false;
    }
  }

  spec::BatchRequest breq{};
  breq.prompt_tokens = prompt_ids;
  breq.max_new_tokens = max_tokens;
  breq.eos_id = tok.eos_id();
  breq.cfg.temperature = creq.has_temperature ? creq.temperature : 0.7f;
  breq.cfg.top_p = creq.has_top_p ? creq.top_p : 0.95f;
  breq.cfg.top_k = creq.has_top_k ? creq.top_k : 0;
  breq.cfg.min_p = creq.has_min_p ? creq.min_p : 0.0f;
  breq.cfg.repetition_penalty = creq.has_repeat_penalty ? creq.repeat_penalty : 1.0f;
  breq.cfg.presence_penalty = creq.has_presence_penalty ? creq.presence_penalty : 0.0f;
  breq.cfg.frequency_penalty = creq.has_frequency_penalty ? creq.frequency_penalty : 0.0f;
  breq.cfg.seed = creq.has_seed ? creq.seed : (breq.cfg.temperature > 0.0f
                      ? static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) : 42ull);
  breq.cfg.window_size = (rt.owned->default_spec_window > 0) ? rt.owned->default_spec_window : cfg_.default_spec_window;
  breq.cfg.relax_r = (breq.cfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r : 0.0f;
  breq.cfg.relax_r_prose = (breq.cfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r_prose : 0.0f;
  breq.cfg.adaptive_relax = true;
  breq.cfg.extra_eos_ids = rt.extra_eos_ids;
  breq.cfg.grammar = grammar.get();
  breq.cfg.tokenizer = &tok;
  breq.cfg.mm_spans = mm_spans;
  breq.allow_prefix_cache = true;
  breq.on_admit = on_admit;

  std::atomic<bool> disconnected{false};
  breq.is_cancelled = [this, csock, stream_q, &disconnected]() -> bool {
    if (disconnected.load(std::memory_order_acquire) || stop_requested_.load(std::memory_order_acquire)) return true;
    if (stream_q) {
      if (stream_q->is_cancelled()) {
        disconnected.store(true, std::memory_order_release);
        return true;
      }
      return false;
    }
    if (is_socket_disconnected(csock)) {
      disconnected.store(true, std::memory_order_release);
      return true;
    }
    return false;
  };

  tok::StreamDecoder content_dec(tok);
  StopSequenceFilter stop_filter(creq.stop_sequences);
  const bool is_gemma4 = (rt.target().spec().family == model::Family::Gemma4);
  const bool buffer_forced_tool = (!is_muse && constrained_tool_grammar);
  const bool parse_think_tags = (!is_muse && !is_gemma4 && !creq.raw_prompt && !buffer_forced_tool) &&
                                (!grammar || tools_active || enable_thinking);
  std::unique_ptr<MuseOutputStreamParser> muse_parser;
  std::unique_ptr<Gemma4OutputStreamParser> gemma4_parser;
  std::unique_ptr<TagOutputStreamParser> tag_parser;
  if (is_muse && !creq.raw_prompt) {
    muse_parser = std::make_unique<MuseOutputStreamParser>(
        tok, rt.start_tok_id, rt.thought_end_tok_id, rt.content_start_tok_id,
        muse_init_chan,
        (muse_init_chan == MuseInitialChannel::Tool) ? fmt_opts.forced_tool_name : "",
        fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
        fmt_opts.parallel_tool_calls);
  } else if (is_gemma4 && !creq.raw_prompt && !buffer_forced_tool &&
             (!grammar || tools_active || enable_thinking)) {
    gemma4_parser = std::make_unique<Gemma4OutputStreamParser>(
        &tok, rt.gemma4_ctrl,
        /*parse_channels=*/(!grammar || enable_thinking || tools_active),
        /*initial_in_thought=*/prep.gemma4_init_in_thought,
        fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
        fmt_opts.parallel_tool_calls);
  } else if (!is_muse && !is_gemma4 && !creq.raw_prompt && !buffer_forced_tool &&
             (parse_think_tags || tools_active)) {
    tag_parser = std::make_unique<TagOutputStreamParser>(
        parse_think_tags, /*initial_in_think=*/false,
        fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
        fmt_opts.parallel_tool_calls);
  }

  auto emit_pair = [&](std::string_view c_chunk, std::string_view r_chunk) -> bool {
    if (!r_chunk.empty()) out_res.reasoning.append(r_chunk);
    if (!c_chunk.empty()) out_res.content.append(c_chunk);
    if (on_delta && (!c_chunk.empty() || !r_chunk.empty())) {
      if (!on_delta(c_chunk, r_chunk)) {
        disconnected.store(true);
        return false;
      }
    }
    return true;
  };

  auto emit_tool = [&](const ToolCall& tc) -> bool {
    if (on_tool_call && !on_tool_call(tc)) {
      disconnected.store(true);
      return false;
    }
    return true;
  };
  bool stopped_on_single_tool = false;
  const int requested_max_new_tokens = breq.max_new_tokens;
  int think_tok_count = 0;
  bool saw_non_think_output = false;
  bool think_budget_exceeded = false;
  const int max_think_budget = creq.max_think_tokens;

  auto run_token_dispatch = [&](int32_t tok_id, bool enforce_think_budget) -> bool {
    auto handle_parsed = [&](MuseParsedChunk& ch) -> bool {
      const bool had_r = !ch.reasoning_delta.empty();
      const bool had_c_or_tc = !ch.content_delta.empty() || !ch.tool_calls.empty();
      if (had_r) {
        out_res.reasoning_tokens += 1;
        ++think_tok_count;
      }
      if (had_c_or_tc) saw_non_think_output = true;
      if (!dispatch_muse_chunk_inline(
              ch, stop_filter, fmt_opts.parallel_tool_calls, out_res, emit_pair, emit_tool,
              /*is_final_flush=*/false, &stopped_on_single_tool)) {
        return false;
      }
      if (enforce_think_budget && max_think_budget > 0 && !saw_non_think_output &&
          think_tok_count >= max_think_budget) {
        think_budget_exceeded = true;
        return false;
      }
      return true;
    };
    if (muse_parser) {
      MuseParsedChunk ch;
      muse_parser->push_token(tok_id, ch);
      return handle_parsed(ch);
    }
    if (gemma4_parser) {
      MuseParsedChunk ch;
      gemma4_parser->push_token(tok_id, ch);
      return handle_parsed(ch);
    }
    if (tag_parser) {
      MuseParsedChunk ch;
      tag_parser->push_token(tok_id, rt.think_ids, content_dec, ch);
      return handle_parsed(ch);
    }
    const std::string piece = content_dec.push(tok_id, true);
    if (piece.empty()) return true;
    std::string safe;
    const bool stopped = stop_filter.push(piece, safe);
    if (!safe.empty()) {
      if (buffer_forced_tool) out_res.content.append(safe);
      else if (!emit_pair(safe, "")) return false;
    }
    return !stopped;
  };

  breq.on_token = [&](int32_t tok_id, const spec::TokenLogprobInfo*) -> bool {
    return run_token_dispatch(tok_id, /*enforce_think_budget=*/true);
  };

  const spec::BatchRequest phase2_template = [&]() {
    spec::BatchRequest t{};
    t.eos_id = breq.eos_id;
    t.cfg = breq.cfg;
    t.allow_prefix_cache = breq.allow_prefix_cache;
    return t;
  }();

  auto wait_job = [&](const std::shared_ptr<spec::BatchJobHandle>& handle) -> spec::BatchJobResult {
    spec::BatchJobResult jr;
    if (stream_q) {
      std::vector<std::shared_ptr<spec::BatchJobHandle>> one_h{handle};
      (void)drain_stream_queue_until_done(csock, *stream_q, one_h, disconnected, stop_requested_, on_idle_tick);
      jr = handle->wait();
      if (!disconnected.load(std::memory_order_acquire)) {
        (void)flush_stream_queue_now(csock, *stream_q, disconnected);
      }
      return jr;
    }
    if (on_idle_tick) {
      while (!handle->wait_for(1000, jr)) {
        if (disconnected.load() || stop_requested_.load() || is_socket_disconnected(csock)) {
          disconnected.store(true);
        } else if (!on_idle_tick()) {
          disconnected.store(true);
        }
      }
    } else {
      jr = handle->wait();
    }
    return jr;
  };

  auto flush_active_parsers = [&](bool drop_incomplete_utf8, bool flush_raw_content) {
    if (muse_parser) {
      MuseParsedChunk tail;
      muse_parser->finish(tail, drop_incomplete_utf8);
      (void)dispatch_muse_chunk_inline(
          tail, stop_filter, fmt_opts.parallel_tool_calls, out_res, emit_pair, emit_tool, /*is_final_flush=*/true);
    } else if (gemma4_parser) {
      MuseParsedChunk tail;
      gemma4_parser->finish(tail, drop_incomplete_utf8);
      (void)dispatch_muse_chunk_inline(
          tail, stop_filter, fmt_opts.parallel_tool_calls, out_res, emit_pair, emit_tool, /*is_final_flush=*/true);
    } else if (tag_parser) {
      const std::string ctail = content_dec.flush(drop_incomplete_utf8);
      if (!ctail.empty()) {
        MuseParsedChunk ch1;
        tag_parser->push_text(ctail, ch1);
        (void)dispatch_muse_chunk_inline(
            ch1, stop_filter, fmt_opts.parallel_tool_calls, out_res, emit_pair, emit_tool, /*is_final_flush=*/false);
      }
      MuseParsedChunk tail;
      tag_parser->finish(tail);
      (void)dispatch_muse_chunk_inline(
          tail, stop_filter, fmt_opts.parallel_tool_calls, out_res, emit_pair, emit_tool, /*is_final_flush=*/true);
    } else if (flush_raw_content) {
      const std::string ctail = content_dec.flush(drop_incomplete_utf8);
      if (!ctail.empty()) {
        std::string safe;
        (void)stop_filter.push(ctail, safe);
        if (!safe.empty()) {
          if (buffer_forced_tool) out_res.content.append(safe);
          else (void)emit_pair(safe, "");
        }
      }
    }
  };

  spec::BatchJobResult job_res = wait_job(rt.scheduler->submit(std::move(breq)));
  if (!job_res.error.empty()) {
    err_out = job_res.error;
    if (http_status_out) {
      *http_status_out = (job_res.http_status == 503 || is_capacity_503_error(err_out)) ? 503 : 500;
    }
    return false;
  }
  if (disconnected.load()) {
    err_out = "client disconnected";
    return false;
  }

  // Enforce Anthropic `thinking.budget_tokens`: if Phase 1 stopped on think budget, inject close-think
  // delimiter and continue final answer seamlessly with KV prefix reuse!
  if (think_budget_exceeded && !job_res.cancelled && !disconnected.load()) {
    flush_active_parsers(/*drop_incomplete_utf8=*/true, /*flush_raw_content=*/false);
    if (stream_q && !flush_stream_queue_now(csock, *stream_q, disconnected)) {
      err_out = "client disconnected";
      return false;
    }

    std::vector<int32_t> close_toks;
    if (is_muse) {
      close_toks = tok.encode(tools_active ? "<|eom|><|start|>assistant" : "<|eom|><|start|>assistant to=user<|message|>",
                              /*add_bos_override=*/false, /*parse_special=*/true);
    } else if (is_gemma4) {
      if (rt.gemma4_ctrl.channel_close_id >= 0) close_toks.push_back(rt.gemma4_ctrl.channel_close_id);
      else close_toks = tok.encode("<channel|>", false, true);
    } else {
      if (rt.think_ids.think_close >= 0) close_toks.push_back(rt.think_ids.think_close);
      else close_toks = tok.encode("</think>\n", false, true);
    }

    std::vector<int32_t> cont_prompt = prompt_ids;
    cont_prompt.insert(cont_prompt.end(), job_res.spec.tokens.begin(), job_res.spec.tokens.end());
    cont_prompt.insert(cont_prompt.end(), close_toks.begin(), close_toks.end());
    const int rem_ctx = rt.max_context() - static_cast<int>(cont_prompt.size()) - 16;
    const int rem_max = std::min(max_tokens - static_cast<int>(job_res.spec.tokens.size()), rem_ctx);
    if (rem_max > 0) {
      // Re-init parsers in post-thinking content mode.
      muse_parser.reset();
      gemma4_parser.reset();
      tag_parser.reset();
      if (is_muse && !creq.raw_prompt) {
        muse_parser = std::make_unique<MuseOutputStreamParser>(
            tok, rt.start_tok_id, rt.thought_end_tok_id, rt.content_start_tok_id,
            tools_active ? MuseInitialChannel::Header : MuseInitialChannel::User,
            "", fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
            fmt_opts.parallel_tool_calls);
      } else if (is_gemma4 && !creq.raw_prompt && !buffer_forced_tool && (!grammar || tools_active)) {
        gemma4_parser = std::make_unique<Gemma4OutputStreamParser>(
            &tok, rt.gemma4_ctrl, /*parse_channels=*/true, /*initial_in_thought=*/false,
            fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
            fmt_opts.parallel_tool_calls);
      } else if (!is_muse && !is_gemma4 && !creq.raw_prompt && !buffer_forced_tool && tools_active) {
        tag_parser = std::make_unique<TagOutputStreamParser>(
            /*parse_think_tags=*/false, /*initial_in_think=*/false,
            fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
            fmt_opts.parallel_tool_calls);
      }

      spec::BatchRequest breq2 = phase2_template;
      breq2.prompt_tokens = std::move(cont_prompt);
      breq2.max_new_tokens = rem_max;
      breq2.cfg.seed = phase2_template.cfg.seed + 1ull;
      breq2.is_cancelled = [this, csock, stream_q, &disconnected]() -> bool {
        if (disconnected.load(std::memory_order_acquire) || stop_requested_.load(std::memory_order_acquire)) return true;
        if (stream_q) {
          if (stream_q->is_cancelled()) {
            disconnected.store(true, std::memory_order_release);
            return true;
          }
          return false;
        }
        if (is_socket_disconnected(csock)) {
          disconnected.store(true, std::memory_order_release);
          return true;
        }
        return false;
      };
      breq2.on_token = [&](int32_t tok_id, const spec::TokenLogprobInfo*) -> bool {
        return run_token_dispatch(tok_id, /*enforce_think_budget=*/false);
      };
      const spec::BatchJobResult job2 = wait_job(rt.scheduler->submit(std::move(breq2)));
      if (!job2.error.empty()) {
        err_out = job2.error;
        if (http_status_out) {
          *http_status_out = (job2.http_status == 503 || is_capacity_503_error(err_out)) ? 503 : 500;
        }
        return false;
      }
      if (disconnected.load()) {
        err_out = "client disconnected";
        return false;
      }
      job_res.spec.tokens.insert(job_res.spec.tokens.end(), job2.spec.tokens.begin(), job2.spec.tokens.end());
      job_res.spec.gen_ms += job2.spec.gen_ms;
      job_res.spec.prefill_ms += job2.spec.prefill_ms;
      job_res.spec.hit_stop_token = job2.spec.hit_stop_token;
      job_res.spec.stopped_by_callback = job2.spec.stopped_by_callback;
      job_res.cancelled = job2.cancelled;
    }
  }

  const int generated_total = static_cast<int>(job_res.spec.tokens.size());
  const bool truncated = !job_res.cancelled && reached_generation_limit(
      generated_total, requested_max_new_tokens, job_res.spec.hit_stop_token, stop_filter.hit_stop(),
      stopped_on_single_tool, job_res.spec.stopped_by_callback);
  flush_active_parsers(/*drop_incomplete_utf8=*/truncated, /*flush_raw_content=*/true);
  const std::string held = stop_filter.flush();
  if (!held.empty()) {
    if (buffer_forced_tool) out_res.content.append(held);
    else (void)emit_pair(held, "");
  }
  if (stream_q && !flush_stream_queue_now(csock, *stream_q, disconnected)) {
    err_out = "client disconnected";
    return false;
  }

  if (!is_muse && tools_active && out_res.tool_calls.empty()) {
    auto parsed = parse_generic_tool_calls(out_res.content, fmt_opts.tools, fmt_opts.tool_choice, fmt_opts.forced_tool_name);
    if (!parsed.empty()) {
      if (!fmt_opts.parallel_tool_calls && parsed.size() > 1) parsed.resize(1);
      if (buffer_forced_tool || fmt_opts.tool_choice != ToolChoiceMode::Auto) out_res.content.clear();
      out_res.tool_calls = std::move(parsed);
      for (const auto& tc : out_res.tool_calls) {
        if (!emit_tool(tc)) break;
      }
      if (stream_q && !flush_stream_queue_now(csock, *stream_q, disconnected)) {
        err_out = "client disconnected";
        return false;
      }
    }
  }
  if (!fmt_opts.parallel_tool_calls && out_res.tool_calls.size() > 1) {
    out_res.tool_calls.resize(1);
  }

  out_res.prompt_tokens = prompt_len;
  out_res.reused_prefix_tokens = std::max(0, job_res.spec.reused_prefix_tokens);
  out_res.matched_stop = stop_filter.matched_stop();
  out_res.completion_tokens = std::max(0, generated_total - (job_res.spec.hit_stop_token ? 1 : 0));
  finalize_canonical_stop_reason(out_res, generated_total, requested_max_new_tokens,
                                 job_res.spec.hit_stop_token, stop_filter.hit_stop(),
                                 stopped_on_single_tool, job_res.spec.stopped_by_callback);
  out_res.prompt_eval_duration_ns = static_cast<int64_t>(std::max(0.0, job_res.spec.prefill_ms) * 1e6);
  out_res.eval_duration_ns = static_cast<int64_t>(std::max(0.0, job_res.spec.gen_ms) * 1e6);
  out_res.total_duration_ns = out_res.prompt_eval_duration_ns + out_res.eval_duration_ns;
  if (http_status_out) *http_status_out = 200;
  return true;
}

bool OpenAIServer::handle_anthropic_messages(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_http_response_impl(sock_handle, 400, "Bad Request", "application/json; charset=utf-8",
                                   format_anthropic_error("invalid_request_error", e.what()), false, keep_alive);
  }
  CanonicalChatRequest creq;
  std::string err;
  if (!parse_anthropic_messages_request(body, creq, err)) {
    return send_http_response_impl(sock_handle, 400, "Bad Request", "application/json; charset=utf-8",
                                   format_anthropic_error("invalid_request_error", err), false, keep_alive);
  }
  std::shared_lock<std::shared_mutex> rlk;
  int load_status = 200;
  if (!acquire_model_runtime(creq.model, rlk, err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    const char* a_type = (load_status == 404) ? "not_found_error" : (load_status == 500 ? "api_error" : "overloaded_error");
    return send_http_response_impl(sock_handle, load_status, st_txt, "application/json; charset=utf-8",
                                   format_anthropic_error(a_type, err), false, keep_alive);
  }
  const std::string model_id = active_rt_->model_id();
  const std::string msg_id = "msg_cx_" + std::to_string(req_seq_.fetch_add(1) + 1);

  auto send_anth_err = [&](int st_code, const std::string& msg) {
    const char* st_txt = (st_code == 400) ? "Bad Request"
                       : (st_code == 404) ? "Not Found"
                       : (st_code == 503) ? "Service Unavailable"
                                          : "Internal Server Error";
    const char* a_type = (st_code == 400) ? "invalid_request_error"
                       : (st_code == 404) ? "not_found_error"
                       : (st_code == 503) ? "overloaded_error"
                                          : "api_error";
    const std::string_view extra_hdr = (st_code == 503) ? "Retry-After: 2\r\n" : "";
    return send_http_response_impl(sock_handle, st_code, st_txt, "application/json; charset=utf-8",
                                   format_anthropic_error(a_type, msg), false, keep_alive, extra_hdr);
  };

  if (!creq.stream) {
    CanonicalChatResult cres;
    int chat_status = 500;
    if (!run_canonical_chat(*active_rt_, sock_handle, creq, {}, cres, err, {}, &chat_status)) {
      return send_anth_err(chat_status, err);
    }
    return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                   format_anthropic_messages_response(msg_id, model_id, cres), false, keep_alive);
  }

  // P0-4 & P0-5: Pre-prepare prompt & check context budget BEFORE emitting HTTP 200 SSE headers,
  // guaranteeing HTTP 400 on over-context/vision errors AND real non-zero `input_tokens` in `message_start`!
  PreparedCanonicalPrompt prep;
  if (!prepare_canonical_prompt(*active_rt_, creq, prep, err)) {
    return send_anth_err(400, err);
  }
  const int pre_prompt_len = static_cast<int>(prep.prompt_ids.size());
  if (active_rt_->max_context() - pre_prompt_len - 16 < 1) {
    return send_anth_err(400, "Prompt length (" + std::to_string(pre_prompt_len) + ") exceeds server --ctx " +
                                  std::to_string(active_rt_->max_context()));
  }

  // Anthropic SSE streaming: flush 200 OK + message_start immediately on admit (or first 1s tick),
  // emit periodic SSE `event: ping` during long prefills so clients never time out, stream
  // interleaved Text -> Tool -> Text in exact block order, emit signature_delta before closing
  // thinking blocks, and emit `event: error` on mid-stream failures!
  const bool sse_chunked = keep_alive;
  BoundedStreamQueue stream_q;
  std::atomic<bool> stream_disc{false};
  std::mutex sse_mu;
  bool headers_sent = false;
  int admitted_prompt_len = pre_prompt_len;
  int admitted_reused_len = 0;
  int block_idx = -1;
  bool in_think_block = false;
  bool in_text_block = false;
  std::string cur_thinking_acc;
  size_t emitted_inline_tools = 0;

  auto queue_sse_locked = [&](std::string_view payload) -> bool {
    return stream_q.push(format_sse_wire_chunk(payload, sse_chunked));
  };
  auto ensure_hdr_locked = [&]() -> bool {
    if (headers_sent) return true;
    headers_sent = true;
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n";
    hdr += sse_chunked ? "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n" : "Connection: close\r\n";
    hdr += cors_headers_block() + "\r\n";
    if (!stream_q.push(std::move(hdr))) return false;
    const AnthropicUsageSplit init_u = split_anthropic_usage(admitted_prompt_len, admitted_reused_len, 0);
    vx::JsonWriter ms;
    ms.begin_object().key("type").value("message_start").key("message").begin_object()
        .key("id").value(msg_id).key("type").value("message").key("role").value("assistant")
        .key("model").value(model_id).key("content").begin_array().end_array()
        .key("stop_reason").null().key("stop_sequence").null()
        .key("usage").begin_object()
        .key("input_tokens").value(init_u.input_tokens)
        .key("output_tokens").value(0)
        .key("cache_creation_input_tokens").value(init_u.cache_creation_input_tokens)
        .key("cache_read_input_tokens").value(init_u.cache_read_input_tokens)
        .end_object()
        .end_object().end_object();
    return queue_sse_locked(format_anthropic_sse_event("message_start", ms.str()));
  };
  auto close_open_block_locked = [&]() -> bool {
    if (block_idx < 0 || (!in_think_block && !in_text_block)) return true;
    if (in_think_block) {
      const std::string sig = make_anthropic_thinking_signature(msg_id, block_idx, cur_thinking_acc);
      cur_thinking_acc.clear();
      vx::JsonWriter sd;
      sd.begin_object().key("type").value("content_block_delta").key("index").value(block_idx)
          .key("delta").begin_object().key("type").value("signature_delta").key("signature").value(sig).end_object()
          .end_object();
      if (!queue_sse_locked(format_anthropic_sse_event("content_block_delta", sd.str()))) {
        in_think_block = false;
        return false;
      }
    }
    vx::JsonWriter bs;
    bs.begin_object().key("type").value("content_block_stop").key("index").value(block_idx).end_object();
    in_think_block = false;
    in_text_block = false;
    return queue_sse_locked(format_anthropic_sse_event("content_block_stop", bs.str()));
  };
  auto emit_tool_block_locked = [&](const ToolCall& tc, size_t tool_ordinal) -> bool {
    if (!ensure_hdr_locked() || !close_open_block_locked()) return false;
    ++block_idx;
    vx::JsonWriter st;
    st.begin_object().key("type").value("content_block_start").key("index").value(block_idx)
        .key("content_block").begin_object().key("type").value("tool_use")
        .key("id").value(tc.id.empty() ? ("toolu_" + std::to_string(tool_ordinal + 1)) : tc.id)
        .key("name").value(tc.name).key("input").begin_object().end_object().end_object().end_object();
    if (!queue_sse_locked(format_anthropic_sse_event("content_block_start", st.str()))) return false;
    vx::JsonWriter dl;
    dl.begin_object().key("type").value("content_block_delta").key("index").value(block_idx)
        .key("delta").begin_object().key("type").value("input_json_delta")
        .key("partial_json").value(tc.arguments.empty() ? "{}" : tc.arguments).end_object().end_object();
    if (!queue_sse_locked(format_anthropic_sse_event("content_block_delta", dl.str()))) return false;
    vx::JsonWriter sp;
    sp.begin_object().key("type").value("content_block_stop").key("index").value(block_idx).end_object();
    return queue_sse_locked(format_anthropic_sse_event("content_block_stop", sp.str()));
  };

  CanonicalChatResult cres;
  int chat_status = 500;
  const bool ok = run_canonical_chat(
      *active_rt_, sock_handle, creq,
      [&](std::string_view c_d, std::string_view r_d) -> bool {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_hdr_locked()) return false;
        if (!r_d.empty()) {
          if (!in_think_block) {
            if (!close_open_block_locked()) return false;
            ++block_idx;
            in_think_block = true;
            cur_thinking_acc.clear();
            vx::JsonWriter st;
            st.begin_object().key("type").value("content_block_start").key("index").value(block_idx)
                .key("content_block").begin_object().key("type").value("thinking").key("thinking").value("")
                .key("signature").value("").end_object()
                .end_object();
            if (!queue_sse_locked(format_anthropic_sse_event("content_block_start", st.str()))) return false;
          }
          cur_thinking_acc.append(r_d);
          vx::JsonWriter dl;
          dl.begin_object().key("type").value("content_block_delta").key("index").value(block_idx)
              .key("delta").begin_object().key("type").value("thinking_delta").key("thinking").value(r_d).end_object()
              .end_object();
          if (!queue_sse_locked(format_anthropic_sse_event("content_block_delta", dl.str()))) return false;
        }
        if (!c_d.empty()) {
          if (!in_text_block) {
            if (!close_open_block_locked()) return false;
            ++block_idx;
            in_text_block = true;
            vx::JsonWriter st;
            st.begin_object().key("type").value("content_block_start").key("index").value(block_idx)
                .key("content_block").begin_object().key("type").value("text").key("text").value("").end_object()
                .end_object();
            if (!queue_sse_locked(format_anthropic_sse_event("content_block_start", st.str()))) return false;
          }
          vx::JsonWriter dl;
          dl.begin_object().key("type").value("content_block_delta").key("index").value(block_idx)
              .key("delta").begin_object().key("type").value("text_delta").key("text").value(c_d).end_object()
              .end_object();
          if (!queue_sse_locked(format_anthropic_sse_event("content_block_delta", dl.str()))) return false;
        }
        return true;
      },
      cres, err,
      [&](const ToolCall& tc) -> bool {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!emit_tool_block_locked(tc, emitted_inline_tools)) return false;
        ++emitted_inline_tools;
        return true;
      },
      &chat_status, &prep,
      [&](int prompt_toks, int reused_toks) {
        std::lock_guard<std::mutex> slk(sse_mu);
        admitted_prompt_len = prompt_toks;
        admitted_reused_len = reused_toks;
        (void)ensure_hdr_locked();
      },
      [&]() -> bool {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_hdr_locked()) return false;
        return queue_sse_locked(format_anthropic_sse_event("ping", R"({"type":"ping"})"));
      },
      nullptr, &stream_q);

  if (!ok) {
    std::lock_guard<std::mutex> slk(sse_mu);
    if (!headers_sent) {
      return send_anth_err(chat_status, err);
    }
    if (err != "client disconnected" && !stream_q.is_cancelled()) {
      const char* a_type = (chat_status == 503) ? "overloaded_error"
                         : (chat_status == 400) ? "invalid_request_error"
                                                : "api_error";
      (void)close_open_block_locked();
      (void)queue_sse_locked(format_anthropic_sse_event("error", format_anthropic_error(a_type, err)));
      (void)flush_stream_queue_now(csock, stream_q, stream_disc);
      (void)finish_sse_chunked(csock, sse_chunked);
    }
    return false;
  }
  {
    std::lock_guard<std::mutex> slk(sse_mu);
    if (!ensure_hdr_locked() || !close_open_block_locked()) return false;
    for (size_t i = emitted_inline_tools; i < cres.tool_calls.size(); ++i) {
      if (!emit_tool_block_locked(cres.tool_calls[i], i)) return false;
    }
  }
  if (!flush_stream_queue_now(csock, stream_q, stream_disc)) return false;
  const bool emit_stop_seq = !cres.matched_stop.empty() && cres.tool_calls.empty();
  const char* sr = !cres.tool_calls.empty() ? "tool_use"
                 : (emit_stop_seq ? "stop_sequence"
                                  : (cres.finish_reason == "length" ? "max_tokens" : "end_turn"));
  vx::JsonWriter md;
  md.begin_object().key("type").value("message_delta")
      .key("delta").begin_object().key("stop_reason").value(sr);
  if (emit_stop_seq) md.key("stop_sequence").value(cres.matched_stop);
  else md.key("stop_sequence").null();
  const AnthropicUsageSplit anth_u =
      split_anthropic_usage(cres.prompt_tokens, cres.reused_prefix_tokens, cres.completion_tokens);
  md.end_object()
      .key("usage").begin_object()
      .key("input_tokens").value(anth_u.input_tokens)
      .key("output_tokens").value(anth_u.output_tokens)
      .key("cache_creation_input_tokens").value(anth_u.cache_creation_input_tokens)
      .key("cache_read_input_tokens").value(anth_u.cache_read_input_tokens)
      .end_object().end_object();
  if (!send_sse_chunk(csock, format_anthropic_sse_event("message_delta", md.str()), sse_chunked)) return false;
  if (!send_sse_chunk(csock, format_anthropic_sse_event("message_stop", R"({"type":"message_stop"})"), sse_chunked)) return false;
  return finish_sse_chunked(csock, sse_chunked) && sse_chunked;
}

bool OpenAIServer::handle_anthropic_count_tokens(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_http_response_impl(sock_handle, 400, "Bad Request", "application/json; charset=utf-8",
                                   format_anthropic_error("invalid_request_error", e.what()), false, keep_alive);
  }
  CanonicalChatRequest creq;
  std::string err;
  if (!parse_anthropic_messages_request(body, creq, err, /*require_max_tokens=*/false)) {
    return send_http_response_impl(sock_handle, 400, "Bad Request", "application/json; charset=utf-8",
                                   format_anthropic_error("invalid_request_error", err), false, keep_alive);
  }
  std::shared_lock<std::shared_mutex> rlk;
  int load_status = 200;
  if (!acquire_model_runtime(creq.model, rlk, err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    const char* a_type = (load_status == 404) ? "not_found_error" : (load_status == 500 ? "api_error" : "overloaded_error");
    return send_http_response_impl(sock_handle, load_status, st_txt, "application/json; charset=utf-8",
                                   format_anthropic_error(a_type, err), false, keep_alive);
  }
  PreparedCanonicalPrompt prep;
  if (!prepare_canonical_prompt(*active_rt_, creq, prep, err)) {
    return send_http_response_impl(sock_handle, 400, "Bad Request", "application/json; charset=utf-8",
                                   format_anthropic_error("invalid_request_error", err), false, keep_alive);
  }
  vx::JsonWriter jw;
  jw.begin_object().key("input_tokens").value(static_cast<int64_t>(prep.prompt_ids.size())).end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_openai_responses_create(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(), keep_alive);
  }
  CanonicalChatRequest creq;
  std::string err;
  if (!parse_openai_responses_request(body, response_store_.get(), creq, err)) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", err, keep_alive);
  }
  std::shared_lock<std::shared_mutex> rlk;
  int load_status = 200;
  if (!acquire_model_runtime(creq.model, rlk, err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    return send_json_error_impl(sock_handle, load_status, st_txt, err, keep_alive);
  }
  const std::string model_id = active_rt_->model_id();
  if (!creq.previous_response_id.empty() && response_store_) {
    const auto prev_rec = response_store_->get(creq.previous_response_id);
    if (prev_rec.has_value() && !prev_rec->model.empty() && prev_rec->model != model_id) {
      return send_json_error_impl(sock_handle, 400, "Bad Request",
                                  "previous_response_id '" + creq.previous_response_id +
                                      "' belongs to model '" + prev_rec->model +
                                      "', not active model '" + model_id + "'",
                                  keep_alive);
    }
  }
  const std::string resp_id = "resp_cx_" + std::to_string(req_seq_.fetch_add(1) + 1);
  const int64_t created_at = static_cast<int64_t>(std::time(nullptr));

  auto save_response = [&](const CanonicalChatResult& cres, const std::string& resp_json) {
    if (!creq.store_response || !response_store_) return;
    StoredResponse rec;
    rec.id = resp_id;
    rec.model = model_id;
    rec.created_at = created_at;
    rec.response_json = resp_json;
    rec.history = creq.messages;
    ChatMessage am;
    am.role = "assistant";
    am.content = cres.content;
    am.reasoning_content = cres.reasoning;
    am.tool_calls = cres.tool_calls;
    rec.history.push_back(std::move(am));
    response_store_->put(std::move(rec));
  };

  auto send_canonical_err = [&](int st_code, const std::string& msg, std::string_view err_code = "") {
    const char* st_txt = (st_code == 400) ? "Bad Request"
                       : (st_code == 503) ? "Service Unavailable"
                                          : "Internal Server Error";
    const char* e_type = (st_code == 400) ? "invalid_request_error" : "server_error";
    const std::string_view extra_hdr = (st_code == 503) ? "Retry-After: 2\r\n" : "";
    return send_json_error_impl(sock_handle, st_code, st_txt, msg, keep_alive, e_type, err_code, extra_hdr);
  };

  if (!creq.stream) {
    CanonicalChatResult cres;
    int chat_status = 500;
    std::string err_code;
    if (!run_canonical_chat(*active_rt_, sock_handle, creq, {}, cres, err, {}, &chat_status, nullptr, {}, {}, &err_code)) {
      return send_canonical_err(chat_status, err, err_code);
    }
    const std::string resp_json = format_openai_responses_object(
        resp_id, model_id, created_at, cres, "", creq.previous_response_id, creq.metadata_json);
    save_response(cres, resp_json);
    return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                   resp_json, false, keep_alive);
  }

  // Pre-validate prompt and context budget BEFORE streaming HTTP 200 SSE headers!
  PreparedCanonicalPrompt prep;
  if (!prepare_canonical_prompt(*active_rt_, creq, prep, err)) {
    return send_canonical_err(400, err);
  }
  const int pre_prompt_len = static_cast<int>(prep.prompt_ids.size());
  if (active_rt_->max_context() - pre_prompt_len - 16 < 1) {
    return send_canonical_err(400,
                              "Prompt length (" + std::to_string(pre_prompt_len) + ") exceeds server --ctx " +
                                  std::to_string(active_rt_->max_context()),
                              "context_length_exceeded");
  }

  // OpenAI Responses API SSE streaming (uses ResponsesSseFormatter so tool call item_ids match final JSON 1:1)
  const bool sse_chunked = keep_alive;
  BoundedStreamQueue stream_q;
  std::atomic<bool> stream_disc{false};
  std::mutex sse_mu;
  bool headers_sent = false;
  ResponsesSseFormatter fmt(resp_id, model_id, created_at, creq.previous_response_id, creq.metadata_json);
  auto queue_sse_locked = [&](std::string_view payload) -> bool {
    return stream_q.push(format_sse_wire_chunk(payload, sse_chunked));
  };
  auto ensure_hdr_locked = [&]() -> bool {
    if (headers_sent) return true;
    headers_sent = true;
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n";
    hdr += sse_chunked ? "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n" : "Connection: close\r\n";
    hdr += cors_headers_block() + "\r\n";
    if (!stream_q.push(std::move(hdr))) return false;
    const std::string created = fmt.emit_created();
    return created.empty() || queue_sse_locked(created);
  };

  CanonicalChatResult cres;
  int chat_status = 500;
  std::string err_code;
  const bool ok = run_canonical_chat(
      *active_rt_, sock_handle, creq,
      [&](std::string_view c_d, std::string_view r_d) -> bool {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_hdr_locked()) return false;
        if (!r_d.empty()) {
          const std::string ev = fmt.emit_reasoning_delta(r_d);
          if (!ev.empty() && !queue_sse_locked(ev)) return false;
        }
        if (!c_d.empty()) {
          const std::string ev = fmt.emit_text_delta(c_d);
          if (!ev.empty() && !queue_sse_locked(ev)) return false;
        }
        return true;
      },
      cres, err,
      [&](const ToolCall& tc) -> bool {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_hdr_locked()) return false;
        const std::string ev = fmt.emit_tool_call(tc);
        return ev.empty() || queue_sse_locked(ev);
      },
      &chat_status, &prep,
      [&](int, int) {
        std::lock_guard<std::mutex> slk(sse_mu);
        (void)ensure_hdr_locked();
      },
      [&]() -> bool {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_hdr_locked()) return false;
        return queue_sse_locked(": ping\n\n");
      },
      &err_code, &stream_q);

  if (!ok) {
    std::lock_guard<std::mutex> slk(sse_mu);
    if (!headers_sent) return send_canonical_err(chat_status, err, err_code);
    if (err != "client disconnected" && !stream_q.is_cancelled()) {
      vx::JsonWriter ej;
      ej.begin_object()
          .key("type").value("error")
          .key("error").begin_object()
          .key("type").value(chat_status == 400 ? "invalid_request_error" : "server_error")
          .key("message").value(err)
          .end_object()
          .end_object();
      (void)queue_sse_locked(format_openai_responses_sse_event("error", ej.str()));
      (void)flush_stream_queue_now(csock, stream_q, stream_disc);
      (void)finish_sse_chunked(csock, sse_chunked);
    }
    return false;
  }
  std::lock_guard<std::mutex> slk(sse_mu);
  if (!ensure_hdr_locked()) return false;
  if (!flush_stream_queue_now(csock, stream_q, stream_disc)) return false;
  // Tool calls have already been emitted inline at the exact point they occurred (`Text A -> Tool -> Text B`)!
  // Close open reasoning/text items (with `"incomplete"` when truncated), persist Responses API state BEFORE
  // emitting terminal `response.completed` / `response.incomplete` SSE event so immediate follow-up
  // `GET /v1/responses/{id}` or `previous_response_id` requests never race with persistence!
  const std::string close_ev = fmt.close_open_items_for_completion(cres);
  if (!close_ev.empty() && !send_sse_chunk(csock, close_ev, sse_chunked)) return false;
  const std::string final_json = fmt.build_final_response_json(cres);
  save_response(cres, final_json);
  const std::string done_ev = fmt.emit_completed(cres, final_json);
  if (!done_ev.empty() && !send_sse_chunk(csock, done_ev, sse_chunked)) return false;
  return finish_sse_chunked(csock, sse_chunked) && sse_chunked;
}

bool OpenAIServer::handle_openai_responses_get(uintptr_t sock_handle,
                                               const std::string& resp_id,
                                               bool head_only,
                                               bool keep_alive) {
  if (!response_store_) {
    return send_json_error_impl(sock_handle, 404, "Not Found", "Response not found: " + resp_id, keep_alive);
  }
  const auto rec = response_store_->get(resp_id);
  if (!rec.has_value()) {
    return send_json_error_impl(sock_handle, 404, "Not Found", "Response not found: " + resp_id, keep_alive);
  }
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                 rec->response_json, head_only, keep_alive);
}

bool OpenAIServer::handle_openai_responses_delete(uintptr_t sock_handle,
                                                  const std::string& resp_id,
                                                  bool keep_alive) {
  if (!response_store_ || !response_store_->erase(resp_id)) {
    return send_json_error_impl(sock_handle, 404, "Not Found", "Response not found: " + resp_id, keep_alive);
  }
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(resp_id);
  jw.key("object").value("response.deleted");
  jw.key("deleted").value(true);
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_ollama_show(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  std::string req_name;
  try {
    const auto dom = JsonValue::parse(body_str);
    if (const auto* m = dom.find("model"); m && m->is_string()) req_name = m->str;
    else if (const auto* n = dom.find("name"); n && n->is_string()) req_name = n->str;
  } catch (...) {
  }
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  if (active_rt_ && (req_name.empty() || req_name == active_rt_->model_id())) {
    const auto& sp = active_rt_->target().spec();
    const std::string out = format_ollama_show(
        active_rt_->model_id(), active_rt_->owned->family, active_rt_->owned->quant_tag,
        sp.n_layer, sp.n_embd, active_rt_->max_context(), active_rt_->vision() != nullptr);
    return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", out, false, keep_alive);
  }
  {
    std::lock_guard<std::mutex> clk(catalog_mu_);
    for (const auto& c : catalog_) {
      if (req_name.empty() || c.id == req_name) {
        const std::string out = format_ollama_show(
            c.id, c.family, c.quantization, c.n_layer, c.n_embd, c.context_length, !c.vision_path.empty());
        return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", out, false, keep_alive);
      }
    }
  }
  return send_json_error_impl(sock_handle, 404, "Not Found", "Model not found: " + req_name, keep_alive);
}

bool OpenAIServer::handle_ollama_chat(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(), keep_alive);
  }
  CanonicalChatRequest creq;
  std::string err;
  if (!parse_ollama_chat_request(body, creq, err)) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", err, keep_alive);
  }
  std::shared_lock<std::shared_mutex> rlk;
  int load_status = 200;
  if (!acquire_model_runtime(creq.model, rlk, err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    return send_json_error_impl(sock_handle, load_status, st_txt, err, keep_alive);
  }
  const std::string model_id = active_rt_->model_id();

  auto send_oll_err = [&](int st_code, const std::string& msg, std::string_view err_code = "") {
    const char* st_txt = (st_code == 400) ? "Bad Request"
                       : (st_code == 503) ? "Service Unavailable"
                                          : "Internal Server Error";
    const char* e_type = (st_code == 400) ? "invalid_request_error" : "server_error";
    const std::string_view extra_hdr = (st_code == 503) ? "Retry-After: 2\r\n" : "";
    return send_json_error_impl(sock_handle, st_code, st_txt, msg, keep_alive, e_type, err_code, extra_hdr);
  };

  if (!creq.stream) {
    CanonicalChatResult cres;
    int chat_status = 500;
    std::string err_code;
    if (!run_canonical_chat(*active_rt_, sock_handle, creq, {}, cres, err, {}, &chat_status, nullptr, {}, {}, &err_code)) {
      return send_oll_err(chat_status, err, err_code);
    }
    return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                   format_ollama_chat_response(model_id, cres), false, keep_alive);
  }

  const bool chunked = keep_alive;
  BoundedStreamQueue stream_q;
  std::atomic<bool> stream_disc{false};
  bool hdr_sent = false;
  auto ensure_hdr = [&]() -> bool {
    if (hdr_sent) return true;
    hdr_sent = true;
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/x-ndjson; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n";
    hdr += chunked ? "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n" : "Connection: close\r\n";
    hdr += cors_headers_block() + "\r\n";
    return stream_q.push(std::move(hdr));
  };
  CanonicalChatResult cres;
  int chat_status = 500;
  std::string err_code;
  const bool ok = run_canonical_chat(
      *active_rt_, sock_handle, creq,
      [&](std::string_view c_d, std::string_view r_d) -> bool {
        if (!ensure_hdr()) return false;
        const std::string line = format_ollama_chat_stream_chunk(model_id, c_d, r_d, false) + "\n";
        return stream_q.push(format_sse_wire_chunk(line, chunked));
      },
      cres, err, {}, &chat_status, nullptr, {}, {}, &err_code, &stream_q);
  if (!ok) {
    if (!hdr_sent) return send_oll_err(chat_status, err, err_code);
    if (!stream_disc.load(std::memory_order_acquire) && err != "client disconnected") {
      if (flush_stream_queue_now(csock, stream_q, stream_disc)) {
        vx::JsonWriter ejw;
        ejw.begin_object();
        ejw.key("error").value(err.empty() ? std::string("Inference failed") : err);
        ejw.end_object();
        const std::string err_line = ejw.str() + "\n";
        const bool sent = send_sse_chunk(csock, err_line, chunked) && finish_sse_chunked(csock, chunked);
        return sent && chunked;
      }
    }
    return false;
  }
  if (!ensure_hdr() || !flush_stream_queue_now(csock, stream_q, stream_disc)) return false;
  // Ollama streaming parity: emit tool_calls in a `done: false` chunk BEFORE the terminal `done: true` chunk!
  if (!cres.tool_calls.empty()) {
    const std::string tc_line = format_ollama_chat_tool_calls_chunk(model_id, cres.tool_calls) + "\n";
    if (!send_sse_chunk(csock, tc_line, chunked)) return false;
  }
  const std::string done_line =
      format_ollama_chat_stream_chunk(model_id, "", "", true, &cres, /*include_tool_calls=*/false) + "\n";
  if (!send_sse_chunk(csock, done_line, chunked)) return false;
  return finish_sse_chunked(csock, chunked) && chunked;
}

bool OpenAIServer::handle_ollama_generate(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(), keep_alive);
  }
  CanonicalChatRequest creq;
  std::string err;
  if (!parse_ollama_generate_request(body, creq, err)) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", err, keep_alive);
  }
  std::shared_lock<std::shared_mutex> rlk;
  int load_status = 200;
  if (!acquire_model_runtime(creq.model, rlk, err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    return send_json_error_impl(sock_handle, load_status, st_txt, err, keep_alive);
  }
  const std::string model_id = active_rt_->model_id();

  auto send_gen_err = [&](int st_code, const std::string& msg, std::string_view err_code = "") {
    const char* st_txt = (st_code == 400) ? "Bad Request"
                       : (st_code == 503) ? "Service Unavailable"
                                          : "Internal Server Error";
    const char* e_type = (st_code == 400) ? "invalid_request_error" : "server_error";
    const std::string_view extra_hdr = (st_code == 503) ? "Retry-After: 2\r\n" : "";
    return send_json_error_impl(sock_handle, st_code, st_txt, msg, keep_alive, e_type, err_code, extra_hdr);
  };

  if (!creq.stream) {
    CanonicalChatResult cres;
    int chat_status = 500;
    std::string err_code;
    if (!run_canonical_chat(*active_rt_, sock_handle, creq, {}, cres, err, {}, &chat_status, nullptr, {}, {}, &err_code)) {
      return send_gen_err(chat_status, err, err_code);
    }
    return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8",
                                   format_ollama_generate_response(model_id, cres), false, keep_alive);
  }

  const bool chunked = keep_alive;
  BoundedStreamQueue stream_q;
  std::atomic<bool> stream_disc{false};
  bool hdr_sent = false;
  auto ensure_hdr = [&]() -> bool {
    if (hdr_sent) return true;
    hdr_sent = true;
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/x-ndjson; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n";
    hdr += chunked ? "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n" : "Connection: close\r\n";
    hdr += cors_headers_block() + "\r\n";
    return stream_q.push(std::move(hdr));
  };
  CanonicalChatResult cres;
  int chat_status = 500;
  std::string err_code;
  const bool ok = run_canonical_chat(
      *active_rt_, sock_handle, creq,
      [&](std::string_view c_d, std::string_view r_d) -> bool {
        if (!ensure_hdr()) return false;
        const std::string line = format_ollama_generate_stream_chunk(model_id, c_d, r_d, false) + "\n";
        return stream_q.push(format_sse_wire_chunk(line, chunked));
      },
      cres, err, {}, &chat_status, nullptr, {}, {}, &err_code, &stream_q);
  if (!ok) {
    if (!hdr_sent) return send_gen_err(chat_status, err, err_code);
    if (!stream_disc.load(std::memory_order_acquire) && err != "client disconnected") {
      if (flush_stream_queue_now(csock, stream_q, stream_disc)) {
        vx::JsonWriter ejw;
        ejw.begin_object();
        ejw.key("error").value(err.empty() ? std::string("Inference failed") : err);
        ejw.end_object();
        const std::string err_line = ejw.str() + "\n";
        const bool sent = send_sse_chunk(csock, err_line, chunked) && finish_sse_chunked(csock, chunked);
        return sent && chunked;
      }
    }
    return false;
  }
  if (!ensure_hdr() || !flush_stream_queue_now(csock, stream_q, stream_disc)) return false;
  const std::string done_line = format_ollama_generate_stream_chunk(model_id, "", "", true, &cres) + "\n";
  if (!send_sse_chunk(csock, done_line, chunked)) return false;
  return finish_sse_chunked(csock, chunked) && chunked;
}

bool OpenAIServer::handle_ollama_embed(uintptr_t sock_handle,
                                       const std::string& body_str,
                                       bool legacy_embeddings,
                                       bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(), keep_alive);
  }
  if (!body.is_object()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Request body must be a JSON object", keep_alive);
  }
  const std::string req_model = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  std::string load_err;
  int load_status = 200;
  if (!acquire_model_runtime(req_model, rlk, load_err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    return send_json_error_impl(sock_handle, load_status, st_txt, load_err, keep_alive);
  }
  auto& rt = *active_rt_;
  const auto& tok = rt.tok();

  std::vector<std::vector<int32_t>> token_inputs;
  if (legacy_embeddings) {
    const JsonValue* pv = body.find("prompt");
    if (!pv || !pv->is_string() || pv->str.empty()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "'prompt' string is required", keep_alive);
    }
    auto ids = tok.encode(pv->str);
    if (ids.empty()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded prompt is empty", keep_alive);
    token_inputs.push_back(std::move(ids));
  } else {
    const JsonValue* iv = body.find("input");
    if (!iv || iv->is_null()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "'input' is required", keep_alive);
    }
    if (iv->is_string()) {
      auto ids = tok.encode(iv->str);
      if (ids.empty()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded input is empty", keep_alive);
      token_inputs.push_back(std::move(ids));
    } else if (iv->is_array() && !iv->arr.empty()) {
      for (const auto& el : iv->arr) {
        if (!el.is_string()) {
          return send_json_error_impl(sock_handle, 400, "Bad Request", "'input' array elements must be strings", keep_alive);
        }
        auto ids = tok.encode(el.str);
        if (ids.empty()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded input entry is empty", keep_alive);
        token_inputs.push_back(std::move(ids));
      }
    } else {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "'input' must be a string or string array", keep_alive);
    }
  }

  for (const auto& ids : token_inputs) {
    if (static_cast<int>(ids.size()) > rt.max_context()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request",
                                  "Embedding input length (" + std::to_string(ids.size()) +
                                      ") exceeds server --ctx " + std::to_string(rt.max_context()),
                                  keep_alive, "invalid_request_error", "context_length_exceeded");
    }
  }

  std::vector<std::shared_ptr<spec::EmbeddingJobHandle>> handles;
  handles.reserve(token_inputs.size());
  for (auto& ids : token_inputs) {
    spec::EmbeddingRequest er{};
    er.tokens = std::move(ids);
    er.mean_pool = false;
    er.l2_normalize = true;
    er.is_cancelled = [this, csock]() { return stop_requested_.load() || is_socket_disconnected(csock); };
    handles.push_back(rt.scheduler->submit_embedding(std::move(er)));
  }

  int total_prompt_tokens = 0;
  std::vector<spec::EmbeddingResult> results;
  results.reserve(handles.size());
  for (auto& h : handles) {
    auto r = h->wait();
    if (r.cancelled) return false;
    if (!r.error.empty()) {
      const int st = is_capacity_503_error(r.error) ? 503 : 500;
      const char* st_txt = (st == 503) ? "Service Unavailable" : "Internal Server Error";
      return send_json_error_impl(sock_handle, st, st_txt, "Embedding extraction failed: " + r.error, keep_alive,
                                  "server_error", "", (st == 503) ? "Retry-After: 2\r\n" : "");
    }
    total_prompt_tokens += r.prompt_tokens;
    results.push_back(std::move(r));
  }

  vx::JsonWriter jw;
  jw.begin_object();
  if (legacy_embeddings) {
    jw.key("embedding").begin_array();
    if (!results.empty()) {
      for (float v : results[0].embedding) jw.value(static_cast<double>(v));
    }
    jw.end_array();
  } else {
    jw.key("model").value(rt.model_id());
    jw.key("embeddings").begin_array();
    for (const auto& r : results) {
      jw.begin_array();
      for (float v : r.embedding) jw.value(static_cast<double>(v));
      jw.end_array();
    }
    jw.end_array();
    jw.key("prompt_eval_count").value(total_prompt_tokens);
  }
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_tokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  if (!active_rt_) return send_json_error_impl(sock_handle, 503, "Service Unavailable", "No model loaded", keep_alive);
  const auto& tok = active_rt_->tok();
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(), keep_alive);
  }
  if (!body.is_object()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Request JSON root must be an object", keep_alive);
  }
  const JsonValue* cv = body.find("content");
  if (!cv) cv = body.find("prompt");
  if (!cv) cv = body.find("text");
  if (!cv || !cv->is_string()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'content' (or 'prompt'/'text') string is required", keep_alive);
  }
  const bool add_special = body.find("add_special") ? body.find("add_special")->as_bool(tok.add_bos_default())
                                                    : tok.add_bos_default();
  const bool parse_special = body.find("parse_special") ? body.find("parse_special")->as_bool(true) : true;
  const bool with_pieces = body.find("with_pieces") ? body.find("with_pieces")->as_bool(false) : false;

  const std::vector<int32_t> ids = tok.encode(cv->str, add_special, parse_special);
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("tokens").begin_array();
  for (int32_t id : ids) jw.value(id);
  jw.end_array();
  if (with_pieces) {
    jw.key("pieces").begin_array();
    for (int32_t id : ids) jw.value(tok.token_to_bytes(id));
    jw.end_array();
  }
  jw.key("count").value(static_cast<int64_t>(ids.size()));
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_detokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  if (!active_rt_) return send_json_error_impl(sock_handle, 503, "Service Unavailable", "No model loaded", keep_alive);
  const auto& tok = active_rt_->tok();
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(), keep_alive);
  }
  if (!body.is_object()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Request JSON root must be an object", keep_alive);
  }
  const JsonValue* tv = body.find("tokens");
  if (!tv || !tv->is_array()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'tokens' integer array is required", keep_alive);
  }
  std::vector<int32_t> ids;
  ids.reserve(tv->arr.size());
  for (const auto& elem : tv->arr) {
    if (!elem.is_number()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "All elements in 'tokens' must be integers", keep_alive);
    }
    const int64_t id = elem.as_int64(-1);
    if (id < 0 || id >= tok.vocab_size()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "Token ID out of vocabulary range", keep_alive);
    }
    ids.push_back(static_cast<int32_t>(id));
  }
  const bool skip_special = body.find("skip_special") ? body.find("skip_special")->as_bool(false) : false;
  const std::string text = tok.decode(ids, skip_special);

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("content").value(text);
  jw.key("text").value(text);
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_slots(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  if (!active_rt_) {
    return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", "[]", head_only, keep_alive);
  }
  const auto slots = active_rt_->scheduler->snapshot_slots();
  vx::JsonWriter jw;
  jw.begin_array();
  for (const auto& s : slots) {
    jw.begin_object();
    jw.key("id").value(s.slot_id);
    jw.key("is_processing").value(s.active);
    jw.key("state").value(s.state);
    jw.key("request_id").value(s.request_id);
    jw.key("n_ctx").value(active_rt_->max_context());
    jw.key("prompt_tokens").value(s.prompt_tokens);
    jw.key("prefilled_tokens").value(s.prefilled_tokens);
    jw.key("reused_prefix_tokens").value(s.reused_prefix_tokens);
    jw.key("generated_tokens").value(s.generated_tokens);
    jw.key("max_new_tokens").value(s.max_new_tokens);
    jw.key("kv_len").value(s.kv_len);
    jw.end_object();
  }
  jw.end_array();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), head_only, keep_alive);
}

bool OpenAIServer::handle_metrics(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  if (!active_rt_) {
    return send_http_response_impl(sock_handle, 200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                                   "axd_up 0\n", head_only, keep_alive);
  }
  const auto m = active_rt_->scheduler->snapshot_metrics();
  const auto& estats = active_rt_->target().stats();
  std::string out;
  out.reserve(2048);
  auto gauge = [&](const char* name, const char* help, double val) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%.6g", val);
    out += "# HELP "; out += name; out += " "; out += help; out += "\n";
    out += "# TYPE "; out += name; out += " gauge\n";
    out += name; out += " "; out += buf; out += "\n";
  };
  auto counter = [&](const char* name, const char* help, uint64_t val) {
    out += "# HELP "; out += name; out += " "; out += help; out += "\n";
    out += "# TYPE "; out += name; out += " counter\n";
    out += name; out += " "; out += std::to_string(val); out += "\n";
  };

  gauge("axd_slots_max", "Maximum concurrent batch slots", m.max_slots);
  gauge("axd_slots_active", "Currently active batch slots", m.active_slots);
  gauge("axd_slots_prefilling", "Slots currently running chunked prefill", m.prefilling_slots);
  gauge("axd_slots_decoding", "Slots currently in batched decode", m.decoding_slots);
  gauge("axd_requests_queued", "Requests waiting in admission queue", m.queued_requests);
  gauge("axd_embeddings_queued", "Embedding requests waiting in queue", m.queued_embeddings);
  counter("axd_requests_total", "Total generation requests submitted", m.requests_total);
  counter("axd_requests_completed_total", "Total generation requests completed", m.requests_completed);
  counter("axd_requests_cancelled_total", "Total generation requests cancelled by client disconnect", m.requests_cancelled);
  counter("axd_requests_failed_total", "Total generation requests failed", m.requests_failed);
  counter("axd_prompt_tokens_total", "Total prompt tokens processed", m.prompt_tokens_total);
  counter("axd_cached_prefix_tokens_total", "Total prompt prefix tokens served zero-copy from KV cache", m.cached_prefix_tokens_total);
  counter("axd_generated_tokens_total", "Total output tokens generated", m.generated_tokens_total);
  counter("axd_decode_steps_total", "Total batched decode steps executed", m.decode_steps_total);
  gauge("axd_batch_avg_size", "Average active slots per batched decode step", m.avg_batch_size());
  gauge("axd_spec_accept_length", "Mean accepted tokens E[tau] per speculative verify round", m.avg_accept_len());
  gauge("axd_engine_prefill_tokens_per_second", "Cumulative engine prefill throughput",
        estats.prefill_ms > 0.0 ? (static_cast<double>(estats.prefill_tokens) * 1000.0 / estats.prefill_ms) : 0.0);
  counter("axd_embeddings_total", "Total embedding vectors extracted", m.embeddings_total);
  if (m.uses_paged_kv) {
    gauge("axd_paged_kv_blocks_total", "Total Paged KV physical blocks", m.paged_kv.blocks_total);
    gauge("axd_paged_kv_blocks_used", "Currently referenced Paged KV blocks", m.paged_kv.blocks_active);
    gauge("axd_paged_kv_blocks_cached", "Idle Radix-cached Paged KV blocks", m.paged_kv.blocks_cached);
    gauge("axd_paged_kv_prefix_hit_ratio", "Radix Prefix Cache block hit ratio", m.paged_kv.hit_rate());
  }
  return send_http_response_impl(sock_handle, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", out, head_only, keep_alive);
}

bool OpenAIServer::handle_embeddings(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(), keep_alive);
  }
  if (!body.is_object()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Request JSON root must be an object", keep_alive);
  }
  const std::string req_model = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  std::string load_err;
  int load_status = 200;
  if (!acquire_model_runtime(req_model, rlk, load_err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    return send_json_error_impl(sock_handle, load_status, st_txt, load_err, keep_alive);
  }
  auto& rt = *active_rt_;
  const auto& tok = rt.tok();

  const JsonValue* inp = body.find("input");
  if (!inp) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'input' is required", keep_alive);
  }

  std::vector<std::vector<int32_t>> token_inputs;
  auto parse_tok_arr = [&](const JsonValue& arr, std::vector<int32_t>& out_ids) -> bool {
    out_ids.clear();
    out_ids.reserve(arr.arr.size());
    for (const auto& x : arr.arr) {
      if (!x.is_number()) return false;
      const int64_t tid = x.as_int64(-1);
      if (tid < 0 || tid >= tok.vocab_size()) return false;
      out_ids.push_back(static_cast<int32_t>(tid));
    }
    return !out_ids.empty();
  };

  if (inp->is_string()) {
    auto ids = tok.encode(inp->str);
    if (ids.empty()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded input is empty", keep_alive);
    token_inputs.push_back(std::move(ids));
  } else if (inp->is_array() && !inp->arr.empty()) {
    if (inp->arr[0].is_string()) {
      for (const auto& elem : inp->arr) {
        if (!elem.is_string()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Mixed types in 'input' array", keep_alive);
        auto ids = tok.encode(elem.str);
        if (ids.empty()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded input entry is empty", keep_alive);
        token_inputs.push_back(std::move(ids));
      }
    } else if (inp->arr[0].is_number()) {
      std::vector<int32_t> ids;
      if (!parse_tok_arr(*inp, ids)) {
        return send_json_error_impl(sock_handle, 400, "Bad Request", "Invalid token ID array in 'input'", keep_alive);
      }
      token_inputs.push_back(std::move(ids));
    } else if (inp->arr[0].is_array()) {
      for (const auto& sub : inp->arr) {
        std::vector<int32_t> ids;
        if (!sub.is_array() || !parse_tok_arr(sub, ids)) {
          return send_json_error_impl(sock_handle, 400, "Bad Request", "Invalid nested token ID array in 'input'", keep_alive);
        }
        token_inputs.push_back(std::move(ids));
      }
    } else {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "Unsupported 'input' array element type", keep_alive);
    }
  } else {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'input' must be a string, string array, or token-ID array", keep_alive);
  }

  for (const auto& ids : token_inputs) {
    if (static_cast<int>(ids.size()) > rt.max_context()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request",
                                  "Embedding input length (" + std::to_string(ids.size()) +
                                      ") exceeds server --ctx " + std::to_string(rt.max_context()),
                                  keep_alive, "invalid_request_error", "context_length_exceeded");
    }
  }

  const std::string enc_fmt = body.find("encoding_format") ? body.find("encoding_format")->as_string("float") : "float";
  if (enc_fmt != "float" && enc_fmt != "base64") {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'encoding_format' must be 'float' or 'base64'", keep_alive);
  }
  const std::string pooling = body.find("pooling") ? ascii_lower(body.find("pooling")->as_string("last")) : "last";
  const bool mean_pool = (pooling == "mean" || pooling == "avg");
  const bool l2_norm = body.find("normalize") ? body.find("normalize")->as_bool(true) : true;

  std::vector<std::shared_ptr<spec::EmbeddingJobHandle>> handles;
  handles.reserve(token_inputs.size());
  for (auto& ids : token_inputs) {
    spec::EmbeddingRequest er{};
    er.tokens = std::move(ids);
    er.mean_pool = mean_pool;
    er.l2_normalize = l2_norm;
    er.is_cancelled = [this, csock]() { return stop_requested_.load() || is_socket_disconnected(csock); };
    handles.push_back(rt.scheduler->submit_embedding(std::move(er)));
  }

  int total_prompt_tokens = 0;
  std::vector<spec::EmbeddingResult> results;
  results.reserve(handles.size());
  for (auto& h : handles) {
    auto r = h->wait();
    if (r.cancelled) return false;
    if (!r.error.empty()) {
      return send_json_error_impl(sock_handle, 500, "Internal Server Error", "Embedding extraction failed: " + r.error, keep_alive);
    }
    total_prompt_tokens += r.prompt_tokens;
    results.push_back(std::move(r));
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("object").value("list");
  jw.key("data").begin_array();
  for (size_t i = 0; i < results.size(); ++i) {
    jw.begin_object();
    jw.key("object").value("embedding");
    jw.key("index").value(static_cast<int64_t>(i));
    if (enc_fmt == "base64") {
      const auto* raw = reinterpret_cast<const uint8_t*>(results[i].embedding.data());
      jw.key("embedding").value(base64_encode_bytes(raw, results[i].embedding.size() * sizeof(float)));
    } else {
      jw.key("embedding").begin_array();
      for (float v : results[i].embedding) jw.value(static_cast<double>(v));
      jw.end_array();
    }
    jw.end_object();
  }
  jw.end_array();
  jw.key("model").value(rt.model_id());
  jw.key("usage").begin_object();
  jw.key("prompt_tokens").value(total_prompt_tokens);
  jw.key("total_tokens").value(total_prompt_tokens);
  jw.end_object();
  jw.end_object();

  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_chat_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);

  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(), keep_alive);
  }
  if (!body.is_object()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Request JSON root must be an object", keep_alive);
  }
  const std::string req_model = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  std::string load_err;
  int load_status = 200;
  if (!acquire_model_runtime(req_model, rlk, load_err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    return send_json_error_impl(sock_handle, load_status, st_txt, load_err, keep_alive);
  }
  auto& rt = *active_rt_;
  const auto& tok = rt.tok();
  const auto& target = rt.target();

  const JsonValue* msgs_val = body.find("messages");
  if (!msgs_val || !msgs_val->is_array() || msgs_val->arr.empty()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'messages' must be a non-empty array", keep_alive);
  }

  std::vector<ChatMessage> messages;
  messages.reserve(msgs_val->arr.size());
  for (const auto& item : msgs_val->arr) {
    if (!item.is_object()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "Each entry in 'messages' must be an object", keep_alive);
    }
    const JsonValue* role_v = item.find("role");
    if (!role_v || !role_v->is_string()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "Each message requires a string 'role'", keep_alive);
    }
    ChatMessage cm;
    cm.role = role_v->str;
    extract_message_content(item.find("content"), cm.content, cm.images);
    if (const JsonValue* rc = item.find("reasoning_content"); rc && rc->is_string()) {
      cm.reasoning_content = rc->str;
    } else if (const JsonValue* rs = item.find("reasoning"); rs && rs->is_string()) {
      cm.reasoning_content = rs->str;
    }
    if (const JsonValue* nm = item.find("name"); nm && nm->is_string()) {
      cm.name = nm->str;
    }
    if (const JsonValue* tcid = item.find("tool_call_id"); tcid && tcid->is_string()) {
      cm.tool_call_id = tcid->str;
    }
    if (const JsonValue* tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
      for (const auto& tc_item : tcs->arr) {
        if (!tc_item.is_object()) continue;
        ToolCall tc;
        if (const JsonValue* idv = tc_item.find("id"); idv && idv->is_string()) tc.id = idv->str;
        const JsonValue* fn = tc_item.find("function");
        const JsonValue* src_fn = (fn && fn->is_object()) ? fn : &tc_item;
        if (const JsonValue* fn_name = src_fn->find("name"); fn_name && fn_name->is_string()) {
          tc.name = fn_name->str;
        }
        if (const JsonValue* fn_args = src_fn->find("arguments")) {
          if (fn_args->is_string()) tc.arguments = fn_args->str;
          else if (fn_args->is_object()) tc.arguments = fn_args->dump();
        }
        if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
      }
    }
    messages.push_back(std::move(cm));
  }

  ChatFormatOptions fmt_opts;
  if (const JsonValue* tools_v = body.find("tools"); tools_v && !tools_v->is_null()) {
    if (!tools_v->is_array()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "'tools' must be an array", keep_alive);
    }
    for (const auto& tv : tools_v->arr) {
      if (!tv.is_object()) {
        return send_json_error_impl(sock_handle, 400, "Bad Request", "Each entry in 'tools' must be an object", keep_alive);
      }
      const std::string ttype = tv.find("type") ? tv.find("type")->as_string("function") : "function";
      if (ttype == "namespace") {
        const std::string ns_name = tv.find("name") ? tv.find("name")->as_string("") : "";
        const bool ns_def = tv.find("defer_loading") ? tv.find("defer_loading")->as_bool(false) : false;
        if (const JsonValue* members = tv.find("tools"); members && members->is_array()) {
          for (const auto& mv : members->arr) {
            if (!mv.is_object()) continue;
            const JsonValue* mfn = mv.find("function");
            const JsonValue* fobj = (mfn && mfn->is_object()) ? mfn : &mv;
            std::string strict_err;
            if (!validate_openai_tool_strict_field(*fobj, strict_err)) {
              return send_json_error_impl(sock_handle, 400, "Bad Request", strict_err, keep_alive);
            }
            ToolDef td;
            td.namespace_name = ns_name;
            td.name = fobj->find("name") ? fobj->find("name")->as_string("") : "";
            td.description = fobj->find("description") ? fobj->find("description")->as_string("") : "";
            if (const JsonValue* pv = fobj->find("parameters"); pv && pv->is_object()) td.parameters = *pv;
            td.defer_loading = fobj->find("defer_loading") ? fobj->find("defer_loading")->as_bool(ns_def) : ns_def;
            if (!td.name.empty()) fmt_opts.tools.push_back(std::move(td));
          }
        }
        continue;
      }
      const JsonValue* fn = tv.find("function");
      const JsonValue* fobj = (fn && fn->is_object()) ? fn : &tv;
      std::string strict_err;
      if (!validate_openai_tool_strict_field(*fobj, strict_err)) {
        return send_json_error_impl(sock_handle, 400, "Bad Request", strict_err, keep_alive);
      }
      ToolDef td;
      td.name = fobj->find("name") ? fobj->find("name")->as_string("") : "";
      if (td.name.empty()) {
        return send_json_error_impl(sock_handle, 400, "Bad Request", "Each tool function requires a non-empty string 'name'", keep_alive);
      }
      td.description = fobj->find("description") ? fobj->find("description")->as_string("") : "";
      if (const JsonValue* pv = fobj->find("parameters"); pv && pv->is_object()) td.parameters = *pv;
      td.defer_loading = fobj->find("defer_loading") ? fobj->find("defer_loading")->as_bool(false) : false;
      fmt_opts.tools.push_back(std::move(td));
    }
  }

  if (const JsonValue* ptc = body.find("parallel_tool_calls"); ptc && ptc->is_bool()) {
    fmt_opts.parallel_tool_calls = ptc->b;
  }

  if (const JsonValue* tc_val = body.find("tool_choice"); tc_val && !tc_val->is_null()) {
    if (tc_val->is_string()) {
      if (tc_val->str == "auto") fmt_opts.tool_choice = ToolChoiceMode::Auto;
      else if (tc_val->str == "none") fmt_opts.tool_choice = ToolChoiceMode::None;
      else if (tc_val->str == "required") fmt_opts.tool_choice = ToolChoiceMode::Required;
      else {
        return send_json_error_impl(sock_handle, 400, "Bad Request", "Invalid 'tool_choice': expected 'auto', 'none', 'required', or function object", keep_alive);
      }
    } else if (tc_val->is_object()) {
      const JsonValue* fn = tc_val->find("function");
      const JsonValue* name_v = (fn && fn->is_object()) ? fn->find("name") : tc_val->find("name");
      if (!name_v || !name_v->is_string() || name_v->str.empty()) {
        return send_json_error_impl(sock_handle, 400, "Bad Request", "Object 'tool_choice' requires function.name", keep_alive);
      }
      fmt_opts.tool_choice = ToolChoiceMode::Named;
      fmt_opts.forced_tool_name = name_v->str;
    } else {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "Invalid 'tool_choice' type", keep_alive);
    }
  }
  if (fmt_opts.tool_choice == ToolChoiceMode::Required && fmt_opts.tools.empty()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "tool_choice='required' requires a non-empty 'tools' array", keep_alive);
  }
  if (fmt_opts.tool_choice == ToolChoiceMode::Named &&
      find_tool_def(fmt_opts.tools, fmt_opts.forced_tool_name) == nullptr) {
    return send_json_error_impl(sock_handle, 400, "Bad Request",
                                "tool_choice function '" + fmt_opts.forced_tool_name + "' is not declared in 'tools'",
                                keep_alive);
  }

  int n_choices = 1;
  if (const JsonValue* nv = body.find("n"); nv && !nv->is_null()) {
    if (!nv->is_number()) return send_json_error_impl(sock_handle, 400, "Bad Request", "'n' must be an integer in [1, 16]", keep_alive);
    const int64_t ni = nv->as_int64(-1);
    if (ni < 1 || ni > 16) return send_json_error_impl(sock_handle, 400, "Bad Request", "'n' must be in [1, 16]", keep_alive);
    n_choices = static_cast<int>(ni);
  }

  bool want_logprobs = false;
  int top_logprobs = 0;
  if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
    if (!lpv->is_bool()) return send_json_error_impl(sock_handle, 400, "Bad Request", "'logprobs' must be a boolean", keep_alive);
    want_logprobs = lpv->b;
  }
  if (const JsonValue* tlp = body.find("top_logprobs"); tlp && !tlp->is_null()) {
    if (!tlp->is_number()) return send_json_error_impl(sock_handle, 400, "Bad Request", "'top_logprobs' must be an integer in [0, 20]", keep_alive);
    const int64_t ti = tlp->as_int64(-1);
    if (ti < 0 || ti > 20) return send_json_error_impl(sock_handle, 400, "Bad Request", "'top_logprobs' must be in [0, 20]", keep_alive);
    top_logprobs = static_cast<int>(ti);
    if (top_logprobs > 0 && body.find("logprobs") == nullptr) want_logprobs = true;
  }
  if (!want_logprobs) top_logprobs = 0;

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  bool include_usage_chunk = false;
  if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
  }
  bool return_token_ids = false;
  if (const JsonValue* rti = body.find("vx_return_token_ids"); rti && !rti->is_null()) {
    if (!rti->is_bool()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "'vx_return_token_ids' must be a boolean", keep_alive);
    }
    return_token_ids = rti->b;
  }

  spec::SpecConfig base_scfg;
  int max_tokens = cfg_.resolve_default_max_tokens(rt.max_context());
  std::string samp_err;
  if (!parse_sampling_params(body, base_scfg, max_tokens, samp_err, max_tokens)) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", samp_err, keep_alive);
  }

  const bool is_muse = (target.spec().family == model::Family::MuseGlimmer);
  bool enable_thinking = false;
  bool explicit_thinking = false;
  std::string reasoning_effort = is_muse ? "auto" : "";
  if (const JsonValue* re = body.find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
    reasoning_effort = re->str;
    if (reasoning_effort != "auto") {
      enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
      explicit_thinking = true;
    }
  }
  if (const JsonValue* reas = body.find("enable_thinking"); reas && reas->is_bool()) {
    enable_thinking = reas->b;
    explicit_thinking = true;
  }
  if (const JsonValue* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
    if (const JsonValue* re = ctk->find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
      reasoning_effort = re->str;
      if (reasoning_effort != "auto") {
        enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
        explicit_thinking = true;
      }
    }
    if (const JsonValue* et = ctk->find("enable_thinking"); et && et->is_bool()) {
      enable_thinking = et->b;
      explicit_thinking = true;
    }
  }

  std::vector<std::string> stop_seqs;
  if (const JsonValue* st = body.find("stop")) {
    if (st->is_string() && !st->str.empty()) {
      stop_seqs.push_back(st->str);
    } else if (st->is_array()) {
      for (const auto& elem : st->arr) {
        if (elem.is_string() && !elem.str.empty()) stop_seqs.push_back(elem.str);
      }
    }
  }

  std::string schema_json;
  if (const JsonValue* rf = body.find("response_format"); rf && rf->is_object()) {
    const std::string rf_type = rf->find("type") ? rf->find("type")->as_string("text") : "text";
    if (rf_type == "json_schema") {
      const JsonValue* schema_obj = nullptr;
      if (const JsonValue* js = rf->find("json_schema"); js && js->is_object()) {
        schema_obj = js->find("schema");
      }
      if (!schema_obj) schema_obj = rf->find("schema");
      if (!schema_obj || !schema_obj->is_object()) {
        return send_json_error_impl(sock_handle, 400, "Bad Request",
                                    "response_format.type='json_schema' requires a 'json_schema.schema' object",
                                    keep_alive);
      }
      schema_json = schema_obj->dump();
      fmt_opts.response_schema_json = schema_json;
    } else if (rf_type == "json_object") {
      if (const JsonValue* schema_obj = rf->find("schema"); schema_obj && schema_obj->is_object()) {
        schema_json = schema_obj->dump();
      } else {
        schema_json = R"({"type":"object"})";
      }
      fmt_opts.response_schema_json = schema_json;
    } else if (rf_type != "text") {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "Unsupported response_format.type: " + rf_type, keep_alive);
    }
  }

  std::vector<std::string> all_image_sources;
  for (const auto& m : messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !rt.vision()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request",
                                "Image inputs require starting vx dense serve with --mmproj <vision.gguf>",
                                keep_alive);
  }

  const int default_spec_w =
      (rt.owned->default_spec_window > 0) ? rt.owned->default_spec_window : cfg_.default_spec_window;
  bool tools_active = false;
  bool forced_tool = false;
  std::string grammar_schema_to_compile;
  bool constrained_tool_grammar = false;
  int req_spec_window = default_spec_w;
  float req_relax_r = 0.0f;
  float req_relax_r_prose = 0.0f;
  bool req_greedy_needs_full_logits = false;
  resolve_dense_chat_spec_policy(
      is_muse,
      messages,
      fmt_opts.tools,
      fmt_opts.tool_choice,
      fmt_opts.forced_tool_name,
      schema_json,
      explicit_thinking,
      enable_thinking,
      reasoning_effort,
      base_scfg.temperature,
      default_spec_w,
      cfg_.default_relax_r,
      cfg_.default_relax_r_prose,
      tools_active,
      forced_tool,
      enable_thinking,
      grammar_schema_to_compile,
      constrained_tool_grammar,
      req_spec_window,
      req_relax_r,
      req_relax_r_prose,
      req_greedy_needs_full_logits);
  (void)req_greedy_needs_full_logits;

  fmt_opts.enable_thinking = enable_thinking;
  fmt_opts.reasoning_effort = reasoning_effort;
  fmt_opts.template_hint = target.spec().chat_template_hint;

  if (cfg_.reasoning_replay == "none") {
    for (auto& m : messages) m.reasoning_content.clear();
  } else if (cfg_.reasoning_replay == "last-turn") {
    int last_user = -1;
    int last_asst = -1;
    for (int i = 0; i < static_cast<int>(messages.size()); ++i) {
      if (messages[static_cast<size_t>(i)].role == "user") last_user = i;
      if (messages[static_cast<size_t>(i)].role == "assistant") last_asst = i;
    }
    bool active_tool_loop = false;
    for (int i = last_user + 1; i < static_cast<int>(messages.size()); ++i) {
      const auto& rm = messages[static_cast<size_t>(i)];
      if (rm.role == "tool" || (rm.role == "assistant" && !rm.tool_calls.empty())) {
        active_tool_loop = true;
        break;
      }
    }
    if (!active_tool_loop) {
      for (int i = 0; i < static_cast<int>(messages.size()); ++i) {
        if (messages[static_cast<size_t>(i)].role == "assistant" && i < last_asst) {
          messages[static_cast<size_t>(i)].reasoning_content.clear();
        }
      }
    }
  }
  MuseInitialChannel muse_init_chan = MuseInitialChannel::User;
  bool gemma4_init_in_thought = false;
  const std::string formatted_prompt =
      format_chat_messages(target.spec().family, messages, fmt_opts, &muse_init_chan, &gemma4_init_in_thought);
  const std::vector<int32_t> raw_prompt_ids = tok.encode(formatted_prompt);
  if (raw_prompt_ids.empty()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded prompt is empty", keep_alive);
  }

  const uint64_t req_num = req_seq_.fetch_add(1) + 1;
  const std::string cmpl_id = "chatcmpl-cx-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  std::vector<int32_t> prompt_ids;
  std::vector<std::shared_ptr<const vision::VisionEncodeResult>> req_img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
  if (!all_image_sources.empty()) {
    std::lock_guard<std::mutex> vlk(rt.vision_mu);
    std::vector<uint64_t> req_img_hashes;
    req_img_hashes.reserve(all_image_sources.size());
    req_img_results.reserve(all_image_sources.size());
    try {
      for (size_t i = 0; i < all_image_sources.size(); ++i) {
        const uint64_t h = hash_image_source_key(all_image_sources[i], cfg_.allow_local_images);
        req_img_hashes.push_back(h);
        if (i < rt.cached_img_hashes.size() && rt.cached_img_hashes[i] == h && rt.cached_img_results[i]) {
          req_img_results.push_back(rt.cached_img_results[i]);
        } else {
          auto enc = std::make_shared<vision::VisionEncodeResult>(
              rt.vision()->encode_source(all_image_sources[i], cfg_.allow_local_images, cfg_.allow_remote_images));
          req_img_results.push_back(std::move(enc));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, req_img_results, rt.vision()->spec(), prompt_ids, mm_spans);
      rt.cached_img_hashes = std::move(req_img_hashes);
      rt.cached_img_results = req_img_results;
    } catch (const std::exception& e) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Vision encoding failed: ") + e.what(), keep_alive);
    }
  } else {
    prompt_ids = raw_prompt_ids;
  }

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = rt.max_context() - prompt_len - 16;
  if (avail_gen < 1) {
    return send_json_error_impl(sock_handle, 400, "Bad Request",
                                "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                                    std::to_string(rt.max_context()),
                                keep_alive, "invalid_request_error", "context_length_exceeded");
  }
  max_tokens = std::min(max_tokens, avail_gen);

  std::unique_ptr<spec::JsonSchemaGrammar> grammar;
  if (!grammar_schema_to_compile.empty()) {
    if (base_scfg.ignore_eos) {
      return send_json_error_impl(sock_handle, 400, "Bad Request",
                                  "ignore_eos=true cannot be combined with grammar or structured output constraints",
                                  keep_alive);
    }
    try {
      std::shared_ptr<const spec::VocabByteTrie> trie;
      {
        std::lock_guard<std::mutex> tlk(rt.trie_mu);
        if (!rt.vocab_trie) rt.vocab_trie = spec::VocabByteTrie::build(tok);
        trie = rt.vocab_trie;
      }
      grammar = std::make_unique<spec::JsonSchemaGrammar>(grammar_schema_to_compile, std::move(trie), rt.all_end_toks);
    } catch (const std::exception& e) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what(), keep_alive);
    }
  }

  const bool sse_chunked = stream && keep_alive;
  BoundedStreamQueue stream_q;
  std::mutex sse_mu;
  bool sse_headers_sent = false;
  std::atomic<bool> client_disconnected{false};

  auto ensure_sse_headers_locked = [&]() -> bool {
    if (client_disconnected.load(std::memory_order_acquire) || stream_q.is_cancelled()) return false;
    if (sse_headers_sent) return true;
    sse_headers_sent = true;
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n";
    if (sse_chunked) {
      hdr += "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\nKeep-Alive: timeout=15, max=100\r\n";
    } else {
      hdr += "Connection: close\r\n";
    }
    hdr += "X-Accel-Buffering: no\r\n" + cors_headers_block() + "\r\n";
    if (!stream_q.push(std::move(hdr))) {
      client_disconnected.store(true, std::memory_order_release);
      return false;
    }
    for (int ci = 0; ci < n_choices; ++ci) {
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(cmpl_id);
      jw.key("object").value("chat.completion.chunk");
      jw.key("created").value(created_ts);
      jw.key("model").value(rt.model_id());
      jw.key("choices").begin_array();
      jw.begin_object();
      jw.key("index").value(ci);
      jw.key("delta").begin_object();
      jw.key("role").value("assistant");
      if (!tools_active) jw.key("content").value("");
      jw.end_object();
      jw.key("finish_reason").null();
      jw.end_object();
      jw.end_array();
      jw.end_object();
      if (!stream_q.push(format_sse_wire_chunk("data: " + jw.str() + "\n\n", sse_chunked))) {
        client_disconnected.store(true, std::memory_order_release);
        return false;
      }
    }
    return true;
  };

  auto send_sse_delta = [&](int choice_idx, std::string_view field_name, std::string_view text,
                            std::span<const TrackedLogprob> delta_lps = {},
                            std::span<const int32_t> delta_tok_ids = {}) -> bool {
    if (text.empty() && delta_tok_ids.empty() && (!want_logprobs || delta_lps.empty())) return true;
    std::lock_guard<std::mutex> slk(sse_mu);
    if (!ensure_sse_headers_locked()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(rt.model_id());
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(choice_idx);
    jw.key("delta").begin_object();
    if (!text.empty()) jw.key(field_name).value(text);
    jw.end_object();
    if (want_logprobs && !delta_lps.empty()) {
      jw.key("logprobs").begin_object();
      jw.key("content").begin_array();
      for (const auto& lpi : delta_lps) {
        write_chat_token_logprob_item(jw, tok, lpi.info);
      }
      jw.end_array();
      jw.end_object();
    }
    if (!delta_tok_ids.empty()) {
      jw.key("delta_token_ids").begin_array();
      for (int32_t tid : delta_tok_ids) jw.value(tid);
      jw.end_array();
    }
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();
    if (!stream_q.push(format_sse_wire_chunk("data: " + jw.str() + "\n\n", sse_chunked))) {
      client_disconnected.store(true, std::memory_order_release);
      return false;
    }
    return true;
  };

  struct ChoiceState {
    int index = 0;
    int reasoning_tokens = 0;
    bool stopped_on_single_tool = false;
    std::string acc_content;
    std::string acc_reasoning;
    std::vector<ToolCall> acc_tool_calls;
    tok::StreamDecoder content_dec;
    StopSequenceFilter stop_filter;
    TokenIdTracker tok_tracker;
    LogprobTracker lp_tracker;
    std::unique_ptr<MuseOutputStreamParser> muse_parser;
    std::unique_ptr<Gemma4OutputStreamParser> gemma4_parser;
    std::unique_ptr<TagOutputStreamParser> tag_parser;

    ChoiceState(const tok::Tokenizer& tk, const std::vector<std::string>& stops, bool track_tids, bool track_lps)
        : content_dec(tk), stop_filter(stops), tok_tracker(track_tids, !stops.empty()),
          lp_tracker(track_lps, !stops.empty()) {}
  };

  auto emit_choice_tool_calls = [&](ChoiceState& cs, std::vector<ToolCall>& parsed_tcs) -> bool {
    bool sent_tids = false;
    for (auto& tc : parsed_tcs) {
      if (!fmt_opts.parallel_tool_calls && !cs.acc_tool_calls.empty()) break;
      if (!is_tool_call_permitted(tc.name, fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name)) {
        continue;
      }
      const size_t tc_idx = cs.acc_tool_calls.size();
      if (tc.id.empty()) {
        tc.id = "call_cx_" + std::to_string(req_num) + "_" + std::to_string(cs.index) + "_" + std::to_string(tc_idx);
      }
      cs.acc_tool_calls.push_back(tc);
      if (stream) {
        std::vector<int32_t> dtids;
        if (!sent_tids) {
          dtids = cs.tok_tracker.drain_confirmed(false);
          sent_tids = true;
        }
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_sse_headers_locked()) return false;
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(cmpl_id);
        jw.key("object").value("chat.completion.chunk");
        jw.key("created").value(created_ts);
        jw.key("model").value(rt.model_id());
        jw.key("choices").begin_array();
        jw.begin_object();
        jw.key("index").value(cs.index);
        jw.key("delta").begin_object();
        jw.key("tool_calls").begin_array();
        jw.begin_object();
        jw.key("index").value(static_cast<int64_t>(tc_idx));
        jw.key("id").value(tc.id);
        jw.key("type").value("function");
        jw.key("function").begin_object();
        jw.key("name").value(tc.name);
        jw.key("arguments").value(tc.arguments);
        jw.end_object();
        jw.end_object();
        jw.end_array();
        jw.end_object();
        if (!dtids.empty()) {
          jw.key("delta_token_ids").begin_array();
          for (int32_t tid : dtids) jw.value(tid);
          jw.end_array();
        }
        jw.key("finish_reason").null();
        jw.end_object();
        jw.end_array();
        jw.end_object();
        if (!stream_q.push(format_sse_wire_chunk("data: " + jw.str() + "\n\n", sse_chunked))) {
          client_disconnected.store(true, std::memory_order_release);
          return false;
        }
      }
    }
    return true;
  };

  std::vector<std::unique_ptr<ChoiceState>> choices;
  std::vector<std::shared_ptr<spec::BatchJobHandle>> handles;
  choices.reserve(static_cast<size_t>(n_choices));
  handles.reserve(static_cast<size_t>(n_choices));

  const bool is_gemma4 = (rt.target().spec().family == model::Family::Gemma4);
  const bool buffer_non_muse_forced_tool = (!is_muse && constrained_tool_grammar);
  const bool parse_think_tags = (!is_muse && !is_gemma4 && !buffer_non_muse_forced_tool) &&
                                (!grammar || tools_active || enable_thinking);
  for (int ci = 0; ci < n_choices; ++ci) {
    auto cs = std::make_unique<ChoiceState>(tok, stop_seqs, return_token_ids, want_logprobs);
    cs->index = ci;
    if (is_muse) {
      cs->muse_parser = std::make_unique<MuseOutputStreamParser>(
          tok, rt.start_tok_id, rt.thought_end_tok_id, rt.content_start_tok_id,
          muse_init_chan,
          (muse_init_chan == MuseInitialChannel::Tool) ? fmt_opts.forced_tool_name : "",
          fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
          fmt_opts.parallel_tool_calls);
    } else if (is_gemma4 && !buffer_non_muse_forced_tool &&
               (!grammar || tools_active || enable_thinking)) {
      cs->gemma4_parser = std::make_unique<Gemma4OutputStreamParser>(
          &tok, rt.gemma4_ctrl,
          /*parse_channels=*/(!grammar || enable_thinking || tools_active),
          /*initial_in_thought=*/gemma4_init_in_thought,
          fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
          fmt_opts.parallel_tool_calls);
    } else if (!is_muse && !is_gemma4 && !buffer_non_muse_forced_tool &&
               (parse_think_tags || tools_active)) {
      cs->tag_parser = std::make_unique<TagOutputStreamParser>(
          parse_think_tags, /*initial_in_think=*/false,
          fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
          fmt_opts.parallel_tool_calls);
    }
    ChoiceState* csp = cs.get();
    choices.push_back(std::move(cs));

    spec::BatchRequest breq{};
    breq.prompt_tokens = prompt_ids;
    breq.max_new_tokens = max_tokens;
    breq.eos_id = base_scfg.ignore_eos ? -1 : tok.eos_id();
    breq.cfg = base_scfg;
    breq.cfg.min_tokens = std::min(base_scfg.min_tokens, max_tokens);
    breq.cfg.seed = base_scfg.seed + static_cast<uint64_t>(ci);
    breq.cfg.window_size = req_spec_window;
    breq.cfg.relax_r = req_relax_r;
    breq.cfg.relax_r_prose = req_relax_r_prose;
    breq.cfg.adaptive_relax = true;
    breq.cfg.extra_eos_ids = base_scfg.ignore_eos ? std::vector<int32_t>{} : rt.extra_eos_ids;
    breq.cfg.grammar = grammar.get();
    breq.cfg.tokenizer = &tok;
    breq.cfg.mm_spans = mm_spans;
    breq.want_logprobs = want_logprobs;
    breq.top_logprobs = top_logprobs;
    breq.allow_prefix_cache = true;
    breq.is_cancelled = [this, csock, stream, &stream_q, &client_disconnected]() -> bool {
      if (client_disconnected.load(std::memory_order_acquire) || stop_requested_.load(std::memory_order_acquire)) {
        return true;
      }
      if (stream) {
        if (stream_q.is_cancelled()) {
          client_disconnected.store(true, std::memory_order_release);
          return true;
        }
        return false;
      }
      if (is_socket_disconnected(csock)) {
        client_disconnected.store(true, std::memory_order_release);
        return true;
      }
      return false;
    };
    breq.on_token = [&rt, csp, stream, buffer_non_muse_forced_tool, &fmt_opts,
                     &send_sse_delta, &emit_choice_tool_calls](int32_t tok_id, const spec::TokenLogprobInfo* lp) -> bool {
      auto dispatch_parsed = [&](MuseParsedChunk& chunk) -> bool {
        if (!chunk.content_delta.empty()) {
          csp->tok_tracker.note_fed_text_token(tok_id, chunk.content_delta.size());
          csp->lp_tracker.note_fed_text(lp, chunk.content_delta.size());
        } else if (!chunk.reasoning_delta.empty() || !chunk.tool_calls.empty()) {
          csp->tok_tracker.note_direct_token(tok_id);
          csp->lp_tracker.note_direct(lp);
        } else {
          csp->tok_tracker.note_pending_piece_token(tok_id);
          csp->lp_tracker.note_pending_piece(lp);
        }
        if (!chunk.reasoning_delta.empty()) {
          csp->reasoning_tokens += 1;
          csp->acc_reasoning += chunk.reasoning_delta;
          const auto dtids = chunk.content_delta.empty() ? csp->tok_tracker.drain_confirmed(false) : std::vector<int32_t>{};
          const auto dlps = chunk.content_delta.empty() ? csp->lp_tracker.drain_direct() : std::vector<TrackedLogprob>{};
          if (stream && !send_sse_delta(csp->index, "reasoning_content", chunk.reasoning_delta, dlps, dtids)) return false;
        }
        if (!chunk.content_delta.empty()) {
          std::string emit_chunk;
          const bool matched_stop = csp->stop_filter.push(chunk.content_delta, emit_chunk);
          if (!emit_chunk.empty()) {
            csp->acc_content += emit_chunk;
            csp->tok_tracker.advance_emitted(emit_chunk.size());
            csp->lp_tracker.advance_emitted(emit_chunk.size());
            const auto dtids = csp->tok_tracker.drain_confirmed(false);
            const auto dlps = csp->lp_tracker.drain_confirmed_content();
            if (stream && !send_sse_delta(csp->index, "content", emit_chunk, dlps, dtids)) return false;
          }
          if (matched_stop) {
            csp->tok_tracker.mark_stopped();
            csp->lp_tracker.mark_stopped();
            return false;
          }
        }
        if (!chunk.tool_calls.empty()) {
          const std::string held = csp->stop_filter.flush();
          if (!held.empty()) {
            csp->acc_content += held;
            csp->tok_tracker.advance_emitted(held.size());
            csp->lp_tracker.advance_emitted(held.size());
            const auto dtids = csp->tok_tracker.drain_confirmed(false);
            const auto dlps = csp->lp_tracker.drain_confirmed_content();
            if (stream && !send_sse_delta(csp->index, "content", held, dlps, dtids)) return false;
          }
          (void)csp->lp_tracker.drain_direct();
          if (!emit_choice_tool_calls(*csp, chunk.tool_calls)) return false;
          if (!fmt_opts.parallel_tool_calls && !csp->acc_tool_calls.empty()) {
            csp->stopped_on_single_tool = true;
            return false;
          }
        }
        return true;
      };
      if (csp->muse_parser) {
        MuseParsedChunk chunk;
        csp->muse_parser->push_token(tok_id, chunk);
        return dispatch_parsed(chunk);
      }
      if (csp->gemma4_parser) {
        MuseParsedChunk chunk;
        csp->gemma4_parser->push_token(tok_id, chunk);
        return dispatch_parsed(chunk);
      }
      if (csp->tag_parser) {
        MuseParsedChunk chunk;
        csp->tag_parser->push_token(tok_id, rt.think_ids, csp->content_dec, chunk);
        return dispatch_parsed(chunk);
      }

      const std::string piece = csp->content_dec.push(tok_id, /*skip_special=*/true);
      if (piece.empty()) {
        csp->tok_tracker.note_pending_piece_token(tok_id);
        csp->lp_tracker.note_pending_piece(lp);
        return true;
      }
      csp->tok_tracker.note_fed_text_token(tok_id, piece.size());
      csp->lp_tracker.note_fed_text(lp, piece.size());
      std::string emit_chunk;
      const bool matched_stop = csp->stop_filter.push(piece, emit_chunk);
      if (!emit_chunk.empty()) {
        csp->acc_content += emit_chunk;
        csp->tok_tracker.advance_emitted(emit_chunk.size());
        csp->lp_tracker.advance_emitted(emit_chunk.size());
        const auto dlps = csp->lp_tracker.drain_confirmed_content();
        if (!stream || !buffer_non_muse_forced_tool) {
          const auto dtids = csp->tok_tracker.drain_confirmed(false);
          if (stream && !send_sse_delta(csp->index, "content", emit_chunk, dlps, dtids)) {
            return false;
          }
        }
      }
      if (matched_stop) {
        csp->tok_tracker.mark_stopped();
        csp->lp_tracker.mark_stopped();
        return false;
      }
      return true;
    };
    handles.push_back(rt.scheduler->submit(std::move(breq)));
  }

  if (stream) {
    (void)drain_stream_queue_until_done(csock, stream_q, handles, client_disconnected, stop_requested_);
  }

  std::vector<spec::BatchJobResult> results;
  results.reserve(static_cast<size_t>(n_choices));
  for (int ci = 0; ci < n_choices; ++ci) {
    results.push_back(handles[static_cast<size_t>(ci)]->wait());
  }
  if (stream && !client_disconnected.load(std::memory_order_acquire)) {
    (void)flush_stream_queue_now(csock, stream_q, client_disconnected);
  }

  for (int ci = 0; ci < n_choices; ++ci) {
    if (!results[static_cast<size_t>(ci)].error.empty()) {
      const auto& jr = results[static_cast<size_t>(ci)];
      const bool is_503 = (jr.http_status == 503 || is_capacity_503_error(jr.error));
      const std::string err_msg = is_503 ? jr.error : ("Inference failed: " + jr.error);
      if (!sse_headers_sent) {
        return send_json_error_impl(sock_handle,
                                    is_503 ? 503 : 500,
                                    is_503 ? "Service Unavailable" : "Internal Server Error",
                                    err_msg,
                                    keep_alive,
                                    "server_error",
                                    is_503 ? "server_overloaded" : "",
                                    is_503 ? "Retry-After: 2\r\n" : "");
      }
      if (!client_disconnected.load(std::memory_order_acquire)) {
        (void)flush_stream_queue_now(csock, stream_q, client_disconnected);
        if (!client_disconnected.load(std::memory_order_acquire)) {
          vx::JsonWriter ejw;
          ejw.begin_object();
          ejw.key("error").begin_object();
          ejw.key("message").value(err_msg);
          ejw.key("type").value("server_error");
          if (is_503) ejw.key("code").value("server_overloaded");
          ejw.end_object();
          ejw.end_object();
          const bool sent = send_sse_chunk(csock, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n", sse_chunked) &&
                            finish_sse_chunked(csock, sse_chunked);
          return sent && sse_chunked;
        }
      }
      return false;
    }
  }
  if (client_disconnected.load()) return false;

  int total_completion_tokens = 0;
  int total_reasoning_tokens = 0;
  std::vector<std::string_view> finish_reasons(static_cast<size_t>(n_choices), "stop");
  std::vector<std::vector<int32_t>> final_stream_tids(static_cast<size_t>(n_choices));
  std::vector<std::vector<TrackedLogprob>> final_stream_lps(static_cast<size_t>(n_choices));
  for (int ci = 0; ci < n_choices; ++ci) {
    auto& cs = *choices[static_cast<size_t>(ci)];
    const auto& res = results[static_cast<size_t>(ci)].spec;

    auto flush_parsed_tail = [&](MuseParsedChunk& tail, bool flush_stop) {
      if (!tail.reasoning_delta.empty()) {
        cs.acc_reasoning += tail.reasoning_delta;
        const auto dtids = tail.content_delta.empty() ? cs.tok_tracker.drain_confirmed(false) : std::vector<int32_t>{};
        const auto dlps = tail.content_delta.empty() ? cs.lp_tracker.drain_direct() : std::vector<TrackedLogprob>{};
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "reasoning_content", tail.reasoning_delta, dlps, dtids);
      }
      if (!tail.content_delta.empty()) {
        cs.tok_tracker.note_flushed_utf8_fed(tail.content_delta.size());
        cs.lp_tracker.note_flushed_utf8_fed(tail.content_delta.size());
        std::string emit_tail;
        const bool matched = cs.stop_filter.push(tail.content_delta, emit_tail);
        if (!emit_tail.empty()) {
          cs.acc_content += emit_tail;
          cs.tok_tracker.advance_emitted(emit_tail.size());
          cs.lp_tracker.advance_emitted(emit_tail.size());
          const auto dtids = cs.tok_tracker.drain_confirmed(false);
          const auto dlps = cs.lp_tracker.drain_confirmed_content();
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", emit_tail, dlps, dtids);
        }
        if (matched) {
          cs.tok_tracker.mark_stopped();
          cs.lp_tracker.mark_stopped();
        }
      }
      if (flush_stop) {
        const std::string held_tail = cs.stop_filter.flush();
        if (!held_tail.empty()) {
          cs.acc_content += held_tail;
          cs.tok_tracker.advance_emitted(held_tail.size());
          cs.lp_tracker.advance_emitted(held_tail.size());
          const auto dtids = cs.tok_tracker.drain_confirmed(false);
          const auto dlps = cs.lp_tracker.drain_confirmed_content();
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", held_tail, dlps, dtids);
        }
      }
      if (!tail.tool_calls.empty() && !client_disconnected.load()) {
        (void)emit_choice_tool_calls(cs, tail.tool_calls);
      }
    };

    const bool truncated = !res.hit_stop_token && !cs.stop_filter.hit_stop() &&
                           !cs.stopped_on_single_tool && cs.acc_tool_calls.empty() &&
                           !results[static_cast<size_t>(ci)].cancelled;
    if (cs.muse_parser) {
      MuseParsedChunk tail;
      cs.muse_parser->finish(tail, truncated);
      flush_parsed_tail(tail, true);
    } else if (cs.gemma4_parser) {
      MuseParsedChunk tail;
      cs.gemma4_parser->finish(tail, truncated);
      flush_parsed_tail(tail, true);
    } else if (cs.tag_parser) {
      const std::string ctail = cs.content_dec.flush(truncated);
      if (!ctail.empty()) {
        MuseParsedChunk ch1;
        cs.tag_parser->push_text(ctail, ch1);
        flush_parsed_tail(ch1, false);
      }
      MuseParsedChunk tail;
      cs.tag_parser->finish(tail);
      flush_parsed_tail(tail, true);
    } else {
      const std::string ctail = cs.content_dec.flush(truncated);
      if (!ctail.empty()) {
        cs.tok_tracker.note_flushed_utf8_fed(ctail.size());
        cs.lp_tracker.note_flushed_utf8_fed(ctail.size());
        std::string emit_tail;
        const bool matched = cs.stop_filter.push(ctail, emit_tail);
        if (!emit_tail.empty()) {
          cs.acc_content += emit_tail;
          cs.tok_tracker.advance_emitted(emit_tail.size());
          cs.lp_tracker.advance_emitted(emit_tail.size());
          const auto dlps = cs.lp_tracker.drain_confirmed_content();
          if (!stream || !buffer_non_muse_forced_tool) {
            const auto dtids = cs.tok_tracker.drain_confirmed(false);
            if (stream && !client_disconnected.load()) {
              (void)send_sse_delta(ci, "content", emit_tail, dlps, dtids);
            }
          }
        }
        if (matched) {
          cs.tok_tracker.mark_stopped();
          cs.lp_tracker.mark_stopped();
        }
      }
      const std::string held_tail = cs.stop_filter.flush();
      if (!held_tail.empty()) {
        cs.acc_content += held_tail;
        cs.tok_tracker.advance_emitted(held_tail.size());
        cs.lp_tracker.advance_emitted(held_tail.size());
        const auto dlps = cs.lp_tracker.drain_confirmed_content();
        if (!stream || !buffer_non_muse_forced_tool) {
          const auto dtids = cs.tok_tracker.drain_confirmed(false);
          if (stream && !client_disconnected.load()) {
            (void)send_sse_delta(ci, "content", held_tail, dlps, dtids);
          }
        }
      }
    }

    if (!is_muse && tools_active && cs.acc_tool_calls.empty()) {
      auto generic_tcs = parse_generic_tool_calls(cs.acc_content, fmt_opts.tools, fmt_opts.tool_choice, fmt_opts.forced_tool_name);
      if (!generic_tcs.empty()) {
        if (buffer_non_muse_forced_tool || fmt_opts.tool_choice != ToolChoiceMode::Auto) {
          cs.acc_content.clear();
        }
        (void)emit_choice_tool_calls(cs, generic_tcs);
      }
    }

    final_stream_tids[static_cast<size_t>(ci)] = cs.tok_tracker.drain_confirmed(/*include_unrouted_tail=*/true);
    final_stream_lps[static_cast<size_t>(ci)] = cs.lp_tracker.drain_unrouted_tail();

    const int comp_toks = std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
    total_completion_tokens += comp_toks;
    total_reasoning_tokens += cs.reasoning_tokens;
    const bool natural_stop = (res.hit_stop_token || cs.stop_filter.hit_stop() || cs.stopped_on_single_tool);
    finish_reasons[static_cast<size_t>(ci)] =
        (!cs.acc_tool_calls.empty() && natural_stop) ? "tool_calls" : (natural_stop ? "stop" : "length");
  }

  if (stream && !flush_stream_queue_now(csock, stream_q, client_disconnected)) return false;

  const auto& res0 = results[0].spec;
  if (forced_tool && n_choices == 1 && (res0.hit_stop_token || choices[0]->stop_filter.hit_stop()) &&
      choices[0]->acc_tool_calls.empty()) {
    const std::string err_msg =
        (fmt_opts.tool_choice == ToolChoiceMode::Named)
            ? ("Model finished without invoking required tool '" + fmt_opts.forced_tool_name + "'")
            : "Model finished without invoking any required tool";
    if (!stream || !sse_headers_sent) {
      return send_json_error_impl(sock_handle, 502, "Bad Gateway", err_msg, keep_alive);
    }
    if (!client_disconnected.load()) {
      vx::JsonWriter ejw;
      ejw.begin_object();
      ejw.key("error").begin_object();
      ejw.key("message").value(err_msg);
      ejw.key("type").value("server_error");
      ejw.key("code").value("required_tool_not_called");
      ejw.end_object();
      ejw.end_object();
      (void)send_sse_chunk(csock, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n", sse_chunked);
      (void)finish_sse_chunked(csock, sse_chunked);
    }
    return !client_disconnected.load();
  }

  const std::string spec_diag = format_req_spec_diagnostic(
      req_spec_window,
      max_tokens,
      rt.dflash() != nullptr,
      rt.dflash() ? rt.dflash()->max_slots() : 0,
      rt.companion() != nullptr,
      rt.target().max_slots(),
      rt.target().uses_paged_kv(),
      want_logprobs,
      grammar != nullptr,
      constrained_tool_grammar,
      tools_active);

  std::printf("[REQ #%llu] n=%d prompt=%d (reused=%d, prefill=%d in %.1f ms) | gen=%d tok in %.1f ms (%.2f tok/s, E[tau]=%.2f) | stream=%s%s%s%s\n",
              static_cast<unsigned long long>(req_num),
              n_choices,
              prompt_len,
              res0.reused_prefix_tokens,
              res0.prefilled_tokens,
              res0.prefill_ms,
              total_completion_tokens,
              res0.gen_ms,
              res0.tok_per_sec(),
              res0.mean_tau(),
              stream ? "yes" : "no",
              grammar ? " | grammar" : "",
              !choices[0]->acc_tool_calls.empty() ? " | tool_calls" : "",
              spec_diag.c_str());

  if (stream) {
    if (client_disconnected.load()) return false;
    {
      std::lock_guard<std::mutex> slk(sse_mu);
      if (!ensure_sse_headers_locked()) return false;
      if (!flush_stream_queue_now(csock, stream_q, client_disconnected)) return false;
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(cmpl_id);
      jw.key("object").value("chat.completion.chunk");
      jw.key("created").value(created_ts);
      jw.key("model").value(rt.model_id());
      jw.key("choices").begin_array();
      for (int ci = 0; ci < n_choices; ++ci) {
        jw.begin_object();
        jw.key("index").value(ci);
        jw.key("delta").begin_object().end_object();
        if (want_logprobs && !final_stream_lps[static_cast<size_t>(ci)].empty()) {
          jw.key("logprobs").begin_object();
          jw.key("content").begin_array();
          for (const auto& lpi : final_stream_lps[static_cast<size_t>(ci)]) {
            write_chat_token_logprob_item(jw, tok, lpi.info);
          }
          jw.end_array();
          jw.end_object();
        }
        if (return_token_ids && !final_stream_tids[static_cast<size_t>(ci)].empty()) {
          jw.key("delta_token_ids").begin_array();
          for (int32_t tid : final_stream_tids[static_cast<size_t>(ci)]) jw.value(tid);
          jw.end_array();
        }
        jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(ci)]);
        jw.end_object();
      }
      jw.end_array();
      jw.end_object();

      std::string tail_frames = "data: " + jw.str() + "\n\n";
      if (include_usage_chunk) {
        vx::JsonWriter ujw;
        ujw.begin_object();
        ujw.key("id").value(cmpl_id);
        ujw.key("object").value("chat.completion.chunk");
        ujw.key("created").value(created_ts);
        ujw.key("model").value(rt.model_id());
        ujw.key("choices").begin_array().end_array();
        write_usage_and_telemetry(ujw, prompt_len, total_completion_tokens, res0, total_reasoning_tokens);
        ujw.end_object();
        tail_frames += "data: " + ujw.str() + "\n\n";
      }
      tail_frames += "data: [DONE]\n\n";
      if (!send_sse_chunk(csock, tail_frames, sse_chunked) || !finish_sse_chunked(csock, sse_chunked)) {
        return false;
      }
    }
    return sse_chunked;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("chat.completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(rt.model_id());
  jw.key("choices").begin_array();
  for (int ci = 0; ci < n_choices; ++ci) {
    const auto& cs = *choices[static_cast<size_t>(ci)];
    jw.begin_object();
    jw.key("index").value(ci);
    jw.key("message").begin_object();
    jw.key("role").value("assistant");
    if (!cs.acc_tool_calls.empty() && cs.acc_content.empty()) {
      jw.key("content").null();
    } else {
      jw.key("content").value(cs.acc_content);
    }
    if (!cs.acc_reasoning.empty()) {
      jw.key("reasoning_content").value(cs.acc_reasoning);
    }
    if (!cs.acc_tool_calls.empty()) {
      jw.key("tool_calls").begin_array();
      for (const auto& tc : cs.acc_tool_calls) {
        jw.begin_object();
        jw.key("id").value(tc.id);
        jw.key("type").value("function");
        jw.key("function").begin_object();
        jw.key("name").value(tc.name);
        jw.key("arguments").value(tc.arguments);
        jw.end_object();
        jw.end_object();
      }
      jw.end_array();
    }
    jw.end_object();
    if (want_logprobs) {
      jw.key("logprobs").begin_object();
      jw.key("content").begin_array();
      for (const auto& lpi : cs.lp_tracker.acc) {
        write_chat_token_logprob_item(jw, tok, lpi.info);
      }
      jw.end_array();
      jw.end_object();
    } else {
      jw.key("logprobs").null();
    }
    jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(ci)]);
    if (return_token_ids) {
      jw.key("token_ids").begin_array();
      for (int32_t tid : cs.tok_tracker.acc_ids) jw.value(tid);
      jw.end_array();
    }
    jw.end_object();
  }
  jw.end_array();
  write_usage_and_telemetry(jw, prompt_len, total_completion_tokens, res0, total_reasoning_tokens);
  jw.end_object();

  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

bool OpenAIServer::handle_text_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);

  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(), keep_alive);
  }
  if (!body.is_object()) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "Request JSON root must be an object", keep_alive);
  }
  const std::string req_model = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  std::string load_err;
  int load_status = 200;
  if (!acquire_model_runtime(req_model, rlk, load_err, load_status)) {
    const char* st_txt = (load_status == 404) ? "Not Found" : (load_status == 500 ? "Internal Server Error" : "Service Unavailable");
    return send_json_error_impl(sock_handle, load_status, st_txt, load_err, keep_alive);
  }
  auto& rt = *active_rt_;
  const auto& tok = rt.tok();

  const JsonValue* pv = body.find("prompt");
  if (!pv) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'prompt' is required", keep_alive);
  }

  std::vector<std::vector<int32_t>> prompt_list;
  auto parse_tok_arr = [&](const JsonValue& arr, std::vector<int32_t>& out_ids) -> bool {
    out_ids.clear();
    out_ids.reserve(arr.arr.size());
    for (const auto& x : arr.arr) {
      if (!x.is_number()) return false;
      const int64_t tid = x.as_int64(-1);
      if (tid < 0 || tid >= tok.vocab_size()) return false;
      out_ids.push_back(static_cast<int32_t>(tid));
    }
    return !out_ids.empty();
  };

  if (pv->is_string()) {
    auto ids = tok.encode(pv->str);
    if (ids.empty()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded prompt is empty", keep_alive);
    prompt_list.push_back(std::move(ids));
  } else if (pv->is_array() && !pv->arr.empty()) {
    if (pv->arr[0].is_string()) {
      for (const auto& elem : pv->arr) {
        if (!elem.is_string()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Mixed types in 'prompt' array", keep_alive);
        auto ids = tok.encode(elem.str);
        if (ids.empty()) return send_json_error_impl(sock_handle, 400, "Bad Request", "Encoded prompt entry is empty", keep_alive);
        prompt_list.push_back(std::move(ids));
      }
    } else if (pv->arr[0].is_number()) {
      std::vector<int32_t> ids;
      if (!parse_tok_arr(*pv, ids)) return send_json_error_impl(sock_handle, 400, "Bad Request", "Invalid token ID array in 'prompt'", keep_alive);
      prompt_list.push_back(std::move(ids));
    } else if (pv->arr[0].is_array()) {
      for (const auto& sub : pv->arr) {
        std::vector<int32_t> ids;
        if (!sub.is_array() || !parse_tok_arr(sub, ids)) {
          return send_json_error_impl(sock_handle, 400, "Bad Request", "Invalid nested token ID array in 'prompt'", keep_alive);
        }
        prompt_list.push_back(std::move(ids));
      }
    } else {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "Unsupported 'prompt' array element type", keep_alive);
    }
  } else {
    return send_json_error_impl(sock_handle, 400, "Bad Request", "'prompt' must be a string, string array, or token-ID array", keep_alive);
  }

  int n_per_prompt = 1;
  if (const JsonValue* nv = body.find("n"); nv && !nv->is_null()) {
    if (!nv->is_number()) return send_json_error_impl(sock_handle, 400, "Bad Request", "'n' must be an integer in [1, 16]", keep_alive);
    const int64_t ni = nv->as_int64(-1);
    if (ni < 1 || ni > 16) return send_json_error_impl(sock_handle, 400, "Bad Request", "'n' must be in [1, 16]", keep_alive);
    n_per_prompt = static_cast<int>(ni);
  }
  const int total_choices = static_cast<int>(prompt_list.size()) * n_per_prompt;
  if (total_choices > engine::kMaxBatchSlots) {
    return send_json_error_impl(sock_handle, 400, "Bad Request",
                                "Total batched completions (prompts * n) exceeds " +
                                    std::to_string(engine::kMaxBatchSlots),
                                keep_alive);
  }

  bool want_logprobs = false;
  int top_logprobs = 0;
  if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
    if (lpv->is_bool()) {
      want_logprobs = lpv->b;
      top_logprobs = lpv->b ? 1 : 0;
    } else if (lpv->is_number()) {
      const int64_t k = lpv->as_int64(-1);
      if (k < 0 || k > 20) return send_json_error_impl(sock_handle, 400, "Bad Request", "'logprobs' must be in [0, 20]", keep_alive);
      want_logprobs = true;
      top_logprobs = static_cast<int>(k);
    } else {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "'logprobs' must be an integer or boolean", keep_alive);
    }
  }

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  bool include_usage_chunk = false;
  if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
  }
  bool return_token_ids = false;
  if (const JsonValue* rti = body.find("vx_return_token_ids"); rti && !rti->is_null()) {
    if (!rti->is_bool()) {
      return send_json_error_impl(sock_handle, 400, "Bad Request", "'vx_return_token_ids' must be a boolean", keep_alive);
    }
    return_token_ids = rti->b;
  }
  spec::SpecConfig base_scfg;
  int max_tokens = 256;
  std::string samp_err;
  if (!parse_sampling_params(body, base_scfg, max_tokens, samp_err, /*default_max_tokens=*/256)) {
    return send_json_error_impl(sock_handle, 400, "Bad Request", samp_err, keep_alive);
  }

  std::vector<std::string> stop_seqs;
  if (const JsonValue* st = body.find("stop")) {
    if (st->is_string() && !st->str.empty()) stop_seqs.push_back(st->str);
    else if (st->is_array()) {
      for (const auto& elem : st->arr) {
        if (elem.is_string() && !elem.str.empty()) stop_seqs.push_back(elem.str);
      }
    }
  }

  int total_prompt_tokens = 0;
  for (const auto& pids : prompt_list) {
    const int plen = static_cast<int>(pids.size());
    if (rt.max_context() - plen - 16 < 1) {
      return send_json_error_impl(sock_handle, 400, "Bad Request",
                                  "Prompt length (" + std::to_string(plen) + " tokens) exceeds server --ctx " +
                                      std::to_string(rt.max_context()),
                                  keep_alive, "invalid_request_error", "context_length_exceeded");
    }
    total_prompt_tokens += plen;
  }

  const uint64_t req_num = req_seq_.fetch_add(1) + 1;
  const std::string cmpl_id = "cmpl-cx-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  const bool sse_chunked = stream && keep_alive;
  BoundedStreamQueue stream_q;
  std::mutex sse_mu;
  bool sse_headers_sent = false;
  std::atomic<bool> client_disconnected{false};

  auto send_text_sse = [&](int choice_idx, std::string_view text, std::string_view finish_r,
                           std::span<const TrackedLogprob> delta_lps = {},
                           std::span<const int32_t> delta_tok_ids = {}) -> bool {
    std::lock_guard<std::mutex> slk(sse_mu);
    if (client_disconnected.load(std::memory_order_acquire) || stream_q.is_cancelled()) return false;
    if (!sse_headers_sent) {
      sse_headers_sent = true;
      std::string hdr =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream; charset=utf-8\r\n"
          "Cache-Control: no-cache\r\n";
      if (sse_chunked) {
        hdr += "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\nKeep-Alive: timeout=15, max=100\r\n";
      } else {
        hdr += "Connection: close\r\n";
      }
      hdr += "X-Accel-Buffering: no\r\n" + cors_headers_block() + "\r\n";
      if (!stream_q.push(std::move(hdr))) {
        client_disconnected.store(true, std::memory_order_release);
        return false;
      }
    }
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("text_completion");
    jw.key("created").value(created_ts);
    jw.key("model").value(rt.model_id());
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(choice_idx);
    jw.key("text").value(text);
    if (want_logprobs && !delta_lps.empty()) {
      jw.key("logprobs").begin_object();
      jw.key("tokens").begin_array();
      for (const auto& lpi : delta_lps) jw.value(tok.token_to_bytes(lpi.info.token_id));
      jw.end_array();
      jw.key("token_logprobs").begin_array();
      for (const auto& lpi : delta_lps) jw.value(static_cast<double>(lpi.info.logprob));
      jw.end_array();
      jw.key("top_logprobs").begin_array();
      for (const auto& lpi : delta_lps) {
        jw.begin_object();
        for (const auto& t : lpi.info.top_logprobs) {
          jw.key(tok.token_to_bytes(t.id)).value(static_cast<double>(t.logprob));
        }
        jw.end_object();
      }
      jw.end_array();
      jw.key("text_offset").begin_array();
      for (const auto& lpi : delta_lps) jw.value(lpi.text_offset);
      jw.end_array();
      jw.end_object();
    } else {
      jw.key("logprobs").null();
    }
    if (!delta_tok_ids.empty()) {
      jw.key("delta_token_ids").begin_array();
      for (int32_t tid : delta_tok_ids) jw.value(tid);
      jw.end_array();
    }
    if (finish_r.empty()) jw.key("finish_reason").null();
    else jw.key("finish_reason").value(finish_r);
    jw.end_object();
    jw.end_array();
    jw.end_object();
    if (!stream_q.push(format_sse_wire_chunk("data: " + jw.str() + "\n\n", sse_chunked))) {
      client_disconnected.store(true, std::memory_order_release);
      return false;
    }
    return true;
  };

  struct TextChoiceCtx {
    int index = 0;
    std::string acc_text;
    tok::StreamDecoder dec;
    StopSequenceFilter stop_filter;
    TokenIdTracker tok_tracker;
    LogprobTracker lp_tracker;
    TextChoiceCtx(const tok::Tokenizer& tk, const std::vector<std::string>& stops, bool track_tids, bool track_lps)
        : dec(tk), stop_filter(stops), tok_tracker(track_tids, !stops.empty()),
          lp_tracker(track_lps, !stops.empty()) {}
  };

  std::vector<std::unique_ptr<TextChoiceCtx>> ctxs;
  std::vector<std::shared_ptr<spec::BatchJobHandle>> handles;
  ctxs.reserve(static_cast<size_t>(total_choices));
  handles.reserve(static_cast<size_t>(total_choices));

  int g_idx = 0;
  for (size_t pi = 0; pi < prompt_list.size(); ++pi) {
    const auto& pids = prompt_list[pi];
    const int avail = rt.max_context() - static_cast<int>(pids.size()) - 16;
    const int req_max = std::min(max_tokens, avail);
    for (int ni = 0; ni < n_per_prompt; ++ni, ++g_idx) {
      auto ctx = std::make_unique<TextChoiceCtx>(tok, stop_seqs, return_token_ids, want_logprobs);
      ctx->index = g_idx;
      TextChoiceCtx* ctxp = ctx.get();
      ctxs.push_back(std::move(ctx));

      spec::BatchRequest breq{};
      breq.prompt_tokens = pids;
      breq.max_new_tokens = req_max;
      breq.eos_id = base_scfg.ignore_eos ? -1 : tok.eos_id();
      breq.cfg = base_scfg;
      breq.cfg.min_tokens = std::min(base_scfg.min_tokens, req_max);
      breq.cfg.seed = base_scfg.seed + static_cast<uint64_t>(g_idx);
      breq.cfg.window_size = (rt.owned->default_spec_window > 0) ? rt.owned->default_spec_window : cfg_.default_spec_window;
      breq.cfg.relax_r = (breq.cfg.temperature <= 0.0f) ? cfg_.default_relax_r : 0.0f;
      breq.cfg.relax_r_prose = (breq.cfg.temperature <= 0.0f) ? cfg_.default_relax_r_prose : 0.0f;
      breq.cfg.adaptive_relax = true;
      breq.cfg.extra_eos_ids = base_scfg.ignore_eos ? std::vector<int32_t>{} : rt.extra_eos_ids;
      breq.cfg.tokenizer = &tok;
      breq.want_logprobs = want_logprobs;
      breq.top_logprobs = top_logprobs;
      breq.allow_prefix_cache = true;
      breq.is_cancelled = [this, csock, stream, &stream_q, &client_disconnected]() -> bool {
        if (client_disconnected.load(std::memory_order_acquire) || stop_requested_.load(std::memory_order_acquire)) {
          return true;
        }
        if (stream) {
          if (stream_q.is_cancelled()) {
            client_disconnected.store(true, std::memory_order_release);
            return true;
          }
          return false;
        }
        if (is_socket_disconnected(csock)) {
          client_disconnected.store(true, std::memory_order_release);
          return true;
        }
        return false;
      };
      breq.on_token = [ctxp, stream, return_token_ids, want_logprobs, &send_text_sse](int32_t tok_id, const spec::TokenLogprobInfo* lp) -> bool {
        const std::string piece = ctxp->dec.push(tok_id, /*skip_special=*/true);
        if (piece.empty()) {
          ctxp->tok_tracker.note_pending_piece_token(tok_id);
          ctxp->lp_tracker.note_pending_piece(lp);
          if (stream && !ctxp->tok_tracker.has_stops && (return_token_ids || want_logprobs)) {
            const auto dtids = ctxp->tok_tracker.drain_confirmed(/*include_unrouted_tail=*/true);
            const auto dlps = ctxp->lp_tracker.drain_unrouted_tail();
            if ((!dtids.empty() || !dlps.empty()) && !send_text_sse(ctxp->index, "", "", dlps, dtids)) return false;
          }
          return true;
        }
        ctxp->tok_tracker.note_fed_text_token(tok_id, piece.size());
        ctxp->lp_tracker.note_fed_text(lp, piece.size());
        std::string emit_chunk;
        const bool matched_stop = ctxp->stop_filter.push(piece, emit_chunk);
        if (!emit_chunk.empty()) {
          ctxp->acc_text += emit_chunk;
          ctxp->tok_tracker.advance_emitted(emit_chunk.size());
          ctxp->lp_tracker.advance_emitted(emit_chunk.size());
          const auto dtids = ctxp->tok_tracker.drain_confirmed(false);
          const auto dlps = ctxp->lp_tracker.drain_confirmed_content();
          if (stream && !send_text_sse(ctxp->index, emit_chunk, "", dlps, dtids)) return false;
        }
        if (matched_stop) {
          ctxp->tok_tracker.mark_stopped();
          ctxp->lp_tracker.mark_stopped();
          return false;
        }
        return true;
      };
      handles.push_back(rt.scheduler->submit(std::move(breq)));
    }
  }

  if (stream) {
    (void)drain_stream_queue_until_done(csock, stream_q, handles, client_disconnected, stop_requested_);
  }

  std::vector<spec::BatchJobResult> results;
  results.reserve(static_cast<size_t>(total_choices));
  for (int i = 0; i < total_choices; ++i) {
    results.push_back(handles[static_cast<size_t>(i)]->wait());
  }
  if (stream && !client_disconnected.load(std::memory_order_acquire)) {
    (void)flush_stream_queue_now(csock, stream_q, client_disconnected);
  }
  for (int i = 0; i < total_choices; ++i) {
    if (!results[static_cast<size_t>(i)].error.empty()) {
      const auto& jr = results[static_cast<size_t>(i)];
      const bool is_503 = (jr.http_status == 503 || is_capacity_503_error(jr.error));
      const std::string err_msg = is_503 ? jr.error : ("Inference failed: " + jr.error);
      if (!sse_headers_sent) {
        return send_json_error_impl(sock_handle,
                                    is_503 ? 503 : 500,
                                    is_503 ? "Service Unavailable" : "Internal Server Error",
                                    err_msg,
                                    keep_alive,
                                    "server_error",
                                    is_503 ? "server_overloaded" : "",
                                    is_503 ? "Retry-After: 2\r\n" : "");
      }
      if (!client_disconnected.load(std::memory_order_acquire)) {
        (void)flush_stream_queue_now(csock, stream_q, client_disconnected);
        if (!client_disconnected.load(std::memory_order_acquire)) {
          vx::JsonWriter ejw;
          ejw.begin_object();
          ejw.key("error").begin_object();
          ejw.key("message").value(err_msg);
          ejw.key("type").value("server_error");
          if (is_503) ejw.key("code").value("server_overloaded");
          ejw.end_object();
          ejw.end_object();
          const bool sent = send_sse_chunk(csock, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n", sse_chunked) &&
                            finish_sse_chunked(csock, sse_chunked);
          return sent && sse_chunked;
        }
      }
      return false;
    }
  }
  if (client_disconnected.load()) return false;

  int total_completion_tokens = 0;
  std::vector<std::string_view> finish_reasons(static_cast<size_t>(total_choices), "stop");
  std::vector<std::vector<int32_t>> final_stream_tids(static_cast<size_t>(total_choices));
  std::vector<std::vector<TrackedLogprob>> final_stream_lps(static_cast<size_t>(total_choices));
  for (int i = 0; i < total_choices; ++i) {
    auto& ctx = *ctxs[static_cast<size_t>(i)];
    const auto& res = results[static_cast<size_t>(i)].spec;
    const bool truncated = !res.hit_stop_token && !ctx.stop_filter.hit_stop() && !results[static_cast<size_t>(i)].cancelled;
    const std::string ctail = ctx.dec.flush(truncated);
    if (!ctail.empty()) {
      ctx.tok_tracker.note_flushed_utf8_fed(ctail.size());
      ctx.lp_tracker.note_flushed_utf8_fed(ctail.size());
      std::string emit_tail;
      const bool matched = ctx.stop_filter.push(ctail, emit_tail);
      if (!emit_tail.empty()) {
        ctx.acc_text += emit_tail;
        ctx.tok_tracker.advance_emitted(emit_tail.size());
        ctx.lp_tracker.advance_emitted(emit_tail.size());
        const auto dtids = ctx.tok_tracker.drain_confirmed(false);
        const auto dlps = ctx.lp_tracker.drain_confirmed_content();
        if (stream && !client_disconnected.load()) (void)send_text_sse(i, emit_tail, "", dlps, dtids);
      }
      if (matched) {
        ctx.tok_tracker.mark_stopped();
        ctx.lp_tracker.mark_stopped();
      }
    }
    const std::string held_tail = ctx.stop_filter.flush();
    if (!held_tail.empty()) {
      ctx.acc_text += held_tail;
      ctx.tok_tracker.advance_emitted(held_tail.size());
      ctx.lp_tracker.advance_emitted(held_tail.size());
      const auto dtids = ctx.tok_tracker.drain_confirmed(false);
      const auto dlps = ctx.lp_tracker.drain_confirmed_content();
      if (stream && !client_disconnected.load()) (void)send_text_sse(i, held_tail, "", dlps, dtids);
    }
    final_stream_tids[static_cast<size_t>(i)] = ctx.tok_tracker.drain_confirmed(/*include_unrouted_tail=*/true);
    final_stream_lps[static_cast<size_t>(i)] = ctx.lp_tracker.drain_unrouted_tail();
    total_completion_tokens += std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
    finish_reasons[static_cast<size_t>(i)] = (res.hit_stop_token || ctx.stop_filter.hit_stop()) ? "stop" : "length";
  }

  if (stream) {
    if (client_disconnected.load()) return false;
    for (int i = 0; i < total_choices; ++i) {
      if (!send_text_sse(i, "", finish_reasons[static_cast<size_t>(i)],
                         final_stream_lps[static_cast<size_t>(i)],
                         final_stream_tids[static_cast<size_t>(i)])) {
        return false;
      }
    }
    if (!flush_stream_queue_now(csock, stream_q, client_disconnected)) return false;
    if (include_usage_chunk) {
      vx::JsonWriter ujw;
      ujw.begin_object();
      ujw.key("id").value(cmpl_id);
      ujw.key("object").value("text_completion");
      ujw.key("created").value(created_ts);
      ujw.key("model").value(rt.model_id());
      ujw.key("choices").begin_array().end_array();
      write_usage_and_telemetry(ujw, total_prompt_tokens, total_completion_tokens, results[0].spec);
      ujw.end_object();
      if (!send_sse_chunk(csock, "data: " + ujw.str() + "\n\n", sse_chunked)) return false;
    }
    if (!send_sse_chunk(csock, "data: [DONE]\n\n", sse_chunked) || !finish_sse_chunked(csock, sse_chunked)) {
      return false;
    }
    return sse_chunked;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("text_completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(rt.model_id());
  jw.key("choices").begin_array();
  for (int i = 0; i < total_choices; ++i) {
    const auto& ctx = *ctxs[static_cast<size_t>(i)];
    jw.begin_object();
    jw.key("index").value(i);
    jw.key("text").value(ctx.acc_text);
    if (want_logprobs) {
      jw.key("logprobs").begin_object();
      jw.key("tokens").begin_array();
      for (const auto& lpi : ctx.lp_tracker.acc) jw.value(tok.token_to_bytes(lpi.info.token_id));
      jw.end_array();
      jw.key("token_logprobs").begin_array();
      for (const auto& lpi : ctx.lp_tracker.acc) jw.value(static_cast<double>(lpi.info.logprob));
      jw.end_array();
      jw.key("top_logprobs").begin_array();
      for (const auto& lpi : ctx.lp_tracker.acc) {
        jw.begin_object();
        for (const auto& t : lpi.info.top_logprobs) {
          jw.key(tok.token_to_bytes(t.id)).value(static_cast<double>(t.logprob));
        }
        jw.end_object();
      }
      jw.end_array();
      jw.key("text_offset").begin_array();
      for (const auto& lpi : ctx.lp_tracker.acc) jw.value(lpi.text_offset);
      jw.end_array();
      jw.end_object();
    } else {
      jw.key("logprobs").null();
    }
    jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(i)]);
    if (return_token_ids) {
      jw.key("token_ids").begin_array();
      for (int32_t tid : ctx.tok_tracker.acc_ids) jw.value(tid);
      jw.end_array();
    }
    jw.end_object();
  }
  jw.end_array();
  write_usage_and_telemetry(jw, total_prompt_tokens, total_completion_tokens, results[0].spec);
  jw.end_object();
  return send_http_response_impl(sock_handle, 200, "OK", "application/json; charset=utf-8", jw.str(), false, keep_alive);
}

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
