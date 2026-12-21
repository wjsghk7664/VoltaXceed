/*
    Copyright 2024 Google LLC

    Use of this source code is governed by an MIT-style
    license that can be found in the LICENSE file or at
    https://opensource.org/licenses/MIT.
*/
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

using json = nlohmann::ordered_json;

namespace minja {

class Context;

struct Options {
    bool trim_blocks;  // removes the first newline after a block
    bool lstrip_blocks;  // removes leading whitespace on the line of the block
    bool keep_trailing_newline;  // don't remove last newline
};

struct ArgumentsValue;

inline std::string normalize_newlines(const std::string & s) {
#ifdef _WIN32
  static const std::regex nl_regex("\r\n");
  return std::regex_replace(s, nl_regex, "\n");
#else
  return s;
#endif
}

/* Values that behave roughly like in Python. */
class Value : public std::enable_shared_from_this<Value> {
public:
  using CallableType = std::function<Value(const std::shared_ptr<Context> &, ArgumentsValue &)>;
  using FilterType = std::function<Value(const std::shared_ptr<Context> &, ArgumentsValue &)>;

private:
  using ObjectType = nlohmann::ordered_map<json, Value>;  // Only contains primitive keys
  using ArrayType = std::vector<Value>;

  std::shared_ptr<ArrayType> array_;
  std::shared_ptr<ObjectType> object_;
  std::shared_ptr<CallableType> callable_;
  uint16_t call_chain_depth_ = 0;
  json primitive_;

  Value(const std::shared_ptr<ArrayType> & array) : array_(array) {}
  Value(const std::shared_ptr<ObjectType> & object) : object_(object) {}
  Value(const std::shared_ptr<CallableType> & callable, uint16_t chain_depth = 0)
      : object_(std::make_shared<ObjectType>()), callable_(callable), call_chain_depth_(chain_depth) {}

  /* Python-style string repr */
  static void dump_string(const json & primitive, std::ostringstream & out, char string_quote = '\'') {
    if (!primitive.is_string()) throw std::runtime_error("Value is not a string: " + primitive.dump());
    auto s = primitive.dump();
    if (string_quote == '"' || s.find('\'') != std::string::npos) {
      out << s;
      return;
    }
    // Reuse json dump, just changing string quotes
    out << string_quote;
    for (size_t i = 1, n = s.size() - 1; i < n; ++i) {
      if (s[i] == '\\' && i + 1 < n) {
        if (s[i + 1] == '"') {
          out << '"';
        } else {
          out << s[i] << s[i + 1];
        }
        i++;
      } else if (s[i] == string_quote) {
        out << '\\' << string_quote;
      } else {
        out << s[i];
      }
    }
    out << string_quote;
  }
  void dump(std::ostringstream & out, int indent, int level, bool to_json, size_t & nodes) const {
    static constexpr int kMaxDumpDepth = 32;
    if (level > kMaxDumpDepth) {
      throw std::runtime_error("Maximum value nesting depth exceeded");
    }
    if (++nodes > kMaxTraverseNodes) {
      throw std::runtime_error("Value serialization exceeds maximum allowed size");
    }
    const auto cur_pos = out.tellp();
    if (cur_pos > 0 && static_cast<size_t>(cur_pos) > kMaxStringBytes) {
      throw std::runtime_error("Value serialization exceeds maximum allowed size");
    }
    if (indent > 64) indent = 64;
    auto print_indent = [&](int lvl) {
      if (indent > 0) {
          out << "\n";
          for (int i = 0, n = lvl * indent; i < n; ++i) out << ' ';
      }
    };
    auto print_sub_sep = [&]() {
      out << ',';
      if (indent < 0) out << ' ';
      else print_indent(level + 1);
    };

    auto string_quote = to_json ? '"' : '\'';

    if (is_null()) out << "null";
    else if (array_) {
      out << "[";
      print_indent(level + 1);
      for (size_t i = 0; i < array_->size(); ++i) {
        if (i) print_sub_sep();
        (*array_)[i].dump(out, indent, level + 1, to_json, nodes);
      }
      print_indent(level);
      out << "]";
    } else if (object_) {
      out << "{";
      print_indent(level + 1);
      for (auto begin = object_->begin(), it = begin; it != object_->end(); ++it) {
        if (it != begin) print_sub_sep();
        if (it->first.is_string()) {
          dump_string(it->first, out, string_quote);
        } else {
          out << string_quote << it->first.dump() << string_quote;
        }
        out << ": ";
        it->second.dump(out, indent, level + 1, to_json, nodes);
      }
      print_indent(level);
      out << "}";
    } else if (callable_) {
      throw std::runtime_error("Cannot dump callable to JSON");
    } else if (is_boolean() && !to_json) {
      out << (this->to_bool() ? "True" : "False");
    } else if (is_string() && !to_json) {
      dump_string(primitive_, out, string_quote);
    } else {
      out << primitive_.dump();
    }
    const auto end_pos = out.tellp();
    if (end_pos > 0 && static_cast<size_t>(end_pos) > kMaxStringBytes) {
      throw std::runtime_error("Value serialization exceeds maximum allowed size");
    }
  }
  void dump(std::ostringstream & out, int indent = -1, int level = 0, bool to_json = false) const {
    size_t nodes = 0;
    dump(out, indent, level, to_json, nodes);
  }

public:
  static constexpr size_t kMaxStringBytes = 16u * 1024u * 1024u;
  static constexpr size_t kMaxArrayItems = 1000000u;
  static constexpr size_t kMaxTraverseNodes = 262144u;
  static constexpr uint16_t kMaxCallChainDepth = 32u;
  static constexpr int kMaxCallDepth = 128;
  Value() {}
  Value(const Value&) = default;
  Value(Value&&) noexcept = default;
  Value& operator=(const Value&) = default;
  Value& operator=(Value&&) noexcept = default;
  ~Value() noexcept {
    if (!array_ && !object_) return;
    if ((array_ && array_.use_count() > 1) || (object_ && object_.use_count() > 1)) return;
    try {
      std::vector<std::shared_ptr<ArrayType>> arr_q;
      std::vector<std::shared_ptr<ObjectType>> obj_q;
      if (array_ && array_.use_count() == 1) arr_q.push_back(std::move(array_));
      if (object_ && object_.use_count() == 1) obj_q.push_back(std::move(object_));
      auto enqueue_child = [&](Value& child) {
        if (child.array_) {
          auto p = std::move(child.array_);
          if (p.use_count() == 1) arr_q.push_back(std::move(p));
        }
        if (child.object_) {
          auto p = std::move(child.object_);
          if (p.use_count() == 1) obj_q.push_back(std::move(p));
        }
      };
      while (!arr_q.empty() || !obj_q.empty()) {
        if (!arr_q.empty()) {
          auto a = std::move(arr_q.back());
          arr_q.pop_back();
          for (auto& el : *a) enqueue_child(el);
        } else {
          auto o = std::move(obj_q.back());
          obj_q.pop_back();
          for (auto& kv : *o) enqueue_child(kv.second);
        }
      }
    } catch (...) {
      // Fallback to default member destruction on allocation failure.
    }
  }
  Value(const bool& v) : primitive_(v) {}
  Value(const int64_t & v) : primitive_(v) {}
  Value(const double& v) : primitive_(v) {}
  Value(const std::nullptr_t &) {}
  Value(const std::string & v) : primitive_(v) {}
  Value(const char * v) : primitive_(std::string(v)) {}

  Value(const json & v) {
    if (v.is_object()) {
      auto object = std::make_shared<ObjectType>();
      for (auto it = v.begin(); it != v.end(); ++it) {
        (*object)[it.key()] = it.value();
      }
      object_ = std::move(object);
    } else if (v.is_array()) {
      auto array = std::make_shared<ArrayType>();
      for (const auto& item : v) {
        array->push_back(Value(item));
      }
      array_ = array;
    } else {
      primitive_ = v;
    }
  }

  std::vector<Value> keys() {
    if (!object_) throw std::runtime_error("Value is not an object: " + dump());
    std::vector<Value> res;
    for (const auto& item : *object_) {
      res.push_back(item.first);
    }
    return res;
  }

  size_t size() const {
    if (is_object()) return object_->size();
    if (is_array()) return array_->size();
    if (is_string()) return primitive_.get<std::string>().length();
    throw std::runtime_error("Value is not an array or object: " + dump());
  }

  static Value array(const std::vector<Value> values = {}) {
    auto array = std::make_shared<ArrayType>();
    for (const auto& item : values) {
      array->push_back(item);
    }
    return Value(array);
  }
  static Value object(const std::shared_ptr<ObjectType> object = std::make_shared<ObjectType>()) {
    return Value(object);
  }
  static Value callable(const CallableType & callable, uint16_t chain_depth = 0) {
    return Value(std::make_shared<CallableType>(callable), chain_depth);
  }
  Value callable_only() const {
    Value v;
    v.callable_ = callable_;
    v.call_chain_depth_ = call_chain_depth_;
    return v;
  }
  uint16_t call_chain_depth() const noexcept { return call_chain_depth_; }

  size_t resolve_array_index(const Value& index, bool allow_negative, const char* op_name) const {
    if (!index.is_number_integer()) {
      throw std::runtime_error(std::string(op_name) + " index must be an integer: " + index.dump());
    }
    const size_t sz = array_->size();
    if (index.is_number_unsigned()) {
      const uint64_t uraw = index.get<uint64_t>();
      if (uraw >= sz) {
        throw std::runtime_error(std::string(op_name) + " index out of range: " + index.dump());
      }
      return static_cast<size_t>(uraw);
    }
    const int64_t raw = index.get<int64_t>();
    if (raw < 0) {
      if (!allow_negative) {
        throw std::runtime_error(std::string(op_name) + " index out of range: " + index.dump());
      }
      const uint64_t mag = static_cast<uint64_t>(-(raw + 1)) + 1ULL;
      if (mag > sz) {
        throw std::runtime_error(std::string(op_name) + " index out of range: " + index.dump());
      }
      return sz - static_cast<size_t>(mag);
    }
    const uint64_t uraw = static_cast<uint64_t>(raw);
    if (uraw >= sz) {
      throw std::runtime_error(std::string(op_name) + " index out of range: " + index.dump());
    }
    return static_cast<size_t>(uraw);
  }
  void insert(size_t index, const Value& v) {
    if (!array_)
      throw std::runtime_error("Value is not an array: " + dump());
    if (index > array_->size())
      throw std::runtime_error("Index out of range for insert");
    if (array_->size() >= kMaxArrayItems)
      throw std::runtime_error("Array size exceeds maximum allowed size");
    if ((v.array_ || v.object_) && v.contains_container(array_.get()))
      throw std::runtime_error("Cyclic container reference is not allowed");
    array_->insert(array_->begin() + index, v);
  }
  bool contains_container_impl(const void* target, int depth, size_t& visits,
                               std::unordered_map<const void*, int>& visited) const {
    if (!target) return false;
    const void* self = array_ ? static_cast<const void*>(array_.get())
                              : (object_ ? static_cast<const void*>(object_.get()) : nullptr);
    if (!self) return false;
    if (self == target) return true;
    if (depth >= 32) return true;
    if (++visits > kMaxTraverseNodes) {
      throw std::runtime_error("Maximum value traversal budget exceeded");
    }
    auto it = visited.find(self);
    if (it != visited.end() && it->second >= depth) return false;
    visited[self] = depth;
    if (array_) {
      for (const auto& item : *array_) {
        if ((item.array_ || item.object_) && item.contains_container_impl(target, depth + 1, visits, visited)) return true;
      }
    } else if (object_) {
      for (const auto& kv : *object_) {
        if ((kv.second.array_ || kv.second.object_) && kv.second.contains_container_impl(target, depth + 1, visits, visited)) return true;
      }
    }
    return false;
  }
  bool contains_container(const void* target, int depth = 0) const {
    size_t visits = 0;
    std::unordered_map<const void*, int> visited;
    return contains_container_impl(target, depth, visits, visited);
  }
  void push_back(const Value& v) {
    if (!array_)
      throw std::runtime_error("Value is not an array: " + dump());
    if (array_->size() >= kMaxArrayItems)
      throw std::runtime_error("Array size exceeds maximum allowed size");
    if ((v.array_ || v.object_) && v.contains_container(array_.get()))
      throw std::runtime_error("Cyclic container reference is not allowed");
    array_->push_back(v);
  }
  Value pop(const Value& index) {
    if (is_array()) {
      if (array_->empty())
        throw std::runtime_error("pop from empty list");
      if (index.is_null()) {
        auto ret = array_->back();
        array_->pop_back();
        return ret;
      } else {
        const size_t idx = resolve_array_index(index, /* allow_negative= */ true, "pop");
        auto it = array_->begin() + static_cast<std::ptrdiff_t>(idx);
        auto ret = *it;
        array_->erase(it);
        return ret;
      }
    } else if (is_object()) {
      if (!index.is_hashable())
        throw std::runtime_error("Unhashable type: " + index.dump());
      auto it = object_->find(index.primitive_);
      if (it == object_->end())
        throw std::runtime_error("Key not found: " + index.dump());
      auto ret = it->second;
      object_->erase(it);
      return ret;
    } else {
      throw std::runtime_error("Value is not an array or object: " + dump());
    }
  }
  Value get(const Value& key) const {
    if (array_) {
      if (!key.is_number_integer()) {
        return Value();
      }
      const size_t idx = resolve_array_index(key, /* allow_negative= */ true, "get");
      return (*array_)[idx];
    } else if (object_) {
      if (!key.is_hashable()) throw std::runtime_error("Unhashable type: " + dump());
      auto it = object_->find(key.primitive_);
      if (it == object_->end()) return Value();
      return it->second;
    }
    return Value();
  }
  void set(const Value& key, const Value& value) {
    if (!object_) throw std::runtime_error("Value is not an object: " + dump());
    if (!key.is_hashable()) throw std::runtime_error("Unhashable type: " + dump());
    if ((value.array_ || value.object_) && value.contains_container(object_.get()))
      throw std::runtime_error("Cyclic container reference is not allowed");
    (*object_)[key.primitive_] = value;
  }
  Value call(const std::shared_ptr<Context> & context, ArgumentsValue & args) const {
    if (!callable_) throw std::runtime_error("Value is not callable: " + dump());
    static thread_local int call_depth = 0;
    struct CallDepthGuard {
      int & d;
      explicit CallDepthGuard(int & v) : d(v) {
        if (++d > kMaxCallDepth) {
          --d;
          throw std::runtime_error("Callable recursion depth exceeded");
        }
      }
      ~CallDepthGuard() { --d; }
    } cdg(call_depth);
    return (*callable_)(context, args);
  }

  bool is_object() const { return !!object_; }
  bool is_array() const { return !!array_; }
  bool is_callable() const { return !!callable_; }
  bool is_null() const { return !object_ && !array_ && primitive_.is_null() && !callable_; }
  bool is_boolean() const { return primitive_.is_boolean(); }
  bool is_number_integer() const { return primitive_.is_number_integer(); }
  bool is_number_unsigned() const { return primitive_.is_number_unsigned(); }
  bool is_number_float() const { return primitive_.is_number_float(); }
  bool is_number() const { return primitive_.is_number(); }
  bool is_string() const { return primitive_.is_string(); }
  bool is_iterable() const { return is_array() || is_object() || is_string(); }

  bool is_primitive() const { return !array_ && !object_ && !callable_; }
  bool is_hashable() const { return is_primitive(); }

  bool try_get_i64(int64_t & out) const {
    if (!is_primitive()) return false;
    if (primitive_.is_number_unsigned()) {
      const uint64_t u = primitive_.get<uint64_t>();
      if (u > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
      out = static_cast<int64_t>(u);
      return true;
    }
    if (primitive_.is_number_integer()) {
      out = primitive_.get<int64_t>();
      return true;
    }
    return false;
  }

  int64_t require_i64(const char* what) const {
    int64_t v = 0;
    if (try_get_i64(v)) return v;
    if (is_number_integer()) {
      throw std::runtime_error(std::string(what) + " integer out of int64 range: " + dump());
    }
    throw std::runtime_error(std::string(what) + " must be an integer: " + dump());
  }

  bool empty() const {
    if (is_null())
      throw std::runtime_error("Undefined value or reference");
    if (is_string()) return primitive_.get<std::string>().empty();
    if (is_array()) return array_->empty();
    if (is_object()) return object_->empty();
    return false;
  }

  void for_each(const std::function<void(Value &)> & callback) const {
    if (is_null())
      throw std::runtime_error("Undefined value or reference");
    if (array_) {
      auto snapshot = *array_;
      for (auto& item : snapshot) {
        callback(item);
      }
    } else if (object_) {
      std::vector<Value> key_snapshot;
      key_snapshot.reserve(object_->size());
      for (const auto & item : *object_) {
        key_snapshot.push_back(item.first);
      }
      for (auto & key : key_snapshot) {
        callback(key);
      }
    } else if (is_string()) {
      for (char c : primitive_.get<std::string>()) {
        auto val = Value(std::string(1, c));
        callback(val);
      }
    } else {
      throw std::runtime_error("Value is not iterable: " + dump());
    }
  }

  bool to_bool() const {
    if (is_null()) return false;
    if (is_boolean()) return get<bool>();
    if (is_number()) return get<double>() != 0;
    if (is_string()) return !get<std::string>().empty();
    if (is_array()) return !empty();
    if (is_callable()) return true;
    if (is_object()) return !empty();
    return true;
  }

  int64_t to_int() const {
    if (is_null()) return 0;
    if (is_boolean()) return get<bool>() ? 1 : 0;
    if (is_number_unsigned()) {
      const uint64_t u = get<uint64_t>();
      if (u > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
        throw std::runtime_error("Integer out of int64 range: " + dump());
      }
      return static_cast<int64_t>(u);
    }
    if (is_number_integer()) return get<int64_t>();
    if (is_number_float()) {
      const double d = std::trunc(get<double>());
      if (!std::isfinite(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) {
        throw std::runtime_error("Float out of int64 range: " + dump());
      }
      return static_cast<int64_t>(d);
    }
    if (is_string()) {
      try {
        return std::stoll(get<std::string>());
      } catch (const std::exception &) {
        return 0;
      }
    }
    return 0;
  }

  static int compare_i64_double(int64_t i, double d) {
    if (std::isnan(d)) return 2;
    if (d < -9223372036854775808.0) return 1;
    if (d >= 9223372036854775808.0) return -1;
    const double df = std::floor(d);
    const int64_t di = static_cast<int64_t>(df);
    if (i < di) return -1;
    if (i > di) return 1;
    return (d > df) ? -1 : 0;
  }
  static int compare_u64_double(uint64_t u, double d) {
    if (std::isnan(d)) return 2;
    if (d < 0.0) return 1;
    if (d >= 18446744073709551616.0) return -1;
    const double df = std::floor(d);
    const uint64_t du = static_cast<uint64_t>(df);
    if (u < du) return -1;
    if (u > du) return 1;
    return (d > df) ? -1 : 0;
  }
  static int compare_numbers(const Value & a, const Value & b) {
    if (a.is_number_float() || b.is_number_float()) {
      if (a.is_number_float() && b.is_number_float()) {
        const double da = a.get<double>(), db = b.get<double>();
        if (std::isnan(da) || std::isnan(db)) return 2;
        return (da < db) ? -1 : (da > db ? 1 : 0);
      }
      if (a.is_number_unsigned()) return compare_u64_double(a.get<uint64_t>(), b.get<double>());
      if (b.is_number_unsigned()) {
        const int c = compare_u64_double(b.get<uint64_t>(), a.get<double>());
        return c == 2 ? 2 : -c;
      }
      if (a.is_number_integer()) return compare_i64_double(a.get<int64_t>(), b.get<double>());
      const int c = compare_i64_double(b.get<int64_t>(), a.get<double>());
      return c == 2 ? 2 : -c;
    }
    if (a.is_number_unsigned() && b.is_number_unsigned()) {
      const uint64_t ua = a.get<uint64_t>(), ub = b.get<uint64_t>();
      return (ua < ub) ? -1 : (ua > ub ? 1 : 0);
    }
    if (a.is_number_unsigned()) {
      const int64_t ib = b.get<int64_t>();
      if (ib < 0) return 1;
      const uint64_t ua = a.get<uint64_t>(), ub = static_cast<uint64_t>(ib);
      return (ua < ub) ? -1 : (ua > ub ? 1 : 0);
    }
    if (b.is_number_unsigned()) {
      const int64_t ia = a.get<int64_t>();
      if (ia < 0) return -1;
      const uint64_t ua = static_cast<uint64_t>(ia), ub = b.get<uint64_t>();
      return (ua < ub) ? -1 : (ua > ub ? 1 : 0);
    }
    const int64_t ia = a.get<int64_t>(), ib = b.get<int64_t>();
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
  }

  bool operator<(const Value & other) const {
    if (is_null() || other.is_null())
      throw std::runtime_error("Undefined value or reference");
    if (is_number() && other.is_number()) return compare_numbers(*this, other) == -1;
    if (is_string() && other.is_string()) return get<std::string>() < other.get<std::string>();
    throw std::runtime_error("Cannot compare values: " + dump() + " < " + other.dump());
  }
  bool operator>=(const Value & other) const {
    if (is_null() || other.is_null())
      throw std::runtime_error("Undefined value or reference");
    if (is_number() && other.is_number()) {
      const int c = compare_numbers(*this, other);
      return c == 0 || c == 1;
    }
    if (is_string() && other.is_string()) return get<std::string>() >= other.get<std::string>();
    throw std::runtime_error("Cannot compare values: " + dump() + " >= " + other.dump());
  }

  bool operator>(const Value & other) const {
    if (is_null() || other.is_null())
      throw std::runtime_error("Undefined value or reference");
    if (is_number() && other.is_number()) return compare_numbers(*this, other) == 1;
    if (is_string() && other.is_string()) return get<std::string>() > other.get<std::string>();
    throw std::runtime_error("Cannot compare values: " + dump() + " > " + other.dump());
  }
  bool operator<=(const Value & other) const {
    if (is_null() || other.is_null())
      throw std::runtime_error("Undefined value or reference");
    if (is_number() && other.is_number()) {
      const int c = compare_numbers(*this, other);
      return c == -1 || c == 0;
    }
    if (is_string() && other.is_string()) return get<std::string>() <= other.get<std::string>();
    throw std::runtime_error("Cannot compare values: " + dump() + " <= " + other.dump());
  }

  struct PtrPairHash {
    size_t operator()(const std::pair<const void*, const void*>& p) const noexcept {
      const size_t h1 = std::hash<const void*>{}(p.first);
      const size_t h2 = std::hash<const void*>{}(p.second);
      return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
  };
  bool equals_depth_impl(const Value & other, int depth, size_t & visits,
                         std::unordered_set<std::pair<const void*, const void*>, PtrPairHash> & eq_pairs) const {
    constexpr int kMaxCompareDepth = 32;
    if (depth > kMaxCompareDepth) {
      throw std::runtime_error("Maximum value nesting depth exceeded");
    }
    if (++visits > kMaxTraverseNodes) {
      throw std::runtime_error("Maximum value traversal budget exceeded");
    }
    if (callable_ || other.callable_) {
      if (callable_.get() != other.callable_.get()) return false;
    }
    if (array_) {
      if (!other.array_) return false;
      if (array_.get() == other.array_.get()) return true;
      if (array_->size() != other.array_->size()) return false;
      const std::pair<const void*, const void*> key{array_.get(), other.array_.get()};
      if (eq_pairs.find(key) != eq_pairs.end()) return true;
      for (size_t i = 0; i < array_->size(); ++i) {
        if (!(*array_)[i].equals_depth_impl((*other.array_)[i], depth + 1, visits, eq_pairs)) return false;
      }
      eq_pairs.insert(key);
      return true;
    } else if (object_) {
      if (!other.object_) return false;
      if (object_.get() == other.object_.get()) return true;
      if (object_->size() != other.object_->size()) return false;
      const std::pair<const void*, const void*> key{object_.get(), other.object_.get()};
      if (eq_pairs.find(key) != eq_pairs.end()) return true;
      for (const auto& item : *object_) {
        auto it = other.object_->find(item.first);
        if (it == other.object_->end() || !item.second.equals_depth_impl(it->second, depth + 1, visits, eq_pairs)) return false;
      }
      eq_pairs.insert(key);
      return true;
    } else {
      if (other.array_ || other.object_) return false;
      if (is_number() && other.is_number()) return compare_numbers(*this, other) == 0;
      return primitive_ == other.primitive_;
    }
  }
  bool equals_depth(const Value & other, int depth) const {
    size_t visits = 0;
    std::unordered_set<std::pair<const void*, const void*>, PtrPairHash> eq_pairs;
    return equals_depth_impl(other, depth, visits, eq_pairs);
  }
  bool operator==(const Value & other) const {
    return equals_depth(other, 0);
  }
  bool operator!=(const Value & other) const { return !(*this == other); }

  bool contains(const char * key) const { return contains(std::string(key)); }
  bool contains(const std::string & key) const {
    if (array_) {
      return false;
    } else if (object_) {
      return object_->find(key) != object_->end();
    } else {
      throw std::runtime_error("contains can only be called on arrays and objects: " + dump());
    }
  }
  bool contains(const Value & value) const {
    if (is_null())
      throw std::runtime_error("Undefined value or reference");
    if (array_) {
      size_t visits = 0;
      std::unordered_set<std::pair<const void*, const void*>, PtrPairHash> eq_pairs;
      for (const auto& item : *array_) {
        if (item.equals_depth_impl(value, 0, visits, eq_pairs)) return true;
      }
      return false;
    } else if (object_) {
      if (!value.is_hashable()) throw std::runtime_error("Unhashable type: " + value.dump());
      return object_->find(value.primitive_) != object_->end();
    } else {
      throw std::runtime_error("contains can only be called on arrays and objects: " + dump());
    }
  }
  void erase(size_t index) {
    if (!array_) throw std::runtime_error("Value is not an array: " + dump());
    array_->erase(array_->begin() + index);
  }
  void erase(const std::string & key) {
    if (!object_) throw std::runtime_error("Value is not an object: " + dump());
    object_->erase(key);
  }
  const Value& at(const Value & index) const {
    return const_cast<Value*>(this)->at(index);
  }
  Value& at(const Value & index) {
    if (!index.is_hashable()) throw std::runtime_error("Unhashable type: " + dump());
    if (is_array()) {
      const size_t idx = resolve_array_index(index, /* allow_negative= */ false, "at");
      return (*array_)[idx];
    }
    if (is_object()) return object_->at(index.primitive_);
    throw std::runtime_error("Value is not an array or object: " + dump());
  }
  const Value& at(size_t index) const {
    return const_cast<Value*>(this)->at(index);
  }
  Value& at(size_t index) {
    if (is_null())
      throw std::runtime_error("Undefined value or reference");
    if (is_array()) return array_->at(index);
    if (is_object()) return object_->at(index);
    throw std::runtime_error("Value is not an array or object: " + dump());
  }

  template <typename T>
  T get(const std::string & key, T default_value) const {
    if (!contains(key)) return default_value;
    return at(key).get<T>();
  }

  template <typename T>
  T get() const {
    if (is_primitive()) return primitive_.get<T>();
    throw std::runtime_error("get<T> not defined for this value type: " + dump());
  }

  const std::string & get_str_ref() const {
    if (is_primitive() && primitive_.is_string()) return primitive_.get_ref<const std::string &>();
    throw std::runtime_error("get_str_ref() requires a string value: " + dump());
  }

  std::string dump(int indent=-1, bool to_json=false) const {
    std::ostringstream out;
    dump(out, indent, 0, to_json);
    return out.str();
  }

  Value operator-() const {
      if (is_number_unsigned()) {
        const uint64_t u = get<uint64_t>();
        constexpr uint64_t kNegMinMag = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ULL;
        if (u == kNegMinMag) return (std::numeric_limits<int64_t>::min)();
        if (u > kNegMinMag) throw std::runtime_error("Integer negation overflow: " + dump());
        return -static_cast<int64_t>(u);
      }
      if (is_number_integer()) {
        const int64_t a = get<int64_t>();
        if (a == (std::numeric_limits<int64_t>::min)()) throw std::runtime_error("Integer negation overflow: " + dump());
        return -a;
      }
      return -get<double>();
  }
  std::string to_str() const {
    if (is_string()) return get<std::string>();
    if (is_number_unsigned()) return std::to_string(get<uint64_t>());
    if (is_number_integer()) return std::to_string(get<int64_t>());
    if (is_number_float()) return std::to_string(get<double>());
    if (is_boolean()) return get<bool>() ? "True" : "False";
    if (is_null()) return "None";
    return dump();
  }
  Value operator+(const Value& rhs) const {
      if (is_string() || rhs.is_string()) {
        const std::string ls = to_str();
        const std::string rs = rhs.to_str();
        if (ls.size() > kMaxStringBytes || rs.size() > kMaxStringBytes - ls.size()) {
          throw std::runtime_error("String concatenation exceeds maximum allowed size");
        }
        return ls + rs;
      } else if (is_array() && rhs.is_array()) {
        if (array_->size() > kMaxArrayItems || rhs.array_->size() > kMaxArrayItems - array_->size()) {
          throw std::runtime_error("Array concatenation exceeds maximum allowed size");
        }
        auto res = Value::array();
        res.array_->reserve(array_->size() + rhs.array_->size());
        for (const auto& item : *array_) res.array_->push_back(item);
        for (const auto& item : *rhs.array_) res.array_->push_back(item);
        return res;
      } else {
        int64_t a = 0, b = 0;
        if (try_get_i64(a) && rhs.try_get_i64(b)) {
          if ((b > 0 && a > (std::numeric_limits<int64_t>::max)() - b) ||
              (b < 0 && a < (std::numeric_limits<int64_t>::min)() - b)) {
            return static_cast<double>(a) + static_cast<double>(b);
          }
          return a + b;
        }
        return get<double>() + rhs.get<double>();
      }
  }
  Value operator-(const Value& rhs) const {
      int64_t a = 0, b = 0;
      if (try_get_i64(a) && rhs.try_get_i64(b)) {
        if ((b < 0 && a > (std::numeric_limits<int64_t>::max)() + b) ||
            (b > 0 && a < (std::numeric_limits<int64_t>::min)() + b)) {
          return static_cast<double>(a) - static_cast<double>(b);
        }
        return a - b;
      }
      return get<double>() - rhs.get<double>();
  }
  Value operator*(const Value& rhs) const {
      if (is_string() && rhs.is_number_integer()) {
        const std::string s = to_str();
        uint64_t un = 0;
        if (rhs.is_number_unsigned()) {
          un = rhs.get<uint64_t>();
          if (un == 0 || s.empty()) return std::string();
        } else {
          const int64_t n = rhs.get<int64_t>();
          if (n <= 0 || s.empty()) return std::string();
          un = static_cast<uint64_t>(n);
        }
        constexpr size_t kMaxRepeatBytes = 16u * 1024u * 1024u;
        if (un > kMaxRepeatBytes / s.size()) {
          throw std::runtime_error("String repetition exceeds maximum allowed size");
        }
        std::string out;
        out.reserve(s.size() * static_cast<size_t>(un));
        for (uint64_t i = 0; i < un; ++i) {
          out += s;
        }
        return out;
      } else {
        int64_t a = 0, b = 0;
        if (try_get_i64(a) && rhs.try_get_i64(b)) {
          if (a != 0 && b != 0) {
            const bool same_sign = (a > 0) == (b > 0);
            const uint64_t ua = a < 0 ? (static_cast<uint64_t>(-(a + 1)) + 1ULL) : static_cast<uint64_t>(a);
            const uint64_t ub = b < 0 ? (static_cast<uint64_t>(-(b + 1)) + 1ULL) : static_cast<uint64_t>(b);
            const uint64_t lim = same_sign
                                     ? static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())
                                     : (static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ULL);
            if (ua > lim / ub) {
              return static_cast<double>(a) * static_cast<double>(b);
            }
            if (!same_sign && ua * ub == lim) return (std::numeric_limits<int64_t>::min)();
          }
          return a * b;
        }
        return get<double>() * rhs.get<double>();
      }
  }
  Value operator/(const Value& rhs) const {
      int64_t a = 0, b = 0;
      if (try_get_i64(a) && rhs.try_get_i64(b)) {
        if (b == 0) throw std::runtime_error("Division by zero");
        if (a == (std::numeric_limits<int64_t>::min)() && b == -1) throw std::runtime_error("Integer division overflow");
        return a / b;
      } else {
        const double db = rhs.get<double>();
        if (db == 0.0) throw std::runtime_error("Division by zero");
        return get<double>() / db;
      }
  }
  Value operator%(const Value& rhs) const {
    const int64_t a = require_i64("Modulo operand");
    const int64_t b = rhs.require_i64("Modulo operand");
    if (b == 0) throw std::runtime_error("Modulo by zero");
    if (a == (std::numeric_limits<int64_t>::min)() && b == -1) return int64_t{0};
    return a % b;
  }
  json to_json_depth_impl(int depth, size_t & nodes, size_t & bytes) const {
    constexpr int kMaxJsonDepth = 32;
    if (depth > kMaxJsonDepth) {
      throw std::runtime_error("Maximum value nesting depth exceeded");
    }
    if (++nodes > kMaxTraverseNodes) {
      throw std::runtime_error("Value serialization exceeds maximum allowed size");
    }
    if (is_primitive()) {
      if (primitive_.is_string()) {
        const size_t n = primitive_.get_ref<const std::string&>().size();
        if (n > kMaxStringBytes || bytes > kMaxStringBytes - n) {
          throw std::runtime_error("Value serialization exceeds maximum allowed size");
        }
        bytes += n;
      }
      return primitive_;
    }
    if (is_null()) return json();
    if (array_) {
      if (array_->size() > kMaxTraverseNodes - nodes) {
        throw std::runtime_error("Value serialization exceeds maximum allowed size");
      }
      std::vector<json> res;
      res.reserve(array_->size());
      for (const auto& item : *array_) {
        res.push_back(item.to_json_depth_impl(depth + 1, nodes, bytes));
      }
      return res;
    }
    if (object_) {
      json res = json::object();
      for (const auto& [key, value] : *object_) {
        if (key.is_string()) {
          const auto& ks = key.get_ref<const std::string&>();
          if (ks.size() > kMaxStringBytes || bytes > kMaxStringBytes - ks.size()) {
            throw std::runtime_error("Value serialization exceeds maximum allowed size");
          }
          bytes += ks.size();
          res[ks] = value.to_json_depth_impl(depth + 1, nodes, bytes);
        } else if (key.is_primitive()) {
          const std::string kd = key.dump();
          if (kd.size() > kMaxStringBytes || bytes > kMaxStringBytes - kd.size()) {
            throw std::runtime_error("Value serialization exceeds maximum allowed size");
          }
          bytes += kd.size();
          res[kd] = value.to_json_depth_impl(depth + 1, nodes, bytes);
        } else {
          throw std::runtime_error("Invalid key type for conversion to JSON: " + key.dump());
        }
      }
      if (is_callable()) {
        res["__callable__"] = true;
      }
      return res;
    }
    throw std::runtime_error("get<json> not defined for this value type: " + dump());
  }
  json to_json_depth(int depth) const {
    size_t nodes = 0;
    size_t bytes = 0;
    return to_json_depth_impl(depth, nodes, bytes);
  }
};

struct ArgumentsValue {
  std::vector<Value> args;
  std::vector<std::pair<std::string, Value>> kwargs;

  bool has_named(const std::string & name) {
    for (const auto & p : kwargs) {
      if (p.first == name) return true;
    }
    return false;
  }

  Value get_named(const std::string & name) {
    for (const auto & [key, value] : kwargs) {
      if (key == name) return value;
    }
    return Value();
  }

  bool empty() {
    return args.empty() && kwargs.empty();
  }

  void expectArgs(const std::string & method_name, const std::pair<size_t, size_t> & pos_count, const std::pair<size_t, size_t> & kw_count) {
    if (args.size() < pos_count.first || args.size() > pos_count.second || kwargs.size() < kw_count.first || kwargs.size() > kw_count.second) {
      std::ostringstream out;
      out << method_name << " must have between " << pos_count.first << " and " << pos_count.second << " positional arguments and between " << kw_count.first << " and " << kw_count.second << " keyword arguments";
      throw std::runtime_error(out.str());
    }
  }
};

template <>
inline json Value::get<json>() const {
  return to_json_depth(0);
}

} // namespace minja

namespace std {
  template <>
  struct hash<minja::Value> {
    size_t operator()(const minja::Value & v) const {
      if (!v.is_hashable())
        throw std::runtime_error("Unsupported type for hashing: " + v.dump());
      if (v.is_number()) {
        if (v.is_number_unsigned()) {
          return std::hash<uint64_t>()(v.get<uint64_t>()) ^ static_cast<size_t>(0x9e3779b97f4a7c15ULL);
        }
        if (v.is_number_integer()) {
          const int64_t i = v.get<int64_t>();
          if (i >= 0) return std::hash<uint64_t>()(static_cast<uint64_t>(i)) ^ static_cast<size_t>(0x9e3779b97f4a7c15ULL);
          return std::hash<int64_t>()(i) ^ static_cast<size_t>(0xbf58476d1ce4e5b9ULL);
        }
        const double d = v.get<double>();
        if (std::isfinite(d) && std::trunc(d) == d) {
          if (d == 0.0) return std::hash<uint64_t>()(0ULL) ^ static_cast<size_t>(0x9e3779b97f4a7c15ULL);
          if (d > 0.0 && d < 18446744073709551616.0) {
            return std::hash<uint64_t>()(static_cast<uint64_t>(d)) ^ static_cast<size_t>(0x9e3779b97f4a7c15ULL);
          }
          if (d < 0.0 && d >= -9223372036854775808.0) {
            return std::hash<int64_t>()(static_cast<int64_t>(d)) ^ static_cast<size_t>(0xbf58476d1ce4e5b9ULL);
          }
        }
        return std::hash<double>()(d) ^ static_cast<size_t>(0x94d049bb133111ebULL);
      }
      return std::hash<json>()(v.get<json>());
    }
  };
} // namespace std

namespace minja {

static std::string error_location_suffix(const std::string & source, size_t pos) {
  static constexpr size_t kMaxLineSnippet = 256u;
  if (pos > source.size()) pos = source.size();
  const size_t prev_nl = pos > 0 ? source.rfind('\n', pos - 1) : std::string::npos;
  const size_t line_start = (prev_nl == std::string::npos) ? 0u : (prev_nl + 1u);
  size_t line_end = source.find('\n', line_start);
  if (line_end == std::string::npos) line_end = source.size();
  const size_t line = static_cast<size_t>(std::count(source.begin(), source.begin() + static_cast<std::ptrdiff_t>(pos), '\n')) + 1u;
  const size_t col = (pos - line_start) + 1u;

  const size_t focus = pos - line_start;
  size_t win_start = 0u;
  if (focus > kMaxLineSnippet / 2u) {
    win_start = focus - kMaxLineSnippet / 2u;
  }
  const size_t line_len = line_end - line_start;
  const size_t win_len = (std::min)(kMaxLineSnippet, line_len > win_start ? (line_len - win_start) : 0u);
  const size_t caret_col = focus >= win_start ? (std::min)(focus - win_start, kMaxLineSnippet) : 0u;

  std::ostringstream out;
  out << " at row " << line << ", column " << col << ":\n";
  if (line > 1 && prev_nl != std::string::npos) {
    const size_t prev2_nl = prev_nl > 0 ? source.rfind('\n', prev_nl - 1) : std::string::npos;
    const size_t p_start = (prev2_nl == std::string::npos) ? 0u : (prev2_nl + 1u);
    const size_t p_len = (std::min)(kMaxLineSnippet, prev_nl - p_start);
    out << source.substr(p_start, p_len) << "\n";
  }
  out << source.substr(line_start + win_start, win_len) << "\n";
  out << std::string(caret_col, ' ') << "^\n";
  if (line_end < source.size()) {
    const size_t n_start = line_end + 1u;
    size_t n_end = source.find('\n', n_start);
    if (n_end == std::string::npos) n_end = source.size();
    const size_t n_len = (std::min)(kMaxLineSnippet, n_end - n_start);
    out << source.substr(n_start, n_len) << "\n";
  }
  return out.str();
}

class Context : public std::enable_shared_from_this<Context> {
  protected:
    Value values_;
    std::shared_ptr<Context> parent_;
    std::shared_ptr<size_t> work_steps_;
  public:
    static constexpr size_t kMaxRenderWork = 2000000u;
    Context(Value && values, const std::shared_ptr<Context> & parent = nullptr, bool init_budget = false)
        : values_(std::move(values)), parent_(parent) {
        if (!values_.is_object()) throw std::runtime_error("Context values must be an object: " + values_.dump());
        if (parent_ && parent_->work_steps_) {
            work_steps_ = parent_->work_steps_;
        } else if (init_budget) {
            work_steps_ = std::make_shared<size_t>(0u);
        }
    }
    virtual ~Context() {}

    void consume_work(size_t steps = 1u) const {
        if (!work_steps_) return;
        if (steps > kMaxRenderWork || *work_steps_ > kMaxRenderWork - steps) {
            throw std::runtime_error("Template render work budget exceeded");
        }
        *work_steps_ += steps;
    }

    static std::shared_ptr<Context> builtins();
    static std::shared_ptr<Context> make(Value && values, const std::shared_ptr<Context> & parent = builtins());

    std::vector<Value> keys() {
        return values_.keys();
    }
    virtual Value get(const Value & key) {
        if (values_.contains(key)) return values_.at(key);
        if (parent_) return parent_->get(key);
        return Value();
    }
    virtual Value & at(const Value & key) {
        if (values_.contains(key)) return values_.at(key);
        if (parent_) return parent_->at(key);
        throw std::runtime_error("Undefined variable: " + key.dump());
    }
    virtual bool contains(const Value & key) {
        if (values_.contains(key)) return true;
        if (parent_) return parent_->contains(key);
        return false;
    }
    virtual void set(const Value & key, const Value & value) {
        values_.set(key, value);
    }
};

struct Location {
    std::shared_ptr<std::string> source;
    size_t pos;
};

class Expression {
protected:
    virtual Value do_evaluate(const std::shared_ptr<Context> & context) const = 0;
public:
    using Parameters = std::vector<std::pair<std::string, std::shared_ptr<Expression>>>;

    Location location;

    static constexpr int kMaxAstDepth = 48;
    static constexpr int kMaxEvalDepth = 128;
    int ast_depth = 1;

    static int depth_of(const std::shared_ptr<Expression> & e) noexcept {
        return e ? e->ast_depth : 0;
    }
    static int check_ast_depth(int d) {
        if (d > kMaxAstDepth) {
            throw std::runtime_error("Template nesting depth exceeded");
        }
        return d;
    }

    Expression(const Location & location, int depth = 1) : location(location), ast_depth(check_ast_depth(depth)) {}
    virtual ~Expression() = default;

    Value evaluate(const std::shared_ptr<Context> & context) const {
        static thread_local int eval_depth = 0;
        struct EvalDepthGuard {
            int & d;
            explicit EvalDepthGuard(int & v) : d(v) {
                if (++d > kMaxEvalDepth) {
                    --d;
                    throw std::runtime_error("Template evaluation depth exceeded");
                }
            }
            ~EvalDepthGuard() { --d; }
        } edg(eval_depth);
        try {
            return do_evaluate(context);
        } catch (const std::exception & e) {
            std::string msg(e.what());
            if (msg.size() >= 8192u) throw;
            std::ostringstream out;
            out << msg;
            if (location.source) out << error_location_suffix(*location.source, location.pos);
            throw std::runtime_error(out.str());
        }
    }
};

class VariableExpr : public Expression {
    std::string name;
public:
    VariableExpr(const Location & loc, const std::string& n)
      : Expression(loc), name(n) {}
    std::string get_name() const { return name; }
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        if (!context->contains(name)) {
            return Value();
        }
        return context->at(name);
    }
};

static void destructuring_assign(const std::vector<std::string> & var_names, const std::shared_ptr<Context> & context, Value& item) {
  if (var_names.size() == 1) {
      Value name(var_names[0]);
      context->set(name, item);
  } else {
      if (!item.is_array() || item.size() != var_names.size()) {
          throw std::runtime_error("Mismatched number of variables and items in destructuring assignment");
      }
      for (size_t i = 0; i < var_names.size(); ++i) {
          context->set(var_names[i], item.at(i));
      }
  }
}

enum SpaceHandling { Keep, Strip, StripSpaces, StripNewline };

class TemplateToken {
public:
    enum class Type { Text, Expression, If, Else, Elif, EndIf, For, EndFor, Generation, EndGeneration, Set, EndSet, Comment, Macro, EndMacro, Filter, EndFilter, Break, Continue };

    static std::string typeToString(Type t) {
        switch (t) {
            case Type::Text: return "text";
            case Type::Expression: return "expression";
            case Type::If: return "if";
            case Type::Else: return "else";
            case Type::Elif: return "elif";
            case Type::EndIf: return "endif";
            case Type::For: return "for";
            case Type::EndFor: return "endfor";
            case Type::Set: return "set";
            case Type::EndSet: return "endset";
            case Type::Comment: return "comment";
            case Type::Macro: return "macro";
            case Type::EndMacro: return "endmacro";
            case Type::Filter: return "filter";
            case Type::EndFilter: return "endfilter";
            case Type::Generation: return "generation";
            case Type::EndGeneration: return "endgeneration";
            case Type::Break: return "break";
            case Type::Continue: return "continue";
        }
        return "Unknown";
    }

    TemplateToken(Type type, const Location & location, SpaceHandling pre, SpaceHandling post) : type(type), location(location), pre_space(pre), post_space(post) {}
    virtual ~TemplateToken() = default;

    Type type;
    Location location;
    SpaceHandling pre_space = SpaceHandling::Keep;
    SpaceHandling post_space = SpaceHandling::Keep;
};

struct TextTemplateToken : public TemplateToken {
    std::string text;
    TextTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, const std::string& t) : TemplateToken(Type::Text, loc, pre, post), text(t) {}
};

struct ExpressionTemplateToken : public TemplateToken {
    std::shared_ptr<Expression> expr;
    ExpressionTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, std::shared_ptr<Expression> && e) : TemplateToken(Type::Expression, loc, pre, post), expr(std::move(e)) {}
};

struct IfTemplateToken : public TemplateToken {
    std::shared_ptr<Expression> condition;
    IfTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, std::shared_ptr<Expression> && c) : TemplateToken(Type::If, loc, pre, post), condition(std::move(c)) {}
};

struct ElifTemplateToken : public TemplateToken {
    std::shared_ptr<Expression> condition;
    ElifTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, std::shared_ptr<Expression> && c) : TemplateToken(Type::Elif, loc, pre, post), condition(std::move(c)) {}
};

struct ElseTemplateToken : public TemplateToken {
    ElseTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::Else, loc, pre, post) {}
};

struct EndIfTemplateToken : public TemplateToken {
    EndIfTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::EndIf, loc, pre, post) {}
};

struct MacroTemplateToken : public TemplateToken {
    std::shared_ptr<VariableExpr> name;
    Expression::Parameters params;
    MacroTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, std::shared_ptr<VariableExpr> && n, Expression::Parameters && p)
      : TemplateToken(Type::Macro, loc, pre, post), name(std::move(n)), params(std::move(p)) {}
};

struct EndMacroTemplateToken : public TemplateToken {
    EndMacroTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::EndMacro, loc, pre, post) {}
};

struct FilterTemplateToken : public TemplateToken {
    std::shared_ptr<Expression> filter;
    FilterTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, std::shared_ptr<Expression> && filter)
      : TemplateToken(Type::Filter, loc, pre, post), filter(std::move(filter)) {}
};

struct EndFilterTemplateToken : public TemplateToken {
    EndFilterTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::EndFilter, loc, pre, post) {}
};

struct ForTemplateToken : public TemplateToken {
    std::vector<std::string> var_names;
    std::shared_ptr<Expression> iterable;
    std::shared_ptr<Expression> condition;
    bool recursive;
    ForTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, const std::vector<std::string> & vns, std::shared_ptr<Expression> && iter,
      std::shared_ptr<Expression> && c, bool r)
      : TemplateToken(Type::For, loc, pre, post), var_names(vns), iterable(std::move(iter)), condition(std::move(c)), recursive(r) {}
};

struct EndForTemplateToken : public TemplateToken {
    EndForTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::EndFor, loc, pre, post) {}
};

struct GenerationTemplateToken : public TemplateToken {
    GenerationTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::Generation, loc, pre, post) {}
};

struct EndGenerationTemplateToken : public TemplateToken {
    EndGenerationTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::EndGeneration, loc, pre, post) {}
};

struct SetTemplateToken : public TemplateToken {
    std::string ns;
    std::vector<std::string> var_names;
    std::shared_ptr<Expression> value;
    SetTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, const std::string & ns, const std::vector<std::string> & vns, std::shared_ptr<Expression> && v)
      : TemplateToken(Type::Set, loc, pre, post), ns(ns), var_names(vns), value(std::move(v)) {}
};

struct EndSetTemplateToken : public TemplateToken {
    EndSetTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post) : TemplateToken(Type::EndSet, loc, pre, post) {}
};

struct CommentTemplateToken : public TemplateToken {
    std::string text;
    CommentTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, const std::string& t) : TemplateToken(Type::Comment, loc, pre, post), text(t) {}
};

enum class LoopControlType { Break, Continue };

class LoopControlException : public std::runtime_error {
public:
    LoopControlType control_type;
    LoopControlException(const std::string & message, LoopControlType control_type) : std::runtime_error(message), control_type(control_type) {}
    LoopControlException(LoopControlType control_type)
      : std::runtime_error((control_type == LoopControlType::Continue ? "continue" : "break") + std::string(" outside of a loop")),
        control_type(control_type) {}
};

struct LoopControlTemplateToken : public TemplateToken {
    LoopControlType control_type;
    LoopControlTemplateToken(const Location & loc, SpaceHandling pre, SpaceHandling post, LoopControlType control_type) : TemplateToken(Type::Break, loc, pre, post), control_type(control_type) {}
};

class TemplateNode {
    Location location_;
protected:
    virtual void do_render(std::ostringstream & out, const std::shared_ptr<Context> & context) const = 0;

public:
    static constexpr int kMaxRenderDepth = 128;
    TemplateNode(const Location & location) : location_(location) {}
    void render(std::ostringstream & out, const std::shared_ptr<Context> & context) const {
        if (context) context->consume_work(1u);
        static thread_local int render_depth = 0;
        struct RenderDepthGuard {
            int & d;
            explicit RenderDepthGuard(int & v) : d(v) {
                if (++d > kMaxRenderDepth) {
                    --d;
                    throw std::runtime_error("Template render depth exceeded");
                }
            }
            ~RenderDepthGuard() { --d; }
        } rdg(render_depth);
        try {
            do_render(out, context);
        } catch (const LoopControlException &) {
            throw;
        } catch (const std::exception & e) {
            std::string msg(e.what());
            if (msg.size() >= 8192u) throw;
            std::ostringstream err;
            err << msg;
            if (location_.source) err << error_location_suffix(*location_.source, location_.pos);
            throw std::runtime_error(err.str());
        }
    }
    static constexpr size_t kMaxRenderBytes = 32u * 1024u * 1024u;
    static void append_bounded(std::ostringstream & out, const std::string & chunk) {
      const auto pos = out.tellp();
      const size_t cur = (pos > 0) ? static_cast<size_t>(pos) : 0u;
      if (chunk.size() > kMaxRenderBytes || cur > kMaxRenderBytes - chunk.size()) {
        throw std::runtime_error("Template rendered output exceeds maximum allowed size");
      }
      out << chunk;
    }
    const Location & location() const { return location_; }
    virtual ~TemplateNode() = default;
    std::string render(const std::shared_ptr<Context> & context) const {
        std::ostringstream out;
        render(out, context);
        return out.str();
    }
};

class SequenceNode : public TemplateNode {
    std::vector<std::shared_ptr<TemplateNode>> children;
public:
    SequenceNode(const Location & loc, std::vector<std::shared_ptr<TemplateNode>> && c)
      : TemplateNode(loc), children(std::move(c)) {}
    void do_render(std::ostringstream & out, const std::shared_ptr<Context> & context) const override {
        for (const auto& child : children) child->render(out, context);
    }
};

class TextNode : public TemplateNode {
    std::string text;
public:
    TextNode(const Location & loc, const std::string& t) : TemplateNode(loc), text(t) {}
    void do_render(std::ostringstream & out, const std::shared_ptr<Context> &) const override {
      append_bounded(out, text);
    }
};

class ExpressionNode : public TemplateNode {
    std::shared_ptr<Expression> expr;
public:
    ExpressionNode(const Location & loc, std::shared_ptr<Expression> && e) : TemplateNode(loc), expr(std::move(e)) {}
    void do_render(std::ostringstream & out, const std::shared_ptr<Context> & context) const override {
      if (!expr) throw std::runtime_error("ExpressionNode.expr is null");
      auto result = expr->evaluate(context);
      if (result.is_string()) {
          append_bounded(out, result.get<std::string>());
      } else if (result.is_boolean()) {
          append_bounded(out, result.get<bool>() ? "True" : "False");
      } else if (!result.is_null()) {
          append_bounded(out, result.dump());
      }
  }
};

class IfNode : public TemplateNode {
    std::vector<std::pair<std::shared_ptr<Expression>, std::shared_ptr<TemplateNode>>> cascade;
public:
    IfNode(const Location & loc, std::vector<std::pair<std::shared_ptr<Expression>, std::shared_ptr<TemplateNode>>> && c)
        : TemplateNode(loc), cascade(std::move(c)) {}
    void do_render(std::ostringstream & out, const std::shared_ptr<Context> & context) const override {
      for (const auto& branch : cascade) {
          auto enter_branch = true;
          if (branch.first) {
            enter_branch = branch.first->evaluate(context).to_bool();
          }
          if (enter_branch) {
            if (!branch.second) throw std::runtime_error("IfNode.cascade.second is null");
              branch.second->render(out, context);
              return;
          }
      }
    }
};

class LoopControlNode : public TemplateNode {
    LoopControlType control_type_;
  public:
    LoopControlNode(const Location & loc, LoopControlType control_type) : TemplateNode(loc), control_type_(control_type) {}
    void do_render(std::ostringstream &, const std::shared_ptr<Context> &) const override {
      throw LoopControlException(control_type_);
    }
};

class ForNode : public TemplateNode {
    std::vector<std::string> var_names;
    std::shared_ptr<Expression> iterable;
    std::shared_ptr<Expression> condition;
    std::shared_ptr<TemplateNode> body;
    bool recursive;
    std::shared_ptr<TemplateNode> else_body;
public:
    ForNode(const Location & loc, std::vector<std::string> && var_names, std::shared_ptr<Expression> && iterable,
      std::shared_ptr<Expression> && condition, std::shared_ptr<TemplateNode> && body, bool recursive, std::shared_ptr<TemplateNode> && else_body)
            : TemplateNode(loc), var_names(var_names), iterable(std::move(iterable)), condition(std::move(condition)), body(std::move(body)), recursive(recursive), else_body(std::move(else_body)) {}

    void do_render(std::ostringstream & out, const std::shared_ptr<Context> & context) const override {
      // https://jinja.palletsprojects.com/en/3.0.x/templates/#for
      if (!iterable) throw std::runtime_error("ForNode.iterable is null");
      if (!body) throw std::runtime_error("ForNode.body is null");

      auto iterable_value = iterable->evaluate(context);
      Value::CallableType loop_function;

      auto alive = std::make_shared<bool>(true);
      struct AliveGuard {
        std::shared_ptr<bool> flag;
        ~AliveGuard() { *flag = false; }
      } alive_guard{alive};

      static thread_local int loop_depth = 0;
      static constexpr int kMaxLoopDepth = 32;
      std::function<void(Value&)> visit = [&](Value& iter) {
          if (++loop_depth > kMaxLoopDepth) {
            --loop_depth;
            throw std::runtime_error("For loop recursion depth exceeded");
          }
          struct DepthPop { int & d; ~DepthPop() { --d; } } dp{loop_depth};
          auto filtered_items = Value::array();
          if (!iter.is_null()) {
            if (!iter.is_iterable()) {
              throw std::runtime_error("For loop iterable must be iterable: " + iter.dump());
            }
            iter.for_each([&](Value & item) {
                if (context) context->consume_work(1u);
                destructuring_assign(var_names, context, item);
                if (!condition || condition->evaluate(context).to_bool()) {
                  filtered_items.push_back(item);
                }
            });
          }
          if (filtered_items.empty()) {
            if (else_body) {
              else_body->render(out, context);
            }
          } else {
              auto loop = recursive ? Value::callable(loop_function) : Value::object();
              loop.set("length", (int64_t) filtered_items.size());

              auto cycle_index = std::make_shared<size_t>(0);
              loop.set("cycle", Value::callable([cycle_index](const std::shared_ptr<Context> &, ArgumentsValue & args) {
                  if (args.args.empty() || !args.kwargs.empty()) {
                      throw std::runtime_error("cycle() expects at least 1 positional argument and no named arg");
                  }
                  const size_t idx = *cycle_index % args.args.size();
                  auto item = args.args[idx];
                  *cycle_index = (idx + 1) % args.args.size();
                  return item;
              }));
              auto loop_context = Context::make(Value::object(), context);
              loop_context->set("loop", loop);
              for (size_t i = 0, n = filtered_items.size(); i < n; ++i) {
                  loop_context->consume_work(1u);
                  auto & item = filtered_items.at(i);
                  destructuring_assign(var_names, loop_context, item);
                  loop.set("index", (int64_t) i + 1);
                  loop.set("index0", (int64_t) i);
                  loop.set("revindex", (int64_t) (n - i));
                  loop.set("revindex0", (int64_t) (n - i - 1));
                  loop.set("length", (int64_t) n);
                  loop.set("first", i == 0);
                  loop.set("last", i == (n - 1));
                  loop.set("previtem", i > 0 ? filtered_items.at(i - 1) : Value());
                  loop.set("nextitem", i < n - 1 ? filtered_items.at(i + 1) : Value());
                  try {
                      body->render(out, loop_context);
                  } catch (const LoopControlException & e) {
                      if (e.control_type == LoopControlType::Break) break;
                      if (e.control_type == LoopControlType::Continue) continue;
                  }
              }
          }
      };

      if (recursive) {
        loop_function = [alive, &visit](const std::shared_ptr<Context> &, ArgumentsValue & args) {
            if (!*alive) {
                throw std::runtime_error("loop() cannot be called after its for loop has ended");
            }
            if (args.args.size() != 1 || !args.kwargs.empty() || !args.args[0].is_array()) {
                throw std::runtime_error("loop() expects exactly 1 positional iterable argument");
            }
            auto & items = args.args[0];
            visit(items);
            return Value();
        };
      }

      visit(iterable_value);
  }
};

class MacroNode : public TemplateNode {
    std::shared_ptr<VariableExpr> name;
    Expression::Parameters params;
    std::shared_ptr<TemplateNode> body;
    std::unordered_map<std::string, size_t> named_param_positions;
public:
    MacroNode(const Location & loc, std::shared_ptr<VariableExpr> && n, Expression::Parameters && p, std::shared_ptr<TemplateNode> && b)
        : TemplateNode(loc), name(std::move(n)), params(std::move(p)), body(std::move(b)) {
        for (size_t i = 0; i < params.size(); ++i) {
          const auto & name = params[i].first;
          if (!name.empty()) {
            named_param_positions[name] = i;
          }
        }
    }
    void do_render(std::ostringstream &, const std::shared_ptr<Context> & macro_context) const override {
        if (!name) throw std::runtime_error("MacroNode.name is null");
        if (!body) throw std::runtime_error("MacroNode.body is null");
        std::weak_ptr<Context> weak_macro_ctx = macro_context;
        auto callable = Value::callable([this, weak_macro_ctx](const std::shared_ptr<Context> & context, ArgumentsValue & args) {
            static thread_local int macro_depth = 0;
            static constexpr int kMaxMacroDepth = 24;
            if (++macro_depth > kMaxMacroDepth) {
                --macro_depth;
                throw std::runtime_error("Macro recursion depth exceeded");
            }
            struct DepthPop { int & d; ~DepthPop() { --d; } } dp{macro_depth};
            auto parent_ctx = weak_macro_ctx.lock();
            auto call_context = Context::make(Value::object(), parent_ctx ? parent_ctx : context);
            call_context->consume_work(1u);
            std::vector<bool> param_set(params.size(), false);
            for (size_t i = 0, n = args.args.size(); i < n; i++) {
                auto & arg = args.args[i];
                if (i >= params.size()) throw std::runtime_error("Too many positional arguments for macro " + name->get_name());
                param_set[i] = true;
                auto & param_name = params[i].first;
                call_context->set(param_name, arg);
            }
            for (auto & [arg_name, value] : args.kwargs) {
                auto it = named_param_positions.find(arg_name);
                if (it == named_param_positions.end()) throw std::runtime_error("Unknown parameter name for macro " + name->get_name() + ": " + arg_name);

                call_context->set(arg_name, value);
                param_set[it->second] = true;
            }
            // Set default values for parameters that were not passed
            for (size_t i = 0, n = params.size(); i < n; i++) {
                if (!param_set[i] && params[i].second != nullptr) {
                    auto val = params[i].second->evaluate(context);
                    call_context->set(params[i].first, val);
                }
            }
            std::string rendered = body->render(call_context);
            if (rendered.size() > Value::kMaxStringBytes) {
                throw std::runtime_error("Macro rendered output exceeds maximum allowed size");
            }
            return rendered;
        });
        macro_context->set(name->get_name(), callable);
    }
};

class FilterNode : public TemplateNode {
    std::shared_ptr<Expression> filter;
    std::shared_ptr<TemplateNode> body;

public:
    FilterNode(const Location & loc, std::shared_ptr<Expression> && f, std::shared_ptr<TemplateNode> && b)
        : TemplateNode(loc), filter(std::move(f)), body(std::move(b)) {}

    void do_render(std::ostringstream & out, const std::shared_ptr<Context> & context) const override {
        if (!filter) throw std::runtime_error("FilterNode.filter is null");
        if (!body) throw std::runtime_error("FilterNode.body is null");
        auto filter_value = filter->evaluate(context);
        if (!filter_value.is_callable()) {
            throw std::runtime_error("Filter must be a callable: " + filter_value.dump());
        }
        std::string rendered_body = body->render(context);
        if (rendered_body.size() > Value::kMaxStringBytes) {
            throw std::runtime_error("Filter block body exceeds maximum allowed size");
        }

        ArgumentsValue filter_args = {{Value(std::move(rendered_body))}, {}};
        auto result = filter_value.call(context, filter_args);
        append_bounded(out, result.to_str());
    }
};

class SetNode : public TemplateNode {
    std::string ns;
    std::vector<std::string> var_names;
    std::shared_ptr<Expression> value;
public:
    SetNode(const Location & loc, const std::string & ns, const std::vector<std::string> & vns, std::shared_ptr<Expression> && v)
        : TemplateNode(loc), ns(ns), var_names(vns), value(std::move(v)) {}
    void do_render(std::ostringstream &, const std::shared_ptr<Context> & context) const override {
      if (!value) throw std::runtime_error("SetNode.value is null");
      if (!ns.empty()) {
        if (var_names.size() != 1) {
          throw std::runtime_error("Namespaced set only supports a single variable name");
        }
        auto & name = var_names[0];
        auto ns_value = context->get(ns);
        if (!ns_value.is_object()) throw std::runtime_error("Namespace '" + ns + "' is not an object");
        ns_value.set(name, this->value->evaluate(context));
      } else {
        auto val = value->evaluate(context);
        destructuring_assign(var_names, context, val);
      }
    }
};

class SetTemplateNode : public TemplateNode {
    std::string name;
    std::shared_ptr<TemplateNode> template_value;
public:
    SetTemplateNode(const Location & loc, const std::string & name, std::shared_ptr<TemplateNode> && tv)
        : TemplateNode(loc), name(name), template_value(std::move(tv)) {}
    void do_render(std::ostringstream &, const std::shared_ptr<Context> & context) const override {
      if (!template_value) throw std::runtime_error("SetTemplateNode.template_value is null");
      std::string rendered = template_value->render(context);
      if (rendered.size() > Value::kMaxStringBytes) {
        throw std::runtime_error("Set block output exceeds maximum allowed size");
      }
      Value value { std::move(rendered) };
      context->set(name, value);
    }
};

class IfExpr : public Expression {
    std::shared_ptr<Expression> condition;
    std::shared_ptr<Expression> then_expr;
    std::shared_ptr<Expression> else_expr;
public:
    IfExpr(const Location & loc, std::shared_ptr<Expression> && c, std::shared_ptr<Expression> && t, std::shared_ptr<Expression> && e)
        : Expression(loc, 1 + (std::max)({depth_of(c), depth_of(t), depth_of(e)})),
          condition(std::move(c)), then_expr(std::move(t)), else_expr(std::move(e)) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
      if (!condition) throw std::runtime_error("IfExpr.condition is null");
      if (!then_expr) throw std::runtime_error("IfExpr.then_expr is null");
      if (condition->evaluate(context).to_bool()) {
        return then_expr->evaluate(context);
      }
      if (else_expr) {
        return else_expr->evaluate(context);
      }
      return nullptr;
    }
};

class LiteralExpr : public Expression {
    Value value;
public:
    LiteralExpr(const Location & loc, const Value& v)
      : Expression(loc), value(v) {}
    Value do_evaluate(const std::shared_ptr<Context> &) const override { return value; }
};

class ArrayExpr : public Expression {
    std::vector<std::shared_ptr<Expression>> elements;
    static int max_elem_depth(const std::vector<std::shared_ptr<Expression>> & es) noexcept {
        int d = 0;
        for (const auto & e : es) d = (std::max)(d, depth_of(e));
        return d;
    }
public:
    ArrayExpr(const Location & loc, std::vector<std::shared_ptr<Expression>> && e)
      : Expression(loc, 1 + max_elem_depth(e)), elements(std::move(e)) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        auto result = Value::array();
        for (const auto& e : elements) {
            if (!e) throw std::runtime_error("Array element is null");
            result.push_back(e->evaluate(context));
        }
        return result;
    }
};

class DictExpr : public Expression {
    std::vector<std::pair<std::shared_ptr<Expression>, std::shared_ptr<Expression>>> elements;
    static int max_kv_depth(const std::vector<std::pair<std::shared_ptr<Expression>, std::shared_ptr<Expression>>> & es) noexcept {
        int d = 0;
        for (const auto & kv : es) d = (std::max)({d, depth_of(kv.first), depth_of(kv.second)});
        return d;
    }
public:
    DictExpr(const Location & loc, std::vector<std::pair<std::shared_ptr<Expression>, std::shared_ptr<Expression>>> && e)
      : Expression(loc, 1 + max_kv_depth(e)), elements(std::move(e)) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        auto result = Value::object();
        for (const auto& [key, value] : elements) {
            if (!key) throw std::runtime_error("Dict key is null");
            if (!value) throw std::runtime_error("Dict value is null");
            result.set(key->evaluate(context), value->evaluate(context));
        }
        return result;
    }
};

class SliceExpr : public Expression {
public:
    std::shared_ptr<Expression> start, end, step;
    SliceExpr(const Location & loc, std::shared_ptr<Expression> && s, std::shared_ptr<Expression> && e, std::shared_ptr<Expression> && st = nullptr)
      : Expression(loc, 1 + (std::max)({depth_of(s), depth_of(e), depth_of(st)})),
        start(std::move(s)), end(std::move(e)), step(std::move(st)) {}
    Value do_evaluate(const std::shared_ptr<Context> &) const override {
        throw std::runtime_error("SliceExpr not implemented");
    }
};

class SubscriptExpr : public Expression {
    std::shared_ptr<Expression> base;
    std::shared_ptr<Expression> index;
public:
    SubscriptExpr(const Location & loc, std::shared_ptr<Expression> && b, std::shared_ptr<Expression> && i)
        : Expression(loc, 1 + (std::max)(depth_of(b), depth_of(i))), base(std::move(b)), index(std::move(i)) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        if (!base) throw std::runtime_error("SubscriptExpr.base is null");
        if (!index) throw std::runtime_error("SubscriptExpr.index is null");
        auto target_value = base->evaluate(context);
        if (auto slice = dynamic_cast<SliceExpr*>(index.get())) {
          const int64_t ilen = static_cast<int64_t>(target_value.size());
          auto read_slice_i64 = [](const Value& v, const char* what) -> int64_t {
            if (!v.is_number_integer()) {
              throw std::runtime_error(std::string("slice ") + what + " must be an integer: " + v.dump());
            }
            if (v.is_number_unsigned()) {
              const uint64_t u = v.get<uint64_t>();
              const uint64_t kMax = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
              return u > kMax ? (std::numeric_limits<int64_t>::max)() : static_cast<int64_t>(u);
            }
            return v.get<int64_t>();
          };
          int64_t step = slice->step ? read_slice_i64(slice->step->evaluate(context), "step") : 1;
          if (!step) {
            throw std::runtime_error("slice step cannot be zero");
          }
          auto clamp_bound = [ilen, step](int64_t i) -> int64_t {
            if (i < 0) i += ilen;
            if (step > 0) {
              if (i < 0) i = 0;
              if (i > ilen) i = ilen;
            } else {
              if (i < -1) i = -1;
              if (i >= ilen) i = ilen - 1;
            }
            return i;
          };
          int64_t start = slice->start ? clamp_bound(read_slice_i64(slice->start->evaluate(context), "start")) : (step < 0 ? ilen - 1 : 0);
          int64_t end = slice->end ? clamp_bound(read_slice_i64(slice->end->evaluate(context), "end")) : (step < 0 ? -1 : ilen);
          if (target_value.is_string()) {
            std::string s = target_value.get<std::string>();

            std::string result;
            if (step == 1 && start < end) {
              result = s.substr(static_cast<size_t>(start), static_cast<size_t>(end - start));
            } else {
              for (int64_t i = start; step > 0 ? i < end : i > end; ) {
                result += s[static_cast<size_t>(i)];
                if (step > 0) {
                  if (static_cast<uint64_t>(end - i) <= static_cast<uint64_t>(step)) break;
                  i += step;
                } else {
                  if (static_cast<uint64_t>(i - end) <= (uint64_t{0} - static_cast<uint64_t>(step))) break;
                  i += step;
                }
              }
            }
            return result;

          } else if (target_value.is_array()) {
            auto result = Value::array();
            for (int64_t i = start; step > 0 ? i < end : i > end; ) {
              result.push_back(target_value.at(static_cast<size_t>(i)));
              if (step > 0) {
                if (static_cast<uint64_t>(end - i) <= static_cast<uint64_t>(step)) break;
                i += step;
              } else {
                if (static_cast<uint64_t>(i - end) <= (uint64_t{0} - static_cast<uint64_t>(step))) break;
                i += step;
              }
            }
            return result;
          } else {
            throw std::runtime_error(target_value.is_null() ? "Cannot subscript null" : "Subscripting only supported on arrays and strings");
          }
        } else {
          auto index_value = index->evaluate(context);
          if (target_value.is_null()) {
            if (auto t = dynamic_cast<VariableExpr*>(base.get())) {
              throw std::runtime_error("'" + t->get_name() + "' is " + (context->contains(t->get_name()) ? "null" : "not defined"));
            }
            throw std::runtime_error("Trying to access property '" +  index_value.dump() + "' on null!");
          }
          return target_value.get(index_value);
        }
    }
};

class UnaryOpExpr : public Expression {
public:
    enum class Op { Plus, Minus, LogicalNot, Expansion, ExpansionDict };
    std::shared_ptr<Expression> expr;
    Op op;
    UnaryOpExpr(const Location & loc, std::shared_ptr<Expression> && e, Op o)
      : Expression(loc, 1 + depth_of(e)), expr(std::move(e)), op(o) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        if (!expr) throw std::runtime_error("UnaryOpExpr.expr is null");
        auto e = expr->evaluate(context);
        switch (op) {
            case Op::Plus: return e;
            case Op::Minus: return -e;
            case Op::LogicalNot: return !e.to_bool();
            case Op::Expansion:
            case Op::ExpansionDict:
                throw std::runtime_error("Expansion operator is only supported in function calls and collections");

        }
        throw std::runtime_error("Unknown unary operator");
    }
};

static bool in(const Value & value, const Value & container) {
  return (((container.is_array() || container.is_object()) && container.contains(value)) ||
      (value.is_string() && container.is_string() &&
        container.to_str().find(value.to_str()) != std::string::npos));
}

class BinaryOpExpr : public Expression {
public:
    enum class Op { StrConcat, Add, Sub, Mul, MulMul, Div, DivDiv, Mod, Eq, Ne, Lt, Gt, Le, Ge, And, Or, In, NotIn, Is, IsNot };
private:
    std::shared_ptr<Expression> left;
    std::shared_ptr<Expression> right;
    Op op;
public:
    BinaryOpExpr(const Location & loc, std::shared_ptr<Expression> && l, std::shared_ptr<Expression> && r, Op o)
        : Expression(loc, 1 + (std::max)(depth_of(l), depth_of(r))), left(std::move(l)), right(std::move(r)), op(o) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        if (!left) throw std::runtime_error("BinaryOpExpr.left is null");
        if (!right) throw std::runtime_error("BinaryOpExpr.right is null");
        auto l = left->evaluate(context);

        auto do_eval = [this](const std::shared_ptr<Context> & ctx, const Value & lv) -> Value {
          if (op == Op::Is || op == Op::IsNot) {
            auto t = dynamic_cast<VariableExpr*>(right.get());
            if (!t) throw std::runtime_error("Right side of 'is' operator must be a variable");

            auto eval = [&]() {
              const auto & name = t->get_name();
              if (name == "none") return lv.is_null();
              if (name == "boolean") return lv.is_boolean();
              if (name == "integer") return lv.is_number_integer();
              if (name == "float") return lv.is_number_float();
              if (name == "number") return lv.is_number();
              if (name == "string") return lv.is_string();
              if (name == "mapping") return lv.is_object();
              if (name == "iterable") return lv.is_iterable();
              if (name == "sequence") return lv.is_array();
              if (name == "defined") return !lv.is_null();
              if (name == "undefined") return lv.is_null();  // VoltaXceed: Qwen3.8 template uses "is undefined" (third_party/minja/SOURCE.txt)
              if (name == "true") return lv.to_bool();
              if (name == "false") return !lv.to_bool();
              throw std::runtime_error("Unknown type for 'is' operator: " + name);
            };
            auto value = eval();
            return Value(op == Op::Is ? value : !value);
          }

          if (op == Op::And) {
            if (!lv.to_bool()) return Value(false);
            return right->evaluate(ctx).to_bool();
          } else if (op == Op::Or) {
            if (lv.to_bool()) return lv;
            return right->evaluate(ctx);
          }

          auto r = right->evaluate(ctx);
          switch (op) {
              case Op::StrConcat: {
                const std::string ls = lv.to_str();
                const std::string rs = r.to_str();
                if (ls.size() > Value::kMaxStringBytes || rs.size() > Value::kMaxStringBytes - ls.size()) {
                  throw std::runtime_error("String concatenation exceeds maximum allowed size");
                }
                return ls + rs;
              }
              case Op::Add:       return lv + r;
              case Op::Sub:       return lv - r;
              case Op::Mul:       return lv * r;
              case Op::Div:       return lv / r;
              case Op::MulMul:    return std::pow(lv.get<double>(), r.get<double>());
              case Op::DivDiv: {
                const int64_t a = lv.require_i64("Integer division operand");
                const int64_t b = r.require_i64("Integer division operand");
                if (b == 0) throw std::runtime_error("Division by zero");
                if (a == (std::numeric_limits<int64_t>::min)() && b == -1) throw std::runtime_error("Integer division overflow");
                return a / b;
              }
              case Op::Mod: {
                const int64_t a = lv.require_i64("Modulo operand");
                const int64_t b = r.require_i64("Modulo operand");
                if (b == 0) throw std::runtime_error("Modulo by zero");
                if (a == (std::numeric_limits<int64_t>::min)() && b == -1) return int64_t{0};
                return a % b;
              }
              case Op::Eq:        return lv == r;
              case Op::Ne:        return lv != r;
              case Op::Lt:        return lv < r;
              case Op::Gt:        return lv > r;
              case Op::Le:        return lv <= r;
              case Op::Ge:        return lv >= r;
              case Op::In:        return in(lv, r);
              case Op::NotIn:     return !in(lv, r);
              default:            break;
          }
          throw std::runtime_error("Unknown binary operator");
        };

        if (l.is_callable()) {
          if (l.call_chain_depth() >= Value::kMaxCallChainDepth) {
            throw std::runtime_error("Callable chain depth exceeded");
          }
          auto l_fn = l.callable_only();
          return Value::callable([l_fn, do_eval](const std::shared_ptr<Context> & call_ctx, ArgumentsValue & args) {
            auto ll = l_fn.call(call_ctx, args);
            return do_eval(call_ctx, ll);
          }, static_cast<uint16_t>(l.call_chain_depth() + 1));
        } else {
          return do_eval(context, l);
        }
    }
};

struct ArgumentsExpression {
    std::vector<std::shared_ptr<Expression>> args;
    std::vector<std::pair<std::string, std::shared_ptr<Expression>>> kwargs;

    int max_depth() const noexcept {
        int d = 0;
        for (const auto& arg : args) d = (std::max)(d, Expression::depth_of(arg));
        for (const auto& kv : kwargs) d = (std::max)(d, Expression::depth_of(kv.second));
        return d;
    }

    ArgumentsValue evaluate(const std::shared_ptr<Context> & context) const {
        ArgumentsValue vargs;
        for (const auto& arg : this->args) {
            if (auto un_expr = std::dynamic_pointer_cast<UnaryOpExpr>(arg)) {
                if (un_expr->op == UnaryOpExpr::Op::Expansion) {
                    auto array = un_expr->expr->evaluate(context);
                    if (!array.is_array()) {
                        throw std::runtime_error("Expansion operator only supported on arrays");
                    }
                    array.for_each([&](Value & value) {
                        if (vargs.args.size() >= Value::kMaxArrayItems) {
                            throw std::runtime_error("Argument list exceeds maximum allowed size");
                        }
                        vargs.args.push_back(value);
                    });
                    continue;
                } else if (un_expr->op == UnaryOpExpr::Op::ExpansionDict) {
                    auto dict = un_expr->expr->evaluate(context);
                    if (!dict.is_object()) {
                        throw std::runtime_error("ExpansionDict operator only supported on objects");
                    }
                    dict.for_each([&](const Value & key) {
                        if (vargs.kwargs.size() >= Value::kMaxArrayItems) {
                            throw std::runtime_error("Keyword argument list exceeds maximum allowed size");
                        }
                        vargs.kwargs.push_back({key.get<std::string>(), dict.at(key)});
                    });
                    continue;
                }
            }
            if (vargs.args.size() >= Value::kMaxArrayItems) {
                throw std::runtime_error("Argument list exceeds maximum allowed size");
            }
            vargs.args.push_back(arg->evaluate(context));
        }
        for (const auto& [name, value] : this->kwargs) {
            if (vargs.kwargs.size() >= Value::kMaxArrayItems) {
                throw std::runtime_error("Keyword argument list exceeds maximum allowed size");
            }
            vargs.kwargs.push_back({name, value->evaluate(context)});
        }
        return vargs;
    }
};

static std::string strip(const std::string & s, const std::string & chars = "", bool left = true, bool right = true) {
  auto charset = chars.empty() ? " \t\n\r" : chars;
  auto start = left ? s.find_first_not_of(charset) : 0;
  if (start == std::string::npos) return "";
  auto end = right ? s.find_last_not_of(charset) : s.size() - 1;
  return s.substr(start, end - start + 1);
}

static std::vector<std::string> split(const std::string & s, const std::string & sep, int64_t maxsplit = -1) {
  if (sep.empty()) throw std::runtime_error("empty separator");
  std::vector<std::string> result;
  if (maxsplit == 0) {
    result.push_back(s);
    return result;
  }
  size_t start = 0;
  size_t end = s.find(sep);
  int64_t splits = 0;
  while (end != std::string::npos && (maxsplit < 0 || splits < maxsplit)) {
    if (result.size() >= Value::kMaxArrayItems) {
      throw std::runtime_error("Array size exceeds maximum allowed size");
    }
    result.push_back(s.substr(start, end - start));
    start = end + sep.length();
    ++splits;
    if (maxsplit >= 0 && splits >= maxsplit) break;
    end = s.find(sep, start);
  }
  if (result.size() >= Value::kMaxArrayItems) {
    throw std::runtime_error("Array size exceeds maximum allowed size");
  }
  result.push_back(s.substr(start));
  return result;
}

static std::vector<std::string> split_whitespace(const std::string & s, int64_t maxsplit = -1) {
  std::vector<std::string> result;
  size_t i = 0;
  const size_t n = s.size();
  int64_t splits = 0;
  while (i < n) {
    while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i >= n) break;
    if (maxsplit >= 0 && splits >= maxsplit) {
      if (result.size() >= Value::kMaxArrayItems) {
        throw std::runtime_error("Array size exceeds maximum allowed size");
      }
      result.push_back(s.substr(i));
      return result;
    }
    const size_t start = i;
    while (i < n && !std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (result.size() >= Value::kMaxArrayItems) {
      throw std::runtime_error("Array size exceeds maximum allowed size");
    }
    result.push_back(s.substr(start, i - start));
    ++splits;
  }
  return result;
}

static std::string capitalize(const std::string & s) {
  if (s.empty()) return s;
  auto result = s;
  result[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(result[0])));
  return result;
}

static std::string html_escape(const std::string & s) {
  if (s.size() > Value::kMaxStringBytes) {
    throw std::runtime_error("HTML escape input exceeds maximum allowed size");
  }
  std::string result;
  result.reserve(s.size());
  auto append_lit = [&](const char* lit, size_t n) {
    if (n > Value::kMaxStringBytes - result.size()) {
      throw std::runtime_error("HTML escape output exceeds maximum allowed size");
    }
    result.append(lit, n);
  };
  for (const auto & c : s) {
    switch (c) {
      case '&': append_lit("&amp;", 5); break;
      case '<': append_lit("&lt;", 4); break;
      case '>': append_lit("&gt;", 4); break;
      case '"': append_lit("&#34;", 5); break;
      case '\'': append_lit("&apos;", 6); break;
      default:
        if (result.size() >= Value::kMaxStringBytes) {
          throw std::runtime_error("HTML escape output exceeds maximum allowed size");
        }
        result += c;
        break;
    }
  }
  return result;
}

class MethodCallExpr : public Expression {
    std::shared_ptr<Expression> object;
    std::shared_ptr<VariableExpr> method;
    ArgumentsExpression args;
public:
    MethodCallExpr(const Location & loc, std::shared_ptr<Expression> && obj, std::shared_ptr<VariableExpr> && m, ArgumentsExpression && a)
        : Expression(loc, 1 + (std::max)(depth_of(obj), a.max_depth())), object(std::move(obj)), method(std::move(m)), args(std::move(a)) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        if (!object) throw std::runtime_error("MethodCallExpr.object is null");
        if (!method) throw std::runtime_error("MethodCallExpr.method is null");
        auto obj = object->evaluate(context);
        auto vargs = args.evaluate(context);
        if (obj.is_null()) {
          throw std::runtime_error("Trying to call method '" + method->get_name() + "' on null");
        }
        if (obj.is_array()) {
          if (method->get_name() == "append") {
              vargs.expectArgs("append method", {1, 1}, {0, 0});
              obj.push_back(vargs.args[0]);
              return Value();
          } else if (method->get_name() == "pop") {
              vargs.expectArgs("pop method", {0, 1}, {0, 0});
              return obj.pop(vargs.args.empty() ? Value() : vargs.args[0]);
          } else if (method->get_name() == "insert") {
              vargs.expectArgs("insert method", {2, 2}, {0, 0});
              const auto & idx_arg = vargs.args[0];
              if (!idx_arg.is_number_integer()) {
                throw std::runtime_error("insert index must be an integer: " + idx_arg.dump());
              }
              size_t uindex = 0;
              if (idx_arg.is_number_unsigned()) {
                const uint64_t u = idx_arg.get<uint64_t>();
                if (u > obj.size()) throw std::runtime_error("Index out of range for insert method");
                uindex = static_cast<size_t>(u);
              } else {
                const int64_t index = idx_arg.get<int64_t>();
                if (index < 0 || static_cast<uint64_t>(index) > obj.size()) {
                  throw std::runtime_error("Index out of range for insert method");
                }
                uindex = static_cast<size_t>(index);
              }
              obj.insert(uindex, vargs.args[1]);
              return Value();
          }
        } else if (obj.is_object()) {
          if (method->get_name() == "items") {
            vargs.expectArgs("items method", {0, 0}, {0, 0});
            auto result = Value::array();
            for (const auto& key : obj.keys()) {
              result.push_back(Value::array({key, obj.at(key)}));
            }
            return result;
          } else if (method->get_name() == "pop") {
            vargs.expectArgs("pop method", {1, 1}, {0, 0});
            return obj.pop(vargs.args[0]);
          } else if (method->get_name() == "keys") {
            vargs.expectArgs("keys method", {0, 0}, {0, 0});
            auto result = Value::array();
            for (const auto& key : obj.keys()) {
              result.push_back(Value(key));
            }
            return result;
          } else if (method->get_name() == "get") {
            vargs.expectArgs("get method", {1, 2}, {0, 0});
            auto key = vargs.args[0];
            if (vargs.args.size() == 1) {
              return obj.contains(key) ? obj.at(key) : Value();
            } else {
              return obj.contains(key) ? obj.at(key) : vargs.args[1];
            }
          } else if (obj.contains(method->get_name())) {
            auto callable = obj.at(method->get_name());
            if (!callable.is_callable()) {
              throw std::runtime_error("Property '" + method->get_name() + "' is not callable");
            }
            return callable.call(context, vargs);
          }
        } else if (obj.is_string()) {
          auto str = obj.get<std::string>();
          if (method->get_name() == "strip") {
            vargs.expectArgs("strip method", {0, 1}, {0, 0});
            auto chars = vargs.args.empty() ? "" : vargs.args[0].get<std::string>();
            return Value(strip(str, chars));
          } else if (method->get_name() == "lstrip") {
            vargs.expectArgs("lstrip method", {0, 1}, {0, 0});
            auto chars = vargs.args.empty() ? "" : vargs.args[0].get<std::string>();
            return Value(strip(str, chars, /* left= */ true, /* right= */ false));
          } else if (method->get_name() == "rstrip") {
            vargs.expectArgs("rstrip method", {0, 1}, {0, 0});
            auto chars = vargs.args.empty() ? "" : vargs.args[0].get<std::string>();
            return Value(strip(str, chars, /* left= */ false, /* right= */ true));
          } else if (method->get_name() == "split") {
            vargs.expectArgs("split method", {0, 2}, {0, 2});
            Value sep_val;
            bool has_sep = false;
            int64_t maxsplit = -1;
            bool has_maxsplit = false;
            if (!vargs.args.empty()) {
              sep_val = vargs.args[0];
              has_sep = true;
            }
            if (vargs.args.size() >= 2) {
              maxsplit = vargs.args[1].require_i64("split() maxsplit");
              has_maxsplit = true;
            }
            for (const auto & [k, v] : vargs.kwargs) {
              if (k == "sep") {
                if (has_sep) throw std::runtime_error("split() got multiple values for argument 'sep'");
                sep_val = v;
                has_sep = true;
              } else if (k == "maxsplit") {
                if (has_maxsplit) throw std::runtime_error("split() got multiple values for argument 'maxsplit'");
                maxsplit = v.require_i64("split() maxsplit");
                has_maxsplit = true;
              } else {
                throw std::runtime_error("split() got an unexpected keyword argument '" + k + "'");
              }
            }
            const auto parts = (!has_sep || sep_val.is_null())
                                   ? split_whitespace(str, maxsplit)
                                   : split(str, sep_val.get<std::string>(), maxsplit);
            Value result = Value::array();
            for (const auto& part : parts) {
              result.push_back(Value(part));
            }
            return result;
          } else if (method->get_name() == "capitalize") {
            vargs.expectArgs("capitalize method", {0, 0}, {0, 0});
            return Value(capitalize(str));
          } else if (method->get_name() == "upper") {
            vargs.expectArgs("upper method", {0, 0}, {0, 0});
            auto result = str;
            std::transform(result.begin(), result.end(), result.begin(),
                           [](char c) { return static_cast<char>(std::toupper(static_cast<unsigned char>(c))); });
            return Value(result);
          } else if (method->get_name() == "lower") {
            vargs.expectArgs("lower method", {0, 0}, {0, 0});
            auto result = str;
            std::transform(result.begin(), result.end(), result.begin(),
                           [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); });
            return Value(result);
          } else if (method->get_name() == "endswith") {
            vargs.expectArgs("endswith method", {1, 1}, {0, 0});
            auto suffix = vargs.args[0].get<std::string>();
            return suffix.length() <= str.length() && std::equal(suffix.rbegin(), suffix.rend(), str.rbegin());
          } else if (method->get_name() == "startswith") {
            vargs.expectArgs("startswith method", {1, 1}, {0, 0});
            auto prefix = vargs.args[0].get<std::string>();
            return prefix.length() <= str.length() && std::equal(prefix.begin(), prefix.end(), str.begin());
          } else if (method->get_name() == "title") {
            vargs.expectArgs("title method", {0, 0}, {0, 0});
            auto res = str;
            for (size_t i = 0, n = res.size(); i < n; ++i) {
              if (i == 0 || std::isspace(static_cast<unsigned char>(res[i - 1])))
                res[i] = static_cast<char>(std::toupper(static_cast<unsigned char>(res[i])));
              else
                res[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(res[i])));
            }
            return res;
          } else if (method->get_name() == "replace") {
            vargs.expectArgs("replace method", {2, 3}, {0, 0});
            auto before = vargs.args[0].get<std::string>();
            auto after = vargs.args[1].get<std::string>();
            int64_t count = static_cast<int64_t>(str.length() + 1);
            if (vargs.args.size() == 3) {
              const auto & cnt_arg = vargs.args[2];
              if (!cnt_arg.is_number_integer()) {
                throw std::runtime_error("replace count must be an integer: " + cnt_arg.dump());
              }
              if (cnt_arg.is_number_unsigned()) {
                const uint64_t u = cnt_arg.get<uint64_t>();
                const uint64_t cap = static_cast<uint64_t>(str.length() + 1);
                count = static_cast<int64_t>(u > cap ? cap : u);
              } else {
                count = cnt_arg.get<int64_t>();
              }
            }
            if (count < 0) count = static_cast<int64_t>(str.length() + 1);
            constexpr size_t kMaxStringBytes = 16u * 1024u * 1024u;
            if (before.empty()) {
              const size_t n_ins = std::min<size_t>(static_cast<size_t>(count), str.size() + 1);
              if (str.size() > kMaxStringBytes ||
                  (after.size() > 0 && n_ins > (kMaxStringBytes - str.size()) / after.size())) {
                throw std::runtime_error("String replace exceeds maximum allowed size");
              }
              std::string out_s;
              out_s.reserve(str.size() + after.size() * n_ins);
              size_t rem = n_ins;
              for (size_t i = 0; i < str.size(); ++i) {
                if (rem > 0) { out_s += after; --rem; }
                out_s += str[i];
              }
              if (rem > 0) out_s += after;
              return out_s;
            }
            if (str.size() > kMaxStringBytes) {
              throw std::runtime_error("String replace exceeds maximum allowed size");
            }
            std::string out_s;
            size_t pos = 0;
            while (count > 0) {
              const size_t found = str.find(before, pos);
              if (found == std::string::npos) break;
              const size_t seg = found - pos;
              if (seg > kMaxStringBytes - out_s.size() ||
                  after.size() > kMaxStringBytes - out_s.size() - seg) {
                throw std::runtime_error("String replace exceeds maximum allowed size");
              }
              out_s.append(str, pos, seg);
              out_s.append(after);
              pos = found + before.size();
              --count;
            }
            const size_t tail = str.size() - pos;
            if (tail > kMaxStringBytes - out_s.size()) {
              throw std::runtime_error("String replace exceeds maximum allowed size");
            }
            out_s.append(str, pos, tail);
            return out_s;
          }
        }
        throw std::runtime_error("Unknown method: " + method->get_name());
    }
};

class CallExpr : public Expression {
public:
    std::shared_ptr<Expression> object;
    ArgumentsExpression args;
    CallExpr(const Location & loc, std::shared_ptr<Expression> && obj, ArgumentsExpression && a)
        : Expression(loc, 1 + (std::max)(depth_of(obj), a.max_depth())), object(std::move(obj)), args(std::move(a)) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        if (!object) throw std::runtime_error("CallExpr.object is null");
        auto obj = object->evaluate(context);
        if (!obj.is_callable()) {
          throw std::runtime_error("Object is not callable: " + obj.dump(2));
        }
        auto vargs = args.evaluate(context);
        return obj.call(context, vargs);
    }
};

class FilterExpr : public Expression {
    std::vector<std::shared_ptr<Expression>> parts;
    static int max_part_depth(const std::vector<std::shared_ptr<Expression>> & ps) noexcept {
        int d = 0;
        for (const auto & p : ps) d = (std::max)(d, depth_of(p));
        return d;
    }
public:
    FilterExpr(const Location & loc, std::vector<std::shared_ptr<Expression>> && p)
      : Expression(loc, 1 + max_part_depth(p)), parts(std::move(p)) {}
    Value do_evaluate(const std::shared_ptr<Context> & context) const override {
        Value result;
        bool first = true;
        for (const auto& part : parts) {
          if (!part) throw std::runtime_error("FilterExpr.part is null");
          if (first) {
            first = false;
            result = part->evaluate(context);
          } else {
            if (auto ce = dynamic_cast<CallExpr*>(part.get())) {
              auto target = ce->object->evaluate(context);
              ArgumentsValue args = ce->args.evaluate(context);
              args.args.insert(args.args.begin(), result);
              result = target.call(context, args);
            } else {
              auto callable = part->evaluate(context);
              ArgumentsValue args;
              args.args.insert(args.args.begin(), result);
              result = callable.call(context, args);
            }
          }
        }
        return result;
    }

    void prepend(std::shared_ptr<Expression> && e) {
        ast_depth = check_ast_depth((std::max)(ast_depth, 1 + depth_of(e)));
        parts.insert(parts.begin(), std::move(e));
    }
};

class Parser {
private:
    using CharIterator = std::string::const_iterator;

    std::shared_ptr<std::string> template_str;
    CharIterator start, end, it;
    Options options;
    mutable int parse_depth = 0;
    static constexpr int kMaxParseDepth = 48;

    struct ParseDepthGuard {
      int & d;
      explicit ParseDepthGuard(int & v) : d(v) {
        if (++d > kMaxParseDepth) {
          --d;
          throw std::runtime_error("Template nesting depth exceeded");
        }
      }
      ~ParseDepthGuard() { --d; }
    };
    struct ChainDepthGuard {
      int & d;
      int added = 0;
      explicit ChainDepthGuard(int & v) : d(v) {}
      void step() {
        if (++d > kMaxParseDepth) {
          --d;
          throw std::runtime_error("Template nesting depth exceeded");
        }
        ++added;
      }
      ~ChainDepthGuard() { d -= added; }
    };

    Parser(const std::shared_ptr<std::string>& template_str, const Options & options) : template_str(template_str), options(options) {
      if (!template_str) throw std::runtime_error("Template string is null");
      start = it = this->template_str->begin();
      end = this->template_str->end();
    }

    bool consumeSpaces(SpaceHandling space_handling = SpaceHandling::Strip) {
      if (space_handling == SpaceHandling::Strip) {
        while (it != end && std::isspace(static_cast<unsigned char>(*it))) ++it;
      }
      return true;
    }

    std::unique_ptr<std::string> parseString() {
      auto doParse = [&](char quote) -> std::unique_ptr<std::string> {
        if (it == end || *it != quote) return nullptr;
        std::string result;
        bool escape = false;
        for (++it; it != end; ++it) {
          if (escape) {
            escape = false;
            switch (*it) {
              case 'n': result += '\n'; break;
              case 'r': result += '\r'; break;
              case 't': result += '\t'; break;
              case 'b': result += '\b'; break;
              case 'f': result += '\f'; break;
              case '\\': result += '\\'; break;
              default:
                if (*it == quote) {
                  result += quote;
                } else {
                  result += *it;
                }
                break;
            }
          } else if (*it == '\\') {
            escape = true;
          } else if (*it == quote) {
              ++it;
            return std::make_unique<std::string>(std::move(result));
          } else {
            result += *it;
          }
        }
        return nullptr;
      };

      consumeSpaces();
      if (it == end) return nullptr;
      if (*it == '"') return doParse('"');
      if (*it == '\'') return doParse('\'');
      return nullptr;
    }

    json parseNumber(CharIterator& it, const CharIterator& end) {
        auto before = it;
        consumeSpaces();
        auto start = it;
        bool hasDecimal = false;
        bool hasExponent = false;

        if (it != end && (*it == '-' || *it == '+')) ++it;

        while (it != end) {
          if (std::isdigit(static_cast<unsigned char>(*it))) {
            ++it;
          } else if (*it == '.') {
            if (hasDecimal) throw std::runtime_error("Multiple decimal points");
            hasDecimal = true;
            ++it;
          } else if (it != start && (*it == 'e' || *it == 'E')) {
            if (hasExponent) throw std::runtime_error("Multiple exponents");
            hasExponent = true;
            ++it;
            if (it != end && (*it == '-' || *it == '+')) ++it;
          } else {
            break;
          }
        }
        if (start == it) {
          it = before;
          return json(); // No valid characters found
        }

        std::string str(start, it);
        try {
          return json::parse(str);
        } catch (json::parse_error& e) {
          throw std::runtime_error("Failed to parse number: '" + str + "' (" + std::string(e.what()) + ")");
          return json();
        }
    }

    /** integer, float, bool, string */
    std::shared_ptr<Value> parseConstant() {
      auto start = it;
      consumeSpaces();
      if (it == end) return nullptr;
      if (*it == '"' || *it == '\'') {
        auto str = parseString();
        if (str) return std::make_shared<Value>(*str);
      }
      static std::regex prim_tok(R"(true\b|True\b|false\b|False\b|None\b)");
      auto token = consumeToken(prim_tok);
      if (!token.empty()) {
        if (token == "true" || token == "True") return std::make_shared<Value>(true);
        if (token == "false" || token == "False") return std::make_shared<Value>(false);
        if (token == "None") return std::make_shared<Value>(nullptr);
        throw std::runtime_error("Unknown constant token: " + token);
      }

      auto number = parseNumber(it, end);
      if (!number.is_null()) return std::make_shared<Value>(number);

      it = start;
      return nullptr;
    }

    class expression_parsing_error : public std::runtime_error {
        const CharIterator it;
      public:
        expression_parsing_error(const std::string & message, const CharIterator & it)
            : std::runtime_error(message), it(it) {}
        size_t get_pos(const CharIterator & begin) const {
            return std::distance(begin, it);
      }
    };

    bool peekSymbols(const std::vector<std::string> & symbols) const {
        for (const auto & symbol : symbols) {
            if (std::distance(it, end) >= (int64_t) symbol.size() && std::string(it, it + symbol.size()) == symbol) {
                return true;
            }
        }
        return false;
    }

    std::vector<std::string> consumeTokenGroups(const std::regex & regex, SpaceHandling space_handling = SpaceHandling::Strip) {
        auto start = it;
        consumeSpaces(space_handling);
        std::smatch match;
        if (std::regex_search(it, end, match, regex, std::regex_constants::match_continuous) && match.position() == 0) {
            it += match[0].length();
            std::vector<std::string> ret;
            for (size_t i = 0, n = match.size(); i < n; ++i) {
                ret.push_back(match[i].str());
            }
            return ret;
        }
        it = start;
        return {};
    }
    std::string consumeToken(const std::regex & regex, SpaceHandling space_handling = SpaceHandling::Strip) {
        auto start = it;
        consumeSpaces(space_handling);
        std::smatch match;
        if (std::regex_search(it, end, match, regex, std::regex_constants::match_continuous) && match.position() == 0) {
            it += match[0].length();
            return match[0].str();
        }
        it = start;
        return "";
    }

    std::string consumeToken(const std::string & token, SpaceHandling space_handling = SpaceHandling::Strip) {
        auto start = it;
        consumeSpaces(space_handling);
        if (std::distance(it, end) >= (int64_t) token.size() && std::string(it, it + token.size()) == token) {
            it += token.size();
            return token;
        }
        it = start;
        return "";
    }

    std::shared_ptr<Expression> parseExpression(bool allow_if_expr = true) {
        ParseDepthGuard pdg(parse_depth);
        auto left = parseLogicalOr();
        if (it == end) return left;

        if (!allow_if_expr) return left;

        static std::regex if_tok(R"(if\b)");
        if (consumeToken(if_tok).empty()) {
          return left;
        }

        auto location = get_location();
        auto [condition, else_expr] = parseIfExpression();
        return std::make_shared<IfExpr>(location, std::move(condition), std::move(left), std::move(else_expr));
    }

    Location get_location() const {
        return {template_str, (size_t) std::distance(start, it)};
    }

    std::pair<std::shared_ptr<Expression>, std::shared_ptr<Expression>> parseIfExpression() {
        auto condition = parseLogicalOr();
        if (!condition) throw std::runtime_error("Expected condition expression");

        static std::regex else_tok(R"(else\b)");
        std::shared_ptr<Expression> else_expr;
        if (!consumeToken(else_tok).empty()) {
          else_expr = parseExpression();
          if (!else_expr) throw std::runtime_error("Expected 'else' expression");
        }
        return std::pair(std::move(condition), std::move(else_expr));
    }

    std::shared_ptr<Expression> parseLogicalOr() {
        auto left = parseLogicalAnd();
        if (!left) throw std::runtime_error("Expected left side of 'logical or' expression");

        static std::regex or_tok(R"(or\b)");
        auto location = get_location();
        ChainDepthGuard cdg(parse_depth);
        while (!consumeToken(or_tok).empty()) {
            cdg.step();
            auto right = parseLogicalAnd();
            if (!right) throw std::runtime_error("Expected right side of 'or' expression");
            left = std::make_shared<BinaryOpExpr>(location, std::move(left), std::move(right), BinaryOpExpr::Op::Or);
        }
        return left;
    }

    std::shared_ptr<Expression> parseLogicalNot() {
        static std::regex not_tok(R"(not\b)");
        auto location = get_location();

        if (!consumeToken(not_tok).empty()) {
          ParseDepthGuard pdg(parse_depth);
          auto sub = parseLogicalNot();
          if (!sub) throw std::runtime_error("Expected expression after 'not' keyword");
          return std::make_shared<UnaryOpExpr>(location, std::move(sub), UnaryOpExpr::Op::LogicalNot);
        }
        return parseLogicalCompare();
    }

    std::shared_ptr<Expression> parseLogicalAnd() {
        auto left = parseLogicalNot();
        if (!left) throw std::runtime_error("Expected left side of 'logical and' expression");

        static std::regex and_tok(R"(and\b)");
        auto location = get_location();
        ChainDepthGuard cdg(parse_depth);
        while (!consumeToken(and_tok).empty()) {
            cdg.step();
            auto right = parseLogicalNot();
            if (!right) throw std::runtime_error("Expected right side of 'and' expression");
            left = std::make_shared<BinaryOpExpr>(location, std::move(left), std::move(right), BinaryOpExpr::Op::And);
        }
        return left;
    }

    std::shared_ptr<Expression> parseLogicalCompare() {
        auto left = parseStringConcat();
        if (!left) throw std::runtime_error("Expected left side of 'logical compare' expression");

        static std::regex compare_tok(R"(==|!=|<=?|>=?|in\b|is\b|not\b)");
        static std::regex not_tok(R"(not\b)");
        static std::regex in_tok(R"(in\b)");
        std::string op_str;
        ChainDepthGuard cdg(parse_depth);
        for (;;) {
            auto saved_it = it;
            op_str = consumeToken(compare_tok);
            if (op_str.empty()) break;
            if (op_str == "not") {
              if (consumeToken(in_tok).empty()) {
                it = saved_it;
                break;
              }
              op_str = "not in";
            }
            cdg.step();
            auto location = get_location();
            if (op_str == "is") {
              auto negated = !consumeToken(not_tok).empty();

              auto identifier = parseIdentifier();
              if (!identifier) throw std::runtime_error("Expected identifier after 'is' keyword");

              return std::make_shared<BinaryOpExpr>(
                  left->location,
                  std::move(left), std::move(identifier),
                  negated ? BinaryOpExpr::Op::IsNot : BinaryOpExpr::Op::Is);
            }
            auto right = parseStringConcat();
            if (!right) throw std::runtime_error("Expected right side of 'logical compare' expression");
            BinaryOpExpr::Op op;
            if (op_str == "==") op = BinaryOpExpr::Op::Eq;
            else if (op_str == "!=") op = BinaryOpExpr::Op::Ne;
            else if (op_str == "<") op = BinaryOpExpr::Op::Lt;
            else if (op_str == ">") op = BinaryOpExpr::Op::Gt;
            else if (op_str == "<=") op = BinaryOpExpr::Op::Le;
            else if (op_str == ">=") op = BinaryOpExpr::Op::Ge;
            else if (op_str == "in") op = BinaryOpExpr::Op::In;
            else if (op_str.substr(0, 3) == "not") op = BinaryOpExpr::Op::NotIn;
            else throw std::runtime_error("Unknown comparison operator: " + op_str);
            left = std::make_shared<BinaryOpExpr>(get_location(), std::move(left), std::move(right), op);
        }
        return left;
    }

    Expression::Parameters parseParameters() {
        consumeSpaces();
        if (consumeToken("(").empty()) throw std::runtime_error("Expected opening parenthesis in param list");

        Expression::Parameters result;

        while (it != end) {
            if (!consumeToken(")").empty()) {
                return result;
            }
            auto expr = parseExpression();
            if (!expr) throw std::runtime_error("Expected expression in call args");

            if (auto ident = dynamic_cast<VariableExpr*>(expr.get())) {
                if (!consumeToken("=").empty()) {
                    auto value = parseExpression();
                    if (!value) throw std::runtime_error("Expected expression in for named arg");
                    result.emplace_back(ident->get_name(), std::move(value));
                } else {
                    result.emplace_back(ident->get_name(), nullptr);
                }
            } else {
                result.emplace_back(std::string(), std::move(expr));
            }
            if (consumeToken(",").empty()) {
              if (consumeToken(")").empty()) {
                throw std::runtime_error("Expected closing parenthesis in call args");
              }
              return result;
            }
        }
        throw std::runtime_error("Expected closing parenthesis in call args");
    }

    ArgumentsExpression parseCallArgs() {
        consumeSpaces();
        if (consumeToken("(").empty()) throw std::runtime_error("Expected opening parenthesis in call args");

        ArgumentsExpression result;

        while (it != end) {
            if (!consumeToken(")").empty()) {
                return result;
            }
            auto expr = parseExpression();
            if (!expr) throw std::runtime_error("Expected expression in call args");

            if (auto ident = dynamic_cast<VariableExpr*>(expr.get())) {
                if (!consumeToken("=").empty()) {
                    auto value = parseExpression();
                    if (!value) throw std::runtime_error("Expected expression in for named arg");
                    result.kwargs.emplace_back(ident->get_name(), std::move(value));
                } else {
                    result.args.emplace_back(std::move(expr));
                }
            } else {
                result.args.emplace_back(std::move(expr));
            }
            if (consumeToken(",").empty()) {
              if (consumeToken(")").empty()) {
                throw std::runtime_error("Expected closing parenthesis in call args");
              }
              return result;
            }
        }
        throw std::runtime_error("Expected closing parenthesis in call args");
    }

    std::shared_ptr<VariableExpr> parseIdentifier() {
        auto saved = it;
        consumeSpaces();
        auto location = get_location();
        if (it == end || !(std::isalpha(static_cast<unsigned char>(*it)) || *it == '_')) {
            it = saved;
            return nullptr;
        }
        auto ident_start = it;
        ++it;
        while (it != end && (std::isalnum(static_cast<unsigned char>(*it)) || *it == '_')) ++it;
        std::string ident(ident_start, it);
        if (ident == "not" || ident == "is" || ident == "and" || ident == "or" || ident == "del") {
            it = saved;
            return nullptr;
        }
        return std::make_shared<VariableExpr>(location, ident);
    }

    std::shared_ptr<Expression> parseStringConcat() {
        auto left = parseMathPow();
        if (!left) throw std::runtime_error("Expected left side of 'string concat' expression");

        static std::regex concat_tok(R"(~(?!\}))");
        if (!consumeToken(concat_tok).empty()) {
            ParseDepthGuard pdg(parse_depth);
            auto right = parseLogicalAnd();
            if (!right) throw std::runtime_error("Expected right side of 'string concat' expression");
            left = std::make_shared<BinaryOpExpr>(get_location(), std::move(left), std::move(right), BinaryOpExpr::Op::StrConcat);
        }
        return left;
    }

    std::shared_ptr<Expression> parseMathPow() {
        auto left = parseMathPlusMinus();
        if (!left) throw std::runtime_error("Expected left side of 'math pow' expression");

        ChainDepthGuard cdg(parse_depth);
        while (!consumeToken("**").empty()) {
            cdg.step();
            auto right = parseMathPlusMinus();
            if (!right) throw std::runtime_error("Expected right side of 'math pow' expression");
            left = std::make_shared<BinaryOpExpr>(get_location(), std::move(left), std::move(right), BinaryOpExpr::Op::MulMul);
        }
        return left;
    }

    std::shared_ptr<Expression> parseMathPlusMinus() {
        static std::regex plus_minus_tok(R"(\+|-(?![}%#]\}))");

        auto left = parseMathMulDiv();
        if (!left) throw std::runtime_error("Expected left side of 'math plus/minus' expression");
        std::string op_str;
        ChainDepthGuard cdg(parse_depth);
        while (!(op_str = consumeToken(plus_minus_tok)).empty()) {
            cdg.step();
            auto right = parseMathMulDiv();
            if (!right) throw std::runtime_error("Expected right side of 'math plus/minus' expression");
            auto op = op_str == "+" ? BinaryOpExpr::Op::Add : BinaryOpExpr::Op::Sub;
            left = std::make_shared<BinaryOpExpr>(get_location(), std::move(left), std::move(right), op);
        }
        return left;
    }

    std::shared_ptr<Expression> parseMathMulDiv() {
        auto left = parseMathUnaryPlusMinus();
        if (!left) throw std::runtime_error("Expected left side of 'math mul/div' expression");

        static std::regex mul_div_tok(R"(\*\*?|//?|%(?!\}))");
        std::string op_str;
        ChainDepthGuard cdg(parse_depth);
        while (!(op_str = consumeToken(mul_div_tok)).empty()) {
            cdg.step();
            auto right = parseMathUnaryPlusMinus();
            if (!right) throw std::runtime_error("Expected right side of 'math mul/div' expression");
            auto op = op_str == "*" ? BinaryOpExpr::Op::Mul
                : op_str == "**" ? BinaryOpExpr::Op::MulMul
                : op_str == "/" ? BinaryOpExpr::Op::Div
                : op_str == "//" ? BinaryOpExpr::Op::DivDiv
                : BinaryOpExpr::Op::Mod;
            left = std::make_shared<BinaryOpExpr>(get_location(), std::move(left), std::move(right), op);
        }

        if (!consumeToken("|").empty()) {
            ParseDepthGuard pdg(parse_depth);
            auto expr = parseMathMulDiv();
            if (auto filter = dynamic_cast<FilterExpr*>(expr.get())) {
                filter->prepend(std::move(left));
                return expr;
            } else {
                std::vector<std::shared_ptr<Expression>> parts;
                parts.emplace_back(std::move(left));
                parts.emplace_back(std::move(expr));
                return std::make_shared<FilterExpr>(get_location(), std::move(parts));
            }
        }
        return left;
    }

    std::shared_ptr<Expression> call_func(const std::string & name, ArgumentsExpression && args) const {
        return std::make_shared<CallExpr>(get_location(), std::make_shared<VariableExpr>(get_location(), name), std::move(args));
    }

    std::shared_ptr<Expression> parseMathUnaryPlusMinus() {
        static std::regex unary_plus_minus_tok(R"(\+|-(?![}%#]\}))");
        auto op_str = consumeToken(unary_plus_minus_tok);
        auto expr = parseExpansion();
        if (!expr) throw std::runtime_error("Expected expr of 'unary plus/minus/expansion' expression");

        if (!op_str.empty()) {
            auto op = op_str == "+" ? UnaryOpExpr::Op::Plus : UnaryOpExpr::Op::Minus;
            return std::make_shared<UnaryOpExpr>(get_location(), std::move(expr), op);
        }
        return expr;
    }

    std::shared_ptr<Expression> parseExpansion() {
      static std::regex expansion_tok(R"(\*\*?)");
      auto op_str = consumeToken(expansion_tok);
      auto expr = parseValueExpression();
      if (op_str.empty()) return expr;
      if (!expr) throw std::runtime_error("Expected expr of 'expansion' expression");
      return std::make_shared<UnaryOpExpr>(get_location(), std::move(expr), op_str == "*" ? UnaryOpExpr::Op::Expansion : UnaryOpExpr::Op::ExpansionDict);
    }

    std::shared_ptr<Expression> parseValueExpression() {
      auto parseValue = [&]() -> std::shared_ptr<Expression> {
        auto location = get_location();
        auto constant = parseConstant();
        if (constant) return std::make_shared<LiteralExpr>(location, *constant);

        static std::regex null_regex(R"(null\b)");
        if (!consumeToken(null_regex).empty()) return std::make_shared<LiteralExpr>(location, Value());

        auto identifier = parseIdentifier();
        if (identifier) return identifier;

        auto braced = parseBracedExpressionOrArray();
        if (braced) return braced;

        auto array = parseArray();
        if (array) return array;

        auto dictionary = parseDictionary();
        if (dictionary) return dictionary;

        throw std::runtime_error("Expected value expression");
      };

      auto value = parseValue();

      ChainDepthGuard cdg(parse_depth);
      while (it != end && consumeSpaces() && peekSymbols({ "[", "." })) {
        cdg.step();
        if (!consumeToken("[").empty()) {
          std::shared_ptr<Expression> index;
          auto slice_loc = get_location();
          std::shared_ptr<Expression> start, end, step;
          bool has_first_colon = false, has_second_colon = false;

          if (!peekSymbols({ ":" })) {
            start = parseExpression();
          }

          if (!consumeToken(":").empty()) {
            has_first_colon = true;
            if (!peekSymbols({ ":", "]" })) {
              end = parseExpression();
            }
            if (!consumeToken(":").empty()) {
              has_second_colon = true;
              if (!peekSymbols({ "]" })) {
                step = parseExpression();
              }
            }
          }

          if ((has_first_colon || has_second_colon)) {
            index = std::make_shared<SliceExpr>(slice_loc, std::move(start), std::move(end), std::move(step));
          } else {
            index = std::move(start);
          }
          if (!index) throw std::runtime_error("Empty index in subscript");
          if (consumeToken("]").empty()) throw std::runtime_error("Expected closing bracket in subscript");

          value = std::make_shared<SubscriptExpr>(value->location, std::move(value), std::move(index));
        } else if (!consumeToken(".").empty()) {
            auto identifier = parseIdentifier();
            if (!identifier) throw std::runtime_error("Expected identifier in subscript");

            consumeSpaces();
            if (peekSymbols({ "(" })) {
              auto callParams = parseCallArgs();
              value = std::make_shared<MethodCallExpr>(identifier->location, std::move(value), std::move(identifier), std::move(callParams));
            } else {
              auto key = std::make_shared<LiteralExpr>(identifier->location, Value(identifier->get_name()));
              value = std::make_shared<SubscriptExpr>(identifier->location, std::move(value), std::move(key));
            }
        }
        consumeSpaces();
      }

      if (peekSymbols({ "(" })) {
        auto location = get_location();
        auto callParams = parseCallArgs();
        value = std::make_shared<CallExpr>(location, std::move(value), std::move(callParams));
      }
      return value;
    }

    std::shared_ptr<Expression> parseBracedExpressionOrArray() {
        if (consumeToken("(").empty()) return nullptr;

        auto expr = parseExpression();
        if (!expr) throw std::runtime_error("Expected expression in braced expression");

        if (!consumeToken(")").empty()) {
            return expr;  // Drop the parentheses
        }

        std::vector<std::shared_ptr<Expression>> tuple;
        tuple.emplace_back(std::move(expr));

        while (it != end) {
          if (consumeToken(",").empty()) throw std::runtime_error("Expected comma in tuple");
          auto next = parseExpression();
          if (!next) throw std::runtime_error("Expected expression in tuple");
          tuple.push_back(std::move(next));

          if (!consumeToken(")").empty()) {
              return std::make_shared<ArrayExpr>(get_location(), std::move(tuple));
          }
        }
        throw std::runtime_error("Expected closing parenthesis");
    }

    std::shared_ptr<Expression> parseArray() {
        if (consumeToken("[").empty()) return nullptr;

        std::vector<std::shared_ptr<Expression>> elements;
        if (!consumeToken("]").empty()) {
            return std::make_shared<ArrayExpr>(get_location(), std::move(elements));
        }
        auto first_expr = parseExpression();
        if (!first_expr) throw std::runtime_error("Expected first expression in array");
        elements.push_back(std::move(first_expr));

        while (it != end) {
            if (!consumeToken(",").empty()) {
              auto expr = parseExpression();
              if (!expr) throw std::runtime_error("Expected expression in array");
              elements.push_back(std::move(expr));
            } else if (!consumeToken("]").empty()) {
                return std::make_shared<ArrayExpr>(get_location(), std::move(elements));
            } else {
                throw std::runtime_error("Expected comma or closing bracket in array");
            }
        }
        throw std::runtime_error("Expected closing bracket");
    }

    std::shared_ptr<Expression> parseDictionary() {
        if (consumeToken("{").empty()) return nullptr;

        std::vector<std::pair<std::shared_ptr<Expression>, std::shared_ptr<Expression>>> elements;
        if (!consumeToken("}").empty()) {
            return std::make_shared<DictExpr>(get_location(), std::move(elements));
        }

        auto parseKeyValuePair = [&]() {
            auto key = parseExpression();
            if (!key) throw std::runtime_error("Expected key in dictionary");
            if (consumeToken(":").empty()) throw std::runtime_error("Expected colon betweek key & value in dictionary");
            auto value = parseExpression();
            if (!value) throw std::runtime_error("Expected value in dictionary");
            elements.emplace_back(std::pair(std::move(key), std::move(value)));
        };

        parseKeyValuePair();

        while (it != end) {
            if (!consumeToken(",").empty()) {
                parseKeyValuePair();
            } else if (!consumeToken("}").empty()) {
                return std::make_shared<DictExpr>(get_location(), std::move(elements));
            } else {
                throw std::runtime_error("Expected comma or closing brace in dictionary");
            }
        }
        throw std::runtime_error("Expected closing brace");
    }

    SpaceHandling parsePreSpace(const std::string& s) const {
        if (s == "-")
          return SpaceHandling::Strip;
        return SpaceHandling::Keep;
    }

    SpaceHandling parsePostSpace(const std::string& s) const {
        if (s == "-") return SpaceHandling::Strip;
        return SpaceHandling::Keep;
    }

    using TemplateTokenVector = std::vector<std::unique_ptr<TemplateToken>>;
    using TemplateTokenIterator = TemplateTokenVector::const_iterator;

    std::vector<std::string> parseVarNames() {
      auto read_word = [&]() -> std::string {
        consumeSpaces();
        auto w_start = it;
        while (it != end && (std::isalnum(static_cast<unsigned char>(*it)) || *it == '_')) ++it;
        return std::string(w_start, it);
      };
      std::vector<std::string> varnames;
      std::string first = read_word();
      if (first.empty()) throw std::runtime_error("Expected variable names");
      varnames.push_back(std::move(first));
      for (;;) {
        auto saved = it;
        consumeSpaces();
        if (it == end || *it != ',') {
          it = saved;
          break;
        }
        ++it;
        std::string next = read_word();
        if (next.empty()) {
          it = saved;
          break;
        }
        varnames.push_back(std::move(next));
      }
      consumeSpaces();
      return varnames;
    }

    std::runtime_error unexpected(const TemplateToken & token) const {
      return std::runtime_error("Unexpected " + TemplateToken::typeToString(token.type)
        + error_location_suffix(*template_str, token.location.pos));
    }
    std::runtime_error unterminated(const TemplateToken & token) const {
      return std::runtime_error("Unterminated " + TemplateToken::typeToString(token.type)
        + error_location_suffix(*template_str, token.location.pos));
    }

    TemplateTokenVector tokenize() {
      static std::regex expr_open_regex(R"(\{\{([-~])?)");
      static std::regex block_open_regex(R"(^\{%([-~])?)");
      static std::regex block_keyword_tok(R"((if|else|elif|endif|for|endfor|generation|endgeneration|set|endset|block|endblock|macro|endmacro|filter|endfilter|break|continue)\b)");
      static std::regex non_text_open_regex(R"(\{\{|\{%|\{#)");
      static std::regex expr_close_regex(R"(([-~])?\}\})");
      static std::regex block_close_regex(R"(([-~])?%\})");

      TemplateTokenVector tokens;
      std::vector<std::string> group;
      std::string text;
      std::smatch match;

      try {
        while (it != end) {
          auto location = get_location();

          if (std::distance(it, end) >= 2 && *it == '{' && *(it + 1) == '#') {
            auto c_it = it + 2;
            SpaceHandling pre_space = SpaceHandling::Keep;
            if (c_it != end && (*c_it == '-' || *c_it == '~')) {
              pre_space = parsePreSpace(std::string(1, *c_it));
              ++c_it;
            }
            const size_t pos_from = static_cast<size_t>(std::distance(start, c_it));
            const size_t close_pos = template_str->find("#}", pos_from);
            if (close_pos == std::string::npos) {
              throw std::runtime_error("Missing end of comment tag");
            }
            auto c_end = start + static_cast<std::ptrdiff_t>(close_pos);
            SpaceHandling post_space = SpaceHandling::Keep;
            if (c_end > c_it && (*(c_end - 1) == '-' || *(c_end - 1) == '~')) {
              post_space = parsePostSpace(std::string(1, *(c_end - 1)));
              --c_end;
            }
            std::string content(c_it, c_end);
            it = start + static_cast<std::ptrdiff_t>(close_pos + 2);
            tokens.push_back(std::make_unique<CommentTemplateToken>(location, pre_space, post_space, content));
          } else if (!(group = consumeTokenGroups(expr_open_regex, SpaceHandling::Keep)).empty()) {
            auto pre_space = parsePreSpace(group[1]);
            auto expr = parseExpression();

            if ((group = consumeTokenGroups(expr_close_regex)).empty()) {
              throw std::runtime_error("Expected closing expression tag");
            }

            auto post_space = parsePostSpace(group[1]);
            tokens.push_back(std::make_unique<ExpressionTemplateToken>(location, pre_space, post_space, std::move(expr)));
          } else if (!(group = consumeTokenGroups(block_open_regex, SpaceHandling::Keep)).empty()) {
            auto pre_space = parsePreSpace(group[1]);

            std::string keyword;

            auto parseBlockClose = [&]() -> SpaceHandling {
              if ((group = consumeTokenGroups(block_close_regex)).empty()) throw std::runtime_error("Expected closing block tag");
              return parsePostSpace(group[1]);
            };

            if ((keyword = consumeToken(block_keyword_tok)).empty()) throw std::runtime_error("Expected block keyword");

            if (keyword == "if") {
              auto condition = parseExpression();
              if (!condition) throw std::runtime_error("Expected condition in if block");

              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<IfTemplateToken>(location, pre_space, post_space, std::move(condition)));
            } else if (keyword == "elif") {
              auto condition = parseExpression();
              if (!condition) throw std::runtime_error("Expected condition in elif block");

              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<ElifTemplateToken>(location, pre_space, post_space, std::move(condition)));
            } else if (keyword == "else") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<ElseTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "endif") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<EndIfTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "for") {
              static std::regex recursive_tok(R"(recursive\b)");
              static std::regex if_tok(R"(if\b)");

              auto varnames = parseVarNames();
              static std::regex in_tok(R"(in\b)");
              if (consumeToken(in_tok).empty()) throw std::runtime_error("Expected 'in' keyword in for block");
              auto iterable = parseExpression(/* allow_if_expr = */ false);
              if (!iterable) throw std::runtime_error("Expected iterable in for block");

              std::shared_ptr<Expression> condition;
              if (!consumeToken(if_tok).empty()) {
                condition = parseExpression();
              }
              auto recursive = !consumeToken(recursive_tok).empty();

              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<ForTemplateToken>(location, pre_space, post_space, std::move(varnames), std::move(iterable), std::move(condition), recursive));
            } else if (keyword == "endfor") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<EndForTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "generation") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<GenerationTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "endgeneration") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<EndGenerationTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "set") {
              std::string ns;
              std::vector<std::string> var_names;
              std::shared_ptr<Expression> value;
              auto try_namespaced_var = [&]() -> bool {
                auto saved = it;
                consumeSpaces();
                auto w1_start = it;
                while (it != end && (std::isalnum(static_cast<unsigned char>(*it)) || *it == '_')) ++it;
                if (it == w1_start) { it = saved; return false; }
                std::string w1(w1_start, it);
                consumeSpaces();
                if (it == end || *it != '.') { it = saved; return false; }
                ++it;
                consumeSpaces();
                auto w2_start = it;
                while (it != end && (std::isalnum(static_cast<unsigned char>(*it)) || *it == '_')) ++it;
                if (it == w2_start) { it = saved; return false; }
                ns = std::move(w1);
                var_names.push_back(std::string(w2_start, it));
                return true;
              };
              if (try_namespaced_var()) {
                if (consumeToken("=").empty()) throw std::runtime_error("Expected equals sign in set block");

                value = parseExpression();
                if (!value) throw std::runtime_error("Expected value in set block");
              } else {
                var_names = parseVarNames();

                if (!consumeToken("=").empty()) {
                  value = parseExpression();
                  if (!value) throw std::runtime_error("Expected value in set block");
                }
              }
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<SetTemplateToken>(location, pre_space, post_space, ns, var_names, std::move(value)));
            } else if (keyword == "endset") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<EndSetTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "macro") {
              auto macroname = parseIdentifier();
              if (!macroname) throw std::runtime_error("Expected macro name in macro block");
              auto params = parseParameters();

              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<MacroTemplateToken>(location, pre_space, post_space, std::move(macroname), std::move(params)));
            } else if (keyword == "endmacro") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<EndMacroTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "filter") {
              auto filter = parseExpression();
              if (!filter) throw std::runtime_error("Expected expression in filter block");

              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<FilterTemplateToken>(location, pre_space, post_space, std::move(filter)));
            } else if (keyword == "endfilter") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<EndFilterTemplateToken>(location, pre_space, post_space));
            } else if (keyword == "break" || keyword == "continue") {
              auto post_space = parseBlockClose();
              tokens.push_back(std::make_unique<LoopControlTemplateToken>(location, pre_space, post_space, keyword == "break" ? LoopControlType::Break : LoopControlType::Continue));
            } else {
              throw std::runtime_error("Unexpected block: " + keyword);
            }
          } else if (std::regex_search(it, end, match, non_text_open_regex)) {
            if (!match.position()) {
                if (match[0] != "{#")
                    throw std::runtime_error("Internal error: Expected a comment");
                throw std::runtime_error("Missing end of comment tag");
            }
            auto text_end = it + match.position();
            text = std::string(it, text_end);
            it = text_end;
            tokens.push_back(std::make_unique<TextTemplateToken>(location, SpaceHandling::Keep, SpaceHandling::Keep, text));
          } else {
            text = std::string(it, end);
            it = end;
            tokens.push_back(std::make_unique<TextTemplateToken>(location, SpaceHandling::Keep, SpaceHandling::Keep, text));
          }
        }
        return tokens;
      } catch (const std::exception & e) {
        throw std::runtime_error(e.what() + error_location_suffix(*template_str, std::distance(start, it)));
      }
    }

    std::shared_ptr<TemplateNode> parseTemplate(
          const TemplateTokenIterator & begin,
          TemplateTokenIterator & it,
          const TemplateTokenIterator & end,
          bool fully = false) const {
        ParseDepthGuard pdg(parse_depth);
        std::vector<std::shared_ptr<TemplateNode>> children;
        while (it != end) {
          const auto start = it;
          const auto & token = *(it++);
          if (auto if_token = dynamic_cast<IfTemplateToken*>(token.get())) {
              std::vector<std::pair<std::shared_ptr<Expression>, std::shared_ptr<TemplateNode>>> cascade;
              cascade.emplace_back(std::move(if_token->condition), parseTemplate(begin, it, end));

              while (it != end && (*it)->type == TemplateToken::Type::Elif) {
                  auto elif_token = dynamic_cast<ElifTemplateToken*>((*(it++)).get());
                  cascade.emplace_back(std::move(elif_token->condition), parseTemplate(begin, it, end));
              }

              if (it != end && (*it)->type == TemplateToken::Type::Else) {
                cascade.emplace_back(nullptr, parseTemplate(begin, ++it, end));
              }
              if (it == end || (*(it++))->type != TemplateToken::Type::EndIf) {
                  throw unterminated(**start);
              }
              children.emplace_back(std::make_shared<IfNode>(token->location, std::move(cascade)));
          } else if (auto for_token = dynamic_cast<ForTemplateToken*>(token.get())) {
              auto body = parseTemplate(begin, it, end);
              auto else_body = std::shared_ptr<TemplateNode>();
              if (it != end && (*it)->type == TemplateToken::Type::Else) {
                else_body = parseTemplate(begin, ++it, end);
              }
              if (it == end || (*(it++))->type != TemplateToken::Type::EndFor) {
                  throw unterminated(**start);
              }
              children.emplace_back(std::make_shared<ForNode>(token->location, std::move(for_token->var_names), std::move(for_token->iterable), std::move(for_token->condition), std::move(body), for_token->recursive, std::move(else_body)));
          } else if (dynamic_cast<GenerationTemplateToken*>(token.get())) {
              auto body = parseTemplate(begin, it, end);
              if (it == end || (*(it++))->type != TemplateToken::Type::EndGeneration) {
                  throw unterminated(**start);
              }
              // Treat as a no-op, as our scope is templates for inference, not training (`{% generation %}` wraps generated tokens for masking).
              children.emplace_back(std::move(body));
          } else if (auto text_token = dynamic_cast<TextTemplateToken*>(token.get())) {
              SpaceHandling pre_space = (it - 1) != begin ? (*(it - 2))->post_space : SpaceHandling::Keep;
              SpaceHandling post_space = it != end ? (*it)->pre_space : SpaceHandling::Keep;

              auto text = text_token->text;
              if (post_space == SpaceHandling::Strip) {
                while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
                  text.pop_back();
                }
              } else if (options.lstrip_blocks && it != end) {
                auto i = text.size();
                while (i > 0 && (text[i - 1] == ' ' || text[i - 1] == '\t')) i--;
                if ((i == 0 && (it - 1) == begin) || (i > 0 && text[i - 1] == '\n')) {
                  text.resize(i);
                }
              }
              if (pre_space == SpaceHandling::Strip) {
                size_t lead = 0;
                while (lead < text.size() && std::isspace(static_cast<unsigned char>(text[lead]))) ++lead;
                text.erase(0, lead);
              } else if (options.trim_blocks && (it - 1) != begin && !dynamic_cast<ExpressionTemplateToken*>((*(it - 2)).get())) {
                if (!text.empty() && text[0] == '\n') {
                  text.erase(0, 1);
                }
              }
              if (it == end && !options.keep_trailing_newline) {
                auto i = text.size();
                if (i > 0 && text[i - 1] == '\n') {
                  i--;
                  if (i > 0 && text[i - 1] == '\r') i--;
                  text.resize(i);
                }
              }
              children.emplace_back(std::make_shared<TextNode>(token->location, text));
          } else if (auto expr_token = dynamic_cast<ExpressionTemplateToken*>(token.get())) {
              children.emplace_back(std::make_shared<ExpressionNode>(token->location, std::move(expr_token->expr)));
          } else if (auto set_token = dynamic_cast<SetTemplateToken*>(token.get())) {
            if (set_token->value) {
              children.emplace_back(std::make_shared<SetNode>(token->location, set_token->ns, set_token->var_names, std::move(set_token->value)));
            } else {
              auto value_template = parseTemplate(begin, it, end);
              if (it == end || (*(it++))->type != TemplateToken::Type::EndSet) {
                  throw unterminated(**start);
              }
              if (!set_token->ns.empty()) throw std::runtime_error("Namespaced set not supported in set with template value");
              if (set_token->var_names.size() != 1) throw std::runtime_error("Structural assignment not supported in set with template value");
              auto & name = set_token->var_names[0];
              children.emplace_back(std::make_shared<SetTemplateNode>(token->location, name, std::move(value_template)));
            }
          } else if (auto macro_token = dynamic_cast<MacroTemplateToken*>(token.get())) {
              auto body = parseTemplate(begin, it, end);
              if (it == end || (*(it++))->type != TemplateToken::Type::EndMacro) {
                  throw unterminated(**start);
              }
              children.emplace_back(std::make_shared<MacroNode>(token->location, std::move(macro_token->name), std::move(macro_token->params), std::move(body)));
          } else if (auto filter_token = dynamic_cast<FilterTemplateToken*>(token.get())) {
              auto body = parseTemplate(begin, it, end);
              if (it == end || (*(it++))->type != TemplateToken::Type::EndFilter) {
                  throw unterminated(**start);
              }
              children.emplace_back(std::make_shared<FilterNode>(token->location, std::move(filter_token->filter), std::move(body)));
          } else if (dynamic_cast<CommentTemplateToken*>(token.get())) {
              // Ignore comments
          } else if (auto ctrl_token = dynamic_cast<LoopControlTemplateToken*>(token.get())) {
              children.emplace_back(std::make_shared<LoopControlNode>(token->location, ctrl_token->control_type));
          } else if (dynamic_cast<EndForTemplateToken*>(token.get())
                  || dynamic_cast<EndSetTemplateToken*>(token.get())
                  || dynamic_cast<EndMacroTemplateToken*>(token.get())
                  || dynamic_cast<EndFilterTemplateToken*>(token.get())
                  || dynamic_cast<EndIfTemplateToken*>(token.get())
                  || dynamic_cast<ElseTemplateToken*>(token.get())
                  || dynamic_cast<EndGenerationTemplateToken*>(token.get())
                  || dynamic_cast<ElifTemplateToken*>(token.get())) {
              it--;  // unconsume the token
              break;  // exit the loop
          } else {
              throw unexpected(**(it-1));
          }
        }
        if (fully && it != end) {
            throw unexpected(**it);
        }
        if (children.empty()) {
          return std::make_shared<TextNode>(Location { template_str, 0 }, std::string());
        } else if (children.size() == 1) {
          return std::move(children[0]);
        } else {
          return std::make_shared<SequenceNode>(children[0]->location(), std::move(children));
        }
    }

public:

    static std::shared_ptr<TemplateNode> parse(const std::string& template_str, const Options & options) {
        Parser parser(std::make_shared<std::string>(normalize_newlines(template_str)), options);
        auto tokens = parser.tokenize();
        TemplateTokenIterator begin = tokens.begin();
        auto it = begin;
        TemplateTokenIterator end = tokens.end();
        return parser.parseTemplate(begin, it, end, /* fully= */ true);
    }
};

static Value simple_function(const std::string & fn_name, const std::vector<std::string> & params, const std::function<Value(const std::shared_ptr<Context> &, Value & args)> & fn) {
  std::map<std::string, size_t> named_positions;
  for (size_t i = 0, n = params.size(); i < n; i++) named_positions[params[i]] = i;

  return Value::callable([=](const std::shared_ptr<Context> & context, ArgumentsValue & args) -> Value {
    auto args_obj = Value::object();
    std::vector<bool> provided_args(params.size());
    for (size_t i = 0, n = args.args.size(); i < n; i++) {
      auto & arg = args.args[i];
      if (i < params.size()) {
        args_obj.set(params[i], arg);
        provided_args[i] = true;
      } else {
        throw std::runtime_error("Too many positional params for " + fn_name);
      }
    }
    for (auto & [name, value] : args.kwargs) {
      auto named_pos_it = named_positions.find(name);
      if (named_pos_it == named_positions.end()) {
        throw std::runtime_error("Unknown argument " + name + " for function " + fn_name);
      }
      provided_args[named_pos_it->second] = true;
      args_obj.set(name, value);
    }
    return fn(context, args_obj);
  });
}

inline std::shared_ptr<Context> Context::builtins() {
  auto globals = Value::object();

  globals.set("raise_exception", simple_function("raise_exception", { "message" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
    throw std::runtime_error(args.at("message").get<std::string>());
  }));
  globals.set("tojson", simple_function("tojson", { "value", "indent" }, [](const std::shared_ptr<Context> &, Value & args) {
    int64_t raw_indent = -1;
    if (args.contains("indent") && !args.at("indent").is_null()) {
      raw_indent = args.at("indent").require_i64("tojson() indent");
    }
    if (raw_indent < -1) raw_indent = -1;
    if (raw_indent > 64) throw std::runtime_error("tojson() indent exceeds maximum allowed limit");
    return Value(args.at("value").dump(static_cast<int>(raw_indent), /* to_json= */ true));
  }));
  globals.set("items", simple_function("items", { "object" }, [](const std::shared_ptr<Context> &, Value & args) {
    auto items = Value::array();
    if (args.contains("object")) {
      auto & obj = args.at("object");
      if (!obj.is_object()) {
        throw std::runtime_error("Can only get item pairs from a mapping");
      }
      for (auto & key : obj.keys()) {
        items.push_back(Value::array({key, obj.at(key)}));
      }
    }
    return items;
  }));
  globals.set("last", simple_function("last", { "items" }, [](const std::shared_ptr<Context> &, Value & args) {
    auto items = args.at("items");
    if (!items.is_array()) throw std::runtime_error("object is not a list");
    if (items.empty()) return Value();
    return items.at(items.size() - 1);
  }));
  globals.set("trim", simple_function("trim", { "text" }, [](const std::shared_ptr<Context> &, Value & args) {
    auto & text = args.at("text");
    return text.is_null() ? text : Value(strip(text.get<std::string>()));
  }));
  auto char_transform_function = [](const std::string & name, const std::function<char(char)> & fn) {
    return simple_function(name, { "text" }, [=](const std::shared_ptr<Context> &, Value & args) {
      auto text = args.at("text");
      if (text.is_null()) return text;
      std::string res;
      auto str = text.get<std::string>();
      std::transform(str.begin(), str.end(), std::back_inserter(res), fn);
      return Value(res);
    });
  };
  globals.set("lower", char_transform_function("lower", [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }));
  globals.set("upper", char_transform_function("upper", [](char c) { return static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }));
  globals.set("default", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    args.expectArgs("default", {2, 3}, {0, 1});
    auto & value = args.args[0];
    auto & default_value = args.args[1];
    bool boolean = false;
    if (args.args.size() == 3) {
      boolean = args.args[2].get<bool>();
    } else {
      Value bv = args.get_named("boolean");
      if (!bv.is_null()) {
        boolean = bv.get<bool>();
      }
    }
    return boolean ? (value.to_bool() ? value : default_value) : value.is_null() ? default_value : value;
  }));
  auto escape = simple_function("escape", { "text" }, [](const std::shared_ptr<Context> &, Value & args) {
    return Value(html_escape(args.at("text").get<std::string>()));
  });
  globals.set("e", escape);
  globals.set("escape", escape);
  globals.set("joiner", simple_function("joiner", { "sep" }, [](const std::shared_ptr<Context> &, Value & args) {
    auto sep = args.get<std::string>("sep", "");
    auto first = std::make_shared<bool>(true);
    return simple_function("", {}, [sep, first](const std::shared_ptr<Context> &, const Value &) -> Value {
      if (*first) {
        *first = false;
        return "";
      }
      return sep;
    });
    return Value(html_escape(args.at("text").get<std::string>()));
  }));
  globals.set("count", simple_function("count", { "items" }, [](const std::shared_ptr<Context> &, Value & args) {
    return Value((int64_t) args.at("items").size());
  }));
  globals.set("dictsort", simple_function("dictsort", { "value" }, [](const std::shared_ptr<Context> &, Value & args) {
    if (args.size() != 1) throw std::runtime_error("dictsort expects exactly 1 argument (TODO: fix implementation)");
    auto & value = args.at("value");
    auto keys = value.keys();
    for (const auto & k : keys) {
      if (k.is_number_float() && std::isnan(k.get<double>())) {
        throw std::runtime_error("Cannot sort NaN keys in dictsort");
      }
    }
    std::sort(keys.begin(), keys.end());
    auto res = Value::array();
    for (auto & key : keys) {
      res.push_back(Value::array({key, value.at(key)}));
    }
    return res;
  }));
  globals.set("join", simple_function("join", { "items", "d" }, [](const std::shared_ptr<Context> &, Value & args) {
    auto do_join = [](Value & items, const std::string & sep) {
      if (!items.is_array()) throw std::runtime_error("object is not iterable: " + items.dump());
      std::ostringstream oss;
      size_t total = 0;
      auto first = true;
      for (size_t i = 0, n = items.size(); i < n; ++i) {
        if (first) {
          first = false;
        } else {
          if (sep.size() > Value::kMaxStringBytes || total > Value::kMaxStringBytes - sep.size()) {
            throw std::runtime_error("String join exceeds maximum allowed size");
          }
          total += sep.size();
          oss << sep;
        }
        const std::string item_s = items.at(i).to_str();
        if (item_s.size() > Value::kMaxStringBytes || total > Value::kMaxStringBytes - item_s.size()) {
          throw std::runtime_error("String join exceeds maximum allowed size");
        }
        total += item_s.size();
        oss << item_s;
      }
      return Value(oss.str());
    };
    auto sep = args.get<std::string>("d", "");
    if (args.contains("items")) {
        auto & items = args.at("items");
        return do_join(items, sep);
    } else {
      return simple_function("", {"items"}, [sep, do_join](const std::shared_ptr<Context> &, Value & args) {
        auto & items = args.at("items");
        if (!items.is_array()) throw std::runtime_error("join expects an array for items, got: " + items.dump());
        return do_join(items, sep);
      });
    }
  }));
  globals.set("namespace", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    auto ns = Value::object();
    args.expectArgs("namespace", {0, 0}, {0, (std::numeric_limits<size_t>::max)()});
    for (auto & [name, value] : args.kwargs) {
      ns.set(name, value);
    }
    return ns;
  }));
  globals.set("dict", Value::callable([=](const std::shared_ptr<Context> & ctx, ArgumentsValue & args) {
    args.expectArgs("dict", {0, 1}, {0, Value::kMaxArrayItems});
    auto d = Value::object();
    if (!args.args.empty()) {
      const auto & src = args.args[0];
      if (src.is_object()) {
        const auto keys = const_cast<Value &>(src).keys();
        if (keys.size() > Value::kMaxArrayItems) {
          throw std::runtime_error("Object size exceeds maximum allowed size");
        }
        if (ctx) ctx->consume_work(keys.size() + 1u);
        for (const auto & k : keys) {
          d.set(k, src.at(k));
        }
      } else if (src.is_array()) {
        const size_t n = src.size();
        if (n > Value::kMaxArrayItems) {
          throw std::runtime_error("Array size exceeds maximum allowed size");
        }
        if (ctx) ctx->consume_work(n + 1u);
        for (size_t i = 0; i < n; ++i) {
          const auto & pair = src.at(i);
          if (!pair.is_array() || pair.size() != 2) {
            throw std::runtime_error("dict() sequence element #" + std::to_string(i) + " must have length 2");
          }
          d.set(pair.at(0), pair.at(1));
        }
      } else {
        throw std::runtime_error("dict() positional argument must be a mapping or sequence of pairs");
      }
    }
    if (ctx && !args.kwargs.empty()) ctx->consume_work(args.kwargs.size());
    for (const auto & [name, value] : args.kwargs) {
      if (d.size() >= Value::kMaxArrayItems && !d.contains(name)) {
        throw std::runtime_error("Object size exceeds maximum allowed size");
      }
      d.set(name, value);
    }
    return d;
  }));
  auto equalto = simple_function("equalto", { "expected", "actual" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      return args.at("actual") == args.at("expected");
  });
  globals.set("equalto", equalto);
  globals.set("==", equalto);
  globals.set("length", simple_function("length", { "items" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      auto & items = args.at("items");
      return (int64_t) items.size();
  }));
  globals.set("safe", simple_function("safe", { "value" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      return args.at("value").to_str();
  }));
  globals.set("string", simple_function("string", { "value" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      return args.at("value").to_str();
  }));
  globals.set("int", simple_function("int", { "value" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      return args.at("value").to_int();
  }));
  globals.set("list", simple_function("list", { "items" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      auto & items = args.at("items");
      if (!items.is_array()) throw std::runtime_error("object is not iterable");
      return items;
  }));
  globals.set("in", simple_function("in", { "item", "items" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      return in(args.at("item"), args.at("items"));
  }));
  globals.set("unique", simple_function("unique", { "items" }, [](const std::shared_ptr<Context> &, Value & args) -> Value {
      auto & items = args.at("items");
      if (!items.is_array()) throw std::runtime_error("object is not iterable");
      std::unordered_set<Value> seen;
      auto result = Value::array();
      for (size_t i = 0, n = items.size(); i < n; i++) {
        auto pair = seen.insert(items.at(i));
        if (pair.second) {
          result.push_back(items.at(i));
        }
      }
      return result;
  }));
  globals.set("sort", simple_function("sort", { "value", "reverse", "case_sensitive", "attribute" }, [](const std::shared_ptr<Context> & ctx, Value & args) -> Value {
      auto & items = args.at("value");
      if (items.is_null()) return Value::array();
      if (!items.is_array()) throw std::runtime_error("object is not iterable");
      const size_t n = items.size();
      if (n > Value::kMaxArrayItems) {
        throw std::runtime_error("Array size exceeds maximum allowed size");
      }
      if (ctx) ctx->consume_work(n + 1u);
      const bool reverse = args.contains("reverse") && args.at("reverse").to_bool();
      const bool case_sensitive = args.contains("case_sensitive") && args.at("case_sensitive").to_bool();
      const bool has_attr = args.contains("attribute") && !args.at("attribute").is_null();
      const Value attr_val = has_attr ? args.at("attribute") : Value();

      struct AttrSeg {
        std::string key;
        Value key_val;
        size_t key_bytes = 0;
        bool has_int = false;
        int64_t idx = 0;
      };
      auto parse_int_seg = [](const std::string & s, int64_t & out) -> bool {
        if (s.empty()) return false;
        size_t pos = 0;
        if (s[0] == '-') {
          if (s.size() == 1) return false;
          pos = 1;
        }
        for (size_t k = pos; k < s.size(); ++k) {
          if (s[k] < '0' || s[k] > '9') return false;
        }
        errno = 0;
        char * end = nullptr;
        long long v = std::strtoll(s.c_str(), &end, 10);
        if (errno != 0 || end != s.c_str() + s.size()) return false;
        out = static_cast<int64_t>(v);
        return true;
      };
      std::vector<AttrSeg> attr_path;
      if (has_attr) {
        if (attr_val.is_string()) {
          const std::string & path = attr_val.get_str_ref();
          if (path.size() > Value::kMaxStringBytes) {
            throw std::runtime_error("String size exceeds maximum allowed size");
          }
          size_t start = 0;
          size_t path_bytes = 0;
          while (start <= path.size()) {
            if (ctx) ctx->consume_work(1u);
            if (attr_path.size() >= Value::kMaxArrayItems) {
              throw std::runtime_error("Array size exceeds maximum allowed items");
            }
            const size_t dot = path.find('.', start);
            const size_t seg_len = (dot == std::string::npos) ? (path.size() - start) : (dot - start);
            if (seg_len > Value::kMaxStringBytes || path_bytes > Value::kMaxStringBytes - seg_len) {
              throw std::runtime_error("String size exceeds maximum allowed size");
            }
            path_bytes += seg_len;
            if (ctx && seg_len >= 64u) ctx->consume_work(seg_len / 64u);
            AttrSeg seg;
            seg.key = path.substr(start, seg_len);
            seg.has_int = parse_int_seg(seg.key, seg.idx);
            seg.key_val = Value(seg.key);
            seg.key_bytes = seg.key.size();
            attr_path.push_back(std::move(seg));
            if (dot == std::string::npos) break;
            start = dot + 1;
          }
        } else if (attr_val.is_number_integer()) {
          if (ctx) ctx->consume_work(1u);
          AttrSeg seg;
          seg.has_int = attr_val.try_get_i64(seg.idx);
          seg.key_val = attr_val;
          seg.key_bytes = 0;
          attr_path.push_back(std::move(seg));
        } else {
          if (ctx) ctx->consume_work(1u);
          AttrSeg seg;
          seg.key_val = attr_val;
          seg.key_bytes = 0;
          attr_path.push_back(std::move(seg));
        }
      }

      auto extract_key = [&](const Value & item) -> Value {
        if (!has_attr) return item;
        if (!attr_path.empty()) {
          Value cur = item;
          for (const auto & seg : attr_path) {
            if (ctx) ctx->consume_work(1u);
            if (cur.is_array()) {
              if (!seg.has_int) return Value();
              const size_t sz = cur.size();
              int64_t idx = seg.idx;
              if (idx < 0) idx += static_cast<int64_t>(sz);
              if (idx < 0 || static_cast<size_t>(idx) >= sz) return Value();
              cur = cur.at(static_cast<size_t>(idx));
            } else if (cur.is_object()) {
              if (ctx) {
                const size_t obj_sz = cur.size();
                const size_t scan_units = (obj_sz > 0u) ? obj_sz : 1u;
                const size_t key_cost = 1u + (seg.key_bytes / 64u);
                const size_t work = (scan_units > Context::kMaxRenderWork / key_cost)
                                        ? Context::kMaxRenderWork
                                        : (scan_units * key_cost);
                ctx->consume_work(work);
              }
              cur = cur.get(seg.key_val);
            } else {
              return Value();
            }
            if (cur.is_null()) break;
          }
          return cur;
        }
        return Value();
      };

      std::vector<Value> keys;
      keys.reserve(n);
      std::vector<size_t> order(n);
      size_t key_str_bytes = 0;
      for (size_t i = 0; i < n; i++) {
        order[i] = i;
        Value k = extract_key(items.at(i));
        if (k.is_number_float() && std::isnan(k.get<double>())) {
          throw std::runtime_error("Cannot sort NaN values");
        }
        if (k.is_string()) {
          const std::string & s = k.get_str_ref();
          if (s.size() > Value::kMaxStringBytes || key_str_bytes > Value::kMaxStringBytes - s.size()) {
            throw std::runtime_error("String size exceeds maximum allowed size");
          }
          key_str_bytes += s.size();
          if (ctx) ctx->consume_work(1u + (s.size() / 64u));
          if (!case_sensitive) {
            std::string lowered = s;
            for (char & c : lowered) {
              if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            k = Value(std::move(lowered));
          }
        }
        keys.push_back(std::move(k));
      }

      std::stable_sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
        const Value & ka = reverse ? keys[ib] : keys[ia];
        const Value & kb = reverse ? keys[ia] : keys[ib];
        if (ka.is_string() && kb.is_string()) {
          const std::string & sa = ka.get_str_ref();
          const std::string & sb = kb.get_str_ref();
          if (ctx) ctx->consume_work(1u + ((std::min)(sa.size(), sb.size()) / 64u));
          return sa < sb;
        }
        if (ctx) ctx->consume_work(1u);
        if (ka.is_null() != kb.is_null()) return kb.is_null();
        if (ka.is_null() && kb.is_null()) return false;
        return ka < kb;
      });
      if (ctx) ctx->consume_work(n);
      auto result = Value::array();
      for (size_t idx : order) result.push_back(items.at(idx));
      return result;
  }));
  auto make_filter = [](const Value & filter, Value & extra_args) -> Value {
    return simple_function("", { "value" }, [=](const std::shared_ptr<Context> & context, Value & args) {
      auto & value = args.at("value");
      ArgumentsValue actual_args;
      actual_args.args.emplace_back(value);
      for (size_t i = 0, n = extra_args.size(); i < n; i++) {
        actual_args.args.emplace_back(extra_args.at(i));
      }
      return filter.call(context, actual_args);
    });
  };
  auto select_or_reject = [make_filter](bool is_select) {
    return Value::callable([=](const std::shared_ptr<Context> & context, ArgumentsValue & args) {
      args.expectArgs(is_select ? "select" : "reject", {2, (std::numeric_limits<size_t>::max)()}, {0, 0});
      auto & items = args.args[0];
      if (items.is_null()) {
        return Value::array();
      }
      if (!items.is_array()) {
        throw std::runtime_error("object is not iterable: " + items.dump());
      }

      auto filter_fn = context->get(args.args[1]);
      if (filter_fn.is_null()) {
        throw std::runtime_error("Undefined filter: " + args.args[1].dump());
      }

      auto filter_args = Value::array();
      for (size_t i = 2, n = args.args.size(); i < n; i++) {
        filter_args.push_back(args.args[i]);
      }
      auto filter = make_filter(filter_fn, filter_args);

      auto res = Value::array();
      std::vector<Value> snap;
      snap.reserve(items.size());
      for (size_t i = 0, n = items.size(); i < n; i++) {
        snap.push_back(items.at(i));
      }
      for (const auto & item : snap) {
        if (context) context->consume_work(1u);
        ArgumentsValue filter_args;
        filter_args.args.emplace_back(item);
        auto pred_res = filter.call(context, filter_args);
        if (pred_res.to_bool() == (is_select ? true : false)) {
          res.push_back(item);
        }
      }
      return res;
    });
  };
  globals.set("select", select_or_reject(/* is_select= */ true));
  globals.set("reject", select_or_reject(/* is_select= */ false));
  globals.set("map", Value::callable([=](const std::shared_ptr<Context> & context, ArgumentsValue & args) {
    auto res = Value::array();
    if (args.args.size() == 1 && args.has_named("attribute") &&
        (args.kwargs.size() == 1 || (args.has_named("default") && args.kwargs.size() == 2))) {
      auto & items = args.args[0];
      if (items.is_null()) return res;
      if (!items.is_array()) throw std::runtime_error("object is not iterable: " + items.dump());
      auto attr_name = args.get_named("attribute");
      auto default_value = args.get_named("default");
      for (size_t i = 0, n = items.size(); i < n; i++) {
        if (context) context->consume_work(1u);
        auto & item = items.at(i);
        auto attr = item.get(attr_name);
        res.push_back(attr.is_null() ? default_value : attr);
      }
    } else if (args.kwargs.empty() && args.args.size() >= 2) {
      auto & items = args.args[0];
      if (items.is_null()) return res;
      if (!items.is_array()) throw std::runtime_error("object is not iterable: " + items.dump());
      auto fn = context->get(args.args[1]);
      if (fn.is_null()) throw std::runtime_error("Undefined filter: " + args.args[1].dump());
      ArgumentsValue filter_args { {Value()}, {} };
      for (size_t i = 2, n = args.args.size(); i < n; i++) {
        filter_args.args.emplace_back(args.args[i]);
      }
      std::vector<Value> snap;
      snap.reserve(items.size());
      for (size_t i = 0, n = items.size(); i < n; i++) {
        snap.push_back(items.at(i));
      }
      for (const auto & item : snap) {
        if (context) context->consume_work(1u);
        filter_args.args[0] = item;
        res.push_back(fn.call(context, filter_args));
      }
    } else {
      throw std::runtime_error("Invalid or unsupported arguments for map");
    }
    return res;
  }));
  globals.set("indent", simple_function("indent", { "text", "indent", "first" }, [](const std::shared_ptr<Context> &, Value & args) {
    auto text = args.at("text").get<std::string>();
    auto first = args.get<bool>("first", false);
    constexpr size_t kMaxStringBytes = 16u * 1024u * 1024u;
    if (text.size() > kMaxStringBytes) throw std::runtime_error("indent exceeds maximum allowed size");
    std::string out;
    int64_t n_indent = 0;
    if (args.contains("indent") && !args.at("indent").is_null()) {
      n_indent = args.at("indent").require_i64("indent() width");
    }
    if (n_indent < 0) n_indent = 0;
    if (n_indent > 1024) throw std::runtime_error("indent exceeds maximum allowed limit");
    std::string indent(static_cast<size_t>(n_indent), ' ');
    std::istringstream iss(text);
    std::string line;
    auto is_first = true;
    while (std::getline(iss, line, '\n')) {
      auto needs_indent = !is_first || first;
      const size_t add_len = (is_first ? 0u : 1u) + (needs_indent ? indent.size() : 0u) + line.size();
      if (add_len > kMaxStringBytes - out.size()) {
        throw std::runtime_error("indent exceeds maximum allowed size");
      }
      if (is_first) is_first = false;
      else out += "\n";
      if (needs_indent) out += indent;
      out += line;
    }
    if (!text.empty() && text.back() == '\n') {
      if (out.size() >= kMaxStringBytes) throw std::runtime_error("indent exceeds maximum allowed size");
      out += "\n";
    }
    return out;
  }));
  auto select_or_reject_attr = [](bool is_select) {
    return Value::callable([=](const std::shared_ptr<Context> & context, ArgumentsValue & args) {
      args.expectArgs(is_select ? "selectattr" : "rejectattr", {2, (std::numeric_limits<size_t>::max)()}, {0, 0});
      auto & items = args.args[0];
      if (items.is_null())
        return Value::array();
      if (!items.is_array()) throw std::runtime_error("object is not iterable: " + items.dump());
      auto attr_name = args.args[1].get<std::string>();

      bool has_test = false;
      Value test_fn;
      ArgumentsValue test_args {{Value()}, {}};
      if (args.args.size() >= 3) {
        has_test = true;
        test_fn = context->get(args.args[2]);
        if (test_fn.is_null()) throw std::runtime_error("Undefined test: " + args.args[2].dump());
        for (size_t i = 3, n = args.args.size(); i < n; i++) {
          test_args.args.emplace_back(args.args[i]);
        }
        test_args.kwargs = args.kwargs;
      }

      auto res = Value::array();
      std::vector<Value> snap;
      snap.reserve(items.size());
      for (size_t i = 0, n = items.size(); i < n; i++) {
        snap.push_back(items.at(i));
      }
      for (const auto & item : snap) {
        if (context) context->consume_work(1u);
        auto attr = item.get(attr_name);
        if (has_test) {
          test_args.args[0] = attr;
          if (test_fn.call(context, test_args).to_bool() == (is_select ? true : false)) {
            res.push_back(item);
          }
        } else {
          if (attr.to_bool() == is_select) {
            res.push_back(item);
          }
        }
      }
      return res;
    });
  };
  globals.set("selectattr", select_or_reject_attr(/* is_select= */ true));
  globals.set("rejectattr", select_or_reject_attr(/* is_select= */ false));
  globals.set("range", Value::callable([=](const std::shared_ptr<Context> & context, ArgumentsValue & args) {
    if (args.args.size() > 3) {
      throw std::runtime_error("Too many positional arguments for function range");
    }
    std::vector<int64_t> startEndStep(3);
    std::vector<bool> param_set(3);
    if (args.args.size() == 1) {
      startEndStep[1] = args.args[0].require_i64("range() argument");
      param_set[1] = true;
    } else {
      for (size_t i = 0; i < args.args.size(); i++) {
        auto & arg = args.args[i];
        auto v = arg.require_i64("range() argument");
        startEndStep[i] = v;
        param_set[i] = true;
      }
    }
    for (auto & [name, value] : args.kwargs) {
      size_t i;
      if (name == "start") {
        i = 0;
      } else if (name == "end") {
        i = 1;
      } else if (name == "step") {
        i = 2;
      } else {
        throw std::runtime_error("Unknown argument " + name + " for function range");
      }

      if (param_set[i]) {
        throw std::runtime_error("Duplicate argument " + name + " for function range");
      }
      startEndStep[i] = value.require_i64("range() argument");
      param_set[i] = true;
    }
    if (!param_set[1]) {
      throw std::runtime_error("Missing required argument 'end' for function range");
    }
    int64_t start = param_set[0] ? startEndStep[0] : 0;
    int64_t end = startEndStep[1];
    int64_t step = param_set[2] ? startEndStep[2] : 1;
    if (step == 0) {
      throw std::runtime_error("range() step argument must not be zero");
    }

    auto res = Value::array();
    if ((step > 0 && start >= end) || (step < 0 && start <= end)) {
      return res;
    }
    const uint64_t delta = step > 0
        ? (static_cast<uint64_t>(end) - static_cast<uint64_t>(start))
        : (static_cast<uint64_t>(start) - static_cast<uint64_t>(end));
    const uint64_t ustep = step > 0
        ? static_cast<uint64_t>(step)
        : (uint64_t{0} - static_cast<uint64_t>(step));
    const uint64_t count = (delta - 1u) / ustep + 1u;
    constexpr uint64_t kMaxRangeSize = 1000000u;
    if (count > kMaxRangeSize) {
      throw std::runtime_error("range() size exceeds maximum allowed limit");
    }
    if (context) context->consume_work(static_cast<size_t>(count));
    for (uint64_t k = 0; k < count; ++k) {
      const uint64_t val = step > 0
          ? (static_cast<uint64_t>(start) + k * ustep)
          : (static_cast<uint64_t>(start) - k * ustep);
      res.push_back(Value(static_cast<int64_t>(val)));
    }
    return res;
  }));

  return std::make_shared<Context>(std::move(globals));
}

inline std::shared_ptr<Context> Context::make(Value && values, const std::shared_ptr<Context> & parent) {
  return std::make_shared<Context>(values.is_null() ? Value::object() : std::move(values), parent, /*init_budget=*/true);
}

}  // namespace minja
