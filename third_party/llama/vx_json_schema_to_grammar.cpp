// JSON schema -> GBNF converter adapted for VoltaXceed (src/serve/grammar.cpp json_schema_to_gbnf / json_object_gbnf).
// Origin: llama.cpp common/json-schema-to-grammar.cpp (anyei/llamacpp-v100 commit d6c02899, pristine copy in
// third_party/llama/json-schema-to-grammar.*), MIT License, Copyright (c) 2023-2026 The ggml authors
// (third_party/llama/LICENSE).
// Changes from the original: namespace vx::gbnf; the llama.cpp common helpers (string_join / string_split /
// string_repeat) replaced by local ones; no llguidance branch; conversion warnings are kept in memory instead of printed
// to stderr; remote $ref fetching is never done (the fetch callback returns null, as in the original's default); the
// "char" primitive admits \u surrogate escapes only as a high + low pair; hardening bounds and validation added
// (kMaxSchemaDepth = 64, kMaxPatternDepth = 64, extract_bounded_i64 / kMaxSupportedInt, _errors + check_errors(),
// string-validated deduplicated type-array and upfront scalar/array type validation (kValidJsonTypes, <= 32 entries), reserved collision-free $ref rule naming across
// _add_rule()/_resolve_ref(), unmatched ']'/'}', empty '[]'/'[^]', balanced-paren, strict '{m,n}', lazy/chained/nullable
// quantifier guards, atomic UTF-8 code points, Unicode scalar/surrogate & inverted-range checks, JSON-sound positive &
// negated character classes/escapes in _visit_pattern(), iterative O(N) _build_object_rule() (<= 1024 total props,
// <= 256 optional props, root empty-property isolation & typed OptEntry), strict RFC 6901 pointer-based resolve_refs()
// with URI fragment percent-decoding, ~1/~0 unescaping, and root self-reference ("#"), skipping literal const/enum/default/examples/dependentRequired and property/definition/dependencies map keys (<= 1024 refs, <= 65536 copied nodes /
// 4 MiB copy budget), zero-copy visit() for items/oneOf/anyOf/properties, global visit/rule budgets (<= 65536 visit() calls,
// <= 16384 rules, <= 4 MiB emitted rule bytes), O(1) collision-free rule-suffix tracking in _add_rule()/_resolve_ref(),
// sound type-checked const/enum/oneOf/anyOf and full-type bounded allOf intersection (<= 256 components, <= 1024 deduplicated props, <= 4096 enum values, per-branch deduplicated
// enum intersection, nested allOf flattening, sibling properties merging, explicit errors on unsupported combinations),
// std::regex-free iterative sanitization/escaping (eliminating libstdc++ recursive std::regex stack overflow), and iterative linear-size UTF-8 /
// \uXXXX / surrogate-safe _not_strings() (capped at 2048 total code points, compressing hex complement ranges and
// hoisting shared escape/hex-complement/tail rules so even worst-case 2048-codepoint ASCII/BMP/astral keys stay within
// vx::gbnf::parser::kMaxGrammarElements)).
#include "vx_json_schema_to_grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

namespace vx::gbnf {

static bool extract_bounded_i64(const json & v, int64_t lo, int64_t hi, int64_t & out) {
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (hi < 0 || u > static_cast<uint64_t>(hi)) return false;
        const int64_t s = static_cast<int64_t>(u);
        if (s < lo) return false;
        out = s;
        return true;
    }
    if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        if (s < lo || s > hi) return false;
        out = s;
        return true;
    }
    if (v.is_number_float()) {
        const double d = v.get<double>();
        if (!std::isfinite(d) || std::trunc(d) != d) return false;
        if (d < -9007199254740992.0 || d > 9007199254740992.0) return false;
        const int64_t s = static_cast<int64_t>(d);
        if (s < lo || s > hi) return false;
        out = s;
        return true;
    }
    return false;
}

// local replacements of the llama.cpp common helpers
static std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::string result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result += separator;
        }
        result += values[i];
    }
    return result;
}

static std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);
    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }
    parts.push_back(str.substr(start));
    return parts;
}

static std::string string_repeat(const std::string & str, size_t n) {
    std::string result;
    result.reserve(str.size() * n);
    for (size_t i = 0; i < n; ++i) {
        result += str;
    }
    return result;
}

static std::string build_repetition(const std::string & item_rule, int min_items, int max_items, const std::string & separator_rule = "") {
    auto has_max = max_items >= 0;

    if (has_max && max_items == 0) {
        return "";
    }
    if (min_items == 0 && has_max && max_items == 1) {
        return item_rule + "?";
    }

    if (separator_rule.empty()) {
        if (min_items == 1 && !has_max) {
            return item_rule + "+";
        }
        if (min_items == 0 && !has_max) {
            return item_rule + "*";
        }
        return item_rule + "{" + std::to_string(min_items) + "," + (has_max ? std::to_string(max_items) : "") + "}";
    }

    auto result = item_rule + " " + build_repetition("(" + separator_rule + " " + item_rule + ")", min_items == 0 ? 0 : min_items - 1, has_max ? max_items - 1 : -1);
    if (min_items == 0) {
        result = "(" + result + ")?";
    }
    return result;
}

static void build_min_max_int(int64_t min_value, int64_t max_value, std::stringstream & out, int decimals_left = 16, bool top_level = true) {
    auto has_min = min_value != std::numeric_limits<int64_t>::min();
    auto has_max = max_value != std::numeric_limits<int64_t>::max();

    auto digit_range = [&](char from, char to) {
        out << "[";
        if (from == to) {
            out << from;
        } else {
            out << from << "-" << to;
        }
        out << "]";
    };
    auto more_digits = [&](int min_digits, int max_digits) {
        if (min_digits < 0 || (max_digits != std::numeric_limits<int>::max() && max_digits < min_digits)) {
            throw std::runtime_error("integer schema bounds exceed supported digit range");
        }
        out << "[0-9]";
        if (min_digits == max_digits && min_digits == 1) {
            return;
        }
        out << "{";
        out << min_digits;
        if (max_digits != min_digits) {
            out << ",";
            if (max_digits != std::numeric_limits<int>::max()) {
                out << max_digits;
            }
        }
        out << "}";
    };
    std::function<void(const std::string_view &, const std::string_view &)> uniform_range =
        [&](const std::string_view & from, const std::string_view & to) {
            size_t i = 0;
            while (i < from.length() && i < to.length() && from[i] == to[i]) {
                i++;
            }
            if (i > 0) {
                out << "\"" << from.substr(0, i) << "\"";
            }
            if (i < from.length() && i < to.length()) {
                if (i > 0) {
                    out << " ";
                }
                auto sub_len = from.length() - i - 1;
                if (sub_len > 0) {
                    auto from_sub = from.substr(i + 1);
                    auto to_sub = to.substr(i + 1);
                    auto sub_zeros = string_repeat("0", sub_len);
                    auto sub_nines = string_repeat("9", sub_len);

                    auto to_reached = false;
                    out << "(";
                    if (from_sub == sub_zeros) {
                        digit_range(from[i], to[i] - 1);
                        out << " ";
                        more_digits(sub_len, sub_len);
                    } else {
                        out << "[" << from[i] << "] ";
                        out << "(";
                        uniform_range(from_sub, sub_nines);
                        out << ")";
                        if (from[i] < to[i] - 1) {
                            out << " | ";
                            if (to_sub == sub_nines) {
                                digit_range(from[i] + 1, to[i]);
                                to_reached = true;
                            } else {
                                digit_range(from[i] + 1, to[i] - 1);
                            }
                            out << " ";
                            more_digits(sub_len, sub_len);
                        }
                    }
                    if (!to_reached) {
                        out << " | ";
                        digit_range(to[i], to[i]);
                        out << " ";
                        uniform_range(sub_zeros, to_sub);
                    }
                    out << ")";
                } else {
                    out << "[" << from[i] << "-" << to[i] << "]";
                }
            }
        };

    if (has_min && has_max) {
        if (min_value < 0 && max_value < 0) {
            out << "\"-\" (";
            build_min_max_int(-max_value, -min_value, out, decimals_left, /* top_level= */ true);
            out << ")";
            return;
        }

        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(0, -min_value, out, decimals_left, /* top_level= */ true);
            out << ") | ";
            min_value = 0;
        }

        auto min_s = std::to_string(min_value);
        auto max_s = std::to_string(max_value);
        auto min_digits = min_s.length();
        auto max_digits = max_s.length();

        for (auto digits = min_digits; digits < max_digits; digits++) {
            uniform_range(min_s, string_repeat("9", digits));
            min_s = "1" + string_repeat("0", digits);
            out << " | ";
        }
        uniform_range(min_s, max_s);
        return;
    }

    (void)top_level;
    auto less_decimals = std::max(decimals_left - 1, 1);

    if (has_min) {
        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(1, -min_value, out, decimals_left, /* top_level= */ true);
            out << ") | [0] | [1-9] ";
            more_digits(0, less_decimals);
        } else if (min_value == 0) {
            out << "[0] | [1-9] ";
            more_digits(0, less_decimals);
        } else {
            const auto min_s = std::to_string(min_value);
            const auto len = min_s.length();
            uniform_range(min_s, string_repeat("9", len));
            if (static_cast<int>(len) < decimals_left) {
                out << " | [1-9] ";
                more_digits(static_cast<int>(len), decimals_left - 1);
            }
        }
        return;
    }

    if (has_max) {
        if (max_value >= 0) {
            out << "\"-\" [1-9] ";
            more_digits(0, less_decimals);
            out << " | ";
            build_min_max_int(0, max_value, out, decimals_left, /* top_level= */ true);
        } else {
            out << "\"-\" (";
            build_min_max_int(-max_value, std::numeric_limits<int64_t>::max(), out, decimals_left, /* top_level= */ true);
            out << ")";
        }
        return;
    }

    throw std::runtime_error("At least one of min_value or max_value must be set");
}

const std::string SPACE_RULE = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
    std::string content;
    std::vector<std::string> deps;
};

static std::unordered_map<std::string, BuiltinRule> PRIMITIVE_RULES = {
    {"boolean", {"(\"true\" | \"false\")", {}}},
    {"decimal-part", {"[0-9]{1,16}", {}}},
    {"integral-part", {"[0] | [1-9] [0-9]{0,15}", {}}},
    {"number", {"(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", {"integral-part", "decimal-part"}}},
    {"integer", {"(\"-\"? integral-part)", {"integral-part"}}},
    {"value", {"object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null"}}},
    {"object", {"\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", {"string", "value"}}},
    {"array", {"\"[\" space ( value (\",\" space value)* )? space \"]\"", {"value"}}},
    {"uuid", {"\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", {}}},
    // VoltaXceed: \u escapes of UTF-16 surrogates only as a high + low pair (strict parsers reject lone surrogates);
    // original: "[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})"
    {"char",   {"[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" ([0-9a-cA-CefEF] [0-9a-fA-F]{3} | [dD] [0-7] [0-9a-fA-F]{2} | [dD] [89abAB] [0-9a-fA-F]{2} \"\\\\u\" [dD] [c-fC-F] [0-9a-fA-F]{2}))", {}}},
    {"string", {"\"\\\"\" char* \"\\\"\"", {"char"}}},
    {"null", {"\"null\"", {}}},
};

static std::unordered_map<std::string, BuiltinRule> STRING_FORMAT_RULES = {
    {"date", {"[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {}}},
    {"time", {"([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {}}},
    {"date-time", {"date \"T\" time", {"date", "time"}}},
    {"date-string", {"\"\\\"\" date \"\\\"\"", {"date"}}},
    {"time-string", {"\"\\\"\" time \"\\\"\"", {"time"}}},
    {"date-time-string", {"\"\\\"\" date-time \"\\\"\"", {"date-time"}}}
};

static bool is_reserved_name(const std::string & name) {
    static const std::unordered_set<std::string> RESERVED_NAMES = [] {
        std::unordered_set<std::string> s;
        s.insert("root");
        s.insert("vxroot");
        for (const auto & p : PRIMITIVE_RULES) {
            s.insert(p.first);
        }
        for (const auto & p : STRING_FORMAT_RULES) {
            s.insert(p.first);
        }
        return s;
    }();
    return RESERVED_NAMES.find(name) != RESERVED_NAMES.end();
}

static std::unordered_set<char> NON_LITERAL_SET = {'|', '.', '(', ')', '[', ']', '{', '}', '*', '+', '?', '^', '$'};
static std::unordered_set<char> ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS = {'^', '$', '.', '[', ']', '(', ')', '|', '{', '}', '*', '+', '?', '-', '/'};

// Iterative O(N) replacement for [^a-zA-Z0-9-]+ -> "-" (avoids libstdc++ std::regex recursive DFS stack overflow).
static std::string sanitize_rule_name(const std::string & input, size_t max_len = 128) {
    std::string out;
    out.reserve(std::min(input.size(), max_len));
    bool in_invalid = false;
    for (unsigned char uc : input) {
        const bool ok = (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') ||
                        (uc >= '0' && uc <= '9') || uc == '-';
        if (ok) {
            in_invalid = false;
            if (out.size() < max_len) out.push_back(static_cast<char>(uc));
        } else if (!in_invalid) {
            in_invalid = true;
            if (out.size() < max_len) out.push_back('-');
        }
    }
    return out;
}

static bool is_uuid_format(const std::string & fmt) {
    if (fmt == "uuid") return true;
    return fmt.size() == 5 && fmt.compare(0, 4, "uuid") == 0 && fmt[4] >= '1' && fmt[4] <= '5';
}

static bool accumulate_json_weight(const json & root, size_t & total_nodes, size_t & total_str_bytes,
                                   size_t max_nodes, size_t max_str_bytes) {
    std::vector<const json *> stack;
    stack.push_back(&root);
    while (!stack.empty()) {
        const json * cur = stack.back();
        stack.pop_back();
        if (++total_nodes > max_nodes) return false;
        if (cur->is_string()) {
            const size_t sz = cur->get_ref<const std::string &>().size();
            if (sz > max_str_bytes - total_str_bytes) return false;
            total_str_bytes += sz;
        } else if (cur->is_object()) {
            for (const auto & kv : cur->items()) {
                if (kv.key().size() > max_str_bytes - total_str_bytes) return false;
                total_str_bytes += kv.key().size();
                stack.push_back(&kv.value());
            }
        } else if (cur->is_array()) {
            for (const auto & elem : *cur) {
                stack.push_back(&elem);
            }
        }
    }
    return true;
}

static std::string format_literal(const std::string & literal) {
    std::string out;
    out.reserve(literal.size() + 2);
    out.push_back('"');
    for (char c : literal) {
        switch (c) {
            case '\r': out += "\\r"; break;
            case '\n': out += "\\n"; break;
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            default:   out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

std::string gbnf_format_literal(const std::string & literal) { return format_literal(literal); }

class common_schema_converter {
private:
    friend class common_schema_info;
    friend std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options);
    std::function<json(const std::string &)> _fetch_json;
    bool _dotall;
    std::map<std::string, std::string> _rules;
    std::unordered_map<std::string, json> _refs;
    std::unordered_set<std::string> _refs_being_resolved;
    std::unordered_map<std::string, std::string> _resolved_ref_names;
    std::unordered_set<std::string> _claimed_ref_names;
    std::unordered_map<std::string, size_t> _next_rule_suffix;
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> _rules_by_base_and_body;
    std::unordered_map<std::string, size_t> _next_ref_suffix;
    struct ErrorEntry {
        std::string msg;
        bool unsatisfiable = false;
    };
    struct ErrorLog {
        std::vector<ErrorEntry> items;
        bool empty() const { return items.empty(); }
        size_t size() const { return items.size(); }
        void resize(size_t n) { items.resize(n); }
        void push_back(std::string msg) { items.push_back(ErrorEntry{std::move(msg), false}); }
        void push_unsatisfiable(std::string msg) { items.push_back(ErrorEntry{std::move(msg), true}); }
        bool all_unsatisfiable_from(size_t pos) const {
            if (pos >= items.size()) return false;
            for (size_t i = pos; i < items.size(); ++i) {
                if (!items[i].unsatisfiable) return false;
            }
            return true;
        }
        std::vector<std::string> messages() const {
            std::vector<std::string> out;
            out.reserve(items.size());
            for (const auto & e : items) out.push_back(e.msg);
            return out;
        }
    };
    ErrorLog _errors;
    std::vector<std::string> _warnings;
    int _non_prunable_depth = 0;
    struct NonPrunableGuard {
        int & depth;
        bool active;
        NonPrunableGuard(int & d, bool a = true) : depth(d), active(a) {
            if (active) ++depth;
        }
        ~NonPrunableGuard() {
            if (active) --depth;
        }
        NonPrunableGuard(const NonPrunableGuard &) = delete;
        NonPrunableGuard & operator=(const NonPrunableGuard &) = delete;
    };
    struct ResetNonPrunableGuard {
        int & depth;
        int saved;
        explicit ResetNonPrunableGuard(int & d) : depth(d), saved(d) {
            depth = 0;
        }
        ~ResetNonPrunableGuard() {
            depth = saved;
        }
        ResetNonPrunableGuard(const ResetNonPrunableGuard &) = delete;
        ResetNonPrunableGuard & operator=(const ResetNonPrunableGuard &) = delete;
    };
    struct RuleJournal {
        std::vector<std::string> rules_added;
        std::vector<std::pair<std::string, std::string>> bb_added;
        std::vector<std::string> resolved_refs_added;
        std::vector<std::string> claimed_refs_added;
    };
    RuleJournal _journal;
    struct JournalMark {
        size_t rules_n;
        size_t bb_n;
        size_t resolved_refs_n;
        size_t claimed_refs_n;
        size_t total_rule_bytes;
    };
    JournalMark _mark_journal() const {
        return JournalMark{
            _journal.rules_added.size(),
            _journal.bb_added.size(),
            _journal.resolved_refs_added.size(),
            _journal.claimed_refs_added.size(),
            _total_rule_bytes
        };
    }
    void _rollback_journal(const JournalMark & m) {
        while (_journal.rules_added.size() > m.rules_n) {
            _rules.erase(_journal.rules_added.back());
            _journal.rules_added.pop_back();
        }
        while (_journal.bb_added.size() > m.bb_n) {
            const auto & p = _journal.bb_added.back();
            auto bit = _rules_by_base_and_body.find(p.first);
            if (bit != _rules_by_base_and_body.end()) {
                bit->second.erase(p.second);
            }
            _journal.bb_added.pop_back();
        }
        while (_journal.resolved_refs_added.size() > m.resolved_refs_n) {
            _resolved_ref_names.erase(_journal.resolved_refs_added.back());
            _journal.resolved_refs_added.pop_back();
        }
        while (_journal.claimed_refs_added.size() > m.claimed_refs_n) {
            _claimed_ref_names.erase(_journal.claimed_refs_added.back());
            _journal.claimed_refs_added.pop_back();
        }
        _total_rule_bytes = m.total_rule_bytes;
    }
    void _fail_unsatisfiable(const std::string & msg) {
        if (_non_prunable_depth > 0) {
            _errors.push_back(msg);
        } else {
            _errors.push_unsatisfiable(msg);
        }
    }
    int _visit_depth = 0;
    size_t _visit_calls = 0;
    size_t _copied_nodes = 0;
    size_t _copied_str_bytes = 0;
    size_t _total_rule_bytes = 0;
    static constexpr int kMaxSchemaDepth = 64;
    static constexpr size_t kMaxVisitCalls = 65536;
    static constexpr size_t kMaxCopiedNodes = 65536;
    static constexpr size_t kMaxCopiedStrBytes = 4u * 1024u * 1024u;
    static constexpr size_t kMaxRules = 16384;
    static constexpr size_t kMaxRuleBytes = 4u * 1024u * 1024u;

    std::string _add_rule(const std::string & name, const std::string & rule) {
        std::string esc_name = sanitize_rule_name(name);
        auto is_taken = [&](const std::string & k) {
            if (_claimed_ref_names.find(k) != _claimed_ref_names.end()) {
                return true;
            }
            auto it = _rules.find(k);
            return it != _rules.end() && it->second != rule;
        };
        auto insert_rule = [&](const std::string & k) -> std::string {
            auto it = _rules.find(k);
            if (it != _rules.end()) {
                return k;
            }
            if (_rules.size() >= kMaxRules || rule.size() > kMaxRuleBytes || _total_rule_bytes > kMaxRuleBytes - rule.size()) {
                _errors.push_back("Generated grammar exceeds maximum rule count or byte budget");
                return k;
            }
            _total_rule_bytes += rule.size();
            if (_rules.emplace(k, rule).second) {
                _journal.rules_added.push_back(k);
            }
            if (_rules_by_base_and_body[esc_name].emplace(rule, k).second) {
                _journal.bb_added.emplace_back(esc_name, rule);
            }
            return k;
        };
        if (!is_taken(esc_name)) {
            return insert_rule(esc_name);
        }
        auto bit = _rules_by_base_and_body.find(esc_name);
        if (bit != _rules_by_base_and_body.end()) {
            auto rit = bit->second.find(rule);
            if (rit != bit->second.end() && !is_taken(rit->second)) {
                return insert_rule(rit->second);
            }
        }
        size_t & i = _next_rule_suffix[esc_name];
        while (is_taken(esc_name + std::to_string(i))) {
            i++;
        }
        const std::string cand = esc_name + std::to_string(i++);
        const std::string out = insert_rule(cand);
        auto oit = _rules.find(out);
        if (oit != _rules.end() && oit->second == rule) {
            if (_rules_by_base_and_body[esc_name].emplace(rule, out).second) {
                _journal.bb_added.emplace_back(esc_name, rule);
            }
        }
        return out;
    }

    std::string _generate_union_rule(const std::string & name, const std::vector<const json *> & alt_schemas) {
        std::vector<std::string> rules;
        rules.reserve(alt_schemas.size());
        std::vector<ErrorEntry> first_branch_err;
        {
            ResetNonPrunableGuard rng(_non_prunable_depth);
            for (size_t i = 0; i < alt_schemas.size(); i++) {
                const JournalMark branch_mark = _mark_journal();
                const size_t errs_before = _errors.size();
                std::string alt_rule = visit(*alt_schemas[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i));
                if (_errors.size() == errs_before && !alt_rule.empty()) {
                    rules.push_back(std::move(alt_rule));
                } else if (_errors.size() > errs_before) {
                    // Prune ONLY proven-unsatisfiable branches; every hard/syntax/unsupported/budget error fails closed.
                    if (!_errors.all_unsatisfiable_from(errs_before)) {
                        return "";
                    }
                    if (first_branch_err.empty()) {
                        first_branch_err.assign(_errors.items.begin() + static_cast<std::ptrdiff_t>(errs_before), _errors.items.end());
                    }
                    _errors.resize(errs_before);
                    _rollback_journal(branch_mark);
                } else {
                    _rollback_journal(branch_mark);
                }
            }
        }
        if (rules.empty()) {
            if (!first_branch_err.empty()) {
                if (_non_prunable_depth > 0) {
                    for (auto & e : first_branch_err) e.unsatisfiable = false;
                }
                _errors.items.insert(_errors.items.end(), first_branch_err.begin(), first_branch_err.end());
            } else {
                _fail_unsatisfiable("Union schema has no satisfiable branch");
            }
            return "";
        }
        return string_join(rules, " | ");
    }

    std::string _visit_pattern(const std::string & pattern, const std::string & name) {
        if (pattern.length() < 2 || !(pattern.front() == '^' && pattern.back() == '$')) {
            _errors.push_back("Pattern must start with '^' and end with '$'");
            return "";
        }
        std::string sub_pattern = pattern.substr(1, pattern.length() - 2);
        std::unordered_map<std::string, std::string> sub_rule_ids;

        size_t i = 0;
        size_t length = sub_pattern.length();

        struct SeqItem {
            std::string text;
            bool is_literal = false;
            bool is_quantified = false;
            bool lazy_applied = false;
            bool is_nullable = false;
        };
        auto to_rule = [&](const SeqItem & ls) {
            return ls.is_literal ? "\"" + ls.text + "\"" : ls.text;
        };
        auto parse_nonneg_digits = [](const std::string & s, int & out) -> bool {
            if (s.empty()) return false;
            int64_t val = 0;
            for (char ch : s) {
                if (ch < '0' || ch > '9') return false;
                val = val * 10 + (ch - '0');
                if (val > std::numeric_limits<int>::max()) return false;
            }
            out = static_cast<int>(val);
            return true;
        };
        auto decode_utf8_cp = [](const std::string & s, size_t pos, uint32_t & cp_out) -> size_t {
            const size_t n = s.size();
            if (pos >= n) return 0;
            const unsigned char b0 = static_cast<unsigned char>(s[pos]);
            if (b0 < 0x80u) {
                cp_out = b0;
                return 1;
            }
            if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
                const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
                if ((b1 & 0xC0u) == 0x80u) {
                    const uint32_t v = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                    if (v >= 0x80u) { cp_out = v; return 2; }
                }
                return 0;
            }
            if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
                const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
                const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                    const uint32_t v = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                    if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) { cp_out = v; return 3; }
                }
                return 0;
            }
            if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
                const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
                const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
                const unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                    const uint32_t v = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                    if (v >= 0x10000u && v <= 0x10FFFFu) { cp_out = v; return 4; }
                }
                return 0;
            }
            return 0;
        };
        auto is_valid_unicode_scalar = [](uint32_t cp) {
            return cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu);
        };
        auto format_gbnf_class_cp = [](uint32_t cp) -> std::string {
            switch (cp) {
                case '\\': return "\\\\";
                case ']':  return "\\]";
                case '[':  return "\\[";
                case '"':  return "\\\"";
                case '-':  return "\\x2d";
                case '^':  return "\\x5e";
                case '\n': return "\\n";
                case '\r': return "\\r";
                case '\t': return "\\t";
                default: {
                    char buf[16];
                    if (cp < 0x20u || cp == 0x7Fu) {
                        std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(cp));
                        return std::string(buf);
                    }
                    if (cp < 0x7Fu) {
                        return std::string(1, static_cast<char>(cp));
                    }
                    if (cp <= 0xFFFFu) {
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(cp));
                        return std::string(buf);
                    }
                    std::snprintf(buf, sizeof(buf), "\\U%08x", static_cast<unsigned>(cp));
                    return std::string(buf);
                }
            }
        };
        auto format_json_escape_atom = [](uint32_t cp) -> std::string {
            if (cp == '"') return "\"\\\\\\\"\"";
            if (cp == '\\') return "\"\\\\\\\\\"";
            if (cp == '\b') return "\"\\\\b\"";
            if (cp == '\f') return "\"\\\\f\"";
            if (cp == '\n') return "\"\\\\n\"";
            if (cp == '\r') return "\"\\\\r\"";
            if (cp == '\t') return "\"\\\\t\"";
            char buf[16];
            std::snprintf(buf, sizeof(buf), "\"\\\\u%04x\"", static_cast<unsigned>(cp));
            return std::string(buf);
        };
        int pattern_depth = 0;
        static constexpr int kMaxPatternDepth = 64;
        std::function<SeqItem(bool)> transform = [&](bool expect_close) -> SeqItem {
            if (pattern_depth >= kMaxPatternDepth) {
                _errors.push_back("Pattern nesting depth exceeds limit");
                i = length;
                return SeqItem{};
            }
            struct PDepth {
                int & d;
                explicit PDepth(int & v) : d(v) { ++d; }
                ~PDepth() { --d; }
            } pd{pattern_depth};
            std::vector<SeqItem> seq;

            auto get_dot = [&]() {
                std::string rule;
                if (_dotall) {
                    rule = "[^\"\\\\\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" ([0-9a-cA-CefEF] [0-9a-fA-F]{3} | [dD] [0-7] [0-9a-fA-F]{2} | [dD] [89abAB] [0-9a-fA-F]{2} \"\\\\u\" [dD] [c-fC-F] [0-9a-fA-F]{2}))";
                } else {
                    rule = "[^\"\\\\\\x00-\\x1F\\u2028\\u2029] | [\\\\] [\"\\\\bft]";
                }
                return _add_rule("dot", rule);
            };

            // Joins the sequence, merging consecutive literals together and computing overall nullability.
            auto join_seq = [&]() -> SeqItem {
                bool any_alt_nullable = false;
                bool cur_alt_nullable = true;
                std::vector<SeqItem> ret;

                std::string literal;
                auto flush_literal = [&]() {
                    if (literal.empty()) {
                        return false;
                    }
                    ret.push_back(SeqItem{literal, true, false, false, false});
                    literal.clear();
                    return true;
                };

                for (const auto & item : seq) {
                    if (!item.is_literal && item.text == "|") {
                        flush_literal();
                        if (cur_alt_nullable) any_alt_nullable = true;
                        cur_alt_nullable = true;
                        ret.push_back(item);
                    } else if (item.is_literal) {
                        literal += item.text;
                        if (!item.text.empty()) cur_alt_nullable = false;
                    } else {
                        flush_literal();
                        if (!item.is_nullable) cur_alt_nullable = false;
                        if (!item.text.empty()) ret.push_back(item);
                    }
                }
                flush_literal();
                if (cur_alt_nullable) any_alt_nullable = true;

                std::vector<std::string> results;
                results.reserve(ret.size());
                for (const auto & item : ret) {
                    results.push_back(to_rule(item));
                }
                return SeqItem{string_join(results, " "), false, false, false, any_alt_nullable};
            };

            while (i < length) {
                const size_t prev_i = i;
                char c = sub_pattern[i];
                if (c == '.') {
                    seq.push_back(SeqItem{get_dot(), false, false, false, false});
                    i++;
                } else if (c == '^' || c == '$') {
                    _errors.push_back("Unsupported interior anchor '^'/'$' in pattern");
                    return SeqItem{};
                } else if (c == '(') {
                    i++;
                    if (i < length && sub_pattern[i] == '?') {
                        if (i + 1 < length && sub_pattern[i + 1] == ':') {
                            i += 2; // skip "?:" for non-capturing group, treat as regular group
                        } else if (i + 2 < length && sub_pattern[i + 1] == '<' &&
                                   sub_pattern[i + 2] != '=' && sub_pattern[i + 2] != '!') {
                            // ECMA-262 named capturing group (?<name>...): validate identifier & treat as regular group
                            size_t j = i + 2;
                            auto is_id_start = [](char ch) {
                                return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_' || ch == '$';
                            };
                            auto is_id_cont = [&](char ch) {
                                return is_id_start(ch) || (ch >= '0' && ch <= '9');
                            };
                            if (j >= length || !is_id_start(sub_pattern[j])) {
                                _errors.push_back("Malformed named capture group in pattern");
                                return SeqItem{};
                            }
                            ++j;
                            while (j < length && is_id_cont(sub_pattern[j])) ++j;
                            if (j >= length || sub_pattern[j] != '>') {
                                _errors.push_back("Malformed named capture group in pattern");
                                return SeqItem{};
                            }
                            i = j + 1;
                        } else {
                            // Lookahead/lookbehind (?=, ?!, ?<=, ?<!) and inline flags (?i:...) cannot be enforced soundly in GBNF
                            _errors.push_back("Unsupported pattern group syntax '(?...'");
                            return SeqItem{};
                        }
                    }
                    SeqItem inner = transform(true);
                    seq.push_back(SeqItem{"(" + to_rule(inner) + ")", false, false, false, inner.is_nullable});
                } else if (c == ')') {
                    i++;
                    if (!expect_close) {
                        _errors.push_back("Unbalanced parentheses");
                    }
                    return join_seq();
                } else if (c == ']' || c == '}') {
                    // Unmatched closing bracket/brace is a literal character in non-unicode ECMA-262 regexes;
                    // handle explicitly so NON_LITERAL_SET cannot stall the loop.
                    seq.push_back(SeqItem{std::string(1, c), true, false, false, false});
                    i++;
                } else if (c == '[') {
                    i++;
                    const bool negated = (i < length && sub_pattern[i] == '^');
                    if (negated) i++;
                    struct ClassAtom {
                        bool is_shorthand = false;
                        bool is_unescaped_dash = false;
                        char shorthand = 0;
                        uint32_t cp = 0;
                    };
                    std::vector<ClassAtom> atoms;
                    auto is_hex_ch = [](char ch) {
                        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
                    };
                    while (i < length && sub_pattern[i] != ']') {
                        if (sub_pattern[i] == '\\') {
                            if (i + 1 >= length) {
                                _errors.push_back("Trailing backslash in character class");
                                i++;
                                break;
                            }
                            const char next = sub_pattern[i + 1];
                            if (next == 'd' || next == 'w' || next == 's') {
                                atoms.push_back(ClassAtom{true, false, next, 0});
                                i += 2;
                            } else if (next == '-' || next == '^' || next == '\\' || next == '"' || next == '[' || next == ']') {
                                atoms.push_back(ClassAtom{false, false, 0, static_cast<unsigned char>(next)});
                                i += 2;
                            } else if (next == 'b') {
                                atoms.push_back(ClassAtom{false, false, 0, 0x08u});
                                i += 2;
                            } else if (next == 'f') {
                                atoms.push_back(ClassAtom{false, false, 0, 0x0Cu});
                                i += 2;
                            } else if (next == 'n') {
                                atoms.push_back(ClassAtom{false, false, 0, 0x0Au});
                                i += 2;
                            } else if (next == 'r') {
                                atoms.push_back(ClassAtom{false, false, 0, 0x0Du});
                                i += 2;
                            } else if (next == 't') {
                                atoms.push_back(ClassAtom{false, false, 0, 0x09u});
                                i += 2;
                            } else if (next == 'x' || next == 'u' || next == 'U') {
                                const size_t nd = (next == 'x') ? 2u : (next == 'u') ? 4u : 8u;
                                bool ok_hex = (i + 2 + nd <= length);
                                uint32_t cp = 0;
                                for (size_t k = 0; ok_hex && k < nd; ++k) {
                                    const char h = sub_pattern[i + 2 + k];
                                    if (!is_hex_ch(h)) {
                                        ok_hex = false;
                                        break;
                                    }
                                    const uint32_t d = (h >= '0' && h <= '9') ? static_cast<uint32_t>(h - '0')
                                                     : (h >= 'a' && h <= 'f') ? static_cast<uint32_t>(10 + h - 'a')
                                                                              : static_cast<uint32_t>(10 + h - 'A');
                                    cp = (cp << 4) | d;
                                }
                                if (!ok_hex) {
                                    _errors.push_back("Invalid hex escape in character class");
                                    return SeqItem{};
                                }
                                if (!is_valid_unicode_scalar(cp)) {
                                    _errors.push_back("Invalid Unicode scalar value in pattern");
                                    return SeqItem{};
                                }
                                atoms.push_back(ClassAtom{false, false, 0, cp});
                                i += 2 + nd;
                            } else {
                                uint32_t cp = 0;
                                const size_t clen = decode_utf8_cp(sub_pattern, i + 1, cp);
                                if (clen == 0) {
                                    _errors.push_back("Invalid UTF-8 in character class");
                                    return SeqItem{};
                                }
                                if (clen == 1 && std::isalnum(static_cast<unsigned char>(next))) {
                                    _errors.push_back("Unsupported escape in character class");
                                    return SeqItem{};
                                }
                                atoms.push_back(ClassAtom{false, false, 0, cp});
                                i += 1 + clen;
                            }
                        } else {
                            uint32_t cp = 0;
                            const size_t clen = decode_utf8_cp(sub_pattern, i, cp);
                            if (clen == 0) {
                                _errors.push_back("Invalid UTF-8 in character class");
                                return SeqItem{};
                            }
                            atoms.push_back(ClassAtom{false, clen == 1 && cp == '-', 0, cp});
                            i += clen;
                        }
                    }
                    if (i >= length) {
                        _errors.push_back("Unbalanced square brackets");
                        return SeqItem{};
                    }
                    i++;
                    if (atoms.empty()) {
                        if (!negated) {
                            _errors.push_back("Empty character class in pattern");
                            return SeqItem{};
                        }
                        seq.push_back(SeqItem{
                            _add_rule("any-char",
                                      "[^\"\\\\\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" ([0-9a-cA-CefEF] [0-9a-fA-F]{3} | [dD] [0-7] [0-9a-fA-F]{2} | [dD] [89abAB] [0-9a-fA-F]{2} \"\\\\u\" [dD] [c-fC-F] [0-9a-fA-F]{2}))"),
                            false, false, false, false});
                    } else {
                        std::vector<std::pair<uint32_t, uint32_t>> ranges;
                        auto push_shorthand = [&](char sh) {
                            if (sh == 'd') {
                                ranges.emplace_back('0', '9');
                            } else if (sh == 'w') {
                                ranges.emplace_back('0', '9');
                                ranges.emplace_back('A', 'Z');
                                ranges.emplace_back('_', '_');
                                ranges.emplace_back('a', 'z');
                            } else if (sh == 's') {
                                ranges.emplace_back('\t', '\r');        // \t, \n, \v, \f, \r
                                ranges.emplace_back(' ', ' ');
                                ranges.emplace_back(0x00A0u, 0x00A0u);  // NBSP
                                ranges.emplace_back(0x1680u, 0x1680u);  // OGHAM SPACE MARK
                                ranges.emplace_back(0x2000u, 0x200Au);  // EN QUAD .. HAIR SPACE
                                ranges.emplace_back(0x2028u, 0x2029u);  // LINE / PARAGRAPH SEPARATOR
                                ranges.emplace_back(0x202Fu, 0x202Fu);  // NARROW NO-BREAK SPACE
                                ranges.emplace_back(0x205Fu, 0x205Fu);  // MEDIUM MATHEMATICAL SPACE
                                ranges.emplace_back(0x3000u, 0x3000u);  // IDEOGRAPHIC SPACE
                                ranges.emplace_back(0xFEFFu, 0xFEFFu);  // BOM / ZWNBSP
                            }
                        };
                        for (size_t k = 0; k < atoms.size(); ) {
                            if (!atoms[k].is_shorthand &&
                                k + 2 < atoms.size() &&
                                atoms[k + 1].is_unescaped_dash &&
                                !atoms[k + 2].is_shorthand) {
                                if (atoms[k].cp > atoms[k + 2].cp) {
                                    _errors.push_back("Invalid character range in pattern");
                                    return SeqItem{};
                                }
                                ranges.emplace_back(atoms[k].cp, atoms[k + 2].cp);
                                k += 3;
                            } else if (atoms[k].is_shorthand) {
                                push_shorthand(atoms[k].shorthand);
                                k++;
                            } else {
                                ranges.emplace_back(atoms[k].cp, atoms[k].cp);
                                k++;
                            }
                        }
                        if (negated) {
                            std::string body;
                            for (const auto & rg : ranges) {
                                if (rg.first == rg.second) {
                                    body += format_gbnf_class_cp(rg.first);
                                } else {
                                    body += format_gbnf_class_cp(rg.first) + "-" + format_gbnf_class_cp(rg.second);
                                }
                            }
                            seq.push_back(SeqItem{"[^\"\\\\\\x00-\\x1F" + body + "]", false, false, false, false});
                        } else {
                            // Positive character class in JSON strings: subtract raw-illegal code points
                            // ({0x00..0x1F, '"', '\\'}) from the raw GBNF class and union valid JSON escapes.
                            std::vector<uint32_t> json_esc_cps;
                            auto add_json_esc_if_covered = [&](uint32_t cp) {
                                for (const auto & rg : ranges) {
                                    if (rg.first <= cp && cp <= rg.second) {
                                        json_esc_cps.push_back(cp);
                                        return;
                                    }
                                }
                            };
                            for (uint32_t cp = 0; cp <= 0x1Fu; ++cp) add_json_esc_if_covered(cp);
                            add_json_esc_if_covered('"');
                            add_json_esc_if_covered('\\');

                            std::vector<std::pair<uint32_t, uint32_t>> raw_ranges;
                            auto emit_minus_single = [&](uint32_t lo, uint32_t hi, uint32_t excl,
                                                         std::vector<std::pair<uint32_t, uint32_t>> & dst) {
                                if (lo > hi) return;
                                if (excl < lo || excl > hi) {
                                    dst.emplace_back(lo, hi);
                                } else {
                                    if (lo < excl) dst.emplace_back(lo, excl - 1);
                                    if (excl < hi) dst.emplace_back(excl + 1, hi);
                                }
                            };
                            for (const auto & rg : ranges) {
                                uint32_t lo = rg.first < 0x20u ? 0x20u : rg.first;
                                uint32_t hi = rg.second;
                                if (lo > hi) continue;
                                std::vector<std::pair<uint32_t, uint32_t>> tmp;
                                emit_minus_single(lo, hi, '"', tmp);
                                for (const auto & seg : tmp) {
                                    emit_minus_single(seg.first, seg.second, '\\', raw_ranges);
                                }
                            }

                            std::vector<std::string> branches;
                            if (!raw_ranges.empty()) {
                                std::string raw_body;
                                for (const auto & rg : raw_ranges) {
                                    if (rg.first == rg.second) {
                                        raw_body += format_gbnf_class_cp(rg.first);
                                    } else {
                                        raw_body += format_gbnf_class_cp(rg.first) + "-" + format_gbnf_class_cp(rg.second);
                                    }
                                }
                                branches.push_back("[" + raw_body + "]");
                            }
                            for (uint32_t cp : json_esc_cps) {
                                branches.push_back(format_json_escape_atom(cp));
                            }
                            if (branches.empty()) {
                                _errors.push_back("Empty character class in pattern");
                                return SeqItem{};
                            }
                            std::string cls_rule = branches.size() == 1
                                ? branches[0]
                                : ("(" + string_join(branches, " | ") + ")");
                            seq.push_back(SeqItem{cls_rule, false, false, false, false});
                        }
                    }
                } else if (c == '|') {
                    seq.push_back(SeqItem{"|", false, false, false, false});
                    i++;
                } else if (c == '*' || c == '+' || c == '?') {
                    if (seq.empty() || (!seq.back().is_literal && seq.back().text == "|")) {
                        _errors.push_back("Quantifier without preceding expression");
                        return SeqItem{};
                    }
                    if (seq.back().is_quantified) {
                        if (c == '?' && !seq.back().lazy_applied) {
                            // Lazy modifier (*?, +?, ??, {m,n}?): identical matched language.
                            seq.back().lazy_applied = true;
                            i++;
                            continue;
                        }
                        _errors.push_back("Chained quantifier in pattern");
                        return SeqItem{};
                    }
                    if (!seq.back().is_literal && seq.back().text.empty()) {
                        _errors.push_back("Quantifier without preceding expression");
                        return SeqItem{};
                    }
                    if ((c == '*' || c == '+') && seq.back().is_nullable) {
                        if (seq.back().text == "()") {
                            seq.back() = SeqItem{"", false, true, false, true};
                            i++;
                            continue;
                        }
                        _errors.push_back("Quantifier applied to nullable expression");
                        return SeqItem{};
                    }
                    seq.back().text = to_rule(seq.back()) + c;
                    seq.back().is_literal = false;
                    seq.back().is_quantified = true;
                    seq.back().is_nullable = (c == '*' || c == '?') || seq.back().is_nullable;
                    i++;
                } else if (c == '{') {
                    std::string curly_brackets = std::string(1, c);
                    i++;
                    while (i < length && sub_pattern[i] != '}') {
                        curly_brackets += sub_pattern[i];
                        i++;
                    }
                    if (i >= length) {
                        _errors.push_back("Unbalanced curly brackets");
                        return SeqItem{};
                    }
                    curly_brackets += '}';
                    i++;
                    auto nums = string_split(curly_brackets.substr(1, curly_brackets.length() - 2), ",");
                    int min_times = 0;
                    int max_times = -1;
                    bool has_max = false;
                    if (nums.size() == 1) {
                        if (!parse_nonneg_digits(nums[0], min_times)) {
                            _errors.push_back("Invalid number in curly brackets");
                            return SeqItem{};
                        }
                        max_times = min_times;
                        has_max = true;
                    } else if (nums.size() == 2) {
                        if (!parse_nonneg_digits(nums[0], min_times)) {
                            _errors.push_back("Invalid number in curly brackets");
                            return SeqItem{};
                        }
                        if (!nums[1].empty()) {
                            if (!parse_nonneg_digits(nums[1], max_times)) {
                                _errors.push_back("Invalid number in curly brackets");
                                return SeqItem{};
                            }
                            has_max = true;
                        }
                    } else {
                        _errors.push_back("Wrong number of values in curly brackets");
                        return SeqItem{};
                    }
                    if (min_times < 0 || (has_max && max_times < min_times)) {
                        _errors.push_back("Invalid repetition range in curly brackets");
                        return SeqItem{};
                    }
                    if (seq.empty() || (!seq.back().is_literal && seq.back().text == "|")) {
                        _errors.push_back("Quantifier without preceding expression");
                        return SeqItem{};
                    }
                    if (seq.back().is_quantified) {
                        _errors.push_back("Chained quantifier in pattern");
                        return SeqItem{};
                    }
                    if (!seq.back().is_literal && seq.back().text.empty()) {
                        _errors.push_back("Quantifier without preceding expression");
                        return SeqItem{};
                    }
                    if (!has_max && seq.back().is_nullable) {
                        if (seq.back().text == "()") {
                            seq.back() = SeqItem{"", false, true, false, true};
                            continue;
                        }
                        _errors.push_back("Unbounded quantifier applied to nullable expression");
                        return SeqItem{};
                    }
                    auto & last = seq.back();
                    std::string sub = last.text;
                    const bool sub_is_literal = last.is_literal;

                    if (!sub_is_literal) {
                        std::string & sub_id = sub_rule_ids[sub];
                        if (sub_id.empty()) {
                            sub_id = _add_rule(name + "-" + std::to_string(sub_rule_ids.size()), sub);
                        }
                        sub = sub_id;
                    }
                    last.text = build_repetition(
                        sub_is_literal ? "\"" + sub + "\"" : sub,
                        min_times,
                        has_max ? max_times : -1,
                        ""
                    );
                    last.is_literal = false;
                    last.is_quantified = true;
                    last.is_nullable = (min_times == 0) || last.is_nullable;
                } else {
                    std::string literal;
                    auto is_non_literal = [&](char ch) {
                        return NON_LITERAL_SET.find(ch) != NON_LITERAL_SET.end();
                    };
                    auto is_hex_ch = [](char ch) {
                        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
                    };
                    auto append_json_ctrl_escape = [&](unsigned char uc) {
                        if (uc == '\b') {
                            literal += "\\\\b";
                        } else if (uc == '\f') {
                            literal += "\\\\f";
                        } else if (uc == '\n') {
                            literal += "\\\\n";
                        } else if (uc == '\r') {
                            literal += "\\\\r";
                        } else if (uc == '\t') {
                            literal += "\\\\t";
                        } else {
                            char buf[8];
                            std::snprintf(buf, sizeof(buf), "\\\\u%04x", static_cast<unsigned>(uc));
                            literal += buf;
                        }
                    };
                    if (sub_pattern[i] == '\\') {
                        if (i >= length - 1) {
                            _errors.push_back("Trailing backslash in pattern");
                            i++;
                        } else {
                            const char next = sub_pattern[i + 1];
                            if (next == 'd') {
                                seq.push_back(SeqItem{"[0-9]", false, false, false, false});
                                i += 2;
                            } else if (next == 'w') {
                                seq.push_back(SeqItem{"[0-9A-Za-z_]", false, false, false, false});
                                i += 2;
                            } else if (next == 's') {
                                seq.push_back(SeqItem{"(\" \" | \"\\\\t\" | \"\\\\n\" | \"\\\\r\")", false, false, false, false});
                                i += 2;
                            } else if (next == 'n' || next == 'r' || next == 't' || next == 'f') {
                                literal += "\\\\";
                                literal += next;
                                i += 2;
                            } else if (next == '\\') {
                                literal += "\\\\\\\\";
                                i += 2;
                            } else if (next == '"') {
                                literal += "\\\\\\\"";
                                i += 2;
                            } else if (next == 'x' || next == 'u' || next == 'U') {
                                const size_t nd = (next == 'x') ? 2u : (next == 'u') ? 4u : 8u;
                                bool ok_hex = (i + 2 + nd <= length);
                                uint32_t cp = 0;
                                for (size_t k = 0; ok_hex && k < nd; ++k) {
                                    const char h = sub_pattern[i + 2 + k];
                                    if (!is_hex_ch(h)) {
                                        ok_hex = false;
                                        break;
                                    }
                                    const uint32_t d = (h >= '0' && h <= '9') ? static_cast<uint32_t>(h - '0')
                                                     : (h >= 'a' && h <= 'f') ? static_cast<uint32_t>(10 + h - 'a')
                                                                              : static_cast<uint32_t>(10 + h - 'A');
                                    cp = (cp << 4) | d;
                                }
                                if (!ok_hex) {
                                    _errors.push_back("Invalid hex escape in pattern");
                                    return SeqItem{};
                                }
                                if (!is_valid_unicode_scalar(cp)) {
                                    _errors.push_back("Invalid Unicode scalar value in pattern");
                                    return SeqItem{};
                                }
                                if (cp <= 0x1Fu) {
                                    append_json_ctrl_escape(static_cast<unsigned char>(cp));
                                } else if (cp == '"') {
                                    literal += "\\\\\\\"";
                                } else if (cp == '\\') {
                                    literal += "\\\\\\\\";
                                } else {
                                    literal += sub_pattern.substr(i, 2 + nd);
                                }
                                i += 2 + nd;
                            } else {
                                uint32_t cp = 0;
                                const size_t clen = decode_utf8_cp(sub_pattern, i + 1, cp);
                                if (clen == 0) {
                                    _errors.push_back("Invalid UTF-8 in pattern");
                                    return SeqItem{};
                                }
                                if (clen == 1 && cp < 0x20u) {
                                    append_json_ctrl_escape(static_cast<unsigned char>(cp));
                                    i += 2;
                                } else if (clen > 1 ||
                                           ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS.find(next) != ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS.end() ||
                                           !std::isalnum(static_cast<unsigned char>(next))) {
                                    literal.append(sub_pattern, i + 1, clen);
                                    i += 1 + clen;
                                } else {
                                    _errors.push_back("Unsupported escape in pattern");
                                    return SeqItem{};
                                }
                            }
                        }
                    } else if (sub_pattern[i] == '"') {
                        literal += "\\\\\\\"";
                        i++;
                    } else if (static_cast<unsigned char>(sub_pattern[i]) < 0x20u) {
                        append_json_ctrl_escape(static_cast<unsigned char>(sub_pattern[i]));
                        i++;
                    } else {
                        while (i < length) {
                            const char ch = sub_pattern[i];
                            if (ch == '\\' || ch == '"' || static_cast<unsigned char>(ch) < 0x20u || is_non_literal(ch)) {
                                break;
                            }
                            uint32_t cp = 0;
                            const size_t clen = decode_utf8_cp(sub_pattern, i, cp);
                            if (clen == 0) {
                                _errors.push_back("Invalid UTF-8 in pattern");
                                return SeqItem{};
                            }
                            const size_t next_pos = i + clen;
                            const bool followed_by_quant = (next_pos < length) &&
                                (sub_pattern[next_pos] == '*' || sub_pattern[next_pos] == '+' ||
                                 sub_pattern[next_pos] == '?' || sub_pattern[next_pos] == '{');
                            if (followed_by_quant && !literal.empty()) {
                                break;
                            }
                            literal.append(sub_pattern, i, clen);
                            i = next_pos;
                            if (followed_by_quant) {
                                break;
                            }
                        }
                    }
                    if (!literal.empty()) {
                        seq.push_back(SeqItem{literal, true, false, false, false});
                    }
                }
                if (i == prev_i) {
                    _errors.push_back("Malformed pattern syntax");
                    ++i;
                }
            }
            if (expect_close) {
                _errors.push_back("Unbalanced parentheses");
            }
            return join_seq();
        };
        return _add_rule(name, "\"\\\"\" (" + to_rule(transform(false)) + ") \"\\\"\"");
    }

    /*
        Returns a rule that matches a JSON string whose decoded Unicode value is none of the provided UTF-8 strings.
        Every forbidden code point blocks all wire spellings admitted by `char` (plain, single-char escape, \uXXXX,
        and \uD8xx\uDCxx surrogate pairs) while keeping grammar size linear in total key length via per-node helper rules.
    */
    std::string _not_strings(const std::vector<std::string> & raw_strings, const std::string & rule_prefix = "not-str") {

        struct TrieNode {
            std::map<uint32_t, TrieNode> children;
            bool is_end_of_string = false;

            bool has_children() const { return !children.empty(); }

            bool insert(const std::string & utf8, size_t & total_cps, size_t max_cps) {
                auto * node = this;
                const size_t n = utf8.size();
                size_t i = 0;
                while (i < n) {
                    if (total_cps >= max_cps) {
                        return false;
                    }
                    const unsigned char b0 = static_cast<unsigned char>(utf8[i]);
                    uint32_t cp = b0;
                    size_t adv = 1;
                    if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
                        const unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
                        if ((b1 & 0xC0u) == 0x80u) {
                            const uint32_t v = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                            if (v >= 0x80u) { cp = v; adv = 2; }
                        }
                    } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
                        const unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
                        const unsigned char b2 = static_cast<unsigned char>(utf8[i + 2]);
                        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                            const uint32_t v = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                            if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) { cp = v; adv = 3; }
                        }
                    } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
                        const unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
                        const unsigned char b2 = static_cast<unsigned char>(utf8[i + 2]);
                        const unsigned char b3 = static_cast<unsigned char>(utf8[i + 3]);
                        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                            const uint32_t v = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                            if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; adv = 4; }
                        }
                    }
                    i += adv;
                    ++total_cps;
                    node = &node->children[cp];
                }
                node->is_end_of_string = true;
                return true;
            }
        };

        constexpr size_t kMaxNotStringCodepoints = 2048;
        size_t total_cps = 0;
        TrieNode trie;
        for (const auto & s : raw_strings) {
            if (!trie.insert(s, total_cps, kMaxNotStringCodepoints)) {
                _errors.push_back("Object property keys exceed grammar limit (2048 code points)");
                return _add_primitive("string", PRIMITIVE_RULES.at("string"));
            }
        }

        std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
        if (!trie.has_children()) {
            return trie.is_end_of_string ? ("[\"] " + char_rule + "+ [\"]") : ("[\"] " + char_rule + "* [\"]");
        }

        auto escape_cp = [](uint32_t cp) -> std::string {
            switch (cp) {
                case '\\': return "\\\\";
                case ']':  return "\\]";
                case '[':  return "\\[";
                case '"':  return "\\\"";
                case '-':  return "\\x2d";
                case '^':  return "\\x5e";
                case '\n': return "\\n";
                case '\r': return "\\r";
                case '\t': return "\\t";
                default: {
                    char buf[16];
                    if (cp < 0x20u || cp == 0x7Fu) {
                        std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(cp));
                        return std::string(buf);
                    }
                    if (cp < 0x7Fu) {
                        return std::string(1, static_cast<char>(cp));
                    }
                    if (cp <= 0xFFFFu) {
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(cp));
                        return std::string(buf);
                    }
                    std::snprintf(buf, sizeof(buf), "\\U%08x", static_cast<unsigned>(cp));
                    return std::string(buf);
                }
            }
        };

        auto hex_cls = [](char h) -> std::string {
            if (h >= 'a' && h <= 'f') {
                return std::string(1, h) + static_cast<char>(h - 'a' + 'A');
            }
            return std::string(1, h);
        };

        auto hex4_lower = [](uint32_t v) -> std::string {
            char buf[5];
            std::snprintf(buf, sizeof(buf), "%04x", static_cast<unsigned>(v & 0xFFFFu));
            return std::string(buf);
        };

        struct HexTrie {
            std::map<char, HexTrie> next;
            std::string leaf_cont;
        };

        struct SurrHiTrie {
            std::map<char, SurrHiTrie> next;
            std::unique_ptr<HexTrie> lo_trie;
        };

        // Compress complement characters from a hex pool into contiguous GBNF ranges (0-9, a-f, A-F).
        auto compress_hex_rem = [](const char * pool, const std::function<bool(char)> & is_present) -> std::string {
            std::string digits;
            std::string letters;
            for (const char * p = pool; *p; ++p) {
                const char c = *p;
                if (is_present(c)) continue;
                if (c >= '0' && c <= '9') digits.push_back(c);
                else if (c >= 'a' && c <= 'f') letters.push_back(c);
            }
            auto append_runs = [](std::string & dst, const std::string & chars, int upper_delta) {
                size_t i = 0;
                while (i < chars.size()) {
                    size_t j = i;
                    while (j + 1 < chars.size() && chars[j + 1] == static_cast<char>(chars[j] + 1)) ++j;
                    const char lo = static_cast<char>(chars[i] + upper_delta);
                    const char hi = static_cast<char>(chars[j] + upper_delta);
                    if (j - i >= 2) {
                        dst.push_back(lo);
                        dst.push_back('-');
                        dst.push_back(hi);
                    } else {
                        for (size_t k = i; k <= j; ++k) dst.push_back(static_cast<char>(chars[k] + upper_delta));
                    }
                    i = j + 1;
                }
            };
            std::string out;
            append_runs(out, digits, 0);
            append_runs(out, letters, 0);
            append_runs(out, letters, 'A' - 'a');
            return out;
        };

        // Hoist shared tail/prefix/complement rules once so even worst-case 2048-codepoint keys stay well below kMaxGrammarElements.
        const std::string char_star = _add_rule("not-str-chars", char_rule + "*");
        const std::string char_plus = _add_rule("not-str-chars-plus", char_rule + "+");
        const std::string u_lit = _add_rule("not-str-u", "\"\\\\u\"");
        const std::string ud_lit = _add_rule("not-str-ud", "\"\\\\u\" [dD]");
        const std::string u_hex1 = _add_rule("not-str-u1", "[0-9a-fA-F] " + char_star);
        const std::string u_hex2 = _add_rule("not-str-u2", "[0-9a-fA-F] [0-9a-fA-F] " + char_star);
        const std::string u_hex3 = _add_rule("not-str-u3", "[0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] " + char_star);
        const std::string u_nond_any = _add_rule("not-str-u-nond", "\"\\\\u\" [0-9a-cA-CefEF] " + u_hex3);
        const std::string u_d_any = _add_rule("not-str-u-d", ud_lit + " [0-7] " + u_hex2);
        const std::string low_surr_tail = _add_rule("not-str-low-surr", ud_lit + " [c-fC-F] " + u_hex2);
        const std::string low_surr_hex1 = _add_rule("not-str-low-surr1", "[0-9a-fA-F] " + low_surr_tail);
        const std::string low_surr_hex2 = _add_rule("not-str-low-surr2", "[0-9a-fA-F] [0-9a-fA-F] " + low_surr_tail);
        const std::string u_surr_any = _add_rule("not-str-u-surr", ud_lit + " [89abAB] " + low_surr_hex2);
        const std::string u_d_all = _add_rule("not-str-u-dall", u_d_any + " | " + u_surr_any);
        std::string esc1_all_rule;
        auto get_esc1_all = [&]() -> const std::string & {
            if (esc1_all_rule.empty()) {
                esc1_all_rule = _add_rule("not-str-esc1", "[\\\\] [\\\"\\\\bfnrt] " + char_star);
            }
            return esc1_all_rule;
        };
        std::unordered_map<char, std::string> hx_comp_rules;
        auto get_hx_comp = [&](char ex) -> const std::string & {
            auto it = hx_comp_rules.find(ex);
            if (it != hx_comp_rules.end()) return it->second;
            const std::string cls = compress_hex_rem("0123456789abcdef", [ex](char c) { return c == ex; });
            auto ins = hx_comp_rules.emplace(ex, _add_rule(std::string("not-str-hx-") + ex, "[" + cls + "]"));
            return ins.first->second;
        };

        const std::string hex_tails[4] = {u_hex3, u_hex2, u_hex1, char_star};
        std::function<void(std::ostringstream &, const HexTrie &, int, const char *, const std::string &)> emit_hex_trie =
            [&](std::ostringstream & os, const HexTrie & ht, int depth, const char * pool, const std::string & prefix) {
                for (const auto & hkv : ht.next) {
                    const std::string next_prefix = prefix + "[" + hex_cls(hkv.first) + "]";
                    if (depth < 3) {
                        emit_hex_trie(os, hkv.second, depth + 1, "0123456789abcdef", next_prefix + " ");
                    } else {
                        os << " | " << next_prefix << hkv.second.leaf_cont;
                    }
                }
                if (ht.next.size() == 1 && std::string(pool) == "0123456789abcdef") {
                    os << " | " << prefix << get_hx_comp(ht.next.begin()->first) << " " << hex_tails[depth];
                } else {
                    const std::string rem = compress_hex_rem(pool, [&](char c) { return ht.next.find(c) != ht.next.end(); });
                    if (!rem.empty()) {
                        os << " | " << prefix << "[" << rem << "] " << hex_tails[depth];
                    }
                }
            };

        const std::string surr_tails[4] = {"", low_surr_hex2, low_surr_hex1, low_surr_tail};
        std::function<void(std::ostringstream &, const SurrHiTrie &, int, const std::string &)> emit_surr_hi_trie =
            [&](std::ostringstream & os, const SurrHiTrie & st, int depth, const std::string & prefix) {
                const char * pool = (depth == 1) ? "89ab" : "0123456789abcdef";
                for (const auto & hkv : st.next) {
                    const std::string next_prefix = prefix + "[" + hex_cls(hkv.first) + "]";
                    if (depth < 3) {
                        emit_surr_hi_trie(os, hkv.second, depth + 1, next_prefix + " ");
                    } else if (hkv.second.lo_trie) {
                        emit_hex_trie(os, *hkv.second.lo_trie, 1, "cdef", next_prefix + " " + ud_lit + " ");
                    }
                }
                if (st.next.size() == 1 && depth != 1) {
                    os << " | " << prefix << get_hx_comp(st.next.begin()->first) << " " << surr_tails[depth];
                } else {
                    const std::string rem = compress_hex_rem(pool, [&](char c) { return st.next.find(c) != st.next.end(); });
                    if (!rem.empty()) {
                        os << " | " << prefix << "[" << rem << "] " << surr_tails[depth];
                    }
                }
            };

        static const std::pair<char, uint32_t> kEsc1Map[] = {
            {'"', 0x22u}, {'\\', 0x5Cu}, {'b', 0x08u}, {'f', 0x0Cu},
            {'n', 0x0Au}, {'r', 0x0Du}, {'t', 0x09u}
        };

        // Iterative post-order construction avoids call-stack overflow on long property keys.
        std::vector<const TrieNode *> order;
        std::vector<const TrieNode *> stack;
        stack.push_back(&trie);
        while (!stack.empty()) {
            const TrieNode * cur = stack.back();
            stack.pop_back();
            order.push_back(cur);
            for (const auto & kv : cur->children) {
                if (kv.second.has_children()) {
                    stack.push_back(&kv.second);
                }
            }
        }

        size_t node_idx = 0;
        std::unordered_map<const TrieNode *, std::string> node_rules;
        node_rules.reserve(order.size());
        std::string root_expr;
        for (size_t oi = order.size(); oi-- > 0; ) {
            const TrieNode & node = *order[oi];
            std::map<uint32_t, std::string> child_cont;
            for (const auto & kv : node.children) {
                if (!kv.second.has_children()) {
                    child_cont[kv.first] = " " + char_plus;
                } else {
                    child_cont[kv.first] = " " + node_rules.at(&kv.second);
                }
            }

            std::ostringstream os;
            std::ostringstream plain_rejects;
            bool first = true;
            for (const auto & kv : node.children) {
                const uint32_t cp = kv.first;
                if (cp >= 0x20u && cp != 0x7Fu && cp != '"' && cp != '\\') {
                    const std::string esc = escape_cp(cp);
                    plain_rejects << esc;
                    if (!first) os << " | ";
                    first = false;
                    os << "[" << esc << "]" << child_cont.at(cp);
                }
            }
            if (!first) os << " | ";
            os << "[^\"\\\\\\x7F\\x00-\\x1F" << plain_rejects.str() << "] " << char_star;

            // Escaped JSON character branch: blocks both single-char escapes and \uXXXX / surrogate-pair spellings.
            std::string rem_esc1;
            size_t n_rem_esc1 = 0;
            for (const auto & ep : kEsc1Map) {
                auto it = child_cont.find(ep.second);
                if (it != child_cont.end()) {
                    os << " | [\\\\] [" << escape_cp(static_cast<unsigned char>(ep.first)) << "]" << it->second;
                } else {
                    rem_esc1 += escape_cp(static_cast<unsigned char>(ep.first));
                    ++n_rem_esc1;
                }
            }
            if (n_rem_esc1 == sizeof(kEsc1Map) / sizeof(kEsc1Map[0])) {
                os << " | " << get_esc1_all();
            } else if (!rem_esc1.empty()) {
                os << " | [\\\\] [" << rem_esc1 << "] " << char_star;
            }

            HexTrie bmp_non_d;
            HexTrie bmp_d;
            SurrHiTrie surr_hi;
            for (const auto & kv : child_cont) {
                const uint32_t cp = kv.first;
                if (cp <= 0xFFFFu) {
                    if (cp >= 0xD800u && cp <= 0xDFFFu) continue;
                    const std::string h4 = hex4_lower(cp);
                    if (h4[0] != 'd') {
                        HexTrie * cur = &bmp_non_d;
                        for (int d = 0; d < 4; ++d) cur = &cur->next[h4[static_cast<size_t>(d)]];
                        cur->leaf_cont = kv.second;
                    } else {
                        HexTrie * cur = &bmp_d;
                        for (int d = 1; d < 4; ++d) cur = &cur->next[h4[static_cast<size_t>(d)]];
                        cur->leaf_cont = kv.second;
                    }
                } else if (cp <= 0x10FFFFu) {
                    const uint32_t u = cp - 0x10000u;
                    const std::string hi4 = hex4_lower(0xD800u + (u >> 10));
                    const std::string lo4 = hex4_lower(0xDC00u + (u & 0x3FFu));
                    SurrHiTrie * hcur = &surr_hi;
                    for (int d = 1; d < 4; ++d) hcur = &hcur->next[hi4[static_cast<size_t>(d)]];
                    if (!hcur->lo_trie) hcur->lo_trie = std::make_unique<HexTrie>();
                    HexTrie * lcur = hcur->lo_trie.get();
                    for (int d = 1; d < 4; ++d) lcur = &lcur->next[lo4[static_cast<size_t>(d)]];
                    lcur->leaf_cont = kv.second;
                }
            }

            if (bmp_non_d.next.empty()) {
                os << " | " << u_nond_any;
            } else {
                emit_hex_trie(os, bmp_non_d, 0, "0123456789abcef", u_lit + " ");
            }
            if (bmp_d.next.empty() && surr_hi.next.empty()) {
                os << " | " << u_d_all;
            } else {
                if (bmp_d.next.empty()) {
                    os << " | " << u_d_any;
                } else {
                    emit_hex_trie(os, bmp_d, 1, "01234567", ud_lit + " ");
                }
                if (surr_hi.next.empty()) {
                    os << " | " << u_surr_any;
                } else {
                    emit_surr_hi_trie(os, surr_hi, 1, ud_lit + " ");
                }
            }

            if (oi == 0) {
                root_expr = os.str();
            } else {
                if (!node.is_end_of_string) {
                    os << " | \"\"";
                }
                node_rules[&node] = _add_rule(rule_prefix + "-n" + std::to_string(node_idx++), os.str());
            }
        }

        std::ostringstream out;
        out << "[\"] ( " << root_expr << " )";
        if (!trie.is_end_of_string) {
            out << "?";
        }
        out << " [\"]";
        return out.str();
    }

    std::string _resolve_ref(const std::string & ref) {
        auto mapped = _resolved_ref_names.find(ref);
        if (mapped != _resolved_ref_names.end()) {
            return mapped->second;
        }
        auto rit = _refs.find(ref);
        if (rit == _refs.end()) {
            _errors.push_back("Unresolved ref: " + ref);
            return "";
        }
        auto it = ref.find('#');
        std::string ref_fragment = it != std::string::npos ? ref.substr(it + 1) : ref;
        std::string base_name = "ref" + sanitize_rule_name(ref_fragment);
        std::string ref_name = base_name;
        if (_rules.find(ref_name) != _rules.end() || _claimed_ref_names.find(ref_name) != _claimed_ref_names.end()) {
            size_t & suffix = _next_ref_suffix[base_name];
            do {
                ref_name = base_name + "-" + std::to_string(suffix++);
            } while (_rules.find(ref_name) != _rules.end() || _claimed_ref_names.find(ref_name) != _claimed_ref_names.end());
        }
        const JournalMark ref_mark = _mark_journal();
        const size_t errs_before = _errors.size();
        if (_claimed_ref_names.insert(ref_name).second) {
            _journal.claimed_refs_added.push_back(ref_name);
        }
        if (_resolved_ref_names.emplace(ref, ref_name).second) {
            _journal.resolved_refs_added.push_back(ref);
        }
        _refs_being_resolved.insert(ref);
        std::string body_name = visit(rit->second, ref_name + "-body");
        _refs_being_resolved.erase(ref);
        if (_errors.size() > errs_before || body_name.empty()) {
            _rollback_journal(ref_mark);
            return "";
        }
        if (_rules.size() >= kMaxRules || body_name.size() > kMaxRuleBytes || _total_rule_bytes > kMaxRuleBytes - body_name.size()) {
            _rollback_journal(ref_mark);
            _errors.push_back("Generated grammar exceeds maximum rule count or byte budget");
            return "";
        }
        _total_rule_bytes += body_name.size();
        if (_rules.emplace(ref_name, body_name).second) {
            _journal.rules_added.push_back(ref_name);
        }
        return ref_name;
    }

    std::string _build_object_rule(
        const std::vector<std::pair<std::string, const json *>> & properties,
        const std::unordered_set<std::string> & required,
        const std::string & name,
        const json & additional_properties)
    {
        constexpr size_t kMaxObjectProperties = 1024;
        if (properties.size() > kMaxObjectProperties) {
            _errors.push_back("Object schema exceeds maximum property count (1024)");
            return "\"{\" space \"}\"";
        }
        struct OptEntry {
            std::string label;
            std::string kv_rule;
            bool is_additional = false;
        };
        std::vector<std::string> required_kv_rules;
        std::vector<OptEntry> optional_entries;
        std::vector<std::string> prop_names;
        const JournalMark obj_mark = _mark_journal();
        bool saw_unsat = false;
        std::vector<ErrorEntry> first_unsat_err;
        // Visit required properties before optional ones so an unsatisfiable required property sets
        // saw_unsat before optional/additionalProperties scans run (preventing NonPrunableGuard from
        // clobbering a provably unsatisfiable object into a hard error while still catching hard errors).
        for (int pass = 0; pass < 2; ++pass) {
            const bool want_req = (pass == 0);
            for (const auto & kv : properties) {
                const auto &prop_name = kv.first;
                const bool is_req = (required.find(prop_name) != required.end());
                if (is_req != want_req) continue;
                const auto &prop_schema = *kv.second;

                const std::string prop_label = prop_name.empty() ? "empty" : prop_name;
                const std::string prop_base = (name.empty() ? "prop-" : name + "-") + prop_label;
                const std::string dumped = json(prop_name).dump();
                const JournalMark elem_mark = _mark_journal();
                const size_t elem_errs = _errors.size();
                std::string prop_rule_name;
                {
                    NonPrunableGuard npg(_non_prunable_depth, !is_req && !saw_unsat);
                    prop_rule_name = visit(prop_schema, prop_base);
                }
                if (_errors.size() > elem_errs) {
                    if (!_errors.all_unsatisfiable_from(elem_errs)) {
                        _rollback_journal(obj_mark);
                        return "";
                    }
                    if (first_unsat_err.empty()) {
                        first_unsat_err.assign(_errors.items.begin() + static_cast<std::ptrdiff_t>(elem_errs), _errors.items.end());
                    }
                    _errors.resize(elem_errs);
                    _rollback_journal(elem_mark);
                    saw_unsat = true;
                    continue;
                }
                if (prop_rule_name.empty()) {
                    _rollback_journal(obj_mark);
                    return "";
                }
                if (saw_unsat) {
                    _rollback_journal(elem_mark);
                    continue;
                }
                std::string kv_rule_name = _add_rule(
                    prop_base + "-kv",
                    format_literal(dumped) + " space \":\" space " + prop_rule_name
                );
                if (_errors.size() > elem_errs) {
                    _rollback_journal(obj_mark);
                    return "";
                }
                if (is_req) {
                    required_kv_rules.push_back(kv_rule_name);
                } else {
                    optional_entries.push_back(OptEntry{prop_label, kv_rule_name, false});
                }
                prop_names.push_back(prop_name);
            }
        }
        if ((additional_properties.is_boolean() && additional_properties.get<bool>()) || additional_properties.is_object()) {
            std::string sub_name = name + (name.empty() ? "" : "-") + "additional";
            if (additional_properties.is_object()) {
                const JournalMark elem_mark = _mark_journal();
                const size_t elem_errs = _errors.size();
                std::string value_rule;
                {
                    NonPrunableGuard npg(_non_prunable_depth, !saw_unsat);
                    value_rule = visit(additional_properties, sub_name + "-value");
                }
                if (_errors.size() > elem_errs) {
                    if (!_errors.all_unsatisfiable_from(elem_errs)) {
                        _rollback_journal(obj_mark);
                        return "";
                    }
                    if (first_unsat_err.empty()) {
                        first_unsat_err.assign(_errors.items.begin() + static_cast<std::ptrdiff_t>(elem_errs), _errors.items.end());
                    }
                    _errors.resize(elem_errs);
                    _rollback_journal(elem_mark);
                    saw_unsat = true;
                } else if (value_rule.empty()) {
                    _rollback_journal(obj_mark);
                    return "";
                } else if (saw_unsat) {
                    _rollback_journal(elem_mark);
                } else {
                    auto key_rule =
                        prop_names.empty() ? _add_primitive("string", PRIMITIVE_RULES.at("string"))
                        : _add_rule(sub_name + "-k", _not_strings(prop_names, sub_name + "-k"));
                    std::string kv_rule = _add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
                    if (_errors.size() > elem_errs) {
                        _rollback_journal(obj_mark);
                        return "";
                    }
                    optional_entries.push_back(OptEntry{"additional", kv_rule, true});
                }
            } else if (!saw_unsat) {
                const size_t elem_errs = _errors.size();
                std::string value_rule = _add_primitive("value", PRIMITIVE_RULES.at("value"));
                if (_errors.size() > elem_errs || value_rule.empty()) {
                    _rollback_journal(obj_mark);
                    return "";
                }
                auto key_rule =
                    prop_names.empty() ? _add_primitive("string", PRIMITIVE_RULES.at("string"))
                    : _add_rule(sub_name + "-k", _not_strings(prop_names, sub_name + "-k"));
                std::string kv_rule = _add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
                if (_errors.size() > elem_errs) {
                    _rollback_journal(obj_mark);
                    return "";
                }
                optional_entries.push_back(OptEntry{"additional", kv_rule, true});
            }
        }
        if (saw_unsat) {
            _rollback_journal(obj_mark);
            _errors.items.insert(_errors.items.end(), first_unsat_err.begin(), first_unsat_err.end());
            return "";
        }

        std::string rule = "\"{\" space ";
        for (size_t i = 0; i < required_kv_rules.size(); i++) {
            if (i > 0) {
                rule += " \",\" space ";
            }
            rule += required_kv_rules[i];
        }

        if (!optional_entries.empty()) {
            constexpr size_t kMaxOptionalProperties = 256;
            if (optional_entries.size() > kMaxOptionalProperties) {
                _errors.push_back("Object schema exceeds maximum optional property count (256)");
                return "\"{\" space \"}\"";
            }
            rule += " (";
            if (!required_kv_rules.empty()) {
                rule += " \",\" space ( ";
            }

            // Build suffix rules iteratively bottom-up in O(N) time and O(1) stack.
            const size_t n_opt = optional_entries.size();
            std::vector<std::string> suffix_rule(n_opt);
            for (size_t idx = n_opt; idx-- > 1; ) {
                const OptEntry & ent = optional_entries[idx];
                std::string comma_ref = "( \",\" space " + ent.kv_rule + " )";
                std::string body = comma_ref + (ent.is_additional ? "*" : "?");
                if (idx + 1 < n_opt) {
                    body += " " + suffix_rule[idx + 1];
                }
                suffix_rule[idx] = _add_rule(
                    name + (name.empty() ? "" : "-") + optional_entries[idx - 1].label + "-rest",
                    body
                );
            }

            for (size_t i = 0; i < n_opt; i++) {
                if (i > 0) {
                    rule += " | ";
                }
                const OptEntry & ent = optional_entries[i];
                std::string comma_ref = "( \",\" space " + ent.kv_rule + " )";
                rule += ent.kv_rule + (ent.is_additional ? " " + comma_ref + "*" : "");
                if (i + 1 < n_opt) {
                    rule += " " + suffix_rule[i + 1];
                }
            }
            if (!required_kv_rules.empty()) {
                rule += " )";
            }
            rule += " )?";
        }

        rule += " space \"}\"";

        return rule;
    }

    std::string _add_primitive(const std::string & name, const BuiltinRule & rule) {
        auto n = _add_rule(name, rule.content);
        for (const auto & dep : rule.deps) {
            BuiltinRule dep_rule;
            auto it = PRIMITIVE_RULES.find(dep);
            if (it == PRIMITIVE_RULES.end()) {
                it = STRING_FORMAT_RULES.find(dep);
                if (it == STRING_FORMAT_RULES.end()) {
                    _errors.push_back("Rule " + dep + " not known");
                    continue;
                }
            }
            if (_rules.find(dep) == _rules.end()) {
                _add_primitive(dep, it->second);
            }
        }
        return n;
    }

public:
    common_schema_converter(
        const std::function<json(const std::string &)> & fetch_json,
        bool dotall)
          : _fetch_json(fetch_json), _dotall(dotall)
    {
        _rules["space"] = SPACE_RULE;
    }

    void resolve_refs(json & schema, const std::string & url) {
        /*
        * Resolves all $ref fields in the given schema, fetching any remote schemas,
        * replacing each $ref with absolute reference URL and populates _refs with the
        * respective referenced (sub)schema dictionaries.
        */
        constexpr size_t kMaxResolvedRefs = 1024;
        auto percent_decode = [](const std::string & raw, std::string & out) -> bool {
            auto hex_val = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                return -1;
            };
            out.clear();
            out.reserve(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                if (raw[i] == '%') {
                    if (i + 2 >= raw.size()) return false;
                    const int h1 = hex_val(raw[i + 1]);
                    const int h2 = hex_val(raw[i + 2]);
                    if (h1 < 0 || h2 < 0) return false;
                    out.push_back(static_cast<char>((h1 << 4) | h2));
                    i += 2;
                } else {
                    out.push_back(raw[i]);
                }
            }
            return true;
        };
        auto unescape_rfc6901_token = [](const std::string & raw, std::string & out) -> bool {
            out.clear();
            out.reserve(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                if (raw[i] == '~') {
                    if (i + 1 >= raw.size()) return false;
                    if (raw[i + 1] == '0') {
                        out.push_back('~');
                    } else if (raw[i + 1] == '1') {
                        out.push_back('/');
                    } else {
                        return false;
                    }
                    ++i;
                } else {
                    out.push_back(raw[i]);
                }
            }
            return true;
        };
        std::vector<std::string> deferred_root_refs;
        std::function<void(json &, int)> visit_refs = [&](json & n, int depth) {
            if (!_errors.empty()) {
                return;
            }
            if (depth > kMaxSchemaDepth) {
                _errors.push_back("Schema nesting depth exceeds maximum limit (64)");
                return;
            }
            if (n.is_array()) {
                for (auto & x : n) {
                    visit_refs(x, depth + 1);
                    if (!_errors.empty()) return;
                }
            } else if (n.is_object()) {
                for (auto & kv : n.items()) {
                    const std::string & k = kv.key();
                    if (k == "$ref" || k == "const" || k == "enum" || k == "default" ||
                        k == "examples" || k == "example" || k == "dependentRequired") {
                        continue;
                    }
                    if (k == "properties" || k == "patternProperties" || k == "$defs" || k == "definitions" ||
                        k == "dependentSchemas" || k == "dependencies") {
                        if (kv.value().is_object()) {
                            if (depth + 1 > kMaxSchemaDepth) {
                                _errors.push_back("Schema nesting depth exceeds maximum limit (64)");
                                return;
                            }
                            for (auto & sub : kv.value().items()) {
                                if (k == "dependencies" && sub.value().is_array()) continue;
                                visit_refs(sub.value(), depth + 2);
                                if (!_errors.empty()) return;
                            }
                        }
                        continue;
                    }
                    visit_refs(kv.value(), depth + 1);
                    if (!_errors.empty()) return;
                }
                if (n.contains("$ref")) {
                    if (!n["$ref"].is_string()) {
                        _errors.push_back("$ref must be a string");
                        return;
                    }
                    std::string ref = n["$ref"].get<std::string>();
                    const bool is_local_ref = (!ref.empty() && ref[0] == '#');
                    std::string decoded_pointer;
                    if (is_local_ref) {
                        if (!percent_decode(ref.substr(1), decoded_pointer)) {
                            _errors.push_back("Invalid percent-encoding in ref: " + ref);
                            return;
                        }
                        if (!decoded_pointer.empty() && decoded_pointer[0] != '/') {
                            _errors.push_back("Unsupported ref: " + ref);
                            return;
                        }
                        n["$ref"] = url + ref;
                        ref = url + ref;
                    }
                    if (_refs.find(ref) == _refs.end()) {
                        if (_refs.size() >= kMaxResolvedRefs) {
                            _errors.push_back("Schema exceeds maximum $ref count (1024)");
                            return;
                        }
                        const json * target_ptr = nullptr;
                        if (is_local_ref) {
                            target_ptr = &schema;
                        } else if (ref.find("https://") == 0) {
                            const size_t hash_pos = ref.find('#');
                            std::string base_url = ref.substr(0, hash_pos);
                            auto it = _refs.find(base_url);
                            if (it != _refs.end()) {
                                target_ptr = &it->second;
                            } else {
                                // Fetch the referenced schema and resolve its refs
                                auto referenced = _fetch_json(ref);
                                resolve_refs(referenced, base_url);
                                if (!_errors.empty()) return;
                                auto ins = _refs.emplace(base_url, std::move(referenced));
                                target_ptr = &ins.first->second;
                            }
                            if (hash_pos != std::string::npos) {
                                if (!percent_decode(ref.substr(hash_pos + 1), decoded_pointer)) {
                                    _errors.push_back("Invalid percent-encoding in ref: " + ref);
                                    return;
                                }
                                if (!decoded_pointer.empty() && decoded_pointer[0] != '/') {
                                    _errors.push_back("Unsupported ref: " + ref);
                                    return;
                                }
                            }
                            if (decoded_pointer.empty()) {
                                if (ref != base_url) {
                                    if (!accumulate_json_weight(*target_ptr, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                        _errors.push_back("Schema $ref expansion exceeds memory budget");
                                        return;
                                    }
                                    _refs[ref] = *target_ptr;
                                }
                                return;
                            }
                        } else {
                            _errors.push_back("Unsupported ref: " + ref);
                            return;
                        }
                        if (is_local_ref && decoded_pointer.empty()) {
                            // Root self-reference ("#"): reserve slot and populate once all sibling $refs in `schema` are rewritten.
                            _refs[ref] = json::object();
                            deferred_root_refs.push_back(ref);
                            return;
                        }
                        if (!decoded_pointer.empty()) {
                            std::vector<std::string> tokens = string_split(decoded_pointer, "/");
                            if (tokens.size() > static_cast<size_t>(kMaxSchemaDepth) + 1) {
                                _errors.push_back("Ref JSON pointer exceeds maximum depth (64): " + ref);
                                return;
                            }
                            for (size_t i = 1; i < tokens.size(); ++i) {
                                std::string sel;
                                if (!unescape_rfc6901_token(tokens[i], sel)) {
                                    _errors.push_back("Invalid JSON pointer escape in ref " + ref + ": " + tokens[i]);
                                    return;
                                }
                                if (target_ptr->is_object() && target_ptr->contains(sel)) {
                                    target_ptr = &(*target_ptr)[sel];
                                } else if (target_ptr->is_array()) {
                                    const bool valid_rfc6901_idx = (sel == "0") ||
                                        (!sel.empty() && sel[0] >= '1' && sel[0] <= '9' &&
                                         std::all_of(sel.begin(), sel.end(), [](unsigned char c) { return c >= '0' && c <= '9'; }));
                                    size_t sel_index = target_ptr->size();
                                    if (valid_rfc6901_idx) {
                                        try {
                                            size_t end_pos = 0;
                                            sel_index = std::stoull(sel, &end_pos);
                                            if (end_pos != sel.size()) sel_index = target_ptr->size();
                                        } catch (const std::exception &) {
                                            sel_index = target_ptr->size();
                                        }
                                    }
                                    if (sel_index >= target_ptr->size()) {
                                        _errors.push_back("Error resolving ref " + ref + ": " + sel + " not found");
                                        return;
                                    }
                                    target_ptr = &(*target_ptr)[sel_index];
                                } else {
                                    _errors.push_back("Error resolving ref " + ref + ": " + sel + " not found");
                                    return;
                                }
                            }
                        }
                        if (!accumulate_json_weight(*target_ptr, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                            _errors.push_back("Schema $ref expansion exceeds memory budget");
                            return;
                        }
                        _refs[ref] = *target_ptr;
                    }
                }
            }
        };

        visit_refs(schema, 0);
        if (_errors.empty()) {
            for (const auto & r : deferred_root_refs) {
                if (!accumulate_json_weight(schema, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                    _errors.push_back("Schema $ref expansion exceeds memory budget");
                    return;
                }
                _refs[r] = schema;
            }
        }
    }

    static std::string _generate_constant_rule(const json & value) {
        return format_literal(value.dump());
    }

    std::string visit(const json & schema, const std::string & name) {
        if (!_errors.empty()) {
            return "";
        }
        if (++_visit_calls > kMaxVisitCalls) {
            _errors.push_back("Schema exceeds maximum visit budget (65536)");
            return "";
        }
        struct DepthGuard {
            int& d;
            DepthGuard(int& depth) : d(depth) { ++d; }
            ~DepthGuard() { --d; }
        } depth_guard(_visit_depth);
        if (_visit_depth > kMaxSchemaDepth) {
            _errors.push_back("Schema recursion depth exceeds maximum limit (64)");
            return "root";
        }
        if (!schema.is_object()) {
            _errors.push_back("Schema must be a JSON object: " + schema.dump());
            return "";
        }
        static const json kNullJson;
        static const std::unordered_set<std::string> kValidJsonTypes = {
            "null", "boolean", "object", "array", "number", "string", "integer"
        };
        auto extract_type_set = [&](const json & tval, std::unordered_set<std::string> & out) -> bool {
            out.clear();
            if (tval.is_string()) {
                const std::string ts = tval.get<std::string>();
                if (kValidJsonTypes.find(ts) == kValidJsonTypes.end()) {
                    _errors.push_back("Unrecognized schema type: " + ts);
                    return false;
                }
                out.insert(ts);
                return true;
            }
            if (tval.is_array()) {
                if (tval.empty()) {
                    _errors.push_back("type array must be non-empty");
                    return false;
                }
                if (tval.size() > 32) {
                    _errors.push_back("type array exceeds maximum element count");
                    return false;
                }
                for (const auto & t : tval) {
                    if (!t.is_string()) {
                        _errors.push_back("type array elements must be strings");
                        return false;
                    }
                    const std::string ts = t.get<std::string>();
                    if (kValidJsonTypes.find(ts) == kValidJsonTypes.end()) {
                        _errors.push_back("Unrecognized type in type array: " + ts);
                        return false;
                    }
                    out.insert(ts);
                }
                return true;
            }
            _errors.push_back("Schema type must be a valid JSON Schema type string or array");
            return false;
        };
        auto json_matches_type = [](const json & v, const std::string & t) -> bool {
            if (t == "null") return v.is_null();
            if (t == "boolean") return v.is_boolean();
            if (t == "object") return v.is_object();
            if (t == "array") return v.is_array();
            if (t == "string") return v.is_string();
            if (t == "number") return v.is_number();
            if (t == "integer") {
                if (v.is_number_integer() || v.is_number_unsigned()) return true;
                if (v.is_number_float()) {
                    const double d = v.get<double>();
                    return std::isfinite(d) && std::trunc(d) == d;
                }
                return false;
            }
            return false;
        };
        auto json_matches_any_type = [&](const json & v, const std::unordered_set<std::string> & types) -> bool {
            for (const auto & t : types) {
                if (json_matches_type(v, t)) return true;
            }
            return false;
        };
        auto make_type_json = [](const std::unordered_set<std::string> & types) -> json {
            if (types.size() == 1) return json(*types.begin());
            json arr = json::array();
            static const char * kOrder[] = {"null", "boolean", "object", "array", "number", "integer", "string"};
            for (const char * k : kOrder) {
                if (types.find(k) != types.end()) arr.push_back(k);
            }
            return arr;
        };
        const bool has_type = schema.contains("type");
        const json & schema_type = has_type ? schema["type"] : kNullJson;
        std::unordered_set<std::string> allowed_types;
        if (has_type && !extract_type_set(schema_type, allowed_types)) {
            return "";
        }
        std::string schema_format;
        if (schema.contains("format")) {
            if (!schema["format"].is_string()) {
                _errors.push_back("format must be a string");
                return "";
            }
            schema_format = schema["format"].get<std::string>();
        }
        std::string rule_name = is_reserved_name(name) ? name + "-" : name.empty() ? "root" : name;

        // Standard JSON Schema (Draft 4/6/7/2019-09/2020-12) validation & applicator keywords.
        // Unknown / extension keys (e.g. OpenAPI "components", "x-*", custom $ref containers like "#/a/0")
        // are annotations per JSON Schema Core and do not constrain validation.
        static const std::unordered_set<std::string> kKnownConstraintKeys = {
            "$ref", "$dynamicRef", "$recursiveRef",
            "type", "const", "enum", "allOf", "anyOf", "oneOf", "not",
            "if", "then", "else",
            "properties", "required", "additionalProperties", "patternProperties",
            "unevaluatedProperties", "propertyNames", "minProperties", "maxProperties",
            "dependentRequired", "dependentSchemas", "dependencies",
            "minLength", "maxLength", "pattern", "format",
            "contentEncoding", "contentMediaType", "contentSchema",
            "minItems", "maxItems", "items", "prefixItems", "additionalItems",
            "unevaluatedItems", "contains", "minContains", "maxContains", "uniqueItems",
            "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"
        };
        static const std::unordered_set<std::string> kUnsupportedConstraintKeys = {
            "$dynamicRef", "$recursiveRef",
            "not", "if", "then", "else",
            "patternProperties", "unevaluatedProperties", "propertyNames",
            "minProperties", "maxProperties",
            "dependentRequired", "dependentSchemas", "dependencies",
            "contentEncoding", "contentMediaType", "contentSchema",
            "additionalItems", "unevaluatedItems", "contains", "minContains", "maxContains", "uniqueItems",
            "multipleOf"
        };
        for (const auto & kv : schema.items()) {
            if (kUnsupportedConstraintKeys.find(kv.key()) != kUnsupportedConstraintKeys.end()) {
                _errors.push_back("Unsupported schema constraint keyword: " + kv.key());
                return "";
            }
        }
        auto obj_has_other_constraints = [&](const json & obj, const std::string & primary_key, bool ignore_type = true) -> bool {
            for (const auto & kv : obj.items()) {
                const std::string & k = kv.key();
                if (k == primary_key || (ignore_type && k == "type") ||
                    kKnownConstraintKeys.find(k) == kKnownConstraintKeys.end() ||
                    ((k == "maxLength" || k == "maxItems") && kv.value().is_null())) {
                    continue;
                }
                return true;
            }
            return false;
        };
        auto has_other_constraints = [&](const std::string & primary_key, bool ignore_type = true) -> bool {
            return obj_has_other_constraints(schema, primary_key, ignore_type);
        };
        if (schema.contains("$ref")) {
            if (!schema["$ref"].is_string()) {
                _errors.push_back("$ref must be a string");
                return "";
            }
            if (has_other_constraints("$ref", /*ignore_type=*/false)) {
                if (!accumulate_json_weight(schema, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                    _errors.push_back("Schema $ref sibling expansion exceeds memory budget");
                    return "";
                }
                json wrapped = json::object();
                json allof_arr = json::array();
                allof_arr.push_back(json{{"$ref", schema["$ref"]}});
                json siblings = json::object();
                for (const auto & kv : schema.items()) {
                    const std::string & k = kv.key();
                    if (k == "$ref" || kKnownConstraintKeys.find(k) == kKnownConstraintKeys.end()) {
                        continue;
                    }
                    if (k == "allOf") {
                        if (!kv.value().is_array()) {
                            _errors.push_back("allOf must be an array");
                            return "";
                        }
                        for (const auto & elem : kv.value()) {
                            allof_arr.push_back(elem);
                        }
                    } else {
                        siblings[k] = kv.value();
                    }
                }
                if (!siblings.empty()) {
                    allof_arr.push_back(std::move(siblings));
                }
                wrapped["allOf"] = std::move(allof_arr);
                return visit(wrapped, name);
            }
            std::string ref_rule = _resolve_ref(schema["$ref"].get<std::string>());
            if (!_errors.empty() || ref_rule.empty()) {
                return "";
            }
            return _add_rule(rule_name, ref_rule);
        }
        if ((schema.contains("oneOf") || schema.contains("anyOf")) && !schema.contains("allOf")) {
            const std::string chosen_union = schema.contains("oneOf") ? "oneOf" : "anyOf";
            if (has_other_constraints(chosen_union)) {
                if (!accumulate_json_weight(schema, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                    _errors.push_back("Schema oneOf/anyOf sibling expansion exceeds memory budget");
                    return "";
                }
                json wrapped(schema);
                wrapped["allOf"] = json::array();
                return visit(wrapped, name);
            }
            const json & alts = schema[chosen_union];
            if (!alts.is_array() || alts.empty()) {
                _errors.push_back("oneOf/anyOf must be a non-empty array");
                return "";
            }
            auto type_set_subset = [](const std::unordered_set<std::string> & sub, const std::unordered_set<std::string> & sup) -> bool {
                for (const auto & t : sub) {
                    if (sup.find(t) != sup.end()) continue;
                    if (t == "integer" && sup.find("number") != sup.end()) continue;
                    return false;
                }
                return true;
            };
            auto intersect_type_sets = [](const std::unordered_set<std::string> & a, const std::unordered_set<std::string> & b) {
                std::unordered_set<std::string> inter;
                for (const auto & bt : a) {
                    if (b.find(bt) != b.end()) {
                        inter.insert(bt);
                    } else if (bt == "integer" && b.find("number") != b.end()) {
                        inter.insert("integer");
                    } else if (bt == "number" && b.find("integer") != b.end()) {
                        inter.insert("integer");
                    }
                }
                return inter;
            };
            auto const_enum_compatible = [&](const json & s_obj, const std::unordered_set<std::string> & types) -> bool {
                if (s_obj.contains("const")) {
                    if (!json_matches_any_type(s_obj["const"], types)) return false;
                }
                if (s_obj.contains("enum")) {
                    if (!s_obj["enum"].is_array() || s_obj["enum"].empty()) {
                        _errors.push_back("enum must be a non-empty array");
                        return false;
                    }
                    bool any_ok = false;
                    for (const auto & v : s_obj["enum"]) {
                        if (json_matches_any_type(v, types)) {
                            any_ok = true;
                            break;
                        }
                    }
                    if (!any_ok) return false;
                }
                return true;
            };
            auto validate_disjoint_branch = [&](const json & br, size_t br_idx) -> bool {
                const JournalMark b_mark = _mark_journal();
                const size_t b_errs = _errors.size();
                {
                    ResetNonPrunableGuard rng(_non_prunable_depth);
                    (void)visit(br, name + (name.empty() ? "" : "-") + "disjoint-" + std::to_string(br_idx));
                }
                const bool hard_err = (_errors.size() > b_errs) && !_errors.all_unsatisfiable_from(b_errs);
                _rollback_journal(b_mark);
                if (hard_err) {
                    return false;
                }
                _errors.resize(b_errs);
                return true;
            };
            std::vector<json> owned_alts;
            owned_alts.reserve(alts.size());
            std::vector<std::pair<bool, size_t>> alt_slots;  // (is_owned, index in owned_alts or alts)
            alt_slots.reserve(alts.size());
            for (size_t idx = 0; idx < alts.size(); ++idx) {
                const auto & alt = alts[idx];
                if (!alt.is_object()) {
                    _errors.push_back("oneOf/anyOf branch must be a JSON object");
                    return "";
                }
                if (!has_type) {
                    alt_slots.emplace_back(false, idx);
                    continue;
                }
                if (alt.contains("$ref")) {
                    if (!alt["$ref"].is_string()) {
                        _errors.push_back("$ref must be a string");
                        return "";
                    }
                    // Follow $ref chains with cycle detection to check/enforce parent type constraint.
                    const json * cur = &alt;
                    std::unordered_set<std::string> seen_refs;
                    bool cycle = false;
                    bool has_ref_siblings = false;
                    while (cur->is_object() && cur->contains("$ref")) {
                        if (obj_has_other_constraints(*cur, "$ref", /*ignore_type=*/false)) {
                            has_ref_siblings = true;
                            break;
                        }
                        if (!(*cur)["$ref"].is_string()) {
                            _errors.push_back("$ref must be a string");
                            return "";
                        }
                        const std::string r = (*cur)["$ref"].get<std::string>();
                        if (!seen_refs.insert(r).second) {
                            cycle = true;
                            break;
                        }
                        const auto rit = _refs.find(r);
                        if (rit == _refs.end()) {
                            _errors.push_back("Unresolved ref: " + r);
                            return "";
                        }
                        cur = &rit->second;
                    }
                    if (has_ref_siblings) {
                        if (!accumulate_json_weight(alt, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                            _errors.push_back("Schema oneOf/anyOf $ref sibling expansion exceeds memory budget");
                            return "";
                        }
                        json wrapped = json::object();
                        wrapped["allOf"] = json::array({alt, json{{"type", schema_type}}});
                        alt_slots.emplace_back(true, owned_alts.size());
                        owned_alts.push_back(std::move(wrapped));
                        continue;
                    }
                    if (cycle || !cur->is_object()) {
                        alt_slots.emplace_back(false, idx);
                        continue;
                    }
                    if (cur->contains("type")) {
                        std::unordered_set<std::string> ref_types;
                        if (!extract_type_set((*cur)["type"], ref_types)) return "";
                        const auto inter = intersect_type_sets(ref_types, allowed_types);
                        if (inter.empty()) {
                            if (!validate_disjoint_branch(*cur, idx)) return "";
                            continue;
                        }
                        if (!const_enum_compatible(*cur, inter)) {
                            if (!_errors.empty()) return "";
                            if (!validate_disjoint_branch(*cur, idx)) return "";
                            continue;
                        }
                        if (type_set_subset(ref_types, allowed_types)) {
                            alt_slots.emplace_back(false, idx);
                        } else {
                            if (!accumulate_json_weight(*cur, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                _errors.push_back("Schema oneOf/anyOf expansion exceeds memory budget");
                                return "";
                            }
                            json alt_copy(*cur);
                            alt_copy["type"] = make_type_json(inter);
                            alt_slots.emplace_back(true, owned_alts.size());
                            owned_alts.push_back(std::move(alt_copy));
                        }
                    } else {
                        if (!const_enum_compatible(*cur, allowed_types)) {
                            if (!_errors.empty()) return "";
                            if (!validate_disjoint_branch(*cur, idx)) return "";
                            continue;
                        }
                        if (!accumulate_json_weight(*cur, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                            _errors.push_back("Schema oneOf/anyOf expansion exceeds memory budget");
                            return "";
                        }
                        json alt_copy(*cur);
                        alt_copy["type"] = schema_type;
                        alt_slots.emplace_back(true, owned_alts.size());
                        owned_alts.push_back(std::move(alt_copy));
                    }
                } else if (alt.contains("type")) {
                    std::unordered_set<std::string> branch_types;
                    if (!extract_type_set(alt["type"], branch_types)) {
                        return "";
                    }
                    const auto inter = intersect_type_sets(branch_types, allowed_types);
                    if (inter.empty()) {
                        if (!validate_disjoint_branch(alt, idx)) return "";
                        continue;
                    }
                    if (!const_enum_compatible(alt, inter)) {
                        if (!_errors.empty()) return "";
                        if (!validate_disjoint_branch(alt, idx)) return "";
                        continue;
                    }
                    if (inter != branch_types) {
                        if (!accumulate_json_weight(alt, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                            _errors.push_back("Schema oneOf/anyOf expansion exceeds memory budget");
                            return "";
                        }
                        json alt_copy(alt);
                        alt_copy["type"] = make_type_json(inter);
                        alt_slots.emplace_back(true, owned_alts.size());
                        owned_alts.push_back(std::move(alt_copy));
                    } else {
                        alt_slots.emplace_back(false, idx);
                    }
                } else {
                    if (!const_enum_compatible(alt, allowed_types)) {
                        if (!_errors.empty()) return "";
                        if (!validate_disjoint_branch(alt, idx)) return "";
                        continue;
                    }
                    if (!accumulate_json_weight(alt, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                        _errors.push_back("Schema oneOf/anyOf expansion exceeds memory budget");
                        return "";
                    }
                    json alt_copy(alt);
                    alt_copy["type"] = schema_type;
                    alt_slots.emplace_back(true, owned_alts.size());
                    owned_alts.push_back(std::move(alt_copy));
                }
            }
            if (alt_slots.empty()) {
                _fail_unsatisfiable("oneOf/anyOf has no branches matching schema type");
                return "";
            }
            std::vector<const json *> alt_schemas;
            alt_schemas.reserve(alt_slots.size());
            for (const auto & slot : alt_slots) {
                alt_schemas.push_back(slot.first ? &owned_alts[slot.second] : &alts[slot.second]);
            }
            std::string union_rule = _generate_union_rule(name, alt_schemas);
            if (!_errors.empty() || union_rule.empty()) {
                return "";
            }
            return _add_rule(rule_name, union_rule);
        }
        if (schema.contains("const") && !schema.contains("allOf")) {
            if (has_other_constraints("const")) {
                if (!accumulate_json_weight(schema, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                    _errors.push_back("Schema const sibling expansion exceeds memory budget");
                    return "";
                }
                json wrapped(schema);
                wrapped["allOf"] = json::array();
                return visit(wrapped, name);
            }
            if (has_type && !json_matches_any_type(schema["const"], allowed_types)) {
                _fail_unsatisfiable("const value does not match schema type");
                return "";
            }
            return _add_rule(rule_name, _generate_constant_rule(schema["const"]));
        }
        if (schema.contains("enum") && !schema.contains("allOf")) {
            if (has_other_constraints("enum")) {
                if (!accumulate_json_weight(schema, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                    _errors.push_back("Schema enum sibling expansion exceeds memory budget");
                    return "";
                }
                json wrapped(schema);
                wrapped["allOf"] = json::array();
                return visit(wrapped, name);
            }
            if (!schema["enum"].is_array() || schema["enum"].empty()) {
                _errors.push_back("enum must be a non-empty array");
                return "";
            }
            if (schema["enum"].size() > 4096) {
                _errors.push_back("enum exceeds maximum element count (4096)");
                return "";
            }
            std::vector<std::string> enum_values;
            std::unordered_set<std::string> seen_rules;
            for (const auto & v : schema["enum"]) {
                if (has_type && !json_matches_any_type(v, allowed_types)) {
                    continue;
                }
                std::string r = _generate_constant_rule(v);
                if (seen_rules.insert(r).second) {
                    enum_values.push_back(std::move(r));
                }
            }
            if (enum_values.empty()) {
                _fail_unsatisfiable("enum has no values matching schema type");
                return "";
            }
            return _add_rule(rule_name, "(" + string_join(enum_values, " | ") + ")");
        }
        if (schema.contains("allOf")) {
            if (!schema["allOf"].is_array()) {
                _errors.push_back("allOf must be an array");
                return "";
            }
            constexpr size_t kMaxAllOfComponents = 256;
            constexpr size_t kMaxAllOfProperties = 1024;
            constexpr size_t kMaxAllOfEnumValues = 4096;
            constexpr size_t kMaxAllOfDistributeBranches = 64;
            constexpr int64_t kMaxSupportedInt = 999999999999999LL;

            // Phase A: Flatten $ref and nested allOf components to detect any disjunctive anyOf/oneOf branch
            // (including sibling anyOf/oneOf on `schema`) and soundly distribute A & (B1 | B2) -> (A & B1) | (A & B2).
            std::vector<const json *> flat_comps;
            std::vector<std::unique_ptr<json>> stripped_comps;
            size_t flat_seen = 0;
            const json * dist_union_arr = nullptr;
            std::string dist_union_key;
            size_t dist_comp_idx = 0;
            bool dist_from_sibling = false;
            if (schema.contains("anyOf") || schema.contains("oneOf")) {
                dist_union_key = schema.contains("oneOf") ? "oneOf" : "anyOf";
                const json & su = schema[dist_union_key];
                if (!su.is_array() || su.empty()) {
                    _errors.push_back("allOf sibling oneOf/anyOf must be a non-empty array");
                    return "";
                }
                dist_union_arr = &su;
                dist_from_sibling = true;
            }
            std::function<void(const json &, int)> flatten_comp = [&](const json & comp, int cdepth) {
                if (!_errors.empty()) return;
                if (++_visit_calls > kMaxVisitCalls) {
                    _errors.push_back("Schema exceeds maximum node visit budget");
                    return;
                }
                if (cdepth > kMaxSchemaDepth) {
                    _errors.push_back("Schema allOf recursion depth exceeds maximum limit (64)");
                    return;
                }
                if (++flat_seen > kMaxAllOfComponents) {
                    _errors.push_back("Schema allOf exceeds maximum component count (256)");
                    return;
                }
                if (!comp.is_object()) {
                    _errors.push_back("allOf component must be an object");
                    return;
                }
                if (comp.contains("$ref")) {
                    if (!comp["$ref"].is_string()) {
                        _errors.push_back("allOf $ref must be a string");
                        return;
                    }
                    const std::string ref = comp["$ref"].get<std::string>();
                    auto rit = _refs.find(ref);
                    if (rit == _refs.end()) {
                        _errors.push_back("Unresolved allOf ref: " + ref);
                        return;
                    }
                    flatten_comp(rit->second, cdepth + 1);
                    if (!_errors.empty()) return;
                }
                if (comp.contains("allOf")) {
                    if (!comp["allOf"].is_array()) {
                        _errors.push_back("nested allOf must be an array");
                        return;
                    }
                    for (const auto & sub : comp["allOf"]) {
                        flatten_comp(sub, cdepth + 1);
                        if (!_errors.empty()) return;
                    }
                }
                const bool has_self_union = comp.contains("anyOf") || comp.contains("oneOf");
                if (has_self_union && !dist_union_arr) {
                    const std::string ukey = comp.contains("oneOf") ? "oneOf" : "anyOf";
                    const json & u = comp[ukey];
                    if (!u.is_array() || u.empty()) {
                        _errors.push_back("allOf anyOf/oneOf must be a non-empty array");
                        return;
                    }
                    // Keep all other keywords (including the other of anyOf/oneOf if both exist) in flat_comps.
                    bool has_other_kw = false;
                    for (const auto & kv : comp.items()) {
                        if (kv.key() != "$ref" && kv.key() != "allOf" && kv.key() != ukey) {
                            has_other_kw = true;
                            break;
                        }
                    }
                    if (has_other_kw) {
                        auto sc = std::make_unique<json>(json::object());
                        for (const auto & kv : comp.items()) {
                            if (kv.key() != "$ref" && kv.key() != "allOf" && kv.key() != ukey) {
                                if (!accumulate_json_weight(kv.value(), _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                    _errors.push_back("Schema allOf expansion exceeds memory budget");
                                    return;
                                }
                                (*sc)[kv.key()] = kv.value();
                            }
                        }
                        flat_comps.push_back(sc.get());
                        stripped_comps.push_back(std::move(sc));
                    }
                    dist_union_arr = &u;
                    dist_union_key = ukey;
                    dist_comp_idx = flat_comps.size();
                    flat_comps.push_back(nullptr);  // placeholder replaced by each branch of `u`
                    return;
                }
                if (comp.contains("$ref") || comp.contains("allOf")) {
                    bool has_other_kw = false;
                    for (const auto & kv : comp.items()) {
                        if (kv.key() != "$ref" && kv.key() != "allOf") {
                            has_other_kw = true;
                            break;
                        }
                    }
                    if (!has_other_kw) return;
                    auto sc = std::make_unique<json>(json::object());
                    for (const auto & kv : comp.items()) {
                        if (kv.key() != "$ref" && kv.key() != "allOf") {
                            if (!accumulate_json_weight(kv.value(), _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                _errors.push_back("Schema allOf expansion exceeds memory budget");
                                return;
                            }
                            (*sc)[kv.key()] = kv.value();
                        }
                    }
                    flat_comps.push_back(sc.get());
                    stripped_comps.push_back(std::move(sc));
                } else {
                    flat_comps.push_back(&comp);
                }
            };
            if (!dist_from_sibling) {
                const auto & aarr = schema["allOf"];
                for (size_t ai = 0; ai < aarr.size(); ++ai) {
                    flatten_comp(aarr[ai], 0);
                    if (!_errors.empty()) return "";
                }
            }
            if (dist_union_arr != nullptr) {
                if (dist_union_arr->size() > kMaxAllOfDistributeBranches) {
                    _errors.push_back("Schema allOf/anyOf distribution exceeds branch limit (64)");
                    return "";
                }
                std::vector<std::string> ok_rules;
                std::vector<ErrorEntry> first_branch_err;
                {
                    ResetNonPrunableGuard rng(_non_prunable_depth);
                    for (size_t bi = 0; bi < dist_union_arr->size(); ++bi) {
                        const json & br = (*dist_union_arr)[bi];
                        if (!br.is_object()) {
                            _errors.push_back("allOf anyOf/oneOf branch must be an object");
                            return "";
                        }
                        json dist_schema = json::object();
                        for (const auto & kv : schema.items()) {
                            if (kv.key() == "allOf" || (dist_from_sibling && kv.key() == dist_union_key)) continue;
                            if (!accumulate_json_weight(kv.value(), _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                _errors.push_back("Schema allOf/anyOf distribution exceeds memory budget");
                                return "";
                            }
                            dist_schema[kv.key()] = kv.value();
                        }
                        json new_allof = json::array();
                        if (dist_from_sibling) {
                            const auto & aarr = schema["allOf"];
                            for (size_t ai = 0; ai < aarr.size(); ++ai) {
                                if (!accumulate_json_weight(aarr[ai], _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                    _errors.push_back("Schema allOf/anyOf distribution exceeds memory budget");
                                    return "";
                                }
                                new_allof.push_back(aarr[ai]);
                            }
                            if (!accumulate_json_weight(br, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                _errors.push_back("Schema allOf/anyOf distribution exceeds memory budget");
                                return "";
                            }
                            new_allof.push_back(br);
                        } else {
                            for (size_t ci = 0; ci < flat_comps.size(); ++ci) {
                                const bool is_dist = (ci == dist_comp_idx);
                                const json * cp = is_dist ? &br : flat_comps[ci];
                                if (!cp) continue;
                                if (!accumulate_json_weight(*cp, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                                    _errors.push_back("Schema allOf/anyOf distribution exceeds memory budget");
                                    return "";
                                }
                                new_allof.push_back(*cp);
                            }
                        }
                        dist_schema["allOf"] = std::move(new_allof);
                        const JournalMark branch_mark = _mark_journal();
                        const size_t errs_before = _errors.size();
                        const std::string sub_rule = visit(dist_schema, name + (name.empty() ? "" : "-") + "alt-" + std::to_string(bi));
                        if (_errors.size() == errs_before && !sub_rule.empty()) {
                            ok_rules.push_back(sub_rule);
                        } else if (_errors.size() > errs_before) {
                            // Prune ONLY proven-unsatisfiable branches; every hard/syntax/unsupported/budget error fails closed.
                            if (!_errors.all_unsatisfiable_from(errs_before)) return "";
                            if (first_branch_err.empty()) {
                                first_branch_err.assign(_errors.items.begin() + static_cast<std::ptrdiff_t>(errs_before), _errors.items.end());
                            }
                            _errors.resize(errs_before);
                            _rollback_journal(branch_mark);
                        } else {
                            _rollback_journal(branch_mark);
                        }
                    }
                }
                if (ok_rules.empty()) {
                    if (!first_branch_err.empty()) {
                        if (_non_prunable_depth > 0) {
                            for (auto & e : first_branch_err) e.unsatisfiable = false;
                        }
                        _errors.items.insert(_errors.items.end(), first_branch_err.begin(), first_branch_err.end());
                    } else {
                        _fail_unsatisfiable("Schema allOf/anyOf has no satisfiable branch");
                    }
                    return "";
                }
                return _add_rule(rule_name, "(" + string_join(ok_rules, " | ") + ")");
            }

            // Phase B: Pure conjunctive allOf intersection over flat_comps (zero disjunctive branches).
            static const json kTrueJson = true;
            static const json kFalseJson = false;
            bool type_constrained = has_type;
            std::unordered_set<std::string> eff_types = has_type ? allowed_types : kValidJsonTypes;
            bool type_unsat = false;
            std::vector<ErrorEntry> type_unsat_err;
            bool saw_object_kw = false;
            std::unordered_set<std::string> required;
            std::vector<std::pair<std::string, const json *>> properties;
            std::unordered_map<std::string, size_t> prop_index;
            std::vector<std::unique_ptr<json>> synth_props;
            bool has_additional_props = false;
            const json * eff_additional_props = nullptr;
            struct ApScope {
                std::unordered_set<std::string_view> own_keys;
                const json * ap_schema = nullptr;
            };
            std::vector<ApScope> ap_scopes;
            struct EnumAgg {
                size_t count = 0;
                const json * sample = nullptr;
                std::vector<std::string> rules;
                std::unordered_set<std::string> rule_set;
            };
            std::map<std::string, EnumAgg> enum_values;
            size_t total_enum_rule_bytes = 0;
            size_t n_enum_branches = 0;

            bool has_min_len = false, has_max_len = false;
            int64_t min_len = 0, max_len = -1;
            bool has_pattern = false, has_format = false;
            std::string single_pattern, single_format;
            bool has_min_items = false, has_max_items = false, has_items = false, items_is_prefix = false;
            int64_t min_items = 0, max_items = -1;
            const json * items_ptr = nullptr;
            bool has_min_int = false, has_max_int = false;
            int64_t min_int = std::numeric_limits<int64_t>::min();
            int64_t max_int = std::numeric_limits<int64_t>::max();
            const std::string & hybrid_name = name;

            auto make_synth_allof = [&](const json & a, const json & b) -> const json * {
                if (!accumulate_json_weight(a, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes) ||
                    !accumulate_json_weight(b, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                    _errors.push_back("Schema allOf property expansion exceeds memory budget");
                    return nullptr;
                }
                auto merged_prop = std::make_unique<json>(json{
                    {"allOf", json::array({a, b})}
                });
                const json * raw = merged_prop.get();
                synth_props.push_back(std::move(merged_prop));
                return raw;
            };

            auto intersect_types = [&](const std::unordered_set<std::string> & other) -> bool {
                if (type_unsat) return true;
                std::unordered_set<std::string> next;
                for (const auto & t : eff_types) {
                    if (other.find(t) != other.end()) {
                        next.insert(t);
                    } else if (t == "integer" && other.find("number") != other.end()) {
                        next.insert("integer");
                    } else if (t == "number" && other.find("integer") != other.end()) {
                        next.insert("integer");
                    }
                }
                eff_types = std::move(next);
                type_constrained = true;
                if (eff_types.empty()) {
                    const size_t errs_before = _errors.size();
                    _fail_unsatisfiable("Schema allOf has incompatible type constraints");
                    if (!_errors.all_unsatisfiable_from(errs_before)) {
                        return false;
                    }
                    type_unsat_err.assign(_errors.items.begin() + static_cast<std::ptrdiff_t>(errs_before), _errors.items.end());
                    _errors.resize(errs_before);
                    type_unsat = true;
                }
                return true;
            };

            std::function<bool(const json &, std::string &, int)> append_canonical_key =
                [&](const json & v, std::string & out, int depth) -> bool {
                    if (depth > kMaxSchemaDepth) {
                        _errors.push_back("Schema allOf enum/const nesting depth exceeds maximum limit (64)");
                        return false;
                    }
                    auto append_str = [&](std::string_view sv) -> bool {
                        if (sv.size() > kMaxRuleBytes - out.size()) {
                            _errors.push_back("Schema allOf enum/const canonical key exceeds byte budget");
                            return false;
                        }
                        out.append(sv.data(), sv.size());
                        return true;
                    };
                    if (v.is_null()) {
                        return append_str("Z");
                    }
                    if (v.is_boolean()) {
                        return append_str(v.get<bool>() ? "B:1" : "B:0");
                    }
                    if (v.is_string()) {
                        const auto & s = v.get_ref<const std::string &>();
                        const std::string hdr = "S:" + std::to_string(s.size()) + ":";
                        return append_str(hdr) && append_str(s);
                    }
                    if (v.is_number_unsigned()) {
                        return append_str("N:U:" + std::to_string(v.get<uint64_t>()));
                    }
                    if (v.is_number_integer()) {
                        const int64_t s = v.get<int64_t>();
                        if (s >= 0) {
                            return append_str("N:U:" + std::to_string(static_cast<uint64_t>(s)));
                        }
                        return append_str("N:I:" + std::to_string(s));
                    }
                    if (v.is_number_float()) {
                        double d = v.get<double>();
                        if (!std::isfinite(d)) {
                            _errors.push_back("Invalid non-finite number in allOf enum/const");
                            return false;
                        }
                        if (d == 0.0) d = 0.0;  // normalize -0.0 to +0.0
                        if (std::trunc(d) == d) {
                            const double two64 = std::ldexp(1.0, 64);
                            const double neg_two63 = -std::ldexp(1.0, 63);
                            if (d >= 0.0 && d < two64) {
                                return append_str("N:U:" + std::to_string(static_cast<uint64_t>(d)));
                            }
                            if (d < 0.0 && d >= neg_two63) {
                                return append_str("N:I:" + std::to_string(static_cast<int64_t>(d)));
                            }
                        }
                        uint64_t bits = 0;
                        std::memcpy(&bits, &d, sizeof(bits));
                        char hex[24];
                        std::snprintf(hex, sizeof(hex), "N:F:%016llx", static_cast<unsigned long long>(bits));
                        return append_str(hex);
                    }
                    if (v.is_array()) {
                        if (!append_str("A:[")) return false;
                        for (size_t idx = 0; idx < v.size(); ++idx) {
                            if (idx > 0 && !append_str(",")) return false;
                            if (!append_canonical_key(v[idx], out, depth + 1)) return false;
                        }
                        return append_str("]");
                    }
                    if (v.is_object()) {
                        std::vector<std::pair<std::string_view, const json *>> entries;
                        entries.reserve(v.size());
                        for (const auto & kv : v.items()) {
                            entries.emplace_back(kv.key(), &kv.value());
                        }
                        std::sort(entries.begin(), entries.end(),
                                  [](const auto & a, const auto & b) { return a.first < b.first; });
                        if (!append_str("O:{")) return false;
                        for (const auto & kv : entries) {
                            const std::string khdr = std::to_string(kv.first.size()) + ":";
                            if (!append_str(khdr) || !append_str(kv.first) || !append_str("=")) return false;
                            if (!append_canonical_key(*kv.second, out, depth + 1)) return false;
                            if (!append_str(",")) return false;
                        }
                        return append_str("}");
                    }
                    _errors.push_back("Unsupported JSON value in allOf enum/const");
                    return false;
                };

            auto add_conj_enum_branch = [&](const std::vector<const json *> & vals) -> bool {
                struct BranchEnumEntry {
                    const json * sample = nullptr;
                    std::vector<std::string> rules;
                    std::unordered_set<std::string> rule_set;
                };
                std::map<std::string, BranchEnumEntry> cur;
                for (const json * vp : vals) {
                    std::string canon;
                    if (!append_canonical_key(*vp, canon, 0)) {
                        return false;
                    }
                    const auto rule = _generate_constant_rule(*vp);
                    if (rule.size() > kMaxRuleBytes) {
                        _errors.push_back("Schema allOf enum rule exceeds byte budget");
                        return false;
                    }
                    auto cit = cur.find(canon);
                    if (cit == cur.end()) {
                        if (cur.size() >= kMaxAllOfEnumValues) {
                            _errors.push_back("Schema allOf exceeds maximum enum value count (4096)");
                            return false;
                        }
                        BranchEnumEntry ent;
                        ent.sample = vp;
                        ent.rule_set.insert(rule);
                        ent.rules.push_back(rule);
                        cur.emplace(std::move(canon), std::move(ent));
                    } else if (cit->second.rule_set.insert(rule).second) {
                        cit->second.rules.push_back(rule);
                    }
                }
                ++n_enum_branches;
                for (auto & kv : cur) {
                    auto eit = enum_values.find(kv.first);
                    if (eit == enum_values.end()) {
                        if (n_enum_branches > 1) {
                            // Keys absent from earlier enum branches can never survive the intersection.
                            continue;
                        }
                        if (enum_values.size() >= kMaxAllOfEnumValues) {
                            _errors.push_back("Schema allOf exceeds maximum enum value count (4096)");
                            return false;
                        }
                        EnumAgg agg;
                        agg.count = 1;
                        agg.sample = kv.second.sample;
                        for (auto & r : kv.second.rules) {
                            if (r.size() > kMaxRuleBytes - total_enum_rule_bytes) {
                                _errors.push_back("Schema allOf enum rule exceeds byte budget");
                                return false;
                            }
                            total_enum_rule_bytes += r.size();
                            agg.rule_set.insert(r);
                            agg.rules.push_back(std::move(r));
                        }
                        enum_values.emplace(kv.first, std::move(agg));
                    } else {
                        eit->second.count += 1;
                        for (auto & r : kv.second.rules) {
                            if (eit->second.rule_set.insert(r).second) {
                                if (r.size() > kMaxRuleBytes - total_enum_rule_bytes) {
                                    _errors.push_back("Schema allOf enum rule exceeds byte budget");
                                    return false;
                                }
                                total_enum_rule_bytes += r.size();
                                eit->second.rules.push_back(std::move(r));
                            }
                        }
                    }
                }
                if (n_enum_branches > 1) {
                    for (auto it = enum_values.begin(); it != enum_values.end(); ) {
                        if (it->second.count < n_enum_branches) {
                            for (const auto & r : it->second.rules) {
                                total_enum_rule_bytes = (total_enum_rule_bytes >= r.size()) ? (total_enum_rule_bytes - r.size()) : 0;
                            }
                            it = enum_values.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
                return true;
            };

            auto merge_conj_component = [&](const json & comp) -> bool {
                if (comp.contains("type")) {
                    std::unordered_set<std::string> ct;
                    if (!extract_type_set(comp["type"], ct)) return false;
                    if (!intersect_types(ct)) return false;
                }
                if (comp.contains("required")) {
                    if (!comp["required"].is_array()) {
                        _errors.push_back("allOf required must be an array");
                        return false;
                    }
                    saw_object_kw = true;
                    for (const auto & item : comp["required"]) {
                        if (!item.is_string()) {
                            _errors.push_back("allOf required elements must be strings");
                            return false;
                        }
                        required.insert(item.get<std::string>());
                    }
                }
                if (comp.contains("properties")) {
                    if (!comp["properties"].is_object()) {
                        _errors.push_back("allOf properties must be an object");
                        return false;
                    }
                    saw_object_kw = true;
                    for (const auto & prop : comp["properties"].items()) {
                        if (!prop.value().is_object()) {
                            _errors.push_back("allOf property schema must be an object");
                            return false;
                        }
                        if (prop.key().size() > kMaxCopiedStrBytes - _copied_str_bytes) {
                            _errors.push_back("Schema allOf property expansion exceeds memory budget");
                            return false;
                        }
                        _copied_str_bytes += prop.key().size();
                        if (!accumulate_json_weight(prop.value(), _copied_nodes, _copied_str_bytes,
                                                    kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                            _errors.push_back("Schema allOf property expansion exceeds memory budget");
                            return false;
                        }
                        auto pit = prop_index.find(prop.key());
                        if (pit != prop_index.end()) {
                            const json * prev = properties[pit->second].second;
                            if (*prev != prop.value()) {
                                const json * merged = make_synth_allof(*prev, prop.value());
                                if (!merged) return false;
                                properties[pit->second].second = merged;
                            }
                        } else {
                            if (properties.size() >= kMaxAllOfProperties) {
                                _errors.push_back("Schema allOf exceeds maximum property count (1024)");
                                return false;
                            }
                            prop_index.emplace(prop.key(), properties.size());
                            properties.emplace_back(prop.key(), &prop.value());
                        }
                    }
                }
                if (comp.contains("additionalProperties")) {
                    const json & ap = comp["additionalProperties"];
                    if (!ap.is_boolean() && !ap.is_object()) {
                        _errors.push_back("additionalProperties must be a boolean or object");
                        return false;
                    }
                    if (ap == true) {
                        if (!has_additional_props) {
                            eff_additional_props = &kTrueJson;
                            has_additional_props = true;
                        }
                    } else {
                        saw_object_kw = true;
                        ApScope scope;
                        if (comp.contains("properties") && comp["properties"].is_object()) {
                            for (const auto & pkv : comp["properties"].items()) {
                                scope.own_keys.insert(pkv.key());
                            }
                        }
                        scope.ap_schema = &ap;
                        ap_scopes.push_back(std::move(scope));
                        if (!has_additional_props || (eff_additional_props && *eff_additional_props == true)) {
                            eff_additional_props = &ap;
                            has_additional_props = true;
                        } else if (ap == false || (eff_additional_props && *eff_additional_props == false)) {
                            eff_additional_props = &kFalseJson;
                        } else if (eff_additional_props && ap != *eff_additional_props) {
                            _errors.push_back("Unsupported allOf: conflicting additionalProperties schemas");
                            return false;
                        }
                    }
                }
                if (comp.contains("minLength")) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(comp["minLength"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid minLength value in allOf");
                        return false;
                    }
                    min_len = has_min_len ? std::max(min_len, v) : v;
                    has_min_len = true;
                }
                if (comp.contains("maxLength") && !comp["maxLength"].is_null()) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(comp["maxLength"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid maxLength value in allOf");
                        return false;
                    }
                    max_len = has_max_len ? std::min(max_len, v) : v;
                    has_max_len = true;
                }
                if (comp.contains("pattern")) {
                    if (!comp["pattern"].is_string()) {
                        _errors.push_back("pattern must be a string");
                        return false;
                    }
                    const std::string pat = comp["pattern"].get<std::string>();
                    if (has_pattern && single_pattern != pat) {
                        _errors.push_back("Unsupported allOf: intersecting multiple pattern constraints");
                        return false;
                    }
                    single_pattern = pat;
                    has_pattern = true;
                }
                if (comp.contains("format")) {
                    if (!comp["format"].is_string()) {
                        _errors.push_back("format must be a string");
                        return false;
                    }
                    const std::string fmt = comp["format"].get<std::string>();
                    if (has_format && single_format != fmt) {
                        _errors.push_back("Unsupported allOf: intersecting multiple format constraints");
                        return false;
                    }
                    single_format = fmt;
                    has_format = true;
                }
                if (comp.contains("minItems")) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(comp["minItems"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid minItems value in allOf");
                        return false;
                    }
                    min_items = has_min_items ? std::max(min_items, v) : v;
                    has_min_items = true;
                }
                if (comp.contains("maxItems") && !comp["maxItems"].is_null()) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(comp["maxItems"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid maxItems value in allOf");
                        return false;
                    }
                    max_items = has_max_items ? std::min(max_items, v) : v;
                    has_max_items = true;
                }
                if (comp.contains("items") || comp.contains("prefixItems")) {
                    if (comp.contains("items") && comp.contains("prefixItems")) {
                        _errors.push_back("Unsupported allOf: combining prefixItems and items is not supported");
                        return false;
                    }
                    if (has_items) {
                        _errors.push_back("Unsupported allOf: intersecting multiple items/prefixItems constraints");
                        return false;
                    }
                    items_is_prefix = !comp.contains("items");
                    items_ptr = items_is_prefix ? &comp["prefixItems"] : &comp["items"];
                    if (items_is_prefix) {
                        if (!items_ptr->is_array()) {
                            _errors.push_back("prefixItems must be an array");
                            return false;
                        }
                        for (const auto & elem : *items_ptr) {
                            if (!elem.is_object()) {
                                _errors.push_back("prefixItems elements must be JSON objects");
                                return false;
                            }
                        }
                    } else if (!items_ptr->is_object()) {
                        if (!items_ptr->is_array()) {
                            _errors.push_back("Array items/prefixItems must be an object or array");
                            return false;
                        }
                        for (const auto & elem : *items_ptr) {
                            if (!elem.is_object()) {
                                _errors.push_back("Array items tuple elements must be JSON objects");
                                return false;
                            }
                        }
                    }
                    has_items = true;
                }
                if (comp.contains("minimum")) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(comp["minimum"], -kMaxSupportedInt, kMaxSupportedInt, v)) {
                        _errors.push_back("Invalid or out-of-range minimum in allOf");
                        return false;
                    }
                    min_int = has_min_int ? std::max(min_int, v) : v;
                    has_min_int = true;
                }
                if (comp.contains("exclusiveMinimum")) {
                    int64_t ev = 0;
                    if (!extract_bounded_i64(comp["exclusiveMinimum"], -kMaxSupportedInt, kMaxSupportedInt - 1, ev)) {
                        _errors.push_back("Invalid or out-of-range exclusiveMinimum in allOf");
                        return false;
                    }
                    min_int = has_min_int ? std::max(min_int, ev + 1) : (ev + 1);
                    has_min_int = true;
                }
                if (comp.contains("maximum")) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(comp["maximum"], -kMaxSupportedInt, kMaxSupportedInt, v)) {
                        _errors.push_back("Invalid or out-of-range maximum in allOf");
                        return false;
                    }
                    max_int = has_max_int ? std::min(max_int, v) : v;
                    has_max_int = true;
                }
                if (comp.contains("exclusiveMaximum")) {
                    int64_t ev = 0;
                    if (!extract_bounded_i64(comp["exclusiveMaximum"], -kMaxSupportedInt + 1, kMaxSupportedInt, ev)) {
                        _errors.push_back("Invalid or out-of-range exclusiveMaximum in allOf");
                        return false;
                    }
                    max_int = has_max_int ? std::min(max_int, ev - 1) : (ev - 1);
                    has_max_int = true;
                }
                if (comp.contains("const")) {
                    if (!accumulate_json_weight(comp["const"], _copied_nodes, _copied_str_bytes,
                                                kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                        _errors.push_back("Schema allOf const expansion exceeds memory budget");
                        return false;
                    }
                    if (!add_conj_enum_branch({&comp["const"]})) return false;
                }
                if (comp.contains("enum")) {
                    if (!comp["enum"].is_array() || comp["enum"].empty()) {
                        _errors.push_back("allOf enum must be a non-empty array");
                        return false;
                    }
                    if (comp["enum"].size() > kMaxAllOfEnumValues) {
                        _errors.push_back("Schema allOf enum exceeds maximum element count (4096)");
                        return false;
                    }
                    if (!accumulate_json_weight(comp["enum"], _copied_nodes, _copied_str_bytes,
                                                kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                        _errors.push_back("Schema allOf enum expansion exceeds memory budget");
                        return false;
                    }
                    std::vector<const json *> vals;
                    vals.reserve(comp["enum"].size());
                    for (const auto & v : comp["enum"]) vals.push_back(&v);
                    if (!add_conj_enum_branch(vals)) return false;
                }
                for (const auto & kv : comp.items()) {
                    const std::string & k = kv.key();
                    if (k == "$ref" || k == "allOf" || k == "type" || k == "const" || k == "enum" ||
                        k == "properties" || k == "required" || k == "additionalProperties" ||
                        k == "minLength" || k == "maxLength" || k == "pattern" || k == "format" ||
                        k == "minItems" || k == "maxItems" || k == "items" || k == "prefixItems" ||
                        k == "minimum" || k == "maximum" || k == "exclusiveMinimum" || k == "exclusiveMaximum" ||
                        kKnownConstraintKeys.find(k) == kKnownConstraintKeys.end()) {
                        continue;
                    }
                    _errors.push_back("Unsupported allOf constraint keyword: " + k);
                    return false;
                }
                return true;
            };

            if (!merge_conj_component(schema)) {
                return "";
            }
            for (const json * fc : flat_comps) {
                if (!fc) continue;
                if (!merge_conj_component(*fc)) {
                    return "";
                }
            }
            if (!_errors.empty()) return "";
            auto check_subschema_hard_err = [&](const json & sub, const std::string & sub_nm) -> bool {
                const JournalMark m = _mark_journal();
                const size_t e0 = _errors.size();
                {
                    ResetNonPrunableGuard rng(_non_prunable_depth);
                    (void)visit(sub, sub_nm);
                }
                const bool hard = (_errors.size() > e0) && !_errors.all_unsatisfiable_from(e0);
                _rollback_journal(m);
                if (hard) return false;
                _errors.resize(e0);
                return true;
            };
            auto validate_collected_subschemas = [&](bool chk_pat, bool chk_props, bool chk_aps, bool chk_items) -> bool {
                if (chk_pat && has_pattern) {
                    const JournalMark m = _mark_journal();
                    const size_t e0 = _errors.size();
                    (void)_visit_pattern(single_pattern, rule_name + "-chk-pat");
                    const bool hard = (_errors.size() > e0) && !_errors.all_unsatisfiable_from(e0);
                    _rollback_journal(m);
                    if (hard) return false;
                    _errors.resize(e0);
                }
                if (chk_props) {
                    for (const auto & pkv : properties) {
                        if (pkv.second && !check_subschema_hard_err(*pkv.second, rule_name + "-chk-prop-" + pkv.first)) return false;
                    }
                }
                if (chk_aps) {
                    for (size_t si = 0; si < ap_scopes.size(); ++si) {
                        if (ap_scopes[si].ap_schema && ap_scopes[si].ap_schema->is_object()) {
                            if (!check_subschema_hard_err(*ap_scopes[si].ap_schema, rule_name + "-chk-ap-" + std::to_string(si))) return false;
                        }
                    }
                }
                if (chk_items && has_items && items_ptr) {
                    if (items_ptr->is_object()) {
                        if (!check_subschema_hard_err(*items_ptr, rule_name + "-chk-item")) return false;
                    } else if (items_ptr->is_array()) {
                        for (size_t idx = 0; idx < items_ptr->size(); ++idx) {
                            if (!check_subschema_hard_err((*items_ptr)[idx], rule_name + "-chk-item-" + std::to_string(idx))) return false;
                        }
                    }
                }
                return true;
            };
            if (type_unsat) {
                // Before returning prunable unsatisfiability, validate pattern & subschemas so disjoint types
                // never mask hard syntax/schema errors in other branches of allOf.
                if (!validate_collected_subschemas(true, true, true, true)) return "";
                _errors.items.insert(_errors.items.end(), type_unsat_err.begin(), type_unsat_err.end());
                return "";
            }
            auto fail_type_unsat = [&](const std::string & msg) {
                if (eff_types.size() > 1) {
                    _errors.push_back("Unsupported allOf (multi-type): " + msg);
                } else {
                    _fail_unsatisfiable(msg);
                }
            };
            const bool has_str_kw = has_min_len || has_max_len || has_pattern || has_format;
            const bool has_arr_kw = has_min_items || has_max_items || has_items;
            const bool has_int_kw = has_min_int || has_max_int;
            const bool eff_obj = saw_object_kw && (eff_types.find("object") != eff_types.end());
            const bool eff_str = has_str_kw && (eff_types.find("string") != eff_types.end());
            const bool eff_arr = has_arr_kw && (eff_types.find("array") != eff_types.end());
            const bool eff_num = has_int_kw && (eff_types.find("number") != eff_types.end());
            const bool eff_int = has_int_kw && (eff_types.find("integer") != eff_types.end());
            if (eff_num) {
                _errors.push_back("Unsupported allOf: numeric bounds require integer type (non-integer number unsupported)");
                return "";
            }
            if (eff_str && ((has_pattern && (has_min_len || has_max_len || has_format)) ||
                            (has_format && (has_min_len || has_max_len)))) {
                _errors.push_back("Unsupported allOf: intersecting pattern/format with length constraints");
                return "";
            }
            if ((eff_obj && (eff_str || eff_arr || eff_int)) ||
                (eff_str && (eff_arr || eff_int)) ||
                (eff_arr && eff_int)) {
                _errors.push_back("Unsupported allOf: combining multiple type-specific constraints across multiple types");
                return "";
            }
            // Validate any collected subschemas/pattern whose type is not active in eff_types so
            // type-mismatched keywords never silently hide hard schema/pattern errors.
            if (!validate_collected_subschemas(!eff_str, !eff_obj, !eff_obj, !eff_arr)) return "";
            if (n_enum_branches > 0) {
                if (eff_obj || eff_str || eff_arr || eff_int) {
                    _errors.push_back("Unsupported allOf: cannot combine enum/const with non-enum structural constraints");
                    return "";
                }
                std::vector<std::string> enum_intersection;
                for (const auto & p : enum_values) {
                    if (p.second.count == n_enum_branches) {
                        if (type_constrained && !json_matches_any_type(*p.second.sample, eff_types)) {
                            continue;
                        }
                        for (const auto & r : p.second.rules) {
                            enum_intersection.push_back(r);
                        }
                    }
                }
                if (enum_intersection.empty()) {
                    _fail_unsatisfiable("Schema allOf enum intersection is empty");
                    return "";
                }
                return _add_rule(rule_name, "(" + string_join(enum_intersection, " | ") + ")");
            }
            if (eff_obj) {
                // Enforce per-component additionalProperties scoping (JSON Schema Draft 7 / 2020-12).
                for (const auto & scope : ap_scopes) {
                    if (scope.ap_schema && *scope.ap_schema == false) {
                        for (const auto & rk : required) {
                            if (scope.own_keys.find(rk) == scope.own_keys.end()) {
                                if (!validate_collected_subschemas(false, true, true, false)) return "";
                                fail_type_unsat("Schema allOf requires property '" + rk + "' forbidden by sibling additionalProperties: false");
                                return "";
                            }
                        }
                        std::vector<std::pair<std::string, const json *>> kept;
                        kept.reserve(properties.size());
                        prop_index.clear();
                        for (const auto & kv : properties) {
                            if (scope.own_keys.find(kv.first) != scope.own_keys.end()) {
                                prop_index.emplace(kv.first, kept.size());
                                kept.push_back(kv);
                            } else if (kv.second && !check_subschema_hard_err(*kv.second, rule_name + "-chk-drop-" + kv.first)) {
                                return "";
                            }
                        }
                        properties = std::move(kept);
                    } else if (scope.ap_schema && scope.ap_schema->is_object()) {
                        for (auto & kv : properties) {
                            if (scope.own_keys.find(kv.first) == scope.own_keys.end() && *kv.second != *scope.ap_schema) {
                                const json * merged = make_synth_allof(*kv.second, *scope.ap_schema);
                                if (!merged) return "";
                                kv.second = merged;
                            }
                        }
                    }
                }
                // Validate any object ap_scopes that were superseded (e.g. by a sibling additionalProperties: false).
                for (size_t si = 0; si < ap_scopes.size(); ++si) {
                    if (ap_scopes[si].ap_schema && ap_scopes[si].ap_schema->is_object() &&
                        ap_scopes[si].ap_schema != eff_additional_props) {
                        if (!check_subschema_hard_err(*ap_scopes[si].ap_schema, rule_name + "-chk-ap-" + std::to_string(si))) return "";
                    }
                }
                // Ensure every required key has a corresponding property entry (fail closed if additionalProperties == false).
                for (const auto & rk : required) {
                    if (prop_index.find(rk) == prop_index.end()) {
                        if (has_additional_props && eff_additional_props && *eff_additional_props == false) {
                            if (!validate_collected_subschemas(false, true, true, false)) return "";
                            fail_type_unsat("Schema allOf requires undeclared property '" + rk + "' while additionalProperties is false");
                            return "";
                        }
                        if (properties.size() >= kMaxAllOfProperties) {
                            _errors.push_back("Schema allOf exceeds maximum property count (1024)");
                            return "";
                        }
                        if (has_additional_props && eff_additional_props && eff_additional_props->is_object()) {
                            prop_index.emplace(rk, properties.size());
                            properties.emplace_back(rk, eff_additional_props);
                        } else {
                            auto any_p = std::make_unique<json>(json{{"description", "any"}});
                            prop_index.emplace(rk, properties.size());
                            properties.emplace_back(rk, any_p.get());
                            synth_props.push_back(std::move(any_p));
                        }
                    }
                }
                std::string obj_rule;
                {
                    NonPrunableGuard npg(_non_prunable_depth, eff_types.size() > 1);
                    obj_rule = _build_object_rule(
                        properties, required, hybrid_name,
                        (has_additional_props && eff_additional_props) ? *eff_additional_props : kNullJson);
                }
                if (!_errors.empty() || obj_rule.empty()) {
                    return "";
                }
                if (!type_constrained || eff_types.size() <= 1) {
                    return _add_rule(rule_name, obj_rule);
                }
                std::vector<std::string> union_alts;
                union_alts.push_back(_add_rule(rule_name + "-object", obj_rule));
                static const char * kOrder[] = {"null", "boolean", "array", "number", "integer", "string"};
                {
                    NonPrunableGuard npg(_non_prunable_depth, true);
                    for (const char * k : kOrder) {
                        if (eff_types.find(k) != eff_types.end()) {
                            json ts = {{"type", k}};
                            std::string tr = visit(ts, name + (name.empty() ? "" : "-") + k);
                            if (!_errors.empty() || tr.empty()) {
                                return "";
                            }
                            union_alts.push_back(std::move(tr));
                        }
                    }
                }
                return _add_rule(rule_name, "(" + string_join(union_alts, " | ") + ")");
            }
            if (eff_str && has_min_len && has_max_len && min_len > max_len) {
                if (!validate_collected_subschemas(true, false, false, false)) return "";
                fail_type_unsat("Invalid minLength/maxLength range in allOf");
                return "";
            }
            if (eff_arr && has_min_items && has_max_items && min_items > max_items) {
                if (!validate_collected_subschemas(false, false, false, true)) return "";
                fail_type_unsat("Invalid minItems/maxItems range in allOf");
                return "";
            }
            if (eff_int && has_min_int && has_max_int && min_int > max_int) {
                fail_type_unsat("Invalid minimum/maximum range in allOf");
                return "";
            }
            if (!type_constrained && !eff_str && !eff_arr && !eff_int) {
                return _add_rule(rule_name, _add_primitive("value", PRIMITIVE_RULES.at("value")));
            }
            json merged = json::object();
            if (type_constrained) {
                merged["type"] = make_type_json(eff_types);
            } else if (eff_str) {
                merged["type"] = "string";
            } else if (eff_arr) {
                merged["type"] = "array";
            } else if (eff_int) {
                merged["type"] = "integer";
            }
            if (eff_str) {
                if (has_min_len) merged["minLength"] = min_len;
                if (has_max_len) merged["maxLength"] = max_len;
                if (has_pattern) merged["pattern"] = single_pattern;
                if (has_format) merged["format"] = single_format;
            }
            if (eff_arr) {
                if (has_min_items) merged["minItems"] = min_items;
                if (has_max_items) merged["maxItems"] = max_items;
                if (has_items && items_ptr) {
                    if (!accumulate_json_weight(*items_ptr, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                        _errors.push_back("Schema allOf items expansion exceeds memory budget");
                        return "";
                    }
                    merged[items_is_prefix ? "prefixItems" : "items"] = *items_ptr;
                } else if (has_min_items || has_max_items) {
                    // Ensure visit() enforces minItems/maxItems even when items is omitted (any JSON value per element).
                    merged["items"] = json{{"description", "any"}};
                }
            }
            if (eff_int) {
                if (has_min_int) merged["minimum"] = min_int;
                if (has_max_int) merged["maximum"] = max_int;
            }
            {
                NonPrunableGuard npg(_non_prunable_depth, eff_types.size() > 1);
                return visit(merged, name);
            }
        }
        const bool has_num_bounds = schema.contains("minimum") || schema.contains("exclusiveMinimum") ||
                                    schema.contains("maximum") || schema.contains("exclusiveMaximum");
        if (has_num_bounds) {
            if (schema_type.is_array()) {
                if (allowed_types.find("number") != allowed_types.end()) {
                    _errors.push_back("Unsupported schema: numeric bounds on non-integer 'number' type are not supported");
                    return "";
                }
            } else if (schema_type.is_null() || schema_type == "number") {
                _errors.push_back("Unsupported schema: numeric bounds require type 'integer' (non-integer 'number' unsupported)");
                return "";
            }
        }
        if (schema_type.is_array()) {
            std::unordered_set<std::string> seen_types;
            std::vector<json> schema_types;
            for (const auto & t : schema_type) {
                const std::string ts = t.get<std::string>();
                if (!seen_types.insert(ts).second) {
                    continue;
                }
                if (!accumulate_json_weight(schema, _copied_nodes, _copied_str_bytes, kMaxCopiedNodes, kMaxCopiedStrBytes)) {
                    _errors.push_back("Schema type-array expansion exceeds memory budget");
                    return "";
                }
                json schema_copy(schema);
                schema_copy["type"] = ts;
                schema_types.push_back(std::move(schema_copy));
            }
            std::vector<const json *> type_ptrs;
            type_ptrs.reserve(schema_types.size());
            for (const auto & st : schema_types) {
                type_ptrs.push_back(&st);
            }
            std::string union_rule = _generate_union_rule(name, type_ptrs);
            if (!_errors.empty() || union_rule.empty()) {
                return "";
            }
            return _add_rule(rule_name, union_rule);
        }
        auto check_direct_subschema_hard_err = [&](const json & sub, const std::string & sub_nm) -> bool {
            const JournalMark m = _mark_journal();
            const size_t e0 = _errors.size();
            {
                ResetNonPrunableGuard rng(_non_prunable_depth);
                (void)visit(sub, sub_nm);
            }
            const bool hard = (_errors.size() > e0) && !_errors.all_unsatisfiable_from(e0);
            _rollback_journal(m);
            if (hard) return false;
            _errors.resize(e0);
            return true;
        };
        if (schema_type.is_string()) {
            // Validate non-applicable subschemas/pattern when schema_type excludes them so hard schema errors never slip past.
            if (schema_type != "object") {
                if (schema.contains("required")) {
                    if (!schema["required"].is_array()) {
                        _errors.push_back("required must be an array");
                        return "";
                    }
                    for (const auto & item : schema["required"]) {
                        if (!item.is_string()) {
                            _errors.push_back("required elements must be strings");
                            return "";
                        }
                    }
                }
                if (schema.contains("properties")) {
                    if (!schema["properties"].is_object()) {
                        _errors.push_back("properties must be an object");
                        return "";
                    }
                    for (const auto & prop : schema["properties"].items()) {
                        if (!check_direct_subschema_hard_err(prop.value(), rule_name + "-chk-prop-" + prop.key())) return "";
                    }
                }
                if (schema.contains("additionalProperties")) {
                    const json & ap = schema["additionalProperties"];
                    if (!ap.is_boolean() && !ap.is_object()) {
                        _errors.push_back("additionalProperties must be a boolean or object");
                        return "";
                    }
                    if (ap.is_object() && !check_direct_subschema_hard_err(ap, rule_name + "-chk-ap")) return "";
                }
            }
            if (schema_type != "array") {
                if (schema.contains("minItems")) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(schema["minItems"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid minItems value");
                        return "";
                    }
                }
                if (schema.contains("maxItems") && !schema["maxItems"].is_null()) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(schema["maxItems"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid maxItems value");
                        return "";
                    }
                }
                if (schema.contains("items")) {
                    const json & it = schema["items"];
                    if (it.is_object()) {
                        if (!check_direct_subschema_hard_err(it, rule_name + "-chk-item")) return "";
                    } else if (it.is_array()) {
                        for (size_t idx = 0; idx < it.size(); ++idx) {
                            if (!check_direct_subschema_hard_err(it[idx], rule_name + "-chk-item-" + std::to_string(idx))) return "";
                        }
                    } else {
                        _errors.push_back("Array items must be an object or array");
                        return "";
                    }
                }
                if (schema.contains("prefixItems")) {
                    const json & pi = schema["prefixItems"];
                    if (!pi.is_array()) {
                        _errors.push_back("prefixItems must be an array");
                        return "";
                    }
                    for (size_t idx = 0; idx < pi.size(); ++idx) {
                        if (!check_direct_subschema_hard_err(pi[idx], rule_name + "-chk-pitem-" + std::to_string(idx))) return "";
                    }
                }
            }
            if (schema_type != "string") {
                if (schema.contains("minLength")) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(schema["minLength"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid minLength value");
                        return "";
                    }
                }
                if (schema.contains("maxLength") && !schema["maxLength"].is_null()) {
                    int64_t v = 0;
                    if (!extract_bounded_i64(schema["maxLength"], 0, std::numeric_limits<int>::max(), v)) {
                        _errors.push_back("Invalid maxLength value");
                        return "";
                    }
                }
                if (schema.contains("pattern")) {
                    if (!schema["pattern"].is_string()) {
                        _errors.push_back("pattern must be a string");
                        return "";
                    }
                    const JournalMark m = _mark_journal();
                    const size_t e0 = _errors.size();
                    (void)_visit_pattern(schema["pattern"].get<std::string>(), rule_name + "-chk-pat");
                    const bool hard = (_errors.size() > e0) && !_errors.all_unsatisfiable_from(e0);
                    _rollback_journal(m);
                    if (hard) return "";
                    _errors.resize(e0);
                }
            }
            if (schema_type != "integer" && schema_type != "number") {
                for (const char * nb_kw : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}) {
                    if (schema.contains(nb_kw)) {
                        const json & v = schema[nb_kw];
                        if (!v.is_number() || (v.is_number_float() && !std::isfinite(v.get<double>()))) {
                            _errors.push_back(std::string("Invalid numeric bound value for ") + nb_kw);
                            return "";
                        }
                    }
                }
            }
        } else if (schema_type.is_null()) {
            if (schema.contains("additionalProperties")) {
                const json & ap = schema["additionalProperties"];
                if (!ap.is_boolean() && !ap.is_object()) {
                    _errors.push_back("additionalProperties must be a boolean or object");
                    return "";
                }
            }
            const bool has_obj_kw = schema.contains("properties") || schema.contains("required") ||
                                    (schema.contains("additionalProperties") && schema["additionalProperties"] != true);
            const bool has_arr_kw = schema.contains("items") || schema.contains("prefixItems") ||
                                    schema.contains("minItems") ||
                                    (schema.contains("maxItems") && !schema["maxItems"].is_null());
            const bool has_str_kw = schema.contains("pattern") || schema.contains("minLength") ||
                                    (schema.contains("maxLength") && !schema["maxLength"].is_null()) ||
                                    is_uuid_format(schema_format) ||
                                    STRING_FORMAT_RULES.find(schema_format + "-string") != STRING_FORMAT_RULES.end();
            if (static_cast<int>(has_obj_kw) + static_cast<int>(has_arr_kw) + static_cast<int>(has_str_kw) > 1) {
                _errors.push_back("Unsupported schema: combining multiple type-specific constraints without a restricting type");
                return "";
            }
        }
        if ((schema_type.is_null() || schema_type == "object")
                && (schema.contains("properties") || schema.contains("required") ||
                    (schema.contains("additionalProperties") && schema["additionalProperties"] != true))) {
            std::unordered_set<std::string> required;
            if (schema.contains("required")) {
                if (!schema["required"].is_array()) {
                    _errors.push_back("required must be an array");
                    return "";
                }
                for (const auto & item : schema["required"]) {
                    if (!item.is_string()) {
                        _errors.push_back("required elements must be strings");
                        return "";
                    }
                    required.insert(item.get<std::string>());
                }
            }
            if (schema.contains("additionalProperties")) {
                const json & ap = schema["additionalProperties"];
                if (!ap.is_boolean() && !ap.is_object()) {
                    _errors.push_back("additionalProperties must be a boolean or object");
                    return "";
                }
            }
            std::vector<std::pair<std::string, const json *>> properties;
            std::unordered_set<std::string> prop_names_set;
            std::vector<std::unique_ptr<json>> synth_req_props;
            if (schema.contains("properties")) {
                if (!schema["properties"].is_object()) {
                    _errors.push_back("properties must be an object");
                    return "";
                }
                if (schema["properties"].size() > 1024) {
                    _errors.push_back("Object schema exceeds maximum property count (1024)");
                    return "";
                }
                properties.reserve(schema["properties"].size());
                for (const auto & prop : schema["properties"].items()) {
                    properties.emplace_back(prop.key(), &prop.value());
                    prop_names_set.insert(prop.key());
                }
            }
            const bool has_ap = schema.contains("additionalProperties");
            const json & ap_val = has_ap ? schema["additionalProperties"] : kNullJson;
            std::string obj_rule;
            {
                NonPrunableGuard npg(_non_prunable_depth, schema_type.is_null());
                for (const auto & rk : required) {
                    if (prop_names_set.find(rk) == prop_names_set.end()) {
                        if (has_ap && ap_val == false) {
                            for (const auto & pkv : properties) {
                                if (pkv.second && !check_direct_subschema_hard_err(*pkv.second, rule_name + "-chk-prop-" + pkv.first)) return "";
                            }
                            _fail_unsatisfiable("Object schema requires undeclared property '" + rk + "' while additionalProperties is false");
                            return "";
                        }
                        if (properties.size() >= 1024) {
                            _errors.push_back("Object schema exceeds maximum property count (1024)");
                            return "";
                        }
                        if (has_ap && ap_val.is_object()) {
                            properties.emplace_back(rk, &ap_val);
                            prop_names_set.insert(rk);
                        } else {
                            auto any_p = std::make_unique<json>(json{{"description", "any"}});
                            properties.emplace_back(rk, any_p.get());
                            prop_names_set.insert(rk);
                            synth_req_props.push_back(std::move(any_p));
                        }
                    }
                }
                obj_rule = _build_object_rule(properties, required, name, ap_val);
            }
            if (!_errors.empty() || obj_rule.empty()) {
                return "";
            }
            return _add_rule(rule_name, obj_rule);
        }
        if ((schema_type.is_null() || schema_type == "array") &&
                (schema.contains("items") || schema.contains("prefixItems") ||
                 schema.contains("minItems") || (schema.contains("maxItems") && !schema["maxItems"].is_null()))) {
            if (schema.contains("items") && schema.contains("prefixItems")) {
                _errors.push_back("Unsupported schema: combining prefixItems and items is not supported");
                return "";
            }
            if (schema.contains("prefixItems") && !schema["prefixItems"].is_array()) {
                _errors.push_back("prefixItems must be an array");
                return "";
            }
            int min_items = 0;
            int max_items = -1;
            bool has_max_items = false;
            if (schema.contains("minItems")) {
                int64_t v = 0;
                if (!extract_bounded_i64(schema["minItems"], 0, std::numeric_limits<int>::max(), v)) {
                    _errors.push_back("Invalid minItems value");
                    return "";
                }
                min_items = static_cast<int>(v);
            }
            if (schema.contains("maxItems") && !schema["maxItems"].is_null()) {
                int64_t v = 0;
                if (!extract_bounded_i64(schema["maxItems"], 0, std::numeric_limits<int>::max(), v)) {
                    _errors.push_back("Invalid maxItems value");
                    return "";
                }
                max_items = static_cast<int>(v);
                has_max_items = true;
            }
            NonPrunableGuard npg_arr(_non_prunable_depth, schema_type.is_null());
            if (min_items < 0 || (has_max_items && max_items < min_items)) {
                if (schema.contains("items")) {
                    const json & it = schema["items"];
                    if (it.is_object()) {
                        if (!check_direct_subschema_hard_err(it, rule_name + "-chk-item")) return "";
                    } else if (it.is_array()) {
                        for (size_t idx = 0; idx < it.size(); ++idx) {
                            if (!check_direct_subschema_hard_err(it[idx], rule_name + "-chk-item-" + std::to_string(idx))) return "";
                        }
                    } else {
                        _errors.push_back("Array items must be an object or array");
                        return "";
                    }
                } else if (schema.contains("prefixItems")) {
                    const json & pi = schema["prefixItems"];
                    if (!pi.is_array()) {
                        _errors.push_back("prefixItems must be an array");
                        return "";
                    }
                    for (size_t idx = 0; idx < pi.size(); ++idx) {
                        if (!check_direct_subschema_hard_err(pi[idx], rule_name + "-chk-pitem-" + std::to_string(idx))) return "";
                    }
                }
                _fail_unsatisfiable("Invalid minItems/maxItems range");
                return "";
            }
            static const json kAnyItem = json{{"description", "any"}};
            const json & items = schema.contains("items") ? schema["items"]
                               : schema.contains("prefixItems") ? schema["prefixItems"]
                               : kAnyItem;
            if (items.is_array()) {
                if (min_items > static_cast<int>(items.size()) ||
                    (has_max_items && max_items < static_cast<int>(items.size()))) {
                    _errors.push_back("Unsupported schema: tuple array length differs from minItems/maxItems");
                    return "";
                }
                const JournalMark tup_mark = _mark_journal();
                bool saw_unsat = false;
                std::vector<ErrorEntry> first_unsat_err;
                std::string rule = "\"[\" space ";
                for (size_t i = 0; i < items.size(); i++) {
                    if (i > 0) {
                        rule += " \",\" space ";
                    }
                    const JournalMark elem_mark = _mark_journal();
                    const size_t elem_errs = _errors.size();
                    std::string elem_rule;
                    {
                        NonPrunableGuard npg_i(_non_prunable_depth, !saw_unsat && static_cast<int>(i) >= min_items);
                        elem_rule = visit(items[i], name + (name.empty() ? "" : "-") + "tuple-" + std::to_string(i));
                    }
                    if (_errors.size() > elem_errs) {
                        if (!_errors.all_unsatisfiable_from(elem_errs)) {
                            _rollback_journal(tup_mark);
                            return "";
                        }
                        if (first_unsat_err.empty()) {
                            first_unsat_err.assign(_errors.items.begin() + static_cast<std::ptrdiff_t>(elem_errs), _errors.items.end());
                        }
                        _errors.resize(elem_errs);
                        _rollback_journal(elem_mark);
                        saw_unsat = true;
                        continue;
                    }
                    if (elem_rule.empty()) {
                        _rollback_journal(tup_mark);
                        return "";
                    }
                    if (saw_unsat) {
                        _rollback_journal(elem_mark);
                    } else {
                        rule += elem_rule;
                    }
                }
                if (saw_unsat) {
                    _rollback_journal(tup_mark);
                    _errors.items.insert(_errors.items.end(), first_unsat_err.begin(), first_unsat_err.end());
                    return "";
                }
                rule += " space \"]\"";
                return _add_rule(rule_name, rule);
            }
            if (!items.is_object()) {
                _errors.push_back("Array items/prefixItems must be an object or array");
                return "";
            }
            std::string item_rule_name;
            {
                NonPrunableGuard npg(_non_prunable_depth, min_items == 0);
                item_rule_name = visit(items, name + (name.empty() ? "" : "-") + "item");
            }
            if (!_errors.empty() || item_rule_name.empty()) {
                return "";
            }
            return _add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, min_items, has_max_items ? max_items : -1, "\",\" space") + " space \"]\"");
        }
        if ((schema_type.is_null() || schema_type == "string") && schema.contains("pattern")) {
            if (!schema["pattern"].is_string()) {
                _errors.push_back("pattern must be a string");
                return "";
            }
            if (schema.contains("minLength") || (schema.contains("maxLength") && !schema["maxLength"].is_null()) || !schema_format.empty()) {
                _errors.push_back("Unsupported schema: combining pattern with length/format constraints is not supported");
                return "";
            }
            return _visit_pattern(schema["pattern"].get<std::string>(), rule_name);
        }
        if ((schema_type.is_null() || schema_type == "string") && is_uuid_format(schema_format)) {
            if (schema.contains("minLength") || (schema.contains("maxLength") && !schema["maxLength"].is_null())) {
                _errors.push_back("Unsupported schema: combining format with length constraints is not supported");
                return "";
            }
            return _add_primitive(rule_name == "root" ? "root" : schema_format, PRIMITIVE_RULES.at("uuid"));
        }
        if ((schema_type.is_null() || schema_type == "string") && STRING_FORMAT_RULES.find(schema_format + "-string") != STRING_FORMAT_RULES.end()) {
            if (schema.contains("minLength") || (schema.contains("maxLength") && !schema["maxLength"].is_null())) {
                _errors.push_back("Unsupported schema: combining format with length constraints is not supported");
                return "";
            }
            auto prim_name = schema_format + "-string";
            return _add_rule(rule_name, _add_primitive(prim_name, STRING_FORMAT_RULES.at(prim_name)));
        }
        if ((schema_type.is_null() || schema_type == "string") &&
                (schema.contains("minLength") || (schema.contains("maxLength") && !schema["maxLength"].is_null()))) {
            std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
            int min_len = 0;
            int max_len = -1;
            bool has_max_len = false;
            if (schema.contains("minLength")) {
                int64_t v = 0;
                if (!extract_bounded_i64(schema["minLength"], 0, std::numeric_limits<int>::max(), v)) {
                    _errors.push_back("Invalid minLength value");
                    return "";
                }
                min_len = static_cast<int>(v);
            }
            if (schema.contains("maxLength") && !schema["maxLength"].is_null()) {
                int64_t v = 0;
                if (!extract_bounded_i64(schema["maxLength"], 0, std::numeric_limits<int>::max(), v)) {
                    _errors.push_back("Invalid maxLength value");
                    return "";
                }
                max_len = static_cast<int>(v);
                has_max_len = true;
            }
            if (min_len < 0 || (has_max_len && max_len < min_len)) {
                NonPrunableGuard npg(_non_prunable_depth, schema_type.is_null());
                _fail_unsatisfiable("Invalid minLength/maxLength range");
                return "";
            }
            return _add_rule(rule_name, "\"\\\"\" " + build_repetition(char_rule, min_len, has_max_len ? max_len : -1) + " \"\\\"\"");
        }
        if (schema_type == "integer" && has_num_bounds) {
            constexpr int64_t kMaxSupportedInt = 999999999999999LL;  // 15 digits: safe for decimals_left=16 and negation/+-1
            int64_t min_value = std::numeric_limits<int64_t>::min();
            int64_t max_value = std::numeric_limits<int64_t>::max();
            bool has_min = false;
            bool has_max = false;
            if (schema.contains("minimum")) {
                int64_t v = 0;
                if (!extract_bounded_i64(schema["minimum"], -kMaxSupportedInt, kMaxSupportedInt, v)) {
                    _errors.push_back("Invalid or out-of-range integer minimum");
                    return "";
                }
                min_value = v;
                has_min = true;
            }
            if (schema.contains("exclusiveMinimum")) {
                int64_t ev = 0;
                if (!extract_bounded_i64(schema["exclusiveMinimum"], -kMaxSupportedInt, kMaxSupportedInt - 1, ev)) {
                    _errors.push_back("Invalid or out-of-range integer exclusiveMinimum");
                    return "";
                }
                const int64_t cand = ev + 1;
                min_value = has_min ? std::max(min_value, cand) : cand;
                has_min = true;
            }
            if (schema.contains("maximum")) {
                int64_t v = 0;
                if (!extract_bounded_i64(schema["maximum"], -kMaxSupportedInt, kMaxSupportedInt, v)) {
                    _errors.push_back("Invalid or out-of-range integer maximum");
                    return "";
                }
                max_value = v;
                has_max = true;
            }
            if (schema.contains("exclusiveMaximum")) {
                int64_t ev = 0;
                if (!extract_bounded_i64(schema["exclusiveMaximum"], -kMaxSupportedInt + 1, kMaxSupportedInt, ev)) {
                    _errors.push_back("Invalid or out-of-range integer exclusiveMaximum");
                    return "";
                }
                const int64_t cand = ev - 1;
                max_value = has_max ? std::min(max_value, cand) : cand;
                has_max = true;
            }
            if ((has_min && (min_value < -kMaxSupportedInt || min_value > kMaxSupportedInt)) ||
                (has_max && (max_value < -kMaxSupportedInt || max_value > kMaxSupportedInt))) {
                _errors.push_back("Invalid or out-of-range integer minimum/maximum bounds");
                return "";
            }
            if (has_min && has_max && min_value > max_value) {
                _fail_unsatisfiable("Invalid integer minimum/maximum range");
                return "";
            }
            std::stringstream out;
            out << "(";
            build_min_max_int(min_value, max_value, out);
            out << ")";
            return _add_rule(rule_name, out.str());
        }
        if (schema.empty() || schema_type == "object") {
            return _add_rule(rule_name, _add_primitive("object", PRIMITIVE_RULES.at("object")));
        }
        if (schema_type.is_null() && schema.is_object()) {
            // No type constraint and no recognized structural keywords (e.g. {"description": "..."}).
            // Per JSON Schema semantics this is equivalent to {} and accepts any value.
            return _add_rule(rule_name, _add_primitive("value", PRIMITIVE_RULES.at("value")));
        }
        if (!schema_type.is_string() ||
            kValidJsonTypes.find(schema_type.get<std::string>()) == kValidJsonTypes.end() ||
            PRIMITIVE_RULES.find(schema_type.get<std::string>()) == PRIMITIVE_RULES.end()) {
            _errors.push_back("Unrecognized schema: " + schema.dump());
            return "";
        }
        // TODO: support minimum, maximum, exclusiveMinimum, exclusiveMaximum at least for zero
        return _add_primitive(rule_name == "root" ? "root" : schema_type.get<std::string>(), PRIMITIVE_RULES.at(schema_type.get<std::string>()));
    }

    void check_errors() {
        if (!_errors.empty()) {
            throw std::invalid_argument("JSON schema conversion failed:\n" + string_join(_errors.messages(), "\n"));
        }
        // _warnings (unsupported pattern syntax) are not printed: the grammar is still usable
    }

    std::string format_grammar() {
        std::stringstream ss;
        for (const auto & kv : _rules) {
            ss << kv.first << " ::= " << kv.second << '\n';
        }
        return ss.str();
    }
};

// common_schema_info implementation (pimpl)

common_schema_info::common_schema_info()
    : impl_(std::make_unique<common_schema_converter>(
        [](const std::string &) { return json(); },
        false)) {}

common_schema_info::~common_schema_info() = default;

common_schema_info::common_schema_info(common_schema_info &&) noexcept = default;
common_schema_info & common_schema_info::operator=(common_schema_info &&) noexcept = default;

void common_schema_info::resolve_refs(nlohmann::ordered_json & schema) {
    impl_->resolve_refs(schema, "");
}

// Determines if a JSON schema can resolve to a string type through any path.
// Some models emit raw string values rather than JSON-encoded strings for string parameters.
// If any branch of the schema (via oneOf, anyOf, $ref, etc.) permits a string, this returns
// true, allowing callers to handle the value as a raw string for simplicity.
bool common_schema_info::resolves_to_string(const nlohmann::ordered_json & schema) {
    std::unordered_set<std::string> visited_refs;
    int depth = 0;

    std::function<bool(const json &)> check = [&](const json & s) -> bool {
        struct DepthGuard {
            int& d;
            DepthGuard(int& depth) : d(depth) { ++d; }
            ~DepthGuard() { --d; }
        } guard(depth);
        if (depth > 64 || !s.is_object()) {
            return false;
        }

        // Handle $ref
        if (s.contains("$ref")) {
            if (!s["$ref"].is_string()) {
                return false;
            }
            const std::string ref = s["$ref"].get<std::string>();
            if (visited_refs.find(ref) != visited_refs.end()) {
                // Circular reference, assume not a string to be safe
                return false;
            }
            visited_refs.insert(ref);
            auto it = impl_->_refs.find(ref);
            if (it != impl_->_refs.end()) {
                return check(it->second);
            }
            return false;
        }

        // Check type field
        if (s.contains("type")) {
            const json & schema_type = s["type"];
            if (schema_type.is_string()) {
                if (schema_type == "string") {
                    return true;
                }
            } else if (schema_type.is_array()) {
                // Type can be an array like ["string", "null"]
                for (const auto & t : schema_type) {
                    if (t == "string") {
                        return true;
                    }
                }
            }
        }

        // Check oneOf/anyOf - if any alternative can be a string
        if (s.contains("oneOf") && s["oneOf"].is_array()) {
            for (const auto & alt : s["oneOf"]) {
                if (check(alt)) {
                    return true;
                }
            }
        }
        if (s.contains("anyOf") && s["anyOf"].is_array()) {
            for (const auto & alt : s["anyOf"]) {
                if (check(alt)) {
                    return true;
                }
            }
        }

        // Check allOf - all components must be compatible with string type
        if (s.contains("allOf") && s["allOf"].is_array() && !s["allOf"].empty()) {
            bool all_string = true;
            for (const auto & component : s["allOf"]) {
                if (!check(component)) {
                    all_string = false;
                    break;
                }
            }
            if (all_string) {
                return true;
            }
        }

        // Check const - if the constant value is a string
        if (s.contains("const")) {
            if (s["const"].is_string()) {
                return true;
            }
        }

        // Check enum - if any enum value is a string
        if (s.contains("enum") && s["enum"].is_array()) {
            for (const auto & val : s["enum"]) {
                if (val.is_string()) {
                    return true;
                }
            }
        }

        // String-specific keywords imply string type
        if (s.contains("pattern") || s.contains("minLength") || s.contains("maxLength")) {
            return true;
        }

        // Check format - many formats imply string
        if (s.contains("format") && s["format"].is_string()) {
            const std::string fmt = s["format"].get<std::string>();
            if (fmt == "date" || fmt == "time" || fmt == "date-time" ||
                fmt == "uri" || fmt == "email" || fmt == "hostname" ||
                fmt == "ipv4" || fmt == "ipv6" || fmt == "uuid" ||
                fmt.find("uuid") == 0) {
                return true;
            }
        }

        return false;
    };

    return check(schema);
}

std::string json_schema_to_grammar(const json & schema, bool force_gbnf) {
    (void)force_gbnf;
    return build_grammar([&](const common_grammar_builder & callbacks) {
        auto copy = schema;
        callbacks.resolve_refs(copy);
        callbacks.add_schema("", copy);
    });
}

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options) {
    common_schema_converter converter([&](const std::string &) { return json(); }, options.dotall);
    common_grammar_builder builder {
        /* .add_rule = */ [&](const std::string & name, const std::string & rule) {
            return converter._add_rule(name, rule);
        },
        /* .add_schema = */ [&](const std::string & name, const nlohmann::ordered_json & schema) {
            return converter.visit(schema, name == "root" ? "" : name);
        },
        /* .resolve_refs = */ [&](nlohmann::ordered_json & schema) {
            converter.resolve_refs(schema, "");
        }
    };
    cb(builder);
    converter.check_errors();
    return converter.format_grammar();
}

}  // namespace vx::gbnf
