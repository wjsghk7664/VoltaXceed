#pragma once
// Shared <think> / [THINK] re-entry, markdown code-fence, and tool-call block state machine
// used by both Router (text-level in openai.cpp) and Scheduler (token-level in sched.cpp), so
// reasoning_content extraction, reasoning_tokens accounting, reasoning_budget_tokens
// enforcement, and overlap suppression agree 1:1 across interleaved reasoning segments and
// NEVER mutate or miscount `<think>` / `[THINK]` occurring inside tool-call arguments.
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vx::serve {

struct ThinkFenceTracker {
  enum class ToolBlockKind : uint8_t {
    None = 0,
    QwenXml,        // <tool_call> ... </tool_call>
    Hy4Xml,         // <tool_call:opensource> ... </tool_call:opensource>
    Dsml,           // <｜DSML｜( )?(calls|function_calls)> ... </｜DSML｜( )?(calls|function_calls)>
    MistralHeader,  // [TOOL_CALLS] ... [ARGS]
    MistralArgs,    // [ARGS] { balanced JSON object }
  };

  bool in_code_fence = false;
  int inline_code_ticks = 0;
  int bt_run = 0;
  bool at_line_start = true;
  bool prev_was_nl = false;
  bool seen_think_or_tool = false;

  bool track_tools = false;
  bool mistral_dialect = false;
  bool hy4_dialect = false;
  ToolBlockKind tool_kind = ToolBlockKind::None;
  bool m_json_started = false;
  int m_json_depth = 0;
  bool m_json_in_str = false;
  bool m_json_esc = false;
  std::string tag_tail;
  std::string think_tag_tail;
  int pending_close_toks = 0;

  void reset(bool start_in_think, bool enable_tool_tracking = false, bool is_mistral = false, bool is_hy4 = false) {
    in_code_fence = false;
    inline_code_ticks = 0;
    bt_run = 0;
    at_line_start = true;
    prev_was_nl = false;
    seen_think_or_tool = start_in_think;
    track_tools = enable_tool_tracking;
    mistral_dialect = is_mistral;
    hy4_dialect = is_hy4;
    tool_kind = ToolBlockKind::None;
    m_json_started = false;
    m_json_depth = 0;
    m_json_in_str = false;
    m_json_esc = false;
    tag_tail.clear();
    think_tag_tail.clear();
    pending_close_toks = 0;
  }

  bool in_tool_block() const { return tool_kind != ToolBlockKind::None; }

  void flush_backtick_run() {
    if (bt_run <= 0) return;
    if (in_code_fence) {
      if (bt_run >= 3) in_code_fence = false;
    } else if (inline_code_ticks > 0) {
      if (bt_run == inline_code_ticks) inline_code_ticks = 0;
    } else {
      if (bt_run >= 3) {
        in_code_fence = true;
      } else {
        inline_code_ticks = bt_run;
      }
    }
    bt_run = 0;
  }

  void feed_content(std::string_view s) {
    for (char ch : s) {
      if (track_tools) {
        if (tool_kind != ToolBlockKind::None) {
          step_in_tool(ch);
          continue;
        }
        // Outside a tool block: update fence/line tracking AND match tool-opening tags across token boundaries.
        step_fence_char(ch);
        step_open_tool(ch);
      } else {
        step_fence_char(ch);
      }
    }
  }

  // Byte-stream detector for split-token closing tags (`</think>` or `[/THINK]`) while inside reasoning.
  // Tracks how many consecutive tokens were purely buffered as a partial close-tag prefix so exact
  // `reasoning_tokens` counts never include the closing tag itself (or subsequent final-answer tokens),
  // while false prefixes (e.g. `</foo>`) are flushed back into the reasoning count.
  struct ReasoningCloseStep {
    bool closed = false;
    int flushed_tokens = 0;  // reasoning tokens confirmed by this step (0 if purely held as partial close tag)
  };

  ReasoningCloseStep feed_reasoning_token(std::string_view sv) {
    ReasoningCloseStep res{};
    const std::string_view close_tag =
        hy4_dialect ? std::string_view("</think:opensource>")
                    : (mistral_dialect ? std::string_view("[/THINK]") : std::string_view("</think>"));
    const char lead = close_tag.front();
    bool saw_non_tag_byte = false;
    for (size_t i = 0; i < sv.size(); ++i) {
      const char ch = sv[i];
      if (think_tag_tail.empty() && ch != lead) {
        saw_non_tag_byte = true;
        continue;
      }
      think_tag_tail.push_back(ch);
      for (;;) {
        if (think_tag_tail == close_tag) {
          // Closing tag completed. Discard any tokens held purely as part of this closing tag;
          // if earlier bytes in THIS token belonged to reasoning text, count this token once.
          if (saw_non_tag_byte) res.flushed_tokens += 1;
          pending_close_toks = 0;
          think_tag_tail.clear();
          on_exit_think();
          if (i + 1 < sv.size()) feed_content(sv.substr(i + 1));
          res.closed = true;
          return res;
        }
        if (close_tag.size() > think_tag_tail.size() &&
            close_tag.compare(0, think_tag_tail.size(), think_tag_tail) == 0) {
          break;
        }
        // Mismatch: any bytes shifted out belong to reasoning text, so flush previously held prefix tokens.
        saw_non_tag_byte = true;
        if (pending_close_toks > 0) {
          res.flushed_tokens += pending_close_toks;
          pending_close_toks = 0;
        }
        think_tag_tail.erase(0, 1);
        while (!think_tag_tail.empty() && think_tag_tail.front() != lead) {
          think_tag_tail.erase(0, 1);
        }
        if (think_tag_tail.empty()) break;
      }
    }
    if (!think_tag_tail.empty() && !saw_non_tag_byte) {
      // Entire token extended a live close-tag prefix; defer counting until confirmed mismatch or close.
      ++pending_close_toks;
      return res;
    }
    res.flushed_tokens += pending_close_toks + 1;
    pending_close_toks = 0;
    return res;
  }

  // Byte-stream detector for split-token opening tags (`<think>` or `[THINK]`) when think_start_id < 0.
  // Returns true iff an eligible opening tag completed inside `sv` (updating tracker state to match Router).
  bool feed_content_check_open_think(std::string_view sv, bool& think_open_allowed, bool allow_mid_think) {
    const std::string_view open_tag =
        hy4_dialect ? std::string_view("<think:opensource>")
                    : (mistral_dialect ? std::string_view("[THINK]") : std::string_view("<think>"));
    const char lead = open_tag.front();
    for (size_t i = 0; i < sv.size(); ++i) {
      const char ch = sv[i];
      if (!in_tool_block() && (think_open_allowed || allow_mid_think)) {
        if (!think_tag_tail.empty() || ch == lead) {
          const bool was_empty = think_tag_tail.empty();
          if (was_empty) {
            const bool eligible = think_open_allowed || (allow_mid_think && can_reenter_after());
            if (!eligible) {
              feed_content(std::string_view(&ch, 1));
              if (think_open_allowed && ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') {
                think_open_allowed = false;
              }
              continue;
            }
          }
          think_tag_tail.push_back(ch);
          if (think_tag_tail == open_tag) {
            think_tag_tail.clear();
            think_open_allowed = false;
            on_enter_think();
            if (i + 1 < sv.size()) {
              // Any trailing bytes in the same token after `<think>` belong to reasoning; check for immediate close.
              const auto rstep = feed_reasoning_token(sv.substr(i + 1));
              if (rstep.closed) return false;
            }
            return true;
          }
          if (open_tag.size() > think_tag_tail.size() &&
              open_tag.compare(0, think_tag_tail.size(), think_tag_tail) == 0) {
            continue;
          }
          // Not an open tag: shift out mismatched leading bytes as ordinary content,
          // preserving the longest valid prefix of `open_tag` at an eligible boundary.
          std::string flushed;
          flushed.swap(think_tag_tail);
          size_t pos = 0;
          while (pos < flushed.size()) {
            const char fc = flushed[pos++];
            feed_content(std::string_view(&fc, 1));
            if (think_open_allowed && fc != ' ' && fc != '\t' && fc != '\n' && fc != '\r') {
              think_open_allowed = false;
            }
            const std::string_view rem(flushed.data() + pos, flushed.size() - pos);
            if (!rem.empty() && rem.size() < open_tag.size() &&
                open_tag.compare(0, rem.size(), rem) == 0 &&
                (think_open_allowed || (allow_mid_think && can_reenter_after()))) {
              think_tag_tail.assign(rem);
              break;
            }
          }
          continue;
        }
      } else if (!think_tag_tail.empty()) {
        std::string flushed;
        flushed.swap(think_tag_tail);
        feed_content(flushed);
      }
      feed_content(std::string_view(&ch, 1));
      if (think_open_allowed && ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') {
        think_open_allowed = false;
      }
    }
    return false;
  }

  // Non-mutating lookahead: returns true iff `<think>` / `[THINK]` immediately after `prefix`
  // is allowed to re-enter reasoning (outside tool-call blocks, markdown fenced code blocks,
  // and inline backtick code spans, and either after an earlier think/tool block or at line start).
  bool can_reenter_after(std::string_view prefix = {}) const {
    ThinkFenceTracker probe = *this;
    if (!prefix.empty()) probe.feed_content(prefix);
    if (probe.in_tool_block()) return false;
    probe.flush_backtick_run();
    if (probe.in_code_fence || probe.inline_code_ticks > 0) return false;
    return probe.seen_think_or_tool || probe.at_line_start;
  }

  void on_enter_think() {
    seen_think_or_tool = true;
    tag_tail.clear();
    think_tag_tail.clear();
    pending_close_toks = 0;
  }

  void on_exit_think() {
    flush_backtick_run();
    inline_code_ticks = 0;
    prev_was_nl = false;
    seen_think_or_tool = true;
    at_line_start = true;
    tag_tail.clear();
    think_tag_tail.clear();
    pending_close_toks = 0;
  }

  void on_tool_event() { seen_think_or_tool = true; }

 private:
  void step_fence_char(char ch) {
    if (ch == '`') {
      ++bt_run;
      prev_was_nl = false;
      at_line_start = false;
      return;
    }
    flush_backtick_run();
    if (ch == '\n') {
      if (prev_was_nl) inline_code_ticks = 0;  // CommonMark paragraph break resets unclosed inline code span
      prev_was_nl = true;
      at_line_start = true;
    } else if (ch == '\r') {
      at_line_start = true;
    } else if (ch == ' ' || ch == '\t') {
      // keep at_line_start & prev_was_nl
    } else {
      prev_was_nl = false;
      at_line_start = false;
    }
  }

  void exit_tool_block() {
    tool_kind = ToolBlockKind::None;
    m_json_started = false;
    m_json_depth = 0;
    m_json_in_str = false;
    m_json_esc = false;
    tag_tail.clear();
    think_tag_tail.clear();
    pending_close_toks = 0;
    flush_backtick_run();
    inline_code_ticks = 0;
    prev_was_nl = false;
    seen_think_or_tool = true;
    at_line_start = true;
  }

  // Advances `tag_tail` by one byte against `tags` (all sharing `lead_ch`).
  // Returns the matched tag index `[0..N-1]` on exact match (clearing `tag_tail`), or -1 otherwise.
  template <size_t N>
  int match_tag_stream(char ch, char lead_ch, const std::array<std::string_view, N>& tags) {
    if (tag_tail.empty() && ch != lead_ch) return -1;
    tag_tail.push_back(ch);
    for (;;) {
      bool any_prefix = false;
      for (size_t i = 0; i < N; ++i) {
        if (tag_tail == tags[i]) {
          tag_tail.clear();
          return static_cast<int>(i);
        }
        if (tags[i].size() > tag_tail.size() &&
            tags[i].compare(0, tag_tail.size(), tag_tail) == 0) {
          any_prefix = true;
        }
      }
      if (any_prefix || tag_tail.empty()) return -1;
      tag_tail.erase(0, 1);
      while (!tag_tail.empty() && tag_tail.front() != lead_ch) tag_tail.erase(0, 1);
    }
  }

  void step_open_tool(char ch) {
    if (mistral_dialect) {
      static constexpr std::array<std::string_view, 1> kMistralOpen = {"[TOOL_CALLS]"};
      if (match_tag_stream(ch, '[', kMistralOpen) == 0) {
        tool_kind = ToolBlockKind::MistralHeader;
        seen_think_or_tool = true;
      }
      return;
    }
    if (hy4_dialect) {
      static constexpr std::array<std::string_view, 1> kHy4Open = {"<tool_call:opensource>"};
      if (match_tag_stream(ch, '<', kHy4Open) == 0) {
        tool_kind = ToolBlockKind::Hy4Xml;
        seen_think_or_tool = true;
      }
      return;
    }
    static constexpr std::array<std::string_view, 5> kOpenTags = {
        "<tool_call>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>",
    };
    const int hit = match_tag_stream(ch, '<', kOpenTags);
    if (hit == 0) {
      tool_kind = ToolBlockKind::QwenXml;
      seen_think_or_tool = true;
    } else if (hit >= 1) {
      tool_kind = ToolBlockKind::Dsml;
      seen_think_or_tool = true;
    }
  }

  void step_in_tool(char ch) {
    switch (tool_kind) {
      case ToolBlockKind::QwenXml: {
        static constexpr std::array<std::string_view, 1> kQwenClose = {"</tool_call>"};
        if (match_tag_stream(ch, '<', kQwenClose) == 0) exit_tool_block();
        return;
      }
      case ToolBlockKind::Hy4Xml: {
        static constexpr std::array<std::string_view, 1> kHy4Close = {"</tool_call:opensource>"};
        if (match_tag_stream(ch, '<', kHy4Close) == 0) exit_tool_block();
        return;
      }
      case ToolBlockKind::Dsml: {
        static constexpr std::array<std::string_view, 4> kDsmlClose = {
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>",
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>",
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>",
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>",
        };
        if (match_tag_stream(ch, '<', kDsmlClose) >= 0) exit_tool_block();
        return;
      }
      case ToolBlockKind::MistralHeader: {
        static constexpr std::array<std::string_view, 2> kMistralHdr = {"[ARGS]", "[TOOL_CALLS]"};
        const int hit = match_tag_stream(ch, '[', kMistralHdr);
        if (hit == 0) {
          tool_kind = ToolBlockKind::MistralArgs;
          m_json_started = false;
          m_json_depth = 0;
          m_json_in_str = false;
          m_json_esc = false;
        }
        return;
      }
      case ToolBlockKind::MistralArgs: {
        if (!m_json_started) {
          if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') return;
          if (ch == '{') {
            m_json_started = true;
            m_json_depth = 1;
            m_json_in_str = false;
            m_json_esc = false;
            tag_tail.clear();
            return;
          }
          static constexpr std::array<std::string_view, 1> kMistralNext = {"[TOOL_CALLS]"};
          if (match_tag_stream(ch, '[', kMistralNext) == 0) {
            tool_kind = ToolBlockKind::MistralHeader;
          }
          return;
        }
        if (m_json_esc) {
          m_json_esc = false;
          return;
        }
        if (m_json_in_str) {
          if (ch == '\\') m_json_esc = true;
          else if (ch == '"') m_json_in_str = false;
          return;
        }
        if (ch == '"') {
          m_json_in_str = true;
        } else if (ch == '{') {
          ++m_json_depth;
        } else if (ch == '}') {
          --m_json_depth;
          if (m_json_depth == 0) exit_tool_block();
        }
        return;
      }
      case ToolBlockKind::None:
        return;
    }
  }
};

// Compact flat-CSR per-vocabulary byte lookup so Scheduler::deliver() updates ThinkFenceTracker
// with O(1) fast paths when tools are disabled and exact byte-level tag/JSON parity (including
// byte-split and multi-token tags) whenever tools or backticks/newlines are present.
struct ThinkVocabInfo {
  static constexpr uint8_t kNormal = 0;      // non-empty, no backtick/newline/CR, not all horiz ws
  static constexpr uint8_t kHorizWs = 1;     // non-empty, only ' ' / '\t'
  static constexpr uint8_t kExactBytes = 2;  // normal token containing '`', '\n', or '\r'
  static constexpr uint8_t kSpecial = 3;     // special/control/empty token (matched when track_tools)

  std::vector<uint8_t> kind;
  std::string blob;
  std::vector<uint32_t> off;  // size == kind.size() + 1

  std::string_view bytes_of(int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid) + 1 >= off.size()) return {};
    const uint32_t b = off[static_cast<size_t>(tid)];
    const uint32_t e = off[static_cast<size_t>(tid) + 1];
    return std::string_view(blob.data() + b, static_cast<size_t>(e - b));
  }

  void feed_token(ThinkFenceTracker& tr, int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid) >= kind.size()) return;
    if (tr.track_tools) {
      const std::string_view sv = bytes_of(tid);
      if (!sv.empty()) tr.feed_content(sv);
      return;
    }
    const uint8_t k = kind[static_cast<size_t>(tid)];
    if (k == kNormal) {
      tr.flush_backtick_run();
      tr.prev_was_nl = false;
      tr.at_line_start = false;
    } else if (k == kHorizWs) {
      tr.flush_backtick_run();
    } else if (k == kExactBytes) {
      const std::string_view sv = bytes_of(tid);
      if (!sv.empty()) tr.feed_content(sv);
    }
  }
};

}  // namespace vx::serve
