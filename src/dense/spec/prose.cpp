#include "spec/prose.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace axd::spec {
namespace {

bool prose_v2_on() {
  const char* s = std::getenv("VXD_PROSE_V2");
  if (!s || !*s) s = std::getenv("VX_PROSE_V2");
  return !s || !*s || std::atoi(s) != 0;
}

bool latin_letter(uint32_t cp) {
  return cp == 0xAAu || cp == 0xB5u || cp == 0xBAu ||
         (cp >= 0xC0u && cp <= 0x24Fu && cp != 0xD7u && cp != 0xF7u);
}

// Counts: 0 hangul/cjk-letter, 1 latin, 2 digit, 5 punct, 6 sym, 7 quote, 8 pipe, 9 md, 10 other; backticks & braces
void classify_bytes(const std::string& b, int (&c)[11], int& lead, int& trail, int& all, int& inner, int& br_delta) {
  std::fill(std::begin(c), std::end(c), 0);
  br_delta = 0;
  const std::string sym = "{}[]<>=_/\\|&^%$@~+`:", pun = ".,!?;'-()";
  const size_t n = b.size();
  for (size_t i = 0; i < n;) {
    const unsigned char x = static_cast<unsigned char>(b[i]);
    if (x < 0x80u) {
      const char ch = static_cast<char>(x);
      if (ch == '{' || ch == '[') ++br_delta;
      else if (ch == '}' || ch == ']') --br_delta;
      if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) ++c[1];
      else if (ch >= '0' && ch <= '9') ++c[2];
      else if (ch == '\n') ++c[6];
      else if (ch == ' ' || ch == '\t' || ch == '\r') {
      } else if (ch == '"') ++c[7];
      else if (ch == '|') ++c[8], ++c[6];
      else if (ch == '*' || ch == '#') ++c[9];
      else if (sym.find(ch) != std::string::npos) ++c[6];
      else if (pun.find(ch) != std::string::npos) ++c[5];
      else ++c[10];
      ++i;
      continue;
    }
    if (x < 0xC0u) {
      ++i;
      continue;
    }
    const size_t ln = (x < 0xE0u) ? 2 : ((x < 0xF0u) ? 3 : 4);
    bool whole = (i + ln <= n);
    uint32_t cp = x & (ln == 2 ? 0x1Fu : (ln == 3 ? 0x0Fu : 0x07u));
    for (size_t k = 1; whole && k < ln; ++k) {
      const unsigned char y = static_cast<unsigned char>(b[i + k]);
      if ((y & 0xC0u) != 0x80u) whole = false;
      else cp = (cp << 6) | (y & 0x3Fu);
    }
    if (!whole) {
      if (ln == 3 && x >= 0xEAu && x <= 0xEDu) ++c[0];
      else if (ln == 2) ++c[1];
      else ++c[10];
    } else if ((cp >= 0xAC00u && cp <= 0xD7A3u) || (cp >= 0x1100u && cp <= 0x11FFu) ||
               (cp >= 0x3130u && cp <= 0x318Fu) || (cp >= 0x4E00u && cp <= 0x9FFFu)) {
      ++c[0];
    } else if (latin_letter(cp)) {
      ++c[1];
    } else if ((cp >= 0x2000u && cp <= 0x206Fu) || (cp >= 0x3000u && cp <= 0x303Fu) ||
               (cp >= 0xFF01u && cp <= 0xFF65u)) {
      ++c[5];
    } else {
      ++c[10];
    }
    i += ln;
  }
  all = (n > 0 && std::all_of(b.begin(), b.end(), [](char ch) { return ch == '`'; })) ? 1 : 0;
  lead = 0;
  while (static_cast<size_t>(lead) < n && b[static_cast<size_t>(lead)] == '`') ++lead;
  trail = 0;
  inner = 0;
  if (all) return;
  while (static_cast<size_t>(trail) < n && b[n - 1 - static_cast<size_t>(trail)] == '`') ++trail;
  int k = 0;
  for (size_t i = static_cast<size_t>(lead); i < n - static_cast<size_t>(trail); ++i) {
    if (b[i] == '`') ++k;
    else {
      inner += (k >= 3) ? 1 : 0;
      k = 0;
    }
  }
  inner += (k >= 3) ? 1 : 0;
}

}  // namespace

struct ProseCacheEntry {
  int vocab_size = 0;
  uint64_t fingerprint = 0;
  std::shared_ptr<const ProseTable> table;
};

uint64_t vocab_fingerprint(const tok::Tokenizer& tok) {
  const auto& toks = tok.config().tokens;
  uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(toks.size());
  auto mix_str = [&](const std::string& s) {
    for (unsigned char c : s) {
      h ^= static_cast<uint64_t>(c);
      h *= 1099511628211ull;
    }
    h ^= 0xFFull;
    h *= 1099511628211ull;
  };
  const size_t n = toks.size();
  if (n > 0) {
    const size_t idxs[5] = {0, n / 4, n / 2, (3 * n) / 4, n - 1};
    for (size_t idx : idxs) mix_str(toks[idx]);
  }
  return h;
}

std::shared_ptr<const ProseTable> ProseTable::from_tokenizer(const tok::Tokenizer& tok) {
  static std::mutex cache_mu;
  static std::unordered_map<const void*, ProseCacheEntry> cache;
  const void* key = static_cast<const void*>(tok.config().tokens.data());
  const int V_in = std::max(0, tok.vocab_size());
  const uint64_t fp = vocab_fingerprint(tok);
  if (key != nullptr) {
    std::lock_guard<std::mutex> lk(cache_mu);
    auto it = cache.find(key);
    if (it != cache.end() && it->second.vocab_size == V_in && it->second.fingerprint == fp) {
      return it->second.table;
    }
  }

  auto t = std::make_shared<ProseTable>();
  const int V = V_in;
  t->v.assign(static_cast<size_t>(4 * V), 0);
  t->f.assign(static_cast<size_t>(4 * V), 0);
  t->br.assign(static_cast<size_t>(V), 0);

  for (int i = 0; i < V; ++i) {
    if (tok.is_special(i)) continue;
    const std::string b = tok.token_to_bytes(i);
    if (b.empty()) continue;
    int c[11], lead = 0, trail = 0, all = 0, inner = 0, br_delta = 0;
    classify_bytes(b, c, lead, trail, all, inner, br_delta);
    t->br[static_cast<size_t>(i)] = static_cast<int8_t>(std::clamp(br_delta, -64, 64));
    auto cap = [](int x) { return std::min(255, x); };
    for (int& x : c) x = cap(x);
    const size_t idx4 = static_cast<size_t>(4 * i);
    // Hangul/CJK syllables (`c[0]`, wcwidth=2, 3 UTF-8 bytes) carry ~2x Latin letter density per codepoint;
    // weighting `c[0]` by 2 keeps Korean/CJK markdown prose aligned with English `sym <= 8%` without weakening
    // code/JSON/table/fence guards (`in_fence`, `brace_depth > 0`, `pipe > 1`).
    const int w_let = 2 * c[0] + c[1];
    t->v[idx4 + 0] = static_cast<int16_t>(w_let);
    t->v[idx4 + 1] = static_cast<int16_t>(w_let + c[2] + c[5] + c[6] + c[7] + c[9] + c[10]);
    t->v[idx4 + 2] = static_cast<int16_t>(c[6] + c[7]);
    t->v[idx4 + 3] = static_cast<int16_t>(c[8]);
    t->f[idx4 + 0] = static_cast<uint8_t>(cap(lead));
    t->f[idx4 + 1] = static_cast<uint8_t>(cap(trail));
    t->f[idx4 + 2] = static_cast<uint8_t>(all);
    t->f[idx4 + 3] = static_cast<uint8_t>(cap(inner));
  }

  if (key != nullptr) {
    std::lock_guard<std::mutex> lk(cache_mu);
    if (cache.size() >= 8) cache.clear();
    cache[key] = ProseCacheEntry{V, fp, t};
  }
  return t;
}

ProseState::ProseState(std::shared_ptr<const ProseTable> t) : tab(std::move(t)) {
  if (tab) ring.assign(static_cast<size_t>(4 * tab->n), 0);
}

void ProseState::push(int32_t x) {
  if (!tab) return;
  if (x < 0 || static_cast<size_t>(x) * 4 >= tab->v.size()) x = -1;
  int16_t* r = &ring[static_cast<size_t>(4 * head)];
  for (int k = 0; k < 4; ++k) {
    sum[k] -= r[k];
    r[k] = (x >= 0 && !in_fence) ? tab->v[static_cast<size_t>(4 * x + k)] : int16_t{0};
    sum[k] += r[k];
  }
  if (prose_v2_on() && x >= 0 && !in_fence) {
    brace_depth = std::max(0, brace_depth + static_cast<int>(tab->br[static_cast<size_t>(x)]));
  }
  head = (head + 1) % tab->n;
  ++n_ans;
  const uint8_t* b = (x >= 0) ? &tab->f[static_cast<size_t>(4 * x)] : nullptr;
  const int lead = b ? b[0] : 0, trail = b ? b[1] : 0, all = b ? b[2] : 0, inner = b ? b[3] : 0;
  run += lead;
  if (!all) {
    if (run >= 3) in_fence ^= 1;
    if (inner & 1) in_fence ^= 1;
    run = trail;
  }
}

bool ProseState::prose() const {
  if (!tab) return false;
  const bool v2 = prose_v2_on();
  if (in_fence || (v2 && brace_depth > 0) || sum[3] > tab->pipe) return false;
  if (v2 && sum[1] >= 8 && 100 * sum[2] > tab->sym * sum[1]) return false;
  if (n_ans < tab->min_ans) return true;
  return 100 * sum[0] >= tab->let * sum[1] && 100 * sum[2] <= tab->sym * sum[1] &&
         sum[3] <= tab->pipe && sum[1] > 0;
}

}  // namespace axd::spec
