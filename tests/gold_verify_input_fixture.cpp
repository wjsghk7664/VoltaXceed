#include "spec/gold_verify_input.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>

int main() {
  int checks = 0;
  const auto check = [&](bool ok) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "gold input mapping check %d failed\n", checks); std::exit(1); }
  };
  for (size_t len : std::array<size_t, 11>{1, 2, 3, 4, 5, 8, 9, 180, 200, 400, 640}) {
    std::vector<int32_t> tokens(len);
    std::iota(tokens.begin(), tokens.end(), 0);
    std::vector<unsigned> visits(len, 0);
    size_t raw = 0, scored = 0;
    for (size_t first = 0; first < len; first += 4) {
      const size_t count = std::min<size_t>(4, len - first);
      const auto t = vx::spec::gold_tf::make_chain(tokens, first, count);
      check(t.root_pos == static_cast<int32_t>(first) && t.nodes.size() == count);
      for (size_t j = 0; j < count; ++j) {
        const auto& n = t.nodes[j];
        check(n.id == static_cast<int32_t>(j) && n.depth == static_cast<int32_t>(j));
        check(n.parent == (j ? static_cast<int32_t>(j - 1) : -1));
        check(n.token == tokens[first + j] && !n.pruned);
        check(n.children.size() == (j + 1 < count ? 1u : 0u));
        ++visits[first + j]; ++raw;
        if (first + j + 1 < len) ++scored;
      }
      if (first + count < len) check(tokens[first + count] == static_cast<int32_t>(first + count));
      else check(first + count == len);  // final window closes without fabricating a bonus token
    }
    check(raw == len && scored + 1 == len);
    check(std::all_of(visits.begin(), visits.end(), [](unsigned n) { return n == 1; }));
    for (const auto& bad : std::array<std::pair<size_t, size_t>, 3>{{{0, 0}, {len, 1}, {0, len + 1}}}) {
      bool threw = false;
      try { (void)vx::spec::gold_tf::make_chain(tokens, bad.first, bad.second); }
      catch (const std::invalid_argument&) { threw = true; }
      check(threw);
    }
  }
  std::printf("checks=%d failures=0 CUDA=false model=false\n", checks);
}
