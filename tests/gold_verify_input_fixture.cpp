#include "spec/gold_verify_input.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
#include "prefill/pf_kl_ref.h"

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
  {
    namespace pfh = vx::gpu::pf_host;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("vx_gold_verify_kl_ref_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(std::filesystem::create_directory(dir));
    const auto write_f32 = [](const std::filesystem::path& p, const std::vector<float>& v) {
      std::ofstream f(p, std::ios::binary);
      f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    };
    const std::vector<std::vector<float>> lg = {{0.f, 1.f, 2.f, 3.f}, {3.f, 2.f, 1.f, 0.f}};
    size_t calls = 0;
    const auto noop = [&](size_t, const pfh::Kl&, const std::vector<float>&) { ++calls; };

    // full reference
    {
      const auto p = dir / "full.f32";
      write_f32(p, {0.f, 1.f, 2.f, 3.f, 3.f, 2.f, 1.f, 0.f});
      calls = 0;
      const auto s = pfh::kl_ref_compare(p.string(), lg, noop);
      check(s.ok());
      check(s.complete());
      check(s.n == 2);
      check(s.agree == 2);
      check(s.mx == 0.0);
      check(s.first_dis == SIZE_MAX);
      check(calls == 2);
      check(s.ref_bytes == 32 && s.want_bytes == 32);
    }

    // short reference (first row only)
    {
      const auto p = dir / "short.f32";
      write_f32(p, {0.f, 1.f, 2.f, 3.f});
      const auto s = pfh::kl_ref_compare(p.string(), lg, noop);
      check(!s.ok());
      check(!s.complete());
      check(s.n == 1);
      check(s.ref_bytes == 16);
      check(s.want_bytes == 32);
    }

    // long reference (3 rows)
    {
      const auto p = dir / "long.f32";
      write_f32(p, {0.f, 1.f, 2.f, 3.f, 3.f, 2.f, 1.f, 0.f, 0.f, 1.f, 2.f, 3.f});
      const auto s = pfh::kl_ref_compare(p.string(), lg, noop);
      check(!s.ok());
      check(!s.complete());
      check(s.n == 2);
    }

    // ragged reference (6 floats)
    {
      const auto p = dir / "ragged.f32";
      write_f32(p, {0.f, 1.f, 2.f, 3.f, 3.f, 2.f});
      const auto s = pfh::kl_ref_compare(p.string(), lg, noop);
      check(!s.ok());
      check(s.n == 1);
    }

    // empty reference file
    {
      const auto p = dir / "empty.f32";
      write_f32(p, {});
      const auto s = pfh::kl_ref_compare(p.string(), lg, noop);
      check(!s.ok());
      check(s.n == 0);
    }

    // different reference
    {
      const auto p = dir / "diff.f32";
      write_f32(p, {0.f, 1.f, 2.f, 3.f, 0.f, 1.f, 2.f, 3.f});
      const auto s = pfh::kl_ref_compare(p.string(), lg, noop);
      check(s.complete());
      check(!s.ok());
      check(s.agree == 1);
      check(s.first_dis == 1);
      check(s.mx > 1e-3);
    }

    // empty lg
    {
      const auto p = dir / "full.f32";
      const auto s = pfh::kl_ref_compare(p.string(), {}, noop);
      check(!s.ok());
      check(s.rows == 0);
    }

    // missing reference file
    {
      bool threw = false;
      try { (void)pfh::kl_ref_compare((dir / "missing.f32").string(), lg, noop); }
      catch (const vx::Error&) { threw = true; }
      check(threw);
    }

    // logits_out_path
    check(pfh::logits_out_path("p", 3) == "p.3.f32");

    // check_ref_not_logits_out
    {
      const auto prefix = (dir / "out").string();
      const auto ref = (dir / "full.f32").string();
      bool dump_conflict = false;
      try { pfh::check_ref_not_logits_out({ref}, "", 0, ref); }
      catch (const vx::Error&) { dump_conflict = true; }
      check(dump_conflict);
      bool threw = false;
      try { pfh::check_ref_not_logits_out({prefix + ".0.f32"}, prefix, 1); }
      catch (const vx::Error&) { threw = true; }
      check(threw);

      threw = false;
      try { pfh::check_ref_not_logits_out({(dir / "." / "out.0.f32").string()}, prefix, 1); }
      catch (const vx::Error&) { threw = true; }
      check(threw);

      threw = false;
      try { pfh::check_ref_not_logits_out({prefix + ".1.f32"}, prefix, 1); }
      catch (const vx::Error&) { threw = true; }
      check(!threw);

      threw = false;
      try { pfh::check_ref_not_logits_out({prefix + ".1.f32"}, prefix, 2); }
      catch (const vx::Error&) { threw = true; }
      check(threw);

      threw = false;
      try { pfh::check_ref_not_logits_out({(dir / "full.f32").string()}, prefix, 3); }
      catch (const vx::Error&) { threw = true; }
      check(!threw);
    }

    std::filesystem::remove_all(dir);
  }
  std::printf("checks=%d failures=0 CUDA=false model=false\n", checks);
}
