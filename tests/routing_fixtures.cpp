#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "funkit.hpp"
#include "nlohmann/json.hpp"
#include "route/routing.hpp"

// cpplib's routing against WL's FRoute on the same terms (scripts/make_routing_fixtures.m). The two choose loop
// momenta differently, so they agree up to a change of loop momenta: each loop momentum of cpplib is an integer
// combination of WL's loop momenta, invertibly so, plus external momenta. External momenta may be numbered
// differently, too.

using FunKit::Momentum;
using FunKit::MomentumSpace;
using FunKit::Rational;

namespace
{
  namespace fs = std::filesystem;
  using json = nlohmann::json;

  Momentum momentum_of(const json &coefficients)
  {
    Momentum p;
    for (const json &c : coefficients)
      p.coefficients.push_back(Rational(c.get<std::int64_t>()));
    return p;
  }

  Momentum combination(const Momentum &weights, const std::vector<Momentum> &images, std::size_t size)
  {
    Momentum p{gch::small_vector<Rational, 4>(size, Rational(0))};
    for (std::size_t n = 0; n < images.size(); ++n)
      for (std::size_t i = 0; i < size; ++i)
        p.coefficients[i] = p.coefficients[i] + weights.coefficients[n] * images[n].coefficients[i];
    return p;
  }

  Rational determinant(std::vector<std::vector<Rational>> m)
  {
    Rational result = 1;
    for (std::size_t c = 0; c < m.size(); ++c) {
      const auto pivot = std::ranges::find_if(m.begin() + static_cast<std::ptrdiff_t>(c), m.end(),
                                              [&](const auto &row) { return !row[c].is_zero(); });
      if (pivot == m.end()) return 0;
      if (pivot != m.begin() + static_cast<std::ptrdiff_t>(c)) {
        std::iter_swap(pivot, m.begin() + static_cast<std::ptrdiff_t>(c));
        result = -result;
      }
      result = result * m[c][c];
      for (std::size_t r = c + 1; r < m.size(); ++r) {
        const Rational factor = m[r][c] / m[c][c];
        for (std::size_t k = c; k < m.size(); ++k)
          m[r][k] = m[r][k] - factor * m[c][k];
      }
    }
    return result;
  }

  std::string describe(const Momentum &p, const std::vector<std::string> &names)
  {
    return FunKit::to_text(FunKit::momentum_ast(p, names));
  }
} // namespace

TEST_CASE("Routing agrees with WL up to a change of loop momenta", "[routing][fixtures]")
{
  std::vector<fs::path> files;
  for (const auto &entry : fs::directory_iterator(fs::path(FIXTURE_DIR) / "routing"))
    if (entry.path().extension() == ".json") files.push_back(entry.path());
  std::ranges::sort(files);
  REQUIRE(files.size() >= 11);

  for (const fs::path &file : files) {
    INFO(file.filename().string());
    const json fixture = json::parse(std::ifstream(file));
    const fs::path input = fs::temp_directory_path() / ("funkit_routing_fixture_" + std::to_string(getpid()) + ".json");
    std::ofstream(input) << fixture.at("input").dump();
    const auto [setup, equation] = FunKit::parse(input.string());
    const json &expected = fixture.at("routed");
    REQUIRE(equation.size() == expected.size());

    for (std::size_t t = 0; t < equation.size(); ++t) {
      const FunKit::RoutedTerm cpp = FunKit::route(setup, equation[t]);
      INFO("term " << t + 1 << ": " << FunKit::to_text(setup, cpp));
      const json &wl = expected[t];
      MomentumSpace wl_space{wl.at("names").get<std::vector<std::string>>(), wl.at("fermi").get<std::vector<bool>>(),
                             0};
      while (wl_space.externals < wl_space.names.size() && wl_space.names[wl_space.externals].starts_with("p"))
        ++wl_space.externals;
      const std::size_t size = wl_space.names.size();
      REQUIRE(cpp.space.names.size() == size);
      REQUIRE(cpp.space.externals == wl_space.externals);

      // WL's momenta, leg by leg
      std::vector<std::vector<Momentum>> wl_legs;
      for (const json &object : wl.at("legs")) {
        wl_legs.emplace_back();
        for (const json &leg : object)
          wl_legs.back().push_back(momentum_of(leg));
      }
      REQUIRE(wl_legs.size() == cpp.legs.size());

      // Each momentum of cpplib, read off a leg where it is bare, in WL's momenta
      std::vector<Momentum> images;
      for (std::size_t n = 0; n < size; ++n) {
        Momentum unit{gch::small_vector<Rational, 4>(size, Rational(0))};
        unit.coefficients[n] = 1;
        bool found = false;
        for (std::size_t o = 0; o < cpp.legs.size() && !found; ++o)
          for (std::size_t l = 0; l < cpp.legs[o].size() && !found; ++l)
            if (cpp.legs[o][l] == unit) {
              images.push_back(wl_legs[o][l]);
              found = true;
            }
        INFO(cpp.space.names[n]);
        REQUIRE(found);
        // Statistics agree, and external momenta are external in WL too
        REQUIRE(cpp.space.fermi[n] == FunKit::fermi_parity(images.back(), wl_space));
        if (n < cpp.space.externals)
          for (std::size_t i = wl_space.externals; i < size; ++i)
            REQUIRE(images.back().coefficients[i].is_zero());
      }

      // The change of loop momenta is invertible over the integers
      std::vector<std::vector<Rational>> loops;
      for (std::size_t n = cpp.space.externals; n < size; ++n)
        loops.emplace_back(images[n].coefficients.begin() + static_cast<std::ptrdiff_t>(wl_space.externals),
                           images[n].coefficients.end());
      const Rational det = determinant(loops);
      REQUIRE((det == 1 || det == -1));

      // Every leg agrees
      for (std::size_t o = 0; o < cpp.legs.size(); ++o) {
        REQUIRE(wl_legs[o].size() == cpp.legs[o].size());
        for (std::size_t l = 0; l < cpp.legs[o].size(); ++l) {
          INFO("object " << o + 1 << ", leg " << l + 1 << ": WL has " << describe(wl_legs[o][l], wl_space.names));
          REQUIRE(combination(cpp.legs[o][l], images, size) == wl_legs[o][l]);
        }
      }
    }
  }
}
