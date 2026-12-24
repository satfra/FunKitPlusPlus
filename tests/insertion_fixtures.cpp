#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "funkit.hpp"
#include "nlohmann/json.hpp"
#include "route/routing.hpp"
#include "rules/insert.hpp"
#include "theory/theory.hpp"

// cpplib's insertion against DiRK's FMakeDiagrammaticRules on the same WL-routed terms
// (scripts/make_insertion_fixtures.m): per object the sign, the kept elements, which object leg each basis leg takes,
// and for a propagator the momentum at basis leg 1. The tensors themselves are not compared.

using FunKit::Momentum;
using FunKit::PosIdx;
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

  // The term with WL's routing: the external legs numbered as WL's p1, p2, ..., the last one -(p1 + ...)
  FunKit::RoutedTerm routed_by_wl(const FunKit::FTerm &term, const json &wl)
  {
    FunKit::RoutedTerm result;
    result.term = term;
    result.space.names = wl.at("names").get<std::vector<std::string>>();
    result.space.fermi = wl.at("fermi").get<std::vector<bool>>();
    while (result.space.externals < result.space.names.size() &&
           result.space.names[result.space.externals].starts_with("p"))
      ++result.space.externals;
    for (const json &object : wl.at("legs")) {
      result.legs.emplace_back();
      for (const json &leg : object)
        result.legs.back().push_back(momentum_of(leg));
    }

    std::vector<std::pair<std::size_t, std::pair<FunKit::Idx, Momentum>>> externals;
    for (std::size_t o = 0; o < term.size(); ++o)
      for (std::size_t l = 0; l < term[o].legs.size(); ++l) {
        const FunKit::Idx sidx = term[o].legs[l].second;
        std::size_t uses = 0;
        for (const FunKit::Object &object : term)
          uses += static_cast<std::size_t>(std::ranges::count_if(
              object.legs, [&](const FunKit::LegT &leg) { return std::abs(leg.second) == std::abs(sidx); }));
        if (uses != 1) continue;
        const Momentum &p = result.legs[o][l];
        std::size_t position = result.space.externals; // the dependent one goes last
        for (std::size_t k = 0; k < result.space.externals; ++k) {
          Momentum unit{gch::small_vector<Rational, 4>(result.space.names.size(), Rational(0))};
          unit.coefficients[k] = 1;
          if (p == unit) position = k;
        }
        externals.push_back({position, {sidx, p}});
      }
    std::ranges::sort(externals, {}, [](const auto &entry) { return entry.first; });
    for (const auto &entry : externals)
      result.externals.push_back(entry.second);
    return result;
  }
} // namespace

TEST_CASE("Insertion agrees with DiRK", "[insert][fixtures]")
{
  std::vector<fs::path> files;
  for (const auto &entry : fs::directory_iterator(fs::path(FIXTURE_DIR) / "insertion"))
    if (entry.path().extension() == ".json") files.push_back(entry.path());
  std::ranges::sort(files);
  REQUIRE(files.size() >= 8);

  for (const fs::path &file : files) {
    INFO(file.filename().string());
    const json fixture = json::parse(std::ifstream(file));
    const fs::path input =
        fs::temp_directory_path() / ("funkit_insertion_fixture_" + std::to_string(getpid()) + ".json");
    std::ofstream(input) << fixture.at("input").dump();
    const auto [setup, equation] = FunKit::parse(input.string());
    REQUIRE(equation.size() == fixture.at("objects").size());

    for (std::size_t t = 0; t < equation.size(); ++t) {
      FunKit::ScalarPool pool = setup.theory->pool;
      const FunKit::RoutedTerm routed = routed_by_wl(equation[t], fixture.at("routed")[t]);
      INFO("term " << t + 1 << ": " << FunKit::to_text(setup, routed));
      const FunKit::InsertedDiagram diagram = FunKit::insert(setup, routed, pool);
      const json &wl = fixture.at("objects")[t];
      REQUIRE(diagram.matches.size() == wl.size());

      int sign = 1;
      for (std::size_t o = 0; o < wl.size(); ++o) {
        INFO("object " << o + 1);
        const FunKit::RuleMatch &match = diagram.matches[o];
        const json &expected = wl[o];
        sign *= match.sign;
        REQUIRE(match.sign == expected.at("sign").get<int>());

        std::vector<std::size_t> elements;
        for (const FunKit::RuleTerm &term : match.rule->terms)
          elements.push_back(term.element + 1);
        REQUIRE(elements == expected.at("elements").get<std::vector<std::size_t>>());

        // Per basis leg the object leg it takes
        std::vector<PosIdx> legs(match.legs.size());
        for (PosIdx l = 0; l < match.legs.size(); ++l)
          legs[match.legs[l]] = l;
        const auto wl_legs = expected.at("legs").get<std::vector<PosIdx>>();
        if (!expected.contains("momentum")) {
          REQUIRE(legs == wl_legs);
          continue;
        }

        // A propagator: the momentum at basis leg 1

        const auto &propagator = std::get<FunKit::PropagatorRef>(diagram.factors[o]);
        REQUIRE(legs == wl_legs);
        REQUIRE(propagator.momentum == momentum_of(expected.at("momentum")));
      }
      REQUIRE(diagram.coefficient == equation[t].value * Rational(sign));
    }
  }
}
