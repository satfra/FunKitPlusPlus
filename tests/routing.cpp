#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "funkit.hpp"
#include "route/routing.hpp"
#include "simplify.hpp"
#include "truncation.hpp"

using Catch::Matchers::ContainsSubstring;

namespace
{
  // Parse an input that consists of an empty equation plus the given TOML; one file per process
  FunKit::Setup load(const std::string &toml)
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_routing_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << "equation = [ { name = \"E\", terms = [ ] } ]\n" << toml;
    return std::get<0>(FunKit::parse(path.string()));
  }

  // Gluons and ghosts, with Rdot as the regulator insertion
  const std::string yang_mills = R"(
[[fields.commuting]]
name = "A"
indices = [ "v", "col" ]
[[fields.grassmann]]
pair = [ "cb", "c" ]
indices = [ "col" ]
)";

  // Gluons, ghosts with the given statistics, and quarks
  std::string qcd(const std::string &ghost_statistics)
  {
    return R"(
[[fields.commuting]]
name = "A"
indices = [ "v", "col" ]
[[fields.grassmann]]
pair = [ "cb", "c" ]
indices = [ "col" ]
statistics = ")" +
           ghost_statistics + R"("
[[fields.grassmann]]
pair = [ "qb", "q" ]
indices = [ "d", "col" ]
)";
  }

  struct Spec {
    std::string type;
    std::vector<std::pair<std::string, FunKit::Idx>> legs;
  };

  FunKit::FTerm term(const FunKit::Setup &setup, const std::vector<Spec> &objects)
  {
    FunKit::FTerm result;
    for (const Spec &spec : objects) {
      FunKit::Object object{setup.type_to_idx(spec.type), {}};
      for (const auto &[field, sidx] : spec.legs)
        object.legs.push_back({field == "AnyField" ? FunKit::AnyField : setup.field_to_idx(field), sidx});
      result.push_back(object);
    }
    return result;
  }

  std::string routed(const FunKit::Setup &setup, const std::vector<Spec> &objects)
  {
    return FunKit::to_text(setup, FunKit::route(setup, term(setup, objects)));
  }

  // The equation of a boilerplate input after derivatives, truncation and simplification
  std::pair<FunKit::Setup, FunKit::FEq> derived(const std::string &file)
  {
    FunKit::Input input = FunKit::read_input(std::string(BOILERPLATE_DIR) + file);
    const FunKit::Setup &setup = input.setup;
    FunKit::FEq &equation = input.equations.at(0).terms;
    FunKit::resolve_derivatives(setup, equation);
    FunKit::truncate(setup, equation);
    FunKit::simplify(setup, input.equations[0].symmetries, equation);
    return {std::move(input.setup), std::move(equation)};
  }

  FunKit::Momentum momentum(std::initializer_list<std::int64_t> coefficients)
  {
    FunKit::Momentum result;
    for (const std::int64_t c : coefficients)
      result.coefficients.push_back(FunKit::Rational(c));
    return result;
  }

  // Whether a momentum is plus or minus a single loop momentum
  bool bare_loop_momentum(const FunKit::Momentum &p, const FunKit::MomentumSpace &space)
  {
    std::size_t nonzero = 0;
    for (std::size_t i = 0; i < p.coefficients.size(); ++i) {
      if (p.coefficients[i].is_zero()) continue;
      if (i < space.externals || (p.coefficients[i] != 1 && p.coefficients[i] != -1)) return false;
      ++nonzero;
    }
    return nonzero == 1;
  }
} // namespace

TEST_CASE("Fermi parity of a momentum", "[routing]")
{
  const FunKit::MomentumSpace space{{"p1", "p2", "l1", "lf2"}, {true, false, false, true}, 2};
  const auto parity = [&](std::initializer_list<FunKit::Rational> coefficients) {
    return FunKit::fermi_parity(FunKit::Momentum{coefficients}, space);
  };
  REQUIRE_FALSE(parity({0, 0, 0, 0}));
  REQUIRE(parity({1, 0, 0, 0}));
  REQUIRE_FALSE(parity({0, 1, 1, 0}));
  REQUIRE_FALSE(parity({1, 0, 0, -1}));
  REQUIRE(parity({-1, 2, 0, 2}));
  // Half of two odd frequencies may be even or odd
  REQUIRE_THROWS_WITH(parity({FunKit::Rational(1, 2), 0, 0, FunKit::Rational(1, 2)}),
                      ContainsSubstring("not an integer combination"));
  REQUIRE_THROWS_WITH(parity({0, FunKit::Rational(1, 2), 0, 0}), ContainsSubstring("not an integer combination"));
  REQUIRE_THROWS_WITH(parity({1, 0, 0}), ContainsSubstring("3 coefficients for 4 momenta"));
}

TEST_CASE("Routing a one-loop term", "[routing]")
{
  const FunKit::Setup setup = load(yang_mills);
  // The gluon loop of the two-point flow, superindices a = 1, b = 2, ...:
  // Propagator{e,f} GammaN{-g,-e,-d} Propagator{g,h} GammaN{-i,-h,-c} Propagator{i,j} Rdot{-j,-f}
  const FunKit::FTerm loop = term(setup, {{"Propagator", {{"A", 5}, {"A", 6}}},
                                          {"GammaN", {{"A", -7}, {"A", -5}, {"A", -4}}},
                                          {"Propagator", {{"A", 7}, {"A", 8}}},
                                          {"GammaN", {{"A", -9}, {"A", -8}, {"A", -3}}},
                                          {"Propagator", {{"A", 9}, {"A", 10}}},
                                          {"Rdot", {{"A", -10}, {"A", -6}}}});
  const FunKit::RoutedTerm routed_loop = FunKit::route(setup, loop);
  // The open superindices c, d carry p1 and -p1; the loop closes on Rdot, which carries the bare l1
  REQUIRE(routed_loop.space.names == std::vector<std::string>{"p1", "l1"});
  REQUIRE(routed_loop.space.externals == 1);
  REQUIRE(routed_loop.externals ==
          std::vector<std::pair<FunKit::Idx, FunKit::Momentum>>{{3, {{1, 0}}}, {4, {{-1, 0}}}});
  REQUIRE(FunKit::to_text(setup, routed_loop) ==
          "FTerm[1, Propagator[{A,A},{l1,-l1}], GammaN[{A,A,A},{p1 + l1,-l1,-p1}], "
          "Propagator[{A,A},{-p1 - l1,p1 + l1}], GammaN[{A,A,A},{l1,-p1 - l1,p1}], Propagator[{A,A},{-l1,l1}], "
          "Rdot[{A,A},{-l1,l1}]]");

  // The same loop with Rdot in front: without an anchor the last factors carry the bare loop momentum
  const FunKit::FTerm rdot_first = term(setup, {{"Propagator", {{"A", 9}, {"A", 10}}},
                                                {"Rdot", {{"A", -10}, {"A", -6}}},
                                                {"Propagator", {{"A", 5}, {"A", 6}}},
                                                {"GammaN", {{"A", -7}, {"A", -5}, {"A", -4}}},
                                                {"Propagator", {{"A", 7}, {"A", 8}}},
                                                {"GammaN", {{"A", -9}, {"A", -8}, {"A", -3}}}});
  const auto bare_at_rdot = [&](const std::string &anchor) {
    const FunKit::RoutedTerm routed_term = FunKit::route(setup, rdot_first, anchor);
    return routed_term.legs[1][0] == momentum({0, 1}) || routed_term.legs[1][0] == momentum({0, -1});
  };
  REQUIRE(bare_at_rdot("Rdot"));
  REQUIRE_FALSE(bare_at_rdot("none"));
}

TEST_CASE("Routing two loops, a tadpole and disconnected terms", "[routing]")
{
  const FunKit::Setup setup = load(yang_mills);

  // Two loops through a four-point vertex; the loop through Rdot is l1
  REQUIRE(routed(setup, {{"Propagator", {{"A", 1}, {"A", 2}}},
                         {"Rdot", {{"A", -2}, {"A", -3}}},
                         {"Propagator", {{"A", 3}, {"A", 4}}},
                         {"GammaN", {{"A", -1}, {"A", -4}, {"A", -5}, {"A", -6}}},
                         {"Propagator", {{"A", 5}, {"A", 6}}}}) ==
          "FTerm[1, Propagator[{A,A},{l1,-l1}], Rdot[{A,A},{l1,-l1}], Propagator[{A,A},{l1,-l1}], "
          "GammaN[{A,A,A,A},{-l1,l1,l2,-l2}], Propagator[{A,A},{-l2,l2}]]");

  // A line to a one-point object carries nothing
  REQUIRE(routed(setup, {{"GammaN", {{"A", -3}, {"A", -4}, {"A", -5}}},
                         {"Propagator", {{"A", 5}, {"A", 6}}},
                         {"GammaN", {{"A", -6}}}}) ==
          "FTerm[1, GammaN[{A,A,A},{p1,-p1,0}], Propagator[{A,A},{0,0}], GammaN[{A},{0}]]");

  // Each component eliminates its own last external momentum; the momenta are numbered on
  const auto disconnected = FunKit::route(setup, term(setup, {{"GammaN", {{"A", -1}, {"A", -5}}},
                                                              {"Propagator", {{"A", 6}, {"A", 7}}},
                                                              {"Rdot", {{"A", -7}, {"A", -6}}},
                                                              {"Propagator", {{"A", 5}, {"A", 2}}},
                                                              {"GammaN", {{"A", -3}, {"A", -4}}}}));
  REQUIRE(disconnected.space.names == std::vector<std::string>{"p1", "p2", "l1"});
  REQUIRE(FunKit::to_text(setup, disconnected) ==
          "FTerm[1, GammaN[{A,A},{p1,-p1}], Propagator[{A,A},{-l1,l1}], Rdot[{A,A},{-l1,l1}], "
          "Propagator[{A,A},{p1,-p1}], GammaN[{A,A},{p2,-p2}]]");

  // A term without objects, and one without open superindices or loops
  REQUIRE(routed(setup, {}) == "FTerm[1]");
  REQUIRE(routed(setup, {{"GammaN", {}}}) == "FTerm[1, GammaN[{},{}]]");
}

TEST_CASE("Terms that cannot be routed", "[routing]")
{
  const FunKit::Setup setup = load(yang_mills);
  const auto rejects = [&](const std::vector<Spec> &objects, const std::string &message) {
    REQUIRE_THROWS_WITH(FunKit::route(setup, term(setup, objects)), ContainsSubstring(message));
  };
  rejects({{"Propagator", {{"AnyField", 1}, {"A", 2}}}},
          "Cannot route a term with an undetermined field (AnyField); truncate first");
  rejects({{"FDOp", {{"A", 1}}}, {"GammaN", {{"A", -1}, {"A", -2}}}},
          "Cannot route a term with an FDOp object; resolve the derivatives and truncate first");
  rejects({{"Propagator", {{"A", 1}, {"A", 2}}}, {"GammaN", {{"A", -1}, {"A", -2}, {"A", -1}}}},
          "The superindex 1 appears 3 times");
  rejects({{"Propagator", {{"A", 1}, {"A", 2}}}, {"GammaN", {{"A", 1}, {"A", -2}}}},
          "The closed superindex 1 is raised twice; a closed superindex must be raised once and lowered once");
}

TEST_CASE("Routing derived flows", "[routing]")
{
  // Every term routes, every object conserves momentum (route checks it), and d_t R carries a bare loop momentum
  for (const std::string file : {"yang-mills.toml", "scalar-flow.toml", "yukawa.toml"}) {
    INFO(file);
    const auto [setup, equation] = derived(file);
    REQUIRE_FALSE(equation.empty());
    const auto routed_terms = FunKit::route(setup, equation);
    REQUIRE(routed_terms.size() == equation.size());
    const FunKit::KeyT rdot = setup.type_to_idx("Rdot");
    for (const FunKit::RoutedTerm &routed_term : routed_terms) {
      INFO(FunKit::to_text(setup, routed_term));
      const FunKit::MomentumSpace &space = routed_term.space;
      REQUIRE(space.names.size() == space.externals + 1);
      for (std::size_t o = 0; o < routed_term.term.size(); ++o)
        if (routed_term.term[o].type == rdot)
          for (const FunKit::Momentum &p : routed_term.legs[o]) {
            REQUIRE(bare_loop_momentum(p, space));
            // ... with the statistics of the regulated field
            const bool fermi = setup.has_fermi_statistics(routed_term.term[o].legs[0].first);
            REQUIRE(space.fermi.back() == fermi);
            REQUIRE(space.names.back() == (fermi ? "lf1" : "l1"));
          }
    }
  }

  // Without an anchor, as in a DSE, terms route too
  const auto [setup, equation] = derived("yang-mills-dse.toml");
  REQUIRE(FunKit::route(setup, equation).size() == equation.size());
}

TEST_CASE("Statistics of the routed momenta", "[routing]")
{
  // The ghost loop of the gluon two-point flow: the loop momentum takes the ghost's statistics
  const std::vector<Spec> ghost_loop{
      {"Propagator", {{"c", 5}, {"cb", 6}}},  {"GammaN", {{"A", -4}, {"cb", -7}, {"c", -5}}},
      {"Propagator", {{"c", 8}, {"cb", 7}}},  {"GammaN", {{"A", -3}, {"cb", -9}, {"c", -8}}},
      {"Propagator", {{"c", 10}, {"cb", 9}}}, {"Rdot", {{"cb", -6}, {"c", -10}}}};
  const FunKit::Setup bose = load(qcd("Bose")), fermi = load(qcd("Fermi"));
  const auto bose_loop = FunKit::route(bose, term(bose, ghost_loop));
  REQUIRE(bose_loop.space == FunKit::MomentumSpace{{"p1", "l1"}, {false, false}, 1});
  const auto fermi_loop = FunKit::route(fermi, term(fermi, ghost_loop));
  REQUIRE(fermi_loop.space == FunKit::MomentumSpace{{"p1", "lf1"}, {false, true}, 1});

  // External quarks: the loop through the regulated quark line is fermionic, the gluon line carries an even
  // frequency
  const auto quark = FunKit::route(bose, term(bose, {{"GammaN", {{"A", -5}, {"qb", -1}, {"q", -6}}},
                                                     {"Propagator", {{"q", 6}, {"qb", 7}}},
                                                     {"Rdot", {{"qb", -7}, {"q", -8}}},
                                                     {"Propagator", {{"q", 8}, {"qb", 9}}},
                                                     {"GammaN", {{"A", -10}, {"qb", -9}, {"q", -2}}},
                                                     {"Propagator", {{"A", 5}, {"A", 10}}}}));
  REQUIRE(quark.space == FunKit::MomentumSpace{{"p1", "lf1"}, {true, true}, 1});
  REQUIRE(
      FunKit::to_text(bose, quark) ==
      "FTerm[1, GammaN[{A,qb,q},{-p1 + lf1,p1,-lf1}], Propagator[{q,qb},{lf1,-lf1}], Rdot[{qb,q},{lf1,-lf1}], "
      "Propagator[{q,qb},{lf1,-lf1}], GammaN[{A,qb,q},{p1 - lf1,lf1,-p1}], Propagator[{A,A},{p1 - lf1,-p1 + lf1}]]");

  // An object with an odd number of Fermi legs cannot conserve the Matsubara parity
  REQUIRE_THROWS_WITH(
      FunKit::route(bose, term(bose, {{"GammaN", {{"A", -1}, {"q", -2}}}})),
      ContainsSubstring("The routing violates Matsubara statistics: leg 2 of GammaN[{A,q},...] (object 1) has the "
                        "field q, which has Fermi statistics, but its momentum -p1 has an even frequency. Every object "
                        "needs an even number of legs with Fermi statistics"));
}

TEST_CASE("Routing with given external momenta", "[routing]")
{
  const FunKit::Setup setup = load(yang_mills);

  // A one-loop two-point term with open superindices 1 and 2
  const FunKit::FTerm loop = term(setup, {{"GammaN", {{"A", 1}, {"A", -3}, {"A", -6}}},
                                          {"Propagator", {{"A", 3}, {"A", 4}}},
                                          {"Rdot", {{"A", -4}, {"A", -5}}},
                                          {"Propagator", {{"A", 5}, {"A", 7}}},
                                          {"GammaN", {{"A", 2}, {"A", -7}, {"A", 6}}}});
  const FunKit::ExternalMomenta q{{"q"}, {false}, {{2, momentum({-1})}, {1, momentum({1})}}};
  const FunKit::RoutedTerm routed_loop = FunKit::route(setup, loop, q);
  REQUIRE(routed_loop.space.names == std::vector<std::string>{"q", "l1"});
  REQUIRE(routed_loop.space.externals == 1);
  REQUIRE(routed_loop.legs[0][0] == momentum({1, 0}));
  REQUIRE(routed_loop.legs[4][0] == momentum({-1, 0}));
  REQUIRE(routed_loop.externals ==
          std::vector<std::pair<FunKit::Idx, FunKit::Momentum>>{{1, momentum({1, 0})}, {2, momentum({-1, 0})}});

  // Each connected part conserves its own momentum
  const FunKit::FTerm parts = term(setup, {{"GammaN", {{"A", -1}, {"A", -5}}},
                                           {"Propagator", {{"A", 6}, {"A", 7}}},
                                           {"Rdot", {{"A", -7}, {"A", -6}}},
                                           {"Propagator", {{"A", 5}, {"A", 2}}},
                                           {"GammaN", {{"A", -3}, {"A", -4}}}});
  const FunKit::RoutedTerm routed_parts =
      FunKit::route(setup, parts,
                    {{"p", "k"},
                     {false, false},
                     {{1, momentum({1, 0})}, {2, momentum({-1, 0})}, {3, momentum({0, 1})}, {4, momentum({0, -1})}}});
  REQUIRE(FunKit::to_text(setup, routed_parts) ==
          "FTerm[1, GammaN[{A,A},{p,-p}], Propagator[{A,A},{-l1,l1}], Rdot[{A,A},{-l1,l1}], "
          "Propagator[{A,A},{p,-p}], GammaN[{A,A},{k,-k}]]");

  SECTION("Given the momenta route() would number, it routes the same")
  {
    for (const std::string file : {"yang-mills.toml", "scalar-flow.toml", "yukawa.toml", "yang-mills-dse.toml"}) {
      INFO(file);
      const auto [derived_setup, equation] = derived(file);
      for (const FunKit::FTerm &t : equation) {
        const FunKit::RoutedTerm numbered = FunKit::route(derived_setup, t);
        INFO(FunKit::to_text(derived_setup, numbered));
        FunKit::ExternalMomenta given;
        const std::size_t n = numbered.space.externals;
        given.names.assign(numbered.space.names.begin(), numbered.space.names.begin() + n);
        given.fermi.assign(numbered.space.fermi.begin(), numbered.space.fermi.begin() + n);
        for (auto [sidx, p] : numbered.externals) {
          p.coefficients.resize(n);
          given.legs.emplace_back(sidx, p);
        }
        const FunKit::RoutedTerm again = FunKit::route(derived_setup, t, given);
        REQUIRE(again.space == numbered.space);
        REQUIRE(again.externals == numbered.externals);
        REQUIRE(again.legs == numbered.legs);
      }
    }
  }

  SECTION("Given momenta that do not fit the term")
  {
    const auto rejects = [&](const FunKit::FTerm &t, const FunKit::ExternalMomenta &given, const std::string &message) {
      REQUIRE_THROWS_WITH(FunKit::route(setup, t, given), ContainsSubstring(message));
    };
    rejects(loop, {{"q"}, {false}, {{1, momentum({1})}}}, "The open superindex 2 has no given momentum.");
    rejects(loop, {{"q"}, {false}, {{1, momentum({1})}, {2, momentum({-1})}, {9, momentum({0})}}},
            "Superindex 9 has a given momentum, but is not open in the term.");
    rejects(loop, {{"q"}, {false}, {{1, momentum({1})}, {2, momentum({1})}}},
            "The momenta of the open superindices 1, 2 do not add up to zero.");
    rejects(parts,
            {{"p", "k"},
             {false, false},
             {{1, momentum({1, 0})}, {2, momentum({0, 1})}, {3, momentum({-1, 0})}, {4, momentum({0, -1})}}},
            "The momenta of the open superindices 1, 2 do not add up to zero.");
    rejects(loop, {{"l1"}, {false}, {{1, momentum({1})}, {2, momentum({-1})}}},
            "The external momentum 'l1' has the name of a loop momentum.");
    rejects(loop, {{"q"}, {false}, {{1, momentum({1, 0})}, {2, momentum({-1})}}},
            "The given momentum of superindex 1 has 2 coefficients, but there are 1 external momenta.");
    rejects(loop, {{"q"}, {}, {{1, momentum({1})}, {2, momentum({-1})}}},
            "There are 1 external momenta, but 0 statistics.");

    // The statistics are checked as for numbered momenta: a quark's momentum is fermionic
    const FunKit::Setup quarks = load(qcd("Bose"));
    REQUIRE_THROWS_WITH(FunKit::route(quarks, term(quarks, {{"GammaN", {{"qb", 1}, {"q", 2}}}}),
                                      {{"k"}, {false}, {{1, momentum({1})}, {2, momentum({-1})}}}),
                        ContainsSubstring("The routing violates Matsubara statistics"));
  }
}
