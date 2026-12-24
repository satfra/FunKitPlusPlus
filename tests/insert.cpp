#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <variant>
#include <vector>

#include "funkit.hpp"
#include "route/routing.hpp"
#include "rules/insert.hpp"
#include "theory/theory.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::InsertedDiagram;
using FunKit::PropagatorRef;
using FunKit::TensorSum;

namespace
{
  // One input file per process: ctest runs the test cases in parallel
  FunKit::Setup load(const std::string &toml)
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_insert_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << "equation = [ { name = \"E\", terms = [ ] } ]\n" << toml;
    return std::get<0>(FunKit::parse(path.string()));
  }

  // Gluons and quarks, small bases, and a rule for every object of the terms below
  const std::string qcd = R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"
[symbols]
parameters = ["g"]
functions = ["ZA[p]", "ZA3[p]", "RA[p2]", "Zq[p]", "Mq[p]", "Rq[p2]"]
[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[[fields.grassmann]]
pair = ["qb", "q"]
indices = ["Dirac", "fund(colour)"]
[basis.AA]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["nu", "a2"], types = ["Lorentz", "adj(color)"] }]
momentum_conservation = { p2 = "-p1" }
elements = ["transProj[p1, mu, nu] delta[a1, a2]"]

[basis.AAA]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["nu", "a2"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p3", indices = ["rho", "a3"], types = ["Lorentz", "adj(color)"] }]
elements = ["f[a1, a2, a3] delta[mu, nu] vec[p1, rho]"]

[basis.Qbq]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["d1", "A1"], types = ["Dirac", "fund(color)"] },
        { momentum = "p2", indices = ["d2", "A2"], types = ["Dirac", "fund(color)"] }]
momentum_conservation = { p2 = "-p1" }
elements = ["delta[d1, d2] delta[A1, A2]", "I slash[p1, d1, d2] delta[A1, A2]"]

[basis.AQbq]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["d2", "A2"], types = ["Dirac", "fund(color)"] },
        { momentum = "p3", indices = ["d3", "A3"], types = ["Dirac", "fund(color)"] }]
elements = ["T[a1, A2, A3] gamma[mu, d2, d3]"]

[[rule]]
object = "Propagator"
fields = ["A", "A"]
basis = "AA"
inverse_dressings = { 1 = "ZA[pabs[p1]] sp[p1, p1]" }
[[rule]]
object = "GammaN"
fields = ["A", "A", "A"]
basis = "AAA"
dressings = { 1 = "ZA3[pabs[p1]]" }
[[rule]]
object = "Rdot"
fields = ["A", "A"]
basis = "AA"
dressings = { 1 = "RA[sp[p1, p1]]" }
[[rule]]
object = "GammaN"
fields = ["A", "qb", "q"]
basis = "AQbq"
dressings = { 1 = "g" }
[[rule]]
object = "Propagator"
fields = ["qb", "q"]
basis = "Qbq"
inverse_dressings = { 1 = "Mq[pabs[p1]]", 2 = "Zq[pabs[p1]]" }
[[rule]]
object = "Rdot"
fields = ["qb", "q"]
basis = "Qbq"
dressings = { 2 = "Rq[sp[p1, p1]]" }
)toml";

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
        object.legs.push_back({setup.field_to_idx(field), sidx});
      result.push_back(object);
    }
    return result;
  }

  // The index label names of a factor
  std::vector<std::string> names(const FunKit::Factor &factor)
  {
    std::vector<std::string> result;
    const auto &labels = std::holds_alternative<TensorSum>(factor) ? std::get<TensorSum>(factor).free
                                                                   : std::get<PropagatorRef>(factor).labels;
    for (const FunKit::Label &label : labels)
      result.push_back(label.name);
    return result;
  }

  // The gluon loop of the two-point flow (see the routing tests): externals c = 3 (p1) and d = 4 (-p1)
  const std::vector<Spec> gluon_loop{
      {"Propagator", {{"A", 5}, {"A", 6}}},  {"GammaN", {{"A", -7}, {"A", -5}, {"A", -4}}},
      {"Propagator", {{"A", 7}, {"A", 8}}},  {"GammaN", {{"A", -9}, {"A", -8}, {"A", -3}}},
      {"Propagator", {{"A", 9}, {"A", 10}}}, {"Rdot", {{"A", -10}, {"A", -6}}}};
} // namespace

TEST_CASE("Inserting rules into a gluon loop", "[rules][insert]")
{
  const FunKit::Setup setup = load(qcd);
  const FunKit::Theory &theory = *setup.theory;
  FunKit::ScalarPool pool = theory.pool;
  const FunKit::RoutedTerm routed = FunKit::route(setup, term(setup, gluon_loop));
  const InsertedDiagram diagram = FunKit::insert(setup, routed, pool);

  REQUIRE(diagram.coefficient == FunKit::Rational(1));
  REQUIRE(diagram.factors.size() == 6);
  // The external legs are named by what their indices range over and number: superindex 3 carries p1, superindex 4 the
  // last momentum
  REQUIRE(diagram.externals.size() == 2);
  REQUIRE(diagram.externals[0][0].name == "mu1");
  REQUIRE(diagram.externals[0][1].name == "a1");
  REQUIRE(diagram.externals[1][0].name == "mu2");

  // Every line's index labels appear on exactly its two objects, the externals' on one
  std::map<std::string, int> count;
  for (const FunKit::Factor &factor : diagram.factors)
    for (const std::string &name : names(factor))
      ++count[name];
  REQUIRE(count.size() == 8 * 2); // six lines and two external legs, two indices each
  for (const auto &[name, n] : count) {
    INFO(name);
    REQUIRE(n == (name.find('$') == std::string::npos ? 1 : 2));
  }

  // The first vertex, GammaN{-7, -5, -4}, routed as {p1 + l1, -l1, -p1}: its legs in rule order
  const TensorSum &vertex = std::get<TensorSum>(diagram.factors[1]);
  REQUIRE(names(diagram.factors[1])[4] == "mu2");
  REQUIRE(names(diagram.factors[1])[5] == "a2");
  const std::string vertex_text = FunKit::to_text(vertex, pool, theory);
  CHECK_THAT(vertex_text, ContainsSubstring("vec[p1 + l1, "));
  // AAA is no vertex basis: the vertex is its element summed over the 3! orders of the legs, each term with the
  // dressing at the unpermuted legs, ZA3[pabs[p1]] of rule leg 1
  REQUIRE(vertex.terms.size() == 6);
  const std::string dressing = "ZA3[sp[p1 + l1, p1 + l1]^(1/2)]";
  std::size_t dressed = 0;
  for (std::size_t at = vertex_text.find("ZA3["); at != std::string::npos; at = vertex_text.find("ZA3[", at + 1)) {
    REQUIRE(vertex_text.compare(at, dressing.size(), dressing) == 0);
    ++dressed;
  }
  REQUIRE(dressed == 6);

  // The first propagator, Propagator{5, 6} routed as {l1, -l1}: equal fields keep their order, so basis leg 1 is
  // superindex 5, at momentum l1
  const PropagatorRef &propagator = std::get<PropagatorRef>(diagram.factors[0]);
  REQUIRE(propagator.rule == &theory.rules.rules()[0]);
  REQUIRE(propagator.momentum == FunKit::Momentum{{0, 1}});
  REQUIRE(names(diagram.factors[0])[0] == names(diagram.factors[1])[2]); // superindex 5, shared with the vertex's leg 2
  REQUIRE(names(diagram.factors[0])[2] == names(diagram.factors[5])[2]); // superindex 6, shared with Rdot's leg 2
  REQUIRE(propagator.dressings.size() == 1);
  CHECK_THAT(pool.to_text(propagator.dressings[0]), ContainsSubstring("ZA["));
}

TEST_CASE("Signs of inserted Grassmann objects", "[rules][insert]")
{
  const FunKit::Setup setup = load(qcd);
  FunKit::ScalarPool pool = setup.theory->pool;
  // A quark loop between two quark-gluon vertices, with external quarks 1 and 2; the first vertex is written
  // (A, qb, q) or (A, q, qb), the quark propagator (q, qb) or (qb, q)
  const auto inserted = [&](bool vertex_reordered, bool propagator_reordered) {
    const FunKit::FTerm quark_term = term(setup, {vertex_reordered ? Spec{"GammaN", {{"A", -5}, {"q", -6}, {"qb", -1}}}
                                                                   : Spec{"GammaN", {{"A", -5}, {"qb", -1}, {"q", -6}}},
                                                  propagator_reordered ? Spec{"Propagator", {{"qb", 7}, {"q", 6}}}
                                                                       : Spec{"Propagator", {{"q", 6}, {"qb", 7}}},
                                                  {"GammaN", {{"A", -10}, {"qb", -7}, {"q", -2}}},
                                                  {"Propagator", {{"A", 5}, {"A", 10}}}});
    return FunKit::insert(setup, FunKit::route(setup, quark_term), pool);
  };

  // The rules are (A, qb, q) and (qb, q). With P the inverse of the two-point function, P Γ = 1, the propagator is
  // fixed by G^{bc} Γ_{ca} = γ^b_a = (-1)^b δ^b_a: G^{q qb} = -P. Each reordering gives another -1.
  REQUIRE(inserted(false, false).coefficient == FunKit::Rational(-1));
  REQUIRE(inserted(true, false).coefficient == FunKit::Rational(1));
  REQUIRE(inserted(false, true).coefficient == FunKit::Rational(1));
  REQUIRE(inserted(true, true).coefficient == FunKit::Rational(-1));

  // Either way the propagator's basis leg 1 is its q leg (superindex 6), basis leg 2 its qb leg (superindex 7)
  for (const bool reordered : {false, true}) {
    const InsertedDiagram diagram = inserted(false, reordered);
    const std::vector<std::string> propagator = names(diagram.factors[1]);
    const std::vector<std::string> first = names(diagram.factors[0]);  // rule leg 3 (q) is superindex 6
    const std::vector<std::string> second = names(diagram.factors[2]); // rule leg 2 (qb) is superindex 7
    REQUIRE(propagator.size() == 4);
    REQUIRE(propagator[0] == first[4]);
    REQUIRE(propagator[2] == second[2]);
    const std::size_t at = reordered ? 1 : 0; // the q leg of the propagator as written
    REQUIRE(std::get<PropagatorRef>(diagram.factors[1]).momentum == diagram.routed.legs[1][at]);
    REQUIRE(std::get<PropagatorRef>(diagram.factors[1]).dressings.size() == 2);
  }
}

TEST_CASE("A basis rule's tensor is the vertex of its element", "[rules][insert]")
{
  // As derivatives make it: the element summed over the orders of legs with the same field, with the Grassmann
  // sign of the order. A vertex basis' elements are vertices already, and fields that all differ give one order.
  const FunKit::Setup setup = load(R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"
[symbols]
functions = ["ZA3[p]", "G4[p]"]
[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[[fields.grassmann]]
pair = ["qb", "q"]
indices = ["Dirac", "fund(colour)"]
[[fields.grassmann]]
pair = ["sb", "s"]
indices = ["Dirac", "fund(colour)"]
[basis.AAA]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["nu", "a2"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p3", indices = ["rho", "a3"], types = ["Lorentz", "adj(color)"] }]
elements = ["f[a1, a2, a3] delta[mu, nu] vec[p1, rho]"]

[basis.AAAVertex]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["nu", "a2"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p3", indices = ["rho", "a3"], types = ["Lorentz", "adj(color)"] }]
vertex_basis = true
elements = ["f[a1, a2, a3] delta[mu, nu] vec[p1, rho]"]

[basis.AAp]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["nu", "a2"], types = ["Lorentz", "adj(color)"] }]
momentum_conservation = { p2 = "-p1" }
elements = ["vec[p1, mu] vec[p1, nu] delta[a1, a2]"]

[basis.Four]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["d1", "A1"], types = ["Dirac", "fund(color)"] },
        { momentum = "p2", indices = ["d2", "A2"], types = ["Dirac", "fund(color)"] },
        { momentum = "p3", indices = ["d3", "A3"], types = ["Dirac", "fund(color)"] },
        { momentum = "p4", indices = ["d4", "A4"], types = ["Dirac", "fund(color)"] }]
elements = ["delta[d1, d2] delta[d3, d4] delta[A1, A2] delta[A3, A4]"]

[[rule]]
object = "GammaN"
fields = ["A", "A", "A"]
basis = "AAA"
dressings = { 1 = "ZA3[pabs[p1]]" }
[[rule]]
object = "R"
fields = ["A", "A", "A"]
basis = "AAAVertex"
dressings = { 1 = "ZA3[pabs[p1]]" }
[[rule]]
object = "GammaN"
fields = ["qb", "q", "qb", "q"]
basis = "Four"
dressings = { 1 = "G4[pabs[p1]]" }
[[rule]]
object = "GammaN"
fields = ["qb", "q", "sb", "s"]
basis = "Four"
dressings = { 1 = "G4[pabs[p1]]" }
[[rule]]
object = "GammaN"
fields = ["A", "A"]
basis = "AAp"
dressings = { 1 = "ZA3[pabs[p1]]" }
[[rule]]
object = "Phidot"
fields = ["A", "A", "A"]
basis = "AAA"
dressings = { 1 = "ZA3[pabs[p1]]" }
[[rule]]
object = "Phidot"
fields = ["A", "A"]
basis = "AAp"
dressings = { 1 = "ZA3[pabs[p1]]" }
)toml");
  const FunKit::Theory &theory = *setup.theory;
  const auto tensor = [&](std::size_t rule) {
    REQUIRE(theory.rules.rules()[rule].terms.size() == 1);
    return FunKit::to_text(theory.rules.rules()[rule].terms[0].tensor, theory.pool, theory);
  };

  // Element leg r on leg s(r), for the orders s in lexicographic order
  REQUIRE(tensor(0) == "f[colour, a1, a2, a3] delta[mu, nu] vec[p1, rho] + f[colour, a1, a3, a2] delta[mu, rho] "
                       "vec[p1, nu] + f[colour, a2, a1, a3] delta[nu, mu] vec[p2, rho] + f[colour, a2, a3, a1] "
                       "delta[nu, rho] vec[p2, mu] + f[colour, a3, a1, a2] delta[rho, mu] vec[p3, nu] + f[colour, a3, "
                       "a2, a1] delta[rho, nu] vec[p3, mu]");
  REQUIRE(tensor(1) == "f[colour, a1, a2, a3] delta[mu, nu] vec[p1, rho]");
  // Swapping the qb legs or the q legs is odd, swapping both even
  REQUIRE(tensor(2) == "delta[d1, d2] delta[d3, d4] delta[colour, A1, A2] delta[colour, A3, A4] - delta[d1, d4] "
                       "delta[d3, d2] delta[colour, A1, A4] delta[colour, A3, A2] - delta[d3, d2] delta[d1, d4] "
                       "delta[colour, A3, A2] delta[colour, A1, A4] + delta[d3, d4] delta[d1, d2] delta[colour, A3, "
                       "A4] delta[colour, A1, A2]");
  REQUIRE(tensor(3) == "delta[d1, d2] delta[d3, d4] delta[colour, A1, A2] delta[colour, A3, A4]");
  // The dependent momentum goes with its leg as minus the others: leg 1 takes p2 = -p1
  REQUIRE(tensor(4) ==
          "vec[p1, mu] vec[p1, nu] delta[colour, a1, a2] + vec[-p1, nu] vec[-p1, mu] delta[colour, a2, a1]");
  // The last leg of Phidot is no derivative
  REQUIRE(tensor(5) == "f[colour, a1, a2, a3] delta[mu, nu] vec[p1, rho] + f[colour, a2, a1, a3] delta[nu, mu] "
                       "vec[p2, rho]");
  REQUIRE(tensor(6) == "vec[p1, mu] vec[p1, nu] delta[colour, a1, a2]");
}

TEST_CASE("Insertion errors", "[rules][insert]")
{
  // The two-point function of fields with different indices has no inverse
  const FunKit::Setup mixed = load(qcd + R"toml(
[[fields.commuting]]
name = "B"
indices = ["adj(colour)"]
[basis.AB]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["a2"], types = ["adj(color)"] }]
elements = ["vec[p1, mu] delta[a1, a2]"]
[[rule]]
object = "Propagator"
fields = ["A", "B"]
basis = "AB"
inverse_dressings = { 1 = "1" }
)toml");
  FunKit::ScalarPool mixed_pool = mixed.theory->pool;
  REQUIRE_THROWS_WITH(
      FunKit::insert(mixed, FunKit::route(mixed, term(mixed, {{"Propagator", {{"A", 1}, {"B", 2}}}})), mixed_pool),
      ContainsSubstring(
          "The rule for Propagator of (A, B) has legs with different indices and cannot be inverted; give "
          "the propagator itself with 'expr'."));

  const FunKit::Setup setup = load(qcd);
  FunKit::ScalarPool pool = setup.theory->pool;
  REQUIRE_THROWS_WITH(
      FunKit::insert(setup, FunKit::route(setup, term(setup, {{"GammaN", {{"A", -1}, {"A", -2}}}})), pool),
      ContainsSubstring("No rule for GammaN of (A, A); add a [[rule]]."));
  // The bare field of a Dyson-Schwinger equation
  REQUIRE_THROWS_WITH(
      FunKit::insert(setup,
                     FunKit::route(setup, term(setup, {{"Field", {{"A", -1}}}, {"Propagator", {{"A", 1}, {"A", 2}}}})),
                     pool),
      ContainsSubstring("No rule for Field of (A); for vanishing fields, add Field = \"none\" to [truncation]."));
}
