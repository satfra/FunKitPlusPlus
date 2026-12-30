#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "funkit.hpp"
#include "parse.hpp"
#include "route/routing.hpp"
#include "rules/equation.hpp"
#include "rules/insert.hpp"
#include "simplify.hpp"
#include "theory/theory.hpp"
#include "truncation.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::EquationResult;
using FunKit::LegBinding;
using FunKit::Momentum;
using FunKit::Rational;

namespace
{
  // One input file per process: ctest runs the test cases in parallel
  FunKit::Input load(const std::string &toml)
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_derive_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << toml;
    return FunKit::read_input(path.string());
  }

  // `text` with `from`, which occurs in it, replaced by `to`
  std::string replaced(std::string text, const std::string &from, const std::string &to)
  {
    const auto at = text.find(from);
    REQUIRE(at != std::string::npos);
    return text.replace(at, from.size(), to);
  }

  std::string read_file(const std::string &path)
  {
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
  }

  // Gluons and quarks with small bases and a rule for every truncated object, with an output
  const std::string qcd = read_file(BOILERPLATE_DIR + "qcd.toml") + "\n[output]\ndir = \"out\"\nformats = [\"wl\"]\n";

  // The Wetterich equation, derived once per field: FDOps with superindices 101, 102, ...
  std::string wetterich(const std::vector<std::string> &fields)
  {
    std::string term = R"([ { prefactor = "1/2" }, )";
    for (std::size_t i = 0; i < fields.size(); ++i)
      term += "{ type = \"FDOp\", legs = [[\"" + fields[i] + "\", " + std::to_string(101 + i) + "]] }, ";
    term += R"({ type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] }, )";
    term += R"({ type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] } ])";
    return "[ " + term + " ]";
  }

  const std::string gluon_equation = "\n[[equation]]\nname = \"ZA\"\nterms = " + wetterich({"A", "A"}) + R"c(
legs = [ { superindex = 101, momentum = "p", Lorentz = "mu", "adj(colour)" = "a" },
         { superindex = 102, momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" } ]
[[equation.contract]]
name = "proj"
projector = "AA"
fields = ["A", "A"]
on = [102, 101]
elements = [1]
[[equation.contract]]
name = "colourFirst"
vertex = "AAcolourFirst"
fields = ["A", "A"]
on = [102, 101]
elements = [1]
[[equation.contract]]
name = "trace"
expr = "delta[mu, nu] delta[a, b]"
[[equation.contract]]
name = "full"
)c";

  const std::string quark_equation = "\n[[equation]]\nname = \"Zq\"\nterms = " + wetterich({"qb", "q"}) + R"c(
legs = [ { superindex = 101, momentum = "k", Dirac = "i", "fund(colour)" = "x" },
         { superindex = 102, momentum = "-k", Dirac = "j", "fund(colour)" = "y" } ]
[[equation.contract]]
name = "Zq"
projector = "Qbq"
fields = ["qb", "q"]
on = [102, 101]
elements = [2]
prefactor = "1/sp[k, k]"
)c";

  Momentum momentum(std::initializer_list<std::int64_t> coefficients)
  {
    Momentum result;
    for (const std::int64_t c : coefficients)
      result.coefficients.push_back(Rational(c));
    return result;
  }

  std::vector<std::string> names(const std::vector<FunKit::Label> &labels)
  {
    std::vector<std::string> result;
    for (const FunKit::Label &label : labels)
      result.push_back(label.name);
    return result;
  }

  // The equation derived step by step, up to simplify
  FunKit::FEq simplified_terms(const FunKit::Setup &setup, const FunKit::EquationSpec &spec)
  {
    FunKit::FEq equation = spec.terms;
    FunKit::resolve_derivatives(setup, equation);
    FunKit::truncate(setup, equation);
    FunKit::simplify(setup, spec.symmetries, equation);
    return equation;
  }

  bool same_term(const FunKit::FTerm &a, const FunKit::FTerm &b)
  {
    return a.value == b.value &&
           static_cast<const std::vector<FunKit::Object> &>(a) == static_cast<const std::vector<FunKit::Object> &>(b);
  }
} // namespace

TEST_CASE("The options select the stages of a derivation", "[derive]")
{
  // The flow of the two-point function: the three-point vertices in either order, and the four-point vertex
  std::string toml = read_file(BOILERPLATE_DIR + "scalar-flow.toml");
  const auto terms = [&](const std::string &options) {
    const FunKit::Input input = load(replaced(toml, "[run]\n", "[run]\n" + options));
    return FunKit::derive(input.setup, input.equations.at(0), input.options).terms.size();
  };
  CHECK(terms("truncate = false\nsimplify = false\n") == 3);
  CHECK(terms("simplify = false\n") == 3);
  CHECK(terms("") == 2);

  // Without the four-point vertex, truncating drops its term
  toml = replaced(toml, "  [ \"phi\", \"phi\", \"phi\", \"phi\" ],\n", "");
  CHECK(terms("truncate = false\nsimplify = false\n") == 3);
  CHECK(terms("simplify = false\n") == 2);
  CHECK(terms("") == 1);
}

TEST_CASE("Deriving gives the same terms as the stages one after another", "[derive]")
{
  // derive() works on chunks of terms if there are many; the terms must agree in every leg and in their order
  struct Case {
    std::string file;
    std::vector<std::string> fields; // of the legs 101, 102, ...
    std::string symmetries;          // "", "exchange" for all legs, or "rotation" of the legs
  };
  const std::vector<Case> cases = {
      {"yang-mills.toml", {"A", "A"}, ""},
      {"yang-mills.toml", {"A", "A", "A", "A", "A"}, ""},
      {"yang-mills.toml", {"A", "A", "A", "A", "A"}, "exchange"},
      {"yang-mills.toml", {"A", "A", "A", "A", "A"}, "rotation"},
      {"yang-mills.toml", {"cb", "c", "A", "A", "A"}, ""},
      {"yukawa.toml", {"psibar", "psi", "psibar", "psi", "phi"}, ""},
      // Enough derivatives that chunks are split again
      {"scalar.toml", {"phi", "phi", "phi", "phi", "phi", "phi", "phi"}, ""},
      {"scalar.toml", {"phi", "phi", "phi", "phi", "phi", "phi", "phi"}, "exchange"},
  };
  for (const auto &[file, fields, symmetries] : cases) {
    CAPTURE(file, fields, symmetries);
    FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + file);
    input.options.verbosity = 0;
    FunKit::EquationSpec &equation = input.equations.at(0);
    std::vector<FunKit::Idx> sidxs;
    for (std::size_t i = 0; i < fields.size(); ++i)
      sidxs.push_back(FunKit::Idx(101 + i));
    for (FunKit::FTerm &term : equation.terms)
      for (std::size_t i = 0; i < fields.size(); ++i)
        term.insert(term.begin(), {FunKit::ObjectType::FDOp, {{input.setup.field_to_idx(fields[i]), sidxs[i]}}});
    equation.symmetries = {};
    if (symmetries == "exchange") equation.symmetries.add_exchange(sidxs);
    if (symmetries == "rotation") equation.symmetries.add({{sidxs}, 1});
    equation.symmetries.finalize();

    FunKit::FEq expected = equation.terms;
    resolve_derivatives(input.setup, expected, input.options);
    truncate(input.setup, expected, input.options);
    simplify(input.setup, equation.symmetries, expected, input.options);
    REQUIRE_FALSE(expected.empty());

    const EquationResult result = derive(input.setup, equation, input.options);
    REQUIRE(result.terms.size() == expected.size());
    for (std::size_t t = 0; t < expected.size(); ++t) {
      CAPTURE(t);
      REQUIRE(same_objects(result.terms[t], expected[t]));
      REQUIRE(result.terms[t].value == expected[t].value);
    }
  }
}

TEST_CASE("Deriving an equation", "[equations][run]")
{
  const FunKit::Input input = load(qcd + gluon_equation + quark_equation);
  const FunKit::EquationSpec &gluon = input.equations[0];
  const EquationResult result = FunKit::derive(input.setup, gluon);
  REQUIRE(result.spec == &gluon);

  SECTION("Its diagrams are the simplified terms, routed and inserted in the equation's names")
  {
    const FunKit::FEq expected = simplified_terms(input.setup, gluon);
    // The gluon loop, and the quark loop with the regulator on the line from 101 to 102 or on the other one: quark
    // lines have a direction, so the two are not related by relabelling
    REQUIRE(expected.size() == 3);
    REQUIRE(result.diagrams.size() == expected.size());
    for (std::size_t t = 0; t < expected.size(); ++t) {
      const FunKit::InsertedDiagram &diagram = result.diagrams[t];
      INFO(FunKit::to_text(input.setup, diagram.routed));
      REQUIRE(same_term(diagram.routed.term, expected[t]));
      REQUIRE(diagram.routed.space.externals == 1);
      REQUIRE(diagram.routed.space.names.front() == "p");
      REQUIRE(diagram.routed.externals.size() == 2);
      for (const auto &[sidx, p] : diagram.routed.externals) {
        const std::int64_t sign = sidx == 101 ? 1 : -1;
        REQUIRE(p.coefficients[0] == Rational(sign));
      }
      // Every superindex of the term has its index labels; an open one the equation's
      for (const FunKit::Object &object : diagram.routed.term)
        for (const auto &[field, sidx] : object.legs)
          REQUIRE(diagram.labels.contains(std::abs(sidx)));
      REQUIRE(names(diagram.labels.at(101)) == std::vector<std::string>{"mu", "a"});
      REQUIRE(diagram.externals.size() == 2);
      for (std::size_t k = 0; k < 2; ++k)
        REQUIRE(names(diagram.externals[k]) == (diagram.routed.externals[k].first == 101
                                                    ? std::vector<std::string>{"mu", "a"}
                                                    : std::vector<std::string>{"nu", "b"}));
    }
  }

  SECTION("A basis leg is bound to the momentum and index labels of the open leg it is placed on")
  {
    REQUIRE(result.placements.size() == 4);
    // AA on [102, 101]: basis leg 1 takes (-p; nu, b), leg 2 (p; mu, a)
    REQUIRE(result.placements[0].size() == 2);
    REQUIRE(result.placements[0][0].momentum == momentum({-1}));
    REQUIRE(names(result.placements[0][0].labels) == std::vector<std::string>{"nu", "b"});
    REQUIRE(result.placements[0][1].momentum == momentum({1}));
    REQUIRE(names(result.placements[0][1].labels) == std::vector<std::string>{"mu", "a"});
    // ... in the basis' index order
    REQUIRE(names(result.placements[1][0].labels) == std::vector<std::string>{"b", "nu"});
    REQUIRE(names(result.placements[1][1].labels) == std::vector<std::string>{"a", "mu"});
    // An expression is already written in the equation's names, and none has no tensor
    REQUIRE(result.placements[2].empty());
    REQUIRE(result.placements[3].empty());
  }

  SECTION("The quark equation")
  {
    const FunKit::EquationSpec &quark = input.equations[1];
    const EquationResult quarks = FunKit::derive(input.setup, quark);
    REQUIRE(quarks.diagrams.size() == simplified_terms(input.setup, quark).size());
    for (const FunKit::InsertedDiagram &diagram : quarks.diagrams)
      REQUIRE(diagram.routed.space.fermi.front()); // k is the quark's momentum
    REQUIRE(names(quarks.placements[0][0].labels) == std::vector<std::string>{"j", "y"});
    REQUIRE(quarks.placements[0][0].momentum == momentum({-1}));
    // The prefactor lives in the theory's pool, which the equation's pool starts as a copy of
    REQUIRE_THAT(quarks.pool.to_text(quark.contracts[0].prefactor), ContainsSubstring("sp[k, k]"));
  }
}

TEST_CASE("The rules of an equation", "[equations][rules][run]")
{
  // The four-gluon vertex by a rule for all equations, and by a named one for the momenta of the tadpole
  std::string theory = qcd;
  const auto insert_after = [&](const std::string &where, const std::string &text) {
    theory.insert(theory.find(where) + where.size(), text);
  };
  insert_after("functions = [", "\"ZA4[p]\", \"ZA4tadpole[p, q]\", ");
  insert_after("GammaN = [", "[\"A\", \"A\", \"A\", \"A\"], ");
  const auto four_gluons = [](const std::string &dressing) {
    std::string rule = "\n[[rule]]\nobject = \"GammaN\"\nfields = [\"A\", \"A\", \"A\", \"A\"]\nlegs = [";
    for (const std::string n : {"1", "2", "3", "4"})
      rule += "{ momentum = \"p" + n + "\", Lorentz = \"mu" + n + "\", \"adj(colour)\" = \"a" + n + "\" }, ";
    return rule + "]\nexpr = \"" + dressing + " delta[mu1, mu3] delta[mu2, mu4] delta[a1, a3] delta[a2, a4]\"\n";
  };
  const std::string tadpole =
      four_gluons("ZA4tadpole[pabs[p1], pabs[p2]]") +
      "set = \"tadpole\"\nwhen = { momentum = { p3 = \"-p1\", p4 = \"-p2\" }, loop = [\"p2\"] }\n";
  std::string with_tadpole = gluon_equation;
  with_tadpole.replace(with_tadpole.find("name = \"ZA\""), 11, "name = \"ZAtadpole\"\nrules = [\"tadpole\"]");

  // The dressings of the four-gluon vertices of an equation
  const auto four_gluon_vertices = [](const FunKit::Input &input, const FunKit::EquationSpec &spec) {
    const EquationResult result = FunKit::derive(input.setup, spec);
    std::vector<std::string> vertices;
    for (const FunKit::InsertedDiagram &diagram : result.diagrams)
      for (const FunKit::Factor &factor : diagram.factors)
        if (const auto *sum = std::get_if<FunKit::TensorSum>(&factor); sum && sum->free.size() == 8)
          vertices.push_back(result.pool.to_text(sum->terms.at(0).coefficient));
    return vertices;
  };
  const FunKit::Input input =
      load(theory + four_gluons("ZA4[pabs[p1 + p2]]") + tadpole + gluon_equation + with_tadpole);
  const auto general = four_gluon_vertices(input, input.equations.at(0));
  REQUIRE(general.size() == 1);
  REQUIRE_THAT(general[0], ContainsSubstring("ZA4["));
  REQUIRE(four_gluon_vertices(input, input.equations.at(1)) ==
          std::vector<std::string>{"ZA4tadpole[sp[p, p]^(1/2), sp[l1, l1]^(1/2)]"});

  // The same with a rule that names its equation
  const FunKit::Input named = load(theory + four_gluons("ZA4[pabs[p1 + p2]]") +
                                   replaced(tadpole, "set = \"tadpole\"", "equations = [\"ZAtadpole\"]") +
                                   gluon_equation + replaced(with_tadpole, "rules = [\"tadpole\"]", ""));
  for (const FunKit::PosIdx equation : {0, 1})
    REQUIRE(four_gluon_vertices(named, named.equations.at(equation)) ==
            four_gluon_vertices(input, input.equations.at(equation)));

  // Two legs of the equation with opposite momenta fulfil the condition as well: of the diagrams with two four-gluon
  // vertices, it holds in the one with these two on one vertex
  const FunKit::Input four_point =
      load(theory + four_gluons("ZA4[pabs[p1 + p2]]") + "set = \"tadpole\"\n" + tadpole + R"toml(
[[equation]]
name = "ZA4"
rules = ["tadpole"]
terms = "FDOp[A[x]] FDOp[A[y]] FDOp[A[z]] FDOp[A[w]] Wetterich"
contract = [{ name = "e", expr = "delta[mu, rho] delta[nu, sig] delta[a, e] delta[b, h]" }]
[equation.legs]
x = { momentum = "p", Lorentz = "mu", "adj(colour)" = "a" }
y = { momentum = "q", Lorentz = "nu", "adj(colour)" = "b" }
z = { momentum = "-p", Lorentz = "rho", "adj(colour)" = "e" }
w = { momentum = "-q", Lorentz = "sig", "adj(colour)" = "h" }
)toml");
  std::map<std::size_t, std::size_t> diagrams; // by their number of vertices with the rule for the tadpole
  const EquationResult result = FunKit::derive(four_point.setup, four_point.equations.at(0));
  for (const FunKit::InsertedDiagram &diagram : result.diagrams) {
    std::size_t vertices = 0, with_rule = 0;
    for (const FunKit::Factor &factor : diagram.factors)
      if (const auto *sum = std::get_if<FunKit::TensorSum>(&factor); sum && sum->free.size() == 8) {
        ++vertices;
        if (result.pool.to_text(sum->terms.at(0).coefficient).starts_with("ZA4tadpole[")) ++with_rule;
      }
    if (vertices == 2) ++diagrams[with_rule];
  }
  // One diagram per pair of legs on a vertex: x and y, x and w, or x and z
  CHECK(diagrams[0] == 2);
  CHECK(diagrams[1] == 0);
  CHECK(diagrams[2] == 1);

  // A dressing that is infinite where two legs have opposite momenta
  const FunKit::Input infinite =
      load(theory + four_gluons("1/(sp[p1 + p2, p1 + p2] sp[p1 + p3, p1 + p3] sp[p1 + p4, p1 + p4])") + gluon_equation);
  REQUIRE_THROWS_WITH(FunKit::derive(infinite.setup, infinite.equations.at(0)),
                      ContainsSubstring("The rule for GammaN of (A, A, A, A) at the momenta (") &&
                          ContainsSubstring("division by zero"));

  // Without a rule that applies the run stops
  const FunKit::Input unnamed_missing = load(theory + tadpole + gluon_equation);
  REQUIRE_THROWS_WITH(FunKit::derive(unnamed_missing.setup, unnamed_missing.equations.at(0)),
                      ContainsSubstring("No rule for GammaN of (A, A, A, A); add a [[rule]], or list one of the sets "
                                        "'tadpole' in 'rules' of the equation."));
  std::string other_momenta = tadpole;
  other_momenta.replace(other_momenta.find("p3 = \"-p1\""), 10, "p3 = \"0\"");
  const FunKit::Input none_fits = load(theory + other_momenta + with_tadpole);
  REQUIRE_THROWS_WITH(FunKit::derive(none_fits.setup, none_fits.equations.at(0)),
                      ContainsSubstring("No rule for GammaN of (A, A, A, A) applies to the momenta ("));
}

TEST_CASE("The summary of an equation", "[equations][run]")
{
  const FunKit::Input input = load(qcd + gluon_equation + quark_equation);

  // Each basis leg with the field of the open leg it is placed on, its superindex, momentum and index labels
  REQUIRE(FunKit::summary(input.setup, FunKit::derive(input.setup, input.equations[0])) ==
          "Equation ZA: 3 diagrams\n"
          "  proj: projector AA, elements 1 (dual basis of 1)\n"
          "    basis leg 1 (A) on superindex 102: -p; nu, b\n"
          "    basis leg 2 (A) on superindex 101: p; mu, a\n"
          "  colourFirst: vertex AAcolourFirst, elements 1\n"
          "    basis leg 1 (A) on superindex 102: -p; b, nu\n"
          "    basis leg 2 (A) on superindex 101: p; a, mu\n"
          "  trace: expr delta[mu, nu] delta[colour, a, b]\n"
          "  full: none\n");

  // A prefactor other than 1 is shown
  const std::string quarks = FunKit::summary(input.setup, FunKit::derive(input.setup, input.equations[1]));
  REQUIRE_THAT(quarks, ContainsSubstring(
                           "  Zq: projector Qbq, elements kinetic (dual basis of mass, kinetic), prefactor 1/sp[k, k]\n"
                           "    basis leg 1 (q) on superindex 102: -k; j, y\n"
                           "    basis leg 2 (qb) on superindex 101: k; i, x\n"));
}

TEST_CASE("An equation's symmetries reach the simplification", "[equations][run]")
{
  const std::string symmetric = "\n[[equation]]\nname = \"ZA\"\nterms = " + wetterich({"A", "A"}) + R"c(
legs = [ { superindex = 101, momentum = "p", Lorentz = "mu", "adj(colour)" = "a" },
         { superindex = 102, momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" } ]
[[equation.symmetries]]
cycles = [[101, 102]]
[[equation.contract]]
name = "proj"
projector = "AA"
fields = ["A", "A"]
on = [102, 101]
elements = [1]
)c";
  const FunKit::Input input = load(qcd + symmetric);
  const EquationResult result = FunKit::derive(input.setup, input.equations[0]);
  const FunKit::FEq expected = simplified_terms(input.setup, input.equations[0]);
  REQUIRE(result.diagrams.size() == expected.size());
  for (std::size_t t = 0; t < expected.size(); ++t)
    REQUIRE(same_term(result.diagrams[t].routed.term, expected[t]));
}

TEST_CASE("Exchanged Grassmann legs give the same equation in every form of the symmetry", "[equations][run]")
{
  const std::string theory = R"c(
[[fields.commuting]]
name = "phi"
[[fields.grassmann]]
pair = ["qb", "q"]
[truncation]
Propagator = [["phi", "phi"], ["q", "qb"]]
Rdot = [["phi", "phi"], ["q", "qb"]]
GammaN = [["phi", "qb", "q"], ["qb", "qb", "q", "q"]]
)c";
  const auto terms = [&](const std::string &symmetries) {
    const FunKit::Input input =
        load(theory + "[[equation]]\nname = \"four\"\nterms = " + wetterich({"qb", "qb", "q", "q"}) +
             "\nsymmetries = [" + symmetries + "]\n");
    return FunKit::derive(input.setup, input.equations.at(0)).terms;
  };
  const auto same = [](const FunKit::FEq &a, const FunKit::FEq &b) { return std::ranges::equal(a, b, same_term); };

  const FunKit::FEq exchange = terms("{ exchange = [101, 102] }");
  REQUIRE(exchange.size() < terms("").size());
  REQUIRE(same(terms("{ cycles = [[101, 102]], factor = -1 }"), exchange));
  REQUIRE(same(terms("{ cycles = [[101, 102]] }"), exchange));
}

TEST_CASE("Inserting with given external index labels", "[rules][insert]")
{
  const FunKit::Input input = load(qcd + gluon_equation);
  FunKit::Setup setup = input.setup;
  FunKit::FEq equation = input.equations[0].terms;
  FunKit::resolve_derivatives(setup, equation);
  FunKit::truncate(setup, equation);
  const FunKit::RoutedTerm routed = FunKit::route(setup, equation.at(0));
  FunKit::ScalarPool pool = setup.theory->pool;
  const auto label = [&](const std::string &name, std::size_t index) {
    return FunKit::Label{name, setup.theory->field_index_types(setup.field_to_idx("A"))[index]};
  };
  const FunKit::ExternalLabels given{{101, {label("mu", 0), label("a", 1)}}, {102, {label("nu", 0), label("b", 1)}}};
  const FunKit::InsertedDiagram diagram = FunKit::insert(setup, routed, pool, given);
  for (std::size_t k = 0; k < 2; ++k)
    REQUIRE(names(diagram.externals[k]) == (routed.externals[k].first == 101 ? std::vector<std::string>{"mu", "a"}
                                                                             : std::vector<std::string>{"nu", "b"}));

  REQUIRE_THROWS_WITH(FunKit::insert(setup, routed, pool, {given[0]}),
                      ContainsSubstring("The open superindex 102 has no given index labels."));
  REQUIRE_THROWS_WITH(FunKit::insert(setup, routed, pool, {given[0], {102, {label("nu", 0)}}}),
                      ContainsSubstring("Superindex 102 is given 1 index labels, but its field A has 2 indices."));
  REQUIRE_THROWS_WITH(FunKit::insert(setup, routed, pool, {given[0], {102, {label("b", 1), label("nu", 0)}}}),
                      ContainsSubstring("The given index label 'b' of superindex 102 has the wrong index type."));
}

TEST_CASE("An equation without contractions stays in superindices", "[equations][run]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "scalar-flow.toml");
  const EquationResult result = FunKit::derive(input.setup, input.equations.at(0));
  REQUIRE(result.diagrams.empty());
  REQUIRE(result.terms.size() == 2); // merged with the equation's symmetries
  REQUIRE(FunKit::summary(input.setup, result) == "Equation phi2: 2 terms\n");
}

TEST_CASE("Each equation has its own routing anchor", "[equations][run]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "qcd-flows.toml");
  const FunKit::Setup &setup = input.setup;
  const auto routed = [&](const FunKit::EquationSpec &spec) {
    std::string text;
    for (const auto &diagram : FunKit::derive(setup, spec).diagrams)
      text += FunKit::to_text(setup, diagram.routed) + "\n";
    return text;
  };
  FunKit::EquationSpec spec = input.equations.at(0);
  REQUIRE(spec.routing_anchor == "Rdot");
  const std::string at_regulator = routed(spec);
  spec.routing_anchor = "none";
  REQUIRE(routed(spec) != at_regulator);
}
