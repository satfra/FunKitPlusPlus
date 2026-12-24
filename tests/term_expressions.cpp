#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "export/json.hpp"
#include "export/wl.hpp"
#include "funkit.hpp"
#include "io.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;
using FunKit::Rational;

namespace
{
  // A theory with a scalar phi, a fermion (psib, psi) and an equation with these keys
  FunKit::Input input(const std::string &equation)
  {
    return FunKit::read_input(write_tmp("funkit_term_expressions.toml", R"toml(
[symbols]
parameters = ["g"]
functions = ["eta[]"]
[macros]
"half[x_]" = "x/2"
[[fields.commuting]]
name = "phi"
[[fields.grassmann]]
pair = ["psib", "psi"]
[truncation]
Field = "none"
S = [["phi", "phi"], ["phi", "phi", "phi", "phi"], ["psib", "psi"], ["psib", "psi", "phi"]]
Propagator = [["phi", "phi"], ["psib", "psi"]]
Rdot = [["phi", "phi"], ["psib", "psi"]]
GammaN = [["phi", "phi", "phi"], ["phi", "phi", "phi", "phi"], ["psib", "psi", "phi"]]
[[equation]]
name = "E"
)toml" + equation));
  }

  // The two ways to write the terms give the same
  void check_same(const std::string &expression, const std::string &tables)
  {
    INFO(expression);
    const FunKit::Input a = input("terms = " + expression), b = input("terms = " + tables);
    const FunKit::EquationSpec &ea = a.equations[0], &eb = b.equations[0];
    std::ostringstream text_a, text_b;
    print(a.setup, ea.terms, text_a);
    print(b.setup, eb.terms, text_b);
    CHECK(text_a.str() == text_b.str());
    REQUIRE(ea.factors.size() == eb.factors.size());
    for (std::size_t t = 0; t < ea.factors.size(); ++t)
      CHECK(a.setup.theory->pool.to_text(ea.factors[t]) == b.setup.theory->pool.to_text(eb.factors[t]));
  }

  void fails(const std::string &equation, const std::string &message)
  {
    INFO(equation);
    CHECK_THROWS_WITH(input(equation), ContainsSubstring(message));
  }

  // The gluon equation of the QCD flow, with `equation` instead of its terms, legs and contractions
  FunKit::Input gluon(const std::string &equation)
  {
    std::ifstream file(BOILERPLATE_DIR + "qcd-validation.toml");
    std::string text{std::istreambuf_iterator<char>(file), {}};
    text.resize(text.find("[[equation]]"));
    return FunKit::read_input(
        write_tmp("funkit_term_expressions_gluon.toml", text + "[[equation]]\nname = \"ZA\"\n" + equation));
  }
  const std::string gluon_terms = "terms = \"FDOp[A[x]] FDOp[A[y]] Wetterich\"\n";
  const std::string gluon_legs = R"toml([equation.legs]
y = { momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" }
x = { momentum = "p", Lorentz = "mu", "adj(colour)" = "a" }
)toml";
  const std::string gluon_projector =
      "[[equation.contract]]\nname = \"proj\"\nprojector = \"AA\"\nfields = [\"A\", \"A\"]\n"
      "elements = [1]\n";
} // namespace

TEST_CASE("Terms can be written as expressions", "[parse][terms]")
{
  // The indices are numbered in the order they appear, the open legs from 101, the summed ones from 1
  check_same(R"("FDOp[phi[x]] FDOp[phi[y]] Wetterich")", R"([[ { type = "FDOp", legs = [["phi", 101]] },
    { type = "FDOp", legs = [["phi", 102]] }, { type = "Wetterich" } ]])");
  check_same(R"("FDOp[phi[x]] 1/2 Propagator[AnyField[a], AnyField[b]] Rdot[AnyField[-a], AnyField[-b]]")",
             R"([[ { prefactor = "1/2" }, { type = "FDOp", legs = [["phi", 101]] },
    { type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
    { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] } ]])");
  check_same(R"("FDOp[psib[x]] DSE[psi[y]]")",
             R"([[ { type = "FDOp", legs = [["psib", 101]] }, { type = "DSE", legs = [["psi", 102]] } ]])");

  // Prefactors are ordinary factors, at any place; a sum gives several terms, and products are multiplied out
  check_same(R"("-g^2/2 GammaN[phi[-x], phi[-y]] half[eta[]] - GammaN[phi[-y], phi[-x]]")",
             R"([[ { prefactor = "-g^2 eta[]/4" }, { type = "GammaN", legs = [["phi", -101], ["phi", -102]] } ],
    [ { prefactor = -1 }, { type = "GammaN", legs = [["phi", -102], ["phi", -101]] } ]])");
  check_same(
      R"x("(g Field[psi[x]] - 0.1 (Field[psib[a]] Field[psi[-a]]) Field[psi[x]]) (Field[psib[y]] + R[psib[y]])")x",
      R"([
    [ { prefactor = "g" }, { type = "Field", legs = [["psi", 101]] }, { type = "Field", legs = [["psib", 102]] } ],
    [ { prefactor = "g" }, { type = "Field", legs = [["psi", 101]] }, { type = "R", legs = [["psib", 102]] } ],
    [ { prefactor = "-1/10" }, { type = "Field", legs = [["psib", 1]] }, { type = "Field", legs = [["psi", -1]] },
      { type = "Field", legs = [["psi", 101]] }, { type = "Field", legs = [["psib", 102]] } ],
    [ { prefactor = "-1/10" }, { type = "Field", legs = [["psib", 1]] }, { type = "Field", legs = [["psi", -1]] },
      { type = "Field", legs = [["psi", 101]] }, { type = "R", legs = [["psib", 102]] } ] ])");

  // The expressions of a list are added; each has its own summed indices
  check_same(R"(["FDOp[phi[x]] Wetterich", """
    g GammaN[phi[a], phi[b], phi[-x]]
      Propagator[phi[-a], phi[-b]]"""])",
             R"([ [ { type = "FDOp", legs = [["phi", 101]] }, { type = "Wetterich" } ],
    [ { prefactor = "g" }, { type = "GammaN", legs = [["phi", 1], ["phi", 2], ["phi", -101]] },
      { type = "Propagator", legs = [["phi", -1], ["phi", -2]] } ] ])");

  // A sign factor repeats indices without summing them
  check_same(R"("FMinus[psi[x], psi[y]] GammaN[psi[-x], psi[-y]]")",
             R"([[ { type = "FMinus", legs = [["psi", 101], ["psi", 102]] },
    { type = "GammaN", legs = [["psi", -101], ["psi", -102]] } ]])");
}

TEST_CASE("Results in superindices show the names of the legs", "[terms][io]")
{
  const auto derived = [](const std::string &equation) {
    const FunKit::Input read = input(equation);
    const FunKit::EquationResult result = FunKit::derive(read.setup, read.equations[0]);
    std::ostringstream text, json;
    print(read.setup, result, text);
    print_json(read, result, json);
    return std::pair{text.str(), nlohmann::json::parse(json.str())};
  };
  const auto [named, named_json] =
      derived("terms = \"FDOp[phi[x]] FDOp[phi[c]] Wetterich\"\nsymmetries = [{ exchange = [\"x\", \"c\"] }]\n");
  const auto [numbered, numbered_json] =
      derived("terms = [[ { type = \"FDOp\", legs = [[\"phi\", 101]] }, { type = \"FDOp\", legs = [[\"phi\", 102]] }, "
              "{ type = \"Wetterich\" } ]]\nsymmetries = [{ exchange = [101, 102] }]\n");
  INFO(named);
  // A summed index cannot be called c
  CHECK_THAT(named, StartsWith("FEq[\n  FTerm[1,Propagator[{phi,phi},{a,b}],GammaN[{phi,phi,phi},{-d,-a,-x}],"
                               "Propagator[{phi,phi},{d,e}],GammaN[{phi,phi,phi},{-f,-e,-c}],"));

  CHECK(named_json.at("legs") == nlohmann::json({{"x", 101}, {"c", 102}}));
  CHECK(named_json.at("equation") == numbered_json.at("equation"));
  CHECK(!numbered_json.contains("legs"));
}

TEST_CASE("The names of the legs place contractions and symmetries", "[equations][terms]")
{
  const std::string rest = "symmetries = [{ exchange = [\"y\", \"x\"] }]\n" + gluon_legs;
  const std::string tadpole = "[[equation.contract]]\nname = \"tadpole\"\nexpr = \"delta[mu, nu] delta[a, b]\"\n"
                              "diagrams = { without = { channel = [[\"x\"], [\"y\"]] } }\n";
  const FunKit::Input named = gluon(gluon_terms + rest + gluon_projector + "on = [\"y\", \"x\"]\n" + tadpole);

  std::string numbered_projector = gluon_projector + "on = [102, 101]\n", numbered_loops = tadpole;
  numbered_loops.replace(numbered_loops.find("[[\"x\"], [\"y\"]]"), 14, "[[101], [102]]");
  const FunKit::Input numbered = gluon(R"toml(
terms = [[ { type = "FDOp", legs = [["A", 101]] }, { type = "FDOp", legs = [["A", 102]] }, { type = "Wetterich" } ]]
symmetries = [{ exchange = [101, 102] }]
legs = [ { superindex = 101, momentum = "p", Lorentz = "mu", "adj(colour)" = "a" },
         { superindex = 102, momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" } ]
)toml" + numbered_projector + numbered_loops);

  const FunKit::EquationResult result = FunKit::derive(named.setup, named.equations[0]);
  std::string expected = FunKit::to_wl(numbered.setup, FunKit::derive(numbered.setup, numbered.equations[0]));
  for (const auto &[number, name] : {std::pair{"{101 ->", "{\"x\" ->"}, {", 102 ->", ", \"y\" ->"}}) {
    REQUIRE(expected.find(number) != std::string::npos);
    expected.replace(expected.find(number), std::string(number).size(), name);
  }
  CHECK(FunKit::to_wl(named.setup, result) == expected);
  CHECK_THAT(FunKit::summary(named.setup, result), ContainsSubstring("    basis leg 1 (A) on index 'y': -p; nu, b\n"
                                                                     "    basis leg 2 (A) on index 'x': p; mu, a\n"));

  const nlohmann::json indices = FunKit::to_json(named.setup, result).at("external_indices");
  REQUIRE(indices.size() == 2);
  CHECK(indices[0].at("name") == "x");
  CHECK(indices[1].at("name") == "y");
}

TEST_CASE("Mistakes in terms written as expressions", "[parse][terms]")
{
  const auto term = [](const std::string &expression) { return "terms = \"" + expression + "\""; };
  // Objects
  fails(term("GamaN[phi[x]]"), "In equation 'E': 'terms': Unknown name 'GamaN': it must be an object type (Propagator, "
                               "GammaN, Field, FDOp, ");
  fails(term("FDOp[phi[x]] Weterich"),
        "Unknown name 'Weterich': it must be an object type (Propagator, GammaN, Field, FDOp, Phidot, R, Rdot, S) or a "
        "master equation, such as Wetterich or DSE, or be declared in [symbols].");
  fails(term("g GammaN"), "'GammaN' needs at least 1 leg, got 0.");
  fails(term("Propagator[phi[a]]"), "'Propagator' needs 2 legs, got 1.");
  fails(term("Wetterich[phi[a]]"), "'Wetterich' has no legs, got 1.");
  fails(term("DSE[phi[-x]]"), "The leg of 'DSE' needs an upper index, as for a derivative.");
  fails(term("GammaN[phi[x]]^2"), "Objects can only be multiplied and added, not as in 'GammaN[phi[x]]^2'.");
  fails(term("Sqrt[GammaN[phi[x]]]"), "Objects can only be multiplied and added, not as in 'Sqrt[GammaN[phi[x]]]'.");
  fails(term("GammaN[phi[x]"), "In equation 'E': 'terms': expected ']' at line 1, column 14:");
  // Legs
  for (const std::string leg : {"phi", "phi[1]", "phi[x, y]", "phi[- -x]", "-phi[x]"})
    fails(term("GammaN[" + leg + "]"),
          "A leg is written as field[a], or field[-a] for a lower index, got '" + leg + "' in 'GammaN[");
  fails(term("GammaN[chi[x]]"), "Unknown field name: chi");
  // Indices
  fails(term("GammaN[phi[x], phi[-x], phi[x]]"),
        "term 1 has the index 'x' on 3 legs; an index must appear once (open) or twice (closed).");
  fails(term("GammaN[phi[x], phi[y]] + GammaN[phi[x], phi[z]]"),
        "All terms of an equation must have the same open indices: term 2 has the open indices z, x, but term 1 has x, "
        "y.");
  // One way to write the terms
  fails(R"(terms = ["GammaN[phi[x]]", [ { type = "GammaN", legs = [["phi", 1]] } ]])",
        "'terms' has both expressions and lists of objects; write all terms in one of the two ways.");

  // References to the legs
  const std::string two = "terms = \"FDOp[phi[x]] FDOp[phi[y]] Wetterich\"\n";
  fails(two + "symmetries = [{ exchange = [\"x\", \"z\"] }]", "the terms have no open index 'z'");
  fails(two + "symmetries = [{ exchange = [1, 2] }]", "must be the name of an open index of the terms, got 1");
  fails(two + "symmetries = [{ exchange = [\"x\", \"x\"] }]", "index 'x' appears twice in a symmetry");

  const auto rejects = [](const std::string &equation, const std::string &message) {
    INFO(equation);
    CHECK_THROWS_WITH(gluon(gluon_terms + equation), ContainsSubstring(message));
  };
  const std::string on = "on = [\"y\", \"x\"]\n";
  rejects("[equation.legs]\nx = { momentum = \"p\", Lorentz = \"mu\", \"adj(colour)\" = \"a\" }\n" + gluon_projector +
              on,
          "In equation 'ZA': index 'y' is open, but not in 'legs'.");
  rejects(gluon_legs + "z = { momentum = \"p\" }\n" + gluon_projector + on, "'legs': the terms have no open index 'z'");
  rejects("legs = [ { superindex = 101 } ]\n" + gluon_projector + on, "'legs' (a table by the names of the legs)");
  rejects("[equation.legs]\nx = { momentum = \"p\" }\ny = { momentum = \"-p\" }\n" + gluon_projector + on, "leg x (A)");
  rejects(gluon_legs + gluon_projector + "on = [\"y\", \"y\"]\n",
          "'on' must place the basis legs on the equation's open legs, each once: x, y.");
  rejects(gluon_legs + gluon_projector + "on = [102, 101]\n",
          "must be the name of an open index of the terms, got 102");
  rejects(gluon_legs + gluon_projector + on + "diagrams = { containing = { channel = [[\"x\", \"x\"]] } }\n",
          "'channel' names index 'x' twice.");
}
