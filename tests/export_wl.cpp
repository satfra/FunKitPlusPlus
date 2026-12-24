#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#include "export/wl.hpp"
#include "parse.hpp"
#include "rules/equation.hpp"

using Catch::Matchers::ContainsSubstring;

namespace
{
  // One input file per process: ctest runs the test cases in parallel
  FunKit::Input load(const std::string &toml)
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_export_wl_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << toml;
    return FunKit::read_input(path.string());
  }

  std::string read_file(const std::string &path)
  {
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
  }

  // The QCD setup of the boilerplate with an output
  const std::string qcd = read_file(BOILERPLATE_DIR + "qcd.toml") + "\n[output]\ndir = \"out\"\nformats = [\"wl\"]\n";

} // namespace

TEST_CASE("Expressions with elements of other contractions in the output", "[export][wl]")
{
  std::string text = read_file(BOILERPLATE_DIR + "gluon-loop.toml");
  text.replace(text.find("\"qcd.toml\""), 10, "\"" + BOILERPLATE_DIR + "qcd.toml\"");
  text += "[[equation.contract]]\nname = \"mixed\"\n"
          "expr = \"proj[1] - 2 elem[1] sp[p, p] + delta[mu, nu] delta[a, b]\"\n";
  const FunKit::Input input = load(text);
  const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0]);
  REQUIRE_THAT(FunKit::to_wl(input.setup, result),
               ContainsSubstring("\"Tensor\" -> ContractionElement[\"proj\", 1] + ContractionElement[\"elem\", 1] "
                                 "(-(2 sp[p, p])) + delta[mu, nu] delta[colour, a, b]"));
  REQUIRE_THAT(FunKit::summary(input.setup, result),
               ContainsSubstring("expr proj[1] + elem[1] (-(2 sp[p, p])) + delta[mu, nu] delta[colour, a, b]"));
}

TEST_CASE("The WL export of an equation", "[export][wl]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "gluon-loop.toml");
  const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0]);
  REQUIRE(result.diagrams.size() == 1);
  REQUIRE(FunKit::to_wl(input.setup, result) ==
          R"w((* funkit: equation loop *)
<|"Equation" -> "loop",
  "ExternalIndices" -> {"x" -> {p, {mu, a}}, "y" -> {-p, {nu, b}}},
  "Indices" -> <|"mu" -> "Lorentz", "a" -> "adj(colour)", "nu" -> "Lorentz", "b" -> "adj(colour)", "rho" -> "Lorentz"|>,
  "Diagrams" -> {
    <|"Skeleton" -> FTerm[1/2, Propagator[{A, A}, {{p - l1, {mu$1, a$2}}, {-p + l1, {mu$3, a$4}}}], GammaN[{A, A, A}, {{p, {mu, a}}, {-l1, {mu$5, a$6}}, {-p + l1, {mu$1, a$2}}}], Propagator[{A, A}, {{-l1, {mu$7, a$8}}, {l1, {mu$5, a$6}}}], GammaN[{A, A, A}, {{-p, {nu, b}}, {l1, {mu$7, a$8}}, {p - l1, {mu$3, a$4}}}]],
      "LoopMomenta" -> {l1},
      "Indices" -> <|"mu" -> "Lorentz", "a" -> "adj(colour)", "nu" -> "Lorentz", "b" -> "adj(colour)", "mu$1" -> "Lorentz", "a$2" -> "adj(colour)", "mu$3" -> "Lorentz", "a$4" -> "adj(colour)", "mu$5" -> "Lorentz", "a$6" -> "adj(colour)", "mu$7" -> "Lorentz", "a$8" -> "adj(colour)"|>,
      "Coefficient" -> 1/2,
      "Factors" -> {
        PropagatorRef[<|"Basis" -> "AA", "Groups" -> <|"color" -> colour|>, "Elements" -> {1}, "InverseDressings" -> {sp[p - l1, p - l1] ZA[sp[p - l1, p - l1]^(1/2)]}, "Momentum" -> p - l1, "Legs" -> {{mu$1, a$2}, {mu$3, a$4}}|>],
        ZA3[sp[p, p]^(1/2)] f[colour, a, a$6, a$2] delta[mu, mu$5] vec[p, mu$1],
        PropagatorRef[<|"Basis" -> "AA", "Groups" -> <|"color" -> colour|>, "Elements" -> {1}, "InverseDressings" -> {sp[l1, l1] ZA[sp[l1, l1]^(1/2)]}, "Momentum" -> -l1, "Legs" -> {{mu$7, a$8}, {mu$5, a$6}}|>],
        ZA3[sp[p, p]^(1/2)] f[colour, b, a$8, a$4] delta[nu, mu$7] vec[-p, mu$3]}|>},
  "Contractions" -> {
    <|"Name" -> "proj", "With" -> "Projector", "Basis" -> "AA", "Groups" -> <|"color" -> colour|>, "Elements" -> {1}, "Keep" -> {1}, "Legs" -> {{-p, {nu, b}}, {p, {mu, a}}}, "Prefactor" -> 1|>,
    <|"Name" -> "elem", "With" -> "Vertex", "Basis" -> "AA", "Groups" -> <|"color" -> colour|>, "Elements" -> {1}, "Gram" -> True, "Legs" -> {{p, {mu, a}}, {-p, {nu, b}}}, "Prefactor" -> 1|>,
    <|"Name" -> "trace", "With" -> "Expr", "Tensor" -> delta[mu, rho] delta[rho, nu] delta[colour, a, b], "Prefactor" -> 1/sp[p, p]|>,
    <|"Name" -> "full", "With" -> "None"|>}|>
)w");
}

TEST_CASE("The WL export of a quark equation", "[export][wl]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "qcd-flows.toml");
  const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[1]);
  const std::string text = FunKit::to_wl(input.setup, result);
  // The quark loop's momentum is fermionic
  REQUIRE_THAT(text, ContainsSubstring("\"LoopMomenta\" -> {lf1}"));
  REQUIRE_THAT(text, ContainsSubstring("\"ExternalIndices\" -> {\"u\" -> {k, {i, x}}, \"v\" -> {-k, {j, y}}}"));
  REQUIRE_THAT(
      text, ContainsSubstring(
                R"w("Indices" -> <|"i" -> "Dirac", "x" -> "fund(colour)", "j" -> "Dirac", "y" -> "fund(colour)"|>)w"));
  // The coefficient carries the signs of the matches, the propagators' included
  for (const FunKit::InsertedDiagram &diagram : result.diagrams)
    REQUIRE_THAT(text, ContainsSubstring("\"Coefficient\" -> " + diagram.coefficient.to_string() + ",\n"));
}

TEST_CASE("The WL export refuses names of Wolfram built-ins", "[export][wl]")
{
  // A function, a field, a momentum, an index label and a dummy of an expression that Wolfram knows
  std::string theory = qcd;
  theory.replace(theory.find("functions = ["), 13, "functions = [\"Beta[x]\", ");
  theory += "\n[[fields.commuting]]\nname = \"D\"\n";
  const std::string equation = R"c(
[[equation]]
name = "named"
terms = [[ { type = "GammaN", legs = [["A", 101], ["A", 102]] } ]]
legs = [ { superindex = 101, momentum = "K", Lorentz = "mu", "adj(colour)" = "E" },
         { superindex = 102, momentum = "-K", Lorentz = "nu", "adj(colour)" = "b" } ]
[[equation.contract]]
name = "trace"
expr = "delta[mu, N] delta[N, nu] delta[E, b]"
)c";
  const FunKit::Input input = load(theory + equation);
  const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0]);
  REQUIRE_THROWS_WITH(FunKit::to_wl(input.setup, result),
                      ContainsSubstring("The equation 'named' cannot be written for Wolfram: these names are Wolfram "
                                        "built-ins and would read back as them: the field D, the function Beta, "
                                        "the momentum K, the index labels E, N. Rename them."));
}
