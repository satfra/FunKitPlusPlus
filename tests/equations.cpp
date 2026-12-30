#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "funkit.hpp"
#include "parse.hpp"
#include "route/routing.hpp"
#include "rules/equation.hpp"
#include "theory/theory.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::ContractSpec;
using FunKit::FieldIdx;
using FunKit::Idx;
using FunKit::LegT;
using FunKit::Momentum;
using FunKit::PosIdx;
using FunKit::Rational;

namespace
{
  // One input file per process: ctest runs the test cases in parallel
  FunKit::Input load(const std::string &toml)
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_equations_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << toml;
    return FunKit::read_input(path.string());
  }

  // Gluons, ghosts with Bose statistics, and colourless Dirac fermions; a fermion bilinear, a four-fermion basis (as
  // in the NJL appendix of the paper) and the ghost-gluon basis
  const std::string theory_toml = R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"

[symbols]
functions = ["Z[p]"]

[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[[fields.grassmann]]
pair = ["cb", "c"]
indices = ["adj(colour)"]
statistics = "Bose"
[[fields.grassmann]]
pair = ["psib", "psi"]
indices = ["Dirac"]

[basis.psibarpsi]
fields = ["psib", "psi"]
legs = [
  { momentum = "p1", indices = ["d1"], types = ["Dirac"] },
  { momentum = "p2", indices = ["d2"], types = ["Dirac"] },
]
momentum_conservation = { p2 = "-p1" }
names = ["mass", "kinetic"]
elements = ["delta[d1, d2]", "slash[p1, d1, d2]"]

[basis.qbq]
fields = ["qb", "q"]
legs = [
  { momentum = "p1", indices = ["d1"], types = ["Dirac"] },
  { momentum = "p2", indices = ["d2"], types = ["Dirac"] },
]
momentum_conservation = { p2 = "-p1" }
elements = ["delta[d1, d2]"]

[basis.unnamed]
legs = [
  { momentum = "p1", indices = ["d1"], types = ["Dirac"] },
  { momentum = "p2", indices = ["d2"], types = ["Dirac"] },
]
momentum_conservation = { p2 = "-p1" }
elements = ["delta[d1, d2]"]

# Two fermions of one kind: no leg pairs with a leg of its partner
[basis.PsiPsi]
fields = ["psi", "psi"]
legs = [
  { momentum = "p1", indices = ["d1"], types = ["Dirac"] },
  { momentum = "p2", indices = ["d2"], types = ["Dirac"] },
]
elements = ["delta[d1, d2]"]

[basis.FourF]
fields = ["psib", "psi", "psib", "psi"]
legs = [
  { momentum = "p1", indices = ["d1"], types = ["Dirac"] },
  { momentum = "p2", indices = ["d2"], types = ["Dirac"] },
  { momentum = "p3", indices = ["d3"], types = ["Dirac"] },
  { momentum = "p4", indices = ["d4"], types = ["Dirac"] },
]
momentum_conservation = { p4 = "-p1 - p2 - p3" }
elements = ["delta[d1, d2] delta[d3, d4]", "gamma[mu, d1, d2] gamma[mu, d3, d4]"]

[basis.Acbc]
fields = ["A", "cb", "c"]
groups = { color = "SU" }
legs = [
  { momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p2", indices = ["a2"], types = ["adj(color)"] },
  { momentum = "p3", indices = ["a3"], types = ["adj(color)"] },
]
momentum_conservation = { p3 = "-p1 - p2" }
elements = ["I f[color, a1, a2, a3] transProj[p1, mu, nu] vec[p2, nu]", "I f[color, a1, a2, a3] vec[p1, mu]"]
)toml";

  const std::string output_toml = R"toml(
[output]
dir = "out"
formats = ["wl", "json"]
)toml";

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

  const std::string njl = wetterich({"psib", "psi"});
  const std::string njl_legs =
      R"(legs = [ { superindex = 101, momentum = "p", Dirac = "d1" }, { superindex = 102, momentum = "-p", Dirac = "d2" } ])";

  const std::string four = wetterich({"psib", "psi", "psib", "psi"});
  const std::string four_legs = R"(legs = [ { superindex = 101, momentum = "p1", Dirac = "d1" },
         { superindex = 102, momentum = "p2", Dirac = "d2" }, { superindex = 103, momentum = "p3", Dirac = "d3" },
         { superindex = 104, momentum = "-p1 - p2 - p3", Dirac = "d4" } ])";

  // A stand-in for the ghost-gluon DSE: FDOps (cb, 2), (c, 3) on a term with the open gluon leg 1
  const std::string dse =
      R"([ [ { type = "FDOp", legs = [["cb", 2]] }, { type = "FDOp", legs = [["c", 3]] },
             { type = "GammaN", legs = [["A", -1], ["AnyField", -4], ["AnyField", -5]] },
             { type = "Propagator", legs = [["AnyField", 4], ["AnyField", 5]] } ] ])";
  const std::string dse_legs = R"c(legs = [ { superindex = 1, momentum = "p", Lorentz = "mu", "adj(colour)" = "a1" },
         { superindex = 2, momentum = "q", "adj(colour)" = "a2" }, { superindex = 3, momentum = "-p - q", "adj(colour)" = "a3" } ])c";

  // An [[equation]] entry with the given equation, legs, extra keys and contractions (each an [[equation.contract]]
  // body)
  std::string equation(const std::string &name, const std::string &terms, const std::string &legs,
                       const std::string &extra, const std::vector<std::string> &contracts)
  {
    std::string toml = "\n[[equation]]\nname = \"" + name + "\"\nterms = " + terms + "\n" + legs + "\n" + extra + "\n";
    for (const std::string &contract : contracts)
      toml += "[[equation.contract]]\n" + contract + "\n";
    return toml;
  }

  // An [[equation.contract]] body with a basis
  std::string with_basis(const std::string &kind, const std::string &basis, const std::string &legs,
                         const std::string &elements, const std::string &name = "p")
  {
    return "name = \"" + name + "\"\n" + kind + " = \"" + basis + "\"\non = " + legs + "\nelements = " + elements;
  }

  const std::string njl_projector = with_basis("projector", "psibarpsi", "[102, 101]", "[1]");

  FieldIdx field(const FunKit::Input &input, const std::string &name) { return input.setup.field_to_idx(name); }

  LegT leg(const FunKit::Input &input, const std::string &name, Idx sidx) { return {field(input, name), sidx}; }

  std::string text(const FunKit::Input &input, FunKit::ScalarId id) { return input.setup.theory->pool.to_text(id); }

  Momentum momentum(std::initializer_list<std::int64_t> coefficients)
  {
    Momentum result;
    for (const std::int64_t c : coefficients)
      result.coefficients.push_back(Rational(c));
    return result;
  }
} // namespace

TEST_CASE("An equation names its open legs, and a basis is placed on them by position", "[equations]")
{
  SECTION("Fermion bilinear")
  {
    const auto input = load(theory_toml + output_toml + equation("NJL2", njl, njl_legs, "", {njl_projector}));
    REQUIRE(input.equations.size() == 1);
    const auto &spec = input.equations[0];
    REQUIRE(spec.name == "NJL2");
    REQUIRE(spec.terms.size() == 1);
    REQUIRE(spec.symmetries.empty());

    REQUIRE(spec.legs.size() == 2);
    REQUIRE(spec.legs[0].leg == leg(input, "psib", 101));
    REQUIRE(spec.legs[1].leg == leg(input, "psi", 102));
    REQUIRE(spec.context.momenta == std::vector<std::string>{"p"});
    REQUIRE(spec.legs[0].momentum == momentum({1}));
    REQUIRE(spec.legs[1].momentum == momentum({-1}));
    REQUIRE(spec.context.labels.size() == 2);
    REQUIRE(spec.context.labels[0].name == "d1");
    REQUIRE(spec.context.labels[1].name == "d2");
    REQUIRE(spec.legs[0].indices == std::vector<FunKit::LabelId>{0});
    REQUIRE(spec.legs[1].indices == std::vector<FunKit::LabelId>{1});

    REQUIRE(spec.contracts.size() == 1);
    const ContractSpec &contract = spec.contracts[0];
    REQUIRE(contract.name == "p");
    REQUIRE(contract.kind == ContractSpec::Kind::Projector);
    REQUIRE(contract.basis->name == "psibarpsi");
    REQUIRE(contract.legs == std::vector<PosIdx>{1, 0}); // as TBGetProjector["psibarpsi", 1, {i2, i1}]
    REQUIRE(spec.derivative_order == std::vector<PosIdx>{0, 1});
    REQUIRE(contract.sign == 1);
    REQUIRE(contract.elements == std::vector<PosIdx>{0});
    REQUIRE(contract.keep == std::vector<PosIdx>{0, 1});
    REQUIRE(text(input, contract.prefactor) == "1");

    REQUIRE(input.output);
    REQUIRE(input.output->dir == (std::filesystem::temp_directory_path() / "out").string());
    REQUIRE(input.output->wl);
    REQUIRE(input.output->json);
  }

  SECTION("The legs may be named in any order; the dependent momentum need not come last")
  {
    const auto input = load(
        theory_toml + output_toml +
        equation(
            "NJL2", njl,
            R"(legs = [ { superindex = 102, momentum = "-k", Dirac = "j" }, { superindex = 101, momentum = "k", Dirac = "i" } ])",
            "", {njl_projector}));
    const auto &spec = input.equations[0];
    REQUIRE(spec.legs[0].leg == leg(input, "psi", 102));
    REQUIRE(spec.context.momenta == std::vector<std::string>{"k"});
    REQUIRE(spec.legs[0].momentum == momentum({-1}));
    REQUIRE(spec.contracts[0].legs == std::vector<PosIdx>{0, 1});
    // The FDOps, not `legs`, give the order of the correlation function: (psib 101, psi 102)
    REQUIRE(spec.derivative_order == std::vector<PosIdx>{1, 0});
    REQUIRE(spec.contracts[0].sign == 1);
  }

  SECTION("Leg momenta may be related")
  {
    const auto with_momenta = [&](const std::string &p1, const std::string &p2, const std::string &p3) {
      const auto input = load(theory_toml + output_toml +
                              equation("AcbcDSE", dse,
                                       "legs = [ { superindex = 1, momentum = \"" + p1 +
                                           "\", Lorentz = \"mu\", \"adj(colour)\" = \"a\" }, " +
                                           "{ superindex = 2, momentum = \"" + p2 + "\", \"adj(colour)\" = \"b\" }, " +
                                           "{ superindex = 3, momentum = \"" + p3 + "\", \"adj(colour)\" = \"d\" } ]",
                                       "", {"name = \"e\"\nexpr = \"f[a, b, d] vec[p, mu]\""}));
      const auto &spec = input.equations.at(0);
      REQUIRE(FunKit::external_momenta(input.setup, spec).names == spec.context.momenta);
      std::vector<Momentum> result;
      for (const FunKit::EquationLeg &leg : spec.legs)
        result.push_back(leg.momentum);
      return std::pair(spec.context.momenta, result);
    };
    using Names = std::vector<std::string>;
    using Momenta = std::vector<Momentum>;
    CHECK(with_momenta("p", "-p", "0") == std::pair(Names{"p"}, Momenta{momentum({1}), momentum({-1}), momentum({0})}));
    CHECK(with_momenta("p", "p", "-2 p") ==
          std::pair(Names{"p"}, Momenta{momentum({1}), momentum({1}), momentum({-2})}));
    CHECK(with_momenta("-p - q", "q", "p") ==
          std::pair(Names{"q", "p"}, Momenta{momentum({-1, -1}), momentum({1, 0}), momentum({0, 1})}));
  }

  SECTION("Four fermions: the projection of the paper, and the exchanged one")
  {
    const auto input = load(theory_toml + output_toml +
                            equation("NJL4", four, four_legs, "",
                                     {with_basis("projector", "FourF", "[102, 101, 104, 103]", "[2]"),
                                      with_basis("projector", "FourF", "[104, 103, 102, 101]", "[2]", "x"),
                                      with_basis("projector", "FourF", "[104, 101, 102, 103]", "[2]", "odd")}));
    const auto &spec = input.equations[0];
    REQUIRE(spec.context.momenta == std::vector<std::string>{"p1", "p2", "p3"});
    REQUIRE(spec.legs[3].momentum == momentum({-1, -1, -1}));
    REQUIRE(spec.contracts[0].legs == std::vector<PosIdx>{1, 0, 3, 2});
    REQUIRE(spec.contracts[0].elements == std::vector<PosIdx>{1});
    REQUIRE(spec.contracts[1].legs == std::vector<PosIdx>{3, 2, 1, 0});
    // The basis pairs leg 1 with vertex leg 2, leg 3 with vertex leg 4. Placed on 102, the vertex leg 2 (psi) stands
    // for superindex 101; in vertex order the superindices are 101, 102, 103, 104 for the paper's placement, 103, 104,
    // 101, 102 for the exchanged one (even), and 101, 104, 103, 102 for the last (odd): minus the dressings.
    REQUIRE(spec.contracts[0].vertex_legs == std::vector<PosIdx>{0, 1, 2, 3});
    REQUIRE(spec.contracts[1].vertex_legs == std::vector<PosIdx>{2, 3, 0, 1});
    REQUIRE(spec.contracts[2].vertex_legs == std::vector<PosIdx>{0, 3, 2, 1});
    REQUIRE(spec.contracts[0].sign == 1);
    REQUIRE(spec.contracts[1].sign == 1);
    REQUIRE(spec.contracts[2].sign == -1);
  }

  SECTION("Differentiated as (psi, psib), a contraction with psibarpsi gives minus the dressings")
  {
    const auto input = load(
        theory_toml + output_toml +
        equation(
            "Reversed", wetterich({"psi", "psib"}),
            R"(legs = [ { superindex = 101, momentum = "p", Dirac = "d1" }, { superindex = 102, momentum = "-p", Dirac = "d2" } ])",
            "",
            {with_basis("projector", "psibarpsi", "[101, 102]", "[1]"),
             with_basis("vertex", "psibarpsi", "[101, 102]", "[1]", "e")}));
    REQUIRE(input.equations[0].contracts[0].sign == -1);
    REQUIRE(input.equations[0].contracts[1].sign == -1);
  }

  SECTION("A superindex the equation leaves open comes after the FDOps")
  {
    // The derivative of the psi-equation (open leg 1) by psib (superindex 2) is the correlation function (psib 2, psi
    // 1)
    const std::string psi_dse =
        R"([ [ { type = "FDOp", legs = [["psib", 2]] },
               { type = "GammaN", legs = [["psi", -1], ["AnyField", -4], ["AnyField", -5]] },
               { type = "Propagator", legs = [["AnyField", 4], ["AnyField", 5]] } ] ])";
    const auto input = load(
        theory_toml + output_toml +
        equation(
            "PsiDSE", psi_dse,
            R"(legs = [ { superindex = 1, momentum = "p", Dirac = "d1" }, { superindex = 2, momentum = "-p", Dirac = "d2" } ])",
            "", {with_basis("projector", "psibarpsi", "[1, 2]", "[1]")}));
    REQUIRE(input.equations[0].derivative_order == std::vector<PosIdx>{1, 0});
    REQUIRE(input.equations[0].contracts[0].sign == 1);
  }

  SECTION("Ghost-gluon DSE: a superindex left open by the equation is a leg too")
  {
    const auto input = load(
        theory_toml + output_toml +
        equation("AcbcDSE", dse, dse_legs, "", {with_basis("projector", "Acbc", "[1, 3, 2]", "[1]") + "\nkeep = [1]"}));
    const auto &spec = input.equations[0];
    REQUIRE(spec.legs[0].leg == leg(input, "A", 1));
    REQUIRE(spec.legs[0].indices == std::vector<FunKit::LabelId>{0, 1});
    REQUIRE(spec.legs[2].indices == std::vector<FunKit::LabelId>{3});
    REQUIRE(spec.legs[2].momentum == momentum({-1, -1}));
    const ContractSpec &contract = spec.contracts[0];
    // A basis leg sits on the leg of its field's partner: cb on superindex 3, which carries c. Acbc's own canonical
    // product, which pairs cb with cb, is not used.
    REQUIRE(contract.legs == std::vector<PosIdx>{0, 2, 1});
    REQUIRE(spec.derivative_order == std::vector<PosIdx>{1, 2, 0});
    REQUIRE(contract.sign == 1);
    REQUIRE(contract.keep == std::vector<PosIdx>{0});
    // Acbc's colour group is the theory's, and the gluon leg's indices are (Lorentz, adjoint) as in the field
    REQUIRE(contract.fit.groups == std::vector<FunKit::GroupId>{*input.setup.theory->find_group("colour")});
    REQUIRE(contract.fit.indices[0] == std::vector<PosIdx>{0, 1});
  }

  SECTION("A basis that does not name the theory's fields needs 'fields'")
  {
    for (const std::string basis : {"qbq", "unnamed"}) {
      const auto input =
          load(theory_toml + output_toml +
               equation("NJL2", njl, njl_legs, "",
                        {with_basis("projector", basis, "[102, 101]", "[1]") + "\nfields = [\"psib\", \"psi\"]"}));
      REQUIRE(input.equations[0].contracts[0].basis->name == basis);
    }
  }

  SECTION("Symmetries are kept per equation")
  {
    const auto input =
        load(theory_toml + output_toml +
             equation("NJL4", four, four_legs, "[[equation.symmetries]]\ncycles = [[101, 103], [102, 104]]\nfactor = 1",
                      {with_basis("vertex", "FourF", "[102, 101, 104, 103]", "\"all\"")}));
    REQUIRE(input.equations[0].symmetries.size() == 1);
  }
}

TEST_CASE("The external momenta an equation is routed with", "[equations]")
{
  const auto njl_input = load(theory_toml + output_toml + equation("NJL2", njl, njl_legs, "", {njl_projector}));
  const FunKit::ExternalMomenta njl_momenta = FunKit::external_momenta(njl_input.setup, njl_input.equations[0]);
  REQUIRE(njl_momenta.names == std::vector<std::string>{"p"});
  REQUIRE(njl_momenta.fermi == std::vector<bool>{true});
  REQUIRE(njl_momenta.legs == std::vector<std::pair<Idx, Momentum>>{{101, momentum({1})}, {102, momentum({-1})}});

  // Ghosts have Bose statistics here
  const auto dse_input =
      load(theory_toml + output_toml +
           equation("AcbcDSE", dse, dse_legs, "", {with_basis("projector", "Acbc", "[1, 3, 2]", "[1]")}));
  const FunKit::ExternalMomenta dse_momenta = FunKit::external_momenta(dse_input.setup, dse_input.equations[0]);
  REQUIRE(dse_momenta.names == std::vector<std::string>{"p", "q"});
  REQUIRE(dse_momenta.fermi == std::vector<bool>{false, false});
  REQUIRE(dse_momenta.legs[2] == std::pair<Idx, Momentum>{3, momentum({-1, -1})});
}

TEST_CASE("Contractions with the vertices of basis elements, an expression or nothing", "[equations]")
{
  const auto input = load(
      theory_toml + output_toml +
      equation("ZAcbc", dse, dse_legs, "",
               {with_basis("vertex", "Acbc", "[1, 3, 2]", "\"all\"", "e") + "\ngram = true\nprefactor = \"1/sp[p, p]\"",
                R"(name = "m"
expr = "f[a1, a2, a3] vec[q, mu] Z[sp[p, p]]"
prefactor = "sp[p, q]")",
                R"(name = "full")"}));
  const auto &contracts = input.equations[0].contracts;
  REQUIRE(contracts.size() == 3);

  REQUIRE(contracts[0].kind == ContractSpec::Kind::Vertex);
  REQUIRE(contracts[0].elements == std::vector<PosIdx>{0, 1});
  REQUIRE(contracts[0].gram);
  REQUIRE_THAT(text(input, contracts[0].prefactor), ContainsSubstring("sp[p, p]"));

  REQUIRE(contracts[1].kind == ContractSpec::Kind::Expr);
  REQUIRE(contracts[1].summands.size() == 1);
  REQUIRE(contracts[1].summands[0].elements.empty());
  REQUIRE(contracts[1].summands[0].tensor.free.size() == 4);
  REQUIRE_THAT(text(input, contracts[1].prefactor), ContainsSubstring("sp[p, q]"));

  REQUIRE(contracts[2].kind == ContractSpec::Kind::None);
}

TEST_CASE("Expressions with elements of other contractions", "[equations]")
{
  const std::string expr = "name = \"mixed\"\nexpr = ";
  const auto elements = [](const ContractSpec &contract) { // per summand: contraction, element, ...
    std::vector<std::vector<PosIdx>> result;
    for (const FunKit::ExprSummand &summand : contract.summands) {
      result.emplace_back();
      for (const auto &[contraction, element] : summand.elements)
        result.back().insert(result.back().end(), {contraction, element});
    }
    return result;
  };
  const auto tensor = [](const FunKit::Input &input, const FunKit::ExprSummand &summand) {
    return FunKit::to_text(summand.tensor, input.setup.theory->pool, *input.setup.theory);
  };

  SECTION("All legs of the basis, which may follow after the expression")
  {
    const auto input = load(theory_toml + "[macros]\n\"twice[x_]\" = \"2 x\"\n" + output_toml +
                            equation("ZAcbc", dse, dse_legs, "",
                                     {expr + "\"twice[p[2]] - sp[p, q]/sp[p, p] p[1]\"",
                                      with_basis("projector", "Acbc", "[1, 3, 2]", "[1, 2]")}));
    const ContractSpec &mixed = input.equations[0].contracts[0];
    REQUIRE(elements(mixed) == std::vector<std::vector<PosIdx>>{{1, 1}, {1, 0}});
    REQUIRE(tensor(input, mixed.summands[0]) == "2");
    REQUIRE(mixed.summands[0].tensor.free.empty());
  }

  SECTION("Some of the legs")
  {
    const auto pair = [](const std::string &name, const std::string &legs) {
      return with_basis("projector", "psibarpsi", legs, "\"all\"", name);
    };
    const auto input =
        load(theory_toml + output_toml +
             equation("NJL4", four, four_legs, "",
                      {pair("a", "[102, 101]"), pair("b", "[104, 103]"),
                       expr + "\"a[1] (delta[d3, d4] + slash[p1, d3, x] slash[p2, x, d4] + 3 b[2]) + b[1] a[2]\""}));
    const auto &contracts = input.equations[0].contracts;
    REQUIRE(contracts[0].legs == std::vector<PosIdx>{1, 0});
    REQUIRE(contracts[0].vertex_legs == std::vector<PosIdx>{0, 1});
    REQUIRE(contracts[1].vertex_legs == std::vector<PosIdx>{2, 3});
    REQUIRE(elements(contracts[2]) == std::vector<std::vector<PosIdx>>{{0, 0}, {0, 0, 1, 1}, {0, 1, 1, 0}});
    // The labels of the other legs stay
    REQUIRE(tensor(input, contracts[2].summands[0]) == "delta[d3, d4] + slash[p1, d3, x] slash[p2, x, d4]");
    REQUIRE(contracts[2].summands[0].tensor.free.size() == 2);
    REQUIRE(tensor(input, contracts[2].summands[1]) == "3");
    REQUIRE(tensor(input, contracts[2].summands[2]) == "1");
  }

  SECTION("Elements by name")
  {
    const auto input = load(
        theory_toml + output_toml +
        equation("NJL2", njl, njl_legs, "",
                 {with_basis("projector", "psibarpsi", "[102, 101]", "[\"kinetic\"]") + "\nkeep = [\"kinetic\", 1]",
                  expr + "\"2 p[kinetic] + 3 p[2]\""}));
    const auto &contracts = input.equations[0].contracts;
    REQUIRE(contracts[0].elements == std::vector<PosIdx>{1});
    REQUIRE(contracts[0].keep == std::vector<PosIdx>{0, 1});
    REQUIRE(elements(contracts[1]) == std::vector<std::vector<PosIdx>>{{0, 1}}); // the same element
    REQUIRE(tensor(input, contracts[1].summands[0]) == "2 + 3");
  }

  SECTION("Errors")
  {
    const std::string projector = with_basis("projector", "psibarpsi", "[102, 101]", "[2]");
    const auto rejects = [&](const std::string &text, const std::string &message) {
      INFO(text);
      REQUIRE_THROWS_WITH(
          load(theory_toml + output_toml +
               equation("F", four, four_legs, "", {projector, "name = \"full\"", expr + "\"" + text + "\""})),
          ContainsSubstring("In equation 'F', contraction 'mixed': ") && ContainsSubstring(message));
    };
    rejects("p[1] delta[d3, d4]", "the contraction 'p' has no element 'mass' (its 'elements' are kinetic).");
    rejects("p[mass] delta[d3, d4]", "the contraction 'p' has no element 'mass' (its 'elements' are kinetic).");
    rejects("p[d1] delta[d3, d4]", "basis 'psibarpsi' has no element 'd1' (it has: mass, kinetic).");
    rejects("p[d1, d2] delta[d3, d4]", "'p[d1, d2]' must give one element, as in p[kinetic].");
    rejects("p delta[d3, d4]", "'p' must give one element, as in p[kinetic].");
    rejects("mixed[1] delta[d3, d4]", "Unknown head 'mixed'");
    rejects("full[1]", "'full[1]' is no element of a basis: the contraction 'full' has none.");
    // The indices of its legs count like those of any other tensor
    rejects("p[2]", "The term 'p[kinetic][d2, d1]' lacks the free label 'd3'");
    rejects("p[2] delta[d1, d2] delta[d3, d4]", "The free label 'd1' appears twice in 'p[kinetic][d2, d1]");
    rejects("p[2] delta[d3, d4] + delta[d1, d2]", "lacks the free label 'd3'");
    rejects("Z[p[2]] delta[d3, d4]", "takes scalars, but 'p[kinetic][d2, d1]' is a tensor");
  }
}

TEST_CASE("Equation inputs that are rejected", "[equations]")
{
  const auto rejects = [&](const std::string &body, const std::string &message) {
    INFO(body);
    REQUIRE_THROWS_WITH(load(body), ContainsSubstring(message));
  };
  const auto njl_with_legs = [&](const std::string &legs) {
    return theory_toml + output_toml + equation("F", njl, "legs = " + legs, "", {njl_projector});
  };

  SECTION("The equation's legs")
  {
    rejects(theory_toml + output_toml + equation("F", njl, "", "", {njl_projector}),
            "In equation 'F': 'legs' is missing: name the momentum and indices of each open superindex.");
    rejects(njl_with_legs(R"([ { superindex = 101, momentum = "p", Dirac = "d1" } ])"),
            "In equation 'F': superindex 102 is open, but not in 'legs'.");
    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "p", Dirac = "d1" }, { superindex = 101, momentum = "-p", Dirac = "d2" } ])"),
        "In equation 'F': 'legs' names superindex 101 twice.");
    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "p", Dirac = "d1" }, { superindex = 102, momentum = "-p", Dirac = "d2" },
                               { superindex = 7, momentum = "q", Dirac = "d3" } ])"),
        "In equation 'F': superindex 7 in 'legs' is not open in the equation.");
    rejects(
        njl_with_legs(R"([ { momentum = "p", Dirac = "d1" }, { superindex = 102, momentum = "-p", Dirac = "d2" } ])"),
        "In equation 'F': each entry of 'legs' needs a 'superindex'.");
    rejects(
        njl_with_legs(R"([ { superindex = 101, Dirac = "d1" }, { superindex = 102, momentum = "-p", Dirac = "d2" } ])"),
        "In equation 'F': leg 101 (psib) needs a 'momentum'.");

    // The names must describe exactly the indices of the field
    rejects(njl_with_legs(
                R"([ { superindex = 101, momentum = "p" }, { superindex = 102, momentum = "-p", Dirac = "d2" } ])"),
            "In equation 'F': leg 101 (psib) does not name its Dirac index.");
    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "p", Dirac = "d1", Lorentz = "mu" }, { superindex = 102, momentum = "-p", Dirac = "d2" } ])"),
        "In equation 'F': leg 101 (psib) has no Lorentz index.");
    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "p", Dirac = ["d1", "d3"] }, { superindex = 102, momentum = "-p", Dirac = "d2" } ])"),
        "In equation 'F': leg 101 (psib) names 2 Dirac indices, but has 1.");
    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "p", Dirac = "d1" }, { superindex = 102, momentum = "-p", Dirac = "d1" } ])"),
        "twice");

    // The momenta: names and combinations of them, which add up to zero
    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "p", Dirac = "d1" }, { superindex = 102, momentum = "q", Dirac = "d2" } ])"),
        "In equation 'F': the momenta of the legs must add up to zero, but add up to p + q.");
    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "p", Dirac = "d1" }, { superindex = 102, momentum = "-q", Dirac = "d2" } ])"),
        "In equation 'F', the momentum of leg 102: 'q' is not a linear combination of the momenta p");
    rejects(theory_toml + output_toml +
                equation("F", four, R"(legs = [ { superindex = 101, momentum = "p1", Dirac = "d1" },
         { superindex = 102, momentum = "p2", Dirac = "d2" }, { superindex = 103, momentum = "p3", Dirac = "d3" },
         { superindex = 104, momentum = "-p1 - p2", Dirac = "d4" } ])",
                         "", {with_basis("projector", "FourF", "[102, 101, 104, 103]", "[1]")}),
            "In equation 'F': the momenta of the legs must add up to zero, but add up to p3.");

    rejects(
        njl_with_legs(
            R"([ { superindex = 101, momentum = "lf2", Dirac = "d1" }, { superindex = 102, momentum = "-lf2", Dirac = "d2" } ])"),
        "In equation 'F': the momentum 'lf2' has the name of a loop momentum.");

    // Every term has the same open superindices, with the same fields
    const std::string term = R"({ type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
                                 { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] } ])";
    rejects(theory_toml + output_toml +
                equation(
                    "F",
                    R"([ [ { type = "FDOp", legs = [["psib", 101]] }, { type = "FDOp", legs = [["psi", 102]] }, )" +
                        term +
                        R"(, [ { type = "FDOp", legs = [["psib", 101]] }, { type = "FDOp", legs = [["psi", 103]] }, )" +
                        term + " ]",
                    njl_legs, "", {njl_projector}),
            "term 2 has the open superindices 101, 103, but term 1 has 101, 102.");
    rejects(
        theory_toml + output_toml +
            equation(
                "F",
                R"([ [ { type = "FDOp", legs = [["psib", 101]] }, { type = "FDOp", legs = [["psi", 102]] }, )" + term +
                    R"(, [ { type = "FDOp", legs = [["psib", 101]] }, { type = "FDOp", legs = [["psib", 102]] }, )" +
                    term + " ]",
                njl_legs, "", {njl_projector}),
        "In equation 'F': superindex 102 carries 'psi' in one term, but 'psib' in another.");
    rejects(
        theory_toml + output_toml +
            equation(
                "F",
                R"([ [ { type = "FDOp", legs = [["psib", 101]] }, { type = "GammaN", legs = [["AnyField", -5]] } ] ])",
                "", "", {"name = \"full\""}),
        "In equation 'F': superindex 5 carries AnyField; open legs need a field.");
  }

  SECTION("Contractions")
  {
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {}),
            "In equation 'F': there is no [[equation.contract]]");
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector + "\nexpr = \"1\""}),
            "In equation 'F', contraction 'p': give only one of 'projector', 'vertex' and 'expr'.");
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector + "\nvertex = \"psibarpsi\""}),
            "In equation 'F', contraction 'p': give only one of 'projector', 'vertex' and 'expr'.");
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector + "\nbasis = \"psibarpsi\""}),
            "In equation 'F', contraction 'p': Unknown key 'basis' in a projector contraction");
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {"name = \"p\"\nprojector = 1"}),
            "In equation 'F', contraction 'p': 'projector' must be a string");
    // One of the three was forgotten
    rejects(
        theory_toml + output_toml + equation("F", njl, njl_legs, "", {"name = \"p\"\nelements = [1]"}),
        "In equation 'F', contraction 'p': Unknown key 'elements' in a contraction without 'projector', 'vertex' or "
        "'expr'. Allowed: name, diagrams.");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {with_basis("projector", "Nope", "[102, 101]", "[1]")}),
            "In equation 'F', contraction 'p': there is no basis 'Nope'");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {"name = \"p\"\nprojector = \"psibarpsi\"\nelements = [1]"}),
            "In equation 'F', contraction 'p': 'on' is missing: the open leg each basis leg is placed on.");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {with_basis("projector", "psibarpsi", "[102]", "[1]")}),
            "In equation 'F', contraction 'p': basis 'psibarpsi' has 2 legs, but 'on' places 1.");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {with_basis("projector", "psibarpsi", "[102, 102]", "[1]")}),
            "'on' must place the basis legs on the equation's open legs, each once");

    // The placement is checked: a basis leg sits on a open leg that carries its field's partner
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {with_basis("projector", "psibarpsi", "[101, 102]", "[1]")}),
            "In equation 'F', contraction 'p': basis leg 1 is placed on superindex 101, which carries 'psib', but "
            "contracts "
            "with "
            "a 'psi'.");
    rejects(theory_toml + output_toml +
                equation("F", dse, dse_legs, "", {with_basis("projector", "Acbc", "[1, 2, 3]", "[1]")}),
            "In equation 'F', contraction 'p': basis leg 2 is placed on superindex 2, which carries 'cb', but "
            "contracts with a "
            "'c'.");
    rejects(theory_toml + output_toml +
                equation("F", wetterich({"psib", "psib"}),
                         R"(legs = [ { superindex = 101, momentum = "p", Dirac = "d1" },
                                 { superindex = 102, momentum = "-p", Dirac = "d2" } ])",
                         "", {with_basis("projector", "PsiPsi", "[101, 102]", "[1]")}),
            "In equation 'F', contraction 'p': basis 'PsiPsi' has no 'psib' leg to pair basis leg 1 ('psi') with; a "
            "basis must hold each field as often as its partner.");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {with_basis("projector", "qbq", "[102, 101]", "[1]")}),
            "In equation 'F', contraction 'p': basis 'qbq' does not name a field of the theory at every leg; give "
            "'fields'");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {with_basis("projector", "unnamed", "[102, 101]", "[1]")}),
            "basis 'unnamed' does not name a field of the theory at every leg; give 'fields'");
    // The fields fit the basis by name, but not by index types
    rejects(theory_toml + output_toml +
                equation("F", wetterich({"A", "A"}),
                         R"c(legs = [ { superindex = 101, momentum = "p", Lorentz = "mu", "adj(colour)" = "a" },
                                  { superindex = 102, momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" } ])c",
                         "", {with_basis("projector", "psibarpsi", "[102, 101]", "[1]") + "\nfields = [\"A\", \"A\"]"}),
            "In equation 'F', contraction 'p': ");

    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "",
                         {with_basis("projector", "psibarpsi", "[102, 101]", "[2]") + "\nkeep = [1]"}),
            "element 'kinetic' is not among the kept elements");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {with_basis("projector", "psibarpsi", "[102, 101]", "[3]")}),
            "'elements': basis 'psibarpsi' has no element '3' (it has: mass, kinetic).");
    rejects(
        theory_toml + output_toml +
            equation("F", njl, njl_legs, "", {with_basis("projector", "psibarpsi", "[102, 101]", "[2, \"kinetic\"]")}),
        "'elements' names an element twice");
    rejects(
        theory_toml + output_toml +
            equation("F", njl, njl_legs, "", {with_basis("vertex", "psibarpsi", "[102, 101]", "[1]") + "\nkeep = [1]"}),
        "Unknown key 'keep' in a vertex contraction");
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector + "\ngram = true"}),
            "Unknown key 'gram'");
    rejects(theory_toml + output_toml +
                equation("F", njl, njl_legs, "", {"name = \"m\"\nexpr = \"delta[d1, d2]\"\nlegs = []"}),
            "Unknown key 'legs'");
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector, njl_projector}),
            "In equation 'F': two contractions are named 'p'");
    rejects(theory_toml + output_toml +
                equation("F", four, four_legs, "[[equation.symmetries]]\ncycles = [[101, 103], [102, 104]]\nfactor = 1",
                         {"name = \"full\""}),
            "In equation 'F', contraction 'full': without 'projector', 'vertex' or 'expr' the indices stay open, "
            "which an equation with symmetries cannot have");
    rejects(theory_toml + output_toml +
                equation("F", four, four_legs, "symmetries = [ { exchange = [101, 103] } ]", {"name = \"full\""}),
            "In equation 'F', contraction 'full': without 'projector', 'vertex' or 'expr' the indices stay open, "
            "which an equation with symmetries cannot have");
  }

  SECTION("The run")
  {
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector}) +
                equation("F", njl, njl_legs, "", {njl_projector}),
            "Two equations are named 'F'");
    rejects(theory_toml + output_toml + equation("a-b", njl, njl_legs, "", {njl_projector}),
            "The equation name 'a-b' must consist of letters, digits and '_'");
    rejects(theory_toml + output_toml + equation("F", njl, njl_legs, "externals = [1]", {njl_projector}),
            "Unknown key 'externals'");
    rejects(theory_toml + equation("F", njl, njl_legs, "", {njl_projector}),
            "Equation 'F' has contractions, so [output] is needed");
    rejects(theory_toml + "[output]\ndir = \"\"\nformats = [\"wl\"]\n" +
                equation("F", njl, njl_legs, "", {njl_projector}),
            "'dir' in [output] is empty.");
    rejects(theory_toml + "[output]\ndir = \"out\"\nformats = [\"pdf\"]\n" +
                equation("F", njl, njl_legs, "", {njl_projector}),
            "'formats' may contain \"wl\" and \"json\"");
    rejects(theory_toml + "[output]\ndir = \"out\"\nformats = []\n" + equation("F", njl, njl_legs, "", {njl_projector}),
            "'formats' in [output] is empty.");
    const FunKit::Input only_dir =
        load(theory_toml + "[output]\ndir = \"out\"\n" + equation("F", njl, njl_legs, "", {njl_projector}));
    CHECK_FALSE(only_dir.output.value().wl);
    CHECK_FALSE(only_dir.output.value().json);
    rejects("externals = [1]\n" + theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector}),
            "Unknown key 'externals'");
    rejects(R"toml(
[[fields.grassmann]]
pair = ["psib", "psi"]
indices = ["spin"]
)toml" + output_toml +
                equation("F", njl, njl_legs, "", {"name = \"full\""}),
            "The field 'psib' has the index 'spin', which is not an index space");
  }

  SECTION("parse() reads one equation only")
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_equations_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector}) +
                               equation("G", njl, njl_legs, "", {njl_projector});
    REQUIRE_THROWS_WITH(FunKit::parse(path.string()), ContainsSubstring("has 2 equations; read it with read_input()"));
  }
}

TEST_CASE("Equations without contractions", "[equations][parse]")
{
  // They need neither [output] nor index spaces, and one file may mix them with others
  const std::string plain = "\n[[equation]]\nname = \"plain\"\nterms = " + njl + "\n";
  const FunKit::Input input = load(theory_toml + output_toml + equation("F", njl, njl_legs, "", {njl_projector}) +
                                   plain + "symmetries = [ { exchange = [101, 102] }, { cycles = [[1, 2]] } ]\n");
  REQUIRE(input.equations.size() == 2);
  REQUIRE(input.equations[0].has_diagrams());
  const FunKit::EquationSpec &spec = input.equations[1];
  REQUIRE_FALSE(spec.has_diagrams());
  REQUIRE(spec.legs.empty());
  REQUIRE(spec.symmetries.size() == 2);
  // The symmetries of one equation are not those of another
  REQUIRE(input.equations[0].symmetries.empty());

  REQUIRE_FALSE(load("[[fields.commuting]]\nname = \"phi\"\n[[equation]]\nname = \"E\"\nterms = []\n").output);

  // Legs and contractions come together
  const std::string start = theory_toml + output_toml + plain;
  REQUIRE_THROWS_WITH(load(start + njl_legs), ContainsSubstring("there is no [[equation.contract]]"));
  REQUIRE_THROWS_WITH(load(start + "[[equation.contract]]\n" + njl_projector), ContainsSubstring("'legs' is missing"));
}

TEST_CASE("The sets of rules of an equation", "[equations][rules]")
{
  const std::string rule = "[[rule]]\nobject = \"GammaN\"\nfields = [\"psib\", \"psi\"]\nbasis = \"psibarpsi\"\n"
                           "dressings = { 1 = \"1\" }\n";
  const std::string rules = rule + "set = \"one\"\n" + rule + "set = \"two\"\n";
  const auto with = [&](const std::string &name, const std::string &key) {
    return equation(name, njl, njl_legs, key, {njl_projector});
  };
  const std::string start = theory_toml + output_toml + rules;
  const FunKit::Input input = load(start + with("F", "") + with("G", "rules = [\"two\"]"));
  REQUIRE(input.equations.at(0).rules.empty());
  REQUIRE(input.equations.at(1).rules == std::vector<std::string>{"two"});

  REQUIRE_THROWS_WITH(load(start + with("F", "rules = [\"three\"]")),
                      ContainsSubstring("In equation 'F': no [[rule]] is in the set 'three'"));
  REQUIRE_THROWS_WITH(load(start + with("F", "rules = [\"one\", \"one\"]")),
                      ContainsSubstring("In equation 'F': 'rules' names 'one' twice"));
  REQUIRE_THROWS_WITH(
      load(start + with("F", "rules = [\"one\", \"two\"]")),
      ContainsSubstring("In equation 'F': rule 1 and rule 2 are for the same object, fields and momenta"));
  // Without contractions the equation has no rules
  REQUIRE_THROWS_WITH(load(start + equation("F", njl, "", "rules = [\"one\"]", {})),
                      ContainsSubstring("In equation 'F': 'rules' needs contractions"));

  // Rules that name their equations
  const auto named = [&](const std::string &names) {
    return theory_toml + output_toml + rule + "set = \"one\"\n" + rule + "equations = " + names + "\n";
  };
  REQUIRE_NOTHROW(load(named("[\"F\", \"G\"]") + with("F", "rules = [\"one\"]") + with("G", "")));
  REQUIRE_THROWS_WITH(load(named("[\"F\", \"H\"]") + with("F", "")),
                      ContainsSubstring("'equations' of rule 2 names 'H', but there is no such equation (known: F)"));
  REQUIRE_THROWS_WITH(load(named("[\"H\"]") + with("F", "") + equation("H", njl, "", "", {})),
                      ContainsSubstring("'equations' of rule 2 names 'H', which has no rules"));
}

TEST_CASE("The routing anchor of an equation", "[equations][routing]")
{
  const std::string theory = theory_toml;
  const auto with = [&](const std::string &name, const std::string &key) {
    return equation(name, njl, njl_legs, key, {njl_projector});
  };
  const FunKit::Input input = load(theory + output_toml + with("F", "") + with("G", "routing_anchor = \"R\""));
  REQUIRE(input.equations.at(0).routing_anchor == "Rdot");
  REQUIRE(input.equations.at(1).routing_anchor == "R");

  REQUIRE_THROWS_WITH(load(theory + output_toml + with("F", "routing_anchor = \"dtR\"")),
                      ContainsSubstring("In equation 'F': the routing anchor 'dtR' is not an object type"));
  // Without contractions the equation is not routed
  REQUIRE_THROWS_WITH(load(theory + equation("F", njl, "", "routing_anchor = \"R\"", {})),
                      ContainsSubstring("In equation 'F': 'routing_anchor' needs contractions"));
  REQUIRE_THROWS_WITH(load(theory + output_toml + with("F", "") + "[routing]\nanchor = \"R\"\n"),
                      ContainsSubstring("Unknown key 'routing'"));
}
