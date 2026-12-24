#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "form.hpp"
#include "funkit.hpp"
#include "rules/equation.hpp"
#include "tensor/instantiate.hpp"
#include "theory/bound_basis.hpp"
#include "trace/projection.hpp"
#include "trace/scalar_value.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Complex = std::complex<double>;
using FunKit::PosIdx;
using FunKit::ScalarMatrix;
using FunKit::TensorSum;

namespace
{
  const FunKit::EvaluationPoint point{{{"Nc", 3.}, {"Nf", 2.}},
                                      {},
                                      {{"p1", {0.7, -0.3, 1.1, 0.4}},
                                       {"p2", {-0.2, 0.9, 0.5, 1.3}},
                                       {"p3", {0.6, 0.8, -0.7, 0.1}},
                                       {"p", {0.7, -0.3, 1.1, 0.4}},
                                       {"k", {0.6, 0.8, -0.7, 0.1}},
                                       {"r", {-0.2, 0.9, 0.5, 1.3}}}};

  void check_unit(const ScalarMatrix &A, const ScalarMatrix &B, const FunKit::ScalarPool &pool)
  {
    FunKit::ScalarEvaluator value(pool, point);
    for (std::size_t i = 0; i < A.size(); ++i)
      for (std::size_t j = 0; j < B[0].size(); ++j) {
        Complex sum = 0;
        double size = 1;
        for (std::size_t k = 0; k < B.size(); ++k) {
          const Complex part = value(A[i][k]) * value(B[k][j]);
          sum += part;
          size += std::abs(part);
        }
        INFO(i << ", " << j << ": " << sum);
        CHECK(std::abs(sum - (i == j ? 1. : 0.)) < 1e-10 * size);
      }
  }

  // An equation without its diagrams
  FunKit::EquationResult underived(const FunKit::Input &input, const FunKit::EquationSpec &equation)
  {
    FunKit::EquationResult result;
    result.spec = &equation;
    result.pool = input.setup.theory->pool;
    return result;
  }

  // Checks that C G has a 1 at the kept element that a row is for, and 0 else
  void check_rows(const ScalarMatrix &C, const ScalarMatrix &G, const FunKit::ContractSpec &contract,
                  const FunKit::ScalarPool &pool)
  {
    FunKit::ScalarEvaluator value(pool, point);
    REQUIRE(C.size() == contract.elements.size());
    for (std::size_t i = 0; i < C.size(); ++i) {
      REQUIRE(C[i].size() == contract.keep.size());
      for (std::size_t j = 0; j < contract.keep.size(); ++j) {
        Complex sum = 0;
        for (std::size_t k = 0; k < G.size(); ++k)
          sum += value(C[i][k]) * value(G[k][j]);
        CHECK(std::abs(sum - (contract.elements[i] == contract.keep[j] ? 1. : 0.)) < 1e-10);
      }
    }
  }

  // The text of a theory with the groups of a basis, and fields for its legs
  std::string theory_for(const FunKit::Basis &basis)
  {
    std::string toml = std::string("[spacetime]\nheat_bath = ") + (basis.heat_bath ? "true" : "false") + "\n";
    std::string quark = "\"Dirac\"";
    for (const FunKit::FormalGroup &group : basis.groups) {
      const std::string rank = group.rank                  ? std::to_string(*group.rank)
                               : group.explicit_components ? "3"
                               : group.name == "color"     ? "\"Nc\""
                                                           : "\"Nf\"";
      toml += "[groups." + group.name + "]\nalgebra = \"SU\"\nN = " + rank +
              (group.explicit_components ? "\nexplicit = true\n" : "\n");
      quark += ", \"fund(" + group.name + ")\"";
    }
    return "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml +
           "[[fields.commuting]]\nname = \"A\"\nindices = [\"Lorentz\", \"adj(color)\"]\n"
           "[[fields.grassmann]]\npair = [\"cb\", \"c\"]\nindices = [\"adj(color)\"]\n"
           "[[fields.grassmann]]\npair = [\"qb\", \"q\"]\nindices = [" +
           quark + "]\n";
  }

  // The Gram matrix of a basis: each leg of an element meets the vertex leg of its field's partner
  ScalarMatrix gram(const FunKit::Setup &setup, const FunKit::Basis &basis, FunKit::ScalarPool &pool)
  {
    std::vector<FunKit::FieldIdx> fields, partners;
    for (const FunKit::BasisLeg &leg : basis.legs) {
      fields.push_back(setup.field_to_idx(leg.field));
      partners.push_back(setup.partner_field(fields.back()));
    }
    std::map<std::string, std::string> groups;
    for (const FunKit::FormalGroup &group : basis.groups)
      groups[group.name] = group.name;
    const auto bound = bind_basis(basis, *setup.theory, fit_basis(basis, setup, fields, groups).groups, pool);

    // Binding of the basis legs to the places 0, 1, ...
    const auto binding = [&](const std::vector<std::size_t> &places) {
      const std::size_t n = places.size();
      FunKit::Binding result;
      for (std::size_t i = 1; i < n; ++i)
        result.momentum_names.push_back("p" + std::to_string(i));
      std::size_t label = 0;
      for (std::size_t r = 0; r < n; ++r) {
        FunKit::Momentum p;
        for (std::size_t i = 0; i + 1 < n; ++i)
          p.coefficients.push_back(places[r] == n - 1 ? -1 : places[r] == i ? 1 : 0);
        result.momenta.push_back(p);
        for (std::size_t i = 0; i < basis.legs[r].indices.size(); ++i, ++label)
          result.labels.push_back(
              {"i" + std::to_string(places[r]) + "x" + std::to_string(i), bound.elements[0].free[label].type});
      }
      return result;
    };
    std::vector<std::size_t> own, paired(fields.size());
    for (std::size_t r = 0; r < fields.size(); ++r) {
      own.push_back(r);
      auto occurrence = std::count(fields.begin(), fields.begin() + static_cast<std::ptrdiff_t>(r), fields[r]);
      for (std::size_t s = 0; s < fields.size(); ++s)
        if (fields[s] == partners[r] && occurrence-- == 0) paired[s] = r;
    }
    FunKit::FreshLabels fresh;
    std::vector<TensorSum> elements, vertices;
    for (const TensorSum &element : bound.elements) {
      elements.push_back(instantiate(element, binding(own), pool, fresh));
      vertices.push_back(instantiate(vertex_of(element, basis, fields, 0, setup, pool), binding(paired), pool, fresh));
    }
    ScalarMatrix matrix = FunKit::contraction_matrix(elements, vertices, *setup.theory, form(), pool);
    for (std::vector<FunKit::ScalarId> &row : matrix)
      row = FunKit::reduce_fractions(row, form(), pool);
    return matrix;
  }

  // Checks P_i V_j = delta_ij for the shipped bases with some number of legs, and returns the Gram matrices as text
  std::map<std::string, std::vector<std::vector<std::string>>> check_projectors(std::size_t legs)
  {
    std::map<std::string, std::vector<std::vector<std::string>>> grams;
    for (const auto &entry : std::filesystem::directory_iterator(std::filesystem::path(FUNKIT_DATA_DIR) / "bases")) {
      if (entry.path().extension() != ".toml") continue;
      const std::string name = entry.path().stem().string();
      INFO(name);
      const FunKit::Basis basis = FunKit::read_basis_file(entry.path().string());
      if (basis.legs.size() != legs) continue;
      const FunKit::Setup setup =
          std::get<0>(FunKit::parse(write_tmp("funkit_projection_test.toml", theory_for(basis))));
      FunKit::ScalarPool pool = setup.theory->pool;

      const ScalarMatrix G = gram(setup, basis, pool);
      REQUIRE(G.size() == basis.elements.size());
      const auto P = FunKit::inverse(G, form(), pool);
      REQUIRE(P);
      check_unit(*P, G, pool);
      for (const auto &row : G) {
        auto &texts = grams[name].emplace_back();
        for (const FunKit::ScalarId entry_ij : row)
          texts.push_back(pool.to_text(entry_ij));
      }
    }
    return grams;
  }
} // namespace

TEST_CASE("The shipped two-point bases have projectors", "[trace][projection]")
{
  const auto grams = check_projectors(2);
  REQUIRE(grams.size() == 6);
  // The elements have a factor 1/2, which the two orders of the vertex cancel in one of them
  REQUIRE(grams.at("AA") == std::vector<std::vector<std::string>>{{"-3/2 + 3 Nc^2/2", "0"}, {"0", "-1/2 + Nc^2/2"}});
}

TEST_CASE("The shipped three-point bases have projectors", "[trace][projection]")
{
  auto grams = check_projectors(3);
  REQUIRE(grams.size() == 10);
  const auto &G = grams.at("AAAOrtho");
  for (std::size_t i = 0; i < G.size(); ++i)
    for (std::size_t j = 0; j < G.size(); ++j)
      if (i != j) CHECK(G[i][j] == "0");
}

TEST_CASE("The shipped four-point bases have projectors", "[trace][projection]")
{
  REQUIRE(check_projectors(4).size() == 9);
}

TEST_CASE("The projectors of an equation", "[trace][projection]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "qcd-validation.toml");
  std::size_t projectors = 0;
  for (const FunKit::EquationSpec &equation : input.equations) {
    INFO(equation.name);
    FunKit::EquationResult result = underived(input, equation);
    for (PosIdx c = 0; c < equation.contracts.size(); ++c) {
      const FunKit::ContractSpec &contract = equation.contracts[c];
      if (contract.kind != FunKit::ContractSpec::Kind::Projector) continue;
      ++projectors;
      const ScalarMatrix gram = gram_matrix(input.setup, result, c, form());
      check_rows(projector_coefficients(result, c, gram, form()), gram, contract, result.pool);
    }
    if (equation.name == "ZA") {
      // The vertex at superindices 102, 101 meets the same one at 101, 102
      const ScalarMatrix gram = gram_matrix(input.setup, result, 1, form());
      REQUIRE(result.pool.to_text(gram[0][0]) == "-3 + 3 Nc^2");
      REQUIRE_THROWS_WITH(gram_matrix(input.setup, result, 2, form()), ContainsSubstring("has no basis"));
      REQUIRE_THROWS_WITH(projector_coefficients(result, 1, gram, form()), ContainsSubstring("no projector"));
    }
  }
  REQUIRE(projectors == input.equations.size());
}

TEST_CASE("Projectors onto some elements of an overcomplete basis", "[trace][projection]")
{
  const auto input = FunKit::read_input(write_tmp("funkit_projection_dependent.toml", R"toml(
[output]
dir = "out"
formats = ["wl"]
[[fields.commuting]]
name = "A"
indices = ["Lorentz"]
[basis.B]
fields = ["A", "A"]
legs = [
  { momentum = "p1", indices = ["mu"], types = ["Lorentz"] },
  { momentum = "p2", indices = ["nu"], types = ["Lorentz"] },
]
momentum_conservation = { p2 = "-p1" }
elements = ["transProj[p1, mu, nu]", "delta[mu, nu]", "longProj[p1, mu, nu]"]
[[equation]]
name = "E"
terms = [[
  { type = "FDOp", legs = [["A", 101]] },
  { type = "FDOp", legs = [["A", 102]] },
  { type = "Propagator", legs = [["A", 1], ["A", -1]] }
]]
legs = [{ superindex = 101, momentum = "p", Lorentz = "mu" }, { superindex = 102, momentum = "-p", Lorentz = "nu" }]
[[equation.contract]]
name = "all"
projector = "B"
on = [101, 102]
elements = [1]
[[equation.contract]]
name = "some"
projector = "B"
on = [101, 102]
elements = [2]
keep = [1, 2]
)toml"));
  const FunKit::EquationSpec &equation = input.equations.at(0);
  FunKit::EquationResult result = underived(input, equation);
  REQUIRE_THROWS_WITH(projector_coefficients(result, 0, gram_matrix(input.setup, result, 0, form()), form()),
                      ContainsSubstring("The contraction 'all' of equation 'E'") &&
                          ContainsSubstring("linearly dependent"));
  const ScalarMatrix gram = gram_matrix(input.setup, result, 1, form());
  const ScalarMatrix C = projector_coefficients(result, 1, gram, form());
  REQUIRE(C.size() == 1);
  check_rows(C, gram, equation.contracts[1], result.pool);
  // delta - transProj is longitudinal; the two orders of the vertex give a factor 2
  REQUIRE(result.pool.to_text(C[0][0]) == "-1/2");
  REQUIRE(result.pool.to_text(C[0][1]) == "1/2");
}

TEST_CASE("The Gram matrix of a tensor with six legs", "[trace][projection]")
{
  // At general momenta, its only entry has 15 independent products of momenta. It has to be simplified only where the
  // momenta are known
  const auto input = FunKit::read_input(write_tmp("funkit_projection_six_legs.toml", R"toml(
[output]
dir = "out"
formats = ["wl"]
[groups.color]
algebra = "SU"
N = "Nc"
[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(color)"]
[basis.Pairs]
fields = ["A", "A", "A", "A", "A", "A"]
groups = { color = "SU" }
legs = [
  { momentum = "p1", indices = ["v1", "a1"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p2", indices = ["v2", "a2"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p3", indices = ["v3", "a3"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p4", indices = ["v4", "a4"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p5", indices = ["v5", "a5"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p6", indices = ["v6", "a6"], types = ["Lorentz", "adj(color)"] },
]
vertex_basis = true
elements = [
  """delta[color, a5, a6] delta[v5, v6] sp[p5, p6]/symPoint[p1, p2, p3, p4, p5, p6]^2 (
   delta[color, a1, a2] transProj[p1 - p2, v1, v2] delta[color, a3, a4] transProj[p3 - p4, v3, v4]
   + delta[color, a1, a3] transProj[p1 - p3, v1, v3] delta[color, a2, a4] transProj[p2 - p4, v2, v4]
   + delta[color, a1, a4] transProj[p1 - p4, v1, v4] delta[color, a2, a3] transProj[p2 - p3, v2, v3])""",
]
[[equation]]
name = "E"
terms = [[
  { type = "FDOp", legs = [["A", 101]] },
  { type = "FDOp", legs = [["A", 102]] },
  { type = "FDOp", legs = [["A", 103]] },
  { type = "FDOp", legs = [["A", 104]] },
  { type = "FDOp", legs = [["A", 105]] },
  { type = "FDOp", legs = [["A", 106]] },
  { type = "Propagator", legs = [["A", 1], ["A", -1]] }
]]
legs = [
  { superindex = 101, momentum = "p1", Lorentz = "m1", color = "b1" },
  { superindex = 102, momentum = "p2", Lorentz = "m2", color = "b2" },
  { superindex = 103, momentum = "p3", Lorentz = "m3", color = "b3" },
  { superindex = 104, momentum = "p4", Lorentz = "m4", color = "b4" },
  { superindex = 105, momentum = "p5", Lorentz = "m5", color = "b5" },
  { superindex = 106, momentum = "-p1 - p2 - p3 - p4 - p5", Lorentz = "m6", color = "b6" },
]
[[equation.contract]]
name = "proj"
projector = "Pairs"
on = [101, 102, 103, 104, 105, 106]
elements = "all"
)toml"));
  FunKit::EquationResult result = underived(input, input.equations.at(0));
  const ScalarMatrix gram = gram_matrix(input.setup, result, 0, form());
  REQUIRE(gram.size() == 1);
  // Orthogonal vectors e and their mirror images h = e - 2/3 (e1 + e2 + e3): the momenta e1, h1, e2, h2, e3, h3
  const FunKit::EvaluationPoint mirrored{{{"Nc", 3.}},
                                         {},
                                         {{"p1", {1, 0, 0, 0}},
                                          {"p2", {1 / 3., -2 / 3., -2 / 3., 0}},
                                          {"p3", {0, 1, 0, 0}},
                                          {"p4", {-2 / 3., 1 / 3., -2 / 3., 0}},
                                          {"p5", {0, 0, 1, 0}}}};
  // The products of the pairings of the first four legs are 9 with themselves, and 2, 54/25 and 59/25 with each other
  const double N = 8, expected = 4 * N / 9 * (27 * N * N + 2 * (2 + 54 / 25. + 59 / 25.) * N);
  const Complex value = FunKit::ScalarEvaluator(result.pool, mirrored)(gram[0][0]);
  CHECK(std::abs(value - expected) < 1e-10 * expected);
}
