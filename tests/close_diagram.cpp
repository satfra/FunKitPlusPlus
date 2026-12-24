#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "form.hpp"
#include "funkit.hpp"
#include "rules/equation.hpp"
#include "trace/close_diagram.hpp"
#include "trace/projection.hpp"
#include "trace/spinor_loops.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::ClosedTerm;
using FunKit::PosIdx;
using FunKit::TensorSum;

namespace
{
  // A derived equation of an input file
  struct Fixture {
    FunKit::Input input;
    FunKit::EquationResult result;
    std::optional<FunKit::Propagators> propagators; // made at the first use

    Fixture(const std::string &file, const std::string &equation) : input(FunKit::read_input(file))
    {
      const auto spec = std::ranges::find(input.equations, equation, &FunKit::EquationSpec::name);
      REQUIRE(spec != input.equations.end());
      result = FunKit::derive(input.setup, *spec);
    }
    Fixture(const Fixture &) = delete;

    const FunKit::Theory &theory() const { return *input.setup.theory; }
    std::vector<TensorSum> tensors(PosIdx contraction)
    {
      return FunKit::contraction_tensors(input.setup, result, contraction);
    }
    std::vector<ClosedTerm> close(std::size_t diagram, const TensorSum &tensor)
    {
      if (!propagators) propagators.emplace(result.diagrams, theory(), form(), result.pool);
      return FunKit::close(result.diagrams.at(diagram), std::span(&tensor, 1), *propagators, theory(), result.pool);
    }
    std::string text(const TensorSum &sum) const { return FunKit::to_text(sum, result.pool, theory()); }
  };

  const std::string flows = BOILERPLATE_DIR + "qcd-flows.toml";
  const std::string qcd = BOILERPLATE_DIR + "qcd-validation.toml";
} // namespace

TEST_CASE("The tensors of a contraction are placed on the equation's legs", "[trace][close_diagram]")
{
  Fixture za(flows, "ZA");
  // Basis leg 1 sits on superindex 102: -p; nu, b
  REQUIRE(za.tensors(0).size() == 1);
  REQUIRE(za.text(za.tensors(0)[0]) == "transProj[-p, nu, mu] delta[colour, b, a]");
  // A vertex is summed over the orders of its legs
  REQUIRE(za.text(za.tensors(1)[0]) ==
          "transProj[-p, nu, mu] delta[colour, b, a] + transProj[p, mu, nu] delta[colour, a, b]");
  REQUIRE(za.text(za.tensors(2)[0]) == "delta[mu, nu] delta[colour, a, b]");
  REQUIRE_THROWS_WITH(za.tensors(3), ContainsSubstring("'full' of equation 'ZA' leaves the indices open"));

  // A projector gives all kept elements, not only the wanted one
  Fixture zq(flows, "Zq");
  REQUIRE(zq.tensors(0).size() == 2);
  REQUIRE(zq.text(zq.tensors(0)[0]) == "delta[j, i] delta[colour, y, x]");
  REQUIRE(zq.text(zq.tensors(0)[1]) == "I slash[-k, j, i] delta[colour, y, x]");
}

TEST_CASE("A quark loop closes into one term with one trace", "[trace][close_diagram]")
{
  Fixture f(flows, "ZA");
  const TensorSum projector = f.tensors(0)[0];
  std::vector<std::size_t> slots; // of each loop
  for (std::size_t d = 0; d < f.result.diagrams.size(); ++d) {
    const std::vector<ClosedTerm> terms = f.close(d, projector);
    REQUIRE(terms.size() == 1);
    for (const FunKit::SpinorLoop &loop : FunKit::spinor_loops(terms[0])) {
      slots.push_back(loop.size());
      for (const FunKit::SpinorSlot &slot : loop) {
        const TensorSum &sum = terms[0].lorentz_dirac[slot.sum];
        for (const FunKit::TensorTerm &term : sum.terms)
          for (const FunKit::SpinorMatrix &matrix : FunKit::spinor_chain(sum, term, slot.in).matrices)
            REQUIRE_FALSE(matrix.transposed);
      }
    }
  }
  // The gluon loop has none; a quark loop has three propagators, two vertices and the regulator
  REQUIRE(slots == std::vector<std::size_t>{6, 6});
}

TEST_CASE("The coefficient of a diagram is kept", "[trace][close_diagram]")
{
  Fixture f(flows, "ZA");
  const TensorSum projector = f.tensors(0)[0];
  const ClosedTerm before = f.close(0, projector).at(0);
  f.result.diagrams[0].coefficient = f.result.diagrams[0].coefficient * FunKit::Rational(-3);
  const ClosedTerm after = f.close(0, projector).at(0);
  REQUIRE(after.coefficient == f.result.pool.mul(f.result.pool.number(-3), before.coefficient));
}

TEST_CASE("Only the four-gluon tadpole is split", "[trace][close_diagram]")
{
  Fixture f(qcd, "ZA");
  const TensorSum projector = f.tensors(0)[0];
  std::vector<std::size_t> counts;
  for (std::size_t d = 0; d < f.result.diagrams.size(); ++d)
    counts.push_back(f.close(d, projector).size());
  std::ranges::sort(counts);
  REQUIRE(counts.back() == 3);
  REQUIRE(std::ranges::count(counts, 1) == std::ssize(counts) - 1);
}

TEST_CASE("Every flow of QCD closes", "[trace][close_diagram]")
{
  for (const std::string name : {"ZA", "Zc", "Zq", "ZAqbq", "ZAcbc"}) {
    Fixture f(qcd, name);
    for (PosIdx c = 0; c < f.result.spec->contracts.size(); ++c) {
      if (f.result.spec->contracts[c].kind == FunKit::ContractSpec::Kind::None) continue;
      for (const TensorSum &tensor : f.tensors(c))
        for (std::size_t d = 0; d < f.result.diagrams.size(); ++d)
          for (const ClosedTerm &term : f.close(d, tensor)) {
            // Each sum with Dirac indices is in a loop
            std::size_t slots = 0, matrices = 0;
            for (const FunKit::SpinorLoop &loop : FunKit::spinor_loops(term))
              slots += loop.size();
            for (const TensorSum &sum : term.lorentz_dirac)
              matrices += std::ranges::any_of(
                  sum.free, [](const FunKit::Label &label) { return label.type.space == FunKit::IndexSpace::Dirac; });
            REQUIRE(slots == matrices);
          }
    }
  }
}

TEST_CASE("A tensor that does not fit the open legs is an error", "[trace][close_diagram]")
{
  Fixture f(flows, "ZA");
  TensorSum tensor = f.tensors(0)[0];
  tensor.free.at(0).name = "sigma";
  REQUIRE_THROWS_AS(f.close(0, tensor), FunKit::InputError);
  tensor = f.tensors(0)[0];
  tensor.momenta = {"q"};
  REQUIRE_THROWS_WITH(f.close(0, tensor), ContainsSubstring("other momentum names"));
}
