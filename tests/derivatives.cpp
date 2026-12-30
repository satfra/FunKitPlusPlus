#include <catch2/catch_test_macros.hpp>
#include <map>

#include "funkit.hpp"

TEST_CASE("2-point scalar test", "[2-point][scalar][derivative]")
{
  // Parse the scalar setup
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");

  // Pre-pend the derivative operators to the first term of the FEq
  FunKit::FTerm &derivative_term = feq[0];
  FunKit::Object fdop1 = {FunKit::ObjectType::FDOp, {{setup.field_to_idx("phi"), 3}}};
  FunKit::Object fdop2 = {FunKit::ObjectType::FDOp, {{setup.field_to_idx("phi"), 4}}};
  derivative_term.insert(derivative_term.begin(), fdop2);
  derivative_term.insert(derivative_term.begin(), fdop1);

  // Compute the derivatives
  FunKit::FEq derivative_feq = FunKit::resolve_derivatives(setup, feq);

  // In general, this generates 2 polarization diagrams and 1 tadpole diagram.
  REQUIRE(derivative_feq.size() == 3);
}

TEST_CASE("propagator derivative picks indices that are fresh in magnitude", "[derivative][indices]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");
  const auto phi = setup.field_to_idx("phi");

  // A term in which the largest index name, 5, occurs only as a *lower* index —
  // exactly what an earlier derivative leaves behind (d/dphi^f Phi^b -> gamma_f^b
  // puts the derivative label f on a lower leg). The two fresh indices of the
  // propagator derivative must not reuse 4 or 5.
  FunKit::FTerm term;
  term.push_back({FunKit::ObjectType::FDOp, {{phi, 3}}});
  term.push_back({FunKit::ObjectType::Propagator, {{phi, 1}, {phi, 2}}});
  term.push_back({FunKit::ObjectType::gamma, {{phi, -4}, {phi, -5}}});

  const FunKit::FTerm result = FunKit::functionalD(setup, term, 0);
  REQUIRE_FALSE(result.empty());

  // No index name may occur more than twice: one upper, one lower. The symbolic
  // sign factors are not contractions — their legs only reference indices carried
  // elsewhere — so they are excluded from the tally, as in prune/canonicalize.
  std::map<FunKit::Idx, int> counts;
  for (const auto &obj : result) {
    if (obj.type == FunKit::ObjectType::FMinus || obj.type == FunKit::ObjectType::SymmFactor) continue;
    for (const auto &leg : obj.legs)
      ++counts[std::abs(leg.second)];
  }
  for (const auto &[name, count] : counts)
    REQUIRE(count <= 2);

  // Concretely: the fresh pair must sit above the existing name 5, not on it.
  REQUIRE(counts.count(4) == 1); // still just the gamma leg
  REQUIRE(counts[4] == 1);
  REQUIRE(counts[5] == 1);
}

// An exception must not leave an OpenMP region, which would end the program
TEST_CASE("An error in a parallel derivative can be caught", "[derivative][parallel]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");
  const auto phi = setup.field_to_idx("phi");
  FunKit::FTerm lower_propagator;
  lower_propagator.push_back({FunKit::ObjectType::FDOp, {{phi, 3}}});
  lower_propagator.push_back({FunKit::ObjectType::Propagator, {{phi, -1}, {phi, 2}}});
  FunKit::FEq equation(2 * FunKit::FUNKIT_OMP_MIN, lower_propagator);
  REQUIRE_THROWS_AS(FunKit::resolve_derivatives(setup, equation), FunKit::Exc::UpperIndex);
}

TEST_CASE("Derivative of a field with a lower index", "[derivative][indices]")
{
  // phi_1 phi^1 -> gamma_{31} phi^1 + phi_1 gamma_3^1 = 2 phi_3
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");
  const auto phi = setup.field_to_idx("phi");
  FunKit::FTerm term;
  term.push_back({FunKit::ObjectType::FDOp, {{phi, 3}}});
  term.push_back({FunKit::ObjectType::Field, {{phi, -1}}});
  term.push_back({FunKit::ObjectType::Field, {{phi, 1}}});

  FunKit::FEq result = FunKit::resolve_fdop(setup, term);
  FunKit::prune(setup, result);
  REQUIRE(result.size() == 2);
  for (const auto &derivative : result) {
    REQUIRE(derivative.value == 1);
    REQUIRE(derivative.size() == 1);
    REQUIRE(derivative[0].type == FunKit::ObjectType::Field);
    REQUIRE(derivative[0].legs[0] == FunKit::LegT{phi, -3});
  }
}

TEST_CASE("Derivative of a lower field with a partner is an input error", "[derivative][indices]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "yukawa.toml");
  const auto psi = setup.field_to_idx("psi");
  const auto psibar = setup.field_to_idx("psibar");
  for (const auto derivative : {psi, psibar}) {
    FunKit::FTerm term;
    term.push_back({FunKit::ObjectType::FDOp, {{derivative, 3}}});
    term.push_back({FunKit::ObjectType::Field, {{psibar, 1}}});
    term.push_back({FunKit::ObjectType::Field, {{psi, -1}}});
    REQUIRE_THROWS_AS(FunKit::resolve_fdop(setup, term), FunKit::InputError);
  }
}

TEST_CASE("Derivatives of a metric contracted with fields", "[derivative][indices]")
{
  // d/dpsi^4 d/dpsibar^3 of gamma_{12} psibar^1 psi^2, compared with the same derivatives of Rdot_{12} psibar^1 psi^2,
  // for both leg orders of the metric
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "yukawa.toml");
  const auto psi = setup.field_to_idx("psi");
  const auto psibar = setup.field_to_idx("psibar");
  const auto rdot = setup.type_to_idx("Rdot");

  const auto differentiate = [&](FunKit::Object tensor) {
    FunKit::FTerm term;
    term.push_back({FunKit::ObjectType::FDOp, {{psi, 4}}});
    term.push_back({FunKit::ObjectType::FDOp, {{psibar, 3}}});
    term.push_back(std::move(tensor));
    term.push_back({FunKit::ObjectType::Field, {{psibar, 1}}});
    term.push_back({FunKit::ObjectType::Field, {{psi, 2}}});
    FunKit::FEq result;
    result.push_back(term);
    FunKit::resolve_derivatives(setup, result);
    FunKit::prune(setup, result);
    REQUIRE(result.size() == 1);
    REQUIRE(result[0].size() == 1);
    const auto &legs = result[0][0].legs;
    return result[0].value * FunKit::Rational(setup.gamma(legs[0], legs[1]));
  };

  for (const std::vector<FunKit::LegT> &legs :
       {std::vector<FunKit::LegT>{{psibar, -1}, {psi, -2}}, {{psi, -2}, {psibar, -1}}}) {
    const auto reference = differentiate({rdot, {legs[0], legs[1]}});
    REQUIRE_FALSE(reference == FunKit::Rational(0));
    REQUIRE(differentiate({FunKit::ObjectType::gamma, {legs[0], legs[1]}}) == reference);
  }
}
