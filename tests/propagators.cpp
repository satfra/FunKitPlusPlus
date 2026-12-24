#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "form.hpp"
#include "trace/propagators.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::PropagatorRef;
using FunKit::Rule;

namespace
{
  // A two-point function sum_k d_k tau_k with the labels 1 and 2, where tau_k is written with the momenta p1 and p2
  struct TwoPoint : Fixture {
    FunKit::Basis basis;
    Rule rule;
    std::vector<FunKit::ScalarId> dressings;
    char type; // of the labels: d for Dirac, m for Lorentz

    TwoPoint(char type, const std::vector<std::pair<std::string, std::string>> &terms) : type(type)
    {
      basis.name = "Gamma";
      rule.basis = &basis;
      rule.inverse = true;
      rule.leg_labels = {{0}, {1}};
      const FunKit::IndexKey index{type == 'd' ? IndexSpace::Dirac : IndexSpace::Lorentz};
      for (const auto &[tensor, dressing] : terms) {
        FunKit::ElaborationContext context{{"p1", "p2"}, {{"l1", index}, {"l2", index}}};
        rule.terms.push_back(
            {0, FunKit::Elaborator(*setup.theory, std::move(context), pool).tensor(FunKit::parse_expr(tensor)), {}});
        dressings.push_back(
            FunKit::Elaborator(*setup.theory, {{"p", "l1", "q"}, {}}, pool).scalar(FunKit::parse_expr(dressing)));
      }
    }
    TwoPoint(const TwoPoint &) = delete;

    TensorSum propagator(const FunKit::Momentum &p, const std::string &i, const std::string &j)
    {
      const FunKit::IndexKey index = rule.terms[0].tensor.free[0].type;
      const PropagatorRef ref{&rule, dressings, p, {{i, index}, {j, index}}};
      FunKit::InsertedDiagram diagram;
      diagram.factors.emplace_back(ref);
      const FunKit::Propagators propagators(std::vector{diagram}, *setup.theory, form(), pool);
      return propagators(ref, {"p", "l1", "q"}, pool);
    }

    // Checks that P Gamma at the momentum p - l1 is `unit` between any two indices; `gamma` is Gamma written there
    void check(const std::string &gamma, const std::string &unit)
    {
      const std::string i = {type, '1'}, j = {type, '2'}, k = {type, '3'};
      const TensorSum P = propagator({{1, -1, 0}}, i, j);
      INFO(FunKit::to_text(P, pool, *setup.theory));
      for (const std::string &text : matrices(k, i)) {
        const TensorSum matrix = sum(text, {k, i});
        const Complex expected = value(close({sum(unit, {i, k}), matrix}));
        CHECK(std::abs(value(close({P, sum(gamma, {j, k}), matrix})) - expected) < 1e-11);
      }
    }

  private:
    // 16 linearly independent matrices from the index i to j
    std::vector<std::string> matrices(const std::string &i, const std::string &j) const
    {
      const std::array<std::string, 3> momenta{"p", "l1", "q"};
      std::vector<std::string> result;
      if (type != 'd') {
        const auto vector = [&](int a, const std::string &mu) {
          return a == 0 ? "delta[0, " + mu + "]" : "vec[" + momenta[a - 1] + ", " + mu + "]";
        };
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b)
            result.push_back(vector(a, i) + " " + vector(b, j));
        return result;
      }
      const auto slash = [&](int a, const std::string &from, const std::string &to) {
        const std::string indices = ", " + from + ", " + to + "]";
        return a == 0 ? "gamma[0" + indices : "slash[" + momenta[a - 1] + indices;
      };
      result = {"delta[" + i + ", " + j + "]", "gamma5[" + i + ", " + j + "]"};
      for (int a = 0; a < 4; ++a) {
        result.push_back(slash(a, i, j));
        result.push_back(slash(a, i, "d9") + " gamma5[d9, " + j + "]");
        for (int b = 0; b < a; ++b)
          result.push_back(slash(a, i, "d9") + " " + slash(b, "d9", j));
      }
      return result;
    }
  };
} // namespace

TEST_CASE("The propagator of a gluon", "[trace][propagators]")
{
  TwoPoint f('m', {{"transProj[p1, l1, l2]", "a sp[p, p]"}, {"longProj[p1, l1, l2]", "b"}});
  f.check("a sp[p, p] transProj[p - l1, m2, m3] + b longProj[p - l1, m2, m3]", "delta[m1, m3]");
  REQUIRE(FunKit::to_text(f.propagator({{0, 0, 1}}, "m1", "m2"), f.pool, *f.setup.theory) ==
          "(a sp[p, p])^-1 transProj[q, m1, m2] + b^-1 longProj[q, m1, m2]");
}

TEST_CASE("A gluon with only a transverse part has a transverse propagator", "[trace][propagators]")
{
  TwoPoint f('m', {{"transProj[p1, l1, l2]", "a"}});
  f.check("a transProj[p - l1, m2, m3]", "transProj[p - l1, m1, m3]");
}

TEST_CASE("The propagator of a quark", "[trace][propagators]")
{
  TwoPoint f('d', {{"I slash[p1, l1, l2]", "a"}, {"delta[l1, l2]", "b"}});
  f.check("I a slash[p - l1, d2, d3] + b delta[d2, d3]", "delta[d1, d3]");
  REQUIRE(FunKit::to_text(f.propagator({{0, 0, 1}}, "d1", "d2"), f.pool, *f.setup.theory) ==
          "-(I a/(b^2 + a^2 sp[q, q]) slash[q, d1, d2]) + b/(b^2 + a^2 sp[q, q]) delta[d1, d2]");
}

TEST_CASE("A massless quark needs only its kinetic term", "[trace][propagators]")
{
  TwoPoint f('d', {{"I slash[p1, l1, l2]", "a"}});
  f.check("I a slash[p - l1, d2, d3]", "delta[d1, d3]");
}

TEST_CASE("Propagators with a heat bath", "[trace][propagators]")
{
  TwoPoint gluon(
      'm',
      {{"transProjMagnetic[p1, l1, l2]", "a"}, {"transProjElectric[p1, l1, l2]", "b"}, {"longProj[p1, l1, l2]", "c"}});
  gluon.check("a transProjMagnetic[p - l1, m2, m3] + b transProjElectric[p - l1, m2, m3] + c longProj[p - l1, m2, m3]",
              "delta[m1, m3]");
  TwoPoint quark('d', {{"I vec[p1, 0] gamma[0, l1, l2]", "a"}, {"I slashs[p1, l1, l2]", "b"}, {"delta[l1, l2]", "c"}});
  REQUIRE(FunKit::to_text(quark.propagator({{0, 0, 1}}, "d1", "d2"), quark.pool, *quark.setup.theory) ==
          "-(I a/(c^2 + b^2 sps[q, q] + a^2 vec[q, 0]^2) vec[q, 0] gamma[0, d1, d2]) - I b/(c^2 + b^2 sps[q, q] + a^2 "
          "vec[q, 0]^2) slashs[q, d1, d2] + c/(c^2 + b^2 sps[q, q] + a^2 vec[q, 0]^2) delta[d1, d2]");
  quark.check("I a vec[p - l1, 0] gamma[0, d2, d3] + I b slashs[p - l1, d2, d3] + c delta[d2, d3]", "delta[d1, d3]");
}

TEST_CASE("An inverse that needs other elements", "[trace][propagators]")
{
  // The inverse of delta + I slash is not proportional to it
  TwoPoint sum('d', {{"I slash[p1, l1, l2] + delta[l1, l2]", "a"}});
  REQUIRE_THROWS_WITH(sum.propagator({{1, 0, 0}}, "d1", "d2"),
                      ContainsSubstring("basis 'Gamma'") && ContainsSubstring("has no inverse"));
  // An element with the dressing 0 is part of the propagator only
  TwoPoint f('d', {{"I slash[p1, l1, l2] + delta[l1, l2]", "a"}, {"delta[l1, l2]", "0"}});
  f.check("I a slash[p - l1, d2, d3] + a delta[d2, d3]", "delta[d1, d3]");
}
