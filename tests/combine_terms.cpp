#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "form.hpp"
#include "trace/combine_terms.hpp"
#include "trace/group_factors.hpp"

using Catch::Matchers::ContainsSubstring;

namespace
{
  std::vector<FunKit::ScalarId> group_factors(const std::vector<ClosedTerm> &terms, Fixture &f)
  {
    return FunKit::group_factors(terms, *f.setup.theory, form(), f.pool);
  }

  // The classical four-gluon vertex with the legs (index, colour)
  using Leg = std::pair<std::string, std::string>;
  TensorSum four_gluons(Fixture &f, const Leg &a, const Leg &b, const Leg &c, const Leg &d)
  {
    const auto structure = [](const Leg &w, const Leg &x, const Leg &y, const Leg &z) {
      return "f[" + w.second + ", " + x.second + ", X] f[" + y.second + ", " + z.second + ", X] (delta[" + w.first +
             ", " + y.first + "] delta[" + x.first + ", " + z.first + "] - delta[" + w.first + ", " + z.first +
             "] delta[" + x.first + ", " + y.first + "])";
    };
    return f.sum("c (" + structure(a, b, c, d) + " + " + structure(a, c, b, d) + " + " + structure(a, d, b, c) + ")",
                 {a.first, b.first, c.first, d.first, a.second, b.second, c.second, d.second});
  }

  // Combines the terms, checks that the value stays, and returns how many there were
  std::size_t combine(std::vector<ClosedTerm> &terms, const std::vector<FunKit::ScalarId> &factors, Fixture &f)
  {
    std::vector<ClosedTerm> multiplied = terms;
    for (std::size_t t = 0; t < terms.size(); ++t)
      multiplied[t].coefficient = f.pool.mul(terms[t].coefficient, factors[t]);
    const Complex before = f.value(multiplied);
    const std::size_t count = terms.size();
    FunKit::combine(terms, factors, f.pool);
    const Complex after = f.value(terms);
    INFO(before << " became " << after << " in\n" << f.text(terms));
    REQUIRE(std::abs(after - before) < 1e-10 * (1 + std::abs(before)));
    for (const ClosedTerm &term : terms)
      for (const FunKit::TensorTerm &group : term.groups)
        REQUIRE(group.factors.empty());
    return count;
  }
} // namespace

TEST_CASE("Terms with one varying factor become one", "[trace][combine_terms]")
{
  Fixture f;
  // The tadpole: three colour structures, one of which vanishes
  auto terms = f.close(
      {four_gluons(f, {"mu", "A1"}, {"nu", "A2"}, {"x", "A3"}, {"y", "A4"}),
       f.sum("a transProj[l1, x, y] delta[A3, A4] + b longProj[l1, x, y] delta[A3, A4]", {"x", "y", "A3", "A4"}),
       f.sum("transProj[p, mu, nu] delta[A1, A2]", {"mu", "nu", "A1", "A2"})});
  const auto factors = group_factors(terms, f);
  REQUIRE(combine(terms, factors, f) == 3);
  REQUIRE(terms.size() == 1);
  REQUIRE(terms[0].lorentz_dirac.size() == 3);
}

TEST_CASE("Two four-gluon vertices become two products", "[trace][combine_terms]")
{
  Fixture f;
  const auto line = [&](const std::string &p, const Leg &a, const Leg &b) {
    return f.sum("transProj[" + p + ", " + a.first + ", " + b.first + "] delta[" + a.second + ", " + b.second + "]",
                 {a.first, b.first, a.second, b.second});
  };
  const Leg m1{"m1", "A1"}, m2{"m2", "A2"}, m3{"m3", "A3"}, m4{"m4", "A4"};
  const Leg x1{"x1", "A5"}, x2{"x2", "A6"}, y1{"y1", "A7"}, y2{"y2", "A8"};
  const std::vector<TensorSum> loop{four_gluons(f, m1, m2, x1, x2), line("l1", x1, y1), line("p - l1", x2, y2),
                                    four_gluons(f, m3, m4, y1, y2)};
  // With one colour structure outside
  std::vector<TensorSum> diagram = loop;
  diagram.push_back(f.sum("f[A1, A3, X] f[A2, A4, X]", {"A1", "A2", "A3", "A4"}));
  diagram.push_back(
      f.sum("vec[p, m1] vec[q, m2] (a delta[m3, m4] + vec[q, m3] vec[l1, m4])", {"m1", "m2", "m3", "m4"}));
  auto terms = f.close(diagram);
  REQUIRE(combine(terms, group_factors(terms, f), f) == 9);
  REQUIRE(terms.size() == 2);
}

TEST_CASE("Only what fits is combined", "[trace][combine_terms]")
{
  Fixture f;
  const auto number = [&](int n) { return f.pool.number(n); };
  const TensorSum rest = f.sum("vec[l1, mu]", {"mu"});
  const auto closed = [&](const std::vector<std::vector<TensorSum>> &products) {
    std::vector<ClosedTerm> terms;
    for (const auto &product : products)
      for (const ClosedTerm &term : f.close(product))
        terms.push_back(term);
    return terms;
  };
  const TensorSum p = f.sum("vec[p, mu]", {"mu"}), q = f.sum("vec[q, mu]", {"mu"}), ap = f.sum("a vec[p, mu]", {"mu"});

  auto terms = closed({{p, rest}, {q, rest}});
  combine(terms, {number(2), number(-3)}, f);
  REQUIRE(f.text(terms) == "2 | Lorentz, Dirac: (vec[p, mu] - 3/2 vec[q, mu]) (vec[l1, mu])");

  // Terms that vanish or cancel
  terms = closed({{p, rest}, {q, rest}});
  combine(terms, {number(0), number(1)}, f);
  REQUIRE(f.text(terms) == "1 | Lorentz, Dirac: (vec[q, mu]) (vec[l1, mu])");
  terms = closed({{p, rest}, {p, rest}});
  combine(terms, {number(1), number(-1)}, f);
  REQUIRE(terms.empty());

  // Scalars that differ by more than a number stay outside; polynomials in N that differ by one do not
  const auto Nc = f.pool.symbol("Nc"), one = number(1), poly = f.pool.add(f.pool.mul(Nc, Nc), number(-1)),
             minus = f.pool.add(one, f.pool.mul({number(-1), Nc, Nc}));
  terms = closed({{p, rest}, {q, rest}});
  combine(terms, {Nc, one}, f);
  REQUIRE(terms.size() == 2);
  terms = closed({{p, rest}, {q, rest}});
  combine(terms, {poly, minus}, f);
  REQUIRE(f.text(terms) == "-1 + Nc^2 | Lorentz, Dirac: (vec[p, mu] - vec[q, mu]) (vec[l1, mu])");
  terms = closed({{p, rest}, {ap, rest}});
  combine(terms, {one, one}, f);
  REQUIRE(f.text(terms) ==
          "1 | Lorentz, Dirac: (vec[p, mu]) (vec[l1, mu])\na | Lorentz, Dirac: (vec[p, mu]) (vec[l1, mu])");

  // Different connections of the spinor indices
  const auto four = [&](const std::string &text) { return f.sum(text, {"d1", "d2", "d3", "d4"}); };
  const TensorSum in = f.sum("slash[p, d1, d2]", {"d1", "d2"}), out = f.sum("slash[q, d3, d4]", {"d3", "d4"});
  terms = closed({{four("delta[d1, d2] delta[d3, d4]"), in, out}, {four("delta[d1, d4] delta[d3, d2]"), in, out}});
  REQUIRE(combine(terms, {one, one}, f) == 2);
  REQUIRE(terms.size() == 2);

  REQUIRE_THROWS_WITH(FunKit::combine(terms, std::vector{one}, f.pool), ContainsSubstring("one group factor per term"));
  terms.clear();
  FunKit::combine(terms, {}, f.pool);
  REQUIRE(terms.empty());
}
