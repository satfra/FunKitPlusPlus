#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "trace/trace_table.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::TraceTable;

namespace
{
  using Products = std::vector<std::vector<TensorSum>>;

  // Adds a sum of products to a table and checks its value; returns its coefficients and traces, e.g. "2 #0 + a #1"
  std::string add(TraceTable &table, const Products &products, Fixture &f)
  {
    std::vector<ClosedTerm> terms;
    for (const auto &product : products)
      for (const ClosedTerm &term : f.close(product))
        terms.push_back(term);
    const Complex before = f.value(terms);
    const auto used = table.add(terms, f.pool);
    Complex after = 0;
    std::string text;
    for (const auto &[coefficient, trace, real_part] : used) {
      REQUIRE_FALSE(real_part);
      REQUIRE(f.pool.to_text(table.traces().at(trace).coefficient) == "1");
      after += f.scalar(coefficient) * f.value({table.traces().at(trace)});
      text += (text.empty() ? "" : " + ") + f.pool.to_text(coefficient) + " #" + std::to_string(trace);
    }
    INFO(text);
    REQUIRE(std::abs(after - before) < 1e-10 * (1 + std::abs(before)));
    return text;
  }
} // namespace

TEST_CASE("Equal traces are found", "[trace][trace_table]")
{
  Fixture f;
  TraceTable table;
  const std::vector<TensorSum> first{f.sum("a vec[p, mu] vec[q, nu] + b delta[mu, nu]", {"mu", "nu"}),
                                     f.sum("transProj[l1, mu, x]", {"mu", "x"}),
                                     f.sum("vec[p, x] vec[l1, nu] - c delta[nu, x]", {"nu", "x"})};
  REQUIRE(add(table, {first}, f) == "1 #0");
  // Other names, orders and numbers
  const std::vector<TensorSum> again{f.sum("2 c delta[mu, r] - 2 vec[p, r] vec[l1, mu]", {"mu", "r"}),
                                     f.sum("3 b delta[mu, y] + 3 a vec[q, mu] vec[p, y]", {"mu", "y"}),
                                     f.sum("transProj[l1, r, y]", {"r", "y"})};
  REQUIRE(add(table, {again}, f) == "-6 #0");
  REQUIRE(add(table, {first, again}, f) == "-5 #0");
  // Something is different: a momentum, a scalar, only one number, which index is where
  const auto with = [&](const std::string &sum) {
    return std::vector<TensorSum>{f.sum(sum, {"mu", "nu"}), first[1], first[2]};
  };
  REQUIRE(add(table, {with("a vec[p, mu] vec[p, nu] + b delta[mu, nu]")}, f) == "1 #1");
  REQUIRE(add(table, {with("b vec[p, mu] vec[q, nu] + b delta[mu, nu]")}, f) == "1 #2");
  REQUIRE(add(table, {with("2 a vec[p, mu] vec[q, nu] + b delta[mu, nu]")}, f) == "1 #3");
  REQUIRE(add(table, {with("a vec[p, nu] vec[q, mu] + b delta[mu, nu]")}, f) == "1 #4");
  REQUIRE(table.traces().size() == 5);
}

TEST_CASE("Momenta are the same if their names are", "[trace][trace_table]")
{
  Fixture f;
  TraceTable table;
  // A trace of p and l1, with these names instead of p, l1 and q
  const auto trace = [&](const std::vector<std::string> &names) {
    std::vector<ClosedTerm> terms = f.close(
        {f.sum("transProj[l1, mu, nu]", {"mu", "nu"}), f.sum("vec[p, mu]", {"mu"}), f.sum("vec[p, nu]", {"nu"})});
    REQUIRE(terms.size() == 1);
    for (TensorSum &sum : terms[0].lorentz_dirac)
      sum.momenta = names;
    const auto used = table.add(terms, f.pool);
    REQUIRE(used.size() == 1);
    return used[0].trace;
  };
  CHECK(trace({"p", "l1", "q"}) == 0);
  CHECK(trace({"p", "lf1", "q"}) == 1); // as with a loop of bosons and one of fermions
  CHECK(trace({"r", "l1", "q"}) == 2);
  CHECK(trace({"p", "l1", "r"}) == 0); // it does not depend on the third one
}

TEST_CASE("Traces that cancel are not added", "[trace][trace_table]")
{
  Fixture f;
  TraceTable table;
  const std::vector<TensorSum> p{f.sum("(a - b) vec[p, mu]", {"mu"}), f.sum("vec[q, mu]", {"mu"})},
      minus_p{f.sum("vec[q, nu]", {"nu"}), f.sum("(b - a) vec[p, nu]", {"nu"})},
      l{f.sum("vec[l1, mu]", {"mu"}), f.sum("vec[q, mu]", {"mu"})};
  REQUIRE(add(table, {p, l, minus_p}, f) == "1 #0");
  REQUIRE(table.traces().size() == 1);
  REQUIRE(f.text({table.traces()[0]}) == "1 | Lorentz, Dirac: (vec[l1, mu]) (vec[q, mu])");
  REQUIRE(add(table, {l, p}, f) == "1 #0 + a - b #1");
  REQUIRE(add(table, {}, f) == "");
}

TEST_CASE("Both directions of a spinor loop are one trace", "[trace][trace_table]")
{
  Fixture f;
  TraceTable table;
  const auto matrix = [&](const std::string &text, const std::string &x) {
    return f.sum(text, {"d" + x.substr(0, 1), "d" + x.substr(1, 1)});
  };
  const TensorSum gluon = f.sum("transProj[p, mu, nu]", {"mu", "nu"});
  const TensorSum left = f.sum("gamma[mu, d1, d2]", {"mu", "d1", "d2"}),
                  right = f.sum("gamma[nu, d3, d4]", {"nu", "d3", "d4"});
  // A quark loop and the one with all momenta reversed, as the flow of the gluon propagator has them
  const std::vector<TensorSum> loop{left, matrix("I a slash[p - l1, d2, d3] + b delta[d2, d3]", "23"), right,
                                    matrix("I c slash[l1, d4, d1] + b delta[d4, d1]", "41"), gluon};
  const std::vector<TensorSum> reversed{left, matrix("b delta[d2, d3] - I c slash[l1, d2, d3]", "23"), right,
                                        matrix("b delta[d4, d1] - I a slash[p - l1, d4, d1]", "41"), gluon};
  REQUIRE(add(table, {loop}, f) == "1 #0");
  REQUIRE(add(table, {loop, reversed}, f) == "2 #0");
  // The other direction with the same momenta is another trace
  const std::vector<TensorSum> wrong{left, matrix("b delta[d2, d3] + I c slash[l1, d2, d3]", "23"), right,
                                     matrix("b delta[d4, d1] - I a slash[p - l1, d4, d1]", "41"), gluon};
  REQUIRE(add(table, {wrong}, f) == "1 #1");

  // An odd number of gamma matrices, and gamma5
  const TensorSum k = f.sum("vec[q, mu]", {"mu"}), five = matrix("gamma5[d3, d4]", "34");
  REQUIRE(add(table,
              {{left, matrix("slash[p, d2, d3]", "23"), five, matrix("slash[l1, d4, d1] + a gamma5[d4, d1]", "41"), k}},
              f) == "1 #2");
  REQUIRE(add(table,
              {{left, matrix("slash[l1, d2, d3] - a gamma5[d2, d3]", "23"), five, matrix("slash[p, d4, d1]", "41"), k}},
              f) == "-1 #2");

  // Two loops, one of them turned around
  const TensorSum other = f.sum("gamma[nu, d5, d6]", {"nu", "d5", "d6"});
  const auto two = [&](const std::string &p, const std::string &q) {
    return std::vector<TensorSum>{left, matrix(p + " + b delta[d2, d1]", "21"), other,
                                  matrix(q + " + c delta[d6, d5]", "65"), gluon};
  };
  REQUIRE(add(table, {two("slash[l1, d2, d1]", "slash[q, d6, d5]")}, f) == "1 #3");
  REQUIRE(add(table, {two("slash[l1, d2, d1]", "slash[q, d5, d6]")}, f) == "1 #4");
  REQUIRE(add(table, {two("-slash[l1, d2, d1]", "slash[q, d6, d5]")}, f) == "-1 #3");

  // Not with a charge conjugation matrix
  const auto with_C = [&](const std::string &text) {
    return f.close({left, matrix("C[d2, d3]", "23"), matrix(text, "31"), k});
  };
  REQUIRE(table.add(with_C("slash[l1, d3, d1]"), f.pool).size() == 1);
  REQUIRE(table.add(with_C("slash[l1, d1, d3]"), f.pool).size() == 1);
  REQUIRE(table.traces().size() == 7);
}

TEST_CASE("Traces of terms without tensors and with group tensors", "[trace][trace_table]")
{
  Fixture f;
  TraceTable table;
  ClosedTerm number;
  number.coefficient = f.pool.symbol("a");
  const auto used = table.add(std::vector{number, number}, f.pool);
  REQUIRE(used.size() == 1);
  REQUIRE(f.pool.to_text(used[0].coefficient) == "2 a");
  REQUIRE_THROWS_WITH(
      table.add(f.close({f.sum("f[A1, A2, A3]", {"A1", "A2", "A3"}), f.sum("f[A1, A2, A3]", {"A1", "A2", "A3"})}),
                f.pool),
      ContainsSubstring("still has group tensors"));
}
