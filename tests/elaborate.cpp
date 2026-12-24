#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Rational;
using FunKit::ScalarId;

namespace
{
  // Parse an input that consists of an empty equation plus the given TOML
  FunKit::Setup load(const std::string &toml)
  {
    return std::get<0>(FunKit::parse(
        write_tmp("funkit_elaborate_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml)));
  }

  const std::string theory_toml = R"(
[spacetime]
dimension = "d"
[groups.colour]
algebra = "SU"
N = "Nc"
[symbols]
parameters = ["k"]
functions = ["ZA[p]", "hS[]"]
)";

  // An elaborator with the leg momenta p1, p2, p3, plus shortcuts for building the expected scalars
  struct Fixture {
    FunKit::Setup setup = load(theory_toml);
    FunKit::ScalarPool pool = setup.theory->pool;
    FunKit::Elaborator elaborator{*setup.theory, {{"p1", "p2", "p3"}}, pool};

    ScalarId scalar(const std::string &text) { return elaborator.scalar(FunKit::parse_expr(text)); }
    FunKit::Momentum momentum(const std::string &text) { return elaborator.momentum(FunKit::parse_expr(text)); }
    ScalarId number(Rational value) { return pool.number(value); }
    ScalarId symbol(const std::string &name) { return pool.symbol(name); }
    // A momentum as a scalar: the sum of weighted momentum symbols, e.g. {{"p1", 1}, {"p2", -1}} for p1 - p2
    ScalarId combination(const std::vector<std::pair<std::string, Rational>> &terms)
    {
      std::vector<ScalarId> parts;
      for (const auto &[name, weight] : terms)
        parts.push_back(pool.mul(number(weight), symbol(name)));
      return pool.add(parts);
    }
    // sp of two momentum scalars, which the elaborator stores in id order
    ScalarId sp(ScalarId p, ScalarId q, const std::string &head = "sp")
    {
      return pool.call(head, {std::min(p, q), std::max(p, q)});
    }
    ScalarId sp(const std::string &p, const std::string &q) { return sp(symbol(p), symbol(q)); }
  };
} // namespace

TEST_CASE("Elaboration of numbers and values", "[theory][elaborate]")
{
  Fixture f;
  REQUIRE(f.scalar("3/4") == f.number(Rational(3, 4)));
  REQUIRE(f.scalar("-2") == f.number(-2));
  // Decimal literals are exact
  REQUIRE(f.scalar("1.5") == f.number(Rational(3, 2)));
  REQUIRE(f.scalar("0.1") == f.number(Rational(1, 10)));
  REQUIRE(f.scalar("-.25") == f.number(Rational(-1, 4)));
  REQUIRE(f.scalar("I^2") == f.number(-1));
  REQUIRE(f.scalar("Pi") == f.symbol("Pi"));

  // Parameters, the symbolic dimension and the rank
  REQUIRE(f.scalar("k") == f.symbol("k"));
  REQUIRE(f.scalar("d") == f.symbol("d"));
  REQUIRE(f.scalar("2 k^2/Nc - d") == f.pool.add(f.pool.mul({f.number(2), f.pool.pow(f.symbol("k"), Rational(2)),
                                                             f.pool.pow(f.symbol("Nc"), Rational(-1))}),
                                                 f.pool.mul(f.number(-1), f.symbol("d"))));
  REQUIRE(f.scalar("k^d") == f.pool.pow(f.symbol("k"), f.symbol("d")));
}

TEST_CASE("Elaboration of calls", "[theory][elaborate]")
{
  Fixture f;
  const auto &group = f.setup.theory->groups[0];

  // Group constants keep the ids they have in the theory
  REQUIRE(f.scalar("CF[colour]") == *group.constant("CF"));
  REQUIRE(f.scalar("dim[colour, adj]") == group.representations[*group.find_representation("adj")].dimension);
  REQUIRE(f.scalar("N[colour]^2") == f.pool.pow(f.symbol("Nc"), Rational(2)));

  // Sqrt is a power, the other built-in functions and the user's are calls
  const ScalarId k = f.symbol("k");
  REQUIRE(f.scalar("Sqrt[k]") == f.pool.pow(k, Rational(1, 2)));
  REQUIRE(f.scalar("Sqrt[4]") == f.number(2));
  REQUIRE(f.scalar("Exp[-k]") == f.pool.call("Exp", {f.pool.mul(f.number(-1), k)}));
  REQUIRE(f.scalar("ZA[k]") == f.pool.call("ZA", {k}));
  REQUIRE(f.scalar("hS[]") == f.pool.call("hS", {}));
  REQUIRE(f.scalar("RB[k^2, sp[p1, p1]]") == f.pool.call("RB", {f.pool.pow(k, Rational(2)), f.sp("p1", "p1")}));
}

TEST_CASE("Elaboration of scalar products and momenta", "[theory][elaborate]")
{
  Fixture f;
  using M = FunKit::Momentum;
  REQUIRE(f.momentum("p2") == M{{0, 1, 0}});
  REQUIRE(f.momentum("p2 - p3") == M{{0, 1, -1}});
  REQUIRE(f.momentum("(p1 - p2)/2") == M{{Rational(1, 2), Rational(-1, 2), 0}});
  REQUIRE(f.momentum("-2 p3 + p1 + p3") == M{{1, 0, -1}});
  REQUIRE(f.momentum("0") == M{{0, 0, 0}});

  // Kept as written, not expanded: the arguments are linear combinations of momentum symbols
  const ScalarId p1 = f.symbol("p1"), p3 = f.symbol("p3");
  const ScalarId p1_minus_p2 = f.combination({{"p1", 1}, {"p2", -1}});
  REQUIRE(f.scalar("sp[p1 + p2, p3]") == f.sp(f.combination({{"p1", 1}, {"p2", 1}}), p3));
  REQUIRE(f.scalar("sp[p1 - p2, p1 - p2]") == f.sp(p1_minus_p2, p1_minus_p2));
  // Symmetric
  REQUIRE(f.scalar("sp[p2, p1]") == f.scalar("sp[p1, p2]"));
  REQUIRE(f.scalar("sp[p3, p1 - p2]") == f.sp(p1_minus_p2, p3));
  // A rational factor is pulled out of each argument, leaving integer coefficients without a common divisor and a
  // positive first one, so that equal products share an id
  REQUIRE(f.scalar("sp[(p1 - p2)/2, p3]") == f.pool.mul(f.number(Rational(1, 2)), f.sp(p1_minus_p2, p3)));
  REQUIRE(f.scalar("sp[(p2 - p1)/2, p3]") == f.pool.mul(f.number(Rational(-1, 2)), f.sp(p1_minus_p2, p3)));
  REQUIRE(f.scalar("sp[2 p1 + 4 p2, -p3]") ==
          f.pool.mul(f.number(-2), f.sp(f.combination({{"p1", 1}, {"p2", 2}}), p3)));
  REQUIRE(f.scalar("sp[-p1, -p1]") == f.sp(p1, p1));
  REQUIRE(f.scalar("sp[0, p1]") == f.number(0));
  REQUIRE(f.scalar("sp[p1 - p1, p3]") == f.number(0));

  // Macros are expanded first
  REQUIRE(f.scalar("pabs[p1]") == f.pool.pow(f.sp("p1", "p1"), Rational(1, 2)));
  REQUIRE(f.scalar("ZA[symPoint[p1, p2, p3]]") ==
          f.pool.call("ZA", {f.pool.pow(f.pool.mul(f.number(Rational(1, 3)),
                                                   f.pool.add({f.sp("p1", "p1"), f.sp("p2", "p2"), f.sp("p3", "p3")})),
                                        Rational(1, 2))}));
}

TEST_CASE("Elaboration rejects malformed scalars", "[theory][elaborate][robustness]")
{
  Fixture f;
  const auto rejects = [&](const std::string &text, const std::string &message) {
    INFO(text);
    REQUIRE_THROWS_WITH(f.scalar(text), ContainsSubstring(message));
  };
  rejects("x + 1", "Unknown symbol 'x' in 'x + 1'; declare parameters in [symbols].");
  rejects("ZB[k]", "Unknown head 'ZB' in 'ZB[k]'; declare functions in [symbols].");
  rejects("ZA[k, k]", "'ZA' takes 1 argument, but is called with 2 in 'ZA[k, k]'.");
  rejects("CF[flavour]", "'flavour' is not a group with a constant CF, in 'CF[flavour]'.");
  rejects("dim[colour, sym]", "'colour, sym' names no group and representation of it, in 'dim[colour, sym]'.");
  rejects("sp[p1, k]", "'k' is not a linear combination of the momenta p1, p2, p3, in 'sp[p1, k]'.");
  rejects("sp[p1 p2, p3]", "'p1 p2' is not a linear combination of the momenta p1, p2, p3");
  rejects("sp[p1^2, p3]", "'p1^2' is not a linear combination");
  rejects("sp[p1/k, p3]", "'p1/k' is not a linear combination");
  rejects("p1 + k", "The momentum 'p1' may only appear in a momentum slot, as in sp[p1, p1], in 'p1 + k'.");
  rejects("delta[mu, nu] k", "'delta' is a tensor, which a scalar cannot contain, in 'delta[mu, nu] k'.");
  rejects("{1, 2}", "A list is not a scalar, in '{1, 2}'.");
  rejects("x_", "The pattern x_ may only appear on the left-hand side of a macro, in 'x_'.");
  rejects("f[k][k]", "Only names can be called, in 'f[k][k]'.");
  // sps exists only with a heat bath
  rejects("sps[p1, p1]", "Unknown head 'sps' in 'sps[p1, p1]'");
  // Macros report errors in their expansion against the expression as written
  rejects("pabs[k]", "'k' is not a linear combination of the momenta p1, p2, p3, in 'pabs[k]'.");

  // Context momenta must be fresh symbols
  const auto setup = load(theory_toml);
  FunKit::ScalarPool pool = setup.theory->pool;
  REQUIRE_THROWS_WITH(FunKit::Elaborator(*setup.theory, {{"p1", "k"}}, pool),
                      ContainsSubstring("The momentum 'k' is already a value of the theory."));
  REQUIRE_THROWS_WITH(FunKit::Elaborator(*setup.theory, {{"p1", "p1"}}, pool),
                      ContainsSubstring("The momentum 'p1' appears twice."));
  REQUIRE_THROWS_WITH(FunKit::Elaborator(*setup.theory, {{"p-1"}}, pool),
                      ContainsSubstring("The momentum name 'p-1' must be a symbol."));
  // The pool must contain the theory's
  FunKit::ScalarPool empty;
  REQUIRE_THROWS_WITH(FunKit::Elaborator(*setup.theory, {{"p1"}}, empty),
                      ContainsSubstring("must start as a copy of the theory's pool"));
}
