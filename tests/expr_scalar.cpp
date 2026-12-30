#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "expr/scalar.hpp"

using FunKit::Ast;
using FunKit::AstKind;
using FunKit::Rational;
using FunKit::ScalarId;
using FunKit::ScalarKind;
using FunKit::ScalarPool;

namespace
{
  // Builds a scalar from a syntax tree, treating every symbol as a scalar symbol and every call as an opaque
  // function. Children are converted in order, so ids follow the reading order of the text.
  ScalarId from_ast(ScalarPool &pool, const Ast &ast)
  {
    std::vector<ScalarId> ids;
    for (std::size_t i = ast.kind == AstKind::Call ? 1 : 0; i < ast.children.size(); ++i)
      ids.push_back(from_ast(pool, ast.children[i]));
    switch (ast.kind) {
    case AstKind::Integer:
      return pool.number(Rational::parse(ast.text));
    case AstKind::Symbol:
      return ast.text == "I" ? pool.imag() : pool.symbol(ast.text);
    case AstKind::Call:
      return pool.call(ast.children[0].text, ids);
    case AstKind::Plus:
      return pool.add(ids);
    case AstKind::Times:
      return pool.mul(ids);
    case AstKind::Power:
      return pool.pow(ids[0], ids[1]);
    case AstKind::Neg:
      return pool.mul(pool.number(-1), ids[0]);
    default:
      throw std::runtime_error("not a scalar: " + FunKit::to_text(ast));
    }
  }

  ScalarId S(ScalarPool &pool, const std::string &text) { return from_ast(pool, FunKit::parse_expr(text)); }

  std::complex<double> raw_value(const Ast &ast);

  // Numerical value of a syntax tree at fixed complex values of the symbols, with principal powers. A zero
  // part is made +0: a negative real number has argument pi, as in exact arithmetic, and -0 would put it
  // on the other side of the branch cut.
  std::complex<double> value(const Ast &ast)
  {
    const std::complex<double> z = raw_value(ast);
    return {z.real() + 0.0, z.imag() + 0.0};
  }

  std::complex<double> raw_value(const Ast &ast)
  {
    using C = std::complex<double>;
    const auto child = [&](std::size_t i) { return value(ast.children[i]); };
    switch (ast.kind) {
    case AstKind::Integer:
      return std::stod(ast.text);
    case AstKind::Symbol:
      if (ast.text == "I") return C(0, 1);
      return C(0.3 + 0.17 * double(ast.text[0] - 'a'), -0.4 + 0.29 * double(ast.text[0] - 'a'));
    case AstKind::Neg:
      return -child(0);
    case AstKind::Power: {
      const C base = child(0), exponent = child(1);
      // Integer exponents exactly, so that (-2)^2 has no imaginary rounding error
      if (exponent.imag() == 0 && exponent.real() == std::round(exponent.real())) {
        C result = 1;
        for (int i = 0; i < std::abs(int(exponent.real())); ++i)
          result *= base;
        return exponent.real() < 0 ? 1.0 / result : result;
      }
      return std::pow(base, exponent);
    }
    case AstKind::Plus:
    case AstKind::Times: {
      C result = ast.kind == AstKind::Plus ? 0 : 1;
      for (std::size_t i = 0; i < ast.children.size(); ++i)
        result = ast.kind == AstKind::Plus ? result + child(i) : result * child(i);
      return result;
    }
    default:
      throw std::runtime_error("cannot evaluate " + FunKit::to_text(ast));
    }
  }

  // A random scalar expression with the constructs the pool simplifies: rational and symbolic powers, I,
  // negative and fractional numbers
  std::string random_scalar(std::mt19937 &rng, int depth)
  {
    const auto pick = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    if (depth == 0 || pick(4) == 0) {
      const char *leaves[] = {"a", "b", "c", "I", "2", "-3", "1/2", "4", "-1", "8"};
      return leaves[pick(10)];
    }
    const char *exponents[] = {"2", "-1", "-2", "3", "1/2", "-1/2", "3/2", "1/3", "-2/3", "0", "a"};
    switch (pick(4)) {
    case 0:
      return "(" + random_scalar(rng, depth - 1) + " + " + random_scalar(rng, depth - 1) + ")";
    case 1:
      return "(" + random_scalar(rng, depth - 1) + " " + random_scalar(rng, depth - 1) + ")";
    case 2:
      return "(" + random_scalar(rng, depth - 1) + ")^(" + exponents[pick(11)] + ")";
    default:
      return "(-" + random_scalar(rng, depth - 1) + ")";
    }
  }

  // The parts of a sum or product by symbol name, with their coefficients or exponents
  std::map<std::string, Rational> parts(const ScalarPool &pool, ScalarId id)
  {
    const auto &node = pool.node(id);
    REQUIRE(std::ranges::is_sorted(node.args));
    std::map<std::string, Rational> result;
    for (std::size_t i = 0; i < node.args.size(); ++i)
      result[pool.name(pool.node(node.args[i]))] = node.weights[i];
    return result;
  }
} // namespace

TEST_CASE("Scalar pool interns equal expressions", "[expr][scalar]")
{
  ScalarPool pool;
  REQUIRE(pool.symbol("x") == pool.symbol("x"));
  REQUIRE(pool.symbol("x") != pool.symbol("y"));
  REQUIRE(pool.number(Rational(1, 2)) == pool.number(Rational(2, 4)));
  REQUIRE(S(pool, "f[x, y]") == S(pool, "f[x,y]"));
  REQUIRE(S(pool, "f[x, y]") != S(pool, "f[y, x]"));
  REQUIRE(pool.symbol("f") != S(pool, "f[]"));

  S(pool, "f[x, y] + 2 x^2");
  const std::size_t size = pool.size();
  S(pool, "f[x, y] + 2 x^2");
  REQUIRE(pool.size() == size);
}

TEST_CASE("The arguments of a symmetric head may come in any order", "[expr][scalar]")
{
  ScalarPool pool;
  pool.declare_symmetric("S");
  const auto scalar = [&](const std::string &text) { return from_ast(pool, FunKit::parse_expr(text)); };

  CHECK(scalar("S[a, b, a + b]") == scalar("S[a + b, a, b]"));
  CHECK(scalar("S[a, a, b]") == scalar("S[a, b, a]"));
  CHECK(scalar("S[a, a, b]") != scalar("S[a, b, b]"));
  CHECK(scalar("S[S[a, b], c] - S[c, S[b, a]]") == pool.number(0));
  CHECK(scalar("F[a, b]") != scalar("F[b, a]"));

  // Also after a replacement, which can change the order of the ids
  const ScalarId replaced = substitute(scalar("S[x, b]"), {{scalar("x"), scalar("S[c, a]")}}, pool);
  CHECK(replaced == scalar("S[b, S[a, c]]"));

  // A copy of the pool knows it, too
  ScalarPool copy = pool;
  CHECK(copy.call("S", {copy.symbol("a"), copy.symbol("b")}) == copy.call("S", {copy.symbol("b"), copy.symbol("a")}));
  // Another pool that knows it sorts the arguments by its own ids
  ScalarPool other;
  other.declare_symmetric("S");
  const ScalarId b = other.symbol("b"), a = other.symbol("a");
  CHECK(FunKit::ScalarCopier(pool, other)(scalar("S[a, b]")) == other.call("S", {b, a}));
}

TEST_CASE("Scalar sums are flattened, sorted and collected", "[expr][scalar]")
{
  ScalarPool pool;
  REQUIRE(S(pool, "a + b") == S(pool, "b + a"));
  REQUIRE(S(pool, "(a + b) + c") == S(pool, "a + (b + c)"));
  REQUIRE(S(pool, "2 x - x") == S(pool, "x"));
  REQUIRE(S(pool, "x - x") == pool.number(0));
  REQUIRE(S(pool, "1/2 + 1/3") == pool.number(Rational(5, 6)));
  REQUIRE(S(pool, "a + I b - I b") == S(pool, "a"));

  // A number times a sum is distributed, so that such sums cancel
  REQUIRE(S(pool, "2 (a + b)") == S(pool, "2 a + 2 b"));
  REQUIRE(S(pool, "2 (a + b) - 2 a - 2 b") == pool.number(0));

  const ScalarId sum = S(pool, "a + 3 b + 1");
  REQUIRE(pool.node(sum).kind == ScalarKind::Add);
  REQUIRE(pool.node(sum).number == 1);
  REQUIRE(parts(pool, sum) == std::map<std::string, Rational>{{"a", 1}, {"b", 3}});
}

TEST_CASE("Scalar products are flattened, sorted and collected", "[expr][scalar]")
{
  ScalarPool pool;
  REQUIRE(S(pool, "x y") == S(pool, "y x"));
  REQUIRE(S(pool, "x x") == S(pool, "x^2"));
  REQUIRE(S(pool, "Nc^2/Nc") == S(pool, "Nc"));
  REQUIRE(S(pool, "x/x") == pool.number(1));
  REQUIRE(S(pool, "0 x") == pool.number(0));
  REQUIRE(S(pool, "(x y)^2") == S(pool, "x^2 y^2"));
  REQUIRE(S(pool, "(2 x)^3") == S(pool, "8 x^3"));
  REQUIRE(S(pool, "(x^(1/2))^2") == S(pool, "x"));
  REQUIRE(S(pool, "ZA[k] ZA[k]") == S(pool, "ZA[k]^2"));

  // Nothing else is expanded, and powers of powers are only merged when that is always correct
  REQUIRE(S(pool, "(a + b)^2") != S(pool, "a^2 + 2 a b + b^2"));
  REQUIRE(S(pool, "x (a + b)") != S(pool, "x a + x b"));
  REQUIRE(S(pool, "(x^2)^(1/2)") != S(pool, "x"));
  REQUIRE(S(pool, "(-x)^(1/2)") != S(pool, "I x^(1/2)"));

  const ScalarId product = S(pool, "-3 x^2/y");
  REQUIRE(pool.node(product).kind == ScalarKind::Mul);
  REQUIRE(pool.node(product).number == -3);
  REQUIRE(parts(pool, product) == std::map<std::string, Rational>{{"x", 2}, {"y", -1}});
}

TEST_CASE("Scalar roots and the imaginary unit", "[expr][scalar]")
{
  ScalarPool pool;
  REQUIRE(S(pool, "2^(1/2) 2^(1/2)") == pool.number(2));
  REQUIRE(S(pool, "4^(1/2)") == pool.number(2));
  REQUIRE(S(pool, "8^(1/3)") == pool.number(2));
  REQUIRE(S(pool, "(4/9)^(1/2)") == pool.number(Rational(2, 3)));
  REQUIRE(S(pool, "2^(3/2)") == S(pool, "2 2^(1/2)"));
  REQUIRE(S(pool, "(1/2)^(1/2)") == S(pool, "2^(1/2)/2"));
  REQUIRE(S(pool, "2^(-1/2)") == S(pool, "2^(1/2)/2"));
  REQUIRE(S(pool, "(2 x)^(1/2)") == S(pool, "2^(1/2) x^(1/2)"));
  REQUIRE(S(pool, "1/(2 Nf)^(1/2) (2 Nf)^(1/2)") == pool.number(1));

  REQUIRE(S(pool, "I I") == pool.number(-1));
  REQUIRE(S(pool, "I^3") == S(pool, "-I"));
  REQUIRE(S(pool, "I^4") == pool.number(1));
  REQUIRE(S(pool, "1/I") == S(pool, "-I"));
  REQUIRE(S(pool, "(2 I)^2") == pool.number(-4));
  REQUIRE(S(pool, "I^(1/2) I^(3/2)") == pool.number(-1));
}

TEST_CASE("Group constants written out in the rank", "[expr][scalar]")
{
  // The algebras define CA, CF, ... as expressions in N, so identities between them hold by construction
  ScalarPool pool;
  const std::string CF = "(Nc^2 - 1)/(2 Nc)";
  REQUIRE(S(pool, "2 Nc " + CF + " + 1") == S(pool, "Nc^2"));
  REQUIRE(S(pool, "(3^2 - 1)/(2 3)") == pool.number(Rational(4, 3)));
}

TEST_CASE("Scalar sums and products of brace lists", "[expr][scalar]")
{
  ScalarPool pool;
  const ScalarId x = pool.symbol("x"), y = pool.symbol("y"), z = pool.symbol("z");
  REQUIRE(pool.add({x, y, z}) == pool.add(pool.add(x, y), z));
  REQUIRE(pool.mul({x, y, z}) == pool.mul(pool.mul(x, y), z));
  REQUIRE(pool.add({}) == pool.number(0));
  REQUIRE(pool.mul({}) == pool.number(1));
}

TEST_CASE("Scalar symbolic exponents", "[expr][scalar]")
{
  ScalarPool pool;
  REQUIRE(pool.node(S(pool, "x^y")).kind == ScalarKind::Pow);
  REQUIRE(S(pool, "x^y x^y") == S(pool, "(x^y)^2"));
  REQUIRE(S(pool, "x^(2/2)") == S(pool, "x"));
  REQUIRE(S(pool, "1^y") == pool.number(1));
}

TEST_CASE("Scalar arithmetic errors", "[expr][scalar]")
{
  ScalarPool pool;
  REQUIRE_THROWS(S(pool, "0^-1"));
  REQUIRE_THROWS(S(pool, "1/0"));
  REQUIRE_THROWS(S(pool, "x/(a - a)"));
  REQUIRE_THROWS(S(pool, "2^100"));
}

TEST_CASE("Scalar printing", "[expr][scalar]")
{
  ScalarPool pool;
  const auto printed = [&](const std::string &text) { return pool.to_text(S(pool, text)); };
  REQUIRE(printed("(Nc^2 - 1)/(2 Nc)") == "(-1 + Nc^2)/(2 Nc)");
  REQUIRE(printed("a - b + 3") == "3 + a - b");
  REQUIRE(printed("x - 2 y") == "x - 2 y");
  REQUIRE(printed("-x y") == "-x y");
  REQUIRE(printed("-1/2") == "-1/2");
  REQUIRE(printed("x^(1/2)") == "x^(1/2)");
  REQUIRE(printed("1/(2 x)") == "1/(2 x)");
  REQUIRE(printed("2^(-1/2)") == "2^(1/2)/2");
  REQUIRE(printed("-I z") == "-I z");
  REQUIRE(printed("f[a, -b]") == "f[a, -b]");
  REQUIRE(printed("(a + b)^2") == "(a + b)^2");
  REQUIRE(printed("-(a + b) c") == "(-a - b) c"); // -1 times a sum is distributed
  REQUIRE(printed("u^v") == "u^v");

  // The printed text means the same scalar
  for (const char *text : {"(Nc^2 - 1)/(2 Nc)", "3 + a - b", "-x y/(2 z^3)", "2^(-1/2) I", "-(a + b)^2 c",
                           "f[x^(1/3), -1/2]/g[]", "u^v - u^(2 v)", "1/(1 + I)", "-7/3 + 2 Pi^2"}) {
    const ScalarId id = S(pool, text);
    INFO(text << " -> " << pool.to_text(id));
    REQUIRE(S(pool, pool.to_text(id)) == id);
  }
}

TEST_CASE("Scalar simplification keeps the value", "[expr][scalar]")
{
  // Every rule holds for principal powers of complex numbers, so the value at complex symbols is unchanged
  std::mt19937 rng(20261217);
  int checked = 0;
  for (int i = 0; i < 3000; ++i) {
    const std::string text = random_scalar(rng, 4);
    ScalarPool pool;
    ScalarId id;
    try {
      id = S(pool, text);
    } catch (const std::runtime_error &) {
      continue; // division by zero or overflow
    }
    const std::string simplified = pool.to_text(id);
    const auto before = value(FunKit::parse_expr(text)), after = value(FunKit::parse_expr(simplified));
    if (!std::isfinite(std::abs(before))) continue;
    INFO(text << " -> " << simplified << ": " << before << " vs " << after);
    REQUIRE(std::abs(before - after) <= 1e-9 * std::max(1.0, std::abs(before)));
    ++checked;
  }
  REQUIRE(checked > 2000);
}

TEST_CASE("Substitution replaces all at once", "[expr][scalar]")
{
  ScalarPool pool;
  const ScalarId a = pool.symbol("a"), b = pool.symbol("b");
  const auto swapped = [&](const std::string &text) {
    return FunKit::substitute(S(pool, text), {{a, b}, {b, a}}, pool);
  };
  REQUIRE(swapped("2 a + b^2 - a/b") == S(pool, "2 b + a^2 - b/a"));
  REQUIRE(swapped("f[a, a^b] c + 3") == S(pool, "f[b, b^a] c + 3"));
  // A whole call can be replaced; what is put in stays
  REQUIRE(FunKit::substitute(S(pool, "f[a] + a"), {{S(pool, "f[a]"), S(pool, "2 a")}}, pool) == S(pool, "3 a"));
  REQUIRE_THROWS_AS(FunKit::substitute(S(pool, "1/a"), {{a, pool.number(0)}}, pool), std::runtime_error);
}

TEST_CASE("Scalars are copied into another pool", "[expr][scalar]")
{
  const std::vector<std::string> texts{"2 a/3 - I b^(1/2)", "f[a, x^y] (1 + c)^-2 + 5", "Sqrt[2] a b", "0", "I"};
  FunKit::ScalarPool from, to;
  // The ids differ, as the pools are filled in another order
  S(to, "c + y f[b, b]");
  std::vector<FunKit::ScalarId> scalars;
  for (const std::string &text : texts)
    scalars.push_back(S(from, text));
  FunKit::ScalarCopier copy(from, to);
  for (std::size_t i = 0; i < texts.size(); ++i) {
    INFO(texts[i]);
    const FunKit::ScalarId copied = copy(scalars[i]);
    CHECK(copied == S(to, texts[i]));
    CHECK(copy(scalars[i]) == copied);
  }
}
