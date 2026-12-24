#include <catch2/catch_test_macros.hpp>

#include <random>
#include <string>

#include "expr/parser.hpp"

using FunKit::Ast;
using FunKit::AstKind;
using FunKit::parse_expr;
using FunKit::to_text;

namespace
{
  // Structural equality, ignoring source offsets
  bool same_tree(const Ast &a, const Ast &b)
  {
    if (a.kind != b.kind || a.text != b.text || a.children.size() != b.children.size()) return false;
    for (std::size_t i = 0; i < a.children.size(); ++i)
      if (!same_tree(a.children[i], b.children[i])) return false;
    return true;
  }

  std::string printed(const std::string &text) { return to_text(parse_expr(text)); }

  // parse -> print -> parse gives the same tree
  bool round_trips(const Ast &tree)
  {
    const std::string text = to_text(tree);
    return same_tree(parse_expr(text), tree);
  }

  Ast leaf(AstKind kind, const std::string &text)
  {
    Ast ast;
    ast.kind = kind;
    ast.text = text;
    return ast;
  }

  Ast node(AstKind kind, std::vector<Ast> children)
  {
    Ast ast;
    ast.kind = kind;
    ast.children = std::move(children);
    return ast;
  }

  // A random tree of the form parse_expr produces: Plus/Times with at least two operands, no Neg of a
  // number literal
  Ast random_tree(std::mt19937 &rng, int depth)
  {
    const auto pick = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    if (depth == 0 || pick(4) == 0) {
      switch (pick(5)) {
      case 0:
        return leaf(AstKind::Integer, std::to_string(pick(20)));
      case 1:
        return leaf(AstKind::Integer, "-" + std::to_string(1 + pick(5)));
      case 2:
        return leaf(AstKind::Decimal, pick(2) ? "1.5" : "-.25");
      case 3:
        return leaf(AstKind::Pattern, "p");
      default:
        return leaf(AstKind::Symbol, std::string(1, char('a' + pick(4))));
      }
    }
    const auto operands = [&](int min) {
      std::vector<Ast> children;
      const int n = min + pick(3);
      for (int i = 0; i < n; ++i)
        children.push_back(random_tree(rng, depth - 1));
      return children;
    };
    switch (pick(7)) {
    case 0:
      return node(AstKind::Plus, operands(2));
    case 1:
      return node(AstKind::Times, operands(2));
    case 2:
      return node(AstKind::Power, {random_tree(rng, depth - 1), random_tree(rng, depth - 1)});
    case 3: {
      Ast inner = random_tree(rng, depth - 1);
      if (inner.kind == AstKind::Integer || inner.kind == AstKind::Decimal) return inner;
      return node(AstKind::Neg, {std::move(inner)});
    }
    case 4: {
      std::vector<Ast> children = operands(0);
      children.insert(children.begin(), leaf(AstKind::Symbol, "f"));
      return node(AstKind::Call, std::move(children));
    }
    case 5:
      return node(AstKind::List, operands(0));
    default: // a division factor
      return node(AstKind::Times, {random_tree(rng, depth - 1),
                                   node(AstKind::Power, {random_tree(rng, depth - 1), leaf(AstKind::Integer, "-1")})});
    }
  }
} // namespace

TEST_CASE("Printing uses the fewest parentheses", "[expr][print]")
{
  REQUIRE(printed("x") == "x");
  REQUIRE(printed("x_") == "x_");
  REQUIRE(printed("-1.5") == "-1.5");
  REQUIRE(printed("a+b*c") == "a + b c");
  REQUIRE(printed("a-b") == "a - b");
  REQUIRE(printed("a - 2") == "a - 2");
  REQUIRE(printed("a - b c") == "a - b c");
  REQUIRE(printed("a - (b + c)") == "a - (b + c)");
  REQUIRE(printed("a/b/c") == "a/b/c");
  REQUIRE(printed("a/(b c)") == "a/(b c)");
  REQUIRE(printed("1/2") == "1/2");
  REQUIRE(printed("I/2 (gamma[mu,i,k] gamma[nu,k,j] - gamma[nu,i,k] gamma[mu,k,j])") ==
          "I/2 (gamma[mu, i, k] gamma[nu, k, j] - gamma[nu, i, k] gamma[mu, k, j])");
  REQUIRE(printed("-a^2") == "-a^2");
  REQUIRE(printed("(-a)^2") == "(-a)^2");
  REQUIRE(printed("(-2)^2") == "(-2)^2");
  REQUIRE(printed("(a+b)^2") == "(a + b)^2");
  REQUIRE(printed("2^3^2") == "2^3^2");
  REQUIRE(printed("(2^3)^2") == "(2^3)^2");
  REQUIRE(printed("a^-b") == "a^-b");
  REQUIRE(printed("a^(b c)") == "a^(b c)");
  REQUIRE(printed("- -x") == "- -x");
  REQUIRE(printed("-(a b)") == "-(a b)");
  REQUIRE(printed("-a b") == "-a b");
  REQUIRE(printed("f[a+b, -c]") == "f[a + b, -c]");
  REQUIRE(printed("(a + b)[x]") == "(a + b)[x]");
  REQUIRE(printed("f[x][y]") == "f[x][y]");
  REQUIRE(printed("{a, {}, f[]}") == "{a, {}, f[]}");
  REQUIRE(printed("(* comment *) x") == "x");
}

TEST_CASE("Printing keeps the structure", "[expr][print]")
{
  // Parentheses that change the tree are kept, so that parsing the text gives the same tree back
  REQUIRE(printed("a + (b + c)") == "a + (b + c)");
  REQUIRE(printed("(a + b) + c") == "(a + b) + c");
  REQUIRE(printed("a (b c)") == "a (b c)");
  REQUIRE(printed("a (-b)") == "a (-b)");
  REQUIRE(printed("a (-2)") == "a (-2)");
  REQUIRE(printed("a*-b") == "a (-b)");
  REQUIRE(printed("a + -b c") == "a + -b c");
}

TEST_CASE("Printed text parses to the same tree", "[expr][print]")
{
  for (const char *text :
       {"a + b c", "a - b", "a/b/c",    "a/b c",       "1/2",          "a/-2",    "-a^2",        "2^3^2",
        "(2^3)^2", "a^-1",  "x {1, 2}", "2 x y",       "f[a + b, -c]", "f[x][y]", "a + (b + c)", "a (b c)",
        "a (-b)",  "- -x",  "a - -b",   "a - (b + c)", "(-2)^2",       "b^-1 a",  "(a + b)[x]"})
    REQUIRE(round_trips(parse_expr(text)));

  std::mt19937 rng(20261217);
  for (int i = 0; i < 2000; ++i) {
    const Ast tree = random_tree(rng, 4);
    INFO(to_text(tree));
    REQUIRE(round_trips(tree));
  }
}
