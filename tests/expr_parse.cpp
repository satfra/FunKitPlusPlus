#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>

#include "expr/parser.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::AstKind;
using FunKit::parse_expr;
using FunKit::ParseError;

namespace
{
  std::string full(const std::string &text) { return FunKit::full_form(parse_expr(text)); }

  // The ParseError for `text`, which must not parse
  ParseError error_of(const std::string &text)
  {
    try {
      parse_expr(text);
    } catch (const ParseError &error) {
      return error;
    }
    FAIL("'" << text << "' parsed, but should not");
    throw;
  }
} // namespace

TEST_CASE("Expression atoms", "[expr][parse]")
{
  REQUIRE(full("x") == "x");
  REQUIRE(full("$a1") == "$a1");
  REQUIRE(full("42") == "42");
  REQUIRE(full("123456789012345678901234567890") == "123456789012345678901234567890");
  REQUIRE(full("1.5") == "1.5");
  REQUIRE(full(".5") == ".5");
  REQUIRE(full("x_") == "Pattern[x,Blank[]]");
  REQUIRE(full("{}") == "List[]");
  REQUIRE(full("{a, b}") == "List[a,b]");
  REQUIRE(full("f[]") == "f[]");
  REQUIRE(full("f[x, y]") == "f[x,y]");
  REQUIRE(full("f[x][y]") == "f[x][y]");
  REQUIRE(full("f [x]") == "f[x]");
  // Names with a dot, such as a contraction of an equation
  REQUIRE(full("ZA.proj") == "ZA.proj");
  REQUIRE(full("2 ZA.proj[1]/x") == "Times[2,ZA.proj[1],Power[x,-1]]");
  REQUIRE(full("a .5") == "Times[a,.5]");
  REQUIRE_FALSE(FunKit::is_symbol_name("ZA.proj"));

  const auto ast = parse_expr("f[x, 2]");
  REQUIRE(ast.kind == AstKind::Call);
  REQUIRE(ast.children.size() == 3);
  REQUIRE(ast.children[0].kind == AstKind::Symbol);
  REQUIRE(ast.children[0].text == "f");
  REQUIRE(ast.children[2].kind == AstKind::Integer);
}

TEST_CASE("Expression precedence", "[expr][parse]")
{
  REQUIRE(full("a + b c") == "Plus[a,Times[b,c]]");
  REQUIRE(full("a b + c") == "Plus[Times[a,b],c]");
  REQUIRE(full("a + b + c") == "Plus[a,b,c]");
  REQUIRE(full("a - b") == "Plus[a,Times[-1,b]]");
  REQUIRE(full("a -b") == "Plus[a,Times[-1,b]]");
  REQUIRE(full("a - 2") == "Plus[a,-2]");
  REQUIRE(full("a/b/c") == "Times[a,Power[b,-1],Power[c,-1]]");
  REQUIRE(full("a/b c") == "Times[a,Power[b,-1],c]");
  REQUIRE(full("1/2") == "Times[1,Power[2,-1]]");
  REQUIRE(full("2^3^2") == "Power[2,Power[3,2]]");
  REQUIRE(full("a^-1") == "Power[a,-1]");
  REQUIRE(full("a^-b") == "Power[a,Times[-1,b]]");
  REQUIRE(full("-a^2") == "Times[-1,Power[a,2]]");
  REQUIRE(full("(-a)^2") == "Power[Times[-1,a],2]");
  REQUIRE(full("-a b") == "Times[Times[-1,a],b]");
  REQUIRE(full("- -x") == "Times[-1,Times[-1,x]]");
  REQUIRE(full("+x") == "x");
  REQUIRE(full("-2") == "-2");
  REQUIRE(full("-1.5") == "-1.5");
  REQUIRE(full("(a + b) c") == "Times[Plus[a,b],c]");
  REQUIRE(full("a (b + c)") == "Times[a,Plus[b,c]]");
  REQUIRE(full("f[a + b, -c]") == "f[Plus[a,b],Times[-1,c]]");
}

TEST_CASE("Expression juxtaposition", "[expr][parse]")
{
  REQUIRE(full("2 x y") == "Times[2,x,y]");
  REQUIRE(full("2x") == "Times[2,x]");
  REQUIRE(full("x {1, 2}") == "Times[x,List[1,2]]");
  REQUIRE(full("a b^2") == "Times[a,Power[b,2]]");
  REQUIRE(full("T[a, i, j] delta[i, j]") == "Times[T[a,i,j],delta[i,j]]");
  REQUIRE(full("I/2 (gamma[mu, i, k] gamma[nu, k, j] - gamma[nu, i, k] gamma[mu, k, j])") ==
          "Times[I,Power[2,-1],Plus[Times[gamma[mu,i,k],gamma[nu,k,j]],Times[-1,Times[gamma[nu,i,k],gamma[mu,k,j]]]]]");
}

TEST_CASE("Expression whitespace and comments", "[expr][parse]")
{
  // An input is a single expression, so a newline never ends it
  REQUIRE(full("  a\n +\tb  ") == "Plus[a,b]");
  REQUIRE(full("f[\n  x,\n  y\n]") == "f[x,y]");
  REQUIRE(full("a (* a comment *) + b") == "Plus[a,b]");
  REQUIRE(full("a (* outer (* nested *) still outer *) + b") == "Plus[a,b]");
  REQUIRE(full("(* leading *) x") == "x");
}

TEST_CASE("Expression source positions", "[expr][parse]")
{
  const auto ast = parse_expr("a + f[bc]");
  REQUIRE(ast.kind == AstKind::Plus);
  REQUIRE(ast.children[0].offset == 0);
  REQUIRE(ast.children[1].offset == 4);             // the call starts at its head
  REQUIRE(ast.children[1].children[1].offset == 6); // bc
}

TEST_CASE("Expression syntax errors", "[expr][parse][robustness]")
{
  for (const char *bad : {"",      "   ",     "(* only a comment *)",
                          "a +",   "a + * b", "* a",
                          "f[a,]", "f[,a]",   "f[a",
                          "(a",    "a)",      "()",
                          "{a,",   "a ^",     "1..2",
                          "1.2.3", "1.",      "a # b",
                          "a_b",   "x__",     "_",
                          "a.",    "a.b.",    "a.b_",
                          "a,b",   "f[a]]",   "\"s\""})
    REQUIRE_THROWS_AS(parse_expr(bad), ParseError);

  REQUIRE_THROWS_WITH(parse_expr("(* never closed"), ContainsSubstring("unterminated comment"));
  REQUIRE_THROWS_WITH(parse_expr("a # b"), ContainsSubstring("unexpected character '#'"));
  REQUIRE_THROWS_WITH(parse_expr("f[a"), ContainsSubstring("expected ']'"));
  REQUIRE_THROWS_WITH(parse_expr("a +"), ContainsSubstring("unexpected end of input"));
  // These look like decrement and increment operators, so they are rejected rather than read as two signs
  REQUIRE_THROWS_WITH(parse_expr("--x"), ContainsSubstring("'--' is not supported"));
  REQUIRE_THROWS_WITH(parse_expr("a--b"), ContainsSubstring("'--' is not supported"));
  REQUIRE_THROWS_WITH(parse_expr("++x"), ContainsSubstring("'++' is not supported"));
}

TEST_CASE("Expression errors point at the problem", "[expr][parse][robustness]")
{
  const ParseError error = error_of("a +\n  * b");
  REQUIRE(error.line == 2);
  REQUIRE(error.column == 3);
  REQUIRE(error.offset == 6);
  // The message quotes the offending line and marks the column
  REQUIRE_THROWS_WITH(parse_expr("a +\n  * b"),
                      ContainsSubstring("line 2, column 3") && ContainsSubstring("\n    * b\n    ^"));
}

TEST_CASE("Expression nesting is bounded", "[expr][parse][robustness]")
{
  const std::string ok = std::string(100, '(') + "x" + std::string(100, ')');
  REQUIRE(full(ok) == "x");
  const std::string deep = std::string(10000, '(') + "x" + std::string(10000, ')');
  REQUIRE_THROWS_WITH(parse_expr(deep), ContainsSubstring("nested too deeply"));
}
