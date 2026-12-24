#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <functional>
#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/named_scalars.hpp"
#include "write_tmp.hpp"

namespace
{
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_named_scalars_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["g", "m"]
functions = ["ZA[p]", "RA[p2]"]
)toml")));
    FunKit::ScalarPool pool = setup.theory->pool;
    FunKit::Elaborator elaborator{
        *setup.theory, {{"p", "l1"}, {{"d1", {FunKit::IndexSpace::Dirac}}, {"d2", {FunKit::IndexSpace::Dirac}}}}, pool};
    FunKit::NamedScalars names;

    FunKit::ScalarId scalar(const std::string &text) { return elaborator.scalar(FunKit::parse_expr(text)); }
    std::string product(const std::string &text) { return pool.to_text(names.product(scalar(text), pool)); }
    std::string definition(std::size_t i) const { return pool.to_text(names.scalars().at(i).definition); }

    // The value of a scalar, with an arbitrary number for each parameter and function call, and the definitions put in
    std::complex<double> value(FunKit::ScalarId id) const
    {
      for (const auto &[symbol, definition] : names.scalars())
        if (id == symbol) return value(definition);
      const FunKit::ScalarNode node = pool.node(id);
      const auto number = [](const FunKit::Rational &r) { return double(r.num()) / double(r.den()); };
      std::complex<double> result = number(node.number);
      switch (node.kind) {
      case FunKit::ScalarKind::Number:
        return result;
      case FunKit::ScalarKind::Imag:
        return {0, 1};
      case FunKit::ScalarKind::Symbol:
      case FunKit::ScalarKind::Call:
        return 1.5 + double(std::hash<std::string>{}(pool.to_text(id)) % 1000) / 1000;
      case FunKit::ScalarKind::Add:
        for (std::size_t i = 0; i < node.args.size(); ++i)
          result += number(node.weights[i]) * value(node.args[i]);
        return result;
      case FunKit::ScalarKind::Mul:
        for (std::size_t i = 0; i < node.args.size(); ++i)
          result *= std::pow(value(node.args[i]), number(node.weights[i]));
        return result;
      case FunKit::ScalarKind::Pow:
        return std::pow(value(node.args[0]), value(node.args[1]));
      }
      return 0;
    }
  };
} // namespace

TEST_CASE("Products of numbers, scalar products and single dressings stay", "[trace][named_scalars]")
{
  Fixture f;
  for (const std::string text : {"3/2", "I", "g", "ZA[pabs[p]]", "sp[p, l1]", "-2 I g^2 ZA[pabs[p]] sp[l1, l1]^2",
                                 "g/sp[l1, l1]", "sp[p, p]/sp[l1, l1]^2"})
    REQUIRE(f.product(text) == f.pool.to_text(f.scalar(text)));
  REQUIRE(f.names.scalars().empty());
}

TEST_CASE("Composite factors get a symbol", "[trace][named_scalars]")
{
  Fixture f;
  REQUIRE(f.product("sp[l1, l1] (ZA[pabs[l1]] + RA[sp[l1, l1]])") == "sp[l1, l1] S$1");
  REQUIRE(f.names.scalars()[0].definition == f.scalar("ZA[pabs[l1]] + RA[sp[l1, l1]]"));
  // The same one again, and with a common number
  REQUIRE(f.product("g (ZA[pabs[l1]] + RA[sp[l1, l1]])") == "g S$1");
  REQUIRE(f.product("-2 ZA[pabs[l1]] - 2 RA[sp[l1, l1]]") == "-2 S$1");
  REQUIRE(f.product("I (-2 ZA[pabs[l1]] - 2 RA[sp[l1, l1]])") == "-2 I S$1");
  // At another momentum it is another one; each factor has its own symbol
  REQUIRE(f.product("(ZA[pabs[p]] + RA[sp[p, p]]) (ZA[pabs[l1]] + RA[sp[l1, l1]])/sp[p, p]") == "S$1 S$2/sp[p, p]");
  REQUIRE(f.names.scalars().size() == 2);
}

TEST_CASE("Powers other than products are composite", "[trace][named_scalars]")
{
  Fixture f;
  REQUIRE(f.product("g/(sp[p, p] + m^2)^2") == "g S$1");
  REQUIRE(f.definition(0) == f.pool.to_text(f.scalar("1/(sp[p, p] + m^2)^2")));
  REQUIRE(f.product("g/ZA[pabs[p]]") == "g S$2");
  REQUIRE(f.product("Sqrt[sp[p, p]]") == "S$3");
  REQUIRE(f.product("g^m") == "S$4");
}

TEST_CASE("The products have the value of the scalar", "[trace][named_scalars]")
{
  Fixture f;
  for (const std::string text :
       {"-3 I sp[p, l1] (2 g - 4 ZA[pabs[p]] + 1)/(sp[l1, l1] (6 g + 9 m)^2)", "(1 - g)^3 (g - 1)/2",
        "Sqrt[2] g^(3/2) (-g - m)^(1/2)", "g^m/(ZA[pabs[p]] ZA[pabs[l1]]^2)", "Exp[-g] (3 + 5 m) (3 + 5 m + g)"}) {
    const FunKit::ScalarId scalar = f.scalar(text);
    const auto expected = f.value(scalar), found = f.value(f.names.product(scalar, f.pool));
    INFO(text);
    REQUIRE(std::abs(found - expected) < 1e-12 * std::abs(expected));
  }
}

TEST_CASE("The coefficients inside the sums of a closed term are named", "[trace][named_scalars]")
{
  Fixture f;
  const auto sum = [&](const std::string &text) { return f.elaborator.tensor(FunKit::parse_expr(text)); };
  auto terms = FunKit::close(
      std::vector{sum("(g + m) slash[p, d1, d2] + (ZA[pabs[p]] + g) delta[d1, d2]"), sum("(g + m) delta[d2, d1]")},
      *f.setup.theory, f.pool);
  REQUIRE(terms.size() == 1);
  FunKit::name_scalars(terms[0], f.names, f.pool);
  REQUIRE(FunKit::to_text(terms, f.pool, *f.setup.theory) ==
          "g + m | Lorentz, Dirac: (S$1 slash[p, d1, d2] + S$2 delta[d1, d2]) (delta[d2, d1])");
}

TEST_CASE("A complex coefficient becomes a real and an imaginary term", "[trace][named_scalars]")
{
  Fixture f;
  const auto sum = [&](const std::string &text) { return f.elaborator.tensor(FunKit::parse_expr(text)); };
  auto terms = FunKit::close(
      std::vector{sum("(I g + I m) slash[p, d1, d2] + (ZA[pabs[p]] + m + 2 I g) delta[d1, d2]"), sum("delta[d2, d1]")},
      *f.setup.theory, f.pool);
  REQUIRE(terms.size() == 1);
  FunKit::name_scalars(terms[0], f.names, f.pool);
  REQUIRE(FunKit::to_text(terms, f.pool, *f.setup.theory) ==
          "1 | Lorentz, Dirac: (I S$1 slash[p, d1, d2] + S$2 delta[d1, d2] + 2 I g delta[d1, d2]) (delta[d2, d1])");
  REQUIRE(f.names.scalars()[0].definition == f.scalar("g + m"));
  REQUIRE(f.names.scalars()[1].definition == f.scalar("ZA[pabs[p]] + m"));
}
