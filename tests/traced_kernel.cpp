#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <complex>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/scalar_value.hpp"
#include "trace/traced_kernel.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Operation;
using Kind = FunKit::Operation::Kind;
using Complex = std::complex<double>;

namespace
{
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_traced_kernel_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[spacetime]
heat_bath = true
[symbols]
parameters = ["a", "b"]
functions = ["ZA[p]", "V[x, y]"]
)toml")));
    FunKit::ScalarPool pool = setup.theory->pool;
    FunKit::EvaluationPoint point{{{"a", 2.}, {"b", -3.}},
                                  {{"ZA", [](std::span<const double> x) { return 1 + x[0] * x[0]; }},
                                   {"V", [](std::span<const double> x) { return x[0] - 10 * x[1]; }}},
                                  {{"p", {1, 2, 0, 0}}, {"l1", {3, -1, 4, 0}}}};

    FunKit::ScalarId scalar(const std::string &text)
    {
      return FunKit::Elaborator(*setup.theory, {{"p", "l1"}}, pool).scalar(FunKit::parse_expr(text));
    }
    Complex value(const std::string &text)
    {
      const FunKit::ScalarId id = scalar(text);
      return FunKit::ScalarEvaluator(pool, point)(id);
    }
  };

  bool close_to(Complex a, Complex b) { return std::abs(a - b) <= 1e-14 * std::abs(b); }
} // namespace

TEST_CASE("The value of a scalar", "[trace][scalar_value]")
{
  Fixture f;
  REQUIRE(f.value("3/2") == 1.5);
  REQUIRE(f.value("a^3 b - 1/2") == -24.5);
  REQUIRE(f.value("I^2 a + I b") == Complex(-2, -3));
  REQUIRE(f.value("1/(a + b)^2") == 1.);
  REQUIRE(close_to(f.value("2 Pi"), 2 * std::numbers::pi));
  REQUIRE(close_to(f.value("Sqrt[a] Exp[b] + Log[a] Sin[b]/Cos[b] - Tan[b] + Abs[b]"),
                   std::sqrt(2.) * std::exp(-3.) + std::log(2.) * std::tan(-3.) - std::tan(-3.) + 3));
  REQUIRE(close_to(f.value("a^b"), 0.125));
  REQUIRE(close_to(f.value("ArcTan[b, a]"), std::numbers::pi - std::atan(2. / 3)));
  REQUIRE(f.value("V[a, b]") == 32.);

  // Scalar products, with component 0 and without
  REQUIRE(f.value("sp[p, l1]") == 1.);
  REQUIRE(f.value("sps[p, l1]") == -2.);
  REQUIRE(f.value("sp[p - 2 l1, p - 2 l1]") == 105.);
  REQUIRE(close_to(f.value("ZA[pabs[p]]/sp[l1, l1]"), 6. / 26));

  // The frequency
  const FunKit::ScalarId l1 = f.pool.symbol("l1");
  const auto component = [&](int i) { return f.pool.call("vec", {l1, f.pool.number(i)}); };
  REQUIRE(FunKit::ScalarEvaluator(f.pool, f.point)(component(0)) == 3.);
  REQUIRE_THROWS_WITH(FunKit::ScalarEvaluator(f.pool, f.point)(component(4)), ContainsSubstring("no component 4"));
}

TEST_CASE("A scalar with something that has no value is an error", "[trace][scalar_value]")
{
  Fixture f;
  f.point.symbols.erase("b");
  f.point.functions.erase("ZA");
  f.point.momenta.erase("l1");
  REQUIRE(f.value("a") == 2.);
  REQUIRE_THROWS_WITH(f.value("a + b"), "The symbol 'b' has no value.");
  REQUIRE_THROWS_WITH(f.value("ZA[a]"), "The function 'ZA' has no value.");
  REQUIRE_THROWS_WITH(f.value("sp[p, p - l1]"), ContainsSubstring("l1") && ContainsSubstring("has no value."));
  REQUIRE_THROWS_WITH(f.value("V[a, I]"), ContainsSubstring("'V' has a complex argument"));
}

TEST_CASE("The value of a traced kernel", "[trace][traced_kernel]")
{
  Fixture f;
  // 4 a^2 sp[l1, p] + 4 b^2, and I times (V[a, b] - 4)
  FunKit::TracedKernel kernel;
  const FunKit::ScalarId a = f.scalar("a"), b = f.scalar("b"), lp = f.scalar("sp[l1, p]"), v = f.scalar("V[a, b]");
  const FunKit::ScalarId factor = f.scalar("I ZA[a]"), minus = f.scalar("-2");
  kernel.scalars = f.pool;
  kernel.inputs = {a, b, lp, v};
  kernel.traces.push_back({{4},
                           {{Kind::Input, 0},
                            {Kind::Input, 1},
                            {Kind::Input, 2},
                            {Kind::Multiply, 0, 0},
                            {Kind::Multiply, 1, 1},
                            {Kind::MultiplyAdd, 3, 2, 4},
                            {Kind::Constant, 0},
                            {Kind::Multiply, 6, 5}},
                           7,
                           std::nullopt});
  kernel.traces.push_back(
      {{4},
       {{Kind::Input, 3}, {Kind::Constant, 0}, {Kind::Subtract, 0, 1}, {Kind::Negate, 2}, {Kind::Add, 2, 2}},
       3,
       4});
  kernel.outputs = {{"first", {{factor, 0}}},
                    {"both", {{minus, 0}, {factor, 1}}},
                    {"none", {}},
                    {"real part of one term", {{factor, 0}, {factor, 1, true}}}};

  const auto values = FunKit::evaluate(kernel, f.point);
  REQUIRE(values.size() == 4);
  const Complex I{0, 1};
  const double first = 4 * 4 * 1 + 4 * 9;
  const Complex second = -28. + I * 56.;
  REQUIRE(close_to(values[0], 5. * I * first));
  REQUIRE(close_to(values[1], -2 * first + 5. * I * second));
  REQUIRE(values[2] == 0.);
  REQUIRE(close_to(values[3], 5. * I * first + (5. * I * second).real()));
}

TEST_CASE("A traced kernel with a wrong position is an error", "[trace][traced_kernel]")
{
  FunKit::TracedKernel kernel;
  const FunKit::ScalarId one = kernel.scalars.number(1);
  const auto fails = [&](FunKit::TraceResult trace, FunKit::PosIdx used) {
    kernel.traces = {std::move(trace)};
    kernel.outputs = {{"x", {{one, used}}}};
    REQUIRE_THROWS_WITH(FunKit::evaluate(kernel, {}), ContainsSubstring("refers to position"));
  };
  fails({{1}, {{Kind::Constant, 0}, {Kind::Add, 0, 1}}, 1, std::nullopt}, 0); // uses itself
  fails({{1}, {{Kind::Constant, 1}}, 0, std::nullopt}, 0);
  fails({{}, {{Kind::Input, 0}}, 0, std::nullopt}, 0);
  fails({{1}, {{Kind::Constant, 0}}, 1, std::nullopt}, 0);
  fails({{1}, {{Kind::Constant, 0}}, 0, std::nullopt}, 1);
}
