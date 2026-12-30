#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/cancel_powers.hpp"
#include "trace/scalar_value.hpp"
#include "write_tmp.hpp"

using Kind = FunKit::Operation::Kind;

namespace
{
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_cancel_powers_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["rho", "a", "b"]
functions = ["h[p]"]
)toml")));
    FunKit::TracedKernel kernel{setup.theory->pool, {}, {}, {}};

    FunKit::ScalarId scalar(const std::string &text)
    {
      return FunKit::Elaborator(*setup.theory, {{"p"}}, kernel.scalars).scalar(FunKit::parse_expr(text));
    }
    std::vector<std::complex<double>> values(double rho, bool with_tables = false) const
    {
      const FunKit::EvaluationPoint point{
          {{"rho", rho}, {"a", 2.}, {"b", -3.}}, {{"h", [](std::span<const double> x) { return 1 + x[0]; }}}, {}};
      return evaluate(kernel, point, with_tables);
    }
    std::string coefficient(std::size_t output, std::size_t term = 0) const
    {
      return kernel.scalars.to_text(kernel.outputs.at(output).terms.at(term).coefficient);
    }
    // Cancels, and checks that this keeps the values
    void cancel()
    {
      const auto before = values(0.7);
      cancel_powers(kernel);
      const auto after = values(0.7);
      REQUIRE(before.size() == after.size());
      for (std::size_t i = 0; i < before.size(); ++i)
        CHECK(std::abs(after[i] - before[i]) < 1e-14 * std::abs(before[i]));
    }
  };
} // namespace

TEST_CASE("A division cancels against a trace", "[trace][cancel_powers]")
{
  Fixture f;
  f.kernel.inputs = {f.scalar("Sqrt[rho]"), f.scalar("h[a]"), f.scalar("3 rho a + rho^2"), f.scalar("b")};
  // rho^(1/2) h b - (rho^(1/2) h)^2 rho^(1/2) + (3 rho a + rho^2) b
  f.kernel.traces = {{{},
                      {{Kind::Input, 0},
                       {Kind::Input, 1},
                       {Kind::Multiply, 0, 1},
                       {Kind::Input, 3},
                       {Kind::Multiply, 2, 3},
                       {Kind::Multiply, 2, 2},
                       {Kind::Multiply, 5, 0},
                       {Kind::Subtract, 4, 6},
                       {Kind::Input, 2},
                       {Kind::MultiplyAdd, 8, 3, 7}},
                      9,
                      {}}};
  f.kernel.outputs = {{"x", {{f.scalar("a/Sqrt[rho]"), 0}}}, {"y", {{f.scalar("b"), 0}}}};
  f.cancel();
  CHECK(f.coefficient(0) == "a");
  CHECK(f.coefficient(1) == "rho^(1/2) b");
  // a h b, where h(a) = 3
  CHECK(std::abs(f.values(0)[0] - (-18.)) < 1e-14);
}

TEST_CASE("Only what the whole trace has as a factor cancels", "[trace][cancel_powers]")
{
  Fixture f;
  f.kernel.inputs = {f.scalar("rho"), f.scalar("h[rho]"), f.scalar("b/rho")};
  const auto coefficient_with = [&](const std::string &divided, const FunKit::TraceResult &trace) {
    f.kernel.traces = {trace};
    f.kernel.outputs = {{"x", {{f.scalar(divided), 0}}}};
    f.cancel();
    return f.coefficient(0);
  };
  // rho + 2, rho h, rho h with an imaginary part 2, rho^3 (b/rho), and rho itself
  CHECK(coefficient_with("1/rho", {{2.}, {{Kind::Input, 0}, {Kind::Constant, 0}, {Kind::Add, 0, 1}}, 2, {}}) ==
        "1/rho");
  const std::vector<FunKit::Operation> product{
      {Kind::Input, 0}, {Kind::Input, 1}, {Kind::Multiply, 0, 1}, {Kind::Constant, 0}};
  CHECK(coefficient_with("1/rho^2", {{2.}, product, 2, {}}) == "1/rho");
  CHECK(coefficient_with("1/rho", {{2.}, product, 2, 3}) == "1/rho");
  CHECK(coefficient_with("1/rho^2 + a/rho", {{},
                                             {{Kind::Input, 0},
                                              {Kind::Input, 2},
                                              {Kind::Multiply, 0, 0},
                                              {Kind::Multiply, 1, 2},
                                              {Kind::Negate, 3},
                                              {Kind::Multiply, 4, 0}},
                                             5,
                                             {}}) == "1 + rho a");
  CHECK(coefficient_with("a/rho", {{}, {{Kind::Input, 0}}, 0, {}}) == "a");
  // Nothing to cancel
  CHECK(coefficient_with("a rho", {{}, {{Kind::Input, 0}}, 0, {}}) == "rho a");
}

TEST_CASE("A division cancels within a coefficient", "[trace][cancel_powers]")
{
  Fixture f;
  f.kernel.inputs = {f.scalar("b")};
  f.kernel.traces = {{{}, {{Kind::Input, 0}}, 0, {}}};
  f.kernel.outputs = {{"x", {{f.scalar("(a Sqrt[rho] + b rho)/Sqrt[rho]"), 0}}}};
  f.cancel();
  CHECK(f.coefficient(0) == "a + rho^(1/2) b");
}

TEST_CASE("Some divisions can be kept", "[trace][cancel_powers]")
{
  Fixture f;
  f.kernel.inputs = {f.scalar("rho a")};
  f.kernel.traces = {{{}, {{Kind::Input, 0}}, 0, {}}};
  f.kernel.outputs = {{"x", {{f.scalar("1/(rho a)"), 0}}}};
  cancel_powers(f.kernel, {f.scalar("rho")});
  CHECK(f.coefficient(0) == "1/rho");
}

TEST_CASE("A division also cancels in the table of a trace", "[trace][cancel_powers]")
{
  Fixture f;
  // rho h L (2 L + b L), with b from the table
  f.kernel.inputs = {f.scalar("rho"), f.scalar("h[a]"), f.scalar("a"), f.scalar("b")};
  f.kernel.lengths = {f.scalar("a"), {}};
  f.kernel.traces = {{{2.},
                      {{Kind::Input, 0},
                       {Kind::Input, 1},
                       {Kind::Input, 2},
                       {Kind::Input, 3},
                       {Kind::Constant, 0},
                       {Kind::Add, 3, 4},
                       {Kind::Multiply, 0, 1},
                       {Kind::Multiply, 2, 2},
                       {Kind::Multiply, 6, 7},
                       {Kind::Multiply, 8, 5}},
                      9,
                      {}}};
  const FunKit::TraceFromTable table{
      {2.}, {{Kind::Constant, 0}, {Kind::Input, 3}, {Kind::Add, 0, 1}}, {{false, {0, 1}, {}, 2, 2, {2}}}};
  f.kernel.tables = {table};
  f.kernel.outputs = {{"x", {{f.scalar("1/rho"), 0}}}};
  f.cancel();
  CHECK(f.coefficient(0) == "1");
  CHECK(std::abs(f.values(0)[0] - (-12.)) < 1e-14);
  CHECK(std::abs(f.values(0, true)[0] - (-12.)) < 1e-14);

  // The length a is not a factor of the parts of the table
  f.kernel.outputs = {{"x", {{f.scalar("1/a"), 0}}}};
  f.cancel();
  CHECK(f.coefficient(0) == "1/a");
}
