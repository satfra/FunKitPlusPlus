#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <complex>
#include <map>
#include <string>

#include "../source/trace/form_output.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Operation;
using Kind = FunKit::Operation::Kind;

namespace
{
  struct Result {
    FunKit::TraceResult trace;
    std::complex<double> value;
  };

  // Reads a text with the inputs x1 = 2, x2 = -3, x3 = 5
  Result read(const std::string &text)
  {
    FunKit::TracedKernel kernel;
    for (const char *name : {"x1", "x2", "x3"})
      kernel.inputs.push_back(kernel.scalars.symbol(name));
    kernel.traces.push_back(FunKit::read_form_output(text, [](const std::string &name) {
      return std::map<std::string, FunKit::PosIdx>{{"x1", 0}, {"x2", 1}, {"x3", 2}}.at(name);
    }));
    kernel.outputs.push_back({"trace", {{kernel.scalars.number(1), 0}}});
    return {kernel.traces[0], evaluate(kernel, {{{"x1", 2.}, {"x2", -3.}, {"x3", 5.}}, {}, {}})[0]};
  }

  std::size_t count(const Result &result, Kind kind)
  {
    std::size_t n = 0;
    for (const Operation &operation : result.trace.operations)
      n += operation.kind == kind;
    return n;
  }
} // namespace

TEST_CASE("Reading what FORM writes", "[trace][form_output]")
{
  // As FORM writes it, with names that are assigned twice and line breaks
  const Result result = read("      Z1_=x3*x1^2;\n      Z2_=x2^2;\n      Z1_=Z1_ + 1/2*Z2_;\n      Z1_=3*x2*Z1_;\n\n"
                             "real=Z1_ +\n      x1;\nimaginary= 0;\n");
  REQUIRE(result.value == 3 * -3 * (20 + 4.5) + 2);
  REQUIRE_FALSE(result.trace.imaginary);

  REQUIRE(read("real=x1 - x2*x3 - 2*x1^3*x3;imaginary= - x1;").value == std::complex<double>(2 + 15 - 80, -2));
  REQUIRE(read("real= - x1 - x2 - 7/2;imaginary=(x1 + x3)*(x1 - x3)^5;").value == std::complex<double>(-2.5, -1701));
  REQUIRE(read("real=x1^7;imaginary=0;").value == 128.);
  // More digits than an integer has, also over two lines
  REQUIRE(read("real=1234567890123456789012\\\n      34567890;imaginary=1/3;").value ==
          std::complex<double>(123456789012345678901234567890., 1. / 3));
}

TEST_CASE("Zero and constant traces", "[trace][form_output]")
{
  const Result zero = read("real= 0;imaginary= 0;");
  REQUIRE(zero.trace.operations.empty());
  REQUIRE_FALSE(zero.trace.real);
  REQUIRE(zero.value == 0.);
  REQUIRE(read("Z1_=2;real=3*Z1_;imaginary= 0;").value == 6.);
}

TEST_CASE("Few operations", "[trace][form_output]")
{
  // Products become part of a sum
  const Result sum = read("real=x1*x2 + x3 + 2*x1;imaginary=0;");
  REQUIRE(sum.value == 3.);
  REQUIRE(count(sum, Kind::MultiplyAdd) == 2);
  REQUIRE(count(sum, Kind::Multiply) + count(sum, Kind::Add) == 0);
  // Differences need no negation
  const Result difference = read("real= - x1 + x2*x3;imaginary=x1 - x2*x3;");
  REQUIRE(difference.value == std::complex<double>(-17, 17));
  REQUIRE(count(difference, Kind::Negate) == 0);
  // Equal operations and inputs are listed once
  const Result twice = read("real=x1^4*x2;imaginary=x1^4 + x3;");
  REQUIRE(count(twice, Kind::Input) == 3);
  REQUIRE(count(twice, Kind::Multiply) == 3);
  REQUIRE(twice.value == std::complex<double>(-48, 21));
}

TEST_CASE("Output that is no polynomial is an error", "[trace][form_output]")
{
  REQUIRE_THROWS_WITH(read("real=e[1];imaginary=0;"), ContainsSubstring("no sum, product or integer power"));
  REQUIRE_THROWS_WITH(read("real=x1^-1;imaginary=0;"), ContainsSubstring("negative power"));
  REQUIRE_THROWS_WITH(read("real=x1^x2;imaginary=0;"), ContainsSubstring("x1^x2"));
  REQUIRE_THROWS_WITH(read("real=x1"), ContainsSubstring("real=x1"));
  REQUIRE_THROWS_WITH(read("real=x1;"), ContainsSubstring("does not assign 'imaginary'"));
}
