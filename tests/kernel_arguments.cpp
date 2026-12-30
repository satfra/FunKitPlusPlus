#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <complex>
#include <string>
#include <vector>

#include "emit/kernel_arguments.hpp"
#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;

namespace
{
  // A kernel without traces, whose inputs are the scalars of a test
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(
        write_tmp("funkit_kernel_arguments_test.toml", "include = [\"" FUNKIT_DATA_DIR "/frames/symmetricPoint4.toml\"]"
                                                       R"toml(
equation = [ { name = "E", terms = [ ] } ]
[spacetime]
heat_bath = true
[symbols]
parameters = ["T", "k", "m2"]
functions = ["ZA[p]", "RA[x, y]", "mu[x]"]
[frame.prop]
loop = ["w", "L", "cosL"]
external = ["P"]
[frame.prop.momenta]
p   = ["0", "P", "0", "0"]
l1  = ["w", "L cosL", "L Sqrt[1 - cosL^2]", "0"]
lf1 = ["w + Pi T", "L cosL", "L Sqrt[1 - cosL^2]", "0"]
q0  = ["0", "0", "0", "0"]
qm  = ["mu[k]", "0", "0", "0"]
[frame.triangle]
loop = ["L", "cos1"]
external = ["S0", "S1", "SPhi"]
[frame.triangle.momenta]
p1 = ["0", "S0 Sqrt[1 - S1 Sin[SPhi]]", "0", "0"]
p2 = ["0", "-S0 Sqrt[1 - S1 Sin[SPhi]]/2 - Sqrt[3]/2 S0 S1 Cos[SPhi]/Sqrt[1 - S1 Sin[SPhi]]", "-Sqrt[3]/2 S0 Sqrt[1 - S1^2]/Sqrt[1 - S1 Sin[SPhi]]", "0"]
l1 = ["0", "L cos1", "L Sqrt[1 - cos1^2]", "0"]
)toml")));
    FunKit::KernelSpec spec{
        "test", {}, FunKit::TraceBackend::Form, *setup.theory->find_frame("prop"), {}, {{"T"}, {"k"}, {"ZA"}, {"RA"}}};
    FunKit::TracedKernel kernel{setup.theory->pool, {}, {}, {}};

    FunKit::ScalarId scalar(const std::string &text)
    {
      FunKit::ElaborationContext context{{"p", "l1", "lf1", "q0", "qm", "p1", "p2", "p3", "p4"}};
      return FunKit::Elaborator(*setup.theory, context, kernel.scalars).scalar(FunKit::parse_expr(text));
    }

    // The scalar in the arguments of the kernel
    std::string expressed(const std::string &text)
    {
      kernel.inputs = {scalar(text)};
      express_in_arguments(kernel, spec, *setup.theory, form());
      return kernel.scalars.to_text(kernel.inputs[0]);
    }

    // The text of a scalar that is written in the variables already
    std::string expected(const std::string &text)
    {
      FunKit::Theory extended = *setup.theory;
      for (const char *variable : {"w", "L", "cosL", "P", "cos1", "cos2", "phi", "S0", "S1", "SPhi"})
        extended.symbols.add_value(variable, kernel.scalars.symbol(variable), "the test");
      return kernel.scalars.to_text(FunKit::Elaborator(extended, {}, kernel.scalars).scalar(FunKit::parse_expr(text)));
    }
  };
} // namespace

TEST_CASE("Scalar products are computed from the frame", "[emit][kernel_arguments]")
{
  Fixture f;
  const auto check = [&](const std::string &text, const std::string &result) {
    INFO(text);
    const std::string value = f.expressed(text);
    CHECK(value == f.expected(result));
  };
  check("sps[l1, l1]", "L^2");
  check("sp[l1, l1]", "w^2 + L^2");
  check("sp[l1, p]", "L P cosL");
  check("sp[l1 - p, l1 - p]", "w^2 + L^2 - 2 L P cosL + P^2");
  check("sp[lf1, p]/sp[p, p]", "L cosL/P");
  check("sps[2 l1 - p, p]", "2 L P cosL - P^2");
  check("sp[lf1, lf1]", "w^2 + 2 Pi T w + Pi^2 T^2 + L^2");
  check("ZA[Sqrt[sps[l1, l1]]] + T", "ZA[Sqrt[L^2]] + T");
}

TEST_CASE("Component 0 and vanishing momenta", "[emit][kernel_arguments]")
{
  Fixture f;
  FunKit::ScalarPool &pool = f.kernel.scalars;
  const auto component = [&](const char *momentum) {
    return pool.call("vec", {pool.symbol(momentum), pool.number(0)});
  };
  f.kernel.inputs = {component("lf1"), component("p"), f.scalar("sp[q0, l1]")};
  f.kernel.traces.resize(1);
  f.kernel.outputs = {{"a", {{f.scalar("I sp[p, p]"), 0}, {f.scalar("sp[q0, p]"), 0}}}};
  express_in_arguments(f.kernel, f.spec, *f.setup.theory, form());
  CHECK(pool.to_text(f.kernel.inputs[0]) == f.expected("w + Pi T"));
  CHECK(pool.to_text(f.kernel.inputs[1]) == "0");
  CHECK(pool.to_text(f.kernel.inputs[2]) == "0");
  REQUIRE(f.kernel.outputs[0].terms.size() == 1);
  CHECK(pool.to_text(f.kernel.outputs[0].terms[0].coefficient) == f.expected("I P^2"));
}

TEST_CASE("Angles drop out of squares", "[emit][kernel_arguments]")
{
  Fixture f;
  f.spec.frame = *f.setup.theory->find_frame("symmetricPoint4");
  CHECK(f.expressed("sp[l1, l1]") == "L^2");
  CHECK(f.expressed("sp[p1, p1]") == "P^2");
  CHECK(f.expressed("sp[p1, p2]/sp[p1, p1]") == "-1/3");
  CHECK(f.expressed("sp[l1, p1]") == f.expected("L P cos2 Sqrt[1 - cos1^2]"));
}

// p1, p2 and p3 = -p1 - p2 are a triangle with p1^2 + p2^2 + p3^2 = 3 S0^2. Written in components, the squares of p2
// and p3 contain 1/(1 - S1 Sin[SPhi]), which is large where p1 is small.
TEST_CASE("Common factors cancel in products of momenta", "[emit][kernel_arguments]")
{
  Fixture f;
  f.spec.frame = *f.setup.theory->find_frame("triangle");
  const auto check = [&](const std::string &text, const std::string &result) {
    INFO(text);
    const std::string value = f.expressed(text);
    CHECK(value == f.expected(result));
  };
  const std::string p2_squared = "S0^2 (2 + S1 Sin[SPhi] + Sqrt[3] S1 Cos[SPhi])/2";
  check("sp[p1, p1]", "S0^2 (1 - S1 Sin[SPhi])");
  check("sp[p2, p2]", p2_squared);
  check("sp[p1 + p2, p1 + p2]", "S0^2 (2 + S1 Sin[SPhi] - Sqrt[3] S1 Cos[SPhi])/2");
  // The loop momentum stays apart
  check("sp[p2 + l1, p2 + l1] - 2 sp[p2, l1]", p2_squared + " + L^2");
  // Normalisations of projectors. The second is a sum of positive terms, which would nearly cancel if multiplied out.
  check("ZA[k]/(sp[p1, p2]^2 - sp[p1, p1] sp[p2, p2])", "-4/3 ZA[k]/(S0^4 (1 - S1) (1 + S1))");
  check("sp[p1, p2]", "-1/2 S0^2 (1 - S1 Sin[SPhi] + Sqrt[3] S1 Cos[SPhi])");
  check("1/(sp[p1, p2]^4 + sp[p1, p1]^2 sp[p2, p2]^2)",
        "16/(S0^8 ((1 - S1 Sin[SPhi] + Sqrt[3] S1 Cos[SPhi])^4 +"
        " 4 (1 - S1 Sin[SPhi])^2 (2 + S1 Sin[SPhi] + Sqrt[3] S1 Cos[SPhi])^2))");
}

TEST_CASE("Only positive factors are taken out of roots", "[emit][kernel_arguments]")
{
  Fixture f;
  f.spec.frame.parameters = {"T"};
  const auto check = [&](const std::string &text, const std::string &result) {
    INFO(text);
    const std::string value = f.expressed(text);
    CHECK(value == f.expected(result));
  };
  // The first term is negative in one of them
  check("Sqrt[2/3 (2 sps[lf1, lf1] - sp[lf1, lf1])]", "Sqrt[2/3] Sqrt[L^2 - w^2 - 2 Pi T w - Pi^2 T^2]");
  check("Sqrt[2/3 (sp[lf1, lf1] - 2 sps[lf1, lf1])]", "Sqrt[2/3] Sqrt[w^2 + 2 Pi T w + Pi^2 T^2 - L^2]");
  check("Sqrt[sps[lf1, lf1] sp[lf1, lf1] - sps[lf1, lf1]^2]", "Sqrt[L^2] Sqrt[w^2 + 2 Pi T w + Pi^2 T^2]");
}

TEST_CASE("Values are put into the components", "[emit][kernel_arguments]")
{
  Fixture f;
  f.spec.values = {{"T", FunKit::Rational(1, 2)}};
  f.spec.arguments = {};
  CHECK(f.expressed("sp[lf1, lf1] - sps[lf1, lf1]") == f.expected("(2 w + Pi)^2/4"));
}

TEST_CASE("Undeclared names", "[emit][kernel_arguments]")
{
  Fixture f;
  f.spec.arguments = {{.name = "k"}};
  REQUIRE_THROWS_AS(f.expressed("m2 + k ZA[T]"), FunKit::InputError);
  REQUIRE_THROWS_WITH(f.expressed("m2 + k ZA[T] + m2 Exp[Pi]"), ContainsSubstring("kernel 'test'") &&
                                                                    ContainsSubstring("T, ZA, m2") &&
                                                                    ContainsSubstring("'arguments'"));
  // Names that come from the frame only
  REQUIRE_THROWS_WITH(f.expressed("sp[qm, l1]"), ContainsSubstring("mu"));
  REQUIRE_NOTHROW(f.expressed("sp[l1, p] + k"));
}

TEST_CASE("Momenta a kernel cannot be written at", "[emit][kernel_arguments]")
{
  Fixture f;
  REQUIRE_THROWS_WITH(f.expressed("1/sp[q0, q0]"),
                      ContainsSubstring("kernel 'test'") && ContainsSubstring("division by zero"));
  REQUIRE_THROWS_WITH(f.expressed("sp[p1, l1]"), ContainsSubstring("the frame 'prop' has no momentum 'p1'"));
}
