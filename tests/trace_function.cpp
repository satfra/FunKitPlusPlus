#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <string>
#include <vector>

#include "../source/emit/trace_function.hpp"
#include "compiled.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::NumberType;
using Kind = FunKit::Operation::Kind;

TEST_CASE("Common factors of a trace with a table are written once", "[emit][tables]")
{
  // The trace  1/(l^2 + s^2) (2 f g s^2 + 5 f s^2 + f^2 (3 l s + 5 l^2)) + 2 g  for dressings f and g
  FunKit::ScalarPool pool;
  const FunKit::ScalarId l = pool.symbol("L"), s = pool.symbol("P"), q2 = pool.add({pool.mul(l, l), pool.mul(s, s)});
  const std::vector<FunKit::ScalarId> inputs{pool.symbol("f"), pool.symbol("g"), pool.pow(q2, FunKit::Rational(-1))};
  const FunKit::TraceFromTable table{{2, 3, 5},
                                     {{Kind::Constant, 0}, {Kind::Constant, 1}, {Kind::Constant, 2}},
                                     {{false, {0, 1}, {{2, 1}}, 2, 0, {0}},
                                      {false, {0}, {{2, 1}}, 2, 0, {2}},
                                      {false, {0, 0}, {{2, 1}}, 2, 1, {1, 2}},
                                      {false, {1}, {}, 0, 0, {0}}}};
  const FunKit::TableFunctions functions =
      write_table_functions(table, false, {l, s}, inputs, pool, NumberType::Double);
  REQUIRE(functions.trace_arguments == inputs);

  std::string body;
  for (const std::string &line : functions.trace)
    body += line + "\n";
  // For l <= s, with r = l/s; these are 14 operations, with the two in polynomial()
  CHECK_THAT(body,
             ContainsSubstring("return ((a[0 * stride] * x_2 + a[1 * stride]) * x_1 + polynomial<2>(a + 2 * stride, "
                               "stride, r) * x_1 * x_1 * r) * (s * s * x_3) + a[4 * stride] * x_2;"));
  // For s <= l, with r = s/l, there is one more
  CHECK(functions.trace_operations == 14 + 15);

  // The coefficients are 2, 5, 3, 5 and 2
  const std::vector<double> results = run_program(R"cpp(
#include <cstddef>
#include <cstdio>
#include <initializer_list>
template <int n> double polynomial(const double *a, std::ptrdiff_t stride, double r)
{
  double sum = a[(n - 1) * stride];
  for (int i = n - 2; i >= 0; --i) sum = sum * r + a[i * stride];
  return sum;
}
double trace(const double *a, std::ptrdiff_t stride, double l, double s, double x_1, double x_2, double x_3)
{
)cpp" + body + R"cpp(}
int main()
{
  const double a[] = {2, 5, 3, 5, 2}, f = 0.7, g = -1.3;
  for (const double l : {0.1, 2., 30.}) {
    const double s = 1.9, q2 = l * l + s * s;
    std::printf("%.17g %.17g\n", trace(a, 1, l, s, f, g, 1 / q2),
                (2 * f * g * s * s + 5 * f * s * s + f * f * (3 * l * s + 5 * l * l)) / q2 + 2 * g);
  }
}
)cpp");
  REQUIRE(results.size() == 6);
  for (std::size_t i = 0; i < results.size(); i += 2)
    CHECK(std::abs(results[i] - results[i + 1]) < 1e-14);
}
