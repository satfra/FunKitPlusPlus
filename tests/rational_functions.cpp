#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <complex>
#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "form.hpp"
#include "trace/rational_functions.hpp"

using FunKit::ScalarId;
using FunKit::ScalarMatrix;

namespace
{
  ScalarId scalar(Fixture &f, const std::string &text)
  {
    return FunKit::Elaborator(*f.setup.theory, {{"p", "l1", "q"}, {}}, f.pool).scalar(FunKit::parse_expr(text));
  }

  ScalarMatrix matrix(Fixture &f, const std::vector<std::vector<std::string>> &rows)
  {
    ScalarMatrix result;
    for (const auto &row : rows) {
      result.emplace_back();
      for (const std::string &text : row)
        result.back().push_back(scalar(f, text));
    }
    return result;
  }

  std::string reduced(Fixture &f, const std::string &text)
  {
    const ScalarId before = scalar(f, text);
    const ScalarId after = FunKit::reduce_fractions(std::vector{before}, form(), f.pool)[0];
    INFO(f.pool.to_text(after));
    REQUIRE(std::abs(f.scalar(before) - f.scalar(after)) < 1e-11 * (1 + std::abs(f.scalar(before))));
    return f.pool.to_text(after);
  }

  // Checks A X = B in numbers
  void check_product(Fixture &f, const ScalarMatrix &A, const ScalarMatrix &X, const ScalarMatrix &B)
  {
    for (std::size_t i = 0; i < A.size(); ++i)
      for (std::size_t j = 0; j < B[i].size(); ++j) {
        Complex sum = 0;
        for (std::size_t k = 0; k < X.size(); ++k)
          sum += f.scalar(A[i][k]) * f.scalar(X[k][j]);
        CHECK(std::abs(sum - f.scalar(B[i][j])) < 1e-10);
      }
  }

  ScalarMatrix unit(Fixture &f, std::size_t n)
  {
    ScalarMatrix result(n, std::vector<ScalarId>(n, f.pool.number(0)));
    for (std::size_t i = 0; i < n; ++i)
      result[i][i] = f.pool.number(1);
    return result;
  }
} // namespace

TEST_CASE("Fractions are reduced", "[trace][rational_functions]")
{
  Fixture f;
  REQUIRE(reduced(f, "(a + b)^2/(a^2 - b^2) - (a + b)/(a - b)") == "0");
  REQUIRE(reduced(f, "(a^2 - b^2)/(2 a + 2 b)") == "a/2 - b/2");
  REQUIRE(reduced(f, "1/a + 1/b - (a + b)/(a b) + 3/2") == "3/2");
  REQUIRE(reduced(f, "1/(1/a + 1/b)") == reduced(f, "a b/(a + b)"));
  // Scalar products of sums, roots and I
  REQUIRE(reduced(f, "sp[p + q, p + q]/(sp[p, p] + sp[q, q] + 2 sp[p, q])") == "1");
  REQUIRE(reduced(f, "Sqrt[b] (a - 1)/(a^2 - 1)") == reduced(f, "Sqrt[b]/(a + 1)"));
  REQUIRE(reduced(f, "(b^(3/2) a + b^(1/2))/b^(1/2)") == "1 + a b");
  REQUIRE(reduced(f, "a/(a + b)^(1/2) + b/(a + b)^(1/2) - (a + b)^(3/2)/(a + b)") == "0");
  REQUIRE(reduced(f, "I (a^2 - 1)/(a + 1)") == reduced(f, "I (a - 1)"));
  REQUIRE(reduced(f, "Z[sp[p, p]]^2/(Z[sp[p, p]] a + Z[sp[p, p]])") == reduced(f, "Z[sp[p, p]]/(1 + a)"));
  // Sin[x]^2 + Cos[x]^2 = 1, also if a denominator contains one of them
  REQUIRE(reduced(f, "a Sin[c]^2 + a Cos[c]^2") == "a");
  REQUIRE(reduced(f, "(1 - a^2 + a^2 Cos[c]^2)/(1 - a Sin[c])") == reduced(f, "1 + a Sin[c]"));
  REQUIRE(reduced(f, "(1 - a^2 + a^2 Sin[c]^2)/(1 - a Cos[c])") == reduced(f, "1 + a Cos[c]"));
  REQUIRE(reduced(f, "(1 - a^2 + a^2 Cos[c]^2)/(1 - a Sin[c])^(1/2)/(1 + a Sin[c])") ==
          reduced(f, "(1 - a Sin[c])^(1/2)"));
  // With a heat bath
  REQUIRE(reduced(f, "(sp[p, p] sp[q, q] - sps[p, p] sps[q, q])/a") ==
          reduced(f, "(sp[q, q] sp[p, p] - sps[p, p] sps[q, q])/a"));
}

TEST_CASE("Fractions are factorised", "[trace][rational_functions]")
{
  Fixture f;
  const auto check = [&](const std::string &text, const std::string &expected) {
    const ScalarId before = scalar(f, text);
    const ScalarId after = FunKit::factorise_fractions(std::vector{before}, form(), f.pool)[0];
    INFO(text);
    CHECK(f.pool.to_text(after) == f.pool.to_text(scalar(f, expected)));
    CHECK(std::abs(f.scalar(before) - f.scalar(after)) < 1e-11 * (1 + std::abs(f.scalar(before))));
  };
  check("(a^4 b - b^5)/(a + b)", "-b (b - a) (a^2 + b^2)");
  check("c^(1/2)/(1 - 2 a + a^2)", "c^(1/2)/(a - 1)^2");
  check("2 a - 2 a", "0");
  check("3/2", "3/2");
}

TEST_CASE("Linear systems", "[trace][rational_functions]")
{
  Fixture f;
  // The coefficients of a massive propagator
  const ScalarMatrix A = matrix(f, {{"a", "b sp[p, p]"}, {"-b", "a"}, {"2 a - b", "a + 2 b sp[p, p]"}});
  const ScalarMatrix B = matrix(f, {{"1", "a"}, {"0", "1/c"}, {"2", "2 a + 1/c"}});
  const FunKit::LinearSolution solved = solve_linear(A, B, form(), f.pool);
  REQUIRE(solved.unique);
  REQUIRE(solved.consistent);
  check_product(f, A, solved.solution, B);

  const auto wrong = solve_linear(A, matrix(f, {{"1"}, {"0"}, {"1"}}), form(), f.pool);
  REQUIRE_FALSE(wrong.consistent);
  // The second unknown is free
  const ScalarMatrix singular = matrix(f, {{"a", "0", "1"}, {"0", "0", "b"}}), side = matrix(f, {{"1"}, {"c"}});
  const auto free = solve_linear(singular, side, form(), f.pool);
  REQUIRE_FALSE(free.unique);
  REQUIRE(free.consistent);
  REQUIRE(free.solution[1][0] == f.pool.number(0));
  check_product(f, singular, free.solution, side);
}

TEST_CASE("The inverse of a matrix", "[trace][rational_functions]")
{
  Fixture f;
  const auto check = [&](const std::vector<std::vector<std::string>> &rows) {
    const ScalarMatrix A = matrix(f, rows);
    const auto X = inverse(A, form(), f.pool);
    REQUIRE(X);
    check_product(f, A, *X, unit(f, A.size()));
    return *X;
  };
  check({{"a", "b", "1"}, {"sp[p, p]", "sp[p, q]", "0"}, {"c", "1/a", "sp[q, q]"}});
  // Blocks, also off the diagonal
  const ScalarMatrix X = check({{"0", "a", "0"}, {"b", "0", "1"}, {"1", "0", "(a^2 - b^2)/(a + b) - a + b"}});
  REQUIRE(f.pool.to_text(X[1][0]) == "1/a");
  REQUIRE(X[0][1] == f.pool.number(0));
  // Elements 1/Sqrt[b], I a and Sqrt[a b] of an orthogonal basis
  const ScalarMatrix roots = check({{"Nc/b", "2 I a/Sqrt[b]", "0"},
                                    {"I a c/Sqrt[b]", "-3 a^2", "I a Sqrt[a b]"},
                                    {"0", "I a Sqrt[a b] sp[p, p]", "a b"}});
  REQUIRE(f.pool.to_text(roots[0][0]).find("(1/2)") == std::string::npos);

  REQUIRE_FALSE(inverse(matrix(f, {{"a", "b"}, {"a^2 - a b", "a b - b^2"}}), form(), f.pool));
  REQUIRE_FALSE(inverse(matrix(f, {{"a", "0"}, {"b", "0"}}), form(), f.pool));
  REQUIRE_FALSE(inverse(matrix(f, {{"0"}}), form(), f.pool));
}
