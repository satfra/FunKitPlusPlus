#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <complex>
#include <map>
#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/closed_term.hpp"
#include "trace/group_factors.hpp"
#include "trace/scalar_value.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::ClosedTerm;

namespace
{
  using Complex = std::complex<double>;
  using Matrix = std::vector<std::vector<Complex>>;

  // A theory with one group G; the rank is a number or a name
  struct Fixture {
    FunKit::Setup setup;
    FunKit::ScalarPool pool;

    Fixture(const std::string &algebra, const std::string &rank, const std::string &more = "")
        : setup(std::get<0>(
              FunKit::parse(write_tmp("funkit_group_factors_test.toml",
                                      "equation = [ { name = \"E\", terms = [ ] } ]\n[groups.G]\nalgebra = \"" +
                                          algebra + "\"\nN = " + rank + "\n" + more)))),
          pool(setup.theory->pool)
    {
    }

    std::vector<ClosedTerm> close(const std::string &text)
    {
      return FunKit::close(std::vector{FunKit::Elaborator(*setup.theory, {}, pool).tensor(FunKit::parse_expr(text))},
                           *setup.theory, pool);
    }
    std::vector<FunKit::ScalarId> factors(const std::vector<ClosedTerm> &terms)
    {
      return FunKit::group_factors(terms, *setup.theory, form(), pool);
    }
    std::string text(const std::string &product)
    {
      const auto values = factors(close(product));
      REQUIRE(values.size() == 1);
      return pool.to_text(values[0]);
    }
  };

  // The generators of a group, from Hermitian matrices projected onto its algebra and orthonormalised
  std::vector<Matrix> generators(const std::string &algebra, int N)
  {
    const auto zero = [&] { return Matrix(N, std::vector<Complex>(N)); };
    const auto J = [&](int i, int j) { return i + N / 2 == j ? 1. : j + N / 2 == i ? -1. : 0.; };
    std::vector<Matrix> result;
    for (int k = 0; k < N; ++k)
      for (int l = 0; l < N; ++l) {
        Matrix X = zero();
        const Complex value = k <= l ? Complex(1) : Complex(0, 1);
        X[k][l] += value;
        X[l][k] += std::conj(value);
        Matrix P = zero();
        Complex trace = 0;
        for (int i = 0; i < N; ++i)
          trace += X[i][i];
        for (int i = 0; i < N; ++i)
          for (int j = 0; j < N; ++j) {
            if (algebra == "SU") P[i][j] = X[i][j] - (i == j ? trace / double(N) : 0.);
            if (algebra == "SO") P[i][j] = (X[i][j] - X[j][i]) / 2.;
            if (algebra == "Sp") { // (X + J X^T J)/2
              P[i][j] = X[i][j] / 2.;
              for (int m = 0; m < N; ++m)
                for (int n = 0; n < N; ++n)
                  P[i][j] += J(i, m) * X[n][m] * J(n, j) / 2.;
            }
          }
        const auto product = [&](const Matrix &a, const Matrix &b) {
          double sum = 0;
          for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
              sum += (a[i][j] * b[j][i]).real();
          return sum;
        };
        const double TF = algebra == "SO" ? 1 : 0.5;
        for (const Matrix &G : result) {
          const double overlap = product(G, P) / TF;
          for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
              P[i][j] -= overlap * G[i][j];
        }
        const double norm = product(P, P);
        if (norm < 1e-10) continue;
        for (auto &row : P)
          for (Complex &x : row)
            x *= std::sqrt(TF / norm);
        result.push_back(P);
      }
    return result;
  }

  // The nonzero components of each tensor, counted from 1
  using Entries = std::vector<std::pair<std::vector<int>, Complex>>;

  struct Tensors {
    int N, dim_adj;
    std::map<std::string, Entries> entries;

    Tensors(const std::string &algebra, int rank) : N(rank)
    {
      const std::vector<Matrix> T = generators(algebra, N);
      dim_adj = static_cast<int>(T.size());
      const double TF = algebra == "SO" ? 1 : 0.5;
      const auto add = [&](const std::string &head, std::vector<int> where, Complex value) {
        for (int &index : where)
          ++index;
        if (std::abs(value) > 1e-12) entries[head].emplace_back(where, value);
      };
      for (const char *head : {"T", "f", "d", "eps", "J"})
        entries[head];
      for (int a = 0; a < dim_adj; ++a)
        for (int i = 0; i < N; ++i)
          for (int j = 0; j < N; ++j)
            add("T", {a, i, j}, T[a][i][j]);
      for (int a = 0; a < dim_adj; ++a)
        for (int b = 0; b < dim_adj; ++b)
          for (int c = 0; c < dim_adj; ++c) {
            Complex abc = 0, bac = 0;
            for (int i = 0; i < N; ++i)
              for (int j = 0; j < N; ++j)
                for (int k = 0; k < N; ++k) {
                  abc += T[a][i][j] * T[b][j][k] * T[c][k][i];
                  bac += T[b][i][j] * T[a][j][k] * T[c][k][i];
                }
            add("f", {a, b, c}, Complex(0, -1) * (abc - bac) / TF);
            add("d", {a, b, c}, (abc + bac) / TF);
          }
      std::vector<int> p(N);
      const auto permute = [&](const auto &self, int position, int sign) -> void {
        if (position == N) return add("eps", p, sign);
        for (int value = 0; value < N; ++value) {
          int larger = 0;
          bool used = false;
          for (int q = 0; q < position; ++q) {
            used = used || p[q] == value;
            larger += p[q] > value;
          }
          if (used) continue;
          p[position] = value;
          self(self, position + 1, larger % 2 ? -sign : sign);
        }
      };
      permute(permute, 0, 1);
      if (algebra == "Sp")
        for (int i = 0; i < N / 2; ++i) {
          add("J", {i, i + N / 2}, 1);
          add("J", {i + N / 2, i}, -1);
        }
      for (int i = 0; i < std::max(N, dim_adj); ++i) {
        if (i < N) add("delta fund", {i, i}, 1);
        if (i < dim_adj) add("delta adj", {i, i}, 1);
      }
    }

    // A product of tensors, by multiplying one after the other and summing over an index as soon as it is complete
    Complex value(const FunKit::TensorTerm &term, const FunKit::Group &group) const
    {
      std::map<std::map<FunKit::LabelId, int>, Complex> sums{{{}, 1}}; // by the values of the open indices
      for (const FunKit::TensorFactor &factor : term.factors) {
        std::string head = factor.head->name;
        if (head == "delta")
          head += " " + group.representations[factor.head->forms[factor.form].slots[0].index.representation].name;
        std::map<std::map<FunKit::LabelId, int>, Complex> next;
        for (const auto &[open, sum] : sums)
          for (const auto &[indices, entry] : entries.at(head)) {
            auto now = open;
            bool fits = true;
            for (std::size_t slot = 0; slot < indices.size() && fits; ++slot) {
              if (const auto *component = std::get_if<FunKit::Component>(&factor.arguments[slot])) {
                fits = component->value == indices[slot];
                continue;
              }
              const auto label = std::get<FunKit::LabelId>(factor.arguments[slot]);
              if (const auto it = now.find(label); it == now.end())
                now.emplace(label, indices[slot]);
              else {
                fits = it->second == indices[slot];
                now.erase(it); // its second and last time
              }
            }
            if (fits) next[now] += sum * entry;
          }
        sums = std::move(next);
      }
      REQUIRE((sums.empty() || (sums.size() == 1 && sums.begin()->first.empty())));
      return sums.empty() ? 0 : sums.begin()->second;
    }
  };

  // FORM's value of each product, with N as a number and as a symbol, against the sum over all components
  void compare(const std::string &algebra, int N, const std::vector<std::string> &products, bool with_symbol = true,
               const std::string &more = "")
  {
    const Tensors tensors(algebra, N);
    for (const std::string &rank : {std::to_string(N), std::string("\"Nc\"")}) {
      if (rank == "\"Nc\"" && !with_symbol) continue;
      Fixture f(algebra, rank, more);
      std::vector<ClosedTerm> terms;
      for (const std::string &product : products) {
        const auto closed = f.close(product);
        REQUIRE(closed.size() == 1);
        terms.push_back(closed[0]);
      }
      const auto factors = f.factors(terms);
      const FunKit::EvaluationPoint point{{{"Nc", N}}, {}, {}};
      FunKit::ScalarEvaluator evaluate(f.pool, point);
      for (std::size_t n = 0; n < products.size(); ++n) {
        const Complex expected = tensors.value(terms[n].groups[0], f.setup.theory->groups[0]);
        const Complex value = evaluate(factors[n]);
        INFO(algebra << "(" << N << "), N = " << rank << ": " << products[n] << " = " << value << ", expected "
                     << expected);
        REQUIRE(std::abs(value - expected) < 1e-9 * (1 + std::abs(expected)));
      }
    }
  }

  // What occurs in flows, and products with indices the other way round
  const std::vector<std::string> products{
      "delta[a, b] T[a, i, j] T[b, j, i]",
      "T[a, i, i] T[a, j, j]",
      "T[a, i, j] T[a, i, j]",
      "f[a, b, c] f[a, b, c]",
      "f[a, b, c] f[b, a, c]",
      "f[a, a, b] T[b, i, i]",
      "d[a, b, c] d[a, b, c]",
      "f[a, b, c] d[a, b, c]",
      "f[a, b, c] T[a, i, j] T[b, j, k] T[c, k, i]",
      "d[a, b, c] T[a, i, j] T[b, j, k] T[c, k, i]",
      "T[a, i, j] T[b, j, k] T[a, k, l] T[b, l, i]",
      "T[a, i, j] T[b, j, k] T[a, l, k] T[b, l, i]",
      "f[a, b, c] f[c, d, e] f[e, g, h] f[h, d, m] f[m, a, n] f[n, g, b]",
      "f[a, b, e] f[e, c, d] f[a, c, g] f[g, b, d]",
      "f[a, b, e] f[e, c, d] T[a, i, j] T[b, j, k] T[c, k, l] T[d, l, i]",
      "d[a, b, e] f[e, c, d] f[a, c, g] d[g, b, d]",
  };
} // namespace

TEST_CASE("Group factors of SU(N)", "[trace][group_factors]")
{
  Fixture f("SU", "\"Nc\"");
  REQUIRE(f.text("f[a, b, c] f[a, b, c]") == "-Nc + Nc^3");
  REQUIRE(f.text("T[a, i, j] T[a, j, i]") == "-1/2 + Nc^2/2");
  REQUIRE(f.text("f[a, b, c] T[a, i, j] T[b, j, k] T[c, k, i]") == "-Nc I/4 + Nc^3 I/4");
  for (const int N : {2, 3, 4})
    compare("SU", N, products);
}

TEST_CASE("Group factors of SO(N)", "[trace][group_factors]")
{
  for (const int N : {2, 3, 4, 5})
    compare("SO", N, products);
}

TEST_CASE("Group factors of Sp(N)", "[trace][group_factors]")
{
  std::vector<std::string> with_J = products;
  for (const char *product : {"J[i, j] J[i, j]", "J[i, j] J[j, i]", "J[i, i]", "J[i, j] J[j, k] J[k, l] J[l, i]",
                              "J[i, j] T[a, j, k] J[k, l] T[a, l, i]", "J[i, j] T[a, j, k] J[k, l] T[a, i, l]",
                              "J[j, i] T[a, j, k] T[b, k, l] J[l, m] T[b, m, n] T[a, n, i]"})
    with_J.push_back(product);
  for (const int N : {2, 4})
    compare("Sp", N, with_J);
}

TEST_CASE("Group factors with eps", "[trace][group_factors]")
{
  const std::string explicit_group = "explicit = true\n";
  for (const std::string algebra : {"SU", "SO"}) {
    compare(algebra, 2,
            {"eps[i, j] eps[i, j]", "eps[i, j] eps[j, i]", "eps[i, j] T[a, j, k] eps[k, l] T[a, i, l]",
             "eps[i, j] T[a, i, j] T[a, k, k]"},
            false);
    compare(algebra, 3,
            {"eps[i, j, k] eps[i, j, k]", "eps[i, j, k] eps[k, j, i]",
             "eps[i, j, k] eps[l, m, k] T[a, i, l] T[a, j, m]", "eps[i, j, k] eps[l, m, k] T[a, i, m] T[a, j, l]",
             "eps[i, j, k] eps[l, m, k] eps[i, n, o] eps[l, n, p] T[a, j, m] T[a, o, p]",
             "eps[i, j, k] T[a, i, j] T[b, k, l] T[c, m, n] f[a, b, c] eps[l, m, n]"},
            false);
    compare(algebra, 4,
            {"eps[G, i, j, k, l] eps[G, i, j, k, l]", "eps[G, i, j, k, l] eps[G, m, n, k, l] T[a, i, m] T[a, j, n]"},
            false);
  }
}

TEST_CASE("Group factors with components", "[trace][group_factors]")
{
  const std::string more = "explicit = true\n";
  const std::vector<std::string> generic{"T[a, 1, 2] T[a, 2, 1]",
                                         "T[a, 1, 1] T[a, 1, 1]",
                                         "T[a, 1, 1] T[a, 2, 2]",
                                         "T[a, 1, 2] T[a, 1, 2]",

                                         "delta[i, 1] T[a, i, j] T[a, j, 1]",
                                         "delta[i, 1] T[a, i, j] T[a, j, 2]",
                                         "delta[1, i] T[a, i, j] T[b, j, k] f[a, b, c] T[c, k, 1]"};
  for (const std::string algebra : {"SU", "SO"}) {
    compare(algebra, 3, generic, false, more);
    compare(algebra, 3,
            {"eps[1, 2, 3]", "eps[2, 1, 3]", "eps[1, 1, 2]", "eps[1, i, j] eps[1, i, j]",
             "eps[1, i, j] eps[k, 2, j] T[a, k, i] T[a, 1, 2]"},
            false, more);
  }
  std::vector<std::string> with_J = generic;
  for (const char *product :
       {"J[1, 2]", "J[2, 1]", "J[1, 3]", "J[3, 1]", "J[2, 4]", "J[1, i] J[i, 1]", "J[1, i] J[i, 2]"})
    with_J.push_back(product);
  compare("Sp", 4, with_J, false, more);

  Fixture f("SU", "3", more);
  REQUIRE_THROWS_WITH(f.factors(f.close("T[3, i, j] T[3, j, i]")),
                      ContainsSubstring("'T' of group 'G' has a component of the adjoint representation"));
}

TEST_CASE("Group factors of several groups and terms", "[trace][group_factors]")
{
  Fixture f("SU", "\"Nc\"", "[groups.H]\nalgebra = \"SO\"\nN = \"Nf\"\n[groups.em]\nalgebra = \"U1\"\n");
  std::vector<ClosedTerm> terms;
  for (const char *text :
       {"T[G, a, i, j] T[G, a, j, i] f[H, x, y, z] f[H, x, y, z]", "3", "delta[H, i, k] T[H, a, i, j] T[H, a, j, k]",
        "T[G, b, k, l] T[G, b, l, k]", "f[G, a, b, b] T[G, a, i, i]"})
    for (const ClosedTerm &term : f.close(text))
      terms.push_back(term);
  REQUIRE(terms.size() == 5);
  const auto factors = f.factors(terms);
  const FunKit::EvaluationPoint point{{{"Nc", 3}, {"Nf", 4}}, {}, {}};
  FunKit::ScalarEvaluator evaluate(f.pool, point);
  std::vector<Complex> values;
  for (const FunKit::ScalarId factor : factors)
    values.push_back(evaluate(factor));
  // SO(4): CA dim(adj) = 2 * 6 and TF dim(adj) = 6. The coefficient 3 is not a group factor
  REQUIRE(values == std::vector<Complex>{4. * 12., 1, 6, 4, 0});
  REQUIRE(f.factors({}).empty());
}
