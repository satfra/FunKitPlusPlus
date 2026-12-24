#pragma once

// Values of closed terms, by summing over all components

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <complex>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/scalar_value.hpp"
#include "trace/simplify_terms.hpp"
#include "write_tmp.hpp"

using FunKit::ClosedTerm;
using FunKit::IndexSpace;
using FunKit::TensorSum;

namespace
{
  using Complex = std::complex<double>;
  using Vector = std::array<double, 4>;

  double dot(const Vector &a, const Vector &b, int first = 0)
  {
    double result = 0;
    for (int i = first; i < 4; ++i)
      result += a[i] * b[i];
    return result;
  }

  // Hermitian Dirac matrices with gamma_mu gamma_nu + gamma_nu gamma_mu = 2 delta_mu_nu
  Complex gamma(int mu, int i, int j)
  {
    if (i / 2 == j / 2) return 0;
    const int a = i % 2, b = j % 2;
    if (mu == 0) return a == b;
    const Complex I{0, 1};
    const std::array<std::array<Complex, 4>, 3> sigma{{{0, 1, 1, 0}, {0, -I, I, 0}, {1, 0, 0, -1}}};
    return (i < 2 ? -I : I) * sigma[mu - 1][2 * a + b];
  }

  // A theory in four dimensions with a heat bath, and the momenta p, l1 and q
  struct Fixture {
    FunKit::Setup setup;
    FunKit::ScalarPool pool;
    std::array<Vector, 3> momenta{{{0.7, -0.3, 1.1, 0.4}, {-0.2, 0.9, 0.5, 1.3}, {0.6, 0.8, -0.7, 0.1}}}; // p, l1, q

    // `more` is appended to the input
    explicit Fixture(const std::string &more = "")
        : setup(std::get<0>(FunKit::parse(write_tmp("funkit_explicit_values_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[spacetime]
heat_bath = true
[symbols]
parameters = ["a", "b", "c"]
functions = ["Z[p]"]
[groups.colour]
algebra = "SU"
N = "Nc"
)toml" + more)))),
          pool(setup.theory->pool)
    {
    }

    // Labels d.. are Dirac, A.. adjoint colour, the others Lorentz
    TensorSum sum(const std::string &text, const std::vector<std::string> &free)
    {
      FunKit::ElaborationContext context{{"p", "l1", "q"}, {}};
      for (const std::string &name : free)
        if (name[0] == 'A')
          context.labels.push_back({name, {IndexSpace::Group, 0, *setup.theory->groups[0].find_representation("adj")}});
        else
          context.labels.push_back({name, {name[0] == 'd' ? IndexSpace::Dirac : IndexSpace::Lorentz}});
      return FunKit::Elaborator(*setup.theory, std::move(context), pool).tensor(FunKit::parse_expr(text));
    }

    std::vector<ClosedTerm> close(const std::vector<TensorSum> &factors)
    {
      return FunKit::close(factors, *setup.theory, pool);
    }
    std::string text(const std::vector<ClosedTerm> &terms) { return FunKit::to_text(terms, pool, *setup.theory); }
    std::string simplified(const std::vector<TensorSum> &factors)
    {
      auto terms = close(factors);
      const Complex before = value(terms);
      FunKit::simplify(terms, *setup.theory, pool);
      const Complex after = value(terms);
      INFO(text(terms));
      REQUIRE(std::abs(after - before) < 1e-10 * (1 + std::abs(before)));
      return text(terms);
    }

    // The value in four dimensions for these momenta. Group tensors are not included.
    Complex value(const std::vector<ClosedTerm> &terms) const
    {
      Complex total = 0;
      for (const ClosedTerm &term : terms)
        total += scalar(term.coefficient) * product(term.lorentz_dirac, 0, {});
      return total;
    }

    Complex scalar(FunKit::ScalarId id) const { return FunKit::ScalarEvaluator(pool, point())(id); }

    // The momenta and parameters
    FunKit::EvaluationPoint point() const
    {
      const auto components = [&](std::size_t m) { return std::vector<double>(momenta[m].begin(), momenta[m].end()); };
      return {{{"a", 0.3}, {"b", 1.7}, {"c", -0.6}, {"Nc", 3}},
              {{"Z", [](std::span<const double> x) { return 1 / (1 + x[0]); }}},
              {{"p", components(0)}, {"l1", components(1)}, {"q", components(2)}}};
    }

  private:
    Vector momentum(const FunKit::Momentum &p) const
    {
      Vector v{};
      for (std::size_t m = 0; m < 3; ++m)
        for (int i = 0; i < 4; ++i)
          v[i] += double(p.coefficients[m].num()) / double(p.coefficients[m].den()) * momenta[m][i];
      return v;
    }

    Complex tensor(const FunKit::TensorFactor &factor, const FunKit::TensorTerm &term,
                   const std::function<int(FunKit::LabelId)> &index) const
    {
      std::vector<int> i;
      Vector p{}, first{}; // the last momentum and the one before
      for (const FunKit::Argument &argument : factor.arguments)
        if (const auto *label = std::get_if<FunKit::LabelId>(&argument))
          i.push_back(index(*label));
        else if (const auto *component = std::get_if<FunKit::Component>(&argument))
          i.push_back(static_cast<int>(component->value));
        else {
          first = p;
          p = momentum(term.momenta[std::get<FunKit::MomentumId>(argument).value]);
        }
      const std::string &name = factor.head->name;
      if (name == "gamma") return gamma(i[0], i[1], i[2]);
      // gamma5 = gamma0 gamma1 gamma2 gamma3, C = gamma0 gamma2
      if (name == "gamma5") return i[0] != i[1] ? 0 : i[0] < 2 ? -1 : 1;
      if (name == "C") return i[0] / 2 != i[1] / 2 ? 0 : (i[1] - i[0]) * (i[0] < 2 ? 1 : -1);
      if (name == "eps") {
        double sign = 1;
        for (int a = 0; a < 4; ++a)
          for (int b = a + 1; b < 4; ++b)
            sign *= (i[b] > i[a]) - (i[b] < i[a]);
        return sign;
      }
      if (name == "sigma") {
        Complex result = 0;
        for (int k = 0; k < 4; ++k)
          result += gamma(i[0], i[2], k) * gamma(i[1], k, i[3]) - gamma(i[1], i[2], k) * gamma(i[0], k, i[3]);
        return Complex(0, 0.5) * result;
      }
      if (name == "slash" || name == "slashs") {
        Complex result = 0;
        for (int mu = name == "slashs" ? 1 : 0; mu < 4; ++mu)
          result += p[mu] * gamma(mu, i[0], i[1]);
        return result;
      }
      if (name == "vec") return p[i[0]];
      if (name == "vecs") return i[0] == 0 ? 0 : p[i[0]];
      const double delta = i[0] == i[1], full = p[i[0]] * p[i[1]] / dot(p, p);
      const bool space = i[0] > 0 && i[1] > 0;
      const double magnetic = space ? delta - p[i[0]] * p[i[1]] / dot(p, p, 1) : 0;
      if (name == "delta") return delta;
      if (name == "transProj" && factor.arguments.size() == 4) return delta - first[i[0]] * p[i[1]] / dot(first, p);
      if (name == "transProj") return delta - full;
      if (name == "longProj") return full;
      if (name == "transProjMagnetic") return magnetic;
      if (name == "transProjElectric") return delta - full - magnetic;
      FAIL("no value for " + name);
      return 0;
    }

    // The product of the sums from s on, for given values of free indices of earlier ones
    Complex product(const std::vector<TensorSum> &sums, std::size_t s, std::map<std::string, int> known) const
    {
      if (s == sums.size()) return 1;
      const TensorSum &sum = sums[s];
      for (const FunKit::Label &label : sum.free)
        if (!known.contains(label.name)) {
          Complex total = 0;
          for (int i = 0; i < 4; ++i) {
            known[label.name] = i;
            total += product(sums, s, known);
          }
          return total;
        }
      Complex here = 0;
      for (const FunKit::TensorTerm &term : sum.terms) {
        std::vector<int> dummies(term.dummies.size(), 0);
        for (std::size_t n = 0; n < (std::size_t(1) << (2 * dummies.size())); ++n) {
          for (std::size_t d = 0; d < dummies.size(); ++d)
            dummies[d] = static_cast<int>((n >> (2 * d)) & 3U);
          Complex value = scalar(term.coefficient);
          for (const FunKit::TensorFactor &factor : term.factors)
            value *= tensor(factor, term, [&](FunKit::LabelId id) {
              return id < sum.free.size() ? known.at(sum.free[id].name) : dummies[id - sum.free.size()];
            });
          here += value;
        }
      }
      return here == 0. ? 0 : here * product(sums, s + 1, known);
    }
  };
} // namespace
