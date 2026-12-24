#include "trace/propagators.hpp"

#include <algorithm>
#include <unordered_map>
#include <utility>

#include "exceptions.hpp"
#include "tensor/instantiate.hpp"
#include "theory/theory.hpp"
#include "trace/projection.hpp"
#include "trace/rational_functions.hpp"

namespace FunKit
{
  namespace
  {
    ScalarId dressing_symbol(std::size_t k, ScalarPool &pool) { return pool.symbol("d$" + std::to_string(k + 1)); }

    Momentum negative(Momentum p)
    {
      for (Rational &c : p.coefficients)
        c = -c;
      return p;
    }

    // sum_k coefficients[k] tau_k, with the momenta p and -p at the legs
    TensorSum two_point(const Rule &rule, std::span<const ScalarId> coefficients, const Momentum &p,
                        const std::vector<std::string> &momentum_names, const std::vector<Label> &labels,
                        ScalarPool &pool)
    {
      const Binding binding{momentum_names, {p, negative(p)}, labels};
      FreshLabels fresh;
      TensorSum result{momentum_names, labels, {}};
      for (std::size_t k = 0; k < rule.terms.size(); ++k)
        for (TensorTerm &term : instantiate(rule.terms[k].tensor, binding, pool, fresh).terms) {
          term.coefficient = pool.mul(coefficients[k], term.coefficient);
          if (term.coefficient != pool.number(0)) result.terms.push_back(std::move(term));
        }
      return result;
    }

    // The coefficients c_j of the inverse of sum_k d$k tau_k at the momentum p
    std::vector<ScalarId> invert(const Rule &rule, const Theory &theory, const FormRunner &form, ScalarPool &pool)
    {
      const std::size_t n = rule.terms.size();
      std::vector<ScalarId> dressings;
      for (std::size_t k = 0; k < n; ++k)
        dressings.push_back(dressing_symbol(k, pool));

      // Two-point functions as matrices from leg 1 to leg 2: the one at position i of a product connects the labels i
      // and i + 1, and the last one closes the trace
      const auto matrix = [&](std::span<const ScalarId> coefficients, std::size_t i, std::size_t length) {
        std::vector<Label> labels = rule.terms.front().tensor.free;
        for (std::size_t r = 0; r < 2; ++r)
          for (std::size_t index = 0; index < rule.leg_labels[r].size(); ++index)
            labels[rule.leg_labels[r][index]].name =
                "i" + std::to_string(index) + "x" + std::to_string((i + r) % length);
        return two_point(rule, coefficients, {{1}}, {"p"}, labels, pool);
      };
      const auto product = [&](const std::vector<std::span<const ScalarId>> &factors) {
        std::vector<TensorSum> sums;
        for (std::size_t i = 0; i < factors.size(); ++i)
          sums.push_back(matrix(factors[i], i, factors.size()));
        return sums;
      };
      ScalarMatrix unit(n, std::vector<ScalarId>(n, pool.number(0)));
      for (std::size_t j = 0; j < n; ++j)
        unit[j][j] = pool.number(1);

      // tr(Gamma P Gamma tau_i) = tr(Gamma tau_i)
      std::vector<std::vector<TensorSum>> products;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
          products.push_back(product({dressings, unit[j], dressings, unit[i]}));
        products.push_back(product({dressings, unit[i]}));
      }
      const std::vector<ScalarId> traces = contract_exactly(products, theory, form, pool);
      ScalarMatrix A(n), B(n);
      for (std::size_t i = 0; i < n; ++i) {
        const auto row = traces.begin() + static_cast<std::ptrdiff_t>(i * (n + 1));
        A[i].assign(row, row + static_cast<std::ptrdiff_t>(n));
        B[i] = {row[static_cast<std::ptrdiff_t>(n)]};
      }
      const LinearSolution solved = solve_linear(A, B, form, pool);
      std::vector<ScalarId> coefficients;
      for (const std::vector<ScalarId> &row : solved.solution)
        coefficients.push_back(row[0]);

      // The equations above only see Gamma P Gamma - Gamma =: D on the kept elements; tr(D D) = 0 sees the rest
      bool exact = solved.consistent;
      if (exact) {
        products = {product({dressings, coefficients, dressings, dressings, coefficients, dressings}),
                    product({dressings, coefficients, dressings, dressings}), product({dressings, dressings})};
        const std::vector<ScalarId> squares = contract_exactly(products, theory, form, pool);
        const ScalarId norm = pool.add({squares[0], pool.mul(pool.number(-2), squares[1]), squares[2]});
        exact = reduce_fractions(std::vector{norm}, form, pool)[0] == pool.number(0);
      }
      if (!exact)
        throw InputError("The two-point function in the propagator rule with basis '" + rule.basis->name +
                         "' has no inverse in the elements that 'inverse_dressings' names. Name more elements, with "
                         "the dressing 0 if they are only needed for the propagator.");
      return coefficients;
    }
  } // namespace

  Propagators::Propagators(std::span<const InsertedDiagram> diagrams, const Theory &theory, const FormRunner &form,
                           ScalarPool &pool)
  {
    for (const InsertedDiagram &diagram : diagrams)
      for (const Factor &factor : diagram.factors) {
        const auto *propagator = std::get_if<PropagatorRef>(&factor);
        if (!propagator || coefficients_.contains(propagator->rule)) continue;
        std::vector<TensorSum> &sums = coefficients_[propagator->rule];
        for (const ScalarId coefficient : invert(*propagator->rule, theory, form, pool))
          sums.push_back({{"p"}, {}, {TensorTerm{coefficient, {}, {}, {}}}});
      }
  }

  TensorSum Propagators::operator()(const PropagatorRef &propagator, const std::vector<std::string> &momentum_names,
                                    ScalarPool &pool) const
  {
    const auto known = coefficients_.find(propagator.rule);
    if (known == coefficients_.end()) loud_throw("A propagator has a rule that is not among those of the diagrams.");
    std::unordered_map<ScalarId, ScalarId> dressings;
    for (std::size_t k = 0; k < propagator.dressings.size(); ++k)
      dressings.emplace(dressing_symbol(k, pool), propagator.dressings[k]);
    std::vector<ScalarId> coefficients;
    FreshLabels fresh;
    for (const TensorSum &sum : known->second) {
      const TensorSum here = instantiate(sum, {momentum_names, {propagator.momentum}, {}}, pool, fresh);
      coefficients.push_back(here.terms.empty() ? pool.number(0)
                                                : substitute(here.terms.front().coefficient, dressings, pool));
    }
    return two_point(*propagator.rule, coefficients, propagator.momentum, momentum_names, propagator.labels, pool);
  }
} // namespace FunKit
