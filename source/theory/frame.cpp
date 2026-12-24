#include "theory/frame.hpp"

#include <algorithm>
#include <map>
#include <utility>

namespace FunKit
{
  namespace
  {
    // A combination of momenta, as its components and as its coefficients
    struct Combination {
      std::map<std::pair<std::size_t, ScalarId>, Rational> terms; // the components, each a sum of numbers times scalars
      Momentum momentum;

      void add(std::size_t component, ScalarId scalar, const Rational &number)
      {
        Rational &sum = terms[{component, scalar}];
        sum = sum + number;
        if (sum.is_zero()) terms.erase({component, scalar});
      }

      void add(const Combination &other, const Rational &factor)
      {
        for (const auto &[term, number] : other.terms)
          add(term.first, term.second, factor * number);
        for (std::size_t i = 0; i < momentum.coefficients.size(); ++i)
          momentum.coefficients[i] = momentum.coefficients[i] + factor * other.momentum.coefficients[i];
      }
    };

    // Adds number times a component to a combination, term by term
    void add_component(Combination &result, std::size_t component, ScalarId scalar, const Rational &number,
                       ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind != ScalarKind::Add) {
        const Rational factor = node.kind == ScalarKind::Number || node.kind == ScalarKind::Mul ? node.number : 1;
        if (!factor.is_zero())
          result.add(component, pool.mul(pool.number(Rational(1) / factor), scalar), number * factor);
        return;
      }
      const std::vector<ScalarId> terms(node.args.begin(), node.args.end());
      const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
      if (!node.number.is_zero()) result.add(component, pool.number(1), number * node.number);
      for (std::size_t i = 0; i < terms.size(); ++i)
        add_component(result, component, terms[i], number * weights[i], pool);
    }
  } // namespace

  std::vector<std::string> Frame::variables() const
  {
    std::vector<std::string> result = loop;
    result.insert(result.end(), external.begin(), external.end());
    result.insert(result.end(), parameters.begin(), parameters.end());
    return result;
  }

  const Frame::Entry *Frame::find(std::string_view momentum) const
  {
    const auto it = std::ranges::find(momenta, momentum, &Entry::momentum);
    return it == momenta.end() ? nullptr : &*it;
  }

  std::vector<Momentum> Frame::combinations(const std::vector<std::string> &names, ScalarPool &pool) const
  {
    std::vector<Momentum> result(names.size());
    // Gaussian elimination: each of these has a first term that the later ones do not have
    std::vector<Combination> independent;
    for (const Entry &entry : momenta) {
      const auto name = static_cast<std::size_t>(std::ranges::find(names, entry.momentum) - names.begin());
      if (name == names.size()) continue;
      Combination left{{}, {decltype(Momentum::coefficients)(names.size())}};
      left.momentum.coefficients[name] = 1;
      Momentum &own = result[name] = left.momentum;
      for (std::size_t component = 0; component < entry.components.size(); ++component)
        add_component(left, component, entry.components[component], 1, pool);
      for (const Combination &other : independent) {
        const auto &[term, number] = *other.terms.begin();
        if (const auto at = left.terms.find(term); at != left.terms.end()) left.add(other, -at->second / number);
      }
      if (!left.terms.empty()) {
        independent.push_back(std::move(left));
        continue;
      }
      // The momentum plus the others in `left` is 0
      for (std::size_t i = 0; i < names.size(); ++i)
        own.coefficients[i] = i == name ? Rational(0) : -left.momentum.coefficients[i];
    }
    return result;
  }
} // namespace FunKit
