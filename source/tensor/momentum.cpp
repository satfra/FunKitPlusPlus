#include "tensor/momentum.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    Ast symbol(const std::string &name) { return {AstKind::Symbol, name, {}, 0}; }
    Ast integer(std::int64_t value) { return {AstKind::Integer, std::to_string(value), {}, 0}; }
    Ast node(AstKind kind, std::vector<Ast> children) { return {kind, "", std::move(children), 0}; }

    // c p for a positive rational c
    Ast weighted(const Rational &c, const std::string &name)
    {
      if (c == 1) return symbol(name);
      std::vector<Ast> factors;
      if (c.num() != 1) factors.push_back(integer(c.num()));
      if (c.den() != 1) factors.push_back(node(AstKind::Power, {integer(c.den()), integer(-1)}));
      factors.push_back(symbol(name));
      return node(AstKind::Times, std::move(factors));
    }
  } // namespace

  Ast momentum_ast(const Momentum &p, const std::vector<std::string> &names)
  {
    std::vector<Ast> terms;
    for (std::size_t i = 0; i < p.coefficients.size(); ++i) {
      const Rational &c = p.coefficients[i];
      if (c.is_zero()) continue;
      terms.push_back(c.num() > 0 ? weighted(c, names[i]) : node(AstKind::Neg, {weighted(-c, names[i])}));
    }
    if (terms.empty()) return integer(0);
    if (terms.size() == 1) return std::move(terms.front());
    return node(AstKind::Plus, std::move(terms));
  }

  std::pair<Rational, Momentum> normalise(Momentum p)
  {
    std::int64_t denominators = 1, numerators = 0, sign = 0;
    for (const Rational &c : p.coefficients) {
      if (c.is_zero()) continue;
      if (sign == 0) sign = c.num() > 0 ? 1 : -1;
      // lcm through Rational, which throws on overflow
      denominators = (Rational(denominators, std::gcd(denominators, c.den())) * c.den()).num();
      numerators = std::gcd(numerators, c.num());
    }
    if (sign == 0) return {Rational(0), std::move(p)};
    const Rational weight = Rational(sign * numerators, denominators);
    for (Rational &c : p.coefficients)
      c = c / weight;
    return {weight, std::move(p)};
  }

  ScalarId scalar_product(ScalarPool &pool, std::string_view head, const Momentum &a, const Momentum &b,
                          const std::vector<std::string> &names)
  {
    Rational weight = 1;
    std::vector<ScalarId> arguments;
    for (const Momentum *p : {&a, &b}) {
      const auto [w, normalised] = normalise(*p);
      if (w.is_zero()) return pool.number(0);
      weight = weight * w;
      std::vector<ScalarId> terms;
      for (std::size_t i = 0; i < normalised.coefficients.size(); ++i)
        if (!normalised.coefficients[i].is_zero())
          terms.push_back(pool.mul(pool.number(normalised.coefficients[i]), pool.symbol(names[i])));
      arguments.push_back(pool.add(terms));
    }
    std::ranges::sort(arguments);
    return pool.mul(pool.number(weight), pool.call(head, std::move(arguments)));
  }

  ScalarId frequency_of(ScalarPool &pool, const Momentum &p, const std::vector<std::string> &names)
  {
    std::vector<ScalarId> terms;
    for (std::size_t i = 0; i < p.coefficients.size(); ++i)
      if (!p.coefficients[i].is_zero())
        terms.push_back(
            pool.mul(pool.number(p.coefficients[i]), pool.call("vec", {pool.symbol(names[i]), pool.number(0)})));
    return pool.add(terms);
  }

  Momentum momentum_from(const ScalarPool &pool, ScalarId id, const std::vector<std::string> &names)
  {
    Momentum result{decltype(Momentum::coefficients)(names.size())};
    const auto fail = [&]() -> Momentum {
      throw InputError("'" + pool.to_text(id) + "' is not a linear combination of momenta");
    };
    const ScalarNode node = pool.node(id);
    switch (node.kind) {
    case ScalarKind::Symbol: {
      const auto it = std::ranges::find(names, pool.name(node));
      if (it == names.end()) return fail();
      result.coefficients[static_cast<std::size_t>(it - names.begin())] = 1;
      return result;
    }
    case ScalarKind::Add: {
      if (!node.number.is_zero()) return fail();
      const std::vector<ScalarId> terms(node.args.begin(), node.args.end());
      const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
      for (std::size_t k = 0; k < terms.size(); ++k) {
        const Momentum term = momentum_from(pool, terms[k], names);
        for (std::size_t i = 0; i < names.size(); ++i)
          result.coefficients[i] = result.coefficients[i] + weights[k] * term.coefficients[i];
      }
      return result;
    }
    case ScalarKind::Mul: {
      // c p: a coefficient times a single base with exponent 1
      if (node.args.size() != 1 || node.weights[0] != 1) return fail();
      const Rational c = node.number;
      result = momentum_from(pool, node.args[0], names);
      for (Rational &coefficient : result.coefficients)
        coefficient = c * coefficient;
      return result;
    }
    default:
      return fail();
    }
  }
} // namespace FunKit
