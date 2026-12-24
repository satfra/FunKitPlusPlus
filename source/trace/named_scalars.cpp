#include "trace/named_scalars.hpp"

#include <algorithm>
#include <string>

#include "expr/complex_parts.hpp"
#include "tensor/momentum.hpp"

namespace FunKit
{
  ScalarId NamedScalars::name(ScalarId scalar, ScalarPool &pool)
  {
    const auto known = std::ranges::find(scalars_, scalar, &NamedScalar::definition);
    if (known != scalars_.end()) return known->symbol;
    const ScalarId symbol = pool.symbol("S$" + std::to_string(scalars_.size() + 1));
    scalars_.push_back({symbol, scalar});
    return symbol;
  }

  ScalarId NamedScalars::factor(ScalarId base, const Rational &exponent, ScalarPool &pool)
  {
    const ScalarNode node = pool.node(base);
    const bool integer = exponent.is_integer();
    switch (node.kind) {
    case ScalarKind::Number:
    case ScalarKind::Imag:
      if (integer) return pool.pow(base, exponent);
      break;
    case ScalarKind::Symbol:
      if (integer && exponent.num() > 0) return pool.pow(base, exponent);
      break;
    case ScalarKind::Call: {
      const bool scalar_product =
          std::ranges::find(scalar_product_heads, pool.name(node)) != scalar_product_heads.end();
      if (integer && (scalar_product || exponent.num() > 0)) return pool.pow(base, exponent);
      break;
    }
    case ScalarKind::Add:
      if (integer) {
        const Rational common = node.weights.front();
        const ScalarId rest = pool.mul(pool.number(Rational(1) / common), base);
        return pool.mul(pool.pow(pool.number(common), exponent), name(pool.pow(rest, exponent), pool));
      }
      break;
    case ScalarKind::Mul: // only with a non-integer exponent
    case ScalarKind::Pow:
      break;
    }
    return name(pool.pow(base, exponent), pool);
  }

  ScalarId NamedScalars::product(ScalarId scalar, ScalarPool &pool)
  {
    const ScalarNode node = pool.node(scalar);
    if (node.kind != ScalarKind::Mul) return factor(scalar, Rational(1), pool);
    // The node is a view into the pool, which grows below
    const std::vector<ScalarId> bases(node.args.begin(), node.args.end());
    const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
    std::vector<ScalarId> factors{pool.number(node.number)};
    for (std::size_t i = 0; i < bases.size(); ++i)
      factors.push_back(factor(bases[i], exponents[i], pool));
    return pool.mul(factors);
  }

  void name_scalars(ClosedTerm &term, NamedScalars &names, ScalarPool &pool)
  {
    const ScalarId zero = pool.number(0);
    for (TensorSum &sum : term.lorentz_dirac) {
      std::vector<TensorTerm> parts;
      const auto add = [&](const TensorTerm &part, ScalarId coefficient) {
        parts.push_back(part);
        parts.back().coefficient = names.product(coefficient, pool);
      };
      for (const TensorTerm &part : sum.terms) {
        const auto [real, imaginary] = complex_parts(part.coefficient, pool);
        if (imaginary == zero) {
          add(part, part.coefficient);
          continue;
        }
        if (real != zero) add(part, real);
        add(part, pool.mul(pool.imag(), imaginary));
      }
      sum.terms = std::move(parts);
    }
  }
} // namespace FunKit
