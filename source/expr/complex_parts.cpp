#include "expr/complex_parts.hpp"

#include <unordered_map>
#include <vector>

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    // Computes real and imaginary parts, each scalar once
    class PartSplitter
    {
    public:
      explicit PartSplitter(ScalarPool &pool) : pool_(pool), zero_(pool.number(0)) {}

      ComplexParts operator()(ScalarId scalar)
      {
        if (const auto it = known_.find(scalar); it != known_.end()) return it->second;
        const ComplexParts parts = split(scalar);
        known_.emplace(scalar, parts);
        return parts;
      }

    private:
      ScalarPool &pool_;
      ScalarId zero_;
      std::unordered_map<ScalarId, ComplexParts> known_;

      ComplexParts split(ScalarId scalar)
      {
        const ScalarNode node = pool_.node(scalar);
        // The node is a view into the pool, which grows below
        const std::vector<ScalarId> args(node.args.begin(), node.args.end());
        const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
        switch (node.kind) {
        case ScalarKind::Number:
        case ScalarKind::Symbol:
          return {scalar, zero_};
        case ScalarKind::Imag:
          return {zero_, pool_.number(1)};
        case ScalarKind::Call:
          for (const ScalarId argument : args)
            if ((*this)(argument).imaginary != zero_)
              throw InputError("The function '" + pool_.name(pool_.node(scalar)) + "' has the complex argument " +
                               pool_.to_text(argument) + "; complex arguments are not supported.");
          return {scalar, zero_};
        case ScalarKind::Pow:
          if ((*this)(args[0]).imaginary != zero_ || (*this)(args[1]).imaginary != zero_) fail(scalar);
          return {scalar, zero_};
        case ScalarKind::Add: {
          std::vector<ScalarId> real{pool_.number(node.number)}, imaginary;
          for (std::size_t i = 0; i < args.size(); ++i) {
            const ComplexParts term = (*this)(args[i]);
            real.push_back(pool_.mul(pool_.number(weights[i]), term.real));
            imaginary.push_back(pool_.mul(pool_.number(weights[i]), term.imaginary));
          }
          return {pool_.add(real), pool_.add(imaginary)};
        }
        case ScalarKind::Mul: {
          ComplexParts product{pool_.number(node.number), zero_};
          for (std::size_t i = 0; i < args.size(); ++i)
            product = times(product, power(args[i], weights[i], scalar));
          return product;
        }
        }
        loud_throw("Unknown kind of scalar.");
      }

      ComplexParts times(const ComplexParts &a, const ComplexParts &b)
      {
        const ScalarId minus = pool_.number(-1);
        return {pool_.add(pool_.mul(a.real, b.real), pool_.mul({minus, a.imaginary, b.imaginary})),
                pool_.add(pool_.mul(a.real, b.imaginary), pool_.mul(a.imaginary, b.real))};
      }

      // base^exponent, a factor of `product`
      ComplexParts power(ScalarId base, const Rational &exponent, ScalarId product)
      {
        const ComplexParts parts = (*this)(base);
        if (parts.imaginary == zero_) {
          const ScalarNode node = pool_.node(base);
          const Rational number = node.number;
          if (node.kind != ScalarKind::Number || number > 0) return {pool_.pow(base, exponent), zero_};
          // The square root of a negative number; its exponent is between 0 and 1
          if (exponent != Rational(1, 2)) fail(product);
          return {zero_, pool_.pow(pool_.number(-number), exponent)};
        }
        if (!exponent.is_integer()) fail(product);
        ComplexParts factor = parts;
        if (exponent < 0) {
          const ScalarId inverse_square = pool_.pow(
              pool_.add(pool_.pow(parts.real, Rational(2)), pool_.pow(parts.imaginary, Rational(2))), Rational(-1));
          factor = {pool_.mul(parts.real, inverse_square),
                    pool_.mul({pool_.number(-1), parts.imaginary, inverse_square})};
        }
        ComplexParts result = factor;
        for (std::int64_t n = std::abs(exponent.num()); n > 1; --n)
          result = times(result, factor);
        return result;
      }

      [[noreturn]] void fail(ScalarId scalar) const
      {
        throw InputError("The power " + pool_.to_text(scalar) + " of a complex number is not supported.");
      }
    };
  } // namespace

  ComplexParts complex_parts(ScalarId scalar, ScalarPool &pool) { return PartSplitter(pool)(scalar); }
} // namespace FunKit
