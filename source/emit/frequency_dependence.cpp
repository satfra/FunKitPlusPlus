#include "frequency_dependence.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "theory/symbols.hpp"

namespace FunKit
{
  namespace
  {
    // Whether scalars contain a variable
    class Dependence
    {
    public:
      Dependence(std::string_view variable, const ScalarPool &pool) : variable_(variable), pool_(pool) {}

      bool operator()(ScalarId scalar)
      {
        if (const auto it = known_.find(scalar); it != known_.end()) return it->second;
        const ScalarNode node = pool_.node(scalar);
        const bool result = (node.kind == ScalarKind::Symbol && pool_.name(node) == variable_) ||
                            std::ranges::any_of(node.args, [&](ScalarId argument) { return (*this)(argument); });
        known_.emplace(scalar, result);
        return result;
      }

    private:
      std::string_view variable_;
      const ScalarPool &pool_;
      std::unordered_map<ScalarId, bool> known_;
    };

    class IrrationalPart
    {
    public:
      IrrationalPart(std::string_view variable, ScalarPool &pool) : pool_(pool), has_variable_(variable, pool) {}

      // The first one in a scalar, if there is any
      std::optional<ScalarId> operator()(ScalarId scalar)
      {
        if (!has_variable_(scalar) || !seen_.insert(scalar).second) return {};
        const ScalarNode node = pool_.node(scalar);
        if (node.kind == ScalarKind::Call || node.kind == ScalarKind::Pow) return scalar;
        if (node.kind == ScalarKind::Mul)
          for (std::size_t i = 0; i < node.args.size(); ++i)
            if (!node.weights[i].is_integer() && has_variable_(node.args[i]))
              return pool_.pow(node.args[i], Rational(node.weights[i]));
        for (const ScalarId argument : node.args)
          if (const auto part = (*this)(argument)) return part;
        return {};
      }

    private:
      ScalarPool &pool_; // grows only when a part is found
      Dependence has_variable_;
      std::unordered_set<ScalarId> seen_;
    };

    // Whether regulators cut off scalars at large values of the frequency
    class Cutoff
    {
    public:
      Cutoff(std::string_view frequency, ScalarPool &pool) : pool_(pool), has_frequency_(frequency, pool) {}

      bool operator()(ScalarId scalar)
      {
        const ScalarNode node = pool_.node(scalar);
        const std::vector<ScalarId> args(node.args.begin(), node.args.end());
        switch (node.kind) {
        case ScalarKind::Number:
          return node.number == Rational(0);
        case ScalarKind::Add:
          return node.number == Rational(0) && std::ranges::all_of(args, [&](ScalarId term) { return (*this)(term); });
        case ScalarKind::Mul: {
          const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
          for (std::size_t i = 0; i < args.size(); ++i)
            if (exponents[i] >= Rational(1) && (*this)(args[i])) return true;
          return false;
        }
        case ScalarKind::Call:
          return std::ranges::find(regulator_functions, pool_.name(node)) != regulator_functions.end() &&
                 args.at(0) == pool_.pow(pool_.symbol("k"), Rational(2)) && confines_frequency(args.at(1));
        default:
          return false;
        }
      }

      // The first part that may outgrow a regulator
      std::optional<ScalarId> fast_growing_part(ScalarId scalar)
      {
        if (!has_frequency_(scalar) || !seen_.insert(scalar).second) return {};
        const ScalarNode node = pool_.node(scalar);
        const std::vector<ScalarId> args(node.args.begin(), node.args.end());
        if (node.kind == ScalarKind::Pow || (node.kind == ScalarKind::Call && pool_.name(node) == "Exp")) return scalar;
        if (node.kind == ScalarKind::Mul) {
          const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
          for (std::size_t i = 0; i < args.size(); ++i)
            if (exponents[i] < Rational(0) && (*this)(args[i])) return pool_.pow(args[i], exponents[i]);
        }
        for (const ScalarId argument : args)
          if (const auto part = fast_growing_part(argument)) return part;
        return {};
      }

    private:
      using Quadratic = std::array<ScalarId, 3>; // the coefficients of 1, w and w^2 for the frequency w

      ScalarPool &pool_;
      Dependence has_frequency_;
      std::unordered_set<ScalarId> seen_;

      // Whether q^2 < k^2 only for |w| < k + 2 Pi T. As q^2 is never negative, it is if q^2 = a (w + s)^2 + ... with
      // a >= 1 and |s| <= 2 Pi T.
      bool confines_frequency(ScalarId q2)
      {
        const std::optional<Quadratic> coefficients = quadratic(q2);
        if (!coefficients) return false;
        const ScalarNode a = pool_.node((*coefficients)[2]);
        if (a.kind != ScalarKind::Number || a.number < Rational(1)) return false;
        const ScalarId pi_T = pool_.mul(pool_.symbol("Pi"), pool_.symbol("T"));
        const ScalarId two_a_s = (*coefficients)[1];
        const ScalarNode shift = pool_.node(pool_.mul(two_a_s, pool_.pow(pi_T, Rational(-1)))); // 2 a s/(Pi T)
        const Rational largest = Rational(4) * a.number;
        return shift.kind == ScalarKind::Number && shift.number <= largest && -shift.number <= largest;
      }

      std::optional<Quadratic> quadratic(ScalarId scalar)
      {
        const ScalarId zero = pool_.number(0), one = pool_.number(1);
        if (!has_frequency_(scalar)) return Quadratic{scalar, zero, zero};
        const ScalarNode node = pool_.node(scalar);
        if (node.kind == ScalarKind::Symbol) return Quadratic{zero, one, zero};
        const std::vector<ScalarId> args(node.args.begin(), node.args.end());
        const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
        std::optional<Quadratic> result = Quadratic{pool_.number(node.number), zero, zero};
        if (node.kind == ScalarKind::Add) {
          for (std::size_t i = 0; i < args.size(); ++i) {
            const std::optional<Quadratic> term = quadratic(args[i]);
            if (!term) return {};
            for (std::size_t power = 0; power < term->size(); ++power)
              (*result)[power] = pool_.add((*result)[power], pool_.mul(pool_.number(weights[i]), (*term)[power]));
          }
          return result;
        }
        if (node.kind != ScalarKind::Mul) return {};
        for (std::size_t i = 0; i < args.size() && result; ++i) {
          if (!has_frequency_(args[i])) {
            result = product(*result, {pool_.pow(args[i], weights[i]), zero, zero});
            continue;
          }
          const std::optional<Quadratic> base = quadratic(args[i]);
          if (!base || (weights[i] != Rational(1) && weights[i] != Rational(2))) return {};
          result = product(*result, *base);
          if (result && weights[i] == Rational(2)) result = product(*result, *base);
        }
        return result;
      }

      // None if it contains higher powers
      std::optional<Quadratic> product(const Quadratic &a, const Quadratic &b)
      {
        const ScalarId zero = pool_.number(0);
        Quadratic result{zero, zero, zero};
        for (std::size_t i = 0; i < a.size(); ++i)
          for (std::size_t j = 0; j < b.size(); ++j) {
            const ScalarId term = pool_.mul(a[i], b[j]);
            if (term == zero) continue;
            if (i + j >= result.size()) return {};
            result[i + j] = pool_.add(result[i + j], term);
          }
        return result;
      }
    };
  } // namespace

  std::optional<ScalarId> irrational_part(std::span<const ScalarId> scalars, std::string_view variable,
                                          ScalarPool &pool)
  {
    IrrationalPart irrational_part(variable, pool);
    for (const ScalarId scalar : scalars)
      if (const auto part = irrational_part(scalar)) return part;
    return {};
  }

  bool is_cut_off(ScalarId scalar, std::string_view variable, ScalarPool &pool)
  {
    return Cutoff(variable, pool)(scalar);
  }

  std::optional<ScalarId> fast_growing_part(std::span<const ScalarId> scalars, std::string_view variable,
                                            ScalarPool &pool)
  {
    Cutoff cutoff(variable, pool);
    for (const ScalarId scalar : scalars)
      if (const auto part = cutoff.fast_growing_part(scalar)) return part;
    return {};
  }

  namespace
  {
    Parity of_sum(Parity a, Parity b) { return a == b ? a : Parity::Neither; }

    Parity of_product(Parity a, Parity b)
    {
      if (a == Parity::Neither || b == Parity::Neither) return Parity::Neither;
      return a == b ? Parity::Even : Parity::Odd;
    }
  } // namespace

  Parity ParityFinder::of(ScalarId scalar)
  {
    if (const auto it = known_.find(scalar); it != known_.end()) return it->second;
    const ScalarNode node = pool_.node(scalar);
    std::vector<Parity> parts;
    for (const ScalarId argument : node.args)
      parts.push_back(of(argument));
    const bool all_even = std::ranges::all_of(parts, [](Parity part) { return part == Parity::Even; });

    Parity result = all_even ? Parity::Even : Parity::Neither;
    if (node.kind == ScalarKind::Symbol && pool_.name(node) == variable_) result = Parity::Odd;
    if (node.kind == ScalarKind::Call && pool_.name(node) == "Abs" && parts.at(0) == Parity::Odd) result = Parity::Even;
    if (node.kind == ScalarKind::Add && !all_even) {
      result = node.number == Rational(0) ? parts.front() : Parity::Even;
      for (const Parity part : parts)
        result = of_sum(result, part);
    }
    if (node.kind == ScalarKind::Mul) {
      result = Parity::Even;
      for (std::size_t i = 0; i < parts.size(); ++i) {
        if (parts[i] == Parity::Even) continue;
        const Rational &exponent = node.weights[i];
        const bool even_power = (exponent / Rational(2)).is_integer();
        const Parity power = parts[i] == Parity::Neither || !exponent.is_integer() ? Parity::Neither
                             : even_power                                          ? Parity::Even
                                                                                   : Parity::Odd;
        result = of_product(result, power);
      }
    }
    if (result == Parity::Neither && !mixed_ && std::ranges::find(parts, Parity::Neither) == parts.end())
      mixed_ = scalar;
    return known_.emplace(scalar, result).first->second;
  }

  std::vector<Parity> ParityFinder::of(const TraceResult &trace, std::span<const ScalarId> inputs)
  {
    std::vector<Parity> results;
    for (const auto &[kind, a, b, c] : trace.operations) {
      using Kind = Operation::Kind;
      switch (kind) {
      case Kind::Constant:
        results.push_back(Parity::Even);
        break;
      case Kind::Input:
        results.push_back(of(inputs[a]));
        break;
      case Kind::Add:
      case Kind::Subtract:
        results.push_back(of_sum(results.at(a), results.at(b)));
        break;
      case Kind::Multiply:
        results.push_back(of_product(results.at(a), results.at(b)));
        break;
      case Kind::MultiplyAdd:
        results.push_back(of_sum(of_product(results.at(a), results.at(b)), results.at(c)));
        break;
      case Kind::Negate:
        results.push_back(results.at(a));
        break;
      }
    }
    return results;
  }
} // namespace FunKit
