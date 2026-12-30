#include "trace/cancel_powers.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace FunKit
{
  namespace
  {
    using Kind = Operation::Kind;

    // Adds the bases of negative powers in the factors of a scalar, or in those of the terms of a sum
    void collect_divisors(ScalarId scalar, const ScalarPool &pool, std::set<ScalarId> &divisors)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Add)
        for (const ScalarId term : node.args)
          collect_divisors(term, pool, divisors);
      if (node.kind != ScalarKind::Mul) return;
      for (std::size_t i = 0; i < node.args.size(); ++i)
        if (node.weights[i] < 0 && pool.node(node.args[i]).kind != ScalarKind::Number) divisors.insert(node.args[i]);
    }

    // Finds powers of one scalar, the base, in others: x = base^power(x) y, where y is divided(x, power(x))
    class PowersOf
    {
    public:
      PowersOf(ScalarId base, ScalarPool &pool) : base_(base), pool_(pool) {}

      // The largest power that is seen to be a factor
      Rational power(ScalarId scalar)
      {
        if (scalar == base_) return 1;
        if (const auto known = powers_.find(scalar); known != powers_.end()) return known->second;
        const ScalarNode node = pool_.node(scalar);
        Rational result = 0;
        if (node.kind == ScalarKind::Mul) {
          for (std::size_t i = 0; i < node.args.size(); ++i)
            result = result + node.weights[i] * power_in_factor(node.args[i], node.weights[i]);
        } else if (node.kind == ScalarKind::Add) {
          result = power(node.args[0]);
          for (const ScalarId term : node.args)
            result = std::min(result, power(term));
          if (node.number != 0) result = std::min(result, Rational(0));
        }
        powers_.emplace(scalar, result);
        return result;
      }

      // scalar/base^exponent, with the powers of the base in one place
      ScalarId divided(ScalarId scalar, const Rational &exponent)
      {
        const ScalarNode node = pool_.node(scalar);
        // The node is a view into the pool, which grows here
        const std::vector<ScalarId> args(node.args.begin(), node.args.end());
        const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
        const ScalarId number = pool_.number(node.number), rest = pool_.pow(base_, -exponent);
        if (scalar != base_ && node.kind == ScalarKind::Add) {
          std::vector<ScalarId> terms{pool_.mul(number, rest)};
          for (std::size_t i = 0; i < args.size(); ++i)
            terms.push_back(pool_.mul(pool_.number(weights[i]), divided(args[i], exponent)));
          return pool_.add(terms);
        }
        if (scalar != base_ && node.kind == ScalarKind::Mul) {
          std::vector<ScalarId> factors{number, pool_.pow(base_, power(scalar) - exponent)};
          for (std::size_t i = 0; i < args.size(); ++i) {
            const Rational found = power_in_factor(args[i], weights[i]);
            const ScalarId factor = args[i] == base_ ? pool_.number(1) : found == 0 ? args[i] : divided(args[i], found);
            factors.push_back(pool_.pow(factor, weights[i]));
          }
          return pool_.mul(factors);
        }
        return pool_.mul(scalar, rest);
      }

    private:
      const ScalarId base_;
      ScalarPool &pool_;
      std::unordered_map<ScalarId, Rational> powers_;

      // The power of the base in a factor x of x^exponent. (a b)^(1/2) is not split, as a may be negative.
      Rational power_in_factor(ScalarId factor, const Rational &exponent)
      {
        return factor == base_ || exponent.is_integer() ? power(factor) : Rational(0);
      }
    };

    // The position of a scalar among the inputs of a kernel, which it is added to if necessary
    PosIdx input_position(ScalarId scalar, std::vector<ScalarId> &inputs)
    {
      const auto found = std::ranges::find(inputs, scalar);
      const auto position = static_cast<PosIdx>(found - inputs.begin());
      if (found == inputs.end()) inputs.push_back(scalar);
      return position;
    }

    // Finds powers of a scalar in the results of a trace, and divides them by it
    class PowersInTrace
    {
    public:
      PowersInTrace(const TraceResult &trace, const std::vector<ScalarId> &inputs, PowersOf &powers)
          : trace_(trace), powers_(powers)
      {
        for (const auto &[kind, a, b, c] : trace.operations)
          switch (kind) {
          case Kind::Constant:
            found_.push_back(0);
            break;
          case Kind::Input:
            // One that contains a division is left as it is
            found_.push_back(std::max(powers.power(inputs.at(a)), Rational(0)));
            break;
          case Kind::Add:
          case Kind::Subtract:
            found_.push_back(std::min(found_.at(a), found_.at(b)));
            break;
          case Kind::Multiply:
            found_.push_back(found_.at(a) + found_.at(b));
            break;
          case Kind::MultiplyAdd:
            found_.push_back(std::min(found_.at(a) + found_.at(b), found_.at(c)));
            break;
          case Kind::Negate:
            found_.push_back(found_.at(a));
            break;
          }
      }

      // The largest power that is seen to be a factor of the trace
      Rational power() const
      {
        std::optional<Rational> result;
        for (const std::optional<PosIdx> &part : {trace_.real, trace_.imaginary})
          if (part) result = result ? std::min(*result, found_.at(*part)) : found_.at(*part);
        return result.value_or(0);
      }

      // The trace divided by this power, which is not larger than power()
      TraceResult divided(const Rational &exponent, std::vector<ScalarId> &inputs, const ScalarPool &pool) const
      {
        // The powers that each result is divided by for later operations
        std::vector<std::set<Rational>> needed(trace_.operations.size());
        for (const std::optional<PosIdx> &part : {trace_.real, trace_.imaginary})
          if (part) needed.at(*part).insert(exponent);
        for (std::size_t i = needed.size(); i-- > 0;)
          for (const Rational &power : needed[i]) {
            const auto &[kind, a, b, c] = trace_.operations[i];
            if (kind == Kind::Constant || kind == Kind::Input) continue;
            const bool product = kind == Kind::Multiply || kind == Kind::MultiplyAdd;
            const Rational first = product ? from_first_factor(a, power) : power;
            needed.at(a).insert(first);
            if (kind != Kind::Negate) needed.at(b).insert(product ? power - first : power);
            if (kind == Kind::MultiplyAdd) needed.at(c).insert(power);
          }

        TraceResult result;
        std::map<std::pair<PosIdx, Rational>, PosIdx> positions; // of these results in the new trace
        const auto add = [&](const Operation &operation) {
          result.operations.push_back(operation);
          return static_cast<PosIdx>(result.operations.size() - 1);
        };
        const auto add_constant = [&](double value) {
          result.constants.push_back(value);
          return add({Kind::Constant, static_cast<PosIdx>(result.constants.size() - 1)});
        };
        const auto is_one = [&](PosIdx position) {
          const Operation &operation = result.operations[position];
          return operation.kind == Kind::Constant && result.constants[operation.a] == 1;
        };
        for (std::size_t i = 0; i < needed.size(); ++i)
          for (const Rational &power : needed[i]) {
            const auto &[kind, a, b, c] = trace_.operations[i];
            PosIdx &position = positions[{static_cast<PosIdx>(i), power}];
            if (kind == Kind::Constant) {
              position = add_constant(trace_.constants.at(a));
            } else if (kind == Kind::Input) {
              const ScalarId input = power == 0 ? inputs.at(a) : powers_.divided(inputs.at(a), power);
              const ScalarNode node = pool.node(input);
              position = node.kind == ScalarKind::Number ? add_constant(node.number.to_double())
                                                         : add({kind, input_position(input, inputs)});
            } else if (kind == Kind::Negate) {
              position = add({kind, positions.at({a, power})});
            } else if (kind == Kind::Add || kind == Kind::Subtract) {
              position = add({kind, positions.at({a, power}), positions.at({b, power})});
            } else {
              const Rational first = from_first_factor(a, power);
              const PosIdx x = positions.at({a, first}), y = positions.at({b, power - first});
              const bool trivial = is_one(x) || is_one(y);
              const PosIdx other = is_one(x) ? y : x;
              if (kind == Kind::Multiply) {
                position = trivial ? other : add({kind, x, y});
              } else {
                const PosIdx z = positions.at({c, power});
                position = trivial ? add({Kind::Add, other, z}) : add({kind, x, y, z});
              }
            }
          }
        if (trace_.real) result.real = positions.at({*trace_.real, exponent});
        if (trace_.imaginary) result.imaginary = positions.at({*trace_.imaginary, exponent});
        return result;
      }

    private:
      const TraceResult &trace_;
      PowersOf &powers_;
      std::vector<Rational> found_; // per operation, at least 0

      // How much of a power is divided out of the first factor of a product: as much as possible
      Rational from_first_factor(PosIdx factor, const Rational &power) const
      {
        return std::min(found_.at(factor), power);
      }
    };

    // The largest power that is seen to be in the factors of each part of a table
    Rational power_in(const TraceFromTable &table, const std::vector<ScalarId> &inputs, PowersOf &powers)
    {
      std::optional<Rational> result;
      for (const TraceFromTable::Part &part : table.parts) {
        Rational power = 0;
        for (const PosIdx factor : part.factors)
          power = power + std::max(powers.power(inputs.at(factor)), Rational(0));
        result = result ? std::min(*result, power) : power;
      }
      return result.value_or(0);
    }

    // Divides the factors of a table by a power that is not larger than power_in()
    void divide(TraceFromTable &table, const Rational &exponent, std::vector<ScalarId> &inputs, PowersOf &powers,
                ScalarPool &pool)
    {
      for (TraceFromTable::Part &part : table.parts) {
        Rational left = exponent;
        std::vector<PosIdx> factors;
        for (const PosIdx factor : part.factors) {
          const Rational power = std::min(std::max(powers.power(inputs.at(factor)), Rational(0)), left);
          left = left - power;
          const ScalarId quotient = power == 0 ? inputs.at(factor) : powers.divided(inputs.at(factor), power);
          if (quotient != pool.number(1)) factors.push_back(input_position(quotient, inputs));
        }
        part.factors = std::move(factors);
      }
    }
  } // namespace

  void cancel_powers(TracedKernel &kernel, const std::set<ScalarId> &kept)
  {
    ScalarPool &pool = kernel.scalars;
    std::vector<std::vector<ScalarId *>> coefficients(kernel.traces.size()); // per trace
    for (KernelOutput &output : kernel.outputs)
      for (KernelOutput::Term &term : output.terms)
        coefficients.at(term.trace).push_back(&term.coefficient);

    std::map<ScalarId, PowersOf> powers; // per base
    for (std::size_t i = 0; i < kernel.traces.size(); ++i) {
      TraceFromTable *table = i < kernel.tables.size() && kernel.tables[i] ? &*kernel.tables[i] : nullptr;
      std::set<ScalarId> divisors;
      for (const ScalarId *coefficient : coefficients[i])
        collect_divisors(*coefficient, pool, divisors);
      for (const ScalarId base : divisors) {
        if (kept.contains(base)) continue;
        PowersOf &powers_of_base = powers.try_emplace(base, base, pool).first->second;
        Rational divided_by = 0;
        for (const ScalarId *coefficient : coefficients[i])
          divided_by = std::max(divided_by, -powers_of_base.power(*coefficient));
        const PowersInTrace in_trace(kernel.traces[i], kernel.inputs, powers_of_base);
        Rational exponent = std::min(divided_by, in_trace.power());
        if (table) exponent = std::min(exponent, power_in(*table, kernel.inputs, powers_of_base));
        if (exponent != 0) {
          kernel.traces[i] = in_trace.divided(exponent, kernel.inputs, pool);
          if (table) divide(*table, exponent, kernel.inputs, powers_of_base, pool);
        }
        // This also cancels between the factors of a coefficient
        for (ScalarId *coefficient : coefficients[i])
          *coefficient = powers_of_base.divided(*coefficient, -exponent);
      }
    }
  }
} // namespace FunKit
