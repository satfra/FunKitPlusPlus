#include "rounding_errors.hpp"

#ifdef FUNKIT_HAS_NUMTRACER

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>

#include "exceptions.hpp"
#include "numtracer_momenta.hpp"

namespace FunKit
{
  namespace
  {
    // Whether everything in a scalar has a value at a point
    bool has_value(ScalarId scalar, const EvaluationPoint &point, const ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Symbol)
        return pool.name(node) == "Pi" || point.symbols.contains(pool.name(node)) ||
               point.momenta.contains(pool.name(node));
      if (node.kind == ScalarKind::Call) {
        const std::string &name = pool.name(node);
        if (name != "sp" && name != "sps" && name != "vec" && !builtin_functions().contains(name)) return false;
      }
      return std::ranges::all_of(node.args, [&](ScalarId argument) { return has_value(argument, point, pool); });
    }

    // The closest number with the 24 binary digits of single precision, without its limits on the size
    double to_single_precision(double x)
    {
      const double shifted = x * ((1 << 29) + 1);
      return shifted - (shifted - x);
    }

    // Writes the results of all instructions at one point to `results`, with every number rounded by `round`
    template <class Round>
    void run_at(const std::vector<numtracer::RInstr> &instructions, std::span<const std::vector<double> *const> inputs,
                std::size_t point, std::vector<double> &results, const Round &round)
    {
      results.clear();
      const auto result = [&](int position) { return position < 0 ? 0. : results[static_cast<std::size_t>(position)]; };
      for (const numtracer::RInstr &instruction : instructions)
        switch (instruction.op) {
        case numtracer::RCONST:
          results.push_back(round(instruction.value));
          break;
        case numtracer::RVAR:
          results.push_back(round((*inputs[static_cast<std::size_t>(instruction.a)])[point]));
          break;
        case numtracer::RADD:
          results.push_back(round(result(instruction.a) + result(instruction.b)));
          break;
        case numtracer::RMUL:
          results.push_back(round(result(instruction.a) * result(instruction.b)));
          break;
        case numtracer::RNEG:
          results.push_back(-result(instruction.a));
          break;
        default:
          loud_throw("NumTracer returned an unknown operation.");
        }
    }

    // The largest difference at these points, relative to the largest exact value; 0 if all of these are 0
    double relative_difference(std::span<const std::complex<double>> values,
                               std::span<const std::complex<double>> exact)
    {
      double largest = 0, error = 0;
      for (std::size_t point = 0; point < exact.size(); ++point) {
        largest = std::max(largest, std::abs(exact[point]));
        error = std::max(error, std::abs(values[point] - exact[point]));
      }
      return largest > 0 ? error / largest : 0;
    }

    // Random numbers, the same ones in every run
    class Random
    {
    public:
      double between(double low, double high)
      {
        return low + (high - low) * static_cast<double>(generator_()) / 4294967296.;
      }

    private:
      std::mt19937 generator_;
    };

    using Variables = std::map<std::string, double>;

    // The point with these values. None if a component of a momentum is not real there, unless these are ignored
    std::optional<EvaluationPoint> point_at(const Variables &variables, const Frame &frame, const ScalarPool &pool,
                                            bool ignore_imaginary = false)
    {
      EvaluationPoint point;
      for (const auto &[name, value] : variables)
        point.symbols[name] = value;
      ScalarEvaluator evaluate(pool, point);
      std::map<std::string, std::vector<double>> momenta;
      for (const Frame::Entry &entry : frame.momenta)
        for (const ScalarId component : entry.components) {
          const std::complex<double> value = evaluate(component);
          if (value.imag() != 0 && !ignore_imaginary) return std::nullopt;
          momenta[entry.momentum].push_back(value.real());
        }
      point.momenta = std::move(momenta);
      return point;
    }

    // A point with these lengths and random values for the other variables, cosines and angles, which are put into
    // `variables`
    EvaluationPoint random_directions(Variables &variables, const Frame &frame, const ScalarPool &pool, Random &random)
    {
      std::vector<std::string> others;
      for (const std::string &variable : frame.variables())
        if (!variables.contains(variable)) others.push_back(variable);
      for (int trial = 0; trial < 200; ++trial) {
        for (const std::string &variable : others)
          variables[variable] = random.between(-0.9, 0.9);
        if (std::optional<EvaluationPoint> point = point_at(variables, frame, pool)) return *std::move(point);
      }
      return *point_at(variables, frame, pool, true);
    }

    // Changes the variables of the loop until inverse_square is 1/(target loop^2), none if it stays smaller
    std::optional<EvaluationPoint> approach(ScalarId inverse_square, const std::string &loop, double target,
                                            Variables variables, const Frame &frame, const ScalarPool &pool,
                                            Random &random)
    {
      // 1/(inverse_square loop^2), infinite where there is no point
      const auto square = [&](const Variables &at) {
        const std::optional<EvaluationPoint> point = point_at(at, frame, pool);
        if (!point || at.at(loop) <= 0) return std::numeric_limits<double>::infinity();
        return 1 / std::abs(ScalarEvaluator(pool, *point)(inverse_square)) / std::pow(at.at(loop), 2);
      };
      double smallest = square(variables);
      for (int trial = 0; trial < 3000; ++trial) {
        Variables next = variables;
        // Steps of any size, also small ones for a cosine that must be close to 1
        for (const std::string &variable : frame.loop)
          next[variable] += (random.between(-1, 1) < 0 ? -1 : 1) * std::pow(10., random.between(-5, 0));
        const double value = square(next);
        if (!(value < smallest)) continue;
        if (value <= target) {
          // Between the two points, to the same distance every time
          for (int halving = 0; halving < 20; ++halving) {
            Variables middle = variables;
            for (const std::string &variable : frame.loop)
              middle[variable] = (variables.at(variable) + next.at(variable)) / 2;
            (square(middle) <= target ? next : variables) = std::move(middle);
          }
          return point_at(next, frame, pool);
        }
        variables = std::move(next);
        smallest = value;
      }
      return std::nullopt;
    }

    std::vector<std::string> lengths_of(const Frame &frame, ScalarPool &pool)
    {
      std::vector<std::string> result;
      for (const ScalarId length : all_lengths(frame, pool))
        result.push_back(pool.to_text(length));
      return result;
    }
  } // namespace

  RoundingErrors::RoundingErrors(const Frame &frame, ScalarPool &pool) : pool_(pool), similar_(4)
  {
    constexpr int choices_of_lengths = 12;
    Random random;
    const std::vector<std::string> names = lengths_of(frame, pool);
    for (int choice = 0; choice < choices_of_lengths; ++choice) {
      Variables lengths;
      for (const std::string &length : names) {
        const bool of_loop = std::ranges::find(frame.loop, length) != frame.loop.end();
        lengths[length] = of_loop ? 1. : std::pow(10., random.between(-3, 1));
      }
      for (std::size_t direction = 0; direction < similar_; ++direction) {
        Variables variables = lengths;
        points_.push_back(random_directions(variables, frame, pool, random));
      }
    }
  }

  RoundingErrors::RoundingErrors(const Frame &frame, std::span<const ScalarId> inverse_squares, ScalarId loop,
                                 double small, ScalarPool &pool)
      : pool_(pool), similar_(3)
  {
    Random random;
    const std::vector<std::string> names = lengths_of(frame, pool);
    const std::string name_of_loop = pool.to_text(loop);
    for (const ScalarId inverse_square : inverse_squares) {
      std::vector<EvaluationPoint> found;
      while (found.size() < similar_) {
        Variables variables;
        for (const std::string &length : names)
          variables[length] = std::pow(10., random.between(-0.3, 0.3));
        random_directions(variables, frame, pool, random);
        std::optional<EvaluationPoint> point =
            approach(inverse_square, name_of_loop, small, std::move(variables), frame, pool, random);
        if (!point) break;
        found.push_back(*std::move(point));
      }
      if (found.size() == similar_) std::ranges::move(found, std::back_inserter(points_));
    }
  }

  const std::vector<double> &RoundingErrors::values(ScalarId scalar)
  {
    const auto [it, added] = values_.try_emplace(scalar);
    if (!added || points_.empty()) return it->second;
    if (!has_value(scalar, points_.front(), pool_))
      it->second.assign(points_.size(), 0.5 + static_cast<double>(values_.size() % 7) / 7.);
    else
      for (const EvaluationPoint &point : points_)
        it->second.push_back(ScalarEvaluator(pool_, point)(scalar).real());
    return it->second;
  }

  RoundingErrors::Results RoundingErrors::run(const numtracer::GenProg &program,
                                              std::span<const std::vector<double> *const> inputs) const
  {
    Results result;
    std::vector<double> values;
    const auto value = [&](int root) { return root < 0 ? 0. : values[static_cast<std::size_t>(root)]; };
    for (std::size_t point = 0; point < points_.size(); ++point) {
      run_at(program.ins, inputs, point, values, [](double x) { return x; });
      result.exact.emplace_back(value(program.root), value(program.rootIm));
      run_at(program.ins, inputs, point, values, to_single_precision);
      result.rounded.emplace_back(value(program.root), value(program.rootIm));
    }
    return result;
  }

  double RoundingErrors::difference(const Results &results, const Results &reference) const
  {
    constexpr double lost = 1e-2;
    double worst = 0;
    for (std::size_t first = 0; first < points_.size(); first += similar_) {
      const auto here = [&](const std::vector<std::complex<double>> &values) {
        return std::span(values).subspan(first, similar_);
      };
      if (relative_difference(here(reference.rounded), here(reference.exact)) < lost)
        worst = std::max(worst, relative_difference(here(results.exact), here(reference.exact)));
    }
    return worst;
  }

  std::vector<std::vector<double>> RoundingErrors::results(const std::vector<numtracer::RInstr> &instructions,
                                                           std::span<const int> roots,
                                                           std::span<const std::vector<double> *const> inputs) const
  {
    std::vector<std::vector<double>> values(roots.size());
    std::vector<double> results;
    for (std::size_t point = 0; point < points_.size(); ++point) {
      run_at(instructions, inputs, point, results, [](double x) { return x; });
      for (std::size_t r = 0; r < roots.size(); ++r)
        values[r].push_back(roots[r] < 0 ? 0. : results[static_cast<std::size_t>(roots[r])]);
    }
    return values;
  }

  double RoundingErrors::difference(std::span<const std::complex<double>> values,
                                    std::span<const std::complex<double>> exact) const
  {
    double worst = 0;
    for (std::size_t first = 0; first < points_.size(); first += similar_)
      worst = std::max(worst, relative_difference(values.subspan(first, similar_), exact.subspan(first, similar_)));
    return worst;
  }
} // namespace FunKit

#endif
