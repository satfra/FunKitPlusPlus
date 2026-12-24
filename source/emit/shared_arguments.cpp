#include "shared_arguments.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "theory/symbols.hpp"
#include "trace/scalar_value.hpp"

namespace FunKit
{
  namespace
  {
    // An angle as sign * (another one) + turn * Pi, up to 2 Pi
    struct Turn {
      int sign;
      Rational turn;
    };

    class ArgumentSharing
    {
    public:
      ArgumentSharing(std::span<const ScalarId> scalars, ScalarPool &pool,
                      const std::map<std::string, std::string> &shared_grids)
          : scalars_(scalars), pool_(pool), shared_grids_(shared_grids)
      {
      }

      std::vector<ScalarId> run()
      {
        std::vector<ScalarId> result(scalars_.begin(), scalars_.end());
        for (const ScalarId scalar : scalars_)
          find_lookups(scalar);
        if (arguments_.size() < 2) return result;
        for (const ScalarId argument : arguments_)
          find_names(argument);
        evaluate_arguments();
        if (values_.front().size() < needed_points) return result;
        compare_arguments();

        // From the inside out, as a lookup can be within the argument of another one
        std::unordered_map<ScalarId, ScalarId> replacements;
        for (const ScalarId lookup : lookups_)
          replacements.emplace(lookup, with_shared_arguments(lookup, replacements));
        for (ScalarId &scalar : result)
          scalar = substitute(scalar, replacements, pool_);
        return result;
      }

    private:
      // What an argument is replaced by: the first equal one, or a turn of an earlier angle
      struct Source {
        ScalarId argument;
        std::optional<Turn> turn = {};
      };

      static constexpr std::size_t needed_points = 64, tried_points = 2000;
      static constexpr double tolerance = 1e-10;
      static constexpr int turns = 12; // in units of Pi/12

      std::span<const ScalarId> scalars_;
      ScalarPool &pool_;
      const std::map<std::string, std::string> &shared_grids_;
      std::unordered_set<ScalarId> searched_, searched_for_names_;
      std::vector<ScalarId> lookups_;             // on shared grids, those within an argument of another one before it
      std::vector<ScalarId> arguments_;           // of the lookups, each once
      std::set<std::string> symbols_, functions_; // in the arguments
      std::vector<std::vector<double>> values_;   // of each argument at each point
      std::unordered_map<ScalarId, Source> sources_;

      std::vector<ScalarId> arguments_of(ScalarId scalar) const
      {
        const ScalarNode node = pool_.node(scalar);
        return {node.args.begin(), node.args.end()};
      }

      void find_lookups(ScalarId scalar)
      {
        if (!searched_.insert(scalar).second) return;
        const std::vector<ScalarId> arguments = arguments_of(scalar);
        for (const ScalarId argument : arguments)
          find_lookups(argument);
        const ScalarNode node = pool_.node(scalar);
        if (node.kind != ScalarKind::Call || !shared_grids_.contains(pool_.name(node))) return;
        lookups_.push_back(scalar);
        for (const ScalarId argument : arguments)
          if (std::ranges::find(arguments_, argument) == arguments_.end()) arguments_.push_back(argument);
      }

      void find_names(ScalarId scalar)
      {
        if (!searched_for_names_.insert(scalar).second) return;
        const ScalarNode node = pool_.node(scalar);
        if (node.kind == ScalarKind::Symbol && pool_.name(node) != "Pi") symbols_.insert(pool_.name(node));
        if (node.kind == ScalarKind::Call && !builtin_functions().contains(pool_.name(node)))
          functions_.insert(pool_.name(node));
        for (const ScalarId argument : node.args)
          find_names(argument);
      }

      void evaluate_arguments()
      {
        values_.resize(arguments_.size());
        std::mt19937_64 random; // with the default seed, so that the same input always has the same code
        const auto between_0_and_1 = [&] { return static_cast<double>(random() >> 11) * 0x1p-53; };
        for (std::size_t i = 0; i < tried_points && values_.front().size() < needed_points; ++i) {
          EvaluationPoint point;
          for (const std::string &symbol : symbols_) {
            // Mostly below 1, as each could be a cosine
            const double value = between_0_and_1() < 0.75 ? 0.1 + 0.8 * between_0_and_1() : 1 + 9 * between_0_and_1();
            point.symbols[symbol] = between_0_and_1() < 0.5 ? -value : value;
          }
          for (const std::string &function : functions_)
            point.functions[function] = [number = between_0_and_1()](std::span<const double> x) {
              double value = number;
              for (const double argument : x)
                value = 1 / (1 + (argument - value) * (argument - value));
              return value;
            };
          if (const auto values = values_at(point))
            for (std::size_t a = 0; a < values_.size(); ++a)
              values_[a].push_back((*values)[a]);
        }
      }

      // The values of all arguments, if they are real and finite
      std::optional<std::vector<double>> values_at(const EvaluationPoint &point) const
      {
        ScalarEvaluator evaluator(pool_, point);
        std::vector<double> values;
        try {
          for (const ScalarId argument : arguments_) {
            const std::complex<double> value = evaluator(argument);
            if (value.imag() != 0 || !std::isfinite(value.real())) return std::nullopt;
            values.push_back(value.real());
          }
        } catch (const std::runtime_error &) { // a function has a complex argument
          return std::nullopt;
        }
        return values;
      }

      void compare_arguments()
      {
        std::vector<std::size_t> kept; // positions in arguments_
        for (std::size_t a = 0; a < arguments_.size(); ++a) {
          const auto source = source_of(a, kept);
          if (!source) kept.push_back(a);
          sources_.emplace(arguments_[a], source.value_or(Source{arguments_[a]}));
        }
      }

      std::optional<Source> source_of(std::size_t a, const std::vector<std::size_t> &kept) const
      {
        for (const std::size_t k : kept)
          if (std::ranges::equal(values_[a], values_[k], [](double x, double y) {
                return std::abs(x - y) <= tolerance * std::max(std::abs(x), std::abs(y));
              }))
            return Source{arguments_[k]};
        if (is_angle(arguments_[a]))
          for (const std::size_t k : kept)
            if (is_angle(arguments_[k]))
              if (const auto turn = turn_between(values_[k], values_[a])) return Source{arguments_[k], turn};
        return std::nullopt;
      }

      bool is_angle(ScalarId scalar) const
      {
        const ScalarNode node = pool_.node(scalar);
        return node.kind == ScalarKind::Call && pool_.name(node) == "ArcTan";
      }

      static std::optional<Turn> turn_between(const std::vector<double> &from, const std::vector<double> &to)
      {
        constexpr double pi = std::numbers::pi;
        for (const int sign : {1, -1}) {
          const double first = std::remainder(to[0] - sign * from[0], 2 * pi);
          auto turn = static_cast<std::int64_t>(std::lround(first / pi * turns));
          if (turn == -turns) turn = turns; // the same angle, whichever rounding gives
          bool fits = true;
          for (std::size_t i = 0; i < from.size(); ++i)
            fits = fits && std::abs(std::remainder(to[i] - sign * from[i] - static_cast<double>(turn) * pi / turns,
                                                   2 * pi)) < tolerance;
          if (fits) return Turn{sign, Rational(turn, turns)};
        }
        return std::nullopt;
      }

      ScalarId with_shared_arguments(ScalarId lookup, const std::unordered_map<ScalarId, ScalarId> &replacements)
      {
        std::vector<ScalarId> arguments = arguments_of(lookup);
        for (ScalarId &argument : arguments) {
          const auto &[source, turn] = sources_.at(argument);
          argument = substitute(source, replacements, pool_);
          if (turn) argument = pool_.call(turned_angle, {argument, pool_.number(turn->sign), pool_.number(turn->turn)});
        }
        return pool_.call(std::string(pool_.name(pool_.node(lookup))), std::move(arguments));
      }
    };
  } // namespace

  std::vector<ScalarId> share_arguments(std::span<const ScalarId> scalars, ScalarPool &pool,
                                        const std::map<std::string, std::string> &shared_grids)
  {
    return ArgumentSharing(scalars, pool, shared_grids).run();
  }
} // namespace FunKit
