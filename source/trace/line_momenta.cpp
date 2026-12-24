#include "line_momenta.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <variant>

#include "exceptions.hpp"
#include "tensor/instantiate.hpp"

namespace FunKit
{
  namespace
  {
    // A momentum over some names
    Momentum momentum(const std::map<std::string, Rational> &factors, const std::vector<std::string> &names)
    {
      Momentum result{decltype(Momentum::coefficients)(names.size())};
      for (const auto &[name, factor] : factors) {
        const auto position = std::ranges::find(names, name);
        if (position == names.end()) loud_throw("A line has the unknown momentum '" + name + "'.");
        result.coefficients[static_cast<std::size_t>(position - names.begin())] = factor;
      }
      return result;
    }
  } // namespace

  std::string LineMomentum::name() const
  {
    std::string result = loop;
    for (const auto &[momentum, factor] : added) {
      const Rational size = factor < 0 ? -factor : factor;
      result += factor < 0 ? " - " : " + ";
      if (size != 1) result += size.to_string() + " ";
      result += momentum;
    }
    return result;
  }

  LineMomentum shortest_line(const std::string &loop, std::span<const TensorSum *const> sums)
  {
    using Added = std::map<std::string, Rational>;
    std::map<Added, std::size_t> lines{{{}, 0}}; // how often each occurs
    for (const TensorSum *sum : sums) {
      const auto l = static_cast<std::size_t>(std::ranges::find(sum->momenta, loop) - sum->momenta.begin());
      if (l == sum->momenta.size()) continue;
      for (const TensorTerm &term : sum->terms)
        for (const TensorFactor &factor : term.factors)
          for (const Argument &argument : factor.arguments) {
            const auto *id = std::get_if<MomentumId>(&argument);
            if (!id) continue;
            const auto &factors = term.momenta[id->value].coefficients;
            if (factors[l].is_zero()) continue;
            Added added;
            for (std::size_t i = 0; i < factors.size(); ++i)
              if (i != l && !factors[i].is_zero()) added.emplace(sum->momenta[i], factors[i] / factors[l]);
            ++lines[added];
          }
    }

    LineMomentum best{loop, {}};
    std::optional<std::size_t> fewest;
    for (const auto &[candidate, unused] : lines) {
      std::size_t terms = 0; // of all lines, besides the candidate
      for (const auto &[line, count] : lines) {
        Added rest = line;
        for (const auto &[name, factor] : candidate)
          rest[name] -= factor;
        terms += count * static_cast<std::size_t>(
                             std::ranges::count_if(rest, [](const auto &term) { return !term.second.is_zero(); }));
      }
      if (fewest && terms >= *fewest) continue;
      fewest = terms;
      best.added = candidate;
    }
    return best;
  }

  TensorSum with_line(const TensorSum &sum, const LineMomentum &line, ScalarPool &pool)
  {
    std::vector<std::string> names = sum.momenta;
    std::ranges::replace(names, line.loop, line.name());
    for (const auto &[added, factor] : line.added)
      if (std::ranges::find(names, added) == names.end()) names.push_back(added);
    std::vector<Momentum> momenta;
    for (std::size_t i = 0; i < sum.momenta.size(); ++i) {
      const std::string &name = names[i];
      std::map<std::string, Rational> factors{{name, 1}};
      if (name == line.name())
        for (const auto &[added, factor] : line.added)
          factors[added] = -factor;
      momenta.push_back(momentum(factors, names));
    }
    return replace_momenta(sum, momenta, names, pool);
  }

  ScalarId without_lines(ScalarId scalar, std::span<const LineMomentum> lines, const std::vector<std::string> &names,
                         ScalarPool &pool)
  {
    std::vector<std::string> all = names;
    std::vector<Momentum> momenta;
    for (const std::string &name : names)
      momenta.push_back(momentum({{name, 1}}, names));
    for (const LineMomentum &line : lines) {
      std::map<std::string, Rational> factors = line.added;
      factors[line.loop] = 1;
      all.push_back(line.name());
      momenta.push_back(momentum(factors, names));
    }
    return replace_momenta(scalar, all, momenta, names, pool);
  }
} // namespace FunKit
