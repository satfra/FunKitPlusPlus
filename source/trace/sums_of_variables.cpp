#ifdef FUNKIT_HAS_NUMTRACER

#include "sums_of_variables.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

#include "numtracer/codegen/trace_table.hpp"

namespace FunKit
{
  using numtracer::Cx;
  using numtracer::DressedPoly;
  using numtracer::DressedPolyFactory;
  using numtracer::DressingMono;
  using numtracer::Mono;
  using numtracer::MonoExpT;
  using numtracer::Poly;
  using numtracer::PolyFactory;
  using numtracer::PolyScratch;

  namespace
  {
    // Two numbers that differ by less, relative to their size, are the same up to rounding errors
    constexpr double tolerance = 1e-9;

    double size_of(Cx x) { return std::hypot(x.re, x.im); }
    Cx times(Cx x, double factor) { return {x.re * factor, x.im * factor}; }
    // Without a real or imaginary part that is a rounding error
    Cx cleaned(Cx x)
    {
      const auto part = [&](double y) { return std::abs(y) < tolerance * size_of(x) ? 0. : y; };
      return {part(x.re), part(x.im)};
    }
    bool same(const SumOfVariables &a, const SumOfVariables &b)
    {
      return std::ranges::equal(a.terms, b.terms, [](const auto &x, const auto &y) {
        return x.first == y.first && size_of(x.second - y.second) <= tolerance * size_of(x.second);
      });
    }

    Mono with_power(Mono monomial, int symbol, int power)
    {
      monomial.e[symbol] = static_cast<MonoExpT>(power);
      return monomial;
    }
    int power_of(const Mono &monomial, int symbol) { return monomial.e[symbol]; }

    // The number c, if a polynomial depends on x + c y only. Then the terms without y tell all of it
    std::optional<Cx> factor_in_sum(const Poly &polynomial, int x, int y)
    {
      const auto coefficient = [&](const Mono &monomial) {
        const auto it = std::lower_bound(polynomial.terms.begin(), polynomial.terms.end(), monomial,
                                         [](const auto &term, const Mono &wanted) { return term.first < wanted; });
        return it != polynomial.terms.end() && it->first == monomial ? it->second : Cx{0, 0};
      };
      std::optional<Cx> c;
      for (const auto &[monomial, own] : polynomial.terms)
        if (power_of(monomial, y) == 1) {
          const int n = power_of(monomial, x) + 1;
          const Cx without_y = coefficient(with_power(with_power(monomial, x, n), y, 0));
          if (size_of(without_y) == 0) return std::nullopt;
          c = cleaned(own / times(without_y, n));
          break;
        }
      if (!c) return std::nullopt;
      // The coefficients of (x + c y)^n
      const double noise = numtracer::noiseThreshold(polynomial.terms);
      std::size_t found = 0, with_y = 0;
      for (const auto &[monomial, own] : polynomial.terms) {
        if (power_of(monomial, y) != 0) {
          ++with_y;
          continue;
        }
        Cx expected = own;
        for (int left = power_of(monomial, x), k = 1; left > 0; --left, ++k) {
          expected = times(expected * *c, static_cast<double>(left) / k);
          const Cx actual = coefficient(with_power(with_power(monomial, x, left - 1), y, k));
          if (size_of(actual - expected) > tolerance * size_of(expected) + noise) return std::nullopt;
          if (size_of(actual) != 0) ++found;
        }
      }
      return found == with_y ? c : std::nullopt;
    }

    // Terms with the same dressings, and the sums that some of its symbols stand for
    struct Part {
      Poly polynomial;
      std::map<int, SumOfVariables> sums;

      bool contains(int symbol) const
      {
        return std::ranges::any_of(polynomial.terms, [&](const auto &term) { return term.first.e[symbol] != 0; });
      }
      // Eliminates the symbol y, which stands for a variable. `symbols` are all that do
      bool eliminate(int y, ScalarId variable, const std::map<int, ScalarId> &symbols)
      {
        for (const auto &[x, meaning] : symbols) {
          if (x == y) continue;
          const std::optional<Cx> c = factor_in_sum(polynomial, x, y);
          if (!c) continue;
          std::erase_if(polynomial.terms, [&](const auto &term) { return term.first.e[y] != 0; });
          const auto of_y = sums.extract(y);
          SumOfVariables &sum = sums.try_emplace(x, SumOfVariables{{{meaning, Cx{1, 0}}}}).first->second;
          if (of_y.empty())
            sum.terms.push_back({variable, *c});
          else
            for (const auto &[term, factor] : of_y.mapped().terms)
              sum.terms.push_back({term, factor * *c});
          return true;
        }
        return false;
      }
    };
    using Parts = std::map<DressingMono, Part>;

    // Eliminates a dressing that stands for a variable, in the terms where this is possible
    void eliminate(Parts &parts, int dressing, ScalarId variable, const std::map<int, ScalarId> &symbols)
    {
      std::map<DressingMono, std::vector<Parts::const_iterator>> by_others; // that differ only in its power
      for (auto part = parts.cbegin(); part != parts.cend(); ++part) {
        DressingMono others = part->first;
        std::erase(others, dressing);
        by_others[others].push_back(part);
      }
      for (const auto &[others, members] : by_others) {
        if (members.size() < 2) continue;
        // One polynomial, with a new symbol for the dressing
        const int y = members.front()->second.polynomial.nsym;
        Part merged;
        PolyScratch terms;
        bool possible = true;
        for (const auto &member : members) {
          const auto power = std::ranges::count(member->first, dressing);
          for (const auto &[monomial, coefficient] : member->second.polynomial.terms)
            terms.push_back({with_power(monomial, y, static_cast<int>(power)), coefficient});
          // A symbol must stand for the same sum wherever it occurs
          for (const auto &[x, unused] : symbols) {
            if (!member->second.contains(x)) continue;
            const auto own = member->second.sums.find(x);
            const SumOfVariables sum = own != member->second.sums.end() ? own->second : SumOfVariables{};
            possible = possible && same(merged.sums.try_emplace(x, sum).first->second, sum);
          }
        }
        if (!possible) continue;
        std::erase_if(merged.sums, [](const auto &sum) { return sum.second.terms.empty(); });
        merged.polynomial = PolyFactory::from_scratch(y + 1, std::move(terms));
        if (!merged.eliminate(y, variable, symbols)) continue;
        merged.polynomial.nsym = y;
        for (const auto &member : members)
          parts.erase(member);
        parts.emplace(others, std::move(merged));
      }
    }
  } // namespace

  TraceInSums in_sums_of_variables(const DressedPoly &trace, const std::map<int, ScalarId> &symbols,
                                   const std::map<int, ScalarId> &variables, const std::map<int, ScalarId> &dressings,
                                   int first_dressing)
  {
    Parts parts;
    for (const auto &[own, polynomial] : trace.terms) {
      Part &part = parts.emplace(own, Part{polynomial, {}}).first->second;
      for (const auto &[y, variable] : variables)
        if (part.contains(y)) part.eliminate(y, variable, variables);
    }
    for (const auto &[dressing, variable] : dressings)
      eliminate(parts, dressing, variable, symbols);

    TraceInSums result;
    const auto number_of = [&](const SumOfVariables &sum) {
      const auto known =
          std::ranges::find_if(result.sums, [&](const SumOfVariables &other) { return same(sum, other); });
      const auto number = static_cast<std::size_t>(known - result.sums.begin());
      if (known == result.sums.end()) result.sums.push_back(sum);
      return number;
    };
    const auto position = [](std::vector<PowerOfSum> &known, const PowerOfSum &wanted) {
      const auto it = std::ranges::find_if(known, [&](const PowerOfSum &other) {
        return other.sum == wanted.sum && other.power == wanted.power && other.imaginary == wanted.imaginary;
      });
      const auto number = static_cast<int>(it - known.begin());
      if (it == known.end()) known.push_back(wanted);
      return number;
    };
    // The new symbols are known only after all terms were seen, but all polynomials need the same number of them
    std::map<DressingMono, PolyScratch> terms;
    for (const auto &[own, part] : parts)
      for (const auto &[monomial, coefficient] : part.polynomial.terms) {
        Mono left = monomial;
        // The real and imaginary parts of the powers so far: a sum of products of dressings
        std::vector<std::pair<DressingMono, Cx>> factors{{own, coefficient}};
        for (const auto &[x, sum] : part.sums) {
          const int power = power_of(monomial, x);
          if (power == 0) continue;
          left = with_power(std::move(left), x, 0);
          const std::size_t number = number_of(sum);
          if (std::ranges::all_of(sum.terms, [](const auto &term) { return term.second.im == 0; })) {
            left = with_power(std::move(left), trace.nsym + position(result.symbols, {number}), power);
            continue;
          }
          std::vector<std::pair<DressingMono, Cx>> products;
          for (const auto &[dressing, factor] : factors)
            for (const bool imaginary : {false, true}) {
              DressingMono product = dressing;
              product.push_back(first_dressing + position(result.dressings, {number, power, imaginary}));
              products.push_back({std::move(product), imaginary ? factor * Cx{0, 1} : factor});
            }
          factors = std::move(products);
        }
        for (auto &[dressing, factor] : factors)
          terms[numtracer::dressing_mono_sorted(std::move(dressing))].push_back({left, factor});
      }
    const int all_symbols = trace.nsym + static_cast<int>(result.symbols.size());
    result.trace = DressedPolyFactory::zero(all_symbols);
    for (auto &[own, scratch] : terms)
      result.trace.add(own, PolyFactory::from_scratch(all_symbols, std::move(scratch)));
    return result;
  }
} // namespace FunKit

#endif
