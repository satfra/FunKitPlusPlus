#include "trace/simplify_terms.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "tensor/momentum.hpp"
#include "term_key.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    // The product of two projectors with the same momentum, none if it is 0. The transverse one is the sum of the
    // magnetic and the electric one.
    std::optional<ProjectorKind> product(ProjectorKind a, ProjectorKind b)
    {
      using enum ProjectorKind;
      if (a == b || b == Identity) return a;
      if (a == Identity) return b;
      if (a == Transverse && b != Longitudinal) return b;
      if (b == Transverse && a != Longitudinal) return a;
      return std::nullopt;
    }

    // A projector with an index in each slot, not a component
    struct Projector {
      ProjectorKind kind;
      std::array<LabelId, 2> indices;

      LabelId other(LabelId index) const { return indices[indices[0] == index ? 1 : 0]; }
      bool has(LabelId index) const { return indices[0] == index || indices[1] == index; }
    };

    std::optional<Projector> as_projector(const TensorFactor &factor)
    {
      const auto kind = projector_kind(factor);
      if (!kind) return std::nullopt;
      const auto *b = std::get_if<LabelId>(&factor.arguments.back());
      const auto *a = std::get_if<LabelId>(&factor.arguments[factor.arguments.size() - 2]);
      if (!a || !b) return std::nullopt;
      return Projector{*kind, {*a, *b}};
    }

    void set_indices(TensorFactor &projector, LabelId a, LabelId b)
    {
      projector.arguments[projector.arguments.size() - 2] = a;
      projector.arguments.back() = b;
    }

    const Momentum &momentum_of(const TensorFactor &factor, const TensorTerm &term)
    {
      return term.momenta[std::get<MomentumId>(factor.arguments[0]).value];
    }

    bool has_index(const TensorFactor &factor, LabelId index)
    {
      return std::ranges::find(factor.arguments, Argument(index)) != factor.arguments.end();
    }

    MomentumId add_momentum(TensorTerm &term, const Momentum &p)
    {
      const auto at = std::ranges::find(term.momenta, p) - term.momenta.begin();
      if (at == std::ssize(term.momenta)) term.momenta.push_back(p);
      return {static_cast<PosIdx>(at)};
    }

    // Replaces index `from` by `to` in a factor
    void rename(TensorFactor &factor, LabelId from, LabelId to)
    {
      std::ranges::replace(factor.arguments, Argument(from), Argument(to));
    }

    // Removes a dummy that no factor has any more
    void remove_dummy(TensorTerm &term, LabelId dummy, std::size_t free_count)
    {
      term.dummies.erase(term.dummies.begin() + static_cast<std::ptrdiff_t>(dummy - free_count));
      for (TensorFactor &factor : term.factors)
        for (Argument &argument : factor.arguments)
          if (auto *label = std::get_if<LabelId>(&argument); label && *label > dummy) --*label;
    }

    // Whether a tensor is linear in its momentum, its first argument
    bool is_linear(const TensorFactor &factor)
    {
      constexpr std::array<std::string_view, 4> linear{"vec", "vecs", "slash", "slashs"};
      return std::ranges::find(linear, factor.head->name) != linear.end();
    }

    // Momenta without a common factor: a projector does not depend on it, other tensors are linear in the momentum
    void normalise_momenta(TensorTerm &term, ScalarPool &pool)
    {
      const auto old = std::exchange(term.momenta, {});
      for (TensorFactor &factor : term.factors) {
        const auto kind = projector_kind(factor);
        const bool linear = is_linear(factor);
        for (Argument &argument : factor.arguments)
          if (auto *id = std::get_if<MomentumId>(&argument)) {
            const Momentum &p = old[id->value];
            if (!kind && !linear) {
              *id = add_momentum(term, p);
              continue;
            }
            auto [weight, direction] = normalise(p);
            *id = add_momentum(term, direction);
            if (linear) term.coefficient = pool.mul(pool.number(weight), term.coefficient);
          }
      }
    }

    // Merges the projectors and deltas a term has on a dummy index. Returns false if the term is 0.
    bool merge_projectors(TensorTerm &term, std::size_t free_count)
    {
      for (std::size_t f = 0; f < term.factors.size();) {
        const auto projector = as_projector(term.factors[f]);
        bool merged = false;
        for (std::size_t end = 0; projector && !merged && end < 2; ++end) {
          const LabelId index = projector->indices[end], outer = projector->indices[1 - end];
          if (index < free_count || index == outer) continue;
          const auto next = std::ranges::find_if(term.factors, [&](const TensorFactor &factor) {
            return &factor != &term.factors[f] && has_index(factor, index);
          });
          if (projector->kind != ProjectorKind::Identity) {
            const auto other = as_projector(*next);
            if (!other || (other->kind != ProjectorKind::Identity &&
                           momentum_of(*next, term) != momentum_of(term.factors[f], term)))
              continue;
            const auto kind = product(projector->kind, other->kind);
            if (!kind) return false;
            const LabelId far = other->other(index);
            if (*kind != other->kind) *next = term.factors[f];
            set_indices(*next, outer, far);
          } else
            rename(*next, index, outer);
          term.factors.erase(term.factors.begin() + static_cast<std::ptrdiff_t>(f));
          remove_dummy(term, index, free_count);
          merged = true;
        }
        f = merged ? 0 : f + 1;
      }
      return true;
    }

    bool is_zero(ScalarId scalar, ScalarPool &pool) { return scalar == pool.number(0); }

    // Adds term b to term a if they only differ in the momentum of one linear tensor and by a number, e.g.
    // vec[p, mu] - 2 vec[q, mu] = vec[p - 2 q, mu]. Returns whether it did.
    bool combine_vectors(TensorTerm &a, const TensorTerm &b, std::size_t free_count, ScalarPool &pool)
    {
      const auto [number_a, rest_a] = split_number(a.coefficient, pool);
      const auto [number_b, rest_b] = split_number(b.coefficient, pool);
      if (rest_a != rest_b || a.factors.size() != b.factors.size()) return false;
      for (TensorFactor &factor : a.factors) {
        if (!is_linear(factor)) continue;
        const std::string wanted = term_key(a, free_count, &factor);
        for (const TensorFactor &other : b.factors) {
          if (other.head != factor.head || term_key(b, free_count, &other) != wanted) continue;
          Momentum sum = momentum_of(factor, a);
          const Momentum &added = momentum_of(other, b);
          for (std::size_t i = 0; i < sum.coefficients.size(); ++i)
            sum.coefficients[i] = number_a * sum.coefficients[i] + number_b * added.coefficients[i];
          factor.arguments[0] = add_momentum(a, sum);
          a.coefficient = rest_a;
          normalise_momenta(a, pool);
          return true;
        }
      }
      return false;
    }

    // Shortens each term of a sum and adds up equal ones
    void simplify_sum(TensorSum &sum, ScalarPool &pool)
    {
      std::vector<TensorTerm> terms;
      std::vector<std::string> keys;
      for (TensorTerm &term : sum.terms) {
        normalise_momenta(term, pool);
        if (!merge_projectors(term, sum.free.size())) continue;
        normalise_momenta(term, pool); // without those of merged projectors
        std::string k = term_key(term, sum.free.size());
        const auto at = std::ranges::find(keys, k) - keys.begin();
        if (at == std::ssize(keys)) {
          keys.push_back(std::move(k));
          terms.push_back(std::move(term));
        } else
          terms[static_cast<std::size_t>(at)].coefficient =
              pool.add(terms[static_cast<std::size_t>(at)].coefficient, term.coefficient);
      }
      std::erase_if(terms, [&](const TensorTerm &term) { return is_zero(term.coefficient, pool); });
      for (std::size_t a = 0; a < terms.size(); ++a)
        for (std::size_t b = a + 1; b < terms.size();)
          if (combine_vectors(terms[a], terms[b], sum.free.size(), pool)) {
            terms.erase(terms.begin() + static_cast<std::ptrdiff_t>(b));
            b = a + 1; // the new term may fit another one
          } else
            ++b;
      std::erase_if(terms, [&](const TensorTerm &term) { return is_zero(term.coefficient, pool); });
      sum.terms = std::move(terms);
    }

    // Whether every term of a sum is a single projector between its two free indices
    bool is_projector_sum(const TensorSum &sum)
    {
      return sum.free.size() == 2 && std::ranges::all_of(sum.terms, [](const TensorTerm &term) {
               return term.factors.size() == 1 && as_projector(term.factors[0]);
             });
    }

    // The product of a sum of projectors and another sum, contracted in the index at positions `p_index` and `index` of
    // their free labels; none if a term of the sum would become several, or does not have a projector at the index
    std::optional<TensorSum> absorb(const TensorSum &projectors, LabelId p_index, const TensorSum &sum, LabelId index,
                                    ScalarPool &pool)
    {
      TensorSum result{sum.momenta, sum.free, {}};
      for (const TensorTerm &term : sum.terms) {
        const auto at = std::ranges::find_if(term.factors, [&](const TensorFactor &f) { return has_index(f, index); });
        const auto inner = as_projector(*at);
        bool found = false;
        for (const TensorTerm &p : projectors.terms) {
          const TensorFactor &outer = p.factors[0];
          const ProjectorKind kind = as_projector(outer)->kind;
          TensorTerm next = term;
          if (kind != ProjectorKind::Identity) {
            if (!inner) return std::nullopt;
            if (inner->kind != ProjectorKind::Identity && momentum_of(*at, term) != momentum_of(outer, p))
              return std::nullopt;
            const auto merged = product(kind, inner->kind);
            if (!merged) continue;
            if (*merged != inner->kind) {
              // The outer projector takes the place of the inner one, between the same indices
              TensorFactor &factor = next.factors[static_cast<std::size_t>(at - term.factors.begin())];
              factor = outer;
              factor.arguments[0] = add_momentum(next, momentum_of(outer, p));
              set_indices(factor, inner->indices[0], inner->indices[1]);
            }
          }
          if (found) return std::nullopt;
          found = true;
          next.coefficient = pool.mul(p.coefficient, next.coefficient);
          result.terms.push_back(std::move(next));
        }
      }

      // The projector's other index takes the place of the contracted one
      const Label &outer = projectors.free[1 - p_index];
      const auto twice = static_cast<LabelId>(std::ranges::find(result.free, outer) - result.free.begin());
      if (twice == result.free.size()) {
        result.free[index] = outer;
        return result;
      }
      // The sum has that one too: it becomes a dummy
      const LabelId low = std::min(index, twice), high = std::max(index, twice);
      const auto free_count = static_cast<LabelId>(result.free.size());
      for (TensorTerm &term : result.terms) {
        const auto dummy = static_cast<LabelId>(free_count + term.dummies.size());
        term.dummies.push_back(outer);
        for (TensorFactor &factor : term.factors)
          for (Argument &argument : factor.arguments)
            if (auto *label = std::get_if<LabelId>(&argument)) {
              if (*label == low || *label == high) *label = dummy;
              *label -= (*label > high ? 1U : 0U) + (*label > low ? 1U : 0U);
            }
      }
      result.free.erase(result.free.begin() + high);
      result.free.erase(result.free.begin() + low);
      return result;
    }

    // Joins one sum of projectors with a neighbour, if there is one that allows it
    bool join_projectors(std::vector<TensorSum> &sums, ScalarPool &pool)
    {
      for (std::size_t p = 0; p < sums.size(); ++p) {
        if (!is_projector_sum(sums[p])) continue;
        for (std::size_t s = 0; s < sums.size(); ++s)
          for (LabelId end = 0; s != p && end < 2; ++end) {
            const auto at = std::ranges::find(sums[s].free, sums[p].free[end]);
            if (at == sums[s].free.end()) continue;
            auto joined = absorb(sums[p], end, sums[s], static_cast<LabelId>(at - sums[s].free.begin()), pool);
            if (!joined) continue;
            simplify_sum(*joined, pool);
            sums[s] = std::move(*joined);
            sums.erase(sums.begin() + static_cast<std::ptrdiff_t>(p));
            return true;
          }
      }
      return false;
    }

    // The factors of a scalar that are not numbers, as bases with exponents
    std::vector<std::pair<ScalarId, Rational>> scalar_factors(ScalarId scalar, const ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Number) return {};
      if (node.kind != ScalarKind::Mul) return {{scalar, Rational(1)}};
      std::vector<std::pair<ScalarId, Rational>> factors;
      for (std::size_t i = 0; i < node.args.size(); ++i)
        factors.emplace_back(node.args[i], node.weights[i]);
      return factors;
    }

    // Takes out of a sum the scalar factors all its terms have, and of a single term the whole coefficient
    ScalarId take_common_factor(TensorSum &sum, ScalarPool &pool)
    {
      if (sum.terms.size() == 1) return std::exchange(sum.terms[0].coefficient, pool.number(1));
      auto common = scalar_factors(sum.terms.front().coefficient, pool);
      for (const TensorTerm &term : sum.terms) {
        const auto factors = scalar_factors(term.coefficient, pool);
        std::erase_if(common, [&](const auto &factor) { return std::ranges::find(factors, factor) == factors.end(); });
      }
      ScalarId result = pool.number(1);
      for (const auto &[base, exponent] : common)
        result = pool.mul(result, pool.pow(base, exponent));
      const ScalarId inverse = pool.pow(result, Rational(-1));
      for (TensorTerm &term : sum.terms)
        term.coefficient = pool.mul(term.coefficient, inverse);
      return result;
    }

    // A sum unit 1 + slash slash[momentum] between two Dirac indices, read from the index `from` to the other one
    struct SpinorLine {
      LabelId from;
      ScalarId unit, slash;             // the coefficients, 0 if there is no such term
      const TensorFactor *slash_factor; // null if there is no such term
      Momentum momentum;                // of slash
      bool transposed;                  // whether slash has `from` as its second index
    };

    std::optional<SpinorLine> as_spinor_line(const TensorSum &sum, LabelId from, ScalarPool &pool)
    {
      if (sum.free.size() != 2 || sum.free[from].type.space != IndexSpace::Dirac) return std::nullopt;
      const ScalarId zero = pool.number(0);
      SpinorLine line{from, zero, zero, nullptr, {}, false};
      for (const TensorTerm &term : sum.terms) {
        if (term.factors.size() != 1) return std::nullopt;
        const TensorFactor &factor = term.factors[0];
        if (factor.head->name == "delta")
          line.unit = term.coefficient;
        else if (factor.head->name == "slash" && !line.slash_factor) {
          line.slash = term.coefficient;
          line.slash_factor = &factor;
          line.momentum = momentum_of(factor, term);
          line.transposed = factor.arguments[2] == Argument(from);
        } else
          return std::nullopt;
      }
      return line;
    }

    // The matrix product of two such sums that meet in a Dirac index, if they have the same momentum:
    // (a + b slash) (c + d slash) = (a c + b d p^2) + (a d + b c) slash
    std::optional<TensorSum> multiply_lines(const TensorSum &left, const TensorSum &right, const Theory &theory,
                                            ScalarPool &pool)
    {
      if (left.free.size() != 2 || right.free.size() != 2) return std::nullopt;
      const auto from = static_cast<LabelId>(left.free[0] == right.free[0] || left.free[0] == right.free[1]);
      const auto meet = std::ranges::find(right.free, left.free[1 - from]);
      if (meet == right.free.end() || std::ranges::find(right.free, left.free[from]) != right.free.end())
        return std::nullopt;
      const auto a = as_spinor_line(left, from, pool);
      const auto b = as_spinor_line(right, static_cast<LabelId>(meet - right.free.begin()), pool);
      if (!a || !b) return std::nullopt;
      if (a->slash_factor && b->slash_factor && (a->momentum != b->momentum || a->transposed != b->transposed))
        return std::nullopt;

      const SpinorLine &with_slash = a->slash_factor ? *a : *b;
      ScalarId unit = pool.mul(a->unit, b->unit);
      if (a->slash_factor && b->slash_factor)
        unit = pool.add(
            unit, pool.mul({a->slash, b->slash, scalar_product(pool, "sp", a->momentum, a->momentum, left.momenta)}));
      const ScalarId slash = pool.add(pool.mul(a->unit, b->slash), pool.mul(a->slash, b->unit));

      TensorSum result{left.momenta, {left.free[from], right.free[1 - b->from]}, {}};
      if (!is_zero(unit, pool)) {
        const Head *delta = theory.symbols.find_head("delta");
        const auto form = std::ranges::find_if(
            delta->forms, [](const HeadForm &f) { return f.slots[0].index.space == IndexSpace::Dirac; });
        const TensorFactor identity{delta, static_cast<PosIdx>(form - delta->forms.begin()), {LabelId(0), LabelId(1)}};
        result.terms.push_back({unit, {identity}, {}, {}});
      }
      if (!is_zero(slash, pool)) {
        TensorFactor factor = *with_slash.slash_factor;
        factor.arguments[0] = MomentumId{0};
        factor.arguments[1] = LabelId(with_slash.transposed ? 1 : 0);
        factor.arguments[2] = LabelId(with_slash.transposed ? 0 : 1);
        result.terms.push_back({slash, {factor}, {}, {with_slash.momentum}});
      }
      return result;
    }

    // Joins two neighbouring factors of a spinor line with the same momentum, if there are any
    bool join_spinor_lines(std::vector<TensorSum> &sums, const Theory &theory, ScalarPool &pool)
    {
      for (std::size_t a = 0; a < sums.size(); ++a)
        for (std::size_t b = a + 1; b < sums.size(); ++b)
          if (auto joined = multiply_lines(sums[a], sums[b], theory, pool)) {
            sums[a] = std::move(*joined);
            sums.erase(sums.begin() + static_cast<std::ptrdiff_t>(b));
            return true;
          }
      return false;
    }

    // Removes projectors P[index, x] of a term, x a dummy, that change nothing since a neighbour has the projectors
    // `others` with momentum k at the index: P Q = Q for each of them. Returns whether it did.
    bool drop_projector(TensorTerm &term, LabelId index, const std::vector<ProjectorKind> &others, const Momentum &k,
                        std::size_t free_count)
    {
      for (std::size_t f = 0; f < term.factors.size(); ++f) {
        const auto projector = as_projector(term.factors[f]);
        if (!projector || !projector->has(index) || projector->kind == ProjectorKind::Identity) continue;
        const LabelId inner = projector->other(index);
        if (inner < free_count || momentum_of(term.factors[f], term) != k ||
            !std::ranges::all_of(others, [&](ProjectorKind other) { return product(projector->kind, other) == other; }))
          return false;
        term.factors.erase(term.factors.begin() + static_cast<std::ptrdiff_t>(f));
        for (TensorFactor &factor : term.factors)
          rename(factor, inner, index);
        remove_dummy(term, inner, free_count);
        return true;
      }
      return false;
    }

    // Drops the projectors of a sum that are spare because a neighbouring sum has one at the same index in all its
    // terms. Returns whether there was one.
    bool drop_projectors(std::vector<TensorSum> &sums, ScalarPool &pool)
    {
      for (TensorSum &sum : sums)
        for (LabelId index = 0; index < sum.free.size(); ++index)
          for (const TensorSum &other : sums) {
            const auto at = std::ranges::find(other.free, sum.free[index]);
            if (&other == &sum || at == other.free.end()) continue;
            const auto other_index = static_cast<LabelId>(at - other.free.begin());
            std::vector<ProjectorKind> kinds;
            std::optional<Momentum> k;
            const bool projected = std::ranges::all_of(other.terms, [&](const TensorTerm &term) {
              for (const TensorFactor &factor : term.factors) {
                const auto projector = as_projector(factor);
                if (!projector || !projector->has(other_index) || projector->kind == ProjectorKind::Identity) continue;
                kinds.push_back(projector->kind);
                if (!k) k = momentum_of(factor, term);
                return *k == momentum_of(factor, term);
              }
              return false;
            });
            if (!projected || !k) continue;
            bool changed = false;
            for (TensorTerm &term : sum.terms)
              changed |= drop_projector(term, index, kinds, *k, sum.free.size());
            if (!changed) continue;
            simplify_sum(sum, pool);
            return true;
          }
      return false;
    }

    // The projector at an index, if it is orthogonal to its momentum
    const TensorFactor *orthogonal_projector(const TensorTerm &term, LabelId index)
    {
      const auto at = std::ranges::find_if(term.factors, [&](const TensorFactor &f) {
        const auto projector = as_projector(f);
        return projector && projector->has(index) && projector->kind != ProjectorKind::Identity &&
               projector->kind != ProjectorKind::Longitudinal;
      });
      return at == term.factors.end() ? nullptr : &*at;
    }

    // p plus the multiple of k that leaves the fewest components, the same for all p that differ by a multiple of k
    Momentum modulo(const Momentum &p, const Momentum &k)
    {
      std::optional<Momentum> best;
      std::ptrdiff_t best_zeros = 0;
      for (std::size_t i = 0; i < k.coefficients.size(); ++i) {
        if (k.coefficients[i].is_zero()) continue;
        const Rational multiple = p.coefficients[i] / k.coefficients[i];
        Momentum candidate = p;
        for (std::size_t j = 0; j < k.coefficients.size(); ++j)
          candidate.coefficients[j] -= multiple * k.coefficients[j];
        const auto zeros = std::ranges::count_if(candidate.coefficients, &Rational::is_zero);
        if (best && zeros <= best_zeros) continue;
        best = std::move(candidate);
        best_zeros = zeros;
      }
      return best.value_or(p);
    }

    // Shortens the vector at an index that is contracted with a projector orthogonal to k. Returns whether it changed.
    // The spatial vector vecs[k, mu] only vanishes on the magnetic projector.
    bool shorten_vector(TensorTerm &term, LabelId index, const Momentum &k, bool magnetic)
    {
      for (TensorFactor &factor : term.factors) {
        if (!has_index(factor, index) || !(factor.head->name == "vec" || (magnetic && factor.head->name == "vecs")))
          continue;
        const Momentum p = momentum_of(factor, term);
        const Momentum shorter = modulo(p, k);
        if (shorter == p) return false;
        factor.arguments[0] = add_momentum(term, shorter);
        return true;
      }
      return false;
    }

    bool is_magnetic(const TensorFactor &factor) { return projector_kind(factor) == ProjectorKind::Magnetic; }

    // Uses P(k) k = 0 to shorten the vectors contracted with a projector, in the same term or, if all terms of the
    // neighbouring sum have one with the same k, in another sum. Returns whether anything changed.
    bool shorten_vectors(std::vector<TensorSum> &sums, ScalarPool &pool)
    {
      bool changed = false;
      for (TensorSum &sum : sums) {
        bool sum_changed = false;
        const auto free_count = static_cast<LabelId>(sum.free.size());
        for (TensorTerm &term : sum.terms)
          for (LabelId d = free_count; d < free_count + term.dummies.size(); ++d)
            if (const TensorFactor *projector = orthogonal_projector(term, d))
              sum_changed |= shorten_vector(term, d, Momentum(momentum_of(*projector, term)), is_magnetic(*projector));

        for (LabelId index = 0; index < free_count; ++index)
          for (const TensorSum &other : sums) {
            const auto at = std::ranges::find(other.free, sum.free[index]);
            if (&other == &sum || at == other.free.end()) continue;
            const auto other_index = static_cast<LabelId>(at - other.free.begin());
            std::optional<Momentum> k;
            bool magnetic = true;
            const bool orthogonal = std::ranges::all_of(other.terms, [&](const TensorTerm &term) {
              const TensorFactor *projector = orthogonal_projector(term, other_index);
              if (!projector) return false;
              magnetic = magnetic && is_magnetic(*projector);
              if (!k) k = momentum_of(*projector, term);
              return *k == momentum_of(*projector, term);
            });
            if (!orthogonal || !k) continue;
            for (TensorTerm &term : sum.terms)
              sum_changed |= shorten_vector(term, index, *k, magnetic);
          }
        if (sum_changed) simplify_sum(sum, pool);
        changed |= sum_changed;
      }
      return changed;
    }

    // Returns false if the term is 0
    bool simplify_term(ClosedTerm &term, const Theory &theory, ScalarPool &pool)
    {
      std::vector<TensorSum> &sums = term.lorentz_dirac;
      const auto is_empty = [](const TensorSum &sum) { return sum.terms.empty(); };
      // Common factors also come out first, so that joined sums do not have them inside
      const auto take_common_factors = [&] {
        for (TensorSum &sum : sums)
          term.coefficient = pool.mul(term.coefficient, take_common_factor(sum, pool));
      };
      for (TensorSum &sum : sums)
        simplify_sum(sum, pool);
      if (std::ranges::any_of(sums, is_empty)) return false;
      take_common_factors();
      while (join_projectors(sums, pool) || join_spinor_lines(sums, theory, pool) || drop_projectors(sums, pool) ||
             shorten_vectors(sums, pool))
        if (std::ranges::any_of(sums, is_empty)) return false;
      take_common_factors();
      return true;
    }
  } // namespace

  void simplify(std::vector<ClosedTerm> &terms, const Theory &theory, ScalarPool &pool)
  {
    std::erase_if(terms, [&](ClosedTerm &term) { return !simplify_term(term, theory, pool); });
  }
} // namespace FunKit
