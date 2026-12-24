#include "trace/trace_table.hpp"

#include <algorithm>
#include <numeric>
#include <optional>
#include <utility>

#include "exceptions.hpp"
#include "term_key.hpp"
#include "trace/spinor_loops.hpp"

namespace FunKit
{
  namespace
  {
    // What a sum has apart from its indices: the same for sums that are equal up to their names
    std::string shape(const TensorSum &sum)
    {
      std::vector<std::string> terms;
      for (const TensorTerm &term : sum.terms) {
        std::vector<std::string> tensors;
        for (const TensorFactor &factor : term.factors) {
          std::string text = factor.head->name;
          for (const Argument &argument : factor.arguments)
            if (const auto *id = std::get_if<MomentumId>(&argument))
              for (const Rational &c : term.momenta[id->value].coefficients)
                text += "," + c.to_string();
          tensors.push_back(std::move(text));
        }
        std::ranges::sort(tensors);
        terms.push_back(std::accumulate(tensors.begin(), tensors.end(), std::string(),
                                        [](const std::string &a, const std::string &b) { return a + b + " "; }));
      }
      std::ranges::sort(terms);
      std::string text = std::to_string(sum.free.size());
      for (const std::string &term : terms)
        text += "+" + term;
      return text;
    }

    // The positions and names of the momenta that the tensors depend on
    std::string used_momenta(const std::vector<TensorSum> &sums)
    {
      std::map<std::size_t, std::string> used;
      for (const TensorSum &sum : sums)
        for (const TensorTerm &term : sum.terms)
          for (const Momentum &p : term.momenta)
            for (std::size_t m = 0; m < p.coefficients.size(); ++m)
              if (!p.coefficients[m].is_zero()) used.emplace(m, sum.momenta[m]);
      std::string text;
      for (const auto &[position, name] : used)
        text += std::to_string(position) + ":" + name + " ";
      return text;
    }

    // Also has the names of the momenta, as the rest only compares their coefficients
    std::string shape(const std::vector<TensorSum> &sums)
    {
      std::vector<std::string> shapes;
      for (const TensorSum &sum : sums)
        shapes.push_back(shape(sum));
      std::ranges::sort(shapes);
      std::string text = used_momenta(sums);
      for (const std::string &s : shapes)
        text += "(" + s + ")";
      return text;
    }

    // The number b/a if it is one, for sums b whose free label `positions`[i] stands for the free label i of a
    std::optional<Rational> ratio(const TensorSum &a, const TensorSum &b, const std::vector<LabelId> &positions,
                                  ScalarPool &pool)
    {
      if (a.terms.size() != b.terms.size()) return std::nullopt;
      std::map<std::pair<std::string, ScalarId>, Rational> numbers;
      for (const TensorTerm &term : a.terms) {
        const auto [number, rest] = split_number(term.coefficient, pool);
        if (!numbers.emplace(std::pair{term_key(term, a.free.size()), rest}, number).second) return std::nullopt;
      }
      std::vector<LabelId> renamed(positions.size());
      for (LabelId i = 0; i < positions.size(); ++i)
        renamed[positions[i]] = i;
      std::optional<Rational> result;
      for (TensorTerm term : b.terms) {
        for (TensorFactor &factor : term.factors)
          for (Argument &argument : factor.arguments)
            if (auto *label = std::get_if<LabelId>(&argument); label && *label < renamed.size())
              *label = renamed[*label];
        const auto [number, rest] = split_number(term.coefficient, pool);
        const auto it = numbers.find({term_key(term, b.free.size()), rest});
        if (it == numbers.end()) return std::nullopt;
        const Rational here = number / it->second;
        if (result && *result != here) return std::nullopt;
        result = here;
        numbers.erase(it);
      }
      return result;
    }

    // Finds which factor of b is which factor of a, one factor of a after the other
    class Matcher
    {
    public:
      Matcher(const std::vector<TensorSum> &a, const std::vector<TensorSum> &b, ScalarPool &pool)
          : a_(a), b_(b), pool_(pool), used_(b.size(), false)
      {
      }

      // The number b/a if the products are the same trace
      std::optional<Rational> match(std::size_t i = 0)
      {
        if (a_.size() != b_.size()) return std::nullopt;
        if (i == a_.size()) return Rational(1);
        for (std::size_t j = 0; j < b_.size(); ++j) {
          if (used_[j] || a_[i].free.size() != b_[j].free.size() || a_[i].terms.size() != b_[j].terms.size()) continue;
          std::vector<LabelId> positions(b_[j].free.size());
          std::iota(positions.begin(), positions.end(), 0);
          do {
            const std::size_t known = names_.size();
            if (rename(a_[i], b_[j], positions))
              if (const auto here = ratio(a_[i], b_[j], positions, pool_)) {
                used_[j] = true;
                if (const auto rest = match(i + 1)) return *here * *rest;
                used_[j] = false;
              }
            names_.resize(known);
          } while (std::ranges::next_permutation(positions).found);
        }
        return std::nullopt;
      }

    private:
      const std::vector<TensorSum> &a_, &b_;
      ScalarPool &pool_;
      std::vector<bool> used_;                     // per factor of b
      std::vector<std::pair<Label, Label>> names_; // labels of a and what they are in b

      // Notes that the labels of the factor b, in this order, are those of the factor a, if that fits the others
      bool rename(const TensorSum &a, const TensorSum &b, const std::vector<LabelId> &positions)
      {
        for (std::size_t i = 0; i < positions.size(); ++i) {
          const Label &from = a.free[i], &to = b.free[positions[i]];
          if (from.type != to.type) return false;
          bool known = false;
          for (const auto &[x, y] : names_) {
            if ((x == from) != (y == to)) return false;
            known = known || x == from;
          }
          if (!known) names_.emplace_back(from, to);
        }
        return true;
      }
    };

    // Runs through a spinor loop the other way: M becomes C M^T C^-1 with its two indices exchanged. Returns false if
    // that is not possible.
    bool turn_around(std::vector<TensorSum> &sums, const SpinorLoop &loop, ScalarPool &pool)
    {
      for (const SpinorSlot &slot : loop)
        for (TensorTerm &term : sums[slot.sum].terms)
          for (const SpinorMatrix &matrix : spinor_chain(sums[slot.sum], term, slot.in).matrices) {
            TensorFactor &factor = term.factors[matrix.factor];
            const std::string &name = factor.head->name;
            if (name == "gamma" || name == "slash" || name == "slashs")
              term.coefficient = pool.mul(pool.number(-1), term.coefficient);
            else if (name != "gamma5")
              return false;
            const std::size_t last = factor.arguments.size() - 1;
            std::swap(factor.arguments[last - 1], factor.arguments[last]);
          }
      return true;
    }

    // The product with each choice of directions of its spinor loops, the given one first
    std::vector<std::vector<TensorSum>> with_directions(const ClosedTerm &term, ScalarPool &pool)
    {
      std::vector<std::vector<TensorSum>> result{term.lorentz_dirac};
      for (const SpinorLoop &loop : spinor_loops(term))
        for (std::size_t n = 0, count = result.size(); n < count; ++n)
          if (auto turned = result[n]; turn_around(turned, loop, pool)) result.push_back(std::move(turned));
      return result;
    }
  } // namespace

  std::vector<KernelOutput::Term> TraceTable::add(std::span<const ClosedTerm> terms, ScalarPool &pool)
  {
    // The traces of this sum, by the position they have or would get; those that cancel are not added
    struct Used {
      std::map<ScalarId, Rational>
          coefficient;                   // numbers of scalars, so that terms cancel also as a (b - c) + a (c - b)
      const ClosedTerm *added = nullptr; // null if the trace was there before
      std::string shape;
    };
    std::map<PosIdx, Used> used;
    auto next = static_cast<PosIdx>(traces_.size());
    for (const ClosedTerm &term : terms) {
      for (const TensorTerm &group : term.groups)
        if (!group.factors.empty()) loud_throw("A term still has group tensors.");
      std::string term_shape = shape(term.lorentz_dirac);
      std::optional<PosIdx> position;
      Rational factor = 1;
      const auto same = [&](PosIdx candidate, const ClosedTerm &trace, const std::vector<TensorSum> &product) {
        const auto number = Matcher(trace.lorentz_dirac, product, pool).match();
        if (!number) return false;
        position = candidate;
        factor = *number;
        return true;
      };
      const auto known = by_shape_.find(term_shape);
      for (const std::vector<TensorSum> &product : with_directions(term, pool)) {
        if (known != by_shape_.end() &&
            std::ranges::any_of(known->second, [&](PosIdx p) { return same(p, traces_[p], product); }))
          break;
        if (std::ranges::any_of(used, [&](const auto &entry) {
              const auto &[p, trace] = entry;
              return trace.added && trace.shape == term_shape && same(p, *trace.added, product);
            }))
          break;
      }
      if (!position) {
        position = next++;
        used[*position] = {{}, &term, std::move(term_shape)};
      }
      const auto [number, rest] = split_number(term.coefficient, pool);
      used[*position].coefficient[rest] += number * factor;
    }

    std::vector<KernelOutput::Term> result;
    for (auto &[position, trace] : used) {
      std::vector<ScalarId> parts;
      for (const auto &[rest, number] : trace.coefficient)
        parts.push_back(pool.mul(pool.number(number), rest));
      const ScalarId coefficient = pool.add(parts);
      if (coefficient == pool.number(0)) continue;
      PosIdx final_position = position;
      if (trace.added) {
        final_position = static_cast<PosIdx>(traces_.size());
        traces_.push_back(*trace.added);
        traces_.back().coefficient = pool.number(1);
        by_shape_[trace.shape].push_back(final_position);
      }
      result.push_back({coefficient, final_position});
    }
    return result;
  }
} // namespace FunKit
