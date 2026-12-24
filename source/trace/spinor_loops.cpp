#include "trace/spinor_loops.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>

#include "exceptions.hpp"
#include "theory/symbols.hpp"

namespace FunKit
{
  namespace
  {
    bool is_dirac(const Label &label) { return label.type.space == IndexSpace::Dirac; }

    // The two Dirac indices of a tensor, in the order of its slots; none if it has no Dirac slots
    std::optional<std::array<LabelId, 2>> dirac_indices(const TensorFactor &factor)
    {
      const std::vector<Slot> &slots = factor.head->forms[factor.form].slots;
      std::array<LabelId, 2> indices{};
      std::size_t count = 0;
      for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].kind != SlotKind::Index || slots[i].index.space != IndexSpace::Dirac) continue;
        const auto *label = std::get_if<LabelId>(&factor.arguments[i]);
        if (count == 2 || !label)
          loud_throw("Tensor '" + factor.head->name + "' is not a matrix in its Dirac indices.");
        indices[count++] = *label;
      }
      if (count == 0) return std::nullopt;
      if (count == 1) loud_throw("Tensor '" + factor.head->name + "' is not a matrix in its Dirac indices.");
      return indices;
    }

    // The chain of a term from a free Dirac label, and the number of tensors it passes, identities included
    std::pair<SpinorChain, std::size_t> walk(const TensorSum &sum, const TensorTerm &term, LabelId in)
    {
      SpinorChain chain{{}, in};
      std::vector<bool> passed(term.factors.size(), false);
      std::size_t count = 0;
      do {
        bool found = false;
        for (PosIdx f = 0; f < term.factors.size() && !found; ++f) {
          const auto indices = passed[f] ? std::nullopt : dirac_indices(term.factors[f]);
          if (!indices || ((*indices)[0] != chain.out && (*indices)[1] != chain.out)) continue;
          const bool transposed = (*indices)[0] != chain.out;
          if (term.factors[f].head->name != "delta") chain.matrices.push_back({f, transposed});
          chain.out = (*indices)[transposed ? 0 : 1];
          passed[f] = found = true;
          ++count;
        }
        if (!found) loud_throw("The Dirac index '" + sum.free[in].name + "' is not connected to another one.");
      } while (chain.out >= sum.free.size());
      return {std::move(chain), count};
    }

    // The loop run through the other way, from the same slot
    SpinorLoop reversed(const SpinorLoop &loop)
    {
      SpinorLoop result;
      for (std::size_t i = 0; i < loop.size(); ++i) {
        const SpinorSlot &slot = loop[(loop.size() - i) % loop.size()];
        result.push_back({slot.sum, slot.out, slot.in});
      }
      return result;
    }

    // The number of transposed matrices, over all terms of all slots
    std::size_t transposes(const SpinorLoop &loop, const std::vector<TensorSum> &sums)
    {
      std::size_t count = 0;
      for (const SpinorSlot &slot : loop)
        for (const TensorTerm &term : sums[slot.sum].terms)
          count += static_cast<std::size_t>(
              std::ranges::count_if(spinor_chain(sums[slot.sum], term, slot.in).matrices, &SpinorMatrix::transposed));
      return count;
    }

    // Whether a loop starts between two C, from the first term of each sum
    bool starts_transposed(const ClosedTerm &closed, const SpinorLoop &loop)
    {
      bool passed = false; // an odd number of C
      for (const SpinorSlot &slot : loop) {
        const TensorSum &sum = closed.lorentz_dirac[slot.sum];
        const TensorTerm &term = sum.terms.front();
        for (const SpinorMatrix &matrix : spinor_chain(sum, term, slot.in).matrices) {
          if (term.factors[matrix.factor].head->name != "C") return matrix.transposed != passed;
          passed = !passed;
        }
      }
      return false;
    }

    // The matrices of a chain without C and transposes. `transposed` says whether the chain starts between two C, and
    // is changed to whether it ends there.
    MatrixProduct without_transposes(const TensorTerm &term, const SpinorChain &chain, bool &transposed)
    {
      MatrixProduct product{{}, false};
      for (const SpinorMatrix &matrix : chain.matrices) {
        const std::string &name = term.factors[matrix.factor].head->name;
        if (name == "C") {
          // C = -C^-1 where the transposed part ends, C^T = -C
          product.negative ^= transposed != matrix.transposed;
          transposed = !transposed;
          continue;
        }
        if (matrix.transposed != transposed)
          throw InputError("A Dirac trace has a transposed matrix that is not between two charge conjugations C.");
        product.negative ^= transposed && name != "gamma5";
        product.factors.push_back(matrix.factor);
      }
      return product;
    }
  } // namespace

  SpinorChain spinor_chain(const TensorSum &sum, const TensorTerm &term, LabelId in)
  {
    return walk(sum, term, in).first;
  }

  std::vector<LabelId> spinor_connections(const TensorSum &sum, const TensorTerm &term)
  {
    std::vector<LabelId> connections(sum.free.size(), 0);
    std::size_t passed = 0; // each chain is walked from both ends
    for (LabelId label = 0; label < sum.free.size(); ++label)
      if (is_dirac(sum.free[label])) {
        const auto [chain, count] = walk(sum, term, label);
        connections[label] = chain.out;
        passed += count;
      }
    const auto tensors = std::ranges::count_if(term.factors, is_dirac_matrix);
    if (passed != 2 * static_cast<std::size_t>(tensors))
      throw InputError("A trace over Dirac matrices inside one expression, e.g. gamma[mu, i, j] gamma[nu, j, i], is "
                       "not supported.");
    return connections;
  }

  std::vector<SpinorLoop> spinor_loops(const ClosedTerm &term)
  {
    const std::vector<TensorSum> &sums = term.lorentz_dirac;
    std::vector<std::vector<LabelId>> connections; // per sum, the same in all its terms
    std::vector<std::vector<bool>> passed;         // per sum, per free label
    for (const TensorSum &sum : sums) {
      connections.push_back(spinor_connections(sum, sum.terms.front()));
      for (const TensorTerm &other : sum.terms)
        if (spinor_connections(sum, other) != connections.back())
          loud_throw("The terms of a sum connect the Dirac indices in different ways.");
      passed.emplace_back(sum.free.size(), false);
    }

    std::vector<SpinorLoop> loops;
    for (PosIdx first = 0; first < sums.size(); ++first)
      for (LabelId start = 0; start < sums[first].free.size(); ++start) {
        if (!is_dirac(sums[first].free[start]) || passed[first][start]) continue;
        SpinorLoop loop;
        PosIdx s = first;
        LabelId in = start;
        do {
          const LabelId out = connections[s][in];
          loop.push_back({s, in, out});
          passed[s][in] = passed[s][out] = true;
          // On to the other sum with this label
          const Label &label = sums[s].free[out];
          PosIdx next = 0;
          while (next == s || std::ranges::find(sums[next].free, label) == sums[next].free.end())
            if (++next == sums.size()) loud_throw("The Dirac index '" + label.name + "' is open.");
          in = static_cast<LabelId>(std::ranges::find(sums[next].free, label) - sums[next].free.begin());
          s = next;
        } while (s != first || in != start);

        SpinorLoop other = reversed(loop);
        loops.push_back(transposes(other, sums) < transposes(loop, sums) ? std::move(other) : std::move(loop));
      }
    return loops;
  }

  bool is_dirac_matrix(const TensorFactor &factor) { return dirac_indices(factor).has_value(); }

  std::vector<std::vector<MatrixProduct>> matrix_products(const ClosedTerm &term, const SpinorLoop &loop)
  {
    std::vector<std::vector<MatrixProduct>> slots;
    const bool start = starts_transposed(term, loop);
    bool transposed = start;
    for (const SpinorSlot &slot : loop) {
      const TensorSum &sum = term.lorentz_dirac[slot.sum];
      std::vector<MatrixProduct> &products = slots.emplace_back();
      std::optional<bool> end;
      for (const TensorTerm &summand : sum.terms) {
        bool state = transposed;
        products.push_back(without_transposes(summand, spinor_chain(sum, summand, slot.in), state));
        if (end && *end != state)
          throw InputError("Only some terms of a sum in a Dirac trace have a charge conjugation C.");
        end = state;
      }
      transposed = end.value_or(transposed);
    }
    if (transposed != start) throw InputError("A Dirac trace has an odd number of charge conjugations C.");
    return slots;
  }
} // namespace FunKit
