#pragma once

#include <vector>

#include "tensor/tensor_sum.hpp"
#include "trace/closed_term.hpp"

namespace FunKit
{
  /// @brief A matrix in a chain of Dirac matrices, e.g. gamma[mu, i, j] or C[i, j].
  struct SpinorMatrix {
    PosIdx factor;   ///< the position of the tensor in TensorTerm::factors
    bool transposed; ///< whether the chain runs through it from its second Dirac index to its first

    /// @brief Equal if both members are.
    friend bool operator==(const SpinorMatrix &, const SpinorMatrix &) = default;
  };

  /// @brief A product of Dirac matrices with one free index at each end, see spinor_chain().
  struct SpinorChain {
    std::vector<SpinorMatrix> matrices; ///< in the order of the product; none for the identity
    LabelId out;                        ///< the free index at the end
  };

  /**
   * @brief Sorts the Dirac tensors of one term of a factor into a matrix product, starting at a given free index.
   *
   * The factors of a closed product are not multiplied out, so each has free indices, which connect it to the other
   * factors. E.g. the term gamma5[y, d2] gamma[mu, d1, x] C[x, y] of a factor with the free indices d1 and d2:
   * starting at d1, the tensor with d1 is gamma, which leads to x, then C, which leads to y, then gamma5, which leads
   * to d2. That index is free, so the chain ends: the term is the matrix product (gamma C gamma5)_{d1 d2}.
   * Identities, delta[i, j] with Dirac indices, are followed but left out of the result.
   * @param sum the factor; its free labels tell where a chain ends
   * @param term a term of it
   * @param in the free index to start at
   */
  SpinorChain spinor_chain(const TensorSum &sum, const TensorTerm &term, LabelId in);

  /**
   * @brief Which free Dirac indices of a factor a term connects: per free label of the sum, the one its chain leads to;
   * 0 for labels that are not Dirac.
   * @throws InputError if the term has a trace of its own, e.g. gamma[mu, i, j] gamma[nu, j, i]
   */
  std::vector<LabelId> spinor_connections(const TensorSum &sum, const TensorTerm &term);

  /// @brief One position in a spinor loop: the matrix that a sum is between two of its free Dirac indices.
  /// Each term of the sum gives a chain for it, see spinor_chain().
  struct SpinorSlot {
    PosIdx sum;  ///< the position of the sum in ClosedTerm::lorentz_dirac
    LabelId in;  ///< the free label of the sum at which the loop enters
    LabelId out; ///< the free label of the sum at which the loop leaves

    /// @brief Equal if all members are.
    friend bool operator==(const SpinorSlot &, const SpinorSlot &) = default;
  };

  /// @brief The slots of a trace over Dirac matrices, in the order of the matrix product: tr(slot_1 slot_2 ...).
  using SpinorLoop = std::vector<SpinorSlot>;

  /**
   * @brief Orders the Dirac tensors of a closed term into traces.
   *
   * Every sum with Dirac indices is a slot of a loop for each pair of its free Dirac indices, so a quark propagator
   * stays one matrix, whatever the number of its terms, and a four-quark vertex is two slots, of one loop or of two.
   * Of the two directions a loop can be run through, tr(M) = tr(M^T), the one with fewer transposed matrices is taken,
   * so that a transpose only remains where the term has one, as with a charge conjugation.
   * @throws std::runtime_error if the terms of a sum connect its Dirac indices in different ways, which close() rules
   * out
   */
  std::vector<SpinorLoop> spinor_loops(const ClosedTerm &term);

  /// @brief Whether a tensor has Dirac indices, such as gamma or the identity delta[d1, d2].
  bool is_dirac_matrix(const TensorFactor &factor);

  /// @brief A product of Dirac matrices without transposed matrices and charge conjugations, see matrix_products().
  struct MatrixProduct {
    std::vector<PosIdx> factors; ///< the positions of the matrices in TensorTerm::factors, in the order of the product
    bool negative;               ///< whether there is a minus sign in front

    /// @brief Equal if both members are.
    friend bool operator==(const MatrixProduct &, const MatrixProduct &) = default;
  };

  /**
   * @brief The matrices that the terms of the sums put into a loop, per slot and per term of the slot's sum.
   *
   * The charge conjugation C fulfils C^T = C^-1 = -C, C gamma[mu]^T C^-1 = -gamma[mu] and C gamma5^T C^-1 = gamma5.
   * Between two C the matrices are transposed, and the two C turn them back: gamma, slash and sigma get a minus sign,
   * gamma5 does not. So a trace has neither.
   * @throws InputError if only some terms of a sum have a C, or the loop has an odd number of them, or a transposed
   * matrix that is not between two
   */
  std::vector<std::vector<MatrixProduct>> matrix_products(const ClosedTerm &term, const SpinorLoop &loop);
} // namespace FunKit
