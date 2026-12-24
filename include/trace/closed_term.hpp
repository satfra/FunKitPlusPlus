#pragma once

#include <span>
#include <string>
#include <vector>

#include "expr/scalar.hpp"
#include "tensor/tensor_sum.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief A product of tensors without open indices: a scalar coefficient, one product of tensors per group, and a
   * product of sums of Lorentz and Dirac tensors.
   *
   * No index connects these parts, so each group's product is a number that can be computed on its own. The sums
   * in `lorentz_dirac` are not multiplied out; how to expand them is up to the backend.
   */
  struct ClosedTerm {
    ScalarId coefficient = 0; ///< in the pool given to close()
    /// Per group of the theory, the product of the tensors with its indices. All indices are contracted, so they are
    /// the term's dummies, LabelId 0, 1, ... Two of them may have the same name, if they are dummies of different
    /// factors. The coefficient is 1 and there are no momenta.
    std::vector<TensorTerm> groups;
    /// What is left without the group tensors: the product of these sums of Lorentz and Dirac tensors, all over the
    /// same momentum names. A free label is contracted with the equal one of another sum; dummies belong to their own
    /// sum.
    std::vector<TensorSum> lorentz_dirac;
  };

  /**
   * @brief The product of tensor sums whose free indices are all contracted with each other, e.g. the factors of a
   * diagram and the projector it is contracted with.
   *
   * A free index of one factor is contracted with the equal free label, in name and type, of another. The factors are
   * multiplied out only as far as the traces need it, by splitting a factor whose terms
   * - have different group tensors, such as the four-gluon vertex; the three-gluon vertex stays one sum, or
   * - connect the Dirac indices differently, such as A[d1, d2] B[d3, d4] + C[d1, d4] D[d3, d2] in a four-quark vertex.
   *
   * Group tensors are the same if they agree up to the order of the tensors, the names of their dummies and the order
   * of the indices of a delta; other relations, such as f[a, b, c] = -f[b, a, c], are not used.
   * @param factors the sums, over the same momentum names
   * @param theory the theory they belong to
   * @param pool the pool their coefficients live in; new coefficients are stored here
   * @return the terms, none for 0
   * @throws InputError if an index is open, i.e. a free label of one factor only; the message names all of them
   * @throws InputError if a term of a factor has a trace of its own, e.g. gamma[mu, i, j] gamma[nu, j, i]
   * @throws std::runtime_error if more than two factors have the same free label, if the momentum names differ, or if
   * a tensor has indices of two groups, or of a group and of spacetime
   */
  std::vector<ClosedTerm> close(std::span<const TensorSum> factors, const Theory &theory, ScalarPool &pool);

  /**
   * @brief Readable text, a line per term with its parts separated by bars, those without tensors left out, e.g.
   * "k | colour: f[colour, a, b, c] f[colour, a, b, c] | Lorentz, Dirac: (vec[p, mu] + vec[q, mu]) (vec[p, mu])"; "0"
   * for no terms.
   */
  std::string to_text(std::span<const ClosedTerm> terms, const ScalarPool &pool, const Theory &theory);
} // namespace FunKit
