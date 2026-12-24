#pragma once

#include <span>
#include <vector>

#include "expr/scalar.hpp"
#include "rules/equation.hpp"
#include "tensor/tensor_sum.hpp"
#include "trace/form_runner.hpp"
#include "trace/rational_functions.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief The values of products of tensor sums without open indices, as exact scalars.
   *
   * These are group factors times traces, see group_factors() and trace_exactly(). Traces that several products share
   * are computed once.
   * @param products per product, its factors, as for close()
   * @param theory the theory they belong to
   * @param form runs FORM
   * @param pool the pool of the factors, which takes the results
   * @throws InputError for the errors of close(), group_factors() and trace_exactly()
   */
  std::vector<ScalarId> contract_exactly(std::span<const std::vector<TensorSum>> products, const Theory &theory,
                                         const FormRunner &form, ScalarPool &pool);

  /// @brief The matrix of rows[i] contracted with columns[j], with the entries as contract_exactly() gives them.
  ScalarMatrix contraction_matrix(std::span<const TensorSum> rows, std::span<const TensorSum> columns,
                                  const Theory &theory, const FormRunner &form, ScalarPool &pool);

  /**
   * @brief The tensors an equation's diagrams are contracted with for one of its contractions.
   *
   * - Projector: per element of ContractSpec::keep, the basis element. If the equation has symmetries, it is averaged
   *   over them: then a diagram stands for all that differ from it by a symmetry, but the elements need not have it.
   *   The projector is a linear combination of these, see projector_coefficients(), which is applied after the traces.
   * - Vertex: per element of ContractSpec::elements, its vertex.
   * - Expr: per summand, its tensor, without the elements of other contractions it is multiplied with.
   *
   * They are placed on the equation's legs and written in its momentum names. ContractSpec::prefactor is not included.
   * @param setup the setup the equation was derived with
   * @param result the derived equation; its pool stores the tensors' coefficients
   * @param contraction the position in EquationSpec::contracts
   * @throws InputError for the contraction "none", which leaves the indices open
   */
  std::vector<TensorSum> contraction_tensors(const Setup &setup, EquationResult &result, PosIdx contraction);

  /**
   * @brief The Gram matrix G of a projector or vertex contraction: G_ij is tensor i of contraction_tensors(),
   * contracted with the vertex of element j as it occurs in the equation, on ContractSpec::vertex_legs.
   *
   * So if the equation is sum_j c_j V_j, its contraction with tensor i is sum_j G_ij c_j. The elements are
   * ContractSpec::keep for a projector and ContractSpec::elements for a vertex.
   *
   * The entries for a vertex are reduced as by reduce_fractions(). Those for a projector are not: with many legs, this
   * is only possible at special momenta, and projector_coefficients() does it for the momenta it is called with.
   * @param setup the setup the equation was derived with
   * @param result the derived equation; its pool stores the entries
   * @param contraction the position in EquationSpec::contracts
   * @param form runs FORM
   * @throws InputError if the contraction has no basis
   */
  ScalarMatrix gram_matrix(const Setup &setup, EquationResult &result, PosIdx contraction, const FormRunner &form);

  /**
   * @brief The projectors of a contraction: P_i = sum_j C_ij T_j, a row per element of ContractSpec::elements and a
   * column per tensor T_j of contraction_tensors().
   *
   * C has the rows of the inverse Gram matrix that belong to the elements. The result for element i is
   * sum_j C_ij (equation contracted with T_j).
   * @param result the derived equation; its pool stores the coefficients
   * @param contraction the position in EquationSpec::contracts, of a projector
   * @param gram its gram_matrix(), or this matrix at special momenta, for the projectors at these
   * @param form runs FORM
   * @throws InputError if the kept elements are linearly dependent, or the contraction is no projector
   */
  ScalarMatrix projector_coefficients(EquationResult &result, PosIdx contraction, const ScalarMatrix &gram,
                                      const FormRunner &form);
} // namespace FunKit
