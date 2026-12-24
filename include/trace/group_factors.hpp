#pragma once

#include <span>
#include <vector>

#include "expr/scalar.hpp"
#include "trace/closed_term.hpp"
#include "trace/form_runner.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief The number each term's group tensors stand for, e.g. Nc (Nc^2 - 1) for f[a, b, c] f[a, b, c] in SU(Nc).
   *
   * All products of a group are computed in one run of FORM, each distinct one once, with the statements of
   * Algebra::form_reduction. Ranks may be symbols.
   * @param terms the terms, e.g. of all diagrams of a kernel
   * @param theory the theory they belong to
   * @param form runs FORM
   * @param pool the pool the results are stored in
   * @return per term, the product of the numbers of its groups: a polynomial in the ranks and their inverses, 1 for a
   * term without group tensors
   * @throws InputError if a tensor has a component of the adjoint representation, or belongs to a group without
   * Algebra::form_reduction
   * @throws std::runtime_error for the errors of FormRunner::run, and if FORM leaves tensors over
   */
  std::vector<ScalarId> group_factors(std::span<const ClosedTerm> terms, const Theory &theory, const FormRunner &form,
                                      ScalarPool &pool);
} // namespace FunKit
