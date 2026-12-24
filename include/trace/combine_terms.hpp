#pragma once

#include <span>
#include <vector>

#include "expr/scalar.hpp"
#include "trace/closed_term.hpp"

namespace FunKit
{
  /**
   * @brief Multiplies the group factors into the terms of a diagram, and joins terms that were only split because of
   * their group tensors.
   *
   * close() splits a four-gluon vertex by its three colour structures. Once these are numbers, a diagram with one such
   * vertex is one product again, with the sum over the structures inside the vertex. With two of them it is
   * sum_ij C_ij A_i B_j with a matrix C of numbers, of rank 2 by the Jacobi identity, and becomes two products instead
   * of nine.
   *
   * Terms are joined if they have the same coefficient up to a number, as many products as the rank of the numbers
   * between them requires, and the same connection of Dirac indices. Call it before simplify(), while the terms of a
   * diagram still have the same index names.
   * @param terms the terms of one diagram, from close(); afterwards without group tensors, and without terms that are 0
   * @param group_factors per term, the value of its group tensors, see group_factors()
   * @param pool the pool of the coefficients
   */
  void combine(std::vector<ClosedTerm> &terms, std::span<const ScalarId> group_factors, ScalarPool &pool);
} // namespace FunKit
