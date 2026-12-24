#pragma once

#include <span>
#include <string>
#include <utility>
#include <vector>

#include "expr/rational.hpp"
#include "expr/scalar.hpp"
#include "trace/closed_term.hpp"

namespace FunKit
{
  struct Theory;

  /// @brief Whether this library was built with NumTracer.
  bool has_numtracer();

  /**
   * @brief The number each term's group tensors stand for, computed by NumTracer from explicit matrices.
   *
   * It does the same as group_factors(), but only for SU(N) with a number for N. The results are exact: NumTracer's
   * floating-point values are turned into the fractions they stand for.
   * @param terms the terms, e.g. of all diagrams of a kernel
   * @param theory the theory they belong to
   * @param values numbers for symbolic ranks, as KernelSpec::values
   * @param pool the pool the results are stored in
   * @return per term, the product of the numbers of its groups, 1 for a term without group tensors
   * @throws InputError if this library was built without NumTracer, for other algebras, ranks without a number or too
   * large, and components of the adjoint representation
   * @throws std::runtime_error if a value is not close to a fraction that a group factor can be
   */
  std::vector<ScalarId> numtracer_group_factors(std::span<const ClosedTerm> terms, const Theory &theory,
                                                std::span<const std::pair<std::string, Rational>> values,
                                                ScalarPool &pool);
} // namespace FunKit
