#pragma once

#include <optional>
#include <span>
#include <vector>

#include "expr/scalar.hpp"
#include "trace/form_runner.hpp"

namespace FunKit
{
  /// @brief A matrix of scalars, by rows.
  using ScalarMatrix = std::vector<std::vector<ScalarId>>;

  /**
   * @brief Each scalar as one fraction in lowest terms, e.g. (a + b)/(a - b) for (a + b)^2/(a^2 - b^2).
   *
   * Numerator and denominator are multiplied out. Scalars that are equal as rational functions get the same
   * result, in particular 0. The variables are
   * - scalar products of single momenta; those of sums of momenta are written out. If there are also spatial ones, sp
   *   is replaced by sps and the frequencies: sp[p, q] = sps[p, q] + vec[p, 0] vec[q, 0];
   * - symbols, functions, I and roots, with I^2 = -1, (b^(1/n))^n = b and Sin[x]^2 + Cos[x]^2 = 1. With these, a
   *   fraction that is not 0 may keep a common factor.
   * @param scalars the scalars
   * @param form runs FORM, which does the algebra
   * @param pool the pool of the scalars, which takes the results
   * @throws std::runtime_error for the errors of FormRunner::run, if a denominator is 0, and if a number does not fit
   * a Rational
   */
  std::vector<ScalarId> reduce_fractions(std::span<const ScalarId> scalars, const FormRunner &form, ScalarPool &pool);

  /// @brief As reduce_fractions(), but with numerator and denominator as products of factors that cannot be split
  /// further, e.g. (a - b) (a^2 + b^2) for (a^4 - b^4)/(a + b).
  std::vector<ScalarId> factorise_fractions(std::span<const ScalarId> scalars, const FormRunner &form,
                                            ScalarPool &pool);

  /// @brief What solve_linear() found.
  struct LinearSolution {
    ScalarMatrix solution;  ///< X; free unknowns are 0
    bool unique = true;     ///< whether there are no free unknowns
    bool consistent = true; ///< whether X solves all equations
  };

  /**
   * @brief The solution X of A X = B, with exact rational functions reduced as by reduce_fractions().
   * @param A the matrix, a row per equation, at least one
   * @param B the right-hand sides, with as many rows as A
   * @param form runs FORM, which does the elimination
   * @param pool the pool of the scalars, which takes the results
   * @throws std::runtime_error for the errors of reduce_fractions()
   */
  LinearSolution solve_linear(const ScalarMatrix &A, const ScalarMatrix &B, const FormRunner &form, ScalarPool &pool);

  /**
   * @brief The inverse of a square matrix, or none if its determinant is 0.
   *
   * It is split into blocks that are not connected by a nonzero entry. Roots that belong to a row or column, as those
   * from normalised basis elements in a Gram matrix, are taken out first, so that they cancel in the result.
   * @param matrix the matrix
   * @param form runs FORM, which does the elimination
   * @param pool the pool of the scalars, which takes the results
   * @throws std::runtime_error for the errors of reduce_fractions()
   */
  std::optional<ScalarMatrix> inverse(const ScalarMatrix &matrix, const FormRunner &form, ScalarPool &pool);
} // namespace FunKit
