#pragma once

#include <vector>

#include "expr/scalar.hpp"
#include "trace/closed_term.hpp"

namespace FunKit
{
  /// @brief A symbol standing for a scalar, e.g. S$1 for ZA[l] + RA[l].
  struct NamedScalar {
    ScalarId symbol;     ///< the symbol
    ScalarId definition; ///< what it stands for
  };

  /**
   * @brief Gives composite scalars a name, so that a backend sees each coefficient as a plain product.
   *
   * A backend that multiplies out sums of tensors would also multiply out a dressing such as ZA[l] + RA[l] in front of
   * them. Each distinct scalar gets one symbol, S$1, S$2, ..., whatever number of diagrams use it.
   */
  class NamedScalars
  {
  public:
    /**
     * @brief The scalar as a product in which every composite factor is replaced by its symbol.
     *
     * The factors that stay are
     * - numbers and I,
     * - integer powers of scalar products (sp, sps), also negative ones: they can cancel against those of a trace,
     * - symbols and function calls, and their positive integer powers, which are names already.
     *
     * All others are composite: sums, and other powers such as 1/ZA[p] or Sqrt[g]. A number common to a sum is taken
     * out if it is the coefficient of its first term, so that a + b and -2 a - 2 b share their symbol.
     * E.g. 2 sp[l, l] (ZA[l] + RA[l]) becomes 2 sp[l, l] S$1.
     */
    ScalarId product(ScalarId scalar, ScalarPool &pool);
    /// @brief The symbols with their definitions, in the order they were added.
    const std::vector<NamedScalar> &scalars() const { return scalars_; }

  private:
    std::vector<NamedScalar> scalars_;

    ScalarId name(ScalarId scalar, ScalarPool &pool);
    ScalarId factor(ScalarId base, const Rational &exponent, ScalarPool &pool);
  };

  /**
   * @brief Replaces every coefficient inside the sums of ClosedTerm::lorentz_dirac by its NamedScalars::product().
   *
   * The names stand for real scalars: a term with the coefficient a + I b becomes two, with a and I b.
   * ClosedTerm::coefficient, which no trace sees, stays as it is.
   * @throws InputError for the errors of complex_parts()
   */
  void name_scalars(ClosedTerm &term, NamedScalars &names, ScalarPool &pool);
} // namespace FunKit
