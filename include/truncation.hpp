#pragma once

#include "core.hpp"

namespace FunKit
{
  /**
   * @brief Evaluates all factors of a term whose fields are known.
   *
   * FMinus and SymmFactor objects become numbers in the coefficient, and a gamma is contracted with the object it is
   * connected to. If a gamma is zero or an object is outside the truncation, the term vanishes. Objects with an
   * AnyField leg are kept.
   * @throws InputError if a gamma has the same superindex on both legs, a trace over field space
   */
  void prune(const Setup &setup, FTerm &term);

  /// @brief Prunes every term of the equation and drops those that vanish.
  void prune(const Setup &setup, FEq &feq);

  /// @brief Replaces a term by the sum over all fields its AnyField legs can have within the truncation; pruned and
  /// normalized.
  FEq truncate(const Setup &setup, FTerm fterm);

  /**
   * @brief Truncates every term of the equation, in place.
   * @param setup the fields and the truncation
   * @param feq the equation, with all derivatives taken
   * @param options the verbosity
   */
  void truncate(const Setup &setup, FEq &feq, const Options &options = {});
} // namespace FunKit
