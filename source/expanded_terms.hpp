#pragma once

#include <vector>

#include "expr/scalar.hpp"

namespace FunKit
{
  /**
   * @brief Appends the terms of a scalar with products of sums multiplied out and Sin[x]^2 = 1 - Cos[x]^2.
   * @param scalar the scalar
   * @param pool its pool; the terms are stored there
   * @param terms where the terms are appended; numbers may come more than once
   */
  void add_terms(ScalarId scalar, ScalarPool &pool, std::vector<ScalarId> &terms);
} // namespace FunKit
