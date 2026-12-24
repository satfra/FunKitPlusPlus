#pragma once

#include "expr/scalar.hpp"

namespace FunKit
{
  /// @brief A complex scalar as real + I imaginary, with both parts free of I.
  struct ComplexParts {
    ScalarId real;      ///< the real part
    ScalarId imaginary; ///< the factor of I, 0 for a real scalar
  };

  /**
   * @brief The real and the imaginary part of a scalar whose symbols, functions and roots of symbolic scalars are real.
   * @throws InputError if a function has a complex argument, or a complex scalar a power that is not an integer
   */
  ComplexParts complex_parts(ScalarId scalar, ScalarPool &pool);
} // namespace FunKit
