#pragma once

// Private header: finds what a kernel can compute once for many points, used by write_diffrg_kernel().

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "expr/scalar.hpp"

namespace FunKit
{
  /// @brief Scalars whose parts without some variables have a name.
  struct SeparatedParts {
    std::vector<ScalarId> scalars; ///< the scalars, with symbols for these parts
    std::vector<ScalarId> parts;   ///< the parts; the symbol of the first ends in 1, and so on
  };

  /// @brief Which parts get a name.
  enum class WorthNaming {
    Operations, ///< all but numbers and those with at most one addition or multiplication, e.g. k^2
    Functions   ///< those with a function that is not built in, such as a dressing
  };

  /**
   * @brief Replaces the parts of scalars that do not contain the given variables by symbols, each distinct one once.
   *
   * E.g. without the variable L, ZA[k] L^2 + ZA[2 k]/(1 + k^6) becomes c_1 L^2 + c_2. The parts are as large as
   * possible: the terms of a sum and the factors of a product without the variables are taken together. Numbers stay.
   * @param scalars the scalars
   * @param variables the names of these variables
   * @param prefix what the names of the parts start with, e.g. "c_"
   * @param worth which parts get a name; the others stay
   * @param pool the pool of the scalars
   */
  SeparatedParts separate_parts(std::span<const ScalarId> scalars, std::span<const std::string> variables,
                                std::string_view prefix, WorthNaming worth, ScalarPool &pool);
} // namespace FunKit
