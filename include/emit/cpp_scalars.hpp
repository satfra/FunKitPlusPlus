#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "emit/diffrg_settings.hpp"
#include "expr/scalar.hpp"

namespace FunKit
{
  /**
   * @brief Requires that a symbol or function can have the same name in C++.
   * @throws InputError if it is a keyword, the name of a function that kernels call (sqrt, exp, ...), or has characters
   * other than letters and digits
   */
  void check_cpp_name(std::string_view name);

  /// @brief Scalars as C++ code, see write_scalars().
  struct CppScalars {
    /// Definitions of shared parts, e.g. "const auto s_1 = ZA(L);", each of which uses only earlier ones
    std::vector<std::string> definitions;
    /// An expression for each scalar, e.g. "2. * s_1", which may use the definitions. It needs parentheses within a
    /// larger one.
    std::vector<std::string> expressions;
    /// How many of the definitions, counted from the first, must come before each expression; it never decreases
    std::vector<std::size_t> definitions_needed;
    /// How many values of functions the code computes, apart from sqrt, exp, ...
    std::size_t function_values = 0;
  };

  /**
   * @brief Writes real scalars as C++ code.
   *
   * Symbols and functions keep their names. What occurs more than once gets a name if it is a function call or costs
   * more than two operations, so that each dressing is looked up once per argument. These names, s_1, s_2, ..., contain
   * an underscore, which no symbol of an input does; a symbol with one is a variable of the code around. The code calls
   * sqrt, cbrt, pow, abs, exp, log, sin, cos and tan unqualified.
   *
   * Functions on the same grid that are called with the same arguments share the position on it, i_1, i_2, ...:
   * "const auto i_1 = ZA.index(L);", then "ZA.at(i_1)" and "ZB.at(i_1)" instead of "ZA(L)" and "ZB(L)". A position that
   * differs from an earlier one in a single argument of several is found from it by DiFfRG's index_moved_along(). The
   * arguments count as the same if their values are, however they are written, and an angle that is a rotation or a
   * reflection of another one is computed from it.
   * @param scalars the scalars, without I and momenta; one that the code around uses several times should be listed
   * as often
   * @param pool the pool of the scalars, which takes auxiliary ones
   * @param type what the code computes with
   * @param shared_grids for functions that share a grid with others, its label
   * @param looked_up functions f that the code gives to others, which can be kept out of the function around the code:
   * look_up(f, x...), look_up_at(f, i), position_of(f, x...) and position_moved_along<axis>(f, i, x...) instead of
   * f(x...), f.at(i), f.index(x...) and index_moved_along<axis>(f, i, x...)
   * @throws InputError for the errors of check_cpp_name()
   * @throws std::runtime_error if a scalar contains I or a scalar product
   */
  CppScalars write_scalars(std::span<const ScalarId> scalars, ScalarPool &pool, NumberType type = NumberType::Double,
                           const std::map<std::string, std::string> &shared_grids = {},
                           const std::set<std::string> &looked_up = {});
} // namespace FunKit
