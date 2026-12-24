#pragma once

// Private header: finds lookups on a grid that can share parts of their position, used by write_scalars().

#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "expr/scalar.hpp"

namespace FunKit
{
  /// @brief The head of an angle computed from another one: turned_angle[t, s, r] is s t + r Pi, plus or minus 2 Pi if
  /// that is not between -Pi and Pi. s is 1 or -1, and r a number between -1 and 1. No head of an input is called so.
  inline constexpr std::string_view turned_angle = "turned_angle";

  /**
   * @brief Writes arguments of functions on shared grids in the same way if they are equal.
   *
   * E.g. V[Sqrt[(a + b)^2]] W[Sqrt[a^2 + 2 a b + b^2]] becomes V[Sqrt[(a + b)^2]] W[Sqrt[(a + b)^2]]. An ArcTan that
   * differs from an earlier one by a rotation or a reflection becomes a turned_angle of it. This happens for vertices
   * that are looked up on one momentum triangle with their legs in different orders.
   *
   * The arguments are compared by their values at fixed points, where the variables have both signs and are below and
   * above 1. The first of equal arguments is kept.
   * @param scalars the scalars
   * @param pool their pool, which takes the new ones
   * @param shared_grids the functions on shared grids, with the label of the grid
   */
  std::vector<ScalarId> share_arguments(std::span<const ScalarId> scalars, ScalarPool &pool,
                                        const std::map<std::string, std::string> &shared_grids);
} // namespace FunKit
