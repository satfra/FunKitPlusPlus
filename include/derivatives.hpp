#pragma once

#include "core.hpp"

namespace FunKit
{
  /// @brief The derivative operator at position `fdop_idx` of the term applied to the object after it, without the
  /// product rule: that is resolve_fdop().
  FTerm functionalD(const Setup &setup, const FTerm &term, Idx fdop_idx, const Options &options = {});

  /// @brief The last derivative operator of the term applied to everything after it.
  FEq resolve_fdop(const Setup &setup, FTerm in_term, const Options &options = {});

  /// @brief Applies the last derivative operator of every term, in place; terms without one stay as they are.
  void resolve_last_derivatives(const Setup &setup, FEq &feq, const Options &options = {});

  /// @brief Applies all derivative operators of the equation, in place. Returns `feq`.
  FEq &resolve_derivatives(const Setup &setup, FEq &feq, const Options &options = {});
} // namespace FunKit
