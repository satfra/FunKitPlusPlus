#pragma once

#include "core.hpp"

namespace FunKit
{
  /**
   * @brief Sort the legs of an object into canonical order.
   *
   * Legs are ordered by (source rank, field index, leg index), see Setup::leg_sort_key, so that source
   * fields come last. Propagators are sorted descending, all other objects ascending. The last legs that
   * Setup::fixed_legs declares for the object's type stay in place. Objects with an AnyField leg are
   * left untouched, since their Grassmann sign is not known.
   *
   * @return The Grassmann sign of the reordering: -1 for every transposition of two Grassmann legs.
   */
  int normalize(const Setup &setup, Object &obj);

  /// @brief Normalize every object of the term and multiply the signs into its coefficient.
  void normalize(const Setup &setup, FTerm &fterm);

  /// @brief Normalize every term of the equation.
  void normalize(const Setup &setup, FEq &feq);

  /**
   * @brief Remove objects of type None from the term.
   *
   * A term with coefficient zero has vanished and loses all its objects. A term whose objects were all
   * None is a constant and keeps its coefficient.
   */
  void reduce(FTerm &fterm);

  /// @brief Reduce every term, then drop the vanished ones (coefficient zero).
  void reduce(FEq &feq);

  /**
   * @brief The sign of exchanging two legs.
   *
   * @return (-1, empty object) if both legs carry Grassmann fields; (1, FMinus on both legs) if either leg
   *         is an AnyField, where the sign is only known after truncation; (1, empty object) otherwise.
   */
  std::tuple<int, Object> commute_sign(const Setup &setup, const LegT &leg1, const LegT &leg2);

  /**
   * @brief Swap the objects at positions i1 and i1 + 1 of the term.
   *
   * If both objects can be Grassmann-odd (fields, FDOps and correlation functions), the term picks up the
   * commute_sign of every pair of their legs: numeric signs go into the coefficient, FMinus objects are
   * inserted at the front of the term.
   *
   * @throws std::runtime_error if i1 is the last position of the term.
   * @return The modified term.
   */
  FTerm &commute_forward(const Setup &setup, FTerm &term, Idx i1);

  /// @brief Concatenate the equations in order. Their terms are moved out of `list`.
  FEq merge_feq(std::vector<FEq> &&list);
} // namespace FunKit
