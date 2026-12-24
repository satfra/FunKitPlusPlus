#pragma once

#include "core.hpp"
#include "term_graph.hpp"

#include <optional>

namespace FunKit
{
  /**
   * @brief Renames the closed superindices of a term to consecutive numbers, in the order they appear.
   *
   * The numbers start above the open superindices, which keep theirs. The result depends on the order of the legs, so
   * the term should be normalized first.
   * @param term the term, without sign factors (see is_sign_factor), changed in place
   * @param min_base the least number to use
   */
  void canonicalize_indices(FTerm &term, Idx min_base = 1);

  /// @brief Renames the closed superindices of every term, with numbers above all open superindices of the equation.
  void canonicalize_indices(FEq &feq);

  /// @brief What the comparison of two terms needs to know about each, see terms_equal().
  struct TermData {
    TermGraph graph;                     ///< the closed and open superindices and the connected parts
    std::vector<std::uint64_t> obj_keys; ///< per object: a hash of its type and its sorted fields
    Idx grassmann_field_count = 0;       ///< the number of objects of type Field with a Grassmann field
  };

  /// @brief The data of a term, which must not have sign factors (see is_sign_factor).
  /// @throws std::runtime_error if a superindex appears more than twice
  TermData precompute_term_data(const Setup &setup, const FTerm &term);

  /// @brief Whether the objects of two terms are the same, in the same order; the coefficients may differ.
  bool same_objects(const FTerm &t1, const FTerm &t2);

  /**
   * @brief Compares two terms as diagrams: up to the names of the closed superindices and the order of objects and
   * legs. The coefficients are not compared.
   * @param setup the fields and object types
   * @param t1 a normalized term with canonicalized superindices
   * @param d1 the data of t1
   * @param t2 another such term
   * @param d2 the data of t2
   * @return the sign s with t1 = s t2, from reordering Grassmann fields; nothing if the diagrams differ.
   * Nothing, too, for equal diagrams that are disconnected or have bare Grassmann fields, unless their objects come in
   * the same order: these are not compared further.
   * @throws std::runtime_error if a term has an AnyField leg
   */
  std::optional<int> terms_equal(const Setup &setup, const FTerm &t1, const TermData &d1, const FTerm &t2,
                                 const TermData &d2);

  /// @brief Compares two terms as diagrams; they need not be normalized or canonicalized.
  std::optional<int> terms_equal(const Setup &setup, FTerm t1, FTerm t2);

  /**
   * @brief Merges all terms that are the same diagram up to the names of closed superindices and the order of legs.
   *
   * The coefficients are summed with their Grassmann signs; terms that cancel are dropped. Remaining sign factors are
   * resolved and the terms brought into normal form first.
   * @param setup the fields and object types
   * @param symmetries permutations of the open superindices under which the equation is symmetric; finalized. Terms
   * related by a permutation that follows from them are merged as well, with its factor.
   * @param feq the equation, changed in place
   * @param options the verbosity
   * @throws InputError if a term still has an AnyField, or the symmetries do not fit the open legs or contradict each
   * other
   */
  void simplify(const Setup &setup, const Symmetries &symmetries, FEq &feq, const Options &options = {});

  /**
   * @brief The last step of simplify(): merges the terms that are the same diagram, in place.
   * @param setup the fields and object types
   * @param symmetries as for simplify()
   * @param feq terms in the form simplify() leaves them in, all with the same open superindices. They may come from
   * several calls of simplify().
   */
  void merge_equal_terms(const Setup &setup, const Symmetries &symmetries, FEq &feq);

  /// @brief simplify() for an equation without symmetries.
  void simplify(const Setup &setup, FEq &feq, const Options &options = {});
} // namespace FunKit
