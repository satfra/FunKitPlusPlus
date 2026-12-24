#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gch/small_vector.hpp"

#include "core.hpp"
#include "expr/scalar.hpp"
#include "tensor/momentum.hpp"

namespace FunKit
{
  /**
   * @brief The momenta a routed term is written in: the independent external momenta p1..p(n-1), then the loop
   * momenta, each with its statistics.
   *
   * The coefficients of a Momentum over this space are in the order of names.
   */
  struct MomentumSpace {
    std::vector<std::string> names; ///< e.g. p1, p2, l1, lf2
    std::vector<bool> fermi;        ///< parallel to names: whether the momentum has Fermi statistics
    PosIdx externals = 0;           ///< how many of the names, from the front, are external momenta

    /// @brief Equal if all members are.
    friend bool operator==(const MomentumSpace &, const MomentumSpace &) = default;
  };

  /**
   * @brief Whether a momentum has an odd Matsubara frequency: whether the sum of its coefficients of the momenta
   * with Fermi statistics is odd.
   * @throws std::runtime_error if the momentum has not one coefficient per momentum of the space, or one is not an
   * integer (then the parity is not definite)
   */
  bool fermi_parity(const Momentum &momentum, const MomentumSpace &space);

  /**
   * @brief A term with the incoming momentum of every leg.
   *
   * A closed superindex carries a line momentum m: the leg with +superindex receives m, the leg with -superindex
   * receives -m. The open superindices of each connected component, by superindex, carry its external momenta, the last
   * one minus the sum of the others.
   */
  struct RoutedTerm {
    FTerm term;                                       ///< the term, unchanged
    MomentumSpace space;                              ///< the momenta the leg momenta are written in
    std::vector<std::pair<Idx, Momentum>> externals;  ///< each open superindex and its momentum
    std::vector<gch::small_vector<Momentum, 4>> legs; ///< per object, per leg: the incoming momentum
  };

  /// The object type route() puts a bare loop momentum through by default: the d_t R insertion of a flow equation
  inline const std::string default_routing_anchor = "Rdot";

  /**
   * @brief Routes momenta through a term.
   *
   * The term is a graph with a node per object and an edge per closed superindex. A spanning tree is grown edge by
   * edge, the edges of the anchor last; each edge left out closes a loop and carries a bare
   * loop momentum, those of the anchor numbered first. So a loop through the anchor carries its loop momentum bare at
   * the anchor. The tree edges then follow from momentum conservation, which every object fulfils. Each connected
   * component is routed by itself; its external momenta and loop momenta are numbered on from the previous ones.
   *
   * Statistics: an external momentum has that of the field on its leg, a loop momentum that of the field on the line
   * it is bare on, so the loop through the anchor has that of the regulated field. Loop momenta are named l\<k\>,
   * or lf\<k\> with Fermi statistics. Every leg must then have an odd Matsubara frequency exactly if its field has
   * Fermi statistics (Setup::has_fermi_statistics), which holds if every object has an even number of Fermi legs.
   * @param setup the fields and object types
   * @param term the term, truncated and without derivatives
   * @param anchor the name of an object type; if the setup or the term has no such object, no loop has an anchor
   * @throws std::runtime_error if a leg has no field (AnyField), the term holds an FDOp, FMinus or SymmFactor (the
   * derivatives are not resolved or the term not truncated), a superindex appears more than twice, a closed superindex
   * is not raised once and lowered once, or a leg's frequency does not match its field's statistics
   */
  RoutedTerm route(const Setup &setup, const FTerm &term, const std::string &anchor = default_routing_anchor);

  /**
   * @brief External momenta given by the caller rather than numbered by route(), e.g. those an equation names.
   */
  struct ExternalMomenta {
    std::vector<std::string> names; ///< the independent external momenta; none may look like a loop momentum
    std::vector<bool> fermi;        ///< parallel to names: whether the momentum has Fermi statistics
    std::vector<std::pair<Idx, Momentum>> legs; ///< each open superindex and its momentum, over names
  };

  /// @brief Whether a name has the form of a loop momentum, l\<k\> or lf\<k\>, which route() reserves.
  bool is_loop_momentum_name(std::string_view name);

  /**
   * @brief Routes momenta through a term whose open superindices carry given momenta.
   *
   * As route(const Setup &, const FTerm &, const std::string &), but the external momenta are those given: the routed
   * term is written in the given names, then the loop momenta, and each open superindex carries its given momentum.
   * @throws std::runtime_error for the errors of route(const Setup &, const FTerm &, const std::string &), and if an
   * open superindex has no given momentum, a given superindex is not open, the momenta of the open superindices of a
   * connected part of the term do not add up to zero, a name has the form of a loop momentum, or a momentum or the
   * statistics do not fit the names
   */
  RoutedTerm route(const Setup &setup, const FTerm &term, const ExternalMomenta &externals,
                   const std::string &anchor = default_routing_anchor);

  /// @brief Routes momenta through each term of an equation, see route(const Setup &, const FTerm &, const std::string
  /// &).
  std::vector<RoutedTerm> route(const Setup &setup, const FEq &equation,
                                const std::string &anchor = default_routing_anchor);

  /// @brief The term with the leg momenta in place of the superindices, e.g. FTerm[1, Propagator[{A,A},{l1,-l1}], ...].
  std::string to_text(const Setup &setup, const RoutedTerm &routed);
} // namespace FunKit
