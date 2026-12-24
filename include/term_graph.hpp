#pragma once

#include <array>
#include <map>
#include <optional>
#include <vector>

#include "core.hpp"
#include "expr/scalar.hpp"

namespace FunKit
{
  /// @brief A leg of a term: the position of its object in the term and its position among the object's legs.
  struct LegRef {
    PosIdx object = 0; ///< position of the object in the term
    PosIdx leg = 0;    ///< position of the leg in the object

    /// @brief Equal if both positions are.
    friend bool operator==(const LegRef &, const LegRef &) = default;
  };

  /// @brief A closed superindex of a term, which joins two legs.
  struct ClosedSidx {
    Idx sidx = 0;               ///< the superindex, positive
    std::array<LegRef, 2> ends; ///< the two legs with the superindex, in the order they appear in the term

    /// @brief Equal if both members are.
    friend bool operator==(const ClosedSidx &, const ClosedSidx &) = default;
  };

  /// @brief The end of a closed superindex that is not the given one.
  inline LegRef other_end(const ClosedSidx &closed, const LegRef &end)
  {
    return closed.ends[0] == end ? closed.ends[1] : closed.ends[0];
  }

  /// @brief An open superindex of a term, which appears on one leg only.
  struct OpenSidx {
    Idx sidx = 0; ///< the superindex, positive, whatever the sign on the leg
    LegRef leg;   ///< where it appears

    /// @brief Equal if both members are.
    friend bool operator==(const OpenSidx &, const OpenSidx &) = default;
  };

  /**
   * @brief How the objects of a term are joined: a node per object, an edge per closed superindex.
   *
   * Open legs join nothing, so an object without closed legs is a component of its own. Components are numbered in
   * the order of their first object.
   */
  struct TermGraph {
    std::vector<ClosedSidx> closed_sidxs; ///< the closed superindices, by superindex
    std::vector<OpenSidx> open_sidxs;     ///< the open superindices, by superindex
    std::vector<PosIdx> component;        ///< per object: the connected component it belongs to
    PosIdx components = 0;                ///< how many connected components there are

    /// @brief The position in closed_sidxs of the closed superindex, if it is one.
    std::optional<PosIdx> find_closed(Idx sidx) const;
  };

  /**
   * @brief The graph of a term. Signs, fields and object types play no part.
   * @throws std::runtime_error if a superindex appears more than twice
   */
  TermGraph term_graph(const FTerm &term);

  /**
   * @brief Whether cutting at most `max_lines` closed superindices of a term leaves no component with both an open leg
   * in `legs` and one that is not.
   * @param graph the graph of the term
   * @param legs superindices of open legs, positive
   * @param max_lines how many closed superindices may be cut
   */
  bool separable(const TermGraph &graph, const std::vector<Idx> &legs, PosIdx max_lines);

  /**
   * @brief The open superindices of a term, positive, with the field each carries: the superindices that appear on one
   * leg only.
   *
   * FMinus and SymmFactor factors repeat superindices and are skipped, so the term may still contain them.
   */
  std::map<Idx, FieldIdx> open_sidxs(const FTerm &term);
} // namespace FunKit
