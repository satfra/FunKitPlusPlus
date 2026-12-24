#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "expr/ast.hpp"
#include "theory/algebra.hpp"
#include "theory/symbols.hpp"

namespace FunKit
{
  /**
   * @brief A group parameter of a basis, e.g. color = "SU".
   *
   * Bases name their groups formally, so that one basis serves every theory: when a rule uses the basis, each formal
   * group is bound to the group of the theory whose index types the legs' fields carry.
   */
  struct FormalGroup {
    std::string name;                         ///< as written in the basis, e.g. "color"
    const Algebra *algebra = nullptr;         ///< the algebra kind the bound group must have
    std::vector<std::string> representations; ///< the names of the representations of this kind, e.g. "fund", "adj"
    std::optional<std::int64_t> rank;         ///< the rank the bound group must have, if the basis needs one
    bool explicit_components = false;         ///< whether the bound group must allow component numbers
  };

  /// @brief The type of one index of a basis leg: "Lorentz", "Dirac" or a representation of a formal group.
  struct BasisIndexType {
    IndexSpace space = IndexSpace::Lorentz; ///< what the index ranges over
    std::string group;                      ///< for IndexSpace::Group: the formal group, e.g. "color"
    std::string representation;             ///< for IndexSpace::Group: e.g. "adj"

    /// @brief Equal if the same space, and for groups the same representation of the same formal group.
    friend bool operator==(const BasisIndexType &a, const BasisIndexType &b) = default;
  };

  /// @brief One index of a basis leg: the label the elements use for it, and its type.
  struct BasisIndex {
    std::string label;   ///< e.g. "a1"
    BasisIndexType type; ///< e.g. adj(color)

    /// @brief Equal if the same label and type.
    friend bool operator==(const BasisIndex &a, const BasisIndex &b) = default;
  };

  /// @brief One leg of a basis: the momentum and indices its elements use for the leg.
  struct BasisLeg {
    std::string field;               ///< e.g. "A", for documentation; empty if the basis names no fields
    std::string momentum;            ///< e.g. "p1"
    std::vector<BasisIndex> indices; ///< in the order of the leg's field's indices
  };

  /**
   * @brief A tensor basis, e.g. for the quark-gluon vertex: its legs and elements, as in TensorBases.
   *
   * Read from a [basis.\<name\>] table, in an input file or in a basis file found on the search paths (see
   * cpplib/README.md). Reading checks the structure only; the elements are parsed, but elaborated only once a
   * rule binds the formal groups to the theory's groups.
   */
  struct Basis {
    std::string name;                ///< the key of [basis.\<name\>]
    std::string origin;              ///< the file the basis was read from
    std::string description;         ///< free text, may be empty
    std::string author;              ///< free text, may be empty
    std::vector<FormalGroup> groups; ///< the formal groups, in the order of the file
    std::vector<BasisLeg> legs;      ///< in order
    /// The leg whose momentum is minus the sum of the others, if momentum_conservation names one
    std::optional<PosIdx> dependent_momentum;
    /// Whether the theory must have a heat bath, e.g. for elements with the component 0 in a Lorentz slot
    bool heat_bath = false;
    /// Whether the elements are the vertices themselves. Otherwise an element's vertex is the element summed over the
    /// orders of the legs that keep every leg's field, with their Grassmann signs; the fields are those of the rule
    /// or contraction that uses the basis.
    bool vertex_basis = false;
    std::vector<Ast> elements;              ///< the basis elements, parsed
    std::vector<std::string> element_names; ///< one per element, e.g. "mass", or empty if they have no names

    /// @brief What texts call an element: its name, or its number from 1 if the elements have no names.
    std::string element_label(PosIdx element) const
    {
      return element_names.empty() ? std::to_string(element + 1) : element_names.at(element);
    }
  };
} // namespace FunKit
