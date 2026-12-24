#pragma once

#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core.hpp"
#include "expr/scalar.hpp"
#include "rules/rules.hpp"
#include "theory/algebra.hpp"
#include "theory/basis.hpp"
#include "theory/frame.hpp"
#include "theory/symbols.hpp"

namespace FunKit
{
  /// @brief What a theory knows about one field beyond the Setup: what its indices range over and its charges.
  struct FieldInfo {
    std::string name;                                  ///< of the field
    std::vector<IndexKey> index_types;                 ///< one per index of the field, unless there is a free_index
    std::string free_index;                            ///< the first index that is no index space, if there is one
    std::vector<std::pair<GroupId, Rational>> charges; ///< under groups with charges (U1); a missing group means 0
  };

  /// @brief The [spacetime] settings. Dimensions are scalars of Theory::pool: a number or a symbol.
  struct Spacetime {
    ScalarId dimension = 0;       ///< of Lorentz indices
    ScalarId dirac_dimension = 0; ///< of Dirac indices
    bool heat_bath = false;       ///< finite temperature: enables the spatial parts of vectors
  };

  /**
   * @brief The theory part of an input: spacetime, groups, what the indices of the fields range over and the symbols
   * expressions may use.
   *
   * Loaded by parse() together with the Setup and immutable afterwards. A field's index is an index space, such as
   * "Lorentz" or "adj(colour)", or any other name, which is all that a derivation needs.
   */
  struct Theory {
    /// @brief Four-dimensional spacetime and spinors, no heat bath, no fields.
    Theory();

    ScalarPool pool;           ///< the theory's constants, such as the dimensions
    Spacetime spacetime;       ///< from [spacetime]
    std::vector<Group> groups; ///< from [groups], in the order of the file
    SymbolTable symbols;       ///< the heads and values expressions may use
    /// Indexed by FieldIdx; without a value at the unused partner slot of an unpaired field
    std::vector<std::optional<FieldInfo>> fields;
    /// Formal group of any basis -> the group it stands for where the legs do not say it (fit_basis), from
    /// [basis_groups]
    std::map<std::string, GroupId> basis_groups;
    std::vector<std::filesystem::path> search_roots; ///< where the files of `bases` and `frames` are looked for
    /// From [basis.\<name\>] tables and the files of the bases that rules and contractions name, in the order read. A
    /// deque, so that rules and contractions can point to a basis while more are added.
    std::deque<Basis> bases;
    /// From [frame.\<name\>] tables and the files of the frames that kernels name, in the order read
    std::deque<Frame> frames;
    RuleTable rules; ///< from [[rule]], refers to `bases`

    /// @brief The group with this name, if declared.
    std::optional<GroupId> find_group(std::string_view name) const;
    /// @brief The basis with this name, or nullptr.
    const Basis *find_basis(std::string_view name) const;
    /// @brief The frame with this name, or nullptr.
    const Frame *find_frame(std::string_view name) const;
    /// @brief All that an index can range over: Lorentz, Dirac and the representations of the groups.
    std::vector<IndexKey> index_spaces() const;
    /// @brief The name of an index space: "Lorentz", "Dirac" or e.g. "adj(colour)".
    std::string describe(const IndexKey &key) const;
    /// @brief The usual letter for an index of this space, as the start of generated labels: "mu" for Lorentz, "d" for
    /// Dirac, "a" for adjoint and "i" for other group indices.
    std::string_view label_base(const IndexKey &key) const;
    /// @brief The number of values an index of this space takes.
    ScalarId dimension(const IndexKey &key) const;
    /**
     * @brief The indices and charges of a field.
     * @throws std::runtime_error if `field` is not a declared field.
     */
    const FieldInfo &field_info(FieldIdx field) const;
    /**
     * @brief What the indices of a field range over, in their order.
     * @throws InputError if one of the indices is not an index space, std::runtime_error if `field` is not a declared
     * field.
     */
    std::span<const IndexKey> field_index_types(FieldIdx field) const;
    /**
     * @brief The charge of a field under a group with charges; 0 if none was declared.
     * @throws std::runtime_error if `field` is not a field or the group has no charges.
     */
    Rational charge(FieldIdx field, GroupId group) const;
  };
} // namespace FunKit
