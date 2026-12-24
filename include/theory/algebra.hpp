#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "expr/scalar.hpp"

namespace FunKit
{
  class Algebra;
  class SymbolTable;

  /// @brief A representation of a group, e.g. the fundamental of SU(N).
  struct Representation {
    std::string name;   ///< as in the index space "adj(colour)", e.g. "fund" or "adj"
    ScalarId dimension; ///< in the theory's pool, written out in the rank
    bool real;          ///< whether the representation is equivalent to its conjugate
  };

  /// @brief Position of a Group in Theory::groups.
  using GroupId = std::uint32_t;

  /**
   * @brief A group of the theory: a user-chosen name for an algebra kind of some rank, e.g. colour = SU(Nc).
   *
   * The algebra fills in the representations and constants when the group is defined.
   */
  struct Group {
    std::string name;                            ///< as in the table [groups.name]
    const Algebra *algebra = nullptr;            ///< the algebra kind, from the registry
    ScalarId rank = 0;                           ///< N, a positive integer or a symbol
    std::optional<std::int64_t> integer_rank;    ///< N if it is an integer
    bool explicit_components = false;            ///< index slots may hold component numbers, e.g. T[a, 1, 2]
    std::vector<Representation> representations; ///< filled in by the algebra
    /// Named constants such as CA and CF, written out in the rank
    std::vector<std::pair<std::string, ScalarId>> constants;

    /// @brief The position of the representation with this name in `representations`.
    std::optional<PosIdx> find_representation(std::string_view representation) const;
    /// @brief The constant with this name, e.g. "CF".
    std::optional<ScalarId> constant(std::string_view constant_name) const;
  };

  /**
   * @brief An algebra kind such as SU, which a group of the theory names in its 'algebra' key.
   *
   * Adding a kind means deriving from this class and registering an instance with register_algebra.
   */
  class Algebra
  {
  public:
    virtual ~Algebra() = default;
    /// @brief The name used in the 'algebra' key, e.g. "SU".
    virtual std::string_view kind() const = 0;
    /// @brief Whether groups of this kind have a rank N; U1 has none.
    virtual bool has_rank() const { return true; }
    /// @brief Whether fields carry charges of groups of this kind instead of indices, as for U1.
    virtual bool has_charges() const { return false; }
    /**
     * @brief Check the group's rank and add its representations and constants.
     *
     * Called with name, algebra, rank and integer_rank set (rank 0 if the kind has none). Scalars go into `pool`, the
     * theory's pool.
     * @throws std::runtime_error if the rank is not allowed for this kind.
     */
    virtual void define(Group &group, ScalarPool &pool) const = 0;
    /**
     * @brief Add the heads specific to this kind, such as T and f, for a defined group.
     *
     * delta in each representation and the constants as heads (CF[colour], ...) are added for every group and
     * need not be added here. Use SymbolTable::add_builtin, giving each form its group. The default adds nothing.
     * @param group the group, after define
     * @param id its position in Theory::groups
     * @param symbols the theory's symbol table
     */
    virtual void declare_symbols(const Group &group, GroupId id, SymbolTable &symbols) const;
    /**
     * @brief FORM statements that turn every product of the group's tensors without open indices into a polynomial in
     * N and 1/N.
     *
     * They stand after a .sort and must end with one. The program around them (see group_factors()) declares
     * - the symbols N (the rank), NA (the dimension of the adjoint, to be replaced) and I (the imaginary unit),
     * - all names starting with i or j as indices of the fundamental, those starting with a as indices of the adjoint;
     *   components are numbers,
     * - the functions T, f, d and J, without symmetries. delta is d_, and eps is e_.
     *
     * The default is empty: the kind has no such statements, and a kernel with its tensors is an error.
     * @param group the group, after define
     */
    virtual std::string form_reduction(const Group &group) const;
  };

  /// @brief The registered algebra of this kind, or nullptr. SU, SO, Sp and U1 are built in.
  const Algebra *find_algebra(std::string_view kind);
  /// @brief The kinds of all registered algebras, in registration order.
  std::vector<std::string> algebra_kinds();
  /**
   * @brief Make a new algebra kind available to theory files. Not thread-safe: register before loading.
   * @throws std::runtime_error if the kind is already registered.
   */
  void register_algebra(std::unique_ptr<Algebra> algebra);
} // namespace FunKit
