#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "expr/ast.hpp"
#include "expr/scalar.hpp"
#include "theory/algebra.hpp"

namespace FunKit
{
  struct Theory;

  /// @brief The space an index ranges over.
  enum class IndexSpace : std::uint8_t {
    Lorentz, ///< spacetime vector index, dimension Spacetime::dimension
    Dirac,   ///< spinor index, dimension Spacetime::dirac_dimension
    Group,   ///< a representation of a group, see IndexKey::group and IndexKey::representation
  };

  /// @brief What an index ranges over: an index space.
  struct IndexKey {
    IndexSpace space = IndexSpace::Lorentz; ///< the space
    GroupId group = 0;                      ///< for IndexSpace::Group
    PosIdx representation = 0;              ///< for IndexSpace::Group: position in Group::representations

    /// @brief Equal if the same space, and for groups the same representation of the same group.
    friend bool operator==(const IndexKey &a, const IndexKey &b);
  };

  /// @brief What an argument of a head must be.
  enum class SlotKind : std::uint8_t {
    Index,          ///< an index label, ranging over Slot::index
    Momentum,       ///< a linear combination of momenta
    Scalar,         ///< any scalar expression
    Group,          ///< the name of the group Slot::group
    Representation, ///< the name of the representation Slot::representation of the group Slot::group
  };

  /// @brief One argument of a head. Build slots with the static functions.
  struct Slot {
    SlotKind kind = SlotKind::Scalar; ///< what the argument must be
    IndexKey index{};                 ///< for SlotKind::Index
    GroupId group = 0;                ///< for SlotKind::Group and SlotKind::Representation
    PosIdx representation = 0;        ///< for SlotKind::Representation

    /// @brief An index ranging over `key`.
    static Slot of_index(IndexKey key) { return {SlotKind::Index, key}; }
    /// @brief A momentum.
    static Slot of_momentum() { return {SlotKind::Momentum}; }
    /// @brief A scalar expression.
    static Slot of_scalar() { return {SlotKind::Scalar}; }
    /// @brief The name of this group.
    static Slot of_group(GroupId id) { return {SlotKind::Group, {}, id}; }
    /// @brief The name of this representation of this group.
    static Slot of_representation(GroupId id, PosIdx representation)
    {
      return {SlotKind::Representation, {}, id, representation};
    }
  };

  /// @brief What a head stands for.
  enum class HeadKind : std::uint8_t {
    Tensor,        ///< a tensor factor, e.g. gamma[mu, i, j], T[a, i, j] or transProj[p, mu, nu]
    Constant,      ///< a scalar fixed by its arguments, e.g. CF[colour]; see HeadForm::value
    Function,      ///< a scalar function of scalars: built in (Sqrt, Exp, ...) or from [symbols]
    ScalarProduct, ///< a scalar product of two momenta: sp, and sps with a heat bath
    Macro,         ///< a shorthand, expanded before anything else; see SymbolTable::find_macros
  };

  /**
   * @brief A head defined by a body in terms of other heads, e.g. transProj[p_, mu_, nu_] = delta[mu, nu] - vec[p,
   * mu] vec[p, nu]/sp[p, p].
   *
   * Macros have one per number of arguments; built-in tensors such as transProj may carry one (HeadForm::definition)
   * for consumers that do not know them.
   */
  struct HeadDefinition {
    /// @brief A parameter x_ of the left-hand side.
    struct Parameter {
      std::string name; ///< x
      bool label;       ///< whether the body uses it as an index label

      /// @brief Equal if the same name and use.
      friend bool operator==(const Parameter &a, const Parameter &b) = default;
    };
    std::vector<Parameter> parameters; ///< x_, y_, ... of the left-hand side, in order
    /// The index labels of the body that are not parameters, e.g. k in sigma. They are renamed at each expansion,
    /// so that they never clash with the labels around the call.
    std::vector<std::string> dummies;
    Ast body; ///< the right-hand side
  };

  /**
   * @brief One way to call a head: its slots, in order.
   *
   * A head may have several forms; delta, for example, has one per index space and representation. A call
   * picks the form whose slots its arguments fit.
   */
  struct HeadForm {
    std::vector<Slot> slots; ///< the arguments, in order
    /// The group the form belongs to, if any. A call may then name the group as an extra first argument,
    /// e.g. T[colour, a, i, j], which is needed when the indices alone do not determine it.
    std::optional<GroupId> group = std::nullopt;
    ScalarId value = 0; ///< for HeadKind::Constant: the value, in the theory's pool
    /// For a tensor that is not a primitive, such as transProj: its definition in primitives. Elaboration keeps the
    /// tensor; a consumer that does not know it expands it.
    std::optional<HeadDefinition> definition = std::nullopt;
  };

  /// @brief A name that can be called in an expression, with all its forms.
  struct Head {
    std::string name;            ///< as written in expressions
    HeadKind kind;               ///< what it stands for
    std::vector<HeadForm> forms; ///< the ways to call it, in the order they were added; none for a macro
    std::string origin;          ///< who defined it, for error messages, e.g. "group 'colour'"
    bool builtin;                ///< built-in heads may gain forms from several origins; user heads may not
  };

  /**
   * @brief The names an expression may use: heads, written as calls h[...], and values, written as bare symbols.
   *
   * Heads and values are separate namespaces, so the dimension d and the structure constant d[a, b, c] can
   * coexist. Within each namespace a name has one meaning: a clash throws, naming both origins. Index labels
   * are not declared; the slot an expression puts them in decides that they are labels.
   */
  class SymbolTable
  {
  public:
    /**
     * @brief Add a form of a built-in head; forms of one built-in head may come from several origins.
     * @throws std::runtime_error if `name` is a head of another kind or a user head.
     */
    void add_builtin(const std::string &name, HeadKind kind, HeadForm form, const std::string &origin);
    /// @brief Throws an InputError if `name`, which `origin` wants to define, is already a head.
    void check_new_head(const std::string &name, const std::string &origin) const;
    /**
     * @brief Add a head without a meaning of its own, such as a function from [symbols], with its single form.
     * @throws std::runtime_error if `name` is already a head.
     */
    void add_user(const std::string &name, HeadKind kind, HeadForm form, const std::string &origin);
    /**
     * @brief Add a value, such as a parameter. Adding the same symbol again is allowed, unless it is built in.
     * @throws std::runtime_error if `name` is already a value with a different meaning, or a built-in value.
     */
    void add_value(const std::string &name, ScalarId value, const std::string &origin, bool builtin = false);
    /**
     * @brief Add a definition of a macro. A macro may gain definitions with other numbers of arguments, but only
     * from the same kind of origin: the user cannot add arities to a built-in macro.
     * @throws std::runtime_error if `name` is a head other than such a macro, or already has a definition with
     * as many arguments.
     */
    void add_macro(const std::string &name, HeadDefinition macro, const std::string &origin, bool builtin = false);

    /// @brief The head with this name, or nullptr.
    const Head *find_head(std::string_view name) const;
    /// @brief The value with this name, if declared.
    std::optional<ScalarId> find_value(std::string_view name) const;
    /// @brief Whether the value with this name is built in, such as I or Pi; false if it is no value.
    bool is_builtin_value(std::string_view name) const;
    /// @brief The definitions of the macro with this name, in the order they were added; empty if it is none.
    std::span<const HeadDefinition> find_macros(std::string_view name) const;
    /// @brief All heads, by name.
    const std::map<std::string, Head, std::less<>> &heads() const { return heads_; }
    /// @brief The names of the values that are not built in, such as parameters and symbolic ranks, in name order.
    std::vector<std::string> user_values() const;

  private:
    struct Value {
      ScalarId id;
      std::string origin;
      bool builtin;
    };
    std::map<std::string, Head, std::less<>> heads_;
    std::map<std::string, Value, std::less<>> values_;
    std::map<std::string, std::vector<HeadDefinition>, std::less<>> macros_;
  };

  /**
   * @brief The scalar functions every expression may call, with their number of arguments: Sqrt, Exp, Log, Sin, Cos,
   * Tan and Abs of one, and ArcTan[x, y], the angle of the point (x, y) between -Pi and Pi, as in Mathematica.
   */
  const std::map<std::string, std::size_t, std::less<>> &builtin_functions();

  /**
   * @brief The functions of (k^2, q^2) that a regulator of DiFfRG has. Every expression may call them.
   *
   * A kernel for DiFfRG takes them from its regulator, any other kernel as parameters. Apart from that they are like
   * the functions in [symbols]: nothing is known about their values.
   */
  inline constexpr std::array<std::string_view, 6> regulator_functions{"RB", "RBdot", "RF", "RFdot", "dq2RB", "dq2RF"};

  /**
   * @brief Fill Theory::symbols with everything the theory itself defines.
   *
   * These are I and Pi, the built-in functions, the regulator_functions, the spacetime and Dirac primitives (delta,
   * vec, sp, eps, gamma, gamma5, slash, C; vecs and sps with a heat bath), the symbolic dimensions and ranks as values,
   * and for each group delta in each representation, its constants as heads (N[colour], CF[colour], dim[colour, adj])
   * and the heads its algebra adds (Algebra::declare_symbols), and last the built-in macros (declare_prelude). Call it
   * once, after the spacetime and the groups are read and before the user's [symbols] and [macros].
   */
  void declare_theory_symbols(Theory &theory);
} // namespace FunKit
