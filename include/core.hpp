#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "expr/rational.hpp"
#include "gch/small_vector.hpp"

/// @brief FunKit derives functional equations: it takes functional derivatives, truncates and simplifies the result,
/// and turns it into diagrams with momenta and Feynman rules.
namespace FunKit
{
  /// @brief Index of an object type: an entry of ObjectType, or a type of Setup::objects counted from
  /// predef_correlation_functions.
  using KeyT = std::int32_t;
  /// @brief Index of a field, see Setup::field_to_idx, or AnyField.
  using FieldIdx = KeyT;
  /// @brief A superindex: positive if it is an upper index, negative if it is a lower one, never 0. A superindex stands
  /// for the momentum and all indices of a leg. Also used for counts and positions.
  using Idx = std::int32_t;

  /// The field of a leg that is summed over all fields, before the truncation says which ones occur
  static constexpr FieldIdx AnyField = -1;

  /// The least number of terms for which a loop runs in parallel. For fewer terms, starting the OpenMP threads costs
  /// more than it saves.
  static constexpr Idx FUNKIT_OMP_MIN = 256;

  /// @brief The statistics of a field, which decide whether its Matsubara frequencies are even or odd. Not the same as
  /// Grassmann parity: ghosts anticommute, but have Bose statistics.
  enum class Statistics : std::uint8_t {
    Default, ///< follows the parity: Fermi for a Grassmann field, Bose for a commuting one
    Bose,    ///< even Matsubara frequencies
    Fermi    ///< odd Matsubara frequencies
  };

  /// @brief The declaration of a field.
  struct Field {
    std::string name = "";                       ///< empty for the missing partner of an unpaired field
    std::vector<std::string> indices;            ///< the names of its index types
    Statistics statistics = Statistics::Default; ///< the same for both partners of a pair
    /// U(1) charges by group name, as declared; resolved into Theory::charge
    std::vector<std::pair<std::string, Rational>> charges = {};
  };

  /// @brief The properties of a field index, computed by Setup::finalize_fields().
  struct FieldProps {
    bool valid = false;            ///< false for the missing partner of an unpaired field
    bool grassmann = false;        ///< whether the field anticommutes
    bool source = false;           ///< whether it is a source, which AnyField does not include
    FieldIdx partner = 0;          ///< the conjugate partner, or the field itself if it is unpaired
    bool fermi_statistics = false; ///< whether its Matsubara frequencies are odd
  };

  /// @brief The types of objects with a meaning to FunKit. Those in Setup::objects follow, see
  /// predef_correlation_functions.
  namespace ObjectType
  {
    /// @brief The built-in types, as values of KeyT.
    enum : KeyT {
      None = -10,      ///< a factor 1, removed by reduce()
      FMinus = -5,     ///< the sign of exchanging its two legs: -1 if both fields are Grassmann, else 1
      SymmFactor = -4, ///< 1/n! for every n legs with the same field
      gamma = -3,      ///< the metric of field space, see Setup::gamma
      Field = -2,      ///< a field
      FDOp = -1,       ///< a functional derivative, which acts on everything to its right
      Propagator = 0,  ///< a propagator
      GammaN = 1       ///< a vertex: a derivative of the effective action
    };
  } // namespace ObjectType
  /// The index of the first object type in Setup::objects; those below are Propagator and GammaN
  constexpr KeyT predef_correlation_functions = 2;

  /// @brief A leg of an object: its field and its superindex.
  using LegT = std::pair<FieldIdx, Idx>;

  /// @brief The leg with its superindex raised or lowered.
  inline LegT operator-(const LegT &leg) { return std::make_pair(leg.first, -leg.second); }

  /// @brief A superindex as printed: a, b, ..., z, a1, b2, ..., with a minus sign for a lower one.
  std::string sidx_to_string(KeyT _idx);

  struct Setup;
  struct Theory;
  struct Object;

  /// @brief An object type with the fields on its legs, in any order, e.g. a rule of a Truncation.
  struct ObjectFields {
    KeyT type_idx;                ///< the object type
    std::vector<FieldIdx> fields; ///< for a rule, see Truncation::add_rule()
  };

  /**
   * @brief The truncation: which fields each object type may have on its legs.
   *
   * To build it, call initialize(), then add_rule() for each allowed list of fields, then finalize(). Queries need a
   * finalized truncation. A type without rules is unrestricted. The order of an object is its number of legs.
   */
  class Truncation
  {
  private:
    std::vector<std::vector<std::vector<FieldIdx>>> m_truncation_table;
    std::vector<std::vector<std::vector<std::vector<FieldIdx>>>> m_order_truncation_table;
    std::vector<Idx> m_max_truncation_size;
    std::vector<std::vector<FieldIdx>> m_all_field_pairs;

    void update_max_sizes();
    void update_order_truncation_table();

    bool finalized = false;

  public:
    /// @brief Removes all rules and prepares for those of the setup's fields and object types, which must be complete.
    void initialize(const Setup &setup);

    /**
     * @brief Allows an object type with the given fields, in any order.
     *
     * An empty list says that the type does not occur at all; it must then be the only rule of the type. For Field this
     * sets the fields to zero.
     * @throws InputError if a field is AnyField, a rule for Field has more than one field, or an empty list is combined
     * with other rules
     */
    void add_rule(KeyT type_idx, std::vector<FieldIdx> field_indices);

    /// @brief Ends the building; no rule can be added afterwards.
    void finalize();

    /**
     * @brief A copy of this finalized truncation with further rules. They replace a rule that says that a type does not
     * occur at all.
     * @throws InputError as add_rule()
     * @throws std::runtime_error if a type has no rules: it can have all fields already, and a rule would restrict it
     */
    Truncation extended(const std::vector<ObjectFields> &rules) const;

    /// @brief Whether the object is allowed. An object with an AnyField leg always is.
    bool in_truncation(const Object &obj) const;

    /// @brief Whether there are rules for this type at this order. False for an unrestricted type, and for an order at
    /// which nothing is allowed.
    bool has_rules(KeyT type_idx, Idx order) const;

    /// @brief The highest order at which the type is allowed; the largest KeyT if it is unrestricted.
    Idx max_truncation(KeyT type_idx) const;

    /// @brief All rules of a type, each a sorted list of fields; empty if it is unrestricted.
    const std::vector<std::vector<FieldIdx>> &truncation_rules(KeyT type_idx) const;

    /// @brief The rules of a type at one order; empty if it is unrestricted, and a single empty rule if nothing is
    /// allowed at this order.
    const std::vector<std::vector<FieldIdx>> &truncation_rules(KeyT type_idx, Idx order) const;

    /// @brief All ordered pairs of fields other than sources: what a two-point object of an unrestricted type may have.
    const std::vector<std::vector<FieldIdx>> &all_field_pairs() const;

    friend void print(const Setup &setup, std::ostream &os);
  };

  /// @brief One permutation of the open superindices as the user gives it, in cycle notation, with its sign.
  struct Symmetry {
    std::vector<std::vector<Idx>> cycles; ///< disjoint cycles of two or more superindices, written as positive numbers
    std::optional<int> factor;            ///< +1 or -1; if not given, the sign of permuting the Grassmann legs

    /// @brief Equal if the cycles are written the same way and the factors agree.
    friend bool operator==(const Symmetry &, const Symmetry &) = default;
  };

  /// @brief A permutation of the open superindices and the sign it contributes.
  struct CompiledSymmetry {
    std::vector<std::pair<Idx, Idx>>
        rules;      ///< superindex -> superindex for every superindex that moves, applied all at once
    int factor = 1; ///< +1 or -1
  };

  /// @brief The permutation as text, e.g. "101 -> 102, 102 -> 101"; "the identity" if no superindex moves.
  std::string to_text(const CompiledSymmetry &symmetry);

  /// @brief The symmetries of an equation under permutations of its open superindices, given in two forms: single
  /// permutations (Symmetry), and sets of superindices that may be exchanged in every way.
  class Symmetries
  {
  private:
    std::vector<Symmetry> m_symmetries;
    std::vector<std::vector<Idx>> m_exchanges;
    bool finalized = false;

  public:
    /**
     * @brief Adds a single permutation. Whether its superindices are open in the equation is checked by build().
     * @throws InputError if the factor is not +1 or -1, there is no cycle, a cycle has fewer than two superindices, or
     * a superindex is not positive or given twice
     */
    void add(Symmetry sym);
    /**
     * @brief Adds every permutation of the given superindices, whose legs must carry the same field. The factor is 1,
     * for a Grassmann field the sign of the permutation.
     * @throws std::runtime_error if there are fewer than two superindices, or one is not positive or given twice
     */
    void add_exchange(std::vector<Idx> sidxs);
    /// @brief Ends the building and drops repeated entries; nothing can be added afterwards.
    void finalize();

    /// @brief Whether there is no symmetry.
    bool empty() const;
    std::size_t size() const;                 ///< the number of entries, of both forms
    const std::vector<Symmetry> &all() const; ///< the single permutations

    /// The most elements build() lists: all permutations of 7 legs
    static constexpr std::size_t max_group_size = 5040;

    /**
     * @brief All symmetries that follow from the single permutations: the group they generate, each element with the
     * product of the factors it is made of. A permutation without a factor has the sign of permuting its Grassmann
     * legs. The exchanges are not included, see exchange_groups().
     *
     * No other permutation is used: the exchange of two pairs of legs at once does not give the exchange of one pair.
     * @param setup the setup, for the field names in errors
     * @param external_legs the open legs of the equation
     * @return the elements other than the identity
     * @throws std::runtime_error if a cycle names a superindex that is not open or mixes fields, if the symmetries give
     * one permutation both signs, or if there are more than max_group_size elements
     */
    std::vector<CompiledSymmetry> build(const Setup &setup, const std::vector<LegT> &external_legs) const;

    /**
     * @brief The sets of superindices that may be exchanged in every way, sorted; sets that share a superindex are
     * united.
     * @param setup the setup, for the field names in errors
     * @param external_legs the open legs of the equation
     * @throws std::runtime_error if a superindex is not open or a set mixes fields
     */
    std::vector<std::vector<Idx>> exchange_groups(const Setup &setup, const std::vector<LegT> &external_legs) const;

    friend void print(const Symmetries &symmetries, std::ostream &os);
  };

  /// @brief Adds a set of superindices to disjoint sets, united with those it shares a superindex with; the new set is
  /// sorted.
  void unite(std::vector<std::vector<Idx>> &groups, std::vector<Idx> sidxs);

  /// @brief How to run a derivation: the [run] table of the input.
  struct Options {
    int verbosity = 0;    ///< 0 prints nothing, 1 the progress, 2 and more also the single derivatives
    bool truncate = true; ///< whether derive() truncates; if so, already while taking the derivatives
    bool simplify = true; ///< whether derive() simplifies
  };

  /**
   * @brief The theory: its fields, object types, truncation and rules.
   *
   * Entry i of commuting_fields has the field indices 2i and 2i + 1, one per partner. Entry i of grassmann_fields has
   * the next ones, 2(n + i) and 2(n + i) + 1 with n the number of commuting entries. The second index of an unpaired
   * field stands for no field, and every function here rejects it.
   */
  struct Setup {
    /// The names of the other object types: first the correlation functions, then the types whose derivative is zero.
    /// In each group those declared in the input come first, then the built-in ones: Phidot; R, Rdot and S.
    std::vector<std::string> objects;

    /// @name Classes of object types; a type belongs to a class if its index is below the bound.
    ///@{
    Idx correlation_function_end = 2; ///< for is_correlation_function()
    Idx ordered_object_end = 2;       ///< for is_ordered_object()
    Idx indexed_object_end = 2;       ///< for is_indexed_object()
    ///@}

    /// @brief Whether a functional derivative acts on the type by adding a leg, as on Propagator and GammaN.
    bool is_correlation_function(KeyT type_idx) const;
    /// @brief Whether the order of the legs matters: all correlation functions and the types declared as constant.
    bool is_ordered_object(KeyT type_idx) const;
    /// @brief Whether the type has legs: every type but ObjectType::None.
    bool is_indexed_object(KeyT type_idx) const;
    /// @brief Whether exchanging the object with another one can give a sign: fields, derivatives and correlation
    /// functions.
    bool is_noncommuting_object(KeyT type_idx) const;

    /// The commuting fields: a pair (antifield, field), or an unpaired field and a Field without a name
    std::vector<std::pair<Field, Field>> commuting_fields;
    /// The Grassmann fields, as commuting_fields
    std::vector<std::pair<Field, Field>> grassmann_fields;

    /// How many entries at the end of commuting_fields are sources, such as the BRST sources of an mSTI. Sources are
    /// unpaired, and AnyField does not include them.
    Idx commuting_source_count = 0;
    /// How many entries at the end of grassmann_fields are sources
    Idx grassmann_source_count = 0;

    /**
     * @brief Computes the properties of the fields. To be called whenever the field lists change.
     * @throws InputError if two fields have the same name, one is named AnyField, or the partners of a pair have
     * different statistics
     */
    void finalize_fields();
    /// @brief The properties of a field.
    /// @throws std::runtime_error if the index stands for no field, or finalize_fields() was not called
    const FieldProps &field_props(FieldIdx field_idx) const;

    /// The theory part of the input (spacetime, index types); set by parse(), null for a Setup built by hand.
    std::shared_ptr<const Theory> theory;

    /// @brief Whether the field commutes.
    bool is_commuting_field(FieldIdx field_idx) const;
    /// @brief Whether the field anticommutes. This decides signs, not the statistics, see has_fermi_statistics().
    bool is_grassmann_field(FieldIdx field_idx) const;
    /// @brief Whether the field is a source.
    bool is_source_field(FieldIdx field_idx) const;
    /// @brief Whether the Matsubara frequencies of the field are odd.
    bool has_fermi_statistics(FieldIdx field_idx) const;

    /// @brief The key by which normalize() sorts legs: commuting fields first, then Grassmann fields, with the
    /// antifield before the field, and sources last. This is the order of FieldOrderLess in FEDeriK/Ordering.m.
    std::pair<int, FieldIdx> leg_sort_key(FieldIdx field_idx) const;

    /// @brief Whether the field belongs to a pair.
    bool has_partner(FieldIdx field_idx) const;
    /// @brief The conjugate partner of the field, or the field itself if it is unpaired.
    FieldIdx partner_field(FieldIdx field_idx) const;

    /**
     * @brief The component of the field-space metric for the fields of two legs; the signs of the superindices say
     * which are upper and lower.
     *
     * For fields a and b: gamma_a^b = 1 if a = b. gamma^a_b is the same with a minus sign for Grassmann fields.
     * gamma^ab = gamma_ab is nonzero only if a and b are partners: 1 for commuting fields and unpaired ones; for a
     * Grassmann pair 1 for (antifield, field) and -1 for (field, antifield).
     */
    Idx gamma(const LegT &leg1, const LegT &leg2) const;

    /// @brief All fields other than sources: those AnyField stands for.
    std::vector<FieldIdx> all_fields() const;

    /// @brief The index of the field with this name; AnyField for "AnyField".
    /// @throws InputError if there is no such field
    FieldIdx field_to_idx(const std::string &field_name) const;
    /// @brief The name of a field; "AnyField" for AnyField.
    std::string idx_to_field(FieldIdx field_idx) const;

    /// @brief The object type with this name, built-in or declared, if there is one.
    std::optional<KeyT> find_type(const std::string &type_name) const;
    /// @brief The object type with this name.
    /// @throws InputError if there is no such type
    KeyT type_to_idx(const std::string &type_name) const;
    /// @brief The name of an object type.
    std::string idx_to_type(KeyT type_idx) const;

    /// For each entry of `objects`, how many legs at the end keep their place when normalize() sorts the legs
    std::vector<Idx> fixed_leg_counts;
    /// @brief The entry of fixed_leg_counts for an object type; 0 for a built-in one.
    Idx fixed_legs(KeyT type_idx) const;

    Truncation truncation; ///< which fields each object type may have

  private:
    std::vector<FieldProps> m_field_props;
  };

  /// @brief A factor of a term, such as a propagator: its type and its legs.
  struct Object {
    KeyT type = ObjectType::None;    ///< an entry of ObjectType or a type in Setup::objects
    gch::small_vector<LegT, 4> legs; ///< in order; exchanging two Grassmann legs gives a sign

    /// @brief Equal if the type and the legs, in this order, are the same.
    friend bool operator==(const Object &, const Object &) = default;
  };

  /**
   * @brief A product of objects times an exact coefficient.
   *
   * A term with coefficient zero has vanished and is removed by reduce and prune; a term without objects
   * is a constant.
   */
  struct FTerm : std::vector<Object> {
    Rational value = 1; ///< the coefficient

    /// @brief The vanished term: coefficient zero, no objects.
    static FTerm zero()
    {
      FTerm term;
      term.value = 0;
      return term;
    }
  };

  /// @brief An equation: a sum of terms.
  using FEq = std::vector<FTerm>;

  /**
   * @brief A leg with a superindex that does not occur yet, and AnyField as its field.
   * @param term the superindices of its objects count as used
   * @param other further legs whose superindices count as used
   */
  template <typename... O> LegT fresh_sidx(const FTerm &term, const O &...other)
  {
    // Simply do an std::max over all indices and choose the highest value.
    // Index *names* are the magnitudes — the sign only encodes the leg position — so the
    // max must be taken over |leg.second|. Comparing signed values would miss a name that
    // currently occurs only as a lower index and hand it out again as "fresh".
    Idx max_idx = 0;
    (..., (max_idx = std::max<Idx>(max_idx, std::abs(other.second))));
    // Also iterate over all elements in term
    for (const auto &obj : term)
      for (const auto &leg : obj.legs)
        max_idx = std::max<Idx>(max_idx, std::abs(leg.second));
    // Return an AnyField
    return {AnyField, max_idx + 1};
  }

  /// @brief Whether the term still has a functional derivative to be taken.
  bool has_FDOp(const FTerm &term);
  /// @brief Whether a term of the equation still has a functional derivative to be taken.
  bool has_FDOp(const FEq &feq);

  /// @brief Whether the object is an FMinus or SymmFactor: a factor whose legs repeat superindices of other objects.
  bool is_sign_factor(const Object &obj);

  /// @brief Whether a leg of the object has the field AnyField.
  bool has_AnyField(const Object &obj);
  /// @brief Whether a leg of the term has the field AnyField.
  bool has_AnyField(const FTerm &term);

} // namespace FunKit
