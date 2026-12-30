#pragma once

#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core.hpp"
#include "expr/scalar.hpp"
#include "route/routing.hpp"
#include "tensor/momentum.hpp"
#include "tensor/tensor_sum.hpp"
#include "theory/basis.hpp"

namespace FunKit
{
  /// @brief One tensor of a rule with its dressing.
  struct RuleTerm {
    PosIdx element = 0; ///< the basis element it is, counted from 0; 0 for a rule given by an expression
    /// Over the rule's leg momenta in leg order, with the free labels described by Rule::leg_labels. For a basis rule
    /// the element's vertex, as derivatives make it (TensorBases' TBGetVertex): the element summed over the orders of
    /// the legs that keep every leg's field and the fixed legs, each with its Grassmann sign; the element itself for a
    /// vertex basis.
    /// For a rule given by an expression, the expression: it is the vertex as written.
    TensorSum tensor;
    /// Over the leg momenta p1..pn; none for a rule given by an expression, whose dressing is part of the tensor
    std::optional<ScalarId> dressing;
  };

  /// @brief What the momenta at the legs of a rule must fulfil. Without entries, the rule is for all momenta.
  struct MomentumConditions {
    std::vector<Momentum> zero; ///< over the rule's leg momenta: sums that are zero, e.g. p3 + p1 for p3 = -p1
    std::vector<PosIdx> loop;   ///< the rule legs whose momentum has a loop momentum in it, with any sign

    /// @brief Whether there is no condition.
    bool empty() const { return zero.empty() && loop.empty(); }
    /// @brief Equal if all entries are, in the same order.
    friend bool operator==(const MomentumConditions &, const MomentumConditions &) = default;
  };

  /**
   * @brief How an object with given fields becomes tensors: a [[rule]] entry of the input.
   *
   * Leg n of the rule is leg n of the basis, or of the legs of its expression. An object matches the rule if it has
   * the same fields, in any order but for the fixed legs (see RuleTable::match).
   */
  struct Rule {
    std::string place;                  ///< where the input gives it, for messages, e.g. "rule 3 in rules.toml"
    std::string set;                    ///< if not empty, only the equations that list this set use the rule
    std::vector<std::string> equations; ///< if not empty, only these equations use it
    MomentumConditions conditions;      ///< the leg momenta the rule is for
    KeyT object = 0;                    ///< the object type
    std::vector<FieldIdx> fields;       ///< the field at each leg
    PosIdx fixed_legs = 0;        ///< how many legs at the end keep their place: Setup::fixed_legs() of the object type
    const Basis *basis = nullptr; ///< the basis, or null for a rule given by an expression
    std::vector<GroupId> groups;  ///< per formal group of the basis, the theory group it stands for
    /// For a propagator with a basis: the terms are the dressed two-point function, which a backend inverts. Those of a
    /// propagator with an expression are the propagator itself, G^{ab} with the legs a, b in the order of the fields
    bool inverse = false;
    /// The kept basis elements in ascending order, or the expression; the object stands for their sum
    std::vector<RuleTerm> terms;
    /// Per leg, per index of the leg's field (in the field's order): the free label of the terms it binds to
    std::vector<std::vector<LabelId>> leg_labels;
  };

  /// @brief What decides which rules an equation uses.
  struct RuleSelection {
    std::span<const std::string> sets = {}; ///< the sets the equation lists
    std::string equation = {};              ///< its name; empty for an equation that no rule names

    /// @brief Whether the equation uses this rule if there is no other one for the object.
    bool has(const Rule &rule) const;
  };

  /// @brief How an object matches a rule.
  struct RuleMatch {
    const Rule *rule = nullptr; ///< the rule
    std::vector<PosIdx> legs;   ///< per leg of the object, the rule leg it sits at
    /// The Grassmann sign of reordering the object's legs into the rule's order: the object is sign times the rule
    int sign = 1;
  };

  /// @brief The rules of a run, found by object type and field content.
  class RuleTable
  {
  public:
    /**
     * @brief Adds a rule.
     * @throws std::runtime_error if a rule for the same objects, with the same conditions, and in the same set or for
     * the same equation, was added before.
     */
    void add(Rule rule);
    /**
     * @brief The rules for an object that an equation uses, whatever their conditions.
     * @param object the object type
     * @param fields the field at each leg; the order matters only for the fixed legs
     * @param selection what decides which rules the equation uses
     * @return the positions of the rules that name the equation; if there is none, of those in its sets, and if there
     * is none either, of those for all equations
     */
    std::vector<PosIdx> find(KeyT object, const std::vector<FieldIdx> &fields, const RuleSelection &selection) const;
    /// @brief The fields that an object type has a rule for, in any set and for any momenta: each content once, sorted.
    std::vector<std::vector<FieldIdx>> contents(KeyT object) const;
    /// @brief The sets of the rules for an object, given as for find().
    std::vector<std::string> sets(KeyT object, const std::vector<FieldIdx> &fields) const;
    /**
     * @brief The rule for an object, with the rule leg of each of its legs and the sign of the reordering.
     *
     * An object matches a rule for its type and field content, whatever the order of its legs, except that its fixed
     * legs must have the fields of the rule's. Its other legs with equal fields go to that field's rule legs in order,
     * so a leg order the rule already has maps to itself; for a rule with conditions they keep their order as far as
     * the conditions allow. The sign is the Grassmann sign of reordering the object's legs into the rule's order: -1
     * for every pair of Grassmann legs whose order it reverses.
     *
     * Of the rules find() gives, the one without conditions is for the momenta at which no other rule applies.
     * @param setup the fields and object types
     * @param object the object
     * @param momenta its leg momenta
     * @param space what they are written in
     * @param selection what decides which rules the equation uses
     * @return none if no rule applies
     * @throws std::runtime_error if two rules with conditions apply
     */
    std::optional<RuleMatch> match(const Setup &setup, const Object &object, std::span<const Momentum> momenta,
                                   const MomentumSpace &space, const RuleSelection &selection) const;
    /// @brief The rules in the order added.
    std::span<const Rule> rules() const { return rules_; }

  private:
    std::vector<Rule> rules_;
    std::map<std::pair<KeyT, std::vector<FieldIdx>>, std::vector<PosIdx>> by_content_; // fields sorted

    // The rules for an object, given as for find()
    std::vector<PosIdx> for_object(KeyT object, const std::vector<FieldIdx> &fields) const;
  };
} // namespace FunKit
