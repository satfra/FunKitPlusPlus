#include "rules/rules.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    std::vector<FieldIdx> fields_of(const Object &object)
    {
      std::vector<FieldIdx> fields;
      for (const LegT &leg : object.legs)
        fields.push_back(leg.first);
      return fields;
    }

    // Whether the momenta fulfil the conditions if object leg l is at rule leg legs[l]
    bool fulfils(const MomentumConditions &conditions, std::span<const Momentum> momenta, const MomentumSpace &space,
                 std::span<const PosIdx> legs)
    {
      const auto at = [&](PosIdx rule_leg) -> const Momentum & {
        return momenta[std::ranges::find(legs, rule_leg) - legs.begin()];
      };
      const auto has_loop_momentum = [&](PosIdx rule_leg) {
        const auto &coefficients = at(rule_leg).coefficients;
        return std::any_of(coefficients.begin() + space.externals, coefficients.end(),
                           [](const Rational &c) { return c != Rational(0); });
      };
      const auto vanishes = [&](const Momentum &sum) {
        for (std::size_t m = 0; m < space.names.size(); ++m) {
          Rational total(0);
          for (std::size_t r = 0; r < legs.size(); ++r)
            total += sum.coefficients[r] * at(static_cast<PosIdx>(r)).coefficients[m];
          if (total != Rational(0)) return false;
        }
        return true;
      };
      return std::ranges::all_of(conditions.zero, vanishes) && std::ranges::all_of(conditions.loop, has_loop_momentum);
    }

    // Per object leg a rule leg with its field, in the first order for which `accepted` holds: each leg takes the first
    // rule leg not taken yet that leaves such an order for the legs after it. A fixed leg takes the rule leg at its own
    // place. None if there is no such order.
    std::optional<std::vector<PosIdx>> assign_legs(std::span<const FieldIdx> fields, const Rule &rule,
                                                   const std::function<bool(std::span<const PosIdx>)> &accepted)
    {
      std::vector<PosIdx> legs;
      const auto extend = [&](const auto &self) -> bool {
        if (legs.size() == fields.size()) return accepted(legs);
        const auto place = static_cast<PosIdx>(legs.size());
        const bool fixed = place + rule.fixed_legs >= fields.size();
        const auto end = static_cast<PosIdx>(fixed ? place + 1 : fields.size() - rule.fixed_legs);
        for (PosIdx leg = fixed ? place : 0; leg < end; ++leg) {
          if (rule.fields[leg] != fields[legs.size()] || std::ranges::find(legs, leg) != legs.end()) continue;
          legs.push_back(leg);
          if (self(self)) return true;
          legs.pop_back();
        }
        return false;
      };
      if (!extend(extend)) return std::nullopt;
      return legs;
    }

    bool for_all_equations(const Rule &rule) { return rule.set.empty() && rule.equations.empty(); }

    // Where both rules are used, for an error message; none if there is no such equation
    std::optional<std::string> shared_place(const Rule &a, const Rule &b)
    {
      if (for_all_equations(a) && for_all_equations(b)) return "";
      if (!a.set.empty() && a.set == b.set) return " in this set";
      const auto shared = std::ranges::find_first_of(a.equations, b.equations);
      if (shared == a.equations.end()) return std::nullopt;
      return " in the equation '" + *shared + "'";
    }
  } // namespace

  bool RuleSelection::has(const Rule &rule) const
  {
    return for_all_equations(rule) || std::ranges::find(rule.equations, equation) != rule.equations.end() ||
           (!rule.set.empty() && std::ranges::find(sets, rule.set) != sets.end());
  }

  void RuleTable::add(Rule rule)
  {
    for (const PosIdx other : for_object(rule.object, rule.fields))
      if (const auto place = shared_place(rules_[other], rule); place && rules_[other].conditions == rule.conditions)
        throw InputError(rules_[other].place + " is already for this object and these fields" + *place +
                         (rule.conditions.empty() ? "." : " at these momenta."));
    std::vector<FieldIdx> content = rule.fields;
    std::ranges::sort(content);
    by_content_[{rule.object, std::move(content)}].push_back(static_cast<PosIdx>(rules_.size()));
    rules_.push_back(std::move(rule));
  }

  std::vector<PosIdx> RuleTable::for_object(KeyT object, const std::vector<FieldIdx> &fields) const
  {
    std::vector<FieldIdx> content = fields;
    std::ranges::sort(content);
    const auto it = by_content_.find({object, std::move(content)});
    if (it == by_content_.end()) return {};
    std::vector<PosIdx> result = it->second;
    std::erase_if(result, [&](PosIdx position) {
      const Rule &rule = rules_[position];
      const std::size_t fixed = std::min<std::size_t>(rule.fixed_legs, fields.size());
      return !std::equal(fields.end() - fixed, fields.end(), rule.fields.end() - fixed);
    });
    return result;
  }

  std::vector<PosIdx> RuleTable::find(KeyT object, const std::vector<FieldIdx> &fields,
                                      const RuleSelection &selection) const
  {
    std::vector<PosIdx> for_equation, from_sets, others;
    for (const PosIdx position : for_object(object, fields)) {
      const Rule &rule = rules_[position];
      if (selection.has(rule))
        (!rule.equations.empty() ? for_equation : !rule.set.empty() ? from_sets : others).push_back(position);
    }
    return !for_equation.empty() ? for_equation : !from_sets.empty() ? from_sets : others;
  }

  std::vector<std::vector<FieldIdx>> RuleTable::contents(KeyT object) const
  {
    std::vector<std::vector<FieldIdx>> result;
    for (const auto &[key, positions] : by_content_)
      if (key.first == object) result.push_back(key.second);
    return result;
  }

  std::vector<std::string> RuleTable::sets(KeyT object, const std::vector<FieldIdx> &fields) const
  {
    std::vector<std::string> result;
    for (const PosIdx position : for_object(object, fields)) {
      const std::string &set = rules_[position].set;
      if (!set.empty() && std::ranges::find(result, set) == result.end()) result.push_back(set);
    }
    return result;
  }

  std::optional<RuleMatch> RuleTable::match(const Setup &setup, const Object &object, std::span<const Momentum> momenta,
                                            const MomentumSpace &space, const RuleSelection &selection) const
  {
    const std::vector<FieldIdx> fields = fields_of(object);
    std::optional<RuleMatch> result;
    for (const PosIdx position : find(object.type, fields, selection)) {
      const Rule &rule = rules_[position];
      if (result && rule.conditions.empty()) continue;
      auto legs = assign_legs(
          fields, rule, [&](std::span<const PosIdx> order) { return fulfils(rule.conditions, momenta, space, order); });
      if (!legs) continue;
      if (result && !result->rule->conditions.empty())
        throw InputError(
            "Both " + result->rule->place + " and " + rule.place + " apply to " + setup.idx_to_type(object.type) +
            " of (" + join(fields, ", ", [&](FieldIdx field) { return setup.idx_to_field(field); }) +
            ") with the momenta (" +
            join(momenta, ", ", [&](const Momentum &p) { return to_text(momentum_ast(p, space.names)); }) + ").");
      result = {&rule, std::move(*legs), 1};
    }
    if (!result) return std::nullopt;
    for (std::size_t i = 0; i < fields.size(); ++i)
      for (std::size_t j = i + 1; j < fields.size(); ++j)
        if (result->legs[i] > result->legs[j] && setup.field_props(fields[i]).grassmann &&
            setup.field_props(fields[j]).grassmann)
          result->sign = -result->sign;
    return result;
  }
} // namespace FunKit
